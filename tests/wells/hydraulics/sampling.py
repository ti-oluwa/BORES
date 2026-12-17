import itertools
from collections.abc import Iterator

import numpy as np

from bores.types import FluidPhase, Number, UnitSystem
from bores.wells.base import WellType
from bores.wells.hydraulics.base import PhaseValues, SurfaceSample
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.dispatch import compute_tubing_head_pressure
from bores.wells.hydraulics.gray import gray_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.hydraulics.tubing_fluids import get_stb_to_volume_factor
from bores.wells.hydraulics.vfp import (
    VFPAccuracy,
    as_vfp_table,
    bisect_bhp_for_thp,
    compute_reservoir_rates,
    compute_surface_rates,
    measure_table_error,
)
from bores.wells.hydraulics.woldesemayat_ghajar import woldesemayat_ghajar_wellbore

DEPTH = 8000.0


SURFACE = SurfaceSample(
    density=40.0,
    viscosity=1.0,
    densities=PhaseValues(oil=50.0, water=62.4, gas=0.06),
    viscosities=PhaseValues(oil=1.0, water=0.5, gas=0.02),
    gas_liquid_surface_tension=20.0,
)


PRODUCER_FVF = PhaseValues(oil=1.2, water=1.02, gas=0.005)


INJECTOR_FVF = PhaseValues(oil=1.0, water=1.02, gas=0.005)


MIN_BHP, MAX_BHP = 14.7, 15000.0


WELLBORES = {
    "homogeneous": homogeneous_wellbore,
    "beggs_and_brill": beggs_and_brill_wellbore,
    "hagedorn_brown": hagedorn_brown_wellbore,
    "gray": gray_wellbore,
    "woldesemayat_ghajar": woldesemayat_ghajar_wellbore,
}


SMOOTH_PRODUCERS = {"homogeneous"}
"""Producer correlations with no flow-pattern switches, so interpolation error stays small everywhere."""


class Sampled:
    """A wellbore, its table, and a tightly converged way to ask the correlation the same question."""

    def __init__(self, name: str, kind: str, **table_options: bool | Number) -> None:
        self.wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        self.is_injector = kind == "injector"
        self.fvf = INJECTOR_FVF if self.is_injector else PRODUCER_FVF
        self.flows = np.linspace(500, 8000, 10) if self.is_injector else np.linspace(200, 6000, 16)
        self.thps = np.linspace(200, 1800, 5)
        self.water_fractions = np.array([0.0]) if self.is_injector else np.linspace(0.0, 0.7, 4)
        self.gas_fractions = np.array([0.0]) if self.is_injector else np.linspace(200.0, 1500.0, 4)
        self.table = as_vfp_table(
            self.wellbore,
            table_number=1,
            well_type=WellType.INJECTOR if self.is_injector else WellType.PRODUCER,
            reference_depth=DEPTH,
            flow_rates=self.flows,
            thps=self.thps,
            surface_sample=SURFACE,
            water_fractions=None if self.is_injector else self.water_fractions,
            gas_fractions=None if self.is_injector else self.gas_fractions,
            formation_volume_factors=self.fvf,
            injected_phase=FluidPhase.WATER if self.is_injector else None,
            min_bhp=MIN_BHP,
            max_bhp=MAX_BHP,
            max_bisection_iterations=200,
            bhp_convergence_tolerance=1e-10,
            **table_options,
        )

    def rates_at(
        self, flow: Number, water_fraction: Number, gas_fraction: Number
    ) -> tuple[PhaseValues, PhaseValues]:
        table = self.table
        if self.is_injector:
            surface = PhaseValues(oil=0.0, water=flow, gas=0.0)
        else:
            surface = compute_surface_rates(
                flow_type=table.flow_type,
                water_fraction_type=table.water_fraction_type,
                gas_fraction_type=table.gas_fraction_type,
                flow_rate=flow,
                water_fraction=water_fraction,
                gas_fraction=gas_fraction,
            )
        reservoir = compute_reservoir_rates(
            surface_rates=surface,
            formation_volume_factors=self.fvf,
            stb_to_volume_factor=get_stb_to_volume_factor(UnitSystem.FIELD),
        )
        return surface, reservoir

    def correlation_bhp(
        self, flow: Number, thp: Number, water_fraction: Number = 0.0, gas_fraction: Number = 0.0
    ) -> Number:
        surface, reservoir = self.rates_at(flow, water_fraction, gas_fraction)
        return bisect_bhp_for_thp(
            wellbore=self.wellbore,
            reference_depth=DEPTH,
            rates=reservoir,
            surface_rates=surface,
            surface_sample=SURFACE,
            is_injector=self.is_injector,
            target_thp=thp,
            min_bhp=MIN_BHP,
            max_bhp=MAX_BHP,
            max_iterations=200,
            convergence_tolerance=1e-12,
        )

    def table_bhp(
        self, flow: Number, thp: Number, water_fraction: Number = 0.0, gas_fraction: Number = 0.0
    ) -> Number:
        """Looks the table up the way a running well does, from surface phase rates."""
        surface, _ = self.rates_at(flow, water_fraction, gas_fraction)
        lookup = self.table.get_lookup_variables(
            oil_rate=surface.oil, water_rate=surface.water, gas_rate=surface.gas
        )
        return self.table.query(
            flow_rate=lookup.flow_rate,
            thp=thp,
            water_fraction=lookup.water_fraction,
            gas_fraction=lookup.gas_fraction,
        )

    def correlation_thp(
        self, bhp: Number, flow: Number, water_fraction: Number = 0.0, gas_fraction: Number = 0.0
    ) -> Number:
        _, reservoir = self.rates_at(flow, water_fraction, gas_fraction)
        return compute_tubing_head_pressure(
            wellbore=self.wellbore,
            reference_depth=DEPTH,
            reference_pressure=bhp,
            rates=reservoir,
            surface_sample=SURFACE,
            is_injector=self.is_injector,
        )


CASES = [(name, kind) for name in WELLBORES for kind in ("producer", "injector")]


def grid_points(sampled: Sampled) -> Iterator[tuple[Number, ...]]:
    return itertools.product(
        sampled.flows[::3], sampled.thps[::2], sampled.water_fractions, sampled.gas_fractions
    )


def random_points(
    sampled: Sampled, count: int = 60, seed: int = 0
) -> Iterator[tuple[Number, Number, Number, Number]]:
    rng = np.random.default_rng(seed)
    for _ in range(count):
        flow = rng.uniform(sampled.flows[0], sampled.flows[-1])
        thp = rng.uniform(sampled.thps[0], sampled.thps[-1])
        if sampled.is_injector:
            yield flow, thp, 0.0, 0.0
        else:
            yield (
                flow,
                thp,
                rng.uniform(sampled.water_fractions[0], sampled.water_fractions[-1]),
                rng.uniform(sampled.gas_fractions[0], sampled.gas_fractions[-1]),
            )


def measured(sampled: Sampled, samples: int = 24) -> VFPAccuracy:
    return measure_table_error(
        table=sampled.table,
        solve_point=lambda flow, thp, water, gas: sampled.correlation_bhp(flow, thp, water, gas),
        samples=samples,
    )
