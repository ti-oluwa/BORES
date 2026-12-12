"""
A wellbore correlation sampled into a VFP table must give the same bottom-hole pressure the
correlation itself gives.

Each case builds the table with `as_vfp_table`, then compares `VFPTable.query` against a fresh,
tightly converged bisection of the correlation at the same point:

- At the table's own grid points the two agree to solver precision, since the table is built
  from the same bisection.
- Between grid points the table interpolates. The injector and the homogeneous producer are
  smooth, so they must agree closely. The two-phase producer correlations are not smooth in the
  flow rate (Beggs and Brill switches flow pattern, Hagedorn and Brown switches in and out of
  Griffith bubble flow), and a table cannot reproduce a jump between two grid points. For those,
  the typical error must be small, and the worst error is only bounded.
"""

import itertools
import logging

import numpy as np
import pytest

from bores.precision import with_precision
from bores.types import FluidPhase, UnitSystem
from bores.wells.base import WellType
from bores.wells.hydraulics.base import PhaseValues, SurfaceSample
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.dispatch import compute_tubing_head_pressure
from bores.wells.hydraulics.gray import gray_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.hydraulics.tubing_fluids import get_stb_to_volume_factor
from bores.wells.hydraulics.vfp import (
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
    phase_densities=PhaseValues(oil=50.0, water=62.4, gas=0.06),
    phase_viscosities=PhaseValues(oil=1.0, water=0.5, gas=0.02),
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


@pytest.fixture(autouse=True)
def double_precision():
    with with_precision(np.float64):
        yield


class Sampled:
    """A wellbore, its table, and a tightly converged way to ask the correlation the same question."""

    def __init__(self, name: str, kind: str, **table_options) -> None:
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

    def rates_at(self, flow, water_fraction, gas_fraction):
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

    def correlation_bhp(self, flow, thp, water_fraction=0.0, gas_fraction=0.0):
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

    def table_bhp(self, flow, thp, water_fraction=0.0, gas_fraction=0.0):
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

    def correlation_thp(self, bhp, flow, water_fraction=0.0, gas_fraction=0.0):
        _, reservoir = self.rates_at(flow, water_fraction, gas_fraction)
        return compute_tubing_head_pressure(
            wellbore=self.wellbore,
            reference_depth=DEPTH,
            reference_pressure=bhp,
            rates=reservoir,
            surface_sample=SURFACE,
            is_injector=self.is_injector,
        )


@pytest.fixture(scope="module")
def sampled_cache():
    return {}


@pytest.fixture
def sampled(request, sampled_cache):
    name, kind = request.param
    if (name, kind) not in sampled_cache:
        with with_precision(np.float64):
            sampled_cache[name, kind] = Sampled(name, kind)
    return sampled_cache[name, kind]


CASES = [(name, kind) for name in WELLBORES for kind in ("producer", "injector")]


def grid_points(sampled):
    return itertools.product(
        sampled.flows[::3], sampled.thps[::2], sampled.water_fractions, sampled.gas_fractions
    )


def random_points(sampled, count=60, seed=0):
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


@pytest.mark.parametrize("sampled", CASES, indirect=True, ids=lambda case: "-".join(case))
def test_table_reproduces_the_correlation_at_its_grid_points(sampled):
    for flow, thp, water_fraction, gas_fraction in grid_points(sampled):
        expected = sampled.correlation_bhp(flow, thp, water_fraction, gas_fraction)
        actual = sampled.table_bhp(flow, thp, water_fraction, gas_fraction)
        assert actual == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("sampled", CASES, indirect=True, ids=lambda case: "-".join(case))
def test_table_bhp_gives_the_correlation_back_its_thp_at_grid_points(sampled):
    for flow, thp, water_fraction, gas_fraction in grid_points(sampled):
        bhp = sampled.table_bhp(flow, thp, water_fraction, gas_fraction)
        recovered = sampled.correlation_thp(bhp, flow, water_fraction, gas_fraction)
        assert recovered == pytest.approx(thp, rel=1e-5)


@pytest.mark.parametrize("sampled", CASES, indirect=True, ids=lambda case: "-".join(case))
def test_table_tracks_the_correlation_between_grid_points(sampled):
    errors = np.array([
        abs(sampled.table_bhp(*point) - (truth := sampled.correlation_bhp(*point))) / truth
        for point in random_points(sampled)
    ])
    name = sampled.wellbore.name
    if sampled.is_injector or name in SMOOTH_PRODUCERS:
        assert errors.max() < 5e-3
    else:
        assert np.median(errors) < 1e-2
        assert np.quantile(errors, 0.9) < 5e-2
        assert errors.max() < 0.25


@pytest.mark.parametrize("name", ["homogeneous", "beggs_and_brill"])
def test_table_built_with_tubing_fluids_reproduces_the_correlation_at_its_grid_points(name):
    """The tubing is marched up with fluids read from a PVT-derived table, not one surface sample."""
    from bores.deck import DeckFile
    from bores.simulation.case import load_case
    from bores.wells.hydraulics.dispatch import compute_tubing_head_pressure_from_table
    from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

    case = load_case(
        DeckFile.from_file("data/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    tubing_fluids = build_tubing_fluid_table(
        pvt_tables=case.model.fluid.pvt.regions[1].tables,
        temperature=200.0,
        gas_liquid_surface_tension=20.0,
    )
    wellbore = WELLBORES[name](tubing_inner_diameter=0.25, tubing_fluid_table=tubing_fluids)
    flows = np.linspace(200, 4000, 8)
    thps = np.linspace(300, 1500, 5)
    water_fractions = np.array([0.0, 0.4])
    gas_fractions = np.array([300.0, 900.0])
    table = as_vfp_table(
        wellbore,
        table_number=1,
        well_type=WellType.PRODUCER,
        reference_depth=DEPTH,
        flow_rates=flows,
        thps=thps,
        water_fractions=water_fractions,
        gas_fractions=gas_fractions,
        min_bhp=MIN_BHP,
        max_bhp=MAX_BHP,
        max_bisection_iterations=200,
        bhp_convergence_tolerance=1e-10,
    )
    for flow, thp, water_fraction, gas_fraction in itertools.product(
        flows[::2], thps[::2], water_fractions, gas_fractions
    ):
        surface = compute_surface_rates(
            flow_type=table.flow_type,
            water_fraction_type=table.water_fraction_type,
            gas_fraction_type=table.gas_fraction_type,
            flow_rate=flow,
            water_fraction=water_fraction,
            gas_fraction=gas_fraction,
        )
        expected = bisect_bhp_for_thp(
            wellbore=wellbore,
            reference_depth=DEPTH,
            rates=surface,
            surface_rates=surface,
            surface_sample=None,
            is_injector=False,
            target_thp=thp,
            min_bhp=MIN_BHP,
            max_bhp=MAX_BHP,
            max_iterations=200,
            convergence_tolerance=1e-12,
        )
        lookup = table.get_lookup_variables(
            oil_rate=surface.oil, water_rate=surface.water, gas_rate=surface.gas
        )
        actual = table.query(
            flow_rate=lookup.flow_rate,
            thp=thp,
            water_fraction=lookup.water_fraction,
            gas_fraction=lookup.gas_fraction,
        )
        assert actual == pytest.approx(expected, rel=1e-6)
        recovered = compute_tubing_head_pressure_from_table(
            wellbore=wellbore,
            reference_depth=DEPTH,
            reference_pressure=actual,
            surface_rates=surface,
            is_injector=False,
            static_density=float("nan"),
        )
        assert recovered == pytest.approx(thp, rel=1e-5)


def measured(sampled, samples=24):
    return measure_table_error(
        table=sampled.table,
        solve_point=lambda flow, thp, water, gas: sampled.correlation_bhp(flow, thp, water, gas),
        samples=samples,
    )


def test_error_estimate_separates_the_axes_and_ranks_correlations(sampled_cache):
    with with_precision(np.float64):
        smooth = sampled_cache.setdefault(
            ("homogeneous", "producer"), Sampled("homogeneous", "producer")
        )
        two_phase = sampled_cache.setdefault(
            ("beggs_and_brill", "producer"), Sampled("beggs_and_brill", "producer")
        )
        injector = sampled_cache.setdefault(
            ("homogeneous", "injector"), Sampled("homogeneous", "injector")
        )
        smooth_error, two_phase_error, injector_error = (
            measured(smooth),
            measured(two_phase),
            measured(injector),
        )

    assert smooth_error.combined.maximum < 5e-3
    assert two_phase_error.combined.p90 > 10 * smooth_error.combined.p90
    assert two_phase_error.by_axis["thp"].maximum < 1e-6
    assert two_phase_error.worst_axis in {"flow_rate", "water_fraction", "gas_fraction"}
    assert set(injector_error.by_axis) == {"flow_rate", "thp"}
    assert "gas_fraction" in two_phase_error.summary()


@pytest.mark.parametrize(
    ("name", "options", "warns"),
    [
        ("beggs_and_brill", {"check_accuracy": True, "accuracy_tolerance": 0.01}, True),
        ("beggs_and_brill", {"check_accuracy": True, "accuracy_tolerance": 0.5}, False),
        ("beggs_and_brill", {"accuracy_tolerance": 0.01}, False),
        ("homogeneous", {"check_accuracy": True, "accuracy_tolerance": 0.01}, False),
    ],
)
def test_building_a_table_warns_only_when_asked_and_when_it_departs_from_the_correlation(
    caplog, name, options, warns
):
    with (
        with_precision(np.float64),
        caplog.at_level(logging.WARNING, logger="bores.wells.hydraulics.vfp"),
    ):
        Sampled(name, "producer", **options)
    assert ("departs from it between grid points" in caplog.text) is warns
    if warns:
        assert "gas_fraction" in caplog.text
