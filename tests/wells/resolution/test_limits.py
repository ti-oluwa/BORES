"""Tests for `bores.wells.resolution.limits`."""

from collections.abc import Iterator

import numpy as np
import pytest

from bores.precision import with_precision
from bores.wells.controls import EconomicLimit, EconomicQuantity, RateLimit, WorkoverAction
from bores.wells.hydraulics.base import compile_connection_fluids
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.resolution.spec import ConnectionPressureMode
from bores.wells.state import ConnectionSample
from bores.wells.workspace import WellsWorkspace
from tests.wells.factories import NORMAL, Well


def resolve_producer(
    *,
    limits: list[RateLimit] | None = None,
    vfp_tables: None = None,
    vfp_number: None = None,
    mode: None = None,
    target_rate: None = None,
) -> tuple[WellsWorkspace, list[ConnectionSample]]:
    """Resolves a three-connection producer on a real compiled system, and returns the workspace."""
    import attrs

    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.types import Orientation, PhaseValues
    from bores.wells.compile import compile_well_system
    from bores.wells.factories import make_producer, make_well_controls, make_wells
    from bores.wells.resolution.engine import resolve_well_control
    from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
    from bores.wells.state import ConnectionSample
    from bores.wells.workspace import build_wells_workspace

    grid = make_cartesian_grid(nx=1, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
    well, control = make_producer(
        "P1",
        surface_location=(25.0, 25.0),
        perforation_depths=(0.0, 150.0),
        target_bhp=None if target_rate else 1000.0,
        target_rate=target_rate,
        reference_depth=75.0,
        limits=limits,
    )
    if vfp_number is not None:
        control = attrs.evolve(control, vfp_table=vfp_number)
    compiled = compile_well_system(
        make_wells(well),
        make_well_controls(P1=control),
        grid,
        permeabilities={orientation: np.full(3, 100.0) for orientation in Orientation},
    )
    samples = [
        ConnectionSample(
            cell_index=i,
            pressure=3000.0 + 10.0 * i,
            temperature=200.0,
            saturations=PhaseValues(0.6, 0.3, 0.1),
            mobilities=PhaseValues(2.0, 1.0, 5.0),
            densities=PhaseValues(50.0 + i, 62.4, 5.0),
            viscosities=PhaseValues(1.0, 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.2, 1.0, 0.01),
        )
        for i in range(3)
    ]
    workspace = build_wells_workspace(n_wells=1, n_connections=3)
    resolve_well_control(
        compiled_system=compiled,
        well_row=0,
        tubing_performance=vfp_tables,
        connection_fluids=compile_connection_fluids(connection_samples=samples),
        workspace=workspace,
        spec=WellControlSpec(connection_pressure_mode=mode or ConnectionPressureMode.UNIFORM_BHP),
    )
    return workspace, samples


FIELDS = (
    "bhps",
    "oil_rates",
    "water_rates",
    "gas_rates",
    "surface_oil_rates",
    "surface_water_rates",
    "surface_gas_rates",
    "connection_pressures",
    "connection_oil_rates",
    "connection_water_rates",
    "connection_gas_rates",
)


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with with_precision(np.float64):
        yield


def make_well(*, limits: list[EconomicLimit] | None) -> Well:
    return Well(
        kind="producer",
        n=3,
        bhp=1000.0,
        mode=ConnectionPressureMode.HYDRAULIC,
        tubing=beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
        limits=limits,
    )


class TestLimitsLeaveRatesUnchanged:
    """A limit that is not violated leaves the rates unchanged."""

    def test_a_limit_that_is_not_violated_leaves_the_connection_rates_unchanged(self) -> None:
        from bores.wells.controls import RateLimit, RateQuantity

        plain, _ = resolve_producer()
        limited, _ = resolve_producer(
            limits=[RateLimit(quantity=RateQuantity.OIL, max_value=1e12)]
        )
        for name in ("connection_oil_rates", "connection_water_rates", "connection_gas_rates"):
            assert np.all(getattr(plain, name) > 0.0)
            assert np.allclose(getattr(limited, name), getattr(plain, name))
        assert np.allclose(limited.connection_pressures, plain.connection_pressures)


class TestApplyLimitsFastPath:
    """The fast path of `apply_limits`."""

    def test_economic_limits_that_are_not_violated_leave_the_resolution_untouched(self) -> None:
        reference = make_well(limits=None)
        reference.resolve(*NORMAL)
        well = make_well(
            limits=[
                EconomicLimit(
                    quantity=EconomicQuantity.OIL_RATE,
                    min_value=1e-9,
                    workover_action=WorkoverAction.WELL,
                )
            ]
        )
        well.resolve(*NORMAL)

        assert well.workspace.economic_shutins[0] == 0
        for field in FIELDS:
            np.testing.assert_array_equal(
                getattr(well.workspace, field), getattr(reference.workspace, field), err_msg=field
            )
        assert (well.workspace.connection_oil_rates > 0.0).all()

    def test_a_violated_economic_limit_zeroes_the_rates_and_keeps_the_pressure_profile(
        self,
    ) -> None:
        reference = make_well(limits=None)
        reference.resolve(*NORMAL)
        well = make_well(
            limits=[
                EconomicLimit(
                    quantity=EconomicQuantity.OIL_RATE,
                    min_value=1e12,
                    workover_action=WorkoverAction.WELL,
                )
            ]
        )
        well.resolve(*NORMAL)

        assert well.workspace.economic_shutins[0] == 1
        np.testing.assert_array_equal(well.workspace.oil_rates[0], 0.0)
        np.testing.assert_array_equal(well.workspace.surface_oil_rates[0], 0.0)
        np.testing.assert_array_equal(
            well.workspace.connection_pressures, reference.workspace.connection_pressures
        )
