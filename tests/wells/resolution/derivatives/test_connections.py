"""Tests for `bores.wells.resolution.derivatives`."""

import typing

import numpy as np
import pytest

from bores.simulation.runspec.options.wells import ConnectionPressureMode
from bores.types import FloatArray, Number, OneDimension, PhaseValues
from bores.wells.base import FluidPhase
from bores.wells.controls import (
    EconomicLimit,
    EconomicQuantity,
    WorkoverAction,
)
from bores.wells.hydraulics.base import (
    SurfaceSample,
)
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.runtime.compile import ProducerControlModeTag
from tests.wells.factories import (
    CROSSFLOW,
    F64,
    HELD_HEADS,
    NORMAL,
    SURFACE,
    WELLBORES,
    Well,
    assert_derivatives_match,
    get_well_derivatives,
    set_control,
)

pytestmark = [pytest.mark.usefixtures("double_precision"), pytest.mark.slow]


class TestWellDerivatives:
    """Derivatives of well rates."""

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    def test_producer_derivatives_include_the_wellbore_coupling_of_every_correlation(
        self, name: str
    ) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        well = Well(kind="producer", bhp=1500.0, mode=HELD_HEADS, tubing=wellbore)
        assert_derivatives_match(well, NORMAL, 1500.0, tolerance=5e-4)

    @pytest.mark.parametrize(
        "scenario",
        [
            dict(kind="producer", bhp=1000.0),
            dict(kind="producer", bhp=1500.0, mode=ConnectionPressureMode.HELD_HEADS),
            dict(kind="injector", bhp=4000.0),
            dict(kind="injector", bhp=4000.0, injected=FluidPhase.GAS),
            dict(kind="producer", bhp=1500.0, d_factor=2e-6),
        ],
        ids=["producer", "hydrostatic", "water_injector", "gas_injector", "non_darcy"],
    )
    def test_derivatives_match_finite_differences(
        self,
        scenario: dict[str, ConnectionPressureMode | Number | str]
        | dict[str, FluidPhase | Number | str]
        | dict[str, Number | str],
    ) -> None:
        well = Well(**scenario)
        assert_derivatives_match(well, NORMAL, scenario["bhp"])

    @pytest.mark.parametrize("kind,bhp", [("producer", 2000.0), ("injector", 3000.0)])
    @pytest.mark.parametrize("hydraulic", [False, True])
    def test_crossflowing_connections_have_derivatives(
        self, kind: str, bhp: Number, hydraulic: bool
    ) -> None:
        options = dict(kind=kind, bhp=bhp)
        if hydraulic:
            options.update(
                mode=HELD_HEADS, tubing=homogeneous_wellbore(tubing_inner_diameter=0.25)
            )
        assert_derivatives_match(Well(**options), CROSSFLOW, bhp)

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    @pytest.mark.parametrize("bhp", [1800.0, 2100.0])
    def test_a_crossflowing_producer_has_derivatives_with_every_correlation(
        self, name: str, bhp: Number
    ) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        well = Well(kind="producer", bhp=bhp, mode=HELD_HEADS, tubing=wellbore)
        assert_derivatives_match(well, CROSSFLOW, bhp, tolerance=5e-4)

    @pytest.mark.parametrize(
        "scenario",
        [
            dict(mode=ConnectionPressureMode.HELD_HEADS),
            dict(mode=ConnectionPressureMode.UNIFORM_BHP, d_factor=2e-6),
            dict(mode=ConnectionPressureMode.HELD_HEADS, d_factor=2e-6),
        ],
        ids=["hydrostatic", "uniform_non_darcy", "hydrostatic_non_darcy"],
    )
    def test_a_crossflowing_producer_has_derivatives_without_a_wellbore_model(
        self, scenario: dict[str, typing.Any]
    ) -> None:
        assert_derivatives_match(Well(kind="producer", bhp=2000.0, **scenario), CROSSFLOW, 2000.0)

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    def test_a_crossflowing_producer_with_held_heads_has_derivatives(self, name: str) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        well = Well(
            kind="producer", bhp=2000.0, mode=ConnectionPressureMode.HELD_HEADS, tubing=wellbore
        )
        assert_derivatives_match(well, CROSSFLOW, 2000.0)

    @pytest.mark.parametrize("producing", [(0,), (1, 2), (0, 2)])
    def test_a_crossflowing_producer_with_rates_of_one_or_two_connections_has_derivatives(
        self, producing: tuple[int, ...]
    ) -> None:
        pressures = [1500.0, 2500.0, 3500.0]
        for index in range(3):
            pressures[index] = 3500.0 if index in producing else 1500.0
        state = (pressures, CROSSFLOW[1], CROSSFLOW[2])
        assert_derivatives_match(Well(kind="producer", bhp=2500.0), state, 2500.0)

    def test_a_crossflowing_producer_with_a_stream_that_cannot_be_split_has_derivatives(
        self,
    ) -> None:
        # Where the stream has no volume at a cell the split falls back to the forward rates'
        # proportions, and the derivatives hold them
        well = Well(kind="producer", bhp=2000.0)
        well.resolve(*CROSSFLOW, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert np.isfinite(derivatives.dq_dx).all()

    @pytest.mark.parametrize(
        ("state", "bhp", "options"),
        [
            (NORMAL, 1000.0, {}),
            (NORMAL, 1500.0, dict(mode=HELD_HEADS)),
            (CROSSFLOW, 2000.0, {}),
            (CROSSFLOW, 2000.0, dict(mode=HELD_HEADS)),
            (CROSSFLOW, 2000.0, dict(d_factor=2e-6)),
        ],
        ids=[
            "uniform",
            "hydrostatic",
            "crossflow",
            "crossflow_hydrostatic",
            "crossflow_non_darcy",
        ],
    )
    def test_a_producer_whose_gas_carries_water_has_derivatives_that_match_finite_differences(
        self,
        state: tuple[list[Number], list[Number], list[Number]],
        bhp: Number,
        options: dict[str, typing.Any],
    ) -> None:
        well = Well(kind="producer", bhp=bhp, water_vapor=True, **options)
        assert_derivatives_match(well, state, bhp)

    def test_producer_without_crossflow_has_no_derivative_on_a_reversed_connection(self) -> None:
        well = Well(kind="producer", bhp=2000.0, allows_crossflow=False)
        assert_derivatives_match(well, CROSSFLOW, 2000.0)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert not derivatives.dq_dx[0:3].any()

    @pytest.mark.parametrize(
        "kind,bhp,density", [("producer", 1500.0, 40.0), ("injector", 4000.0, 62.4)]
    )
    def test_tubing_head_pressure_derivatives_match_finite_differences(
        self, kind: str, bhp: Number, density: Number
    ) -> None:
        sample = SurfaceSample(
            density=density,
            viscosity=1.0,
            densities=PhaseValues(50.0, 62.4, 0.06),
            viscosities=PhaseValues(1.0, 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
        )
        well = Well(
            kind=kind,
            bhp=bhp,
            mode=HELD_HEADS,
            tubing=homogeneous_wellbore(tubing_inner_diameter=0.25),
            surface_sample=sample,
        )
        well.resolve(*NORMAL, bhp=bhp, derivatives=True, freeze_heads=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )

        def get_thp(
            state: list[FloatArray[OneDimension]]
            | tuple[list[Number], list[Number], list[Number]] = NORMAL,
            bhp: Number = bhp,
        ) -> Number:
            well.resolve(*state, bhp=bhp)
            return float(well.workspace.thps[0])

        step = 1e-5 * bhp
        np.testing.assert_allclose(
            derivatives.dthp_dbhp,
            (get_thp(bhp=bhp + step) - get_thp(bhp=bhp - step)) / (2 * step),
            rtol=1e-4,
        )
        steps = (0.5, 1e-4, 1e-4)
        for cell in range(3):
            for unknown in range(3):

                def at(shift: Number, cell: int = cell, unknown: int = unknown) -> Number:
                    shifted = [np.array(values, dtype=F64) for values in NORMAL]
                    shifted[unknown][cell] += shift
                    return get_thp(shifted)

                expected = (at(steps[unknown]) - at(-steps[unknown])) / (2 * steps[unknown])
                np.testing.assert_allclose(
                    derivatives.dthp_dx[cell, unknown], expected, rtol=1e-3, atol=1e-6
                )

    def test_well_totals_are_the_sum_of_its_connections(self) -> None:
        well = Well(kind="producer", bhp=1500.0)
        well.resolve(*NORMAL, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        expected = derivatives.dq_dx.reshape(3, 3, 3, 3).sum(axis=0)
        np.testing.assert_allclose(derivatives.dq_dx_well, expected.transpose(1, 0, 2))
        np.testing.assert_allclose(
            derivatives.dqs_dx_well,
            derivatives.dqs_dx.reshape(3, 3, 3, 3).sum(axis=0).transpose(1, 0, 2),
        )

    def test_a_well_shut_in_by_an_economic_limit_has_zero_derivatives(self) -> None:
        limit = EconomicLimit(
            quantity=EconomicQuantity.WATER_CUT,
            max_value=1e-4,
            workover_action=WorkoverAction.WELL,
        )
        well = Well(kind="producer", bhp=1000.0, limits=[limit])
        well.resolve(*NORMAL, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert well.workspace.economic_shutins[0] == 1
        assert not derivatives.dq_dx.any()
        assert not derivatives.dqs_dbhp.any()

    def test_injector_crossflow_takes_back_the_phase_it_injects_and_no_other(self) -> None:
        well = Well(kind="injector", bhp=3000.0)
        well.resolve(*CROSSFLOW)
        workspace = well.workspace
        assert workspace.connection_water_rates[2] < 0.0
        assert not workspace.connection_oil_rates.any()
        assert not workspace.connection_gas_rates.any()
        np.testing.assert_allclose(workspace.oil_rates[0], workspace.connection_oil_rates.sum())
        np.testing.assert_allclose(workspace.gas_rates[0], workspace.connection_gas_rates.sum())
        _, surface = well.get_rates(CROSSFLOW)
        np.testing.assert_allclose(
            [
                workspace.surface_oil_rates[0],
                workspace.surface_water_rates[0],
                workspace.surface_gas_rates[0],
            ],
            surface.sum(axis=0),
            rtol=1e-9,
        )

    @pytest.mark.parametrize("action", [WorkoverAction.NONE, WorkoverAction.WELL])
    def test_a_well_economic_limit_with_no_workover_action_does_not_shut_the_well(
        self, action: WorkoverAction
    ) -> None:
        limit = EconomicLimit(
            quantity=EconomicQuantity.WATER_CUT, max_value=0.2, workover_action=action
        )
        well = Well(kind="producer", bhp=1000.0, limits=[limit])
        well.resolve(*NORMAL)
        shut_in = action == WorkoverAction.WELL
        assert bool(well.workspace.economic_shutins[0]) is shut_in
        assert bool(well.workspace.surface_oil_rates[0] == 0.0) is shut_in


class TestOnlyBindingThp:
    """The tubing head pressure derivatives are read only for a well held to its tubing head pressure."""

    @staticmethod
    def make_well(*, held_to_thp: bool) -> Well:
        well = Well(
            kind="producer",
            bhp=1500.0,
            mode=HELD_HEADS,
            tubing=homogeneous_wellbore(tubing_inner_diameter=0.25),
            surface_sample=SURFACE,
        )
        if held_to_thp:
            set_control(well, ProducerControlModeTag.THP)
        return well

    @staticmethod
    def read(well: Well, *, only_binding_thp: bool) -> dict[str, FloatArray[OneDimension]]:
        well.resolve(*NORMAL, derivatives=True, only_binding_thp=only_binding_thp)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        return {
            name: np.array(getattr(derivatives, name))
            for name in (
                "dq_dx",
                "dqs_dx",
                "dq_dbhp",
                "dqs_dbhp",
                "dq_dx_well",
                "dqs_dx_well",
                "dq_dbhp_well",
                "dqs_dbhp_well",
                "dthp_dbhp",
                "dthp_dx",
            )
        }

    def test_a_well_not_held_to_its_thp_skips_them_and_changes_nothing_else(self) -> None:
        full = self.read(self.make_well(held_to_thp=False), only_binding_thp=False)
        gated = self.read(self.make_well(held_to_thp=False), only_binding_thp=True)
        assert np.isfinite(full["dthp_dx"]).all(), "the ungated well reports them"
        assert np.isnan(gated["dthp_dx"]).all() and np.isnan(gated["dthp_dbhp"])
        for name in full:
            if not name.startswith("dthp"):
                np.testing.assert_array_equal(gated[name], full[name], err_msg=name)

    def test_a_well_held_to_its_thp_has_them_either_way(self) -> None:
        full = self.read(self.make_well(held_to_thp=True), only_binding_thp=False)
        gated = self.read(self.make_well(held_to_thp=True), only_binding_thp=True)
        for name in full:
            np.testing.assert_array_equal(gated[name], full[name], err_msg=name)
