"""Tests for `bores.wells.runtime.states`."""

import typing

import numpy as np
import pytest

from bores.grids.factories.cartesian import make_cartesian_grid
from bores.types import FluidPhase, Orientation
from bores.wells.base import Wells
from bores.wells.controls import BHPLimit
from bores.wells.factories import make_injector, make_producer, make_well_controls, make_wells
from bores.wells.runtime.compile import (
    CompiledWellSystem,
    ProducerControlModeTag,
    compile_well_system,
)
from bores.wells.runtime.states import WellStatesBuilder, load_wells_states
from bores.wells.runtime.workspace import WellsWorkspace, build_wells_workspace


def build_resolved_system() -> tuple[Wells, CompiledWellSystem, WellsWorkspace]:
    """A producer with two connections and an injector with two, resolved to flowing rates."""
    grid = make_cartesian_grid(nx=2, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
    producer, producer_control = make_producer(
        "P1",
        surface_location=(25.0, 25.0),
        perforation_depths=(0.0, 100.0),
        target_rate=500.0,
        limits=[BHPLimit(min_value=500.0)],
    )
    injector, injector_control = make_injector(
        "I1",
        injected_phase=FluidPhase.WATER,
        surface_location=(75.0, 25.0),
        perforation_depths=(0.0, 100.0),
        target_rate=800.0,
    )
    wells = make_wells(producer, injector)
    compiled = compile_well_system(
        wells,
        make_well_controls(P1=producer_control, I1=injector_control),
        grid,
        permeabilities={orientation: np.full(6, 100.0) for orientation in Orientation},
    )
    count = compiled.perforations.well_offsets[-1]
    workspace = build_wells_workspace(
        n_wells=len(compiled.names),
        n_connections=int(count),
        well_offsets=compiled.perforations.well_offsets,
    )
    workspace.bhps[:] = [1500.0, 4500.0]
    workspace.oil_rates[:] = [-500.0, 0.0]
    workspace.water_rates[:] = [-20.0, 800.0]
    workspace.gas_rates[:] = [-300.0, 0.0]
    workspace.surface_oil_rates[:] = [-450.0, 0.0]
    workspace.surface_water_rates[:] = [-20.0, 800.0]
    workspace.surface_gas_rates[:] = [-300.0, 0.0]
    workspace.connection_pressures[:] = 2000.0
    workspace.connection_oil_rates[:] = 1.0
    workspace.connection_water_rates[:] = 2.0
    workspace.connection_gas_rates[:] = 3.0
    return wells, compiled, workspace


class TestWellStates:
    """The states of the wells that a resolve pass left in the workspace."""

    def test_a_flowing_well_reports_its_rates_pressures_and_connections_as_python_floats(
        self,
    ) -> None:
        wells, compiled, workspace = build_resolved_system()
        states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        producer = states.states["P1"]
        assert producer.is_open
        assert producer.bhp == 1500.0 and type(producer.bhp) is float
        assert producer.rates.oil == -500.0 and type(producer.rates.oil) is float
        assert len(producer.perforation_states) == 2
        assert {state.flowing_pressure for state in producer.perforation_states} == {2000.0}
        assert {state.rates.gas for state in producer.perforation_states} == {3.0}

    def test_a_well_not_resolved_this_pass_has_no_state(self) -> None:
        wells, compiled, workspace = build_resolved_system()
        workspace.bhps[1] = np.nan
        workspace.oil_rates[1] = np.nan
        states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        assert set(states.states) == {"P1"}

    def test_a_well_held_shut_by_an_economic_limit_has_a_state_without_connections(self) -> None:
        wells, compiled, workspace = build_resolved_system()
        workspace.economic_shutins[0] = 1
        states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        assert not states.states["P1"].is_open
        assert states.states["P1"].perforation_states == ()

    def test_a_well_an_economic_limit_shut_after_it_was_resolved_is_reported_shut(self) -> None:
        """The limit's flag is cleared once the well's open status is `SHUT`, and the rates stay."""
        from bores.wells.base import CompletionStatus

        wells, compiled, workspace = build_resolved_system()
        compiled.set_open_status(well_row=0, status=CompletionStatus.SHUT)
        assert not workspace.economic_shutins.any()
        states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        assert not states.states["P1"].is_open
        assert states.states["P1"].perforation_states == ()
        assert states.states["I1"].is_open

    def test_a_connection_without_a_flowing_pressure_is_not_reported(self) -> None:
        wells, compiled, workspace = build_resolved_system()
        workspace.connection_pressures[0] = np.nan
        states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        assert len(states.states["P1"].perforation_states) == 1

    def test_a_control_that_cannot_be_described_leaves_the_rates_and_warns(self) -> None:
        wells, compiled, workspace = build_resolved_system()
        controls = compiled.controls
        controls.control_modes[0] = ProducerControlModeTag.BHP
        controls.target_bhps[0] = np.nan
        with pytest.warns(UserWarning, match="P1"):
            states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        producer = states.states["P1"]
        assert producer.active_control is None
        assert producer.rates.oil == -500.0
        assert states.states["I1"].active_control is not None

    def test_a_limit_that_cannot_be_described_is_reported_as_none_and_warns(self) -> None:
        wells, compiled, workspace = build_resolved_system()
        limits = compiled.controls.limits
        row = int(limits.well_offsets[0])
        limits.min_values[row] = 1000.0
        limits.max_values[row] = 500.0
        workspace.active_limit_rows[0] = row
        with pytest.warns(UserWarning, match="P1"):
            states = load_wells_states(wells=wells, compiled_system=compiled, workspace=workspace)
        assert states.states["P1"].active_limit is None
        assert states.states["P1"].bhp == 1500.0


class TestWellStatesBuilder:
    """A builder shares what did not change between its states, and never changes a state it gave."""

    @staticmethod
    def make_builder() -> tuple[WellStatesBuilder, CompiledWellSystem, WellsWorkspace]:
        wells, compiled, workspace = build_resolved_system()
        builder = WellStatesBuilder(wells=wells, compiled_system=compiled, workspace=workspace)
        return builder, compiled, workspace

    def test_what_did_not_change_is_the_same_object_in_the_next_state(self) -> None:
        builder, _, _ = self.make_builder()
        first = builder.build()
        second = builder.build()
        for name in ("P1", "I1"):
            assert second.states[name].active_control is first.states[name].active_control
            assert (
                second.states[name].perforation_states[0].perforation
                is first.states[name].perforation_states[0].perforation
            )

    @pytest.mark.parametrize("change", ["target", "limit", "skin", "connection_factor"])
    def test_a_changed_row_shows_in_the_next_state_only(self, change: str) -> None:
        builder, compiled, _ = self.make_builder()
        first = builder.build()
        limits = compiled.controls.limits
        perforations = compiled.perforations
        if change == "target":
            compiled.controls.target_rates[0] = 300.0
        elif change == "limit":
            limits.min_values[int(limits.well_offsets[0])] = 700.0
        elif change == "skin":
            perforations.skins[0] = 3.5
        else:
            perforations.well_indices[0] *= 2.0
        second = builder.build()

        before, after = first.states["P1"], second.states["P1"]
        if change == "target":
            assert before.active_control.target_rate == pytest.approx(500.0)
            assert after.active_control.target_rate == pytest.approx(300.0)
        elif change == "limit":
            assert before.active_control.limits[0].min_value == pytest.approx(500.0)
            assert after.active_control.limits[0].min_value == pytest.approx(700.0)
        elif change == "skin":
            assert before.perforation_states[0].perforation.skin != 3.5
            assert after.perforation_states[0].perforation.skin == 3.5
        else:
            assert (
                after.perforation_states[0].perforation.connection_factor_override
                == perforations.well_indices[0]
            )
        # The well that did not change keeps its objects
        assert second.states["I1"].active_control is first.states["I1"].active_control

    def test_a_state_does_not_change_when_the_workspace_does(self) -> None:
        builder, compiled, workspace = self.make_builder()
        first = builder.build()
        producer = first.states["P1"]
        kept = (
            producer.bhp,
            producer.rates.oil,
            producer.perforation_states[0].rates.gas,
            producer.active_control.target_rate,
        )
        workspace.bhps[:] = 1.0
        workspace.oil_rates[:] = 2.0
        workspace.connection_gas_rates[:] = 4.0
        compiled.controls.target_rates[0] = 1.0
        builder.build()
        assert kept == (
            producer.bhp,
            producer.rates.oil,
            producer.perforation_states[0].rates.gas,
            producer.active_control.target_rate,
        )

    def test_a_failed_build_is_followed_by_a_correct_one(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import bores.wells.runtime.states as states

        builder, compiled, _ = self.make_builder()
        builder.build()
        compiled.controls.target_rates[0] = 300.0

        def fail(**_: typing.Any) -> None:
            raise MemoryError

        with monkeypatch.context() as patched:
            patched.setattr(states, "WellState", fail)
            with pytest.raises(MemoryError):
                builder.build()
        recovered = builder.build()
        assert recovered.states["P1"].active_control.target_rate == pytest.approx(300.0)
