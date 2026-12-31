"""Tests for `bores.reservoir.schedule`."""

import warnings

import numpy as np
import pytest

import bores.solvers.workspace as solver_workspace
from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.run import run_case
from bores.simulation.run import run
from tests.factories import DEAD_OIL_WATER_DECK

CUT_TIME = 5.0
"""Day the multiplier between the two regions goes to zero."""


def make_case(*, records: str) -> SimulationCase:
    """The dead oil and water deck, split into a region with the injector and one with the producer."""
    text = DEAD_OIL_WATER_DECK.replace("PORO\n", "MULTNUM\n   1 1 2 2 1 1 2 2 /\nPORO\n", 1)
    text = text.replace("TSTEP\n   10*1 /", f"TSTEP\n   5*1 /\n{records}TSTEP\n   5*1 /")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(DeckFile(text, encoding="utf-8"), temperature=200.0)


class TestRegionMultipliersInTheSchedule:
    """A `MULTREGT` in the `SCHEDULE` section takes effect from the date it is written at."""

    def test_flow_between_regions_stops_from_the_date_and_the_run_still_balances(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        held: dict[str, object] = {}
        build = solver_workspace.build_solver_workspace

        def capture(**arguments: object) -> object:
            held["workspace"] = build(**arguments)
            return held["workspace"]

        for module in list(__import__("sys").modules.values()):
            if getattr(module, "build_solver_workspace", None) is build:
                monkeypatch.setattr(module, "build_solver_workspace", capture)

        case = make_case(records="MULTREGT\n   1 2 0 /\n/\n")
        crossing: list[tuple[float, float]] = []
        summary = None
        for update in run(case, yield_states=True):
            connections = held["workspace"].topology.connections  # type: ignore[attr-defined]
            rows = connections.rows
            between = rows[:, 0] != rows[:, 1]
            regions = np.array([1, 1, 2, 2, 1, 1, 2, 2])
            row_to_cell = held["workspace"].topology.active.row_to_cell  # type: ignore[attr-defined]
            crosses = between & (
                regions[row_to_cell[rows[:, 0]]] != regions[row_to_cell[rows[:, 1]]]
            )
            crossing.append((
                update.state.time,
                float(connections.transmissibility[crosses].sum()),
            ))
            summary = update.summary

        before = [flow for time, flow in crossing if time < CUT_TIME]
        after = [flow for time, flow in crossing if time > CUT_TIME]
        assert min(before) > 0.0
        assert max(after) == 0.0
        assert summary is not None
        assert summary.maximum_mass_balance_error < 1e-6


class TestRegionMultipliersUnderRestart:
    """A run restarted from a checkpoint has the multipliers a continuous run has at that time."""

    @staticmethod
    def finish(*, restart: RunCheckpoint | None = None, at_time: float | None = None):
        """
        Runs to the end, or to the first step at or after `at_time` and returns the checkpoint taken there.

        :returns: The checkpoint, or the end pressure, water saturation and the interior
            transmissibilities of the reservoir the run left.
        """
        case = make_case(records="MULTREGT\n   1 2 0 /\n/\n")
        last = None
        for update in run_case(case, yield_states=True, restart=restart):
            last = update
            summary = update.summary
            if at_time is not None and summary.time >= at_time:
                assert summary.capture_checkpoint is not None
                return summary.capture_checkpoint()
        assert last is not None
        return (
            np.array(last.state.reservoir.pressure),
            np.array(last.state.reservoir.water_saturation),
            np.array(case.model.reservoir.transmissibilities.interior),
        )

    @pytest.mark.parametrize("checkpoint_time", [3.0, 8.0])
    def test_a_restart_before_or_after_the_date_equals_the_continuous_run(
        self, checkpoint_time: float
    ) -> None:
        pressure, water, transmissibility = self.finish()
        checkpoint = self.finish(at_time=checkpoint_time)
        assert checkpoint.time >= checkpoint_time
        restarted_pressure, restarted_water, restarted_transmissibility = self.finish(
            restart=checkpoint
        )
        np.testing.assert_array_equal(restarted_pressure, pressure)
        np.testing.assert_array_equal(restarted_water, water)
        # Without the multipliers in force at the checkpoint the reservoir of a restart after the
        # date is left with those of the start
        np.testing.assert_array_equal(restarted_transmissibility, transmissibility)
