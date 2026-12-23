"""Tests for `bores.simulation.ensemble.base`."""

import functools
import typing

import pytest

import bores.simulation.ensemble.run as ensemble_run
from bores.errors import ValidationError
from bores.simulation.control import RunGroup, RunHandle
from bores.simulation.ensemble.base import EXIT_TIMEOUT, GROWTH_LIMIT, LOW_MEMORY, Ensemble
from bores.simulation.ensemble.members import Member, count_active_cells, estimate_memory
from bores.simulation.ensemble.observers import EnsembleObserver
from bores.simulation.ensemble.resources.planning import (
    DEFAULT_MEMORY_FRACTION,
    MEMORY_PER_CELL,
    SERIAL_ROW_LIMIT,
    WORKER_MEMORY_FLOOR,
)
from bores.simulation.ensemble.results.files import EnsembleOutput
from bores.simulation.monitoring.history import HistoryObserver
from bores.simulation.monitoring.metrics import Metric
from bores.simulation.run import run
from bores.types import Integer, Number
from tests.simulation.ensemble.factories import make_ensemble
from tests.simulation.factories import build_case, compute_step, drain
from tests.solvers.factories import make_tiny_case


class TestWorkerSettings:
    """The limits of worker processes are settings of the ensemble."""

    def test_they_default_to_the_constants(self) -> None:
        ensemble = make_ensemble("a")
        assert (ensemble.growth_limit, ensemble.low_memory, ensemble.exit_timeout) == (
            GROWTH_LIMIT,
            LOW_MEMORY,
            EXIT_TIMEOUT,
        )

    def test_the_memory_settings_default_to_the_constants(self) -> None:
        ensemble = make_ensemble("a")
        assert (
            ensemble.worker_memory_floor,
            ensemble.memory_per_cell,
            ensemble.serial_row_limit,
            ensemble.memory_fraction,
        ) == (WORKER_MEMORY_FLOOR, MEMORY_PER_CELL, SERIAL_ROW_LIMIT, DEFAULT_MEMORY_FRACTION)

    def test_the_estimate_of_a_member_follows_the_settings(self) -> None:
        member = Member(id="a", case=build_case())
        cells = count_active_cells(member.case)
        assert estimate_memory(member) == WORKER_MEMORY_FLOOR + MEMORY_PER_CELL * cells
        assert estimate_memory(member, worker_floor=10, memory_per_cell=2) == 10 + 2 * cells

    def test_the_scheduler_gets_the_estimates_of_the_ensembles_settings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        seen: list[Integer] = []
        monkeypatch.setattr(
            ensemble_run.Scheduler,
            "set_default_memory",
            lambda self, *, memory: seen.append(memory),
        )
        drain(make_ensemble("a", worker_memory_floor=12345, memory_per_cell=0))
        assert seen[0] == 12345

    @pytest.mark.parametrize(
        ("setting", "value"),
        [
            ("worker_memory_floor", 0),
            ("memory_per_cell", -1),
            ("serial_row_limit", -1),
            ("memory_fraction", 0),
            ("memory_fraction", 1.1),
            ("growth_limit", 0.9),
            ("low_memory", -1),
            ("exit_timeout", 0),
            ("exit_timeout", -1.0),
        ],
    )
    def test_a_value_out_of_range_is_refused(self, setting: str, value: Number) -> None:
        with pytest.raises(ValidationError, match=setting):
            make_ensemble("a", **{setting: value})


class TestEnsembleChecks:
    """What makes no sense is refused before anything runs."""

    def test_members_without_an_id_are_numbered(self) -> None:
        ensemble = Ensemble([build_case, Member(id="named", case=build_case), "deck.DATA"])
        assert ensemble.member_ids == ("0", "named", "2")

    @pytest.mark.parametrize(
        ("members", "message"),
        [
            ([], "at least one"),
            ("deck.DATA", "Put it in a list"),
            (4, "Put it in a list"),
            ([4], "must be a `SimulationCase`"),
            ([Member(id="a", case=build_case), Member(id="A", case=build_case)], "unique"),
            ([Member(id="1", case=build_case), build_case], "unique"),
        ],
    )
    def test_wrong_members_are_refused(self, members: typing.Any, message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            Ensemble(members)

    @pytest.mark.parametrize("id", ["", "a/b", "..", ".hidden", "-x", "a b", "end."])
    def test_an_id_that_cannot_name_a_directory_is_refused(self, id: str) -> None:
        with pytest.raises(ValidationError, match="not valid"):
            Member(id=id, case=build_case)

    def test_resuming_needs_a_directory(self) -> None:
        with pytest.raises(ValidationError, match="directory"):
            EnsembleOutput(resume=True)

    @pytest.mark.parametrize(
        ("options", "message"),
        [
            ({"yield_states": True}, "yields no states"),
            ({"handle": RunHandle()}, "group"),
            ({"observers": [HistoryObserver()]}, "member_observers"),
            ({"display": "chart"}, "display"),
            (
                {"metrics": [Metric(name="same", compute=compute_step)] * 2},
                "Metric names must be unique",
            ),
        ],
    )
    def test_arguments_an_ensemble_cannot_use_are_refused(
        self, options: dict[str, typing.Any], message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            run([build_case], **options)

    @pytest.mark.parametrize(
        "options",
        [
            {"group": RunGroup()},
            {"member_observers": functools.partial(list)},
            {"observers": [EnsembleObserver()]},
        ],
    )
    def test_arguments_for_an_ensemble_are_refused_for_one_case(
        self, options: dict[str, typing.Any]
    ) -> None:
        case, _, _ = make_tiny_case(name="three_phase")
        with pytest.raises(ValidationError):
            run(case, **options)
