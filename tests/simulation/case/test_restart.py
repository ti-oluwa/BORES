"""Tests for starting a case from a step of a restart file."""

import warnings
from pathlib import Path

import numpy as np
import pytest

from bores.deck.file import DeckFile
from bores.errors import CaseLoadError, SimulationCaseError, ValidationError
from bores.outputs.records import RecordFile
from bores.outputs.restart import RestartFile, RestartPoint
from bores.outputs.run import OutputPlan
from bores.outputs.summary import SummaryFile
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.deck import load_case
from tests.factories import SPE1_DECK

MIDDLE = 3
"""The report step the runs restart from, of six."""


def read_deck_text() -> str:
    """SPE1 with six months of report steps."""
    text = SPE1_DECK.read_text(encoding="utf-8")
    start = text.index("\nTSTEP")
    return text[:start] + "\nTSTEP\n31 28 31 30 31 30 /\n\nEND\n"


def load(deck: Path, **changes: object) -> SimulationCase:
    """
    The case with steps of at most 2 days, so that a run through and a restarted one differ by
    what the restart loses and not by the steps they take.
    """
    case = load_case(DeckFile(deck, encoding="utf-8"), temperature=200.0, **changes)  # type: ignore[arg-type]
    return case.update(
        runspec=lambda runspec: runspec.update(
            timer=lambda timer: (
                timer and timer.update(initial_step_size=2.0, maximum_step_size=2.0)
            )
        )
    )


def run_to_end(case: SimulationCase, **options: object) -> tuple[object, object]:
    """The first and last states of a run."""
    states = [u.state for u in case.run(yield_states=True, **options)]  # type: ignore[call-overload]
    return states[0], states[-1]


@pytest.fixture(scope="module")
def full(tmp_path_factory: pytest.TempPathFactory) -> dict:
    """The run through, with its restart file."""
    directory = tmp_path_factory.mktemp("restart")
    deck = directory / "CASE.DATA"
    deck.write_text(read_deck_text(), encoding="utf-8")
    states = {
        round(float(u.state.time), 3): u.state.reservoir
        for u in load(deck).run(yield_states=True, outputs=directory / "out")
    }
    path = next((directory / "out").glob("*.UNRST"))
    with RestartFile(path) as file:
        times = {
            int(step): round(float(time), 3)
            for step, time in zip(file.sequences, file.times, strict=True)
        }

    return {"directory": directory, "deck": deck, "path": path, "states": states, "times": times}


def plan(directory: Path, **options: object) -> OutputPlan:
    return OutputPlan(directory=directory, name="CASE", **options)  # type: ignore[arg-type]


def count_records(path: Path, keyword: str) -> int:
    with RecordFile(path) as file:
        return file.entries.positions(keyword).shape[0]


def read_last_vectors(directory: Path) -> np.ndarray:
    with SummaryFile(directory / "CASE.SMSPEC") as file:
        return np.array([file.read(key)[1][-1] for key in file.keys])


def assert_close(first: object, second: object) -> None:
    np.testing.assert_allclose(first.pressure, second.pressure, rtol=1e-4)  # type: ignore[attr-defined]
    np.testing.assert_allclose(first.gas_saturation, second.gas_saturation, atol=2e-3)  # type: ignore[attr-defined]
    np.testing.assert_allclose(first.solution_gor, second.solution_gor, rtol=1e-3)  # type: ignore[attr-defined]


class TestStartFromRestart:
    def test_restarted_run_ends_where_the_full_run_does(self, full: dict) -> None:
        case = load(full["deck"], restart=RestartPoint(full["path"], MIDDLE))

        first, last = run_to_end(case)

        assert first.time == pytest.approx(full["times"][MIDDLE])
        assert_close(first.reservoir, full["states"][full["times"][MIDDLE]])
        assert_close(last.reservoir, full["states"][max(full["states"])])

    def test_a_solved_state_is_not_reported_as_inconsistent(self, full: dict) -> None:
        # SPE1 holds gas back from the oil (`DRSDT 0`), which its starting data never would
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*bubble point")
            load(full["deck"], restart=RestartPoint(full["path"], MIDDLE))

    def test_run_takes_the_path_of_a_restart_file(self, full: dict) -> None:
        case = load(full["deck"])
        first, last = run_to_end(case, restart=RestartPoint(full["path"], MIDDLE))

        assert first.time == pytest.approx(full["times"][MIDDLE])
        assert_close(last.reservoir, full["states"][max(full["states"])])
        assert case.has_run

    def test_run_takes_the_path_as_text_and_starts_at_the_last_step(self, full: dict) -> None:
        # The file of a run that stopped at the middle step
        stopped = full["directory"] / "stopped"
        case = load(full["deck"])
        for update in case.run(yield_states=True, outputs=stopped):
            if update.state.time >= full["times"][MIDDLE] - 1e-6:
                break

        path = next(stopped.glob("*.UNRST"))
        first, last = run_to_end(load(full["deck"]), restart=str(path))

        assert first.time == pytest.approx(full["times"][MIDDLE])
        assert_close(last.reservoir, full["states"][max(full["states"])])

    def test_checkpoint_of_a_restarted_run_continues_it_exactly(self, full: dict) -> None:
        restart = RestartPoint(full["path"], MIDDLE)
        _, reference = run_to_end(load(full["deck"], restart=restart))
        run = load(full["deck"], restart=restart).run(yield_states=True)
        for update in run:
            if update.state.time >= full["times"][MIDDLE] + 30.0:
                checkpoint = update.summary.capture_checkpoint()
                break

        run.close()  # type: ignore[union-attr]
        _, last = run_to_end(load(full["deck"], restart=restart), restart=checkpoint)

        np.testing.assert_array_equal(last.reservoir.pressure, reference.reservoir.pressure)  # type: ignore[attr-defined]

    @pytest.mark.parametrize("unified", [True, False])
    def test_earlier_result_files_are_continued(self, full: dict, unified: bool) -> None:
        whole = full["directory"] / f"whole-{unified}"
        again = full["directory"] / f"again-{unified}"
        for directory in (whole, again):
            list(load(full["deck"]).run(outputs=plan(directory, unified=unified)))

        restart = RestartPoint(full["path"], MIDDLE)
        list(load(full["deck"], restart=restart).run(outputs=plan(again, unified=unified)))

        for pattern, keyword in (("*.UNSMRY", "PARAMS"), ("*.UNRST", "SEQNUM")):
            if unified:
                expected, got = (next(d.glob(pattern)) for d in (whole, again))
                assert count_records(got, keyword) == count_records(expected, keyword)

        if unified:
            expected, got = (read_last_vectors(d) for d in (whole, again))
            np.testing.assert_allclose(got, expected, rtol=1e-3, atol=1e-3)
        else:
            assert sorted(p.name for p in again.iterdir()) == sorted(
                p.name for p in whole.iterdir()
            )

    def test_earlier_files_of_another_start_date_are_refused(self, full: dict) -> None:
        directory = full["directory"] / "other"
        list(load(full["deck"]).run(outputs=plan(directory)))
        deck = full["directory"] / "LATER.DATA"
        deck.write_text(
            full["deck"].read_text(encoding="utf-8").replace("1 'JAN' 2015", "1 'FEB' 2015"),
            encoding="utf-8",
        )
        case = load(deck, restart=RestartPoint(full["path"], MIDDLE))

        with pytest.raises(SimulationCaseError, match="start date"):
            list(case.run(outputs=plan(directory)))

    def test_well_totals_carry_on(self, full: dict) -> None:
        totals = []
        for restart in (None, RestartPoint(full["path"], MIDDLE)):
            case = load(full["deck"], restart=restart)
            summary = list(case.run(outputs=full["directory"] / f"totals-{restart is None}"))[-1]
            assert summary.steps
            path = next((full["directory"] / f"totals-{restart is None}").glob("*.UNRST"))
            with RestartFile(path) as file:
                totals.append(file.read("XWEL", group=len(file) - 1))

        np.testing.assert_allclose(totals[1][18:21], totals[0][18:21], rtol=1e-3)

    def test_deck_restart_record_reads_the_file_beside_the_deck(self, full: dict) -> None:
        text = read_deck_text()
        solution, summary = text.index("\nSOLUTION"), text.index("\nSUMMARY")
        root = full["path"].stem
        (full["directory"] / full["path"].name).write_bytes(full["path"].read_bytes())
        deck = full["directory"] / "AGAIN.DATA"
        deck.write_text(
            f"{text[:solution]}\nSOLUTION\nRESTART\n '{root}' {MIDDLE} /\n{text[summary:]}".replace(
                "\nSCHEDULE", "\nSCHEDULE\nSKIPREST"
            ),
            encoding="utf-8",
        )

        first, last = run_to_end(load(deck))

        assert first.time == pytest.approx(full["times"][MIDDLE])
        assert_close(last.reservoir, full["states"][max(full["states"])])

    def test_deck_restart_without_skiprest_counts_tstep_from_the_restart(self, full: dict) -> None:
        text = read_deck_text()
        solution, summary = text.index("\nSOLUTION"), text.index("\nSUMMARY")
        root = full["path"].stem
        (full["directory"] / full["path"].name).write_bytes(full["path"].read_bytes())
        deck = full["directory"] / "ONWARD.DATA"
        # Only the three months that follow the restart
        deck.write_text(
            f"{text[:solution]}\nSOLUTION\nRESTART\n '{root}' {MIDDLE} /\n{text[summary:]}".replace(
                "31 28 31 30 31 30 /", "30 31 30 /"
            ),
            encoding="utf-8",
        )
        case = load(deck)
        directory = full["directory"] / "onward"

        states = [u.state for u in case.run(yield_states=True, outputs=plan(directory))]

        assert states[0].time == pytest.approx(full["times"][MIDDLE])
        assert states[-1].time == pytest.approx(max(full["states"]))
        assert_close(states[-1].reservoir, full["states"][max(full["states"])])
        with RestartFile(directory / "CASE.UNRST") as file:
            assert file.sequences[-1] == 2 * MIDDLE

    def test_missing_step_is_refused(self, full: dict) -> None:
        with pytest.raises(ValidationError, match="no report step 40"):
            next(load(full["deck"]).run(restart=RestartPoint(full["path"], 40)))

    def test_initial_state_and_restart_together_are_refused(self, full: dict) -> None:
        case = load(full["deck"])

        with pytest.raises(CaseLoadError, match="Give one"):
            load(full["deck"], initial_state=case.initial_state, restart=full["path"])
