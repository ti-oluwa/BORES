import argparse
import logging
import shutil
import sys
from pathlib import Path

import numpy as np

import bores
from bores.deck import DeckFile
from bores.simulation.case import SimulationCase
from bores.simulation.ensemble import SchedulerOptions
from bores.simulation.ensemble.observers import EnsembleInfo, EnsembleObserver, MemberProgress
from bores.simulation.ensemble.results.base import EnsembleEvent, EnsembleSummary, MemberResult
from bores.simulation.monitoring.reports import StepReport

ROOT = Path(__file__).resolve().parent.parent
SPE1 = ROOT / "data" / "SPE1CASE1.DATA"
SPE3 = ROOT / "data" / "SPE3CASE1.DATA"
SPE9 = ROOT / "data" / "spe9" / "SPE9_CP.DATA"
RESULTS = ROOT / "results" / "ensemble_demo"

STATE_STEP_INTERVAL = 25
"""A model state is stored every this many steps."""


def build_case(*, temperature: float, newton_tolerance: float) -> SimulationCase:
    """
    Builds the SPE3 case of one member.

    A function that makes members' cases has to be at the top level of a module, so that a worker
    process can import it. It is called with the member's `parameters` as keyword arguments.

    :param temperature: Reservoir temperature of the member.
    :param newton_tolerance: Newton tolerance of the member.
    :returns: The case, with its Newton tolerance set.
    """
    case = SimulationCase.from_deck(DeckFile(SPE3, encoding="utf-8"), temperature=temperature)
    return case.update(
        runspec=lambda runspec: runspec.update(
            newton_options=lambda options: options.update(newton_tolerance=newton_tolerance)
        )
    )


def keep_every_nth_step(report: StepReport) -> bool:
    """
    Says whether the model state of a step is made and stored.

    A function that goes to a worker process has to be at the top level of a module.

    :param report: The report of the step.
    :returns: `True` for every `STATE_STEP_INTERVAL`th step, and the first.
    """
    return report.step == 0 or report.step % STATE_STEP_INTERVAL == 0


class EnsembleNotes(EnsembleObserver):
    """Prints what happens to the ensemble, in the process that runs it."""

    def on_ensemble_start(self, info: EnsembleInfo) -> None:
        print(
            f"[ensemble] {info.name}: {len(info.member_ids)} members "
            f"({len(info.resumed_ids)} already finished), {info.executor} executor, "
            f"{info.worker_count} workers"
        )

    def on_member_progress(self, progress: MemberProgress) -> None:
        # Called at most every `progress_interval` seconds for each member.
        if progress.rejections and progress.report.step % 50 == 0:
            print(
                f"[ensemble] {progress.member} step {progress.report.step}: "
                f"{progress.rejections} steps refused so far"
            )

    def on_member_end(self, result: MemberResult) -> None:
        print(
            f"[ensemble] {result.id}: {result.status.value} in {result.wall_time:.1f} s, "
            f"{result.state_count} states stored"
        )

    def on_ensemble_end(self, summary: EnsembleSummary, error: BaseException | None) -> None:
        print(
            f"[ensemble] done in {summary.wall_time:.1f} s: {len(summary.finished)} finished, "
            f"{len(summary.failed)} failed, {len(summary.stopped)} stopped"
        )
        if error is not None:
            print(f"[ensemble] ended by {type(error).__name__}: {error}")


def build_members() -> list[bores.Member]:
    """
    Makes the members: a baseline, a Latin hypercube over two parameters, a deck and a case.

    :returns: The members, in the order they are given. A higher priority starts first.
    """
    parameters = bores.sample_latin_hypercube(
        {"temperature": (180.0, 220.0), "newton_tolerance": (1e-3, 1e-2)}, count=6, seed=42
    )
    members = [
        bores.Member(
            id="baseline",
            case=build_case,
            parameters={"temperature": 200.0, "newton_tolerance": 1e-3},
            priority=10,
        )
    ]
    members += [
        bores.Member(id=f"lhs-{index:02d}", case=build_case, parameters=values)
        for index, values in enumerate(parameters)
    ]
    # A deck needs no function: a worker reads it itself. SPE9 is the largest member, so it
    # starts early (a higher priority starts first).
    members.append(
        bores.Member(
            id="spe9",
            case=bores.DeckMember(deck=SPE9, encoding="utf-8", temperature=200.0),
            priority=5,
        )
    )
    members.append(
        bores.Member(
            id="spe1", case=bores.DeckMember(deck=SPE1, encoding="utf-8", temperature=200.0)
        )
    )
    # A case that is built here is sent to a worker as it is, which costs more than a function.
    prebuilt = SimulationCase.from_deck(DeckFile(SPE3, encoding="utf-8"), temperature=200.0)
    members.append(bores.Member(id="prebuilt", case=prebuilt, parameters={"temperature": 200.0}))
    return members


def report_results(summary: EnsembleSummary) -> None:
    """
    Prints what the ensemble left: the table, the failures, and each member's history and states.

    :param summary: The summary of the ended ensemble.
    """
    print("\n=== Members ===")
    print(summary.as_dataframe().to_string())

    if summary.failed:
        print("\n=== Failures ===")
        print(summary.describe_failures())

    for member_id in summary.finished:
        result = summary.results[member_id]
        print(f"\n=== {member_id} ===")
        print(f"wall time {result.wall_time:.1f} s, peak memory {result.peak_memory} bytes")
        history = result.load_history()
        print(history.describe())

        if result.state_count:
            states = result.load_states()
            print(
                f"{states.count} states, steps {states.steps[:5]}..., last at {states.times[-1]}"
            )
            latest = states.load_latest()
            print(f"latest state: {type(latest).__name__}")


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """
    Reads the command line.

    :param arguments: The arguments to read, `sys.argv` if not given.
    :returns: The values read.
    """
    parser = argparse.ArgumentParser(description="Runs an ensemble of SPE cases.")
    parser.add_argument(
        "--fresh",
        action="store_true",
        help=(
            f"Delete {RESULTS} first, so that every member runs again. Without it, the members "
            "that finished in an earlier run are read from there, and only the others run."
        ),
    )
    return parser.parse_args(arguments)


def main(arguments: list[str] | None = None) -> None:
    """
    Runs the ensemble and reports on it.

    :param arguments: The command line, `sys.argv` if not given.
    """
    options = parse_arguments(arguments)
    logging.getLogger("bores").setLevel(logging.WARNING)
    if options.fresh and RESULTS.exists():
        shutil.rmtree(RESULTS)
        print(f"Deleted {RESULTS}.", file=sys.stderr)

    ensemble = bores.Ensemble(
        build_members(),
        name="ensemble_demo",
        executor="process",
        worker_count=2,
        thread_count=4,
        memory_budget=8 * 1024**3,
        maximum_failures=3,
        member_timeout=3600.0,
        progress_interval=1.0,
        scheduler_options=SchedulerOptions(retries=1, backoff=2.0),
        output=bores.EnsembleOutput(
            directory=RESULTS,
            resume=True,  # a rerun takes the members that finished from the directory
            history=True,
            states=bores.StateOutput(
                select=keep_every_nth_step,
                format="zarr",
                dtype=np.float32,
            ),
        ),
    )

    summary = None
    for update in bores.run(
        ensemble,
        display="panel",
        observers=[EnsembleNotes()],
        metrics=[bores.peak_rss, bores.process_rss],
        newton_options=bores.NewtonOptions(linear_tolerance=1e-7, relaxed_newton_tolerance=1e-2),
        # member_observers=lambda member_id: [bores.LogObserver(every=50)],  # in each worker
    ):
        if update.event is EnsembleEvent.STATE_SAVED:
            continue
        if update.event is EnsembleEvent.ENSEMBLE_ENDED:
            summary = update.summary

    if summary is not None:
        report_results(summary)


if __name__ == "__main__":
    # A script that uses worker processes needs this guard.
    main()
