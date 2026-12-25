"""
Runs one deck with a live panel and reports on the run.

    python examples/case.py                       # SPE1
    python examples/case.py data/SPE3CASE1.DATA --temperature 200
    python examples/case.py data/spe9/SPE9_CP.DATA --display bar --log-dir logs

A run that fails still prints what it did until it failed, and a run that is interrupted (Ctrl-C)
prints its history so far.
"""

import argparse
import sys
from pathlib import Path

import bores
from bores.deck import DeckFile
from bores.errors import SimulationCaseError
from bores.simulation.case import SimulationCase
from bores.simulation.case.results import RunSummary
from bores.simulation.monitoring.history import HistoryObserver

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DECK = ROOT / "data" / "SPE1CASE1.DATA"
DEFAULT_TEMPERATURE = 200.0
DEFAULT_NEWTON_TOLERANCE = 1e-3
DEFAULT_LINEAR_TOLERANCE = 1e-7
DEFAULT_RELAXED_NEWTON_TOLERANCE = 1e-2
DISPLAYS = ("panel", "bar", "log", "none")


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """
    Reads the command line.

    :param arguments: The arguments to read, `sys.argv` if not given.
    :returns: The values read.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument(
        "deck", nargs="?", type=Path, default=DEFAULT_DECK, help="The deck to run."
    )
    parser.add_argument("--encoding", default="utf-8", help="Encoding of the deck file.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument("--newton-tolerance", type=float, default=DEFAULT_NEWTON_TOLERANCE)
    parser.add_argument("--linear-tolerance", type=float, default=DEFAULT_LINEAR_TOLERANCE)
    parser.add_argument(
        "--relaxed-newton-tolerance", type=float, default=DEFAULT_RELAXED_NEWTON_TOLERANCE
    )
    parser.add_argument("--display", choices=DISPLAYS, default="panel")
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Write the logs of the wells and the warnings of the run to files in this directory.",
    )
    return parser.parse_args(arguments)


def configure_logs(log_dir: Path | None) -> None:
    """
    Sends the logs to files if a directory is given, and keeps them on the terminal.

    :param log_dir: The directory for the log files, made if it is missing. `None` for none.
    """
    if log_dir is None:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    bores.configure_logging(
        level="INFO",
        sinks={
            "bores.wells*": str(log_dir / "wells.log"),
            "level>=WARNING": str(log_dir / "problems.log"),
            "*": "stderr",
        },
        background=True,
    )


def report(history: HistoryObserver, summary: RunSummary | None) -> None:
    """
    Prints what a run did, whatever way it ended.

    :param history: The history of the run.
    :param summary: The summary of the run, `None` if there is none.
    """
    print(history.describe())
    if summary is not None and summary.report is not None:
        print(summary.report.as_dataframe().tail())
    else:
        print("No summary report.")
    try:
        print(history.wells_table().tail())
    except Exception as error:  # A run without wells, or one that stopped before any step.
        print(f"No wells table: {error}")


def main(arguments: list[str] | None = None) -> int:
    """
    Loads the deck, runs it and reports on it.

    :param arguments: The command line, `sys.argv` if not given.
    :returns: The exit code: `0` for a run that ended, `1` for one that failed, `130` for one
        that was interrupted.
    """
    options = parse_arguments(arguments)
    if not options.deck.is_file():
        print(f"There is no deck at {options.deck}.", file=sys.stderr)
        return 2
    configure_logs(options.log_dir)

    try:
        case = SimulationCase.from_deck(
            DeckFile(options.deck, encoding=options.encoding), temperature=options.temperature
        )
    except SimulationCaseError as error:
        print(f"The deck could not be loaded: {error}", file=sys.stderr)
        return 1

    history = HistoryObserver()
    summary = None
    code = 0
    try:
        *_, summary = case.run(
            display=options.display,
            observers=[history],
            metrics=[bores.peak_rss, bores.process_rss],
            newton_options=bores.NewtonOptions(
                newton_tolerance=options.newton_tolerance,
                linear_tolerance=options.linear_tolerance,
                relaxed_newton_tolerance=options.relaxed_newton_tolerance,
            ),
        )
    except SimulationCaseError as error:
        print(f"\nThe run failed: {error}", file=sys.stderr)
        if error.__cause__ is not None:
            print(
                f"Caused by {type(error.__cause__).__name__}: {error.__cause__}", file=sys.stderr
            )
        summary = error.summary
        code = 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        code = 130

    report(history, summary)
    return code


if __name__ == "__main__":
    sys.exit(main())
