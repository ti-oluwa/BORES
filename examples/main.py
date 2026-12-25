"""
Runs the Norne deck, keeps a few model states and shows the oil saturation of the last one in 3D.

    python examples/main.py                              # Norne, the deck of BORES_NORNE_DECK
    python examples/main.py --steps 10 30 60 --no-plot
    python examples/main.py --screenshot oil_saturation.png    # no window, for a remote machine

The plot needs `pyvista`. A run that fails or is interrupted still prints its history, and the
plot shows the last state kept before it ended.
"""

import argparse
import os
import sys
from pathlib import Path

import bores
from bores.deck import DeckFile
from bores.errors import SimulationCaseError
from bores.simulation.case import SimulationCase
from bores.simulation.case.results import RunUpdate
from bores.simulation.monitoring.history import HistoryObserver

DECK_VARIABLE = "BORES_NORNE_DECK"
"""The environment variable that holds the path of the Norne deck."""

DEFAULT_DECK = Path.home() / "Projects" / "opm-data" / "norne" / "NORNE_ATW2013.DATA"
DEFAULT_TEMPERATURE = 93.0
DEFAULT_STEPS = (10, 30)
VERTICAL_SCALE = 5.0
HORIZONTAL_SCALE = 2.0


def parse_arguments(arguments: list[str] | None = None) -> argparse.Namespace:
    """
    Reads the command line.

    :param arguments: The arguments to read, `sys.argv` if not given.
    :returns: The values read.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").strip().splitlines()[0])
    parser.add_argument(
        "--deck",
        type=Path,
        default=Path(os.environ.get(DECK_VARIABLE, DEFAULT_DECK)),
        help=f"The deck to run, `{DECK_VARIABLE}` if it is set.",
    )
    parser.add_argument("--encoding", default="latin-1")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=list(DEFAULT_STEPS),
        help="The steps whose model states are kept. The last one that is reached is plotted.",
    )
    parser.add_argument("--no-plot", action="store_true", help="Do not plot the last state.")
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Save the plot to this file, without opening a window.",
    )
    parser.add_argument("--log-dir", type=Path, default=Path("logs"))
    return parser.parse_args(arguments)


def plot_oil_saturation(
    *, case: SimulationCase, update: RunUpdate, screenshot: Path | None = None
) -> None:
    """
    Shows the oil saturation of a state on the case's grid.

    :param case: The case that was run.
    :param update: The update that holds the state to plot.
    :param screenshot: A file to save the plot to, without opening a window. `None` opens one.
    """
    try:
        import pyvista as pv

        from bores.grids.utils import make_pyvista_mesh
    except ImportError as error:
        print(f"Skipping the plot, as it needs pyvista: {error}", file=sys.stderr)
        return

    mesh = make_pyvista_mesh(
        case.model.reservoir.grid,
        cell_data={"oil saturation": update.state.reservoir.oil_saturation},
        use_hexahedra=True,
        hollow=True,
    )
    plotter = pv.Plotter(off_screen=screenshot is not None)
    plotter.add_mesh(mesh, scalars="oil saturation", show_edges=True)
    plotter.set_scale(  # type: ignore[call-arg]
        zscale=VERTICAL_SCALE, xscale=HORIZONTAL_SCALE, yscale=HORIZONTAL_SCALE
    )
    plotter.show(screenshot=False if screenshot is None else str(screenshot))


def main(arguments: list[str] | None = None) -> int:
    """
    Loads the deck, runs it, reports on the run and plots the last state kept.

    :param arguments: The command line, `sys.argv` if not given.
    :returns: The exit code: `0` for a run that ended, `1` for one that failed, `130` for one
        that was interrupted.
    """
    options = parse_arguments(arguments)
    if not options.deck.is_file():
        print(
            f"There is no deck at {options.deck}. Pass `--deck`, or set `{DECK_VARIABLE}`.",
            file=sys.stderr,
        )
        return 2

    options.log_dir.mkdir(parents=True, exist_ok=True)
    bores.configure_logging(
        level="INFO",
        sinks={
            "bores.wells*": str(options.log_dir / "wells.log"),
            "level>=WARNING": str(options.log_dir / "problems.log"),
            "*": "stderr",
        },
    )

    try:
        case = SimulationCase.from_deck(
            DeckFile(options.deck, encoding=options.encoding),
            title=options.deck.stem,
            temperature=options.temperature,
        )
    except SimulationCaseError as error:
        print(f"The deck could not be loaded: {error}", file=sys.stderr)
        return 1

    history = HistoryObserver()
    last: RunUpdate | None = None
    code = 0
    try:
        for update in case.run(
            yield_states=set(options.steps),
            display="panel",
            observers=[history],
            metrics=[bores.peak_rss, bores.process_rss],
            newton_options=bores.NewtonOptions(
                newton_tolerance=1e-2,
                linear_tolerance=1e-7,
                relaxed_newton_tolerance=1e-2,
            ),
        ):
            last = update
    except SimulationCaseError as error:
        print(f"\nThe run failed: {error}", file=sys.stderr)
        if error.__cause__ is not None:
            print(
                f"Caused by {type(error.__cause__).__name__}: {error.__cause__}", file=sys.stderr
            )
        code = 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        code = 130

    print(history.describe())
    print(history.summary_table())

    if options.no_plot:
        return code
    if last is None:
        print(f"No state was kept: the run did not reach step {min(options.steps)}.")
        return code
    plot_oil_saturation(case=case, update=last, screenshot=options.screenshot)
    return code


if __name__ == "__main__":
    sys.exit(main())
