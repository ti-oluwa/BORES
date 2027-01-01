"""
Runs one deck, reports on the run and can show the result in 3D.

    python examples/case.py                                  # SPE1
    python examples/case.py data/spe3/SPE3CASE1.DATA --display bar
    python examples/case.py data/norne/NORNE_ATW2013.DATA --log-dir logs --plot
    python examples/case.py --plot-step 10 --property gas_saturation
    python examples/case.py --screenshot oil_saturation.png
    python examples/case.py --list-summary
    python examples/case.py --summary WBHP --summary FOPR     # one graph for each
    python examples/case.py --summary WBHP:PROD --summary-file bhp.png

A run that fails or is interrupted (Ctrl-C) still prints what it did until then.

To open the result files in ResInsight, give the file to `--case` as a full path: a bare file name
is not an argument it takes, and its launcher script changes folder, so a relative path is not
found and nothing is said about it.

    resinsight --case "$(realpath outputs/SPE3CASE1/SPE3CASE1.EGRID)"    # grid, results, summary
    resinsight --openplotwindow --case "$(realpath outputs/SPE3CASE1/SPE3CASE1.SMSPEC)"  # summary
The 3D plot needs `pyvista`, the summary graphs need `matplotlib`, the tables need `pandas` and CO2 storage decks need `coolprop`.
"""

import math
import sys
import typing
from pathlib import Path

import attrs
import click
from grid import show_grid

import bores
from bores.deck import DeckFile
from bores.grids.factories.corner_point import InvertedCellPolicy
from bores.outputs.run import resolve_output_plan
from bores.reservoir.temperature import TEMPERATURE_KEYWORDS
from bores.schedule.summary import SummaryReport, select_summary_keys
from bores.simulation.case.results import RunUpdate
from bores.simulation.runspec.options.linear import PRECONDITIONER_NAMES
from bores.simulation.runspec.options.newton import SOLVER_NAMES
from bores.units import TIME_UNIT_PER_UNIT_SYSTEM

DATA_DIRECTORY = Path(__file__).resolve().parent.parent / "data"
"""Where the decks are. They are not part of the repository."""

DEFAULT_DECK = DATA_DIRECTORY / "spe1" / "SPE1CASE1.DATA"

FALLBACK_TEMPERATURES = {
    bores.UnitSystem.FIELD: 200.0,
    bores.UnitSystem.METRIC: 93.0,
    bores.UnitSystem.LAB: 93.0,
    bores.UnitSystem.SI: 366.0,
}
"""Reservoir temperature for a deck that has none, in the temperature unit of each unit system."""

PLOT_PROPERTIES = ("oil_saturation", "water_saturation", "gas_saturation", "pressure")


def fallback_temperature(deck: DeckFile) -> float | None:
    """
    Gives a reservoir temperature to a deck that does not define one.

    :param deck: The deck.
    :returns: The temperature to load the deck with, `None` if the deck has its own.
    """
    if deck.has_any(*TEMPERATURE_KEYWORDS):
        return None
    return FALLBACK_TEMPERATURES[deck.unit_system]


def configure_logs(*, log_dir: Path) -> None:
    """
    Writes the logs of the wells and the warnings of a run to files, and keeps them on the terminal.

    :param log_dir: The directory for the log files, made if it is missing.
    """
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


def report(*, case: bores.SimulationCase, history: bores.HistoryObserver) -> None:
    """
    Prints what a run did, however it ended.

    :param case: The case that was run.
    :param history: The history of the run.
    """
    click.echo()
    click.echo(history.describe())
    try:
        for table in (case.summary.as_dataframe(), history.wells_table()):
            if not table.empty:
                click.echo(table.tail(10))
    except ImportError:
        click.echo("Install pandas to see the summary and wells tables.", err=True)


def match_vectors(*, report: SummaryReport, pattern: str) -> list[str]:
    """
    Finds the recorded summary vectors that a pattern asks for.

    :param report: The summary report of a run.
    :param pattern: A key such as `WBHP:PROD`, a wildcard such as `W*PR:*`, or a vector such as
        `WBHP` for that vector of every well. The case of the letters does not matter.
    :returns: The matching keys, empty if there are none.
    """
    pattern = pattern.upper()
    for candidate in (pattern, f"{pattern}:*"):
        try:
            return select_summary_keys(report=report, keys=candidate)
        except bores.BORESError:
            continue
    return []


def plot_summary(
    *,
    report: SummaryReport,
    patterns: typing.Sequence[str],
    time_unit: str,
    columns: int = 2,
    path: Path | None = None,
) -> None:
    """
    Draws summary vectors against time, one graph for each pattern.

    :param report: The summary report of a run.
    :param patterns: What each graph shows, as `match_vectors` takes it. A pattern that matches
        several vectors draws them on the same graph.
    :param time_unit: Unit of the report's times.
    :param columns: Most graphs side by side.
    :param path: A file to save the graphs to, without opening a window.
    :raises click.ClickException: If `matplotlib` is not installed.
    """
    try:
        import matplotlib

        if path is not None:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise click.ClickException("Graphs need matplotlib: pip install matplotlib") from error

    graphs = []
    for pattern in patterns:
        keys = match_vectors(report=report, pattern=pattern)
        if keys:
            graphs.append((pattern.upper(), keys))
        else:
            click.echo(f"No recorded summary vector matches {pattern}.", err=True)

    if not graphs:
        recorded = ", ".join(sorted(report.keys())) or "none"
        click.echo(f"Nothing to draw. Recorded vectors: {recorded}", err=True)
        return

    columns = min(columns, len(graphs))
    rows = math.ceil(len(graphs) / columns)
    figure, axes = plt.subplots(
        rows, columns, figsize=(7 * columns, 4 * rows), squeeze=False, layout="constrained"
    )
    for axis, (title, keys) in zip(axes.flat, graphs, strict=False):
        for key in keys:
            times, values = report.series(key)
            axis.plot(times, values, label=key)

        axis.set_title(title)
        axis.set_xlabel(f"time ({time_unit})")
        axis.grid(alpha=0.3)
        axis.legend()

    for axis in axes.flat[len(graphs) :]:
        axis.set_visible(False)

    if path is None:
        plt.show()
    else:
        figure.savefig(path, dpi=150)
        plt.close(figure)
        click.echo(f"Saved the graphs to {path}.")


@click.command(
    help="Run a deck. DECK is SPE1 if not given.",
    epilog="""\b
Opening the result files in ResInsight (a full path after --case, not a relative one):
  resinsight --case "$(realpath outputs/NAME/NAME.EGRID)"
  resinsight --openplotwindow --case "$(realpath outputs/NAME/NAME.SMSPEC)"
""",
)
@click.argument(
    "deck_path",
    metavar="[DECK]",
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    default=DEFAULT_DECK,
)
# Loading
@click.option("--encoding", default="latin-1", show_default=True, help="Encoding of the deck.")
@click.option("--title", help="Title of the case. The deck's own, or its file name, if not given.")
@click.option(
    "--temperature",
    type=float,
    help="Reservoir temperature in the deck's unit. Replaces that of the deck.",
)
@click.option(
    "--inverted-cells",
    type=click.Choice([policy.value for policy in InvertedCellPolicy]),
    default=InvertedCellPolicy.RAISE.value,
    show_default=True,
    help="What to do with active cells whose corners fold them inside out.",
)
# Solver. A flag that is not given leaves the deck's own setting, or BORES's default
@click.option(
    "--newton-tolerance",
    type=click.FloatRange(min=0, max=1e-2, min_open=True),
)
@click.option("--relaxed-newton-tolerance", type=click.FloatRange(min=0, min_open=True))
@click.option("--max-newton-iterations", type=click.IntRange(min=1, max=50))
@click.option("--linear-tolerance", type=click.FloatRange(min=0, min_open=True))
@click.option("--solver", type=click.Choice(SOLVER_NAMES), help="Linear solver.")
@click.option(
    "--preconditioner",
    "preconditioners",
    type=click.Choice(PRECONDITIONER_NAMES),
    multiple=True,
    help="Preconditioner. Repeat to give fallbacks, tried in order.",
)
# Run
@click.option(
    "--display",
    type=click.Choice(["panel", "bar", "log", "none"]),
    default="panel",
    show_default=True,
)
@click.option(
    "--every",
    type=click.IntRange(min=1),
    default=1,
    show_default=True,
    help="Steps between two refreshes of the panel or lines of the log.",
)
@click.option("--validate/--no-validate", default=True, show_default=True)
@click.option("--profile/--no-profile", default=None, help="Time the phases of the run.")
@click.option(
    "--log-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Write the logs of the wells and the warnings of the run to files in this directory.",
)
# Result files
@click.option(
    "--output-dir",
    type=click.Path(file_okay=False, path_type=Path),
    help="Write the result files the deck asks for into this directory.",
)
@click.option(
    "--overwrite",
    is_flag=True,
    help="Replace result files that are there. Writes the result files, under `outputs/` "
    "without --output-dir.",
)
# Summary graphs
@click.option(
    "--summary",
    "summary_patterns",
    multiple=True,
    help="Graph a summary vector after a successful run, such as FOPR, WBHP or WBHP:PROD. "
    "Repeat for more graphs.",
)
@click.option("--list-summary", is_flag=True, help="Print the recorded summary vectors.")
@click.option("--summary-columns", type=click.IntRange(min=1), default=2, show_default=True)
@click.option(
    "--summary-file",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save the graphs to this file, without opening a window.",
)
# 3D plot
@click.option("--plot", is_flag=True, help="Show the last state in 3D.")
@click.option(
    "--plot-step",
    type=click.IntRange(min=0),
    help="Show the state of this step instead of the last one. Implies --plot.",
)
@click.option(
    "--property",
    "property_name",
    type=click.Choice(PLOT_PROPERTIES),
    default="oil_saturation",
    show_default=True,
    help="What colours the plot.",
)
@click.option(
    "--z-scale", type=click.FloatRange(min=0, min_open=True), default=5.0, show_default=True
)
@click.option(
    "--screenshot",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save the plot to this file, without opening a window. Implies --plot.",
)
def main(
    deck_path: Path,
    encoding: str,
    title: str | None,
    temperature: float | None,
    inverted_cells: str,
    newton_tolerance: float | None,
    relaxed_newton_tolerance: float | None,
    max_newton_iterations: int | None,
    linear_tolerance: float | None,
    solver: str | None,
    preconditioners: tuple[str, ...],
    display: str,
    every: int,
    validate: bool,
    profile: bool | None,
    log_dir: Path | None,
    output_dir: Path | None,
    overwrite: bool,
    summary_patterns: tuple[str, ...],
    list_summary: bool,
    summary_columns: int,
    summary_file: Path | None,
    plot: bool,
    plot_step: int | None,
    property_name: str,
    z_scale: float,
    screenshot: Path | None,
) -> None:
    plot = plot or plot_step is not None or screenshot is not None
    if log_dir is not None:
        configure_logs(log_dir=log_dir)
    else:
        # The warnings of a run are not shown unless logging is configured
        bores.configure_logging(level="WARNING", sinks={"*": "stderr"})

    try:
        deck = DeckFile(deck_path, encoding=encoding)
        case = bores.load_case(
            deck,
            title=title or (None if deck.has("TITLE") else deck_path.stem),
            temperature=fallback_temperature(deck) if temperature is None else temperature,
            on_inverted_cells=inverted_cells,
            strictness="low",
        )
        given = {
            "newton_tolerance": newton_tolerance,
            "relaxed_newton_tolerance": relaxed_newton_tolerance,
            "maximum_newton_iterations": max_newton_iterations,
            "linear_tolerance": linear_tolerance,
            "linear_solver": solver,
            "linear_preconditioner": preconditioners or None,
        }
        newton_options = case.runspec.newton_options.update(**{
            name: value for name, value in given.items() if value is not None
        })
    except bores.BORESError as error:
        raise click.ClickException(f"Could not load {deck_path}: {error}") from error

    # A set of steps also yields the state the run ends on
    yield_states = False
    if plot:
        yield_states = {0 if plot_step is None else plot_step}

    outputs = None
    if output_dir is not None or overwrite:
        outputs = resolve_output_plan(
            output_dir or True, options=case.runspec.output_options, title=case.title
        )
        assert outputs is not None
        outputs = attrs.evolve(outputs, overwrite=overwrite)

    history = bores.HistoryObserver()
    chosen: RunUpdate | None = None
    chosen_step = 0
    exit_code = 0
    try:
        for update in case.run(  # type: ignore[call-arg]
            yield_states=yield_states,  # type: ignore[arg-type]
            newton_options=newton_options,
            observers=[history],
            display=display,  # type: ignore[arg-type]
            every=every,
            validate=validate,
            profile=profile,
            outputs=outputs,
        ):
            if not isinstance(update, RunUpdate):
                continue

            # The summary is one object that the run keeps changing, so the step is read now
            step = update.summary.steps
            if plot_step is None or step <= plot_step:
                chosen, chosen_step = update, step
    except bores.BORESError as error:
        click.echo(f"\nThe run failed: {error}", err=True)
        if error.__cause__ is not None:
            click.echo(f"Caused by {type(error.__cause__).__name__}: {error.__cause__}", err=True)
        exit_code = 1
    except KeyboardInterrupt:
        click.echo("\nInterrupted.", err=True)
        exit_code = 130

    report(case=case, history=history)

    if exit_code == 0:
        if list_summary:
            click.echo(f"Recorded summary vectors: {', '.join(sorted(case.summary.keys()))}")

        if summary_patterns:
            plot_summary(
                report=case.summary,
                patterns=summary_patterns,
                time_unit=TIME_UNIT_PER_UNIT_SYSTEM[case.unit_system],
                columns=summary_columns,
                path=summary_file,
            )

    if plot and chosen is None:
        click.echo(
            "Nothing to plot: the run ended before it reached the step asked for.", err=True
        )
    elif chosen is not None:
        click.echo(f"Plotting {property_name} at step {chosen_step}.")
        show_grid(
            grid=case.model.reservoir.grid,
            name=property_name,
            values=getattr(chosen.state.reservoir, property_name),
            z_scale=z_scale,
            screenshot=screenshot,
        )
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
