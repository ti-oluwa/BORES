"""
Runs the SPE and CO2 storage decks as one ensemble, with a sampled study of one of them.

    python examples/ensemble.py                                  # every deck that is there
    python examples/ensemble.py --list                           # which decks are there
    python examples/ensemble.py --only spe1 --only spe3 --samples 4
    python examples/ensemble.py --workers 2 --threads 4 --fresh

A run that is repeated takes the members that finished from the output directory. A deck that is
missing is skipped. Writing the states needs `zarr` or `h5py`, the CO2 storage decks need
`coolprop`, and the table of members needs `pandas`.
"""

import functools
import logging
import shutil
import sys
import typing
from pathlib import Path

import click
import numpy as np
from case import DATA_DIRECTORY, fallback_temperature

import bores
from bores.deck import DeckFile
from bores.simulation.ensemble import SchedulerOptions
from bores.simulation.monitoring.reports import StepReport
from bores.simulation.runspec.base import RunSpec

ENCODING = "latin-1"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "results" / "ensemble"


class Deck(typing.NamedTuple):
    """A deck the ensemble can run."""

    path: str
    """Path of the deck inside the data directory."""

    inverted_cells: str = "raise"
    """What to do with active cells whose corners fold them inside out."""

    priority: int = 0
    """Decks with a higher priority start first, which suits the slow ones."""


# Set the paths to match the files in the data directory
DECKS = {
    "spe1": Deck(path="spe1/SPE1CASE1.DATA"),
    "spe3": Deck(path="spe3/SPE3CASE1.DATA"),
    "spe5": Deck(path="spe5/SPE5CASE1.DATA"),
    "spe9": Deck(path="spe9/SPE9_CP.DATA", priority=5),
    "spe10-case1": Deck(path="spe10model1/SPE10_MODEL1.DATA"),
    "co2store": Deck(path="CO2STORE_GW.DATA"),
    "sleipner": Deck(path="sleipner/SLEIPNER_ORG.DATA", inverted_cells="absolute", priority=10),
}


def tune_runspec(runspec: RunSpec, *, newton_tolerance: float) -> RunSpec:
    """
    Sets the solver tolerances of a member.

    :param runspec: The run spec of the member's deck.
    :param newton_tolerance: Newton tolerance of the member.
    :returns: The run spec with the tolerances set.
    """
    return runspec.update(
        newton_options=lambda options: options.update(
            newton_tolerance=newton_tolerance,
            relaxed_newton_tolerance=1e-2,
            linear_tolerance=1e-7,
        )
    )


def is_stored_step(report: StepReport, *, interval: int) -> bool:
    """
    Says whether the model state of a step is stored.

    :param report: The report of the step.
    :param interval: Steps between two stored states.
    :returns: `True` for the initial state and every `interval`th step.
    """
    return report.step % interval == 0


def make_member(
    *,
    id: str,
    deck: Deck,
    path: Path,
    temperature: float | None,
    title: str | None,
    newton_tolerance: float,
    parameters: typing.Mapping[str, typing.Any] | None = None,
    priority: int = 0,
) -> bores.Member:
    """
    Makes a member that a worker loads from its deck.

    :param id: Name of the member.
    :param deck: The deck's entry.
    :param path: The deck file.
    :param temperature: Reservoir temperature, `None` for that of the deck.
    :param title: Title of the case, `None` for that of the deck.
    :param newton_tolerance: Newton tolerance of the member.
    :param parameters: What sets the member apart, kept with its result.
    :param priority: Members with a higher priority start first.
    :returns: The member.
    """
    return bores.Member(
        id=id,
        case=bores.DeckMember(
            deck=path,
            encoding=ENCODING,
            temperature=temperature,
            title=title,
            options={"on_inverted_cells": deck.inverted_cells},
            changes={
                "runspec": functools.partial(tune_runspec, newton_tolerance=newton_tolerance)
            },
        ),
        parameters=parameters or {},
        priority=priority,
    )


def build_members(
    *,
    data_directory: Path,
    names: typing.Collection[str],
    study: str,
    samples: int,
    seed: int,
    temperature_range: tuple[float, float],
    tolerance_range: tuple[float, float],
) -> list[bores.Member]:
    """
    Makes one member for each deck that is there, and the sampled members of the study.

    :param data_directory: Where the decks are.
    :param names: Names of the decks to run.
    :param study: Name of the deck to sample, which is only sampled if it is in `names`.
    :param samples: Number of sampled members.
    :param seed: Seed of the sampling.
    :param temperature_range: Range of the sampled temperature, in the study deck's unit.
    :param tolerance_range: Range of the sampled Newton tolerance.
    :returns: The members.
    """
    members = []
    for name in names:
        deck = DECKS[name]
        path = data_directory / deck.path
        if not path.is_file():
            click.echo(f"Skipping {name}: there is no deck at {path}.", err=True)
            continue

        try:
            deck_file = DeckFile(path, encoding=ENCODING)
        except bores.BORESError as error:
            click.echo(f"Skipping {name}: {error}", err=True)
            continue

        temperature = fallback_temperature(deck_file)
        title = None if deck_file.has("TITLE") else name
        members.append(
            make_member(
                id=name,
                deck=deck,
                path=path,
                temperature=temperature,
                title=title,
                newton_tolerance=tolerance_range[0],
                priority=deck.priority,
            )
        )
        if name != study or samples == 0:
            continue

        sampled = bores.sample_latin_hypercube(
            {"temperature": temperature_range, "newton_tolerance": tolerance_range},
            count=samples,
            seed=seed,
        )
        members.extend(
            make_member(
                id=f"{name}-lhs-{index:02d}",
                deck=deck,
                path=path,
                temperature=values["temperature"],
                title=title,
                newton_tolerance=values["newton_tolerance"],
                parameters=values,
            )
            for index, values in enumerate(sampled)
        )
    return members


def clear_output(*, directory: Path) -> None:
    """
    Deletes the results of an earlier ensemble.

    :param directory: The output directory.
    :raises click.ClickException: If the directory holds something other than ensemble results.
    """
    if not directory.exists() or not any(directory.iterdir()):
        return
    if not (directory / bores.EnsembleOutput().manifest_file).is_file():
        raise click.ClickException(
            f"Not deleting {directory}: it does not hold the results of an ensemble."
        )
    shutil.rmtree(directory)


def print_results(*, summary: bores.EnsembleSummary, details: bool) -> None:
    """
    Prints the table of members, the failures and, if asked, the history of each member.

    :param summary: The summary of the ensemble.
    :param details: Whether to print the history and states of each finished member.
    """
    click.echo()
    try:
        table = summary.as_dataframe().drop(columns=["failure", "message"], errors="ignore")
        click.echo(table.to_string())
    except ImportError:
        click.echo("Install pandas to see the table of members.", err=True)
        for member_id, result in summary.results.items():
            click.echo(f"{member_id}: {result.status.value} in {result.wall_time:.1f} s")

    if summary.failed:
        click.echo("\nFailures")
        click.echo(summary.describe_failures())
    if not details:
        return

    for member_id in summary.finished:
        result = summary.results[member_id]
        click.echo(f"\n{member_id}")
        click.echo(result.load_history().describe())
        if result.state_count:
            states = result.load_states()
            click.echo(f"{states.count} states stored, the last at {states.times[-1]}")


@click.command(help="Run the SPE and CO2 storage decks as one ensemble.")
# Members
@click.option(
    "--data-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=DATA_DIRECTORY,
    show_default=True,
)
@click.option(
    "--only",
    "names",
    type=click.Choice(list(DECKS)),
    multiple=True,
    help="Run this deck. Repeat for more. Every deck if not given.",
)
@click.option("--study", type=click.Choice(list(DECKS)), default="spe3", show_default=True)
@click.option("--samples", type=click.IntRange(min=0), default=6, show_default=True)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option(
    "--temperature-range",
    type=(float, float),
    default=(180.0, 220.0),
    show_default=True,
    help="Sampled temperatures, in the study deck's unit.",
)
@click.option(
    "--tolerance-range",
    type=(float, float),
    default=(1e-3, 1e-2),
    show_default=True,
    help="Sampled Newton tolerances. The lower one is that of the unsampled members.",
)
@click.option("--list", "list_decks", is_flag=True, help="List the decks and exit.")
# Execution
@click.option(
    "--executor", type=click.Choice(["process", "serial"]), default="process", show_default=True
)
@click.option(
    "--workers", type=click.IntRange(min=1), help="Chosen from cores and memory if not given."
)
@click.option("--threads", type=click.IntRange(min=1), help="Threads of each worker.")
@click.option(
    "--memory-budget",
    type=click.FloatRange(min=0, min_open=True),
    help="GiB for all workers. A share of what is free if not given.",
)
@click.option("--retries", type=click.IntRange(min=0), default=1, show_default=True)
@click.option(
    "--timeout",
    type=click.FloatRange(min=0, min_open=True),
    help="Seconds a member may take. No limit if not given.",
)
@click.option(
    "--max-failures",
    type=click.IntRange(min=0),
    help="Failed members to put up with before the rest are stopped. No limit if not given.",
)
# Output
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_OUTPUT,
    show_default=True,
)
@click.option("--fresh", is_flag=True, help="Delete earlier results, so that every member runs.")
@click.option(
    "--states-every",
    type=click.IntRange(min=0),
    default=25,
    show_default=True,
    help="Steps between two stored states, 0 to store none.",
)
@click.option(
    "--state-format", type=click.Choice(["zarr", "hdf5"]), default="zarr", show_default=True
)
@click.option(
    "--display",
    type=click.Choice(["panel", "bar", "log", "none"]),
    default="panel",
    show_default=True,
)
@click.option("--details", is_flag=True, help="Print the history of each member at the end.")
def main(
    data_dir: Path,
    names: tuple[str, ...],
    study: str,
    samples: int,
    seed: int,
    temperature_range: tuple[float, float],
    tolerance_range: tuple[float, float],
    list_decks: bool,
    executor: str,
    workers: int | None,
    threads: int | None,
    memory_budget: float | None,
    retries: int,
    timeout: float | None,
    max_failures: int | None,
    output: Path,
    fresh: bool,
    states_every: int,
    state_format: str,
    display: str,
    details: bool,
) -> None:
    if list_decks:
        for name, deck in DECKS.items():
            path = data_dir / deck.path
            click.echo(f"{name:<12} {'found' if path.is_file() else 'missing':<8} {path}")
        return

    logging.getLogger("bores").setLevel(logging.WARNING)
    if fresh:
        clear_output(directory=output)

    members = build_members(
        data_directory=data_dir,
        names=tuple(dict.fromkeys(names)) or tuple(DECKS),
        study=study,
        samples=samples,
        seed=seed,
        temperature_range=temperature_range,
        tolerance_range=tolerance_range,
    )
    if not members:
        raise click.ClickException(f"There is nothing to run: no decks were found in {data_dir}.")

    states = None
    if states_every:
        states = bores.StateOutput(
            select=functools.partial(is_stored_step, interval=states_every),
            format=state_format,  # type: ignore[arg-type]
            dtype=np.float32,
        )

    ensemble = bores.Ensemble(
        members,
        name="spe-co2",
        executor=executor,  # type: ignore[arg-type]
        worker_count=workers,
        thread_count=threads,
        memory_budget=None if memory_budget is None else int(memory_budget * 1024**3),
        maximum_failures=max_failures,
        member_timeout=timeout,
        scheduler_options=SchedulerOptions(retries=retries, backoff=2.0),
        output=bores.EnsembleOutput(directory=output, resume=True, history=True, states=states),
    )

    summary = None
    exit_code = 0
    try:
        for update in bores.run(ensemble, display=display):  # type: ignore[call-arg]
            summary = update.summary
    except bores.errors.EnsembleError as error:
        click.echo(f"\nToo many members failed: {error}", err=True)
        exit_code = 1
    except KeyboardInterrupt:
        click.echo("\nInterrupted.", err=True)
        exit_code = 130

    if summary is not None:
        print_results(summary=summary, details=details)
        if summary.failed:
            exit_code = exit_code or 1
    sys.exit(exit_code)


if __name__ == "__main__":
    # A script that uses worker processes needs this guard
    main()
