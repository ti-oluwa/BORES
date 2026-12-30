"""
Runs the SPE and CO2 storage decks as one ensemble, each with a few variants.

    python examples/ensemble.py                                  # every deck that is there
    python examples/ensemble.py --list                           # which decks are there
    python examples/ensemble.py --only spe1-case2 --only spe3-case1 --variants 3
    python examples/ensemble.py --name happy-otter               # resume that ensemble
    python examples/ensemble.py --name happy-otter --fresh       # run it again from the start

Each deck runs as it is, then as variants whose porosity, permeability and Newton tolerance are
sampled. A deck that is missing is skipped. Writing the states needs `zarr` or `h5py`, the CO2
storage deck needs `coolprop`, and the table of members needs `pandas`.
"""

import functools
import logging
import random
import shutil
import sys
import typing
from pathlib import Path

import attrs
import click
import numpy as np
from case import DATA_DIRECTORY, fallback_temperature

import bores
from bores.deck import DeckFile
from bores.simulation.ensemble import SchedulerOptions
from bores.simulation.monitoring.reports import StepReport

ENCODING = "latin-1"
DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "results" / "ensembles"

ADJECTIVES = (
    "amber",
    "bold",
    "brisk",
    "calm",
    "clever",
    "happy",
    "lucky",
    "mellow",
    "quiet",
    "sunny",
)
ANIMALS = ("cat", "falcon", "gecko", "heron", "lynx", "otter", "panda", "tiger", "turtle", "zebra")


class Deck(typing.NamedTuple):
    """A deck the ensemble can run."""

    path: str
    """Path of the deck inside the data directory."""

    priority: int = 0
    """Decks with a higher priority start first, which suits the slow ones."""


# Set the paths to match the files in the data directory
DECKS = {
    "spe1-case1": Deck(path="spe1/SPE1CASE1.DATA"),
    "spe1-case2": Deck(path="spe1/SPE1CASE2.DATA"),
    "spe3-case1": Deck(path="spe3/SPE3CASE1.DATA"),
    "spe3-case2": Deck(path="spe3/SPE3CASE2.DATA"),
    "spe5": Deck(path="spe5/SPE5CASE1.DATA"),
    "spe9": Deck(path="spe9/SPE9_CP.DATA", priority=5),
    "spe10-case1": Deck(path="spe10model1/SPE10_MODEL1.DATA"),
    "co2store": Deck(path="CO2STORE_GW.DATA"),
}


def build_case(
    *,
    deck_path: str,
    porosity_factor: float,
    permeability_factor: float,
    newton_tolerance: float,
) -> bores.SimulationCase:
    """
    Loads the case of one member, with the deck's rock scaled.

    :param deck_path: Path of the deck.
    :param porosity_factor: What the deck's porosity is multiplied by.
    :param permeability_factor: What the deck's permeability is multiplied by, in every direction.
    :param newton_tolerance: Newton tolerance of the member.
    :returns: The case.
    """
    deck = DeckFile(deck_path, encoding=ENCODING)
    load = functools.partial(
        bores.load_case,
        deck,
        title=None if deck.has("TITLE") else Path(deck_path).stem,
        temperature=fallback_temperature(deck),
    )
    case = load()
    if porosity_factor != 1.0 or permeability_factor != 1.0:
        rock = case.model.reservoir.rock
        permeability = rock.absolute_permeability
        # Loading again with the scaled rock keeps the initial state and well indices consistent
        case = load(
            rock=attrs.evolve(
                rock,
                porosity=rock.porosity * porosity_factor,
                absolute_permeability=attrs.evolve(
                    permeability,
                    x=permeability.x * permeability_factor,
                    y=permeability.y * permeability_factor,
                    z=permeability.z * permeability_factor,
                    mean=permeability.mean * permeability_factor,
                ),
            )
        )
    return case.update(
        runspec=lambda runspec: runspec.update(
            newton_options=lambda options: options.update(
                newton_tolerance=newton_tolerance,
                relaxed_newton_tolerance=1e-2,
                linear_tolerance=1e-7,
            )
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


def build_members(
    *,
    data_directory: Path,
    names: typing.Collection[str],
    variants: int,
    seed: int,
    porosity_range: tuple[float, float],
    permeability_range: tuple[float, float],
    tolerance_range: tuple[float, float],
) -> list[bores.Member]:
    """
    Makes the members of each deck that is there: the deck as it is, and its variants.

    :param data_directory: Where the decks are.
    :param names: Names of the decks to run.
    :param variants: Number of variants of each deck.
    :param seed: Seed of the sampling. Every deck gets the same variants.
    :param porosity_range: Range of the sampled porosity factors.
    :param permeability_range: Range of the sampled permeability factors.
    :param tolerance_range: Range of the sampled Newton tolerances. The deck as it is takes
        the lower one.
    :returns: The members.
    """
    base = {
        "porosity_factor": 1.0,
        "permeability_factor": 1.0,
        "newton_tolerance": tolerance_range[0],
    }
    sampled = []
    if variants:
        sampled = bores.sample_latin_hypercube(
            {
                "porosity_factor": porosity_range,
                "permeability_factor": permeability_range,
                "newton_tolerance": tolerance_range,
            },
            count=variants,
            seed=seed,
        )

    members = []
    for name in names:
        deck = DECKS[name]
        path = data_directory / deck.path
        if not path.is_file():
            click.echo(f"Skipping {name}: there is no deck at {path}.", err=True)
            continue

        for index, parameters in enumerate([base, *sampled]):
            members.append(
                bores.Member(
                    id=f"{name}-v{index}" if index else name,
                    case=functools.partial(build_case, deck_path=str(path)),
                    parameters=parameters,
                    priority=deck.priority,
                )
            )
    return members


def make_name(*, directory: Path) -> str:
    """
    Makes a random ensemble name that no earlier results use.

    :param directory: Where the results of ensembles are.
    :returns: A name such as `happy-otter`.
    """
    names = [f"{adjective}-{animal}" for adjective in ADJECTIVES for animal in ANIMALS]
    unused = [name for name in names if not (directory / name).exists()]
    return random.choice(unused or names)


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


@click.command(help="Run the SPE and CO2 storage decks, with variants, as one ensemble.")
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
@click.option(
    "--variants",
    type=click.IntRange(min=0),
    default=2,
    show_default=True,
    help="Variants of each deck, besides the deck as it is.",
)
@click.option("--seed", type=int, default=42, show_default=True)
@click.option("--porosity-range", type=(float, float), default=(0.9, 1.1), show_default=True)
@click.option("--permeability-range", type=(float, float), default=(0.8, 1.2), show_default=True)
@click.option(
    "--tolerance-range",
    type=(float, float),
    default=(1e-3, 5e-3),
    show_default=True,
    help="Newton tolerances. The decks as they are take the lower one.",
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
@click.option("--name", help="Name of the ensemble, to resume one. Random if not given.")
@click.option(
    "--output",
    type=click.Path(file_okay=False, path_type=Path),
    default=DEFAULT_OUTPUT,
    show_default=True,
    help="Each ensemble writes to a directory of its name in here.",
)
@click.option("--fresh", is_flag=True, help="Delete the earlier results of --name first.")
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
    variants: int,
    seed: int,
    porosity_range: tuple[float, float],
    permeability_range: tuple[float, float],
    tolerance_range: tuple[float, float],
    list_decks: bool,
    executor: str,
    workers: int | None,
    threads: int | None,
    memory_budget: float | None,
    retries: int,
    timeout: float | None,
    max_failures: int | None,
    name: str | None,
    output: Path,
    fresh: bool,
    states_every: int,
    state_format: str,
    display: str,
    details: bool,
) -> None:
    if list_decks:
        for deck_name, deck in DECKS.items():
            path = data_dir / deck.path
            click.echo(f"{deck_name:<12} {'found' if path.is_file() else 'missing':<8} {path}")
        return

    logging.getLogger("bores").setLevel(logging.WARNING)
    name = name or make_name(directory=output)
    directory = output / name
    if fresh:
        clear_output(directory=directory)

    members = build_members(
        data_directory=data_dir,
        names=tuple(dict.fromkeys(names)) or tuple(DECKS),
        variants=variants,
        seed=seed,
        porosity_range=porosity_range,
        permeability_range=permeability_range,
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
        name=name,
        executor=executor,  # type: ignore[arg-type]
        worker_count=workers,
        thread_count=threads,
        memory_budget=None if memory_budget is None else int(memory_budget * 1024**3),
        maximum_failures=max_failures,
        member_timeout=timeout,
        scheduler_options=SchedulerOptions(retries=retries, backoff=2.0),
        output=bores.EnsembleOutput(directory=directory, resume=True, history=True, states=states),
    )

    click.echo(f"Ensemble {name}: {len(members)} members, results in {directory}")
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
