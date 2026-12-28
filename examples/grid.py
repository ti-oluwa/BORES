"""
Shows the grid of a GRDECL file or a deck in 3D.

    python examples/grid.py data/Norne.grdecl --inverted-cells absolute
    python examples/grid.py data/SPE1CASE1.DATA --property PERMX --log-scale
    python examples/grid.py data/sleipner/SLEIPNER_ORG.DATA --inverted-cells absolute
    python examples/grid.py data/cp.grdecl --screenshot cp.png

Needs `pyvista`.
"""

import typing
from pathlib import Path

import click

import bores
from bores.deck import DeckFile
from bores.deck.core import DeckParseError
from bores.grids.base import Grid
from bores.grids.factories.corner_point import InvertedCellPolicy
from bores.grids.io.grdecl import load_grdecl
from bores.grids.utils import make_pyvista_mesh
from bores.reservoir.rock.model import load_cell_array
from bores.types import NumberArray

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "spe1" / "SPE1CASE1.DATA"


def load_deck(*, path: Path, encoding: str, units: str | None) -> DeckFile:
    """
    Reads a file, taking it as METRIC if it does not say what its units are.

    :param path: The deck or GRDECL file.
    :param encoding: Encoding of the file.
    :param units: Name of the unit system of the file, `None` to read it from the file.
    :returns: The parsed file.
    """
    if units is not None:
        return DeckFile(path, encoding=encoding, unit_system=bores.UnitSystem[units.upper()])
    try:
        return DeckFile(path, encoding=encoding)
    except DeckParseError:
        # Standalone GRDECL files often declare no units. A broken file fails again here.
        deck = DeckFile(path, encoding=encoding, unit_system=bores.UnitSystem.METRIC)
        click.echo(f"{path.name} declares no unit system, so it is taken as METRIC.", err=True)
        return deck


def show_grid(
    *,
    grid: Grid,
    name: str | None = None,
    values: NumberArray | None = None,
    z_scale: float = 5.0,
    log_scale: bool = False,
    show_edges: bool = True,
    hollow: bool = True,
    screenshot: Path | None = None,
) -> None:
    """
    Shows a grid in 3D, coloured by a cell property or by depth.

    :param grid: The grid to show.
    :param name: Name of the property that colours the cells.
    :param values: One value of the property per cell. Cells are coloured by depth without it.
    :param z_scale: How many times the depth axis is stretched.
    :param log_scale: Whether the colours follow a logarithmic scale.
    :param show_edges: Whether to draw the edges of the cells.
    :param hollow: Whether to leave out the cells that cannot be seen from outside.
    :param screenshot: A file to save the picture to, without opening a window.
    :raises click.ClickException: If `pyvista` is not installed.
    """
    try:
        import pyvista as pv
    except ImportError as error:
        raise click.ClickException("Plotting needs pyvista: pip install pyvista") from error

    mesh = make_pyvista_mesh(
        grid=grid,
        cell_data={name: values} if name and values is not None else None,
        use_hexahedra=True,
        hollow=hollow,
    )
    plotter = pv.Plotter(off_screen=screenshot is not None)
    plotter.add_mesh(
        mesh,
        scalars=name if values is not None else "cell_depth",
        show_edges=show_edges,
        log_scale=log_scale,
    )
    plotter.set_scale(zscale=z_scale)  # type: ignore[call-arg]
    plotter.show(screenshot=False if screenshot is None else str(screenshot))


@click.command(help="Show the grid of a GRDECL file or a deck in 3D.")
@click.argument(
    "path", type=click.Path(exists=True, dir_okay=False, path_type=Path), default=DEFAULT_PATH
)
@click.option(
    "--property",
    "keyword",
    help="Cell keyword of the file to colour by, such as PORO or PERMX. Depth if not given.",
)
@click.option("--encoding", default="latin-1", show_default=True, help="Encoding of the file.")
@click.option(
    "--units",
    type=click.Choice([system.name.lower() for system in bores.UnitSystem]),
    help="Units of the file. Read from the file if not given.",
)
@click.option(
    "--inverted-cells",
    type=click.Choice([policy.value for policy in InvertedCellPolicy]),
    default=InvertedCellPolicy.RAISE.value,
    show_default=True,
    help="What to do with active cells whose corners fold them inside out.",
)
@click.option(
    "--z-scale", type=click.FloatRange(min=0, min_open=True), default=5.0, show_default=True
)
@click.option("--log-scale", is_flag=True, help="Colour on a logarithmic scale.")
@click.option("--edges/--no-edges", default=True, show_default=True)
@click.option(
    "--hollow/--solid",
    default=True,
    show_default=True,
    help="Hollow draws only the cells that can be seen, which is far quicker for large grids.",
)
@click.option(
    "--screenshot",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Save the picture to this file, without opening a window.",
)
@click.option("--no-plot", is_flag=True, help="Only print the description of the grid.")
def main(
    path: Path,
    keyword: str | None,
    encoding: str,
    units: str | None,
    inverted_cells: str,
    z_scale: float,
    log_scale: bool,
    edges: bool,
    hollow: bool,
    screenshot: Path | None,
    no_plot: bool,
) -> None:
    values: typing.Any = None
    try:
        deck = load_deck(path=path, encoding=encoding, units=units)
        grid = load_grdecl(source=deck, on_inverted_cells=inverted_cells)
        if keyword is not None:
            keyword = keyword.upper()
            values = load_cell_array(deck_file=deck, keyword=keyword, n_cells=grid.n_cells)
            if values is None:
                raise click.BadParameter(
                    f"{path.name} has no {keyword}.", param_hint="'--property'"
                )
    except bores.BORESError as error:
        raise click.ClickException(f"Could not load {path}: {error}") from error

    click.echo(f"file         : {path}")
    click.echo(f"unit system  : {grid.unit_system}")
    click.echo(f"cells        : {grid.n_cells}")
    click.echo(f"faces        : {grid.n_faces}")
    click.echo(f"vertices     : {grid.n_vertices}")
    click.echo(f"faults       : {grid.n_faults}")
    click.echo(f"NNCs         : {grid.n_nnc}")
    click.echo(f"bounding box : {', '.join(f'{value:.1f}' for value in grid.bounding_box)}")
    if no_plot:
        return

    show_grid(
        grid=grid,
        name=keyword,
        values=values,
        z_scale=z_scale,
        log_scale=log_scale,
        show_edges=edges,
        hollow=hollow,
        screenshot=screenshot,
    )


if __name__ == "__main__":
    main()
