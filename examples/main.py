import pyvista as pv

import bores
from bores.deck import DeckFile
from bores.grids.utils import make_pyvista_grid
from bores.simulation.case import SimulationCase
from bores.simulation.observers import HistoryObserver
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

# Logging is off until asked for. Everything goes to stderr, the wells' channel also to a file, and
# warnings and errors to a file of their own.
bores.configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": "logs/wells.log",
        "level>=WARNING": "logs/problems.log",
        "*": "stderr",
    },
)


df = DeckFile("/home/tioluwa/Projects/opm-data/norne/NORNE_ATW2013.DATA", encoding="latin-1")

# Load the simulation case from the deck.
wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=df.unit_system)
case = SimulationCase.from_deck(df, title="Norne", tubing_performance=wellbore, temperature=93.0)

# Run the case with a progress bar, keeping the history of the run and the last state
history = HistoryObserver()
updates = case.run(
    yield_states=[10, 20, 30],
    display="panel",
    observers=[history],
    metrics=[bores.peak_rss, bores.process_rss],
    # newton_options=bores.NewtonOptions(linear_solver="gmres"),
)
*_, last = updates
print(history.describe())
print(history.summary_table())

grid = case.model.reservoir.grid
mesh = make_pyvista_grid(
    grid,
    cell_data={"oil saturation": last.state.reservoir.oil_saturation},
    use_hexahedra=True,
    hollow=True,
)
pl = pv.Plotter()
pl.add_mesh(mesh, scalars="oil saturation", show_edges=True)
pl.set_scale(zscale=5, xscale=2, yscale=2)  # type:ignore
pl.show()
