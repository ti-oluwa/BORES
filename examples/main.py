import pyvista as pv

import bores
from bores.deck import DeckFile
from bores.grids.utils import make_pyvista_mesh
from bores.simulation.case import SimulationCase
from bores.simulation.monitoring.history import HistoryObserver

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


# Load the simulation case from the deck.
df = DeckFile("/home/tioluwa/Projects/opm-data/norne/NORNE_ATW2013.DATA", encoding="latin-1")
case = SimulationCase.from_deck(df, title="NORNE ATW2013", temperature=93.0)

# Run the case with a progress bar, keeping the history of the run and the last state
history = HistoryObserver()
updates = case.run(
    yield_states=[10, 20, 30],
    display="panel",
    observers=[history],
    metrics=[bores.peak_rss, bores.process_rss],
    newton_options=bores.NewtonOptions(linear_solver="gmres"),
)
*_, last = updates
print(history.describe())
print(history.summary_table())

grid = case.model.reservoir.grid
mesh = make_pyvista_mesh(
    grid,
    cell_data={"oil saturation": last.state.reservoir.oil_saturation},
    use_hexahedra=True,
    hollow=True,
)
pl = pv.Plotter()
pl.add_mesh(mesh, scalars="oil saturation", show_edges=True)
pl.set_scale(zscale=5, xscale=2, yscale=2)  # type:ignore
pl.show()
