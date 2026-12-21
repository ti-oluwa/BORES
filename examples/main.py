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
case = SimulationCase.from_deck(df, title="Norne", tubing_performance=wellbore, temperature=200.0)
case.validate()

# Fluid model, from the compiled case
pvt = case.model.fluid.pvt
oil_table = pvt.region(1).tables.oil
assert oil_table is not None, "`oil_table` should not be None"
print(
    oil_table.viscosity(
        pressure=[4700, 200, 3456, 1000, 4000],
        temperature=[[200] * 5, [400] * 5],
        solution_gor=[[800] * 5, [1270] * 5],
    )
)

# Wells and schedule
wells = case.model.wells
print(f"Wells: {wells.names if wells else []}")

# for item in case.schedule:
#     print(item, "\n")

print(f"{len(case.schedule)} scheduled item(s)")

# Run the case with a progress bar, keeping the history of the run and the last state
history = HistoryObserver()
updates = bores.observe(case, yield_states=True, display="bar", history=history)
*_, last = updates
print(history.describe())
print(history.summary_table())

# Plot the grid
grid = case.model.reservoir.grid
print(f"cells: {grid.n_cells}")
print(f"faces: {grid.n_faces}")
print(f"bbox: {grid.bounding_box}")

pv_grid = make_pyvista_grid(
    grid,
    cell_data={"oil saturation": last.state.reservoir.oil_saturation},
    use_hexahedra=True,
    hollow=True,
)
pl = pv.Plotter()
pl.add_mesh(pv_grid, scalars="oil saturation", show_edges=True)
pl.set_scale(zscale=5, xscale=2, yscale=2)  # type:ignore
pl.show()
