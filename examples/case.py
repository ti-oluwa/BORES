import bores
from bores.deck import DeckFile
from bores.simulation.case import SimulationCase
from bores.simulation.observers import HistoryObserver
from bores.types import UnitSystem
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

df = DeckFile("data/SPE3CASE1.DATA", encoding="utf-8", unit_system=UnitSystem.FIELD)
wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=df.unit_system)

# One call loads a compiled model, initial reservoir state, and schedule, read from the deck.
case = SimulationCase.from_deck(df, tubing_performance=wellbore, temperature=200.0)
case.validate()

grid = case.model.reservoir.grid
print(f"Cells: {grid.n_cells}, Faces: {grid.n_faces}, Bounding box: {grid.bounding_box}")
print(f"Mean initial pressure: {case.initial_state.pressure.mean():.1f}")
print(f"Wells: {list(case.model.wells.names) if case.model.wells else []}")
print(f"Scheduled items: {len(case.schedule)}")

# Run with a live panel and keep the history of the run. The default `yield_states=False` builds no model
# states, as only the summary and the history are wanted.
history = HistoryObserver()
*_, summary = case.run(
    display="panel", observers=[history], metrics=[bores.peak_rss, bores.process_rss]
)
print(history.describe())
print(summary.report.as_dataframe().tail() if summary.report else "No summary report")
print(history.wells_table().tail())
