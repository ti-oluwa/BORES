import bores
from bores.deck import DeckFile
from bores.simulation.case import SimulationCase
from bores.simulation.monitoring.history import HistoryObserver

bores.configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": "logs/wells.log",
        "level>=WARNING": "logs/problems.log",
        "*": "stderr",
    },
    background=True,
)

df = DeckFile("data/spe9/SPE9_CP.DATA", encoding="utf-8")
# One call loads a compiled model, initial reservoir state, and schedule, read from the deck.
case = SimulationCase.from_deck(df, temperature=200.0)

grid = case.model.reservoir.grid
print(f"Cells: {grid.n_cells}, Faces: {grid.n_faces}, Bounding box: {grid.bounding_box}")
print(f"Mean initial pressure: {case.initial_state.pressure.mean():.1f}")
print(f"Wells: {list(case.model.wells.names) if case.model.wells else []}")
print(f"Scheduled items: {len(case.schedule)}")

# Run with a live panel and keep the history of the run. The default `yield_states=False` builds no model
# states, as only the summary and the history are wanted.
history = HistoryObserver()
*_, summary = case.run(
    display="panel",
    observers=[history],
    metrics=[bores.peak_rss, bores.process_rss],
    newton_options=bores.NewtonOptions(
        # linear_solver="gmres",
        newton_tolerance=1e-3,
        linear_tolerance=1e-12,
        # reuse_factorization=True,
        relaxed_newton_tolerance=1e-2,
    ),
)
print(history.describe())
print(summary.report.as_dataframe().tail() if summary.report else "No summary report")
print(history.wells_table().tail())
