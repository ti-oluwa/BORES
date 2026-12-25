<p align="center">
  <img src="docs/images/logo.svg" alt="BORES Logo" width="150">
</p>

<h2 align="center">BORES</h2>

<p align="center">
  <strong>Black-Oil Reservoir Simulation Framework</strong>
</p>

[![Documentation](https://img.shields.io/badge/docs-ti--oluwa.github.io%2Fbores-blue)](https://ti-oluwa.github.io/bores)
[![PyPI](https://img.shields.io/pypi/v/bores-framework)](https://pypi.org/project/bores-framework/)
[![License](https://img.shields.io/github/license/ti-oluwa/bores)](LICENSE)

BORES is a reservoir simulator you run from Python.

You describe a field: its rock, its fluids, its wells and what you plan to do with them. BORES steps it forward in time and hands you pressures, saturations, well rates and material balances as plain arrays and tables. It handles the three fluids of the black-oil model (oil, water and gas), including gas that dissolves in oil.

It is built for students, researchers and engineers who want to see how the simulator works, change it, and script it: try an idea in minutes, or run a few hundred cases overnight.

> [!IMPORTANT]
> BORES is for **education, research and prototyping**. It is not production-grade and its results are not validated against another simulator yet. Don't use it for business or regulatory decisions.

**Documentation:** [https://ti-oluwa.github.io/BORES](https://ti-oluwa.github.io/BORES)

## Install

```bash
pip install bores-framework          # or: uv add bores-framework
uv add "git+https://github.com/ti-oluwa/bores.git@main"   # the latest code, ahead of PyPI
```

You need Python 3.10 or newer. The first run takes a few minutes while the solver's inner loops compile. They are cached, so every run after that starts straight away.

Optional extras: `loguru`, `tbb`, `yaml`, `toml` (for example `uv add "bores-framework[yaml]"`).

## What you can do with it

The examples below run as they are. They use the SPE1 benchmark deck from this repository, `data/SPE1CASE1.DATA`. Swap in a deck of your own whenever you like.

### Simulate a reservoir

Load a model from an Eclipse-style `.DATA` deck and run it. `bores.run` hands you the model after every accepted time step, so you can look at it, plot it or stop early while it runs.

```python
import bores
from bores.deck import DeckFile
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

deck = DeckFile("data/SPE1CASE1.DATA", encoding="utf-8")
tubing = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)

case = bores.SimulationCase.from_deck(deck, tubing_performance=tubing, temperature=200.0)
case.validate()  # reports problems before the run, such as cells with no pore volume

for update in bores.run(case, yield_states=True):
    state = update.state
    print(f"day {state.time:7.1f}  mean pressure {state.reservoir.pressure.mean():8.1f}")

summary = update.summary
print(summary.steps, "steps,", summary.rejections, "cut and retried")
```

A **state** is a snapshot: pressure, water, oil and gas saturation and dissolved gas for every cell, plus the rate and bottom-hole pressure of every well. Arrays are flat, one value per cell, and `case.model.reservoir.grid` tells you where each cell is.

The model is solved **fully implicitly**. At each step, pressures, saturations and well rates are found together with Newton's method. It costs more per step than shortcuts, but it stays stable with long steps and strong coupling. If a step turns out inaccurate, BORES cuts it and tries again.

### Read the results

The last thing a run yields is a `RunSummary`: steps taken, steps cut, time spent and how well mass was conserved. The summary vectors your deck asked for (field oil rate, gas-oil ratio, well pressures and so on) come out as a table.

```python
print(summary.maximum_mass_balance_error)  # fraction of pore volume; small means mass is conserved
print(summary.ledger)                      # material balance by component

table = summary.report.as_dataframe()      # pandas (polars works too)
print(table[["time", "FOPR", "FGOR"]].tail())
```

If a run can't go on, it raises `SimulationCaseError`. The error carries a `summary` with everything the run did up to that point.

### Use the grid you have

Real reservoirs aren't boxes. BORES works on regular Cartesian grids, **corner-point** grids with faults, and unstructured polyhedral meshes, including connections between cells that aren't neighbours. It reads and writes GRDECL and VTU, and reads whatever `meshio` and Gmsh can. To look at a result on the grid:

```python
import pyvista as pv
from bores.grids.utils import make_pyvista_mesh

reservoir = state.reservoir
mesh = make_pyvista_mesh(
    case.model.reservoir.grid,
    cell_data={"So": reservoir.oil_saturation},
    use_hexahedra=True,
)
mesh.plot(scalars="So", show_edges=True)
```

### Describe the rock and the fluids

Everything a case is made of is an object you can also build by hand, without a deck: grid, rock, fluids, wells, boundaries.

- **Fluid properties (PVT)** from standard correlations or from tables. Dissolved gas, oil and water that vaporize into gas, brine salinity, and a CO2-storage mode are covered.
- **Relative permeability and capillary pressure**: Brooks-Corey, LET and tabulated curves, three-phase mixing rules, end-point scaling and the Leverett J-function. Different regions can have different rock.
- **Hysteresis**: curves that change depending on whether a fluid is draining or coming back, which matters for gas storage and water-alternating-gas.
- **Rock compressibility** and **regions**.

### Start from equilibrium, with aquifers around

A reservoir starts in balance: pressure grows with depth and fluids sit in layers by density. BORES builds that starting state from the deck's equilibrium data, including transition zones, wet gas and depth tables.

Most fields are also connected to water outside the model. Fetkovich and Carter-Tracy **aquifers**, constant-pressure, constant-flux and productivity-index boundaries let that water push in, or fluid leave, while the run goes on. Influx is counted in the material balance, so it never goes missing.

### Wells and the schedule

Wells are controlled by bottom-hole pressure or by rate. They can have several branches, and limits (minimum pressure, maximum water cut, a group target) that switch the control when they're hit. The wellbore itself can be modelled with five flow correlations (homogeneous, Beggs and Brill, Hagedorn and Brown, Gray, Woldesemayat and Ghajar) and lift tables, so tubing losses are part of the answer.

A **schedule** changes the field while it runs: open or close wells, change targets, scale connection factors, change a group's control, end the run. Actions fire at a time, on a date, every so many days or steps, or when a condition on the model becomes true, and you can combine conditions with `AllOf` and `AnyOf`. A deck's own schedule is read as it is, including controls given to wells and groups later in the run.

### Watch a run and record it

Nothing prints unless you ask. Pick how to watch, and attach observers to record:

```python
history = bores.HistoryObserver()
for _ in case.run(display="panel", observers=[history]):  # "panel", "bar", "log" or "none"
    pass

print(history.describe())            # steps, cuts, Newton iterations, wall time
steps = history.steps_table()        # one row per accepted step
cuts = history.rejections_table()    # one row per cut step, with the reason
wells = history.wells_table()        # per-well values over the run
```

A **metric** is a number of your own, recorded as the run goes. It shows up in the panel, in the log and as a column of `steps_table()`:

```python
@bores.metric(name="mean pressure", unit="psia", format="{:.1f}", every=5)
def mean_pressure(context):
    return context.state().reservoir.pressure.mean()

history = bores.HistoryObserver()
*_, summary = bores.run(case, observers=[history], metrics=[mean_pressure])
```

Need more control? Subclass `bores.RunObserver` and override only the hooks you want: `on_run_start`, `on_step_accepted`, `on_step_rejected`, `on_run_end`. Every run also keeps a profile of where its time went: `summary.describe_profile()`.

### Stop a run, and pick it up later

A run can stop itself when something happens:

```python
for update in bores.run(case, yield_states=True):
    if update.state.reservoir.pressure.min() < 500:
        bores.stop("Pressure fell below 500.")   # ends cleanly after this step
```

To stop it from another thread, give the run a handle: `bores.RunHandle(id="base")`, then `handle.stop("why")`. A `RunGroup` stops several runs at once.

You can also take a **checkpoint** and **restart** from it. The restarted run gives exactly the results of a run that was never interrupted. A checkpoint can be written to a file, so a long job survives a crash or a cluster time-out.

```python
for progress in bores.run(case):          # each item is the run summary so far
    if progress.steps == 5:
        checkpoint = progress.capture_checkpoint()
        break

*_, summary = bores.run(case_again, restart=checkpoint)   # `case_again`: the same case, rebuilt
```

A case object runs once, so `case_again` is the same case built again, for example with `SimulationCase.from_deck`.

### Save a long run to disk

A big run shouldn't have to fit in memory. `DataStream` writes each state to a store as it is produced, on a background thread, so the solver never waits for the disk. The file extension picks the format: `.h5` (one file most tools open), `.zarr` (a directory you can read while the run is still writing), or `.json` and `.yaml` for small, readable files. Arrays are compressed without loss.

```python
from bores.blackoil.state import BlackOilModelState
from bores.serde import DataStream, open_store

states = bores.states_of(case.run(yield_states=True))
with DataStream(
    BlackOilModelState,
    source=states,
    store=open_store("spe1.h5"),
    batch_size=10,        # write ten states at a time
    background_io=True,
) as stream:
    for state in stream:  # drives the run; each state is saved as it passes
        pass
```

Read it back later. Only what you ask for is loaded:

```python
stream = DataStream(BlackOilModelState, store=open_store("spe1.h5"))
print(stream.last().time)                             # the final state
for state in stream.replay(indices=[0, 10, 20]):      # a few states, not all of them
    print(state.time)
```

A store has one writer at a time and any number of readers. A write that gets interrupted leaves the earlier entries intact.

### Run many cases at once

To study uncertainty or pick a design, you run the same model many times with different inputs. An **ensemble** does that. Give it members, each with its own parameters. It runs them one after another, or several at a time in worker processes, and shares out the cores and memory for you. A member that fails doesn't stop the others.

```python
import bores


def build(vertical_factor):
    deck = bores.DeckFile("data/SPE1CASE1.DATA", encoding="utf-8")
    case = bores.SimulationCase.from_deck(deck, temperature=200.0)
    return case  # change the case here using `vertical_factor`, with `case.update(...)`


def main():
    members = [
        bores.Member(id=f"kv-{factor}", case=build, parameters={"vertical_factor": factor})
        for factor in (0.1, 0.5, 1.0, 2.0)
    ]
    ensemble = bores.Ensemble(
        members,
        name="scan",
        output=bores.EnsembleOutput(directory="results/scan"),
        executor="process",   # several members at the same time; leave out to run one by one
    )
    for update in bores.run(ensemble, display="panel"):
        if update.result is not None:             # a member has ended
            print(update.member, update.result.status.value)

    print(update.summary.as_dataframe())          # one row per member: status, parameters, steps
    # Each member's own summary vectors can be read from its result:
    #   update.summary.results["kv-1.0"].load_report().as_dataframe()


if __name__ == "__main__":   # required with worker processes
    main()
```

`bores.sample_latin_hypercube` draws parameter sets that cover a range evenly. Results are written to the output directory as they arrive. Add `resume=True` to `EnsembleOutput` and a second run skips the members that already finished; `states=True` saves each member's states too. Press Ctrl-C and the members stop after their current step and keep what they have.

### Change a case without rebuilding it

Cases are frozen, which keeps runs reproducible. `update` gives you a changed copy that shares everything you didn't touch, so it's cheap even on a big grid:

```python
tighter = case.update(
    runspec=lambda spec: spec.update(
        newton_options=lambda options: options.update(newton_tolerance=1e-4),
        timer=lambda timer: timer.update(simulation_time=3650),   # days
    ),
)
*_, summary = bores.run(tighter)
```

A copy has its own timer and summary, so it runs from the start even if the original has already run. A misspelt field is refused with the closest name BORES knows.

### Tune the solver

The defaults suit most cases. When a hard one needs help, the Newton iteration and the linear solvers are options:

```python
options = bores.NewtonOptions(maximum_newton_iterations=15, newton_tolerance=1e-5)
*_, summary = bores.run(case, newton_options=options)
```

The linear systems can be solved with BiCGSTAB or GMRES, preconditioned by incomplete factorizations or by CPR (a method made for reservoir problems), or with a direct solver. The inner loops run in parallel on your cores, and the result is identical to the last digit whether one thread or eight do the work.

### Log what's going on

BORES logs through Python's standard `logging`, under the name `bores`, and prints nothing until you switch it on. You can route different parts to different places:

```python
bores.configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": "logs/wells.log",    # wells to their own file
        "level>=WARNING": "logs/problems.log",
        "*": "stderr",                       # everything else, coloured on a terminal
    },
)
```

With `format="json"` you get one JSON record per line, with fields like the step and the time.

### Open files from other people safely

Decks, meshes and stored results often come from someone else. BORES reads them as data. It never runs code from a file, limits how much memory a file can ask for, refuses links and files that aren't what they claim, and can confine a deck's `INCLUDE` to one directory with `include_root=`. A file it can't read safely raises `UnsafeDataError` or `UnsafePathError`. Two things are still on you: don't unpickle a case you didn't write, and keep the directory you write results to private.

## Where it stands

BORES is in the middle of a rewrite, from simple boxes to free-form grids. The documentation site and the PyPI release can describe an older interface. This README describes `main`.

**Works today:** deck parsing and `SimulationCase.from_deck`, the fully implicit black-oil solver with wells and aquifers, grids, fluid and rock models, hysteresis, schedules, restart, ensembles and storage.

**Not there yet:**
- Deck keywords `TRANX`, `TRANY`, `TRANZ`, `MULTPV`, `EDITNNC`, `MINPORV`, `MINPVV` and `THPRES` are not read (you get a warning). `PPCWMAX`, `DIRECT`, and plain Killough and Carlson hysteresis on parametric curves aren't supported either.
- CO2 injection into brine doesn't always converge.
- Results are **not** validated against another simulator. Use them to learn, to explore, and to compare cases with each other.
- Planned: miscible flooding (Todd-Longstaff), plotting, and post-run analysis such as recovery factor and sweep efficiency.

## Development

Clone the repository and let [uv](https://docs.astral.sh/uv/) set up the environment:

```bash
git clone https://github.com/ti-oluwa/bores.git
cd bores
uv sync
make test                    # everything except the slow tests
make test-wells              # one package (also test-grids, test-deck, test-timestep, ...)
make check                   # lint and format check
```

The tests mirror `src/bores`. [tests/README.md](tests/README.md) explains the markers and how tests are written.

## Contributing

BORES is built by a graduate petroleum engineer with research knowledge and limited field experience, so it doesn't have decades of practice behind its physics. Issues, bug reports, corrections to the physics and fixes from students, researchers and domain experts are very welcome.

[Open an issue](https://github.com/ti-oluwa/bores/issues) with a clear description and, if you can, a small example that shows the problem. A pull request with a fix is even better. Keep changes focused and tested (`make test` and `make check`). Because of the rewrite, open an issue first to check a change still fits. Anything beyond black-oil (compositional, thermal) is out of scope.

## License

See [LICENSE](LICENSE) for details.
