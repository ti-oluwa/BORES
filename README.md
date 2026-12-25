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

BORES is a Python framework for 2D/3D block grid black-oil reservoir simulation of three-phase (oil, water, gas) flow in porous media. You can build a simulation case by hand through easy-to-use APIs or load one straight from an Eclipse/GRDECL-style deck, then run and analyze the simulation.

> [!IMPORTANT]
> **Disclaimer**: BORES' goal is to support **educational, research, and prototyping** work. It is not production-grade code yet and should not be used for critical business decisions or regulatory compliance. Results should be validated against established simulators before any real-world application.

**Full documentation @** [https://ti-oluwa.github.io/BORES](https://ti-oluwa.github.io/BORES)

## Status

BORES is mid-rewrite, moving from a Cartesian-only model to free-form grids (corner-point, unstructured, NNCs). Pages on the docs site and the latest PyPI release can describe an older API; this README describes `main`.

### What's working now

- Deck parsing (grid, PVT, saturation functions, regions, equilibrium, wells, schedule, `SUMMARY`, `TUNING`) and `SimulationCase.from_deck` to a compiled, ready-to-run case.
- A fully implicit black-oil solver (Newton with CPR-style linear solves, regime switching, coupled wells and aquifers) behind `bores.run`.
- Grids, PVT, relative permeability and capillary pressure with hysteresis and end-point scaling, rock compressibility, wells (BHP and rate control, multi-lateral, wellbore hydraulics), a schedule and event API, adaptive time stepping, summary vectors and logging.

**Limits**: `TRANX`, `TRANY`, `TRANZ`, `MULTPV`, `EDITNNC`, `MINPORV`, `MINPVV` and `THPRES` are not read (a deck that has them gets a warning), plain Killough and Carlson hysteresis on parametric curves, `PPCWMAX` and `DIRECT` are not supported yet, and CO2 injection into brine does not converge reliably. Results are not validated against another simulator.

## Installation

```bash
pip install bores-framework          # or: uv add bores-framework
uv add "git+https://github.com/ti-oluwa/bores.git@main"   # the current API, ahead of PyPI
uv add "bores-framework[loguru]"     # optional: route logs through loguru
```

Python 3.10 or newer, and on Windows version 10 1607 or newer. The first run compiles numba kernels, which takes a while and is cached for the runs after it.

## Load a case

`SimulationCase.from_deck` reads an Eclipse-style `.DATA` file and builds the grid, PVT, saturation functions, rock, wells, boundary conditions, schedule and initial state in one call.

```python
import bores
from bores.deck import DeckFile
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

deck = DeckFile("path/to/MODEL.DATA", encoding="utf-8")
wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)

case = bores.SimulationCase.from_deck(
    deck, title="My model", tubing_performance=wellbore, temperature=200.0
)
case.validate()  # reports problems before a run, such as cells with no pore volume

grid = case.model.reservoir.grid
print(grid.n_cells, case.model.wells.names, len(case.schedule))
print(case.initial_state.pressure.mean())
```

`bores.load_case(deck, ...)` is the function form. `tubing_performance` is one wellbore model for every well, or a mapping from well name to its own. Every piece a case is made of (`Grid`, `PVT`, `SatFunc`, `Rock`, `Reservoir`, `BlackOil`, `WellSystem`, `BoundaryConditions`) can also be built by hand and used on its own.

`curve_interpolation` sets how the saturation function tables are read between their rows: `"linear"` follows the straight segments of the tables, and `"smooth"` fits a monotone cubic through them. The default is `bores.blackoil.satfunc.curves.DEFAULT_CURVE_INTERPOLATION`.

## Run it

`bores.run` returns a generator. It advances the case one accepted step at a time and yields as it goes, so you can stop early, plot, or save states inside the loop.

```python
# What happened, without the states
*_, summary = bores.run(case)

# The state at the end of every accepted step too
for update in bores.run(case, yield_states=True):
    state = update.state  # BlackOilModelState
    print(state.time, state.reservoir.pressure.mean())
    if state.reservoir.pressure.min() < 500:
        bores.stop("Pressure fell below 500.")  # ends cleanly after this step
summary = update.summary
```

### The run summary

The last yield carries a `RunSummary` (the same object `update.summary` points to throughout):

```python
print(summary.steps, summary.rejections, summary.newton_iterations)
print(summary.time, summary.wall_time)  # time reached, seconds in the loop
print(summary.stop_reason)  # set when bores.stop() ended the run
print(summary.maximum_mass_balance_error)  # fraction of pore volume
print(summary.ledger)  # material balance by component
df = summary.report.as_dataframe()  # the deck's SUMMARY vectors, FOPR, WBHP, ...
```

`summary.report` holds the vectors the deck's `SUMMARY` section asked for. `as_dataframe()` gives a pandas table (polars is also supported), one column per vector.

### When a run fails

A run that cannot go on raises `bores.errors.SimulationCaseError`. Its `summary` is what the run did until then, and its `__cause__` is the error that broke it. `bores.stop()` and an `EndRun` action end a run without an error.

```python
from bores.errors import SimulationCaseError

try:
    *_, summary = bores.run(case)
except SimulationCaseError as error:
    print(error, "caused by", repr(error.__cause__))
    if error.summary is not None:  # None if the case was refused before it ran
        print(error.summary.steps, error.summary.time)
```

### Stop a run from elsewhere

`bores.stop("why")` ends the run of the current context after the step it is on. To stop a run from another thread, or to stop one of several, give it a handle:

```python
handle = bores.RunHandle(id="base")
worker = threading.Thread(target=lambda: [None for _ in case.run(handle=handle)])
worker.start()

handle.stop("Out of time.")          # the run ends after its current step
bores.stop("Out of time.", target="base")  # the same, by id
bores.is_running(target="base")      # whether it is still going
```

A `RunGroup` holds the handles of several runs: `group.stop("why")` stops all of them, and `group.stop("why", members=["a"])` stops some. A handle serves one run, and its id has to differ from every run going. The run ends with `RunSummary.stop_reason` set, and yields its last state first when states were asked for.

### The state

`update.state` holds the reservoir's and wells' states at that time, in the case's `output_dtype` (float64 unless you choose float32, which halves the memory of every state you keep; the solve itself always runs in float64):

```python
reservoir = update.state.reservoir
reservoir.pressure, reservoir.water_saturation, reservoir.oil_saturation, reservoir.gas_saturation
reservoir.solution_gor  # dissolved gas, per cell
update.state.wells  # rates and bottom-hole pressures per well, or None
update.state.time
```

Arrays are flat, one value per cell of the grid. To draw one on the grid:

```python
import pyvista as pv
from bores.grids.utils import make_pyvista_mesh

mesh = make_pyvista_mesh(
    case.model.reservoir.grid,
    cell_data={"So": reservoir.oil_saturation},
    use_hexahedra=True,
)
mesh.plot(scalars="So", show_edges=True)
```

## Stream a run to disk

A long run should not have to fit in memory. `bores.states_of` turns a run into a stream of model states, and `DataStream` writes them to a store as they arrive, in the background if you like. Pick the backend by the file extension: `.h5`, `.zarr`, `.json` or `.yaml`.

```python
from bores.blackoil.state import BlackOilModelState
from bores.serde import DataStream, open_store

store = open_store("spe1.h5")  # HDF5; the store is created on the first write
states = bores.states_of(case.run(yield_states=True))

with DataStream(
    BlackOilModelState,
    source=states,
    store=store,
    batch_size=10,  # write ten states at a time
    background_io=True,  # on a thread, so the solve never waits for the disk
) as stream:
    for state in stream:  # drive the run; each state is saved as it passes
        print(f"day {state.time:7.1f}  mean pressure {state.reservoir.pressure.mean():8.1f}")
```

Come back to the run whenever you like, and read only what you need. Nothing is loaded until you ask for it:

```python
stream = DataStream(BlackOilModelState, store=open_store("spe1.h5"))
last = stream.last()  # the final state
for state in stream.replay(indices=[0, 10, 20]):  # or `predicate=` on the entry's metadata
    print(state.time)
```

Read one field, or a few cells of it, without the rest of the state with `store.load_array(("reservoir", "pressure"), index=10, selection=slice(0, 100))`. Code that has to keep control of its own loop can leave out `source` and call `stream.put(state)`.

HDF5 (`.h5`) and Zarr (`.zarr`) both compress the arrays without loss. A state with 113,000 cells, 21 MB in memory, takes about 270 ms to write and 7.3 MB on disk with HDF5, and 130 ms and 7.2 MB with Zarr. HDF5 makes one file that most tools can open. Zarr makes a directory with about 50 files for such a state, can be read while the run still writes, and loses nothing but the last state if the run is killed. The options of each store go to `open_store`, or to `to_file(..., store_options={...})`:

```python
open_store("spe1.h5", compression="gzip", compression_opts=6)  # smaller, slower; None for no compression
open_store("spe1.zarr", compressor="lz4")  # half the time, files about 15% larger
```

JSON and YAML are for small, readable files: they hold everything in memory and store arrays as text.

A store has one writer at a time and any number of readers: opening it for writing takes a lock on a hidden file beside it (released by the system if the process dies), and a second writer gets an error that names the process that holds it. Readers need no lock, so a Zarr store can be read while a run writes it; an HDF5 file cannot (HDF5 locks it), which is the reason to keep the states of a long run in Zarr, one store for each member. `dump` writes the new content next to the old and swaps it in when it is complete, so a failure keeps the old entries. Zarr checks a checksum of every array it reads and raises an error that names the damaged entry (the others still load by index); a writer that is killed loses at most the entry it was writing. HDF5 refuses a write that would fill the disk (`minimum_free_space=`) instead of crashing, though a kill during an HDF5 flush can still damage the file.

Keep every tenth state with `save=lambda state: ...`, stop on a condition with `stream.until(...)`, or checkpoint with `checkpoint_store=` and `checkpoint_interval=` so a crash costs minutes, not the run.

### Network file systems and Windows

On a network drive a store has one writer at a time between machines only if the drive passes locks on. NFS 4, NFS 3 with its lock service and SMB do with their default options. NFS mounted with `nolock` or `local_lock`, SMB with `nobrl`, and sshfs do not: write from one machine only. BORES finds those mounts on Linux (and NFS with `nolocks` or `locallocks` on macOS) and logs a warning once for each directory when a store is written there, and refuses an ensemble results directory there. If the machine that holds a store disappears, an NFS 4 server frees the store after about 90 seconds; NFS 3 may keep it until that machine is back.

`dump` replaces a store. Loops that read a Zarr store while another process dumps to it may have to start again; appending does not disturb them.

HDF5 locks the file it has open. If a drive has no locks, opening can fail with "unable to lock file". Write to a local disk and copy the file, or use Zarr. Setting `HDF5_USE_FILE_LOCKING=FALSE` turns the check off and does not make shared writing safe.

On Windows, a program that has an HDF5, JSON or YAML file open keeps `dump` from replacing it; the write fails after about a second and the old file stays. Windows 10 version 1607 or newer is the oldest that is meant to work, because it is the first with long path support. A file marked read-only cannot be replaced there: clear the flag first.

## Run an ensemble

`bores.run` also takes several cases, or an `Ensemble` with names and policies. A member is a case, a deck with the changes that make it differ (`DeckMember`), or a function that builds the case from the member's parameters:

```python
base = bores.DeckFile("path/to/MODEL.DATA", encoding="utf-8")


def with_vertical_permeability(factor):
    case = bores.SimulationCase.from_deck(base, temperature=200.0)
    return change_permeability(case, factor)  # your own function, returning case.update(...)


samples = bores.sample_latin_hypercube({"factor": (0.1, 2.0)}, count=20, seed=7)
ensemble = bores.Ensemble(
    [
        bores.Member(id=f"kv-{number}", case=with_vertical_permeability, parameters=sample)
        for number, sample in enumerate(samples)
    ],
    name="kv",
    output=bores.EnsembleOutput(directory="results/kv", history=True),
)

for update in bores.run(ensemble, display="bar"):
    if update.result is not None:  # a member ended
        print(update.member, update.result.status.value)

summary = update.summary
summary.as_dataframe()  # one row per member: status, parameters, steps, failure
summary.results["kv-3"].load_report().as_dataframe()  # the deck's SUMMARY vectors of one member
summary.results["kv-3"].load_history().steps_table()  # its steps, kept because of history=True
```

The members run one after another in this process. With `executor="process"` several run at once, each in a worker process. A deck or a function is the light way to give a member: its case is built just before it runs and dropped when it ends, and the summary vectors go to disk instead of memory.

```python
def main():
    ensemble = bores.Ensemble(members, name="kv", executor="process")
    for update in bores.run(ensemble, display="panel"):
        ...


if __name__ == "__main__":
    main()
```

- **The main guard is required** with worker processes, on every platform. A worker imports your script to find its functions. Without `if __name__ == "__main__":` that would start the ensemble again, so the run ends with an `EnsembleError` that says so. Functions, metrics and `member_observers` have to be at the top level of a module or of the script: a lambda or a function in a notebook cell cannot be sent to a worker.

- **Workers and threads** are chosen so that workers times threads stays within the physical cores, and the members within 80% of the free memory (a container's limits count). `worker_count`, `thread_count` and `memory_budget` override that. A `thread_count` alone leaves as many workers as the cores have room for. Many small cases gain the most. Two large ones, which each keep all cores busy already, finished only 1.3 times faster than one after the other. A worker keeps to its threads with each of numba's threading layers: TBB, OpenMP and `workqueue`, the one numba falls back on. TBB still starts a thread per core in each worker, but those it does not use sleep. TBB and OpenMP were equally fast, and members took about 1.3 times as long with `workqueue`, which is what macOS uses unless numba finds an OpenMP library. TBB is optional: `uv sync --extra tbb` in this repository, or `uv add "bores-framework[tbb]"`, on Windows and x86-64 Linux. On Linux, numba finds TBB in a virtual environment only if `LD_LIBRARY_PATH` has the environment's `lib` directory when Python starts, or if the system has TBB 2021.6 or newer. `NUMBA_THREADING_LAYER` picks a layer for the workers too, a `numba.config.THREADING_LAYER` set under the main guard does not.

- **The first member, the pilot, takes its first step before the others take theirs**, since it compiles the kernels that are not in numba's cache yet. The other workers start and build their cases meanwhile and wait just before their first solve, so with a full cache the wait is short. With an empty cache the compiling can take more than 15 minutes and 1.5 GB, and the display says `compiling` meanwhile. A pilot that ends without a step hands over to a member that waits. A few kernels that run while a case is set up may still be compiled by more than one worker with an empty cache. `scheduler_options=SchedulerOptions(pilot=False)`, from `bores.simulation.ensemble.scheduler`, turns it off, and `SchedulerOptions(build_timeout=1800)` fails a member, the pilot included, that takes no step within that many seconds of its start (`None`, no limit, by default), since `member_timeout` counts from the first step.

- **Ctrl-C** stops the members after their current step and then raises `KeyboardInterrupt`. Members that take longer than `SchedulerOptions.grace` (ten seconds) are killed, and a second Ctrl-C kills them at once. A third one raises wherever the code is, to get out of an observer that hangs. A SIGTERM to all processes, as when the time of a cluster job is up, also lets the members stop in order and write their results.

- **A worker that crashes** or runs out of memory fails only its own member, which is tried once more in a new worker. A retry is announced: `EnsembleEvent.MEMBER_RETRIED` is yielded with the new `attempt` and the `failure` that caused it (its `result` is `None`), the observers' `on_member_retry(member, attempt, failure)` hook is called, and the log, the bar and the panel show it. `MemberResult.peak_memory` is the most memory a member's process had. A worker is replaced after a member that failed, with one exception: an ordinary Python exception raised while the member's case is built or checked, before its run starts (a bad deck, a build function that raises, a case that fails its validation) keeps the worker, so the next member does not pay the import and the kernels again. A crash, a signal, a lack of memory, a time limit, an exit of the build function and a failure after the run began still replace it. A worker keeps the deck it parsed last, so members of one deck parse it once. Workers get the storage precision of the process that runs the ensemble (`with_precision`), but not its logging setup: set that up at the top of the module that holds your functions if the workers should log.

- **Windows and macOS** are meant to work the same way, but have had less testing than Linux. On Windows at most 29 workers run at once, whatever `worker_count` says. Ctrl-Break ends an ensemble as Ctrl-C does, but with `SystemExit(149)`, as SIGTERM does with `SystemExit(143)` elsewhere. Closing the console window ends the workers at once, and the members that ran have no result. A program frozen into an executable needs `multiprocessing.freeze_support()` as the first line under the main guard. Paths longer than 259 characters need long paths turned on in Windows: if the longest file of a member would be longer, the ensemble refuses the directory and says how long it would be, so keep the results directory short.

- **Failures**: a member that fails does not raise or stop the others. Its result has the error and its traceback, and `summary.raise_for_failures()` raises if you need all of them. `Ensemble(..., maximum_failures=0)` stops at the first failure and raises `EnsembleError`; `member_timeout=3600` ends members that take longer than that from their first step.

- **Scheduling happens when you ask for the next update.** The members run in the workers meanwhile, but starting the next member, stopping one that ran too long and the retry of a failed one are done inside `next`. A loop body that takes ten minutes leaves the workers that finish meanwhile idle for that long. Keep the body short, and do slow work in `observers=` or `member_observers=`. If the loop may end early, with a `break` or an exception, wrap the generator: `with contextlib.closing(bores.run(ensemble)) as updates:`. Closing stops the running members after their current step and ends the workers, and the summary keeps their results.
- **Stopping**: `bores.stop()` in the loop stops the ensemble. Each member's run id is `"<ensemble>/<member>"`, so `bores.stop(target="kv/kv-3")` stops a running one. Pass `group=bores.RunGroup(name="kv")` to `run` to hold all the handles: `group.stop()`, or `group.members()["kv-3"].stop()` also before its turn.

- **Results and resuming**: without a `directory`, files go to a temporary one that is removed with the results. With one, `EnsembleOutput(directory=..., resume=True)` skips the members that finished in an earlier run. A member is known by its id, its parameters and what its case is made from: the deck's path with the options and changes (a deck also counts as the same if its path relative to the results directory, or its size and content, matches, so a project moved to another mount point or drive resumes; files it includes are not read), the function's name, or the values of a built case. A finished member that differs in one of them is refused, with a `ValidationError`. A change inside a deck's files or a function is not noticed. A member that finished without a history is run again if this run asks for `history=True`. Give members an id or parameters if a function made on the spot, such as a lambda, sets them apart. One ensemble at a time can write to a directory. The directory can be on a network drive, and another machine can resume it. The history of a running member may only show there once the member ends. If the disk fills up, the run goes on and the member's `result.warnings` says where its history ends. An id names a directory, so it has at most 200 characters, letters, digits, `_`, `-` and `.` only, differs from the others by more than case, and is not the name of a Windows device such as `con` or `nul`.

- **Model states**: `EnsembleOutput(directory=..., states=True)` makes every member write the states a single run would yield into a store of its own, `members/<id>/states.zarr`, from the process that runs it, so nothing travels to the parent. `states` also takes a collection of step numbers, a function of the step's report, or a `bores.StateOutput` for the format (`"zarr"` or `"hdf5"`), a `save` function of the state, the `DataStream` settings (batch size, background thread, queue, checkpoints), `dtype` (the states of the run as they are, if `None`) and `on_write_error`: `"raise"` fails the member with `FailureKind.STORAGE`, `"stop"` stops it, `"ignore"` goes on and counts the failure in `MemberProgress.state_failures` and the member's warnings. The states written before a member fails, stops or is killed stay readable. Functions have to be picklable. `EnsembleEvent.STATE_SAVED` tells that more states can be read, and `result.load_states()` gives a `MemberStates`: `steps`, `times`, `load(step=...)`, `load(time=...)`, `load_latest()`, a loop over it (one state in memory at a time, over the states written when it starts) and `stream()`, a `DataStream` to read. A directory needs room for a state beyond `minimum_free_space`, which is checked before each state. `run(ensemble, yield_states=...)` stays refused.
- **Settings with defaults**: `Ensemble(..., memory_tolerance=1.25)` is how many times the memory assumed for a member it may use before its measured memory is counted instead, and `message_causes=5` is how many errors of a chain of causes a failure message takes in. `progress_interval=0.25` is the seconds between progress reports of a member. The memory a member is assumed to need is `worker_memory_floor` (350 MiB) plus `memory_per_cell` (7 KiB) for each active cell. With worker processes, `memory_fraction=0.8` is the share of the available memory used when there is no `memory_budget`, `serial_row_limit=4096` is the cells up to which members get one thread, `growth_limit=1.25` is how far a worker's memory may stay above that after its first member before it is replaced, `low_memory` (bytes, 350 MiB) is the free memory below which a killed or aborted worker is put down to memory, and `exit_timeout=5.0` is the seconds an idle worker has to exit. The exit signals that count as memory-like and the Windows handle limit are fixed. The files of a results directory are named by `EnsembleOutput(manifest_file="manifest.json", result_file="summary.json", report_file="report.json", history_file="history.jsonl")`: plain file names, all different. The manifest records the last three, so a directory is read, and resumed, with the names it was written with. The manifest's own name is what finds a directory, so give the same one when you resume. The extension of `manifest_file`, `result_file` and `report_file` (`.json`, `.toml`, `.yaml` or `.yml`) is the format of that file; YAML needs the `yaml` extra and TOML the `toml` extra, a missing one is an error when `EnsembleOutput` is made, and TOML leaves out the keys that are `None` (they read back as `None`).
- **Watching**: `display` is `"bar"`, `"log"` or `"panel"` (a table of the members). `observers` takes `EnsembleObserver`s: subclass it, or write any class with one or more of its hooks (`on_ensemble_start`, `on_member_start`, `on_member_progress`, `on_member_retry`, `on_member_end`, `on_ensemble_end`). They hear of each member's start, retry, end and latest step, at most four times a second. The step of an ensemble's progress has no `wells`, which would make every message large for a field of many wells: use `member_observers` or the history for them. `member_observers=lambda member: [...]` gives each member's run ordinary observers of its own, which see every step, and `metrics` are recorded for every member.

## Edit a case without rebuilding it

Cases and their parts are frozen. `update` returns a changed copy that shares everything you did not touch, so it is cheap even on a large grid.

```python
case = case.update(title="tighter tolerance")

# A field can also be a function of its current value, to change something inside it:
case = case.update(
    runspec=lambda r: r.update(
        newton_options=lambda o: o.update(newton_tolerance=1e-4),
        timer=lambda t: t.update(simulation_time=3650),
    ),
    schedule=new_schedule,
)
*_, summary = bores.run(case)
```

`bores.update(obj, ...)` does the same for anything, including a `Reservoir`, a `BlackOilModel`, a dict or a named tuple. A copy starts clean: it has its own timer and summary, so it runs from the start even if the case it came from has already run. A case itself is run once, and a second run of it is refused. A misspelt field is refused with the closest name (`did you mean 'runspec'?`), the unit system is changed with `convert` and never relabelled, and the object's own checks run again on the result.

## Watch a run: display, history and observers

`case.run` (or `bores.run(case)`) shows nothing unless asked. Pass `display` to watch it, and observers to record it.

```python
history = bores.HistoryObserver()
for update in case.run(yield_states=True, display="panel", observers=[history]):
    pass

print(history.describe())  # steps, cuts, Newton iterations, wall-time percentiles
print(history.summary_table())  # one-row-per-run table
steps = history.steps_table()  # a DataFrame, one row per accepted step
cuts = history.rejections_table()  # one row per cut step, with the reason
wells = history.wells_table()  # per-well values over the run
```

`summary.describe_profile()` is a text block of where a run's time went (assembly, well resolution, convergence checks, linear setup and solve, update, step start and end, timestep control, schedule, output), each with its share of the run and the share that went into cut steps, then the linearizations, Newton and linear iterations. `summary.profile_totals()` is the same as numbers, every step report carries `report.profile`, and the run logs the block at its end.

Profiling is on by default. Turn it off with `case.run(profile=False)`, with `output_options.profile=False` on the run spec, or for every run with the environment variable `BORES_PROFILE=0` (the run argument wins over the spec, and the spec over the variable). A run that is not profiled reads no clock for it, and `summary.profile` and `report.profile` are `None`.

`LivePanelObserver(sections=[...])` shows only some sections of the live panel: `"run"`, `"setup"`, `"solver"`, `"convergence"`, `"reservoir"`, `"time"`, `"metrics"`, `"wells"` and `"cuts"` (all by default; `bores.simulation.monitoring.PANEL_SECTIONS` lists them). Pass the observer with `observers=[...]` instead of `display="panel"`.

`display` is `"panel"` (a live panel with the step, Newton iterations and ETA), `"bar"` (a progress bar), `"log"` (one log line per step) or `"none"`. `every=10` shows or logs every tenth step. When the run does not need its states, `for _ in case.run(display="panel")` is enough.

### Write your own observer

Subclass `RunObserver` and override only the hooks you need: `on_run_start`, `on_step_accepted`, `on_step_rejected` and `on_run_end`. Every hook does nothing by default. Any other class with one or more of these hooks works too, and an object with none is refused.

```python
class PressureWatcher(bores.RunObserver):
    """
    Watches a run and prints the number of active cells and components at the start, any cuts, rejections and the final wall time.
    """

    def on_run_start(self, info):
        print(f"{info.n_active_cells} active cells, components {info.components}")

    def on_step_accepted(self, report):
        if report.cuts:
            print(f"step {report.step} needed {report.cuts} cut(s)")

    def on_step_rejected(self, report):
        print(
            f"rejected at day {report.time:.2f}: {report.reason}, worst cell {report.worst_cell}"
        )

    def on_run_end(self, summary, error):
        print("failed" if error else f"done in {summary.wall_time:.0f} s")


bores.run(case, observers=[PressureWatcher(), bores.LogObserver(every=10)])
```

A `StepReport` carries `step`, `time` (days), `step_size`, `cuts`, `newton_iterations`, `switches`, `maximum_pressure_change` and `maximum_saturation_change`. A `RejectionReport` describes a cut attempt, including its `reason` and the per-equation `cnv` when it failed. `LogObserver` formats summaries of accepted and rejected steps as log messages on `bores.simulation.progress`; accepted-step messages follow `every`, while rejected-step messages are always logged. It also logs when the run starts and ends. Use `HistoryObserver` or a custom observer to inspect the full reports.

## Metrics

A metric is a number recorded at the end of accepted steps. It shows up in the panel, the log lines and a column of `history.steps_table()`.

```python
@bores.metric(name="mean pressure", unit="psia", format="{:.1f}", every=5)
def mean_pressure(context):
    return (
        context.state().reservoir.pressure.mean()
    )  # state() copies every array: call it sparingly


@bores.metric(name="Newton per step")
def newton(context):
    return context.report.newton_iterations  # cheap: read from the report


history = bores.HistoryObserver()
bores.run(case, observers=[history], metrics=[mean_pressure, newton, bores.process_rss])
```

A metric that raises is warned about once, recorded as `NaN` and dropped after repeated failures, so it never ends a run. Returning `None` skips the step. `bores.process_rss` and `bores.peak_rss` are ready-made memory metrics (they need `psutil`).

## Tune the solver

```python
options = bores.NewtonOptions(maximum_newton_iterations=15, newton_tolerance=1e-5)
bores.run(case, newton_options=options)
```

`NewtonOptions` also holds the relaxed tolerance, the mass-balance tolerance, the linear-solver settings and `strict_well_newton_iterations` (the wells are solved to `WellSolveOptions.well_convergence_tolerance`, `1e-6` relative to the well's rate, for that many Newton iterations of a step and to `relaxed_well_convergence_tolerance`, `1e-3`, after them; a well that misses the strict one is solved again with the relaxed one). A deck's `TUNING` `MXWSIT` and `MXWPIT` can raise `maximum_well_iterations` and `maximum_well_pressure_iterations`. Run-wide physics and output settings (`RunSpec` and the `*Options` classes) come from the deck's `RUNSPEC`, `TUNING` and `OPTIONS` sections, or can be set on the case.

## Logging

BORES logs through the standard `logging` module under the `bores` logger. Importing it installs no handler and prints nothing. Turn logging on when you want it:

```python
bores.configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": "logs/wells.log",  # a channel to its own file
        "level>=WARNING": "logs/problems.log",
        "*": "stderr",  # the rest, coloured on a terminal
    },
)
```

A sink is `"stderr"`, `"stdout"`, a file path, `"loguru"`, a callable or an object with `write(event)`. Routes match a logger name pattern, a field (`"well=PROD-1"`) or a level (`"level>=WARNING"`). Records carry fields such as `step` and `time_days`, and `format="json"` writes one JSON object per line. Environment variables `BORES_LOG`, `BORES_LOG_FILE` and `BORES_LOG_FORMAT` are read with `configure_logging(from_environment=True)`. `NO_COLOR` turns colour off and `FORCE_COLOR` forces it on.

## Security

BORES reads files as data and refuses what it cannot read safely: stores run no code from a file, open no other file for it and limit what a file may make it allocate (`load_limits(array_bytes=..., entry_bytes=...)` lowers the limits for one call; the defaults are 8 GiB for an array and 32 GiB for an entry). A results directory refuses symbolic links and files that are not what they claim, with `UnsafePathError` or `UnsafeDataError`. These two errors are not `ValueError` or `OSError`, so code that retries after "damaged data" does not take them.

What code cannot fix is yours to keep in mind:

- Never unpickle a case, a `RunSpec` or an ensemble member that you did not write.
- A deck's `INCLUDE` may name any file the process can read. Pass `include_root=` to `DeckFile` or `DeckMember` to confine includes to one directory, and do not show parse errors to whoever sent the deck. Meshes of Abaqus, XDMF and MED name other files and are read only with `load_mesh(..., allow_external_files=True)`.
- Use a results directory that only you or people you trust can write to. Read the results of someone else; do not resume into them. Files follow the umask, so use `umask 077` or `EnsembleOutput(private=True)` for a directory only you can open. `summary.json` holds the path of the deck and, for a failed member, the traceback.
- Numba's cache directory must be writable by you alone; BORES warns once when it is not.
- HDF5 and the compressors are C libraries: keep them up to date, and read files from strangers in a process with few rights.

## Features

- **Grids**: Cartesian, corner-point and polyhedral, with faults, NNCs and transmissibility multipliers; GRDECL, VTU, meshio and Gmsh input and output.
- **Fluids and rock**: black-oil PVT from correlations or tables, relative permeability (Brooks-Corey, LET, tabular, three-phase mixing rules, hysteresis), capillary pressure (Brooks-Corey, Leverett J, Van Genuchten, tabular), end-point scaling, `JFUNC`, `SWATINIT`, rock compressibility by region.
- **Initial state and boundaries**: equilibration with transition zones, wet gas and depth tables; Carter-Tracy and Fetkovich aquifers and flux aquifers through `AQUANCON`.
- **Wells and schedule**: BHP and rate control, multi-lateral wells, wellbore hydraulics (homogeneous, Beggs and Brill, Hagedorn and Brown, Gray, Woldesemayat and Ghajar; the weight and friction of a well's column are held over a time step), crossflow that returns the stream of the well, VFP tables, every well of a step resolved in one parallel compiled pass (a well that cannot be resolved is named, with the reason, once the others are written), and events (time, step, date, interval, threshold, `AllOf`/`AnyOf`) for time-varying behaviour.
- **Time stepping and output**: adaptive steps that follow CFL, saturation, pressure, material balance and Newton signals and land on report times; summary vectors to pandas or polars; HDF5, Zarr, JSON and YAML storage.
- **Linear solvers**: BiCGSTAB, GMRES, CG and direct, with ILU, AMG and CPR preconditioners.

**Planned**: Todd-Longstaff miscible flooding, a visualization API (time series, maps, 3D), and post-simulation analysis (recovery factors, sweep efficiency).

## Development

BORES needs Python 3.10 or newer. Clone the repository and let [uv](https://docs.astral.sh/uv/) set up the environment:

```bash
git clone https://github.com/ti-oluwa/bores.git
cd bores
uv sync
```

The tests mirror `src/bores` (`tests/wells` for `bores.wells`, and so on) and are marked by package, so you can run a slice with `make`:

```bash
make test                    # everything except the slow tests
make test-all                # slow tests included
make test-wells              # one package (also test-grids, test-deck, test-timestep, ...)
make test-wells ARGS="-x -k summary"
make check                   # ruff lint and format check
```

See [tests/README.md](tests/README.md) for the markers and how tests are written.

## Contributing

BORES is being developed by a graduate petroleum engineer with just theoretical/research knowledge and little experience. The project does not have the benefit of decades of field/research experience backing its implementation (at least in code), so contributions, issues, bug reports and fixes from students, researchers, and domain experts are very welcome and appreciated.

**Reporting issues**: If you find bugs, inaccuracies in the physics, or unexpected behavior, please [open an issue](https://github.com/ti-oluwa/bores/issues) on GitHub with a clear description and, if possible, a minimal example that reproduces the problem. Even better, draft a fix and submit a pull request for review.

**Improvements**: Pull requests for bug fixes, documentation improvements, and enhancements that fall within the scope of a black-oil reservoir simulation framework are welcome. Please keep changes focused and well-tested (run `make test` and `make check` first). Given the migration in progress, it's worth opening an issue first to check a change still fits before putting work into a PR.

**Out of scope**: Changes that go beyond the black-oil formulation (compositional simulation, thermal recovery, etc.) are outside the current scope of the project.

## License

See [LICENSE](LICENSE) for details.
