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

## Work in progress

BORES is going through a major migration, from a purely Cartesian grid model to a fully free-form one (corner-point, unstructured, NNCs). Much of the framework is being rebuilt as part of that. The API on `main` does not match the published docs or the latest PyPI release, so the quick example below is closer to what is usable today.

**Working**

- Deck parsing: grid, PVT, saturation functions, regions, equilibrium, wells, schedule, `SUMMARY`, `TUNING`, and the `BOX`/`EQUALS`/`ADD`/`MULTIPLY`/`COPY` operators.
- Grids: Cartesian, corner-point and polyhedral construction, faults, NNCs, transmissibility multipliers, `MAPAXES` (mirrored axes included), GRDECL, VTU, meshio and Gmsh input and output.
- PVT (correlations and tables), relative permeability and capillary pressure models, rock compressibility by region.
- Initialization and equilibration, including `PBVD`/`PDVD`, `RSVD`/`RVVD` and wet gas.
- Boundary conditions: Carter-Tracy and Fetkovich aquifers, flux aquifers, attached through `AQUANCON`.
- Wells: BHP and rate control, multi-lateral wells (deck `WELSEGS`/`COMPSEGS`), well index conventions, and a schedule and event API for time-varying well and group behaviour.
- Adaptive time stepping, summary vectors, linear solvers with preconditioners, and storage backends with serialization.
- `SimulationCase.from_deck`: one call from a deck to a compiled model, initial state and schedule. The run workspace (reservoir, wells, boundary conditions) builds lazily on first access through `case.workspace`.

**Working, with limits**

- End point scaling (`ENDSCALE` with `SWL`, `SWCR`, `SWU`, `SGL`, `SGCR`, `SGU`, `SOWCR`, `SOGCR`, `KR*`, `PC*`, `SCALECRS`) applies to tabulated curves, two-phase tables (gas-water included), tabulated hysteresis curves, and parametric models (Brooks-Corey, LET, a blended Killough), the same way in the initial equilibrium and the simulator.
- `JFUNC` sets each cell's `PCW`/`PCG` from its porosity and permeability, and `SWATINIT` scales each cell's oil-water capillary pressure curve when equilibrium uses a tabulated one.
- Not yet: plain Killough and Carlson hysteresis on parametric curves, `PPCWMAX`, and `DIRECT` (refused with an error; `IRREVERS` alone is ignored with a warning).

**Not started**

- The main solver kernel(s): a fully implicit kernel first, with IMPES possibly later. Neither is wired up on `main`, so `bores.monitor(...)`-style runs do not work yet. Everything up to a compiled, ready-to-run case does.
- Coupling the well module (done) to the solver kernel, once it exists.

**Planned order of work**: the solver kernel(s) and the well coupling, then testing and finalizing.

## Installation

```bash
pip install bores-framework
```

Or with [uv](https://docs.astral.sh/uv/):

```bash
uv add bores-framework
```

The PyPI release lags behind `main` quite a bit right now given the migration above, so if you want to try the current deck-based API, installing from `main` directly is the better bet:

```bash
uv add "git+https://github.com/ti-oluwa/bores.git@main"
```

## Quick Example

`SimulationCase.from_deck` is the recommended way to load a model: point it at an Eclipse/GRDECL-style `.DATA` file and it builds the grid, PVT, saturation functions, rock model, boundary conditions, wells, and schedule off it, then resolves an initial reservoir state, all in one call.

```python
from bores.deck import DeckFile
from bores.simulation.case import SimulationCase
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

df = DeckFile("path/to/model.DATA", encoding="utf-8")

# One call loads the compiled model, initial reservoir state, and schedule, all read from the deck.
wellbore = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=df.unit_system)
case = SimulationCase.from_deck(df, tubing_performance=wellbore, temperature=200.0)

grid = case.model.reservoir.grid
print(f"cells: {grid.n_cells}, faces: {grid.n_faces}, bbox: {grid.bounding_box}")
print(f"mean initial pressure: {case.initial_state.pressure.mean():.1f}")
print(f"wells: {list(case.model.wells.names) if case.model.wells else []}")
print(f"scheduled items: {len(case.schedule)}")
```

If you want more control than a deck gives you, or you're building a model by hand rather than loading one, every piece `SimulationCase` builds internally (`Grid`, `PVT`, `SatFunc`, `Rock`, `Reservoir`, `BlackOil`, `WellSystem`, `BoundaryConditions`) is still usable on its own, `load_case`/`SimulationCase.from_deck` just wires them together for you.

See `examples/` for a fuller version of this, including grid visualization with PyVista.

## Features

Not all of this is fully tested yet.

**Model input**

- Eclipse/GRDECL-style deck parsing, with `SimulationCase.from_deck` to load a compiled model, initial state and schedule in one call.

**Grids**

- Cartesian, corner-point (free-form) and polyhedral grids, with faults, NNCs and transmissibility multipliers.
- Import and export for GRDECL, VTU, meshio formats and Gmsh.

**Fluids and rock**

- Three-phase black-oil PVT, correlation-based (Standing, Vazquez-Beggs, Hall-Yarborough, and more) or table-based.
- Relative permeability (Brooks-Corey, LET, tabular) with three-phase mixing rules, including hysteresis.
- Capillary pressure (Brooks-Corey, Leverett J-function, Van Genuchten, tabular), end point scaling, `JFUNC` and `SWATINIT`.
- Rock compressibility by region (`ROCK`, `ROCKOPTS`, `ROCKTAB`).

**Initial state and boundaries**

- Initialization and equilibration, including capillary transition zones, wet gas, and dissolved-gas and vaporized-oil depth tables.
- Carter-Tracy and Fetkovich analytic aquifers and flux-specified aquifers, attached to grid faces through `AQUANCON`.

**Wells and schedule**

- Wells with BHP and rate control, multi-lateral wells, wellbore hydraulics (homogeneous, Beggs and Brill, Hagedorn and Brown, Gray, Woldesemayat and Ghajar) and VFP tables.
- A schedule and event API (time, time step, date, interval and threshold events, with `AllOf`/`AnyOf`) for time-varying well and group behaviour.
- Adaptive time stepping (`Timer`): step sizes follow CFL, saturation, pressure, material-balance and Newton signals, land exactly on report and event times, recover from rejected steps, and can be built from `TSTEP`/`DATES` and `TUNING`.
- Summary vectors (`FOPR`, `WBHP`, `FOIP`, `RPR`, ...) recorded to a `SummaryReport` from the deck's `SUMMARY` section, exportable to pandas or polars.

**Solvers and storage**

- A `units` module for unit systems and conversions, with unit-system contexts.
- Linear solvers (BiCGSTAB, GMRES, CG, direct, and more) with ILU, AMG and CPR preconditioners.
- HDF5, Zarr, JSON and YAML storage backends with serialization.

**Planned**

- Coupling the well module to the solver kernel.
- A fully implicit solver kernel, with IMPES possibly following.
- Todd-Longstaff miscible flooding (solvent support). The correlations and model option exist; the solver side does not.
- A visualization API for model state and results (1D time series, 2D maps, 3D rendering).
- Post-simulation analysis (recovery factors, sweep efficiency, front tracking).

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
