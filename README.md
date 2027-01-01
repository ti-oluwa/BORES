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

BORES is a black-oil reservoir simulator written in Python.

You can define a field (its rock, its fluids, its wells and what you plan to do with them), and it steps that field forward in time. What you get back are pressures, saturations, well rates and material balances, as plain arrays and tables you can work with. It handles the three fluids of the black-oil model (oil, water and gas), including gas that dissolves in oil.

It is made for students, researchers and engineers who want to see how a simulator works, change it, and script it. You can try an idea in minutes, or set a few hundred cases running overnight.

> [!IMPORTANT]
> BORES is for **education, research and prototyping**. It isn't production-grade, and its results have only been compared with another established simulator on a limited set of cases. Please don't use it for business or regulatory decisions.

**Documentation:** [https://ti-oluwa.github.io/BORES](https://ti-oluwa.github.io/BORES)

## Install

```bash
pip install bores-framework          # or: uv add bores-framework
uv add "git+https://github.com/ti-oluwa/bores.git@main"   # the latest code, ahead of PyPI
```

You need Python 3.10 or newer. Don't be surprised if your first run takes a few minutes, because the solver's inner loops compile then. They're cached, so every run after that starts straight away.

Some things need an optional extra. Tables of results come with `pandas`, which is installed for you, and `polars` works too if you prefer it. `.h5` stores need `hdf5`, `.zarr` stores need `zarr`, 3D views need `pyvista`, and mesh files need `meshio`. There are also `loguru`, `tbb`, `yaml` and `toml`. You add one like this, `uv add "bores-framework[polars,hdf5]"`.

## What you can do with it

You can copy and run the examples below as they are. They use the SPE1 benchmark deck from this repository, `data/spe1/SPE1CASE1.DATA`, and you can swap in a deck of your own whenever you like.

### Simulate a reservoir

Let's start with the basics. You load a model from an Eclipse-style `.DATA` deck and run it. As it runs, `bores.run` hands you the model state after every accepted time step, so you can look at it, plot it, or stop early.

```python
import bores
from bores.deck import DeckFile
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

deck = DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
tubing = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)


def load_spe1():
    return bores.load_case(deck, tubing_performance=tubing, temperature=200.0)


case = load_spe1()

for update in bores.run(case, yield_states=True):
    state = update.state
    print(f"day {state.time:7.1f}  mean pressure {state.reservoir.pressure.mean():8.1f}")

summary = update.summary
print(summary.steps, "steps,", summary.rejections, "cut and retried")
```

A case object runs only once, so the examples below call `load_spe1()` again when they need a fresh one.

Before it starts, `bores.run` checks your case. If something is wrong, such as cells with no pore volume, it warns you or refuses to run. You can pass `validate=False` if you want to skip that check. It also estimates how much memory the run needs. If that's more than the machine can give, it refuses to start with a `MemoryLimitError`, and it stops the run if the process grows past the limit later on (`RunSpec.memory_options` sets the limit).

A **state** is a snapshot of the reservoir at one moment. It holds the pressure, the water, oil and gas saturations and the dissolved gas of every cell, plus the rate and bottom-hole pressure of every well. The arrays are flat, with one value per cell, and `case.model.reservoir.grid` tells you where each cell is.

So which value belongs to which cell? Cells are numbered from 0. The index `i` (x) runs fastest, then `j` (y), then `k` (z, the layers), so `index = i + j*nx + k*nx*ny`. The grid can convert in both directions, and you can reshape a flat array into a cube with `order="F"`:

```python
grid = case.model.reservoir.grid
nx, ny, nz = grid.dimensions

n = grid.flat_index(2, 0, 1)  # cell i=2, j=0, k=1 -> 102 on SPE1
print(grid.ijk_index(n))  # (2, 0, 1)

pressure = case.initial_state.pressure
cube = pressure.reshape((nx, ny, nz), order="F")
print(cube[2, 0, 1] == pressure[n])  # True
```

Inactive cells (an `ACTNUM` of 0, for example) keep their number and stay in the arrays, but they're cut off from their neighbours. Unstructured meshes have no `i, j, k`, so their cells are simply numbered 0 to `n_cells - 1` in the order of the mesh.

The model is solved **fully implicitly**. That means that at each step, the pressures, saturations and well rates are found together, using Newton's method. This costs more per step than the shortcuts, but it stays stable when you take long steps or the physics is strongly coupled. And if a step turns out to be inaccurate, BORES simply cuts it and tries again.

### Read the results

Every step of a run carries a `RunSummary`. You get it as `update.summary` when you ask for states, or as the item itself when you don't. It's one object that's updated in place, so after the last step it holds the whole run: the steps taken, the steps cut, the time spent and how well mass was conserved. The summary vectors your deck asked for (field oil rate, gas-oil ratio, well pressures and so on) are in there too, and you can turn them into a table.

```python
print(summary.maximum_mass_balance_error)  # fraction of pore volume; small means mass is conserved
print(summary.ledger)  # material balance by component

table = summary.report.as_dataframe()  # pandas (polars works too)
print(table[["time", "FOPR", "FGOR"]].tail())
```

If a run can't go on, it raises a `SimulationCaseError`. Don't worry about losing the work, because the error carries a `summary` with everything the run did up to that point.

### Use the grid you have

Real reservoirs aren't boxes, and you don't have to pretend they are. BORES works on regular Cartesian grids, on **corner-point** grids with faults, and on unstructured polyhedral meshes, including connections between cells that aren't neighbours. It reads and writes GRDECL and VTU, and it reads whatever `meshio` and Gmsh can read. If you want to look at a result on the grid, you can do this (it needs `pyvista`):

```python
import pyvista as pv
from bores.grids.utils import make_pyvista_mesh

...
reservoir = state.reservoir
mesh = make_pyvista_mesh(
    case.model.reservoir.grid,
    cell_data={"So": reservoir.oil_saturation},
    use_hexahedra=True,
)
mesh.plot(scalars="So", show_edges=True)
```

### Describe the rock and the fluids

You don't need a deck at all. Everything a case is made of is an object you can build by hand, whether it's the grid, the rock, the fluids, the wells or the boundaries (there's a whole one [further down](#build-a-case-without-a-deck)). Here's what you can describe.

- **Fluid properties (PVT)** come from standard correlations or from tables. Dissolved gas, oil and water that vaporize into gas, brine salinity, and a CO2-storage mode are all covered.
- **Relative permeability and capillary pressure** can use Brooks-Corey, LET or tabulated curves, with three-phase mixing rules, end-point scaling and the Leverett J-function. Different regions can have different rock.
- **Hysteresis** lets the curves change depending on whether a fluid is draining or coming back. You'll want this for gas storage and water-alternating-gas.
- **Rock compressibility** and **regions** are there too.

Say you only have a few lab measurements of your oil, and you're wondering how far you can trust a textbook correlation. You can check it. This one puts the Standing formation volume factor and the Vazquez-Beggs bubble point next to the SPE1 oil's lab values.

```python
from bores.correlations.oil import (
    compute_oil_bubble_point_pressure,
    compute_oil_formation_volume_factor_standing,
)

oil_specific_gravity = 53.66 / 62.366  # stock tank oil density over that of water
api_gravity = 141.5 / oil_specific_gravity - 131.5
gas_gravity = 0.0533 / 0.0765  # surface gas density over that of air

for gor, measured_pb, measured_bo in ((371, 1014.7, 1.295), (636, 2014.7, 1.435), (1270, 4014.7, 1.695)):
    bubble_point = compute_oil_bubble_point_pressure(
        gas_gravity=gas_gravity, oil_api_gravity=api_gravity, temperature=200.0, gas_to_oil_ratio=gor
    )
    bo = compute_oil_formation_volume_factor_standing(
        temperature=200.0,
        oil_specific_gravity=oil_specific_gravity,
        gas_gravity=gas_gravity,
        gas_to_oil_ratio=gor,
    )
    print(f"Rs {gor:5}  Pb {bubble_point:6.0f} (lab {measured_pb})  Bo {bo:.3f} (lab {measured_bo})")
```

Bo comes within 5% of the lab values, but the bubble point is far too high for this oil (6,075 psia against 4,015). So when you have lab data, use it as a table.

### Start from equilibrium, with aquifers around

A reservoir starts out in balance. Pressure grows with depth, and the fluids sit in layers by density. BORES builds that starting state from the deck's equilibrium data, including transition zones, wet gas and depth tables.

Most fields are also connected to water outside the model. To handle that, you can add Fetkovich and Carter-Tracy **aquifers** (a deck's `AQUFET`, `AQUCT` and `AQUANCON` give you them), or constant-pressure, constant-flux and productivity-index boundaries. They let water push in (or fluid leave) while the run goes on, and everything that crosses a boundary is counted in the material balance, so nothing goes missing.

Here's what that buys you. Shut SPE1's gas injector, so the field has to produce by pressure depletion, and then give it an aquifer on its south side.

```python
import bores
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.reservoir.boundary.factories import make_boundary_conditions

deck = bores.DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
closed = bores.load_case(deck, temperature=200.0)
aquifer = FetkovichAquifer(
    initial_pressure=4800.0,  # psia
    aquifer_productivity_index=50.0,  # bbl/day/psi
    initial_encroachable_water=2e8,  # bbl
)
supported = bores.load_case(
    deck,
    temperature=200.0,
    boundary_conditions=make_boundary_conditions(closed.model.reservoir.grid, sides={"south": aquifer}),
)

for name, depleting in (("closed", closed), ("with aquifer", supported)):
    for update in depleting.disable(wells="INJ").run(yield_states=True):
        pass
    table = update.summary.report.as_dataframe().set_index("time")
    water_in = update.summary.ledger.boundary_inflow[1]  # oil, water, gas, at surface conditions
    print(
        f"{name:12}  oil rate after 5 years {table.loc[1825.0, 'FOPR']:6.0f} STB/d, "
        f"mean pressure at the end {update.state.reservoir.pressure.mean():.0f} psia, "
        f"water in {water_in / 1e6:.1f} million STB"
    )
```

With the aquifer, about 18 million barrels of water move in, and the oil rate after five years is a quarter higher (about 4,100 against 3,300 STB a day).

### Wells and the schedule

You can control a well by bottom-hole pressure or by rate. A well can have several branches, and you can give it limits (a minimum pressure, a maximum water cut, a group target) that switch its control when they're hit. You can also model the wellbore itself, with five flow correlations (homogeneous, Beggs and Brill, Hagedorn and Brown, Gray, Woldesemayat and Ghajar) and lift tables, so tubing losses become part of the solution.

A **schedule** lets you change the field while it runs. You can open or close wells, change targets, scale connection factors, change a group's control, or end the run. You decide when an action fires. It can be at a given time or date, every so many days or steps, or when a condition on the model becomes true, and you can combine conditions with `AllOf` and `AnyOf`. If your deck already has a schedule, BORES reads it as it is, including controls that are given to wells and groups later in the run, a `TUNING` that changes the solver settings part-way through, lists of wells (`WLIST`), economic limits (`CECON`, `WECONINJ`), drawdown limits (`WELDRAW`) and connection skin (`CSKIN`).

You can add a rule of your own to a deck's case too. Say you'd like to halve the gas injection as soon as the producer's gas-oil ratio passes 5,000 scf/STB.

```python
import bores
from bores.schedule.base import Schedule
from bores.schedule.events import ComparisonOperator
from bores.schedule.utils import item
from bores.wells.controls import WellTargetMode
from bores.wells.schedule import GasOilRatioThreshold, SetWellTargets

deck = bores.DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
as_written = bores.load_case(deck, temperature=200.0)
halve_injection = item(
    event=GasOilRatioThreshold(well_name="PROD", op=ComparisonOperator.GT, threshold=5000.0),
    action=SetWellTargets(well_names=["INJ"], control_mode=WellTargetMode.RATE, value=50e6),  # scf/d
    name="halve injection at gas breakthrough",
)
with_rule = as_written.update(
    schedule=lambda schedule: Schedule(items=[*schedule.items, halve_injection])
)

for name, studied in (("deck", as_written), ("with the rule", with_rule)):
    for summary in studied.run():
        pass
    table = summary.report.as_dataframe().set_index("time")
    print(name, table.loc[[1095.0, 1825.0], ["FOPR", "FGOR"]], sep="\n")
```

The rule fires once, by itself, and you can see what you trade for it. The gas-oil ratio comes down for a few years, but you give up oil, because the reservoir gets less pressure support.

### Build a case without a deck

A deck is the quickest way in when you already have one. Building by hand is better when you don't have one yet, when your numbers come from your own code (a correlation, a property model, a loop over a hundred rock realizations), or when you want to see exactly what a model is made of. It takes more typing, and you're responsible for the units.

With a deck, SPE1 is these three lines.

```python
import bores

deck = bores.DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
from_deck = bores.load_case(deck, temperature=200.0)
```

Now let's build the same case by hand, piece by piece. The blocks below are one script, so run them in order. Everything is in field units.

#### The grid

SPE1 is a box of 10 × 10 × 3 cells, each 1,000 ft on a side. The three layers are 20, 30 and 50 ft thick, and the top is at 8,325 ft. Cells are numbered with `x` fastest and the layer slowest, so the first 100 values of any cell array belong to the top layer.

```python
import numpy as np

from bores.grids.factories.cartesian import make_cartesian_grid

grid = make_cartesian_grid(
    nx=10,
    ny=10,
    nz=3,
    dx=1000.0,
    dy=1000.0,
    dz=np.array([20.0, 30.0, 50.0]),
    origin=(0.0, 0.0, 8325.0),
)
n_cells = grid.n_cells
```

#### Saturation functions and rock

Relative permeability comes as two tables, water with oil (against water saturation) and gas with oil (against gas saturation). A mixing rule fills in the oil when all three flow. SPE1 has no capillary pressure, so we give none.

```python
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import ThreePhaseRelPermTable, TwoPhaseRelPermTable
from bores.blackoil.satfunc.tables import SatFuncTables
from bores.types import FluidPhase

sw = np.array([0.12, 0.18, 0.24, 0.3, 0.36, 0.42, 0.48, 0.54, 0.6, 0.66, 0.72, 0.78, 0.84, 0.91, 1.0])
krw = np.array([
    0, 4.64876033057851e-8, 1.86e-7, 4.18388429752066e-7, 7.43801652892562e-7,
    1.16219008264463e-6, 1.67355371900826e-6, 2.27789256198347e-6, 2.97520661157025e-6,
    3.7654958677686e-6, 4.64876033057851e-6, 5.625e-6, 6.69421487603306e-6,
    8.05914256198347e-6, 1e-5,
])
krow = np.array([1, 1, 0.997, 0.98, 0.7, 0.35, 0.2, 0.09, 0.021, 0.01, 0.001, 0.0001, 0, 0, 0])
sg = np.array([0, 0.001, 0.02, 0.05, 0.12, 0.2, 0.25, 0.3, 0.4, 0.45, 0.5, 0.6, 0.7, 0.85, 0.88])
krg = np.array([0, 0, 0, 0.005, 0.025, 0.075, 0.125, 0.19, 0.41, 0.6, 0.72, 0.87, 0.94, 0.98, 0.984])
krog = np.array([1, 1, 0.997, 0.98, 0.7, 0.35, 0.2, 0.09, 0.021, 0.01, 0.001, 0.0001, 0, 0, 0])

relperm = ThreePhaseRelPermTable(
    oil_water_table=TwoPhaseRelPermTable(
        wetting_phase=FluidPhase.WATER,
        non_wetting_phase=FluidPhase.OIL,
        reference_saturation=sw,
        wetting_phase_relative_permeability=krw,
        non_wetting_phase_relative_permeability=krow,
    ),
    gas_oil_table=TwoPhaseRelPermTable(
        wetting_phase=FluidPhase.OIL,
        non_wetting_phase=FluidPhase.GAS,
        reference_saturation=sg,
        reference_phase="non_wetting",  # this table is against gas saturation
        wetting_phase_relative_permeability=krog,
        non_wetting_phase_relative_permeability=krg,
    ),
    mixing_rule="eclipse_rule",
)
satfunc = SatFunc({1: SatFuncTables(relative_permeability=relperm)})
```

The rock has a porosity of 0.3 and a permeability per layer. It also needs each cell's saturation end points, which you can read off the curves you just made.

```python
from bores.reservoir.model import Reservoir
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Permeability, Rock, RockCompressibilityTable, RockCompressibilityTables

saturation_region = np.ones(n_cells, dtype=np.int64)
rock = Rock(
    porosity=np.full(n_cells, 0.3),
    net_to_gross=np.ones(n_cells),
    absolute_permeability=Permeability(x=np.repeat([500.0, 50.0, 200.0], 100)),  # mD, y and z alike
    compressibility=RockCompressibilityTables.from_one(
        RockCompressibilityTable.from_rock_record(reference_pressure=14.7, rock_compressibility=3e-6)
    ),
    **Rock.get_saturation_endpoints(
        satfunc=satfunc, saturation_region=saturation_region, n_cells=n_cells
    ),
)
reservoir = Reservoir(grid=grid, rock=rock, regions=Regions(saturation_region=saturation_region))
```

#### The fluids (PVT)

The oil holds dissolved gas, the gas is dry, and the water is described by a few numbers. These table builders take the values the way a field deck writes them, so `Rs` is in Mscf/STB and the gas formation volume factor in rb/Mscf.

```python
from bores.blackoil.fluids.model import BlackOil
from bores.blackoil.pvt.data import PVTDataSet
from bores.blackoil.pvt.regions import (
    PVT,
    PVTRegion,
    build_gas_data_from_pvdg,
    build_oil_data_from_pvto,
    build_water_data_from_pvtw,
)
from bores.blackoil.pvt.static import StaticPVT
from bores.blackoil.pvt.tables import PVTTables

FIELD = bores.UnitSystem.FIELD
density = {"oil": 53.66, "water": 64.49, "gas": 0.0533}  # lbm/ft3 at surface conditions
oil_rows = [  # Rs (Mscf/STB), pressure (psia), Bo (rb/STB), viscosity (cp)
    (0.001, 14.7, 1.062, 1.04), (0.0905, 264.7, 1.15, 0.975), (0.18, 514.7, 1.207, 0.91),
    (0.371, 1014.7, 1.295, 0.83), (0.636, 2014.7, 1.435, 0.695), (0.775, 2514.7, 1.5, 0.641),
    (0.93, 3014.7, 1.565, 0.594), (1.27, 4014.7, 1.695, 0.51), (1.27, 9014.7, 1.579, 0.74),
    (1.618, 5014.7, 1.827, 0.449), (1.618, 9014.7, 1.737, 0.631),
]
gas_rows = [  # pressure (psia), Bg (rb/Mscf), viscosity (cp)
    (14.7, 166.666, 0.008), (264.7, 12.093, 0.0096), (514.7, 6.274, 0.0112),
    (1014.7, 3.197, 0.014), (2014.7, 1.614, 0.0189), (2514.7, 1.294, 0.0208),
    (3014.7, 1.08, 0.0228), (4014.7, 0.811, 0.0268), (5014.7, 0.649, 0.0309),
    (9014.7, 0.386, 0.047),
]
water = {"reference_pressure": 4017.55, "fvf": 1.038, "compressibility": 3.22e-6, "viscosity": 0.318}

options = dict(density_record=density, temperature=200.0, unit_system=FIELD)
tables = PVTDataSet(
    oil=build_oil_data_from_pvto(
        [dict(zip(("solution_gor", "pressure", "fvf", "viscosity"), row)) for row in oil_rows],
        **options,
    ),
    gas=build_gas_data_from_pvdg(
        [dict(zip(("pressure", "fvf", "viscosity"), row)) for row in gas_rows], **options
    ),
    water=build_water_data_from_pvtw(water, **options),
)
static = StaticPVT(
    stock_tank_oil_density=density["oil"],
    stock_tank_water_density=density["water"],
    stock_tank_gas_density=density["gas"],
    water_reference_pressure=water["reference_pressure"],
    water_reference_fvf=water["fvf"],
    water_reference_compressibility=water["compressibility"],
    water_reference_viscosity=water["viscosity"],
    water_viscosibility=0.0,
)
region = PVTRegion(
    static=static, tables=PVTTables.from_dataset(tables, pvt=static), unit_system=FIELD
)
pvt = PVT({1: region})
```

#### The starting state

The reservoir starts in equilibrium. It's at 4,800 psia at a datum of 8,400 ft, with 1,270 scf/STB of dissolved gas, and the water and gas contacts sit just outside the reservoir. Note that the dissolved gas table is in scf/STB here, not Mscf.

```python
from bores.initialization import initialize_reservoir_state
from bores.reservoir.equilibrium.regions import DepthTable, Equilibrium, EquilibriumRegion

equilibrium = Equilibrium(
    regions={
        1: EquilibriumRegion(
            datum_depth=8400.0,
            datum_pressure=4800.0,
            woc_depth=8450.0,
            goc_depth=8300.0,
            rsvd_table=1,
        )
    },
    rsvd_tables={
        1: DepthTable(
            depths=np.array([8300.0, 8450.0]),
            values=np.array([1270.0, 1270.0]),  # scf/STB
            quantity="gas_oil_ratio",
        )
    },
)
initial_state = initialize_reservoir_state(
    reservoir=reservoir, pvt=pvt, equilibrium=equilibrium, satfunc=satfunc, temperature=200.0
)
```

#### The wells

You place a well by where it is, not by cell numbers. Cell (10, 10) has its center at `x = y = 9500` ft, and layer 3 runs from 8,375 to 8,425 ft. The producer is held at 20,000 STB of oil a day until its pressure would fall below 1,000 psia. The injector puts in 100 MMscf of gas a day, and you give that in scf.

```python
from bores.blackoil.model import BlackOilModel
from bores.wells.factories import make_injector, make_producer, make_well_controls, make_wells
from bores.wells.model import WellSystem

producer, producer_control = make_producer(
    name="PROD",
    surface_location=(9500.0, 9500.0),
    perforation_depths=(8375.0, 8425.0),
    reference_depth=8400.0,
    wellbore_radius=0.25,
    preferred_phase=FluidPhase.OIL,
    target_rate=20_000.0,  # STB/day of oil
    min_bhp=1000.0,
    group="G1",
)
injector, injector_control = make_injector(
    name="INJ",
    injected_phase=FluidPhase.GAS,
    surface_location=(500.0, 500.0),
    perforation_depths=(8325.0, 8345.0),
    reference_depth=8335.0,
    wellbore_radius=0.25,
    target_rate=100_000_000.0,  # scf/day
    max_bhp=9014.0,
    group="G1",
)
model = BlackOilModel(
    reservoir=reservoir,
    fluid=BlackOil(pvt=pvt, satfunc=satfunc),
    wells=WellSystem(
        wells=make_wells(producer, injector),
        well_controls=make_well_controls(PROD=producer_control, INJ=injector_control),
    ),
)
```

#### Run settings, schedule and run

What's left is how to run it. Here you say which phases there are, how long to run and what to record. A deck sets a few things you'd otherwise miss, so they're spelled out. `DRSDT 0` stops free gas dissolving back into the oil, a deck's well index is Peaceman's, and a deck of a 3D grid gets a looser linear solve. Wells with no tubing model get a hydrostatic column of fluid.

The schedule records the oil rate, gas-oil ratio, bottom-hole pressures and two cell pressures at the end of every month for ten years.

```python
import datetime

from bores.blackoil.compile import compile_model
from bores.reservoir.summary import BlockPressure
from bores.schedule.base import Schedule
from bores.schedule.summary import record_at
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.physics import PhysicsOptions
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import Phases
from bores.wells.summary import FieldGasOilRatio, FieldOilProductionRate, WellBottomHolePressure

report_times = np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31] * 10).tolist()
recorded = [
    FieldOilProductionRate(),
    FieldGasOilRatio(),
    WellBottomHolePressure(well_name="PROD"),
    WellBottomHolePressure(well_name="INJ"),
    BlockPressure(i=0, j=0, k=0),
    BlockPressure(i=9, j=9, k=2),
]
by_hand = bores.SimulationCase(
    title="SPE1 by hand",
    model=compile_model(model),
    source_model=model,  # the run reads the wells from it for the states it gives you
    initial_state=initial_state,
    schedule=Schedule(items=[record_at(time=time, quantities=recorded) for time in report_times]),
    runspec=RunSpec(
        start_date=datetime.datetime(2015, 1, 1),
        phases=Phases(
            oil=True,
            water=True,
            gas=True,
            dissolved_gas_in_oil=True,
            vaporized_oil=False,
            dissolved_gas_in_water=False,
            vaporized_water=False,
            co2_storage=False,
        ),
        timer=bores.Timer(
            initial_step_size=1.0,
            maximum_step_size=365.0,
            minimum_step_size=0.01,
            simulation_time=report_times[-1],  # days
            unit_system=FIELD,
        ),
        physics_options=PhysicsOptions(
            maximum_solution_gor_increase_rate=0.0,  # DRSDT 0
            well_index_regime_constant=0.0,  # Peaceman's well index
        ),
        newton_options=bores.NewtonOptions(linear_tolerance=1e-2),
        well_solve=WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HYDROSTATIC),
    ),
)

tables = {}
for name, studied in (("by hand", by_hand), ("deck", from_deck)):
    for summary in studied.run():
        pass
    tables[name] = summary.report.as_dataframe().set_index("time")

columns = ["FOPR", "FGOR", "WBHP:PROD", "WBHP:INJ", "BPR:1,1,1", "BPR:10,10,3"]
for name, table in tables.items():
    print(name, table.loc[[365.0, 1825.0, 3650.0], columns].T, sep="\n")

difference = (tables["by hand"][columns] - tables["deck"][columns]).abs().max()
print(difference)  # zero in every column
```

The two give the same numbers at all 120 report times.

#### Mixing the two

You don't have to pick one. `load_case` takes a piece you built in place of the deck's (`grid=`, `rock=`, `pvt=`, `satfunc=`, `equilibrium=`, `wells=`, `schedule=`, `runspec=` and more), and you can start from what a deck loaded and change it. Say you want to know what happens if SPE1's tight middle layer were 200 mD instead of 50.

```python
import attrs

base_rock = from_deck.source_model.reservoir.rock
permeability = base_rock.absolute_permeability.x.copy()
permeability[100:200] = 200.0  # the middle layer
looser = bores.load_case(
    deck,
    temperature=200.0,
    rock=attrs.evolve(base_rock, absolute_permeability=Permeability(x=permeability)),
)

for summary in looser.run():
    pass
looser_table = summary.report.as_dataframe().set_index("time")
for time in (730.0, 1825.0, 3650.0):
    print(
        f"day {time:4.0f}  GOR {tables['deck'].loc[time, 'FGOR']:6.0f} -> {looser_table.loc[time, 'FGOR']:6.0f}"
        f"  oil {tables['deck'].loc[time, 'FOPR']:6.0f} -> {looser_table.loc[time, 'FOPR']:6.0f} STB/d"
    )
```

With 200 mD there, the gas-oil ratio stays lower and you keep more oil.

### Watch a run and record it

Nothing is printed unless you ask for it. You can pick how you want to watch the run, and you can attach observers to record it:

```python
case = load_spe1()  # a fresh case, since each one runs once
history = bores.HistoryObserver()
for _ in case.run(display="panel", observers=[history]):  # "panel", "bar", "log" or "none"
    pass

print(history.describe())  # steps, cuts, Newton iterations, wall time
steps = history.steps_table()  # one row per accepted step
cuts = history.rejections_table()  # one row per cut step, with the reason
wells = history.wells_table()  # per-well values over the run
```

You can ask for a table of the same figures too, for example `history.describe(table=True)`. A **metric** is a number of your own that you want recorded as the run goes. It then shows up in the panel, in the log and as a column of `steps_table()`:

```python
@bores.metric(name="mean pressure", unit="psia", format="{:.1f}", every=5)
def mean_pressure(context):
    return context.state().reservoir.pressure.mean()


case = load_spe1()  # a fresh case, since each one runs once
history = bores.HistoryObserver()
*_, summary = bores.run(case, observers=[history], metrics=[mean_pressure])
```

If you need more control, subclass `bores.RunObserver` and override only the hooks you want (`on_run_start`, `on_step_accepted`, `on_step_rejected` and `on_run_end`). Every run also keeps a profile of where its time went, and you can read it with `summary.describe_profile()`.

### Stop a run, and pick it up later

You can make a run stop itself when something happens:

```python
case = load_spe1()  # a fresh case, since each one runs once
for update in bores.run(case, yield_states=True):
    if update.state.reservoir.pressure.min() < 500:
        bores.stop("Pressure fell below 500.")  # ends cleanly after this step
```

If you want to stop it from another thread, give the run a handle with `bores.RunHandle(id="base")` and call `handle.stop("why")`. A `RunGroup` can stop several runs at once.

You can also take a **checkpoint** and **restart** from it later. The restarted run gives exactly the results the run would have given if it was never interrupted. You can even write a checkpoint to a file, so a long job survives a crash or a cluster time-out.

```python
case, case_again = load_spe1(), load_spe1()  # the same case, built twice

for progress in bores.run(case):  # each item is the run summary so far
    if progress.steps == 5:
        checkpoint = progress.capture_checkpoint()
        break

*_, summary = bores.run(case_again, restart=checkpoint)
```

Keep in mind that a case object runs only once, so the restart goes to `case_again`, the same case built again.

You can also start from a **restart file**, the one a run writes (see below) or one another simulator wrote for the same grid. Pick a report step, and the case starts at that date with the wells and the schedule brought up to it.

```python
from bores.outputs.restart import RestartPoint

for update in bores.run(load_spe1(), outputs=bores.OutputPlan(directory="results/base", name="SPE1", overwrite=True)):
    pass

later = bores.load_case(
    deck,
    tubing_performance=tubing,
    temperature=200.0,
    restart=RestartPoint("results/base/SPE1.UNRST", step=10),
)
for update in bores.run(later):
    pass
```

A deck with `RESTART` in it does the same, and `bores.run(case, restart="BASE.UNRST")` takes the last report step. Keep in mind that a restart file holds single precision numbers and not everything the solver knows, so the results are close but not exact. On SPE1 they end within 0.1 psi of the full run. Use a checkpoint when you need them exact. If the result files of the earlier run are where this one writes its own, it adds to them from the restart date on.

### Save a long run to disk

A big run shouldn't have to fit all yielded state in memory. With `DataStream`, each state is written to a store as it's produced. This can happen on a background thread, so the solver "mostly" never waits for the disk. The file extension picks the format. Use `.h5` if you want one file that most tools can open, `.zarr` if you want a directory you can read while the run is still writing, or `.json` and `.yaml` for small, readable, or config files. Arrays are compressed without any loss.

```python
from bores.blackoil.state import BlackOilModelState
from bores.serde import DataStream, open_store

case = load_spe1()  # a fresh case, since each one runs once
states = bores.states_of(case.run(yield_states=True))
with DataStream(
    BlackOilModelState,
    source=states,
    store=open_store("spe1.h5"),
    batch_size=10,  # write ten states at a time
    background_io=True,
) as stream:
    for state in stream:  # drives the run; each state is saved as it passes
        pass
```

When you come back to it later, you can read it back. Only what you ask for is loaded:

```python
stream = DataStream(BlackOilModelState, store=open_store("spe1.h5"))
print(stream.last().time)  # the final state
for state in stream.replay(indices=[0, 10, 20]):  # a few states, not all of them
    print(state.time)
```

A store can have only one writer at a time, but any number of readers. And if a write gets interrupted, the earlier entries stay intact.

### Write result files other tools can open

If you'd like the usual result files next to a run, give it an `OutputPlan`. BORES then writes the summary files, a restart file with the pressures, saturations and wells at each report step, the grid file and the file with the static cell properties. Viewers and other tools can open them. Nothing is written unless you ask, and a run refuses to replace files that are already there until you say `overwrite=True`.

```python
case = load_spe1()  # a fresh case, since each one runs once
plan = bores.OutputPlan(directory="results/spe1", name="SPE1", overwrite=True)
for update in bores.run(case, outputs=plan):
    pass
print(update.output_errors)  # a write that failed is listed here, the run goes on
```

A plan also writes text reports next to those files. By default you get a `.PRT` with what was run, a line for every report step, the material balance and how the run ended. You can ask for more, such as a table of the wells, the solver's own events (`.DBG`) or the messages of the run (`.MSG`). The messages come from the log and don't touch how you've set logging up, so the console shows what it showed before. If a report can't be written, the run goes on and the failure is listed in `output_errors`.

```python
from bores.outputs.reports import MessageLog, RunReport, StepTable, WellTable

plan = bores.OutputPlan(
    directory="results/spe1",
    name="SPE1",
    reports=(RunReport(), StepTable(), WellTable(every=5), MessageLog()),
    overwrite=True,
)
```

If you'd rather take the choices from the deck, `bores.OutputPlan.from_deck(deck, directory="results/spe1")` reads them from `RPTRST` (how often to write the restart file), `FMTOUT`, `INIT` and `RPTSCHED`, and names the files after the deck. For an ensemble, `bores.EnsembleOutput(directory=..., case_files=plan)` has each member write its own files into `members/<id>` under that directory (the plan's own `directory` isn't used there, and the plan names the files).

If the deck asks for them with `WRFT` or `WRFTPLT`, you also get RFT files, with the pressure and saturation along each well.

If you stop a run and pick it up from a checkpoint with the same plan, the files are cut back to where the checkpoint was and the run goes on writing to them. The files end up the same as if the run had never stopped.

### Run many cases at once

To study uncertainty or to pick a design, you often need to run the same model many times with different inputs. That's what an **ensemble** is for. You give it members, each with its own parameters. It then runs them one after another, or several at a time in worker processes, and it shares out the cores and memory for you. If a member fails, the others keep going.

```python
import bores


def build(tolerance: float):
    deck = bores.DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
    case = bores.SimulationCase.from_deck(deck, temperature=200.0)
    return case.update(  # change the case here, using the member's parameters
        runspec=lambda spec: spec.update(
            newton_options=lambda options: options.update(newton_tolerance=tolerance),
            timer=lambda timer: timer.update(simulation_time=100),
        ),
    )


def main():
    members = [
        bores.Member(id=f"tol-{tol}", case=build, parameters={"tolerance": tol})
        for tol in (1e-3, 1e-4, 1e-5, 1e-6)
    ]
    ensemble = bores.Ensemble(
        members,
        name="scan",
        output=bores.EnsembleOutput(directory="results/scan"),
        executor="process",  # several members at the same time; leave out to run one by one
    )
    for update in bores.run(ensemble, display="panel"):
        if update.result is not None:  # a member has ended
            print(update.member, update.result.status.value)

    print(update.summary.as_dataframe())  # one row per member: status, parameters, steps
    # Each member's own summary vectors can be read from its result:
    #   update.summary.results["tol-1e-05"].load_report().as_dataframe()


if __name__ == "__main__":  # required with worker processes
    main()
```

If you need parameter sets that cover a range evenly, `bores.sample_latin_hypercube` will draw them for you. Results are written to the output directory as they arrive. If you add `resume=True` to `EnsembleOutput`, a second run skips the members that already finished, and `states=True` saves each member's states too. You can also press Ctrl-C at any time. The members stop after their current step and keep what they have.

### Change a case without rebuilding it

Cases are frozen, and that's what keeps runs reproducible. So when you want a change, you use `update`. It gives you a changed copy that shares everything you didn't touch, so it's cheap even on a big grid:

```python
tighter = case.update(
    runspec=lambda spec: spec.update(
        newton_options=lambda options: options.update(newton_tolerance=1e-4),
        timer=lambda timer: timer.update(simulation_time=3650),  # days
    ),
)
*_, summary = bores.run(tighter)
```

A copy has its own timer and summary, so it runs from the start even if the original has already run. And if you misspell a field, BORES refuses it and tells you the closest name it knows.

### Switch parts of a case off

Sometimes you want to know what a run does without one piece of it. What if the injector never starts? What if the aquifer isn't there? You don't have to build a second case for that. `disable` gives you a copy of the case that leaves those parts out of its run:

```python
no_injection = case.disable(wells="INJ")
*_, summary = bores.run(no_injection)
```

Each argument takes `True` for all of it, or a name (or a list of names). You can switch off `wells`, `schedule` (the items by name, and the report times stay), `aquifers`, `boundaries` (every boundary condition, or only the kinds you list) and `connections` (a well and the layers to shut, such as `{"PROD": [1, 2]}`). A disabled well stays in the case but flows nothing, and the schedule can't bring it back. The run then gives what you'd get from a case built without that part.

The case itself is never changed. `disable` returns a copy whose run spec lists what to leave out, and the run switches those parts off once, when it starts. That means it costs nothing per step, and the case you started from stays valid for other runs.

If you mistype a name, BORES refuses it and lists the names the case has, so `case.disable(wells="INJECTOR")` tells you the wells are `PROD` and `INJ`.

### Tune the solver

The defaults suit most cases. When a hard case needs some help, you can change the Newton iteration and the linear solvers through options:

```python
case = load_spe1()  # a fresh case, since each one runs once
options = bores.NewtonOptions(maximum_newton_iterations=15, newton_tolerance=1e-5)
*_, summary = bores.run(case, newton_options=options)
```

For the linear systems, you can use BiCGSTAB or GMRES, with incomplete factorizations or CPR (a method made for reservoir problems) as preconditioners, or you can use a direct solver. The inner loops run in parallel on your cores, and you get the same result, down to the last digit, whether one thread or eight do the work.

### Log what's going on

BORES logs through Python's standard `logging`, under the name `bores`, and it prints nothing to console until you switch logging on. Once you do, you can send different parts of the log to different places:

```python
bores.configure_logging(
    level="INFO",
    sinks={
        "bores.wells*": "logs/wells.log",  # wells to their own file
        "level>=WARNING": "logs/problems.log",
        "*": "stderr",  # everything else, coloured on a terminal
    },
)
```

If you want logs that a tool can read, use `format="json"`. You'll get one JSON record per line, with fields like the step and the time.

### Open files from other people safely

Decks, meshes and stored results often come from someone else, so BORES treats them as data and nothing more. It never runs code from a file, it limits how much memory a file can ask for, and it refuses links and files that aren't what they claim to be. You can also confine a deck's `INCLUDE` to one directory with `include_root=`. If BORES can't read a file safely, it raises `UnsafeDataError` or `UnsafePathError`. Two things are still up to you. Don't unpickle a case you didn't write, and keep the directory you write results to private.

## Where it stands

BORES is in the middle of a rewrite, moving from simple boxes to free-form grids. So the documentation site and the PyPI release may describe an older interface. This README describes `main`.

**Works today:** deck parsing and `SimulationCase.from_deck` (including `THPRES` threshold pressures, `TRANX`/`TRANY`/`TRANZ`, `EDITNNC`, `MULTPV`, `MINPORV` and the Stone three-phase models), the fully implicit black-oil solver with wells and aquifers, grids, fluid and rock models, hysteresis, schedules, restart from checkpoints and restart files, result files, ensembles and storage.

**Not there yet:**

- Some deck keywords are still not supported. Most of them belong to whole families BORES doesn't model yet, such as thermal, tracers, polymer, solvent, foam, brine tracking, radial grids, local grid refinement, dual porosity, surface networks, gas lift and user defined quantities. A few that matter inside the core are `GRAVDR` (gravity drainage), `WELLSTRE` and `WINJGAS` (an injected gas stream), directional end point scaling (`DIRECT`), `OLDTRAN`, and threshold pressures that depend on a fault's depth (`THPRESFT`). Our results on decks with analytic aquifers can differ from other simulators' by a lot, so check those. A deck with a keyword BORES can't honour is refused by default, with an `UnsupportedKeywordError` that names the keyword and its line. Pass `strictness='low'` and it loads with warnings instead, and you decide whether the results still make sense. `bores.deck.support.describe_keyword_support(table=True)` lists what each keyword does. Parametric Killough and Carlson hysteresis curves with end point scaling aren't supported either.
- CO2 injection into brine doesn't always converge.
- Results have been compared with another proven simulator on the SPE1, SPE3 and SPE9 comparison cases, the Egg model and many small decks, one keyword at a time. Pressures and rates mostly agree to a fraction of a percent, but that covers only those cases, and not every feature has a comparison. Use the results to learn, to explore, and to compare cases with each other, not as the final answer.

**Planned**, in no fixed order:

- **A standard visualization suite.** Time series, maps and 3D views of a run, with the same look everywhere.
- **A results analysis suite.** Recovery factor, sweep efficiency, material balance checks and comparisons between runs and ensemble members.
- **A command-line interface.** `bores` on the command line for most of what the Python API does, such as validating a deck, running it, and looking at the results.
- **Miscible flooding.** The Todd-Longstaff model.

## Development

To work on BORES, clone the repository and let [uv](https://docs.astral.sh/uv/) set up the environment:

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

BORES is built by a graduate petroleum engineer with research knowledge and limited field and computational physics experience, so it doesn't have decades of practice behind its physics. the more reason why issues, bug reports, corrections to the physics and fixes from students, researchers and domain experts are very welcome.

If you find a problem, [open an issue](https://github.com/ti-oluwa/bores/issues) with a clear description and, if you can, a small example that shows it. A pull request with a fix is even better. Please keep your changes focused and tested (run `make test` and `make check`). Because of the rewrite, it's best to open an issue first to check that your change still fits. Anything beyond black-oil (compositional or thermal, for example) is out of scope.

## License

BORES is released under the [GNU Affero General Public License v3.0](LICENSE). You can use it, change it and share it. If you share a changed version, or let others use it over a network, you have to share your changes under the same license.
