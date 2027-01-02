"""
**BORES**: Black-Oil Reservoir Simulation Framework.

BORES simulates oil, water and gas flowing through a reservoir over time, and tells you what the
wells produce and how pressures and saturations change. It is a black-oil simulator (the fluids are
oil, water and gas, with gas able to dissolve in the liquids and oil in the gas) that solves the
equations fully implicitly. You can use it to study a recovery plan, to try many versions of a
reservoir, or to learn how a simulator works.

With it you can run a deck you already have, build a case from your own numbers, change a case and
run it again, record and write results, restart a run, and run many cases at once.

Start with a deck. This runs the first 90 days of SPE1.

```python
import bores

deck = bores.DeckFile("data/spe1/SPE1CASE1.DATA", encoding="utf-8")
case = bores.load_case(deck, temperature=200.0)
timer = case.runspec.timer.update(simulation_time=90.0)
case = case.update(runspec=case.runspec.update(timer=timer))

for summary in case.run():
    pass

print(summary.report.as_dataframe()[["time", "FOPR"]].tail(1))
```

Or build one yourself, from plain numbers. Here is a small box with water and oil, one producer,
and one month of time.

```python
import numpy as np

import bores

grid = bores.make_cartesian_grid(
    nx=5,
    ny=5,
    nz=2,
    dx=100.0,
    dy=100.0,
    dz=10.0,
    origin=(0.0, 0.0, 5000.0),
)
satfunc = bores.make_satfunc_from_tables(
    water_saturation=[0.2, 0.5, 1.0],
    water_relperm=[0.0, 0.2, 1.0],
    oil_water_relperm=[1.0, 0.3, 0.0],
)
reservoir = bores.make_reservoir(
    grid,
    porosity=0.2,
    permeability=bores.layers(grid, [200.0, 50.0]),
    satfunc=satfunc,
    rock_compressibility=3e-6,
    reference_pressure=2000.0,
)
pvt = bores.make_pvt(
    oil=bores.DeadOil(
        pressure=[500.0, 5000.0],
        fvf=[1.2, 1.15],
        viscosity=[1.0, 1.1],
    ),
    water=bores.WaterPVT(
        reference_pressure=2000.0,
        fvf=1.02,
        compressibility=3e-6,
        viscosity=0.5,
    ),
    densities=bores.SurfaceDensities(oil=53.0, water=64.0, gas=0.06),
    temperature=150.0,
)
producer = bores.make_producer(
    name="PROD",
    preferred_phase=bores.FluidPhase.OIL,
    wellbore_radius=0.25,
    target_rate=100.0,
    min_bhp=500.0,
    **bores.get_vertical_placement(grid, i=4, j=4, k=(0, 1)),
)
case = bores.make_case(
    title="A small box",
    reservoir=reservoir,
    pvt=pvt,
    satfunc=satfunc,
    temperature=150.0,
    wells=bores.make_well_system(producer),
    equilibrium=bores.make_equilibrium(
        datum_depth=5000.0,
        datum_pressure=2000.0,
        woc_depth=5500.0,
    ),
    report_times=np.arange(1, 31),
    quantities=[bores.FieldOilProductionRate()],
)

for summary in case.run():
    pass

print(summary.report.as_dataframe().tail(1))
```

What you'll use most is reachable as `bores.<name>` (and `from bores import *`). The rest lives in
its package.

- `bores.blackoil`: fluid properties (PVT) and saturation functions
- `bores.reservoir`: rock, regions, equilibrium, boundaries and aquifers
- `bores.grids`: Cartesian, corner-point, polyhedral and Voronoi grids
- `bores.wells`: wells, controls, groups, tubing models and well results
- `bores.simulation`: the case, the run settings, ensembles and watching a run
- `bores.schedule` and `bores.timestep`: what happens when, and how time moves
- `bores.deck`: reading keyword decks
- `bores.outputs`: result files and restart files
- `bores.serde`: saving and loading objects
- `bores.logs`: logging
- `bores.correlations`: PVT correlations
- `bores.solvers`: the Newton and linear solvers

@author - Daniel T. Afolayan (ti-oluwa)
"""

import typing

from . import errors as errors
from . import precision as precision
from . import types as types
from .constants import CONSTANTS as CONSTANTS
from .constants import c as c
from .deck import DeckFile as DeckFile
from .errors import BORESError as BORESError
from .exports import export_lazily
from .logs import configure_logging as configure_logging
from .outputs.deck import load_output_plan as load_output_plan
from .outputs.run import OutputFormat as OutputFormat
from .outputs.run import OutputPlan as OutputPlan
from .precision import Precision as Precision
from .precision import output_precision as output_precision
from .simulation.case.base import SimulationCase as SimulationCase
from .simulation.case.deck import load_case as load_case
from .simulation.control import RunGroup as RunGroup
from .simulation.control import RunHandle as RunHandle
from .simulation.control import RunStatus as RunStatus
from .simulation.control import active_runs as active_runs
from .simulation.control import is_running as is_running
from .simulation.control import stop as stop
from .simulation.ensemble.base import Ensemble as Ensemble
from .simulation.ensemble.members import DeckMember as DeckMember
from .simulation.ensemble.members import Member as Member
from .simulation.ensemble.observers import EnsembleObserver as EnsembleObserver
from .simulation.ensemble.results.base import EnsembleEvent as EnsembleEvent
from .simulation.ensemble.results.base import EnsembleSummary as EnsembleSummary
from .simulation.ensemble.results.base import EnsembleUpdate as EnsembleUpdate
from .simulation.ensemble.results.base import MemberResult as MemberResult
from .simulation.ensemble.results.files import EnsembleOutput as EnsembleOutput
from .simulation.ensemble.results.states import MemberStates as MemberStates
from .simulation.ensemble.results.states import StateOutput as StateOutput
from .simulation.ensemble.sampling import sample_grid as sample_grid
from .simulation.ensemble.sampling import sample_latin_hypercube as sample_latin_hypercube
from .simulation.ensemble.sampling import sample_uniform as sample_uniform
from .simulation.monitoring.displays import LogObserver as LogObserver
from .simulation.monitoring.history import HistoryObserver as HistoryObserver
from .simulation.monitoring.metrics import DEFAULT_METRICS as DEFAULT_METRICS
from .simulation.monitoring.metrics import Metric as Metric
from .simulation.monitoring.metrics import metric as metric
from .simulation.monitoring.metrics import peak_rss as peak_rss
from .simulation.monitoring.metrics import process_rss as process_rss
from .simulation.monitoring.observers import RunObserver as RunObserver
from .simulation.run import run as run
from .simulation.run import states_of as states_of
from .simulation.runspec.deck import load_run_spec as load_run_spec
from .simulation.runspec.options.disable import DisabledComponents as DisabledComponents
from .simulation.runspec.options.newton import NewtonOptions as NewtonOptions
from .timestep import Time as Time
from .timestep import Timer as Timer
from .timestep.deck import load_timer as load_timer
from .types import UnitSystem as UnitSystem
from .units import UNIT_SYSTEM as UNIT_SYSTEM
from .units import UnitSystemContext as UnitSystemContext
from .units import get_unit_system as get_unit_system
from .units import set_unit_system as set_unit_system
from .units import u as u
from .updates import update as update

__version__ = "0.1.0"

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.arrays import array as array
    from bores.arrays import cells as cells
    from bores.arrays import layers as layers
    from bores.arrays import regions as regions
    from bores.blackoil import BlackOil as BlackOil
    from bores.blackoil import BlackOilModel as BlackOilModel
    from bores.blackoil import compile_model as compile_model
    from bores.blackoil.pvt.regions import PVT as PVT
    from bores.blackoil.pvt.tabulated import DeadOil as DeadOil
    from bores.blackoil.pvt.tabulated import DryGas as DryGas
    from bores.blackoil.pvt.tabulated import LiveOil as LiveOil
    from bores.blackoil.pvt.tabulated import SurfaceDensities as SurfaceDensities
    from bores.blackoil.pvt.tabulated import WaterPVT as WaterPVT
    from bores.blackoil.pvt.tabulated import WetGas as WetGas
    from bores.blackoil.pvt.tabulated import make_pvt as make_pvt
    from bores.blackoil.satfunc import BrooksCoreyRelPermTable as BrooksCoreyRelPermTable
    from bores.blackoil.satfunc import LETRelPermTable as LETRelPermTable
    from bores.blackoil.satfunc import SatFunc as SatFunc
    from bores.blackoil.satfunc import SatFuncTables as SatFuncTables
    from bores.blackoil.satfunc import ThreePhaseRelPermTable as ThreePhaseRelPermTable
    from bores.blackoil.satfunc import TwoPhaseRelPermTable as TwoPhaseRelPermTable
    from bores.blackoil.satfunc.factories import (
        make_satfunc_from_tables as make_satfunc_from_tables,
    )
    from bores.deck.support import KeywordStrictness as KeywordStrictness
    from bores.grids import Grid as Grid
    from bores.grids import load_grdecl as load_grdecl
    from bores.grids import make_cartesian_grid as make_cartesian_grid
    from bores.grids import make_corner_point_grid as make_corner_point_grid
    from bores.initialization import initialize_reservoir_state as initialize_reservoir_state
    from bores.outputs.records import RecordFile as RecordFile
    from bores.outputs.reports import ReportObserver as ReportObserver
    from bores.outputs.restart import RestartFile as RestartFile
    from bores.outputs.restart import RestartPoint as RestartPoint
    from bores.outputs.restart import read_restart as read_restart
    from bores.outputs.summary import SummaryFile as SummaryFile
    from bores.outputs.summary import write_summary_files as write_summary_files
    from bores.reservoir import AAQP as AAQP
    from bores.reservoir import AAQR as AAQR
    from bores.reservoir import AAQT as AAQT
    from bores.reservoir import ANQP as ANQP
    from bores.reservoir import ANQR as ANQR
    from bores.reservoir import ANQT as ANQT
    from bores.reservoir import BGKR as BGKR
    from bores.reservoir import BGSAT as BGSAT
    from bores.reservoir import BOKR as BOKR
    from bores.reservoir import BOSAT as BOSAT
    from bores.reservoir import BPORV as BPORV
    from bores.reservoir import BPR as BPR
    from bores.reservoir import BPRESSUR as BPRESSUR
    from bores.reservoir import BRS as BRS
    from bores.reservoir import BRV as BRV
    from bores.reservoir import BSGAS as BSGAS
    from bores.reservoir import BSOIL as BSOIL
    from bores.reservoir import BSWAT as BSWAT
    from bores.reservoir import BWKR as BWKR
    from bores.reservoir import BWSAT as BWSAT
    from bores.reservoir import FGIP as FGIP
    from bores.reservoir import FGIPG as FGIPG
    from bores.reservoir import FGIPL as FGIPL
    from bores.reservoir import FOIP as FOIP
    from bores.reservoir import FOIPG as FOIPG
    from bores.reservoir import FOIPL as FOIPL
    from bores.reservoir import FPORV as FPORV
    from bores.reservoir import FPR as FPR
    from bores.reservoir import FPRH as FPRH
    from bores.reservoir import FPRP as FPRP
    from bores.reservoir import FWIP as FWIP
    from bores.reservoir import FWIPG as FWIPG
    from bores.reservoir import FWIPL as FWIPL
    from bores.reservoir import RGFR as RGFR
    from bores.reservoir import RGFT as RGFT
    from bores.reservoir import RGFTG as RGFTG
    from bores.reservoir import RGFTL as RGFTL
    from bores.reservoir import RGIP as RGIP
    from bores.reservoir import RGIPG as RGIPG
    from bores.reservoir import RGIPL as RGIPL
    from bores.reservoir import ROFR as ROFR
    from bores.reservoir import ROFT as ROFT
    from bores.reservoir import ROFTG as ROFTG
    from bores.reservoir import ROFTL as ROFTL
    from bores.reservoir import ROIP as ROIP
    from bores.reservoir import ROIPG as ROIPG
    from bores.reservoir import ROIPL as ROIPL
    from bores.reservoir import RPORV as RPORV
    from bores.reservoir import RPR as RPR
    from bores.reservoir import RPRH as RPRH
    from bores.reservoir import RPRP as RPRP
    from bores.reservoir import RWFR as RWFR
    from bores.reservoir import RWFT as RWFT
    from bores.reservoir import RWIP as RWIP
    from bores.reservoir import RWIPG as RWIPG
    from bores.reservoir import RWIPL as RWIPL
    from bores.reservoir import BoundaryCondition as BoundaryCondition
    from bores.reservoir import BoundaryConditions as BoundaryConditions
    from bores.reservoir import BoundaryConditionType as BoundaryConditionType
    from bores.reservoir import BoundaryRegion as BoundaryRegion
    from bores.reservoir import CarterTracyAquifer as CarterTracyAquifer
    from bores.reservoir import ConstantFluxBoundary as ConstantFluxBoundary
    from bores.reservoir import ConstantPressureBoundary as ConstantPressureBoundary
    from bores.reservoir import DepthTable as DepthTable
    from bores.reservoir import Equilibrium as Equilibrium
    from bores.reservoir import EquilibriumRegion as EquilibriumRegion
    from bores.reservoir import Fault as Fault
    from bores.reservoir import FetkovichAquifer as FetkovichAquifer
    from bores.reservoir import FluxBasis as FluxBasis
    from bores.reservoir import Permeability as Permeability
    from bores.reservoir import ProductivityIndexBoundary as ProductivityIndexBoundary
    from bores.reservoir import Regions as Regions
    from bores.reservoir import Reservoir as Reservoir
    from bores.reservoir import ReservoirState as ReservoirState
    from bores.reservoir import Rock as Rock
    from bores.reservoir import RockCompressibilityTable as RockCompressibilityTable
    from bores.reservoir import RockCompressibilityTables as RockCompressibilityTables
    from bores.reservoir import Temperature as Temperature
    from bores.reservoir import load_boundary_conditions as load_boundary_conditions
    from bores.reservoir import make_boundary_conditions as make_boundary_conditions
    from bores.reservoir import make_boundary_region as make_boundary_region
    from bores.reservoir.equilibrium.factories import make_equilibrium as make_equilibrium
    from bores.reservoir.factories import make_reservoir as make_reservoir
    from bores.reservoir.schedule import SetCellSources as SetCellSources
    from bores.reservoir.schedule import SetRegionMultipliers as SetRegionMultipliers
    from bores.reservoir.summary import BlockGasSaturation as BlockGasSaturation
    from bores.reservoir.summary import BlockOilSaturation as BlockOilSaturation
    from bores.reservoir.summary import BlockPressure as BlockPressure
    from bores.reservoir.summary import BlockWaterSaturation as BlockWaterSaturation
    from bores.reservoir.summary import FieldAveragePressure as FieldAveragePressure
    from bores.reservoir.summary import FieldGasInPlace as FieldGasInPlace
    from bores.reservoir.summary import FieldOilInPlace as FieldOilInPlace
    from bores.reservoir.summary import FieldWaterInPlace as FieldWaterInPlace
    from bores.schedule import AllOf as AllOf
    from bores.schedule import AnyOf as AnyOf
    from bores.schedule import ComparisonOperator as ComparisonOperator
    from bores.schedule import DateEvent as DateEvent
    from bores.schedule import EndRun as EndRun
    from bores.schedule import IntervalEvent as IntervalEvent
    from bores.schedule import Schedule as Schedule
    from bores.schedule import ScheduleItem as ScheduleItem
    from bores.schedule import ThresholdEvent as ThresholdEvent
    from bores.schedule import TimeEvent as TimeEvent
    from bores.schedule import TimeStepEvent as TimeStepEvent
    from bores.schedule import TimeWindowEvent as TimeWindowEvent
    from bores.schedule import all_of as all_of
    from bores.schedule import any_of as any_of
    from bores.schedule import record_at as record_at
    from bores.schedule import record_every as record_every
    from bores.schedule.summary import SummaryReport as SummaryReport
    from bores.schedule.summary import TrackSummary as TrackSummary
    from bores.serde import DataStream as DataStream
    from bores.serde import open_store as open_store
    from bores.simulation.case.checkpoint import RunCheckpoint as RunCheckpoint
    from bores.simulation.case.factories import make_case as make_case
    from bores.simulation.case.memory import estimate_memory as estimate_memory
    from bores.simulation.case.results import RunSummary as RunSummary
    from bores.simulation.case.results import RunUpdate as RunUpdate
    from bores.simulation.runspec.base import RunSpec as RunSpec
    from bores.simulation.runspec.options.memory import MemoryOptions as MemoryOptions
    from bores.simulation.runspec.options.newton import StepLimitOptions as StepLimitOptions
    from bores.simulation.runspec.options.output import OutputOptions as OutputOptions
    from bores.simulation.runspec.options.physics import PhysicsOptions as PhysicsOptions
    from bores.simulation.runspec.options.wells import (
        ConnectionPressureMode as ConnectionPressureMode,
    )
    from bores.simulation.runspec.options.wells import WellSolveOptions as WellSolveOptions
    from bores.simulation.runspec.schedule import RetuneSolver as RetuneSolver
    from bores.timestep.schedule import RetuneTimer as RetuneTimer
    from bores.types import FluidPhase as FluidPhase
    from bores.types import Phases as Phases
    from bores.wells import FGIR as FGIR
    from bores.wells import FGIT as FGIT
    from bores.wells import FGOR as FGOR
    from bores.wells import FGPR as FGPR
    from bores.wells import FGPT as FGPT
    from bores.wells import FLPR as FLPR
    from bores.wells import FOIR as FOIR
    from bores.wells import FOIT as FOIT
    from bores.wells import FOPR as FOPR
    from bores.wells import FOPT as FOPT
    from bores.wells import FWCT as FWCT
    from bores.wells import FWIR as FWIR
    from bores.wells import FWIT as FWIT
    from bores.wells import FWPR as FWPR
    from bores.wells import FWPT as FWPT
    from bores.wells import WBHP as WBHP
    from bores.wells import WGIR as WGIR
    from bores.wells import WGIT as WGIT
    from bores.wells import WGOR as WGOR
    from bores.wells import WGPR as WGPR
    from bores.wells import WGPT as WGPT
    from bores.wells import WLPR as WLPR
    from bores.wells import WOIR as WOIR
    from bores.wells import WOIT as WOIT
    from bores.wells import WOPR as WOPR
    from bores.wells import WOPT as WOPT
    from bores.wells import WTHP as WTHP
    from bores.wells import WWCT as WWCT
    from bores.wells import WWIR as WWIR
    from bores.wells import WWIT as WWIT
    from bores.wells import WWPR as WWPR
    from bores.wells import WWPT as WWPT
    from bores.wells import BHPLimit as BHPLimit
    from bores.wells import RateLimit as RateLimit
    from bores.wells import RateQuantity as RateQuantity
    from bores.wells import THPLimit as THPLimit
    from bores.wells import WellBoreModel as WellBoreModel
    from bores.wells import WellSystem as WellSystem
    from bores.wells.controls import WellTargetMode as WellTargetMode
    from bores.wells.factories import get_vertical_placement as get_vertical_placement
    from bores.wells.factories import make_group_control as make_group_control
    from bores.wells.factories import make_injector as make_injector
    from bores.wells.factories import make_perforation as make_perforation
    from bores.wells.factories import make_producer as make_producer
    from bores.wells.factories import make_well_controls as make_well_controls
    from bores.wells.factories import make_well_system as make_well_system
    from bores.wells.factories import make_wells as make_wells
    from bores.wells.hydraulics.homogeneous import homogeneous_wellbore as homogeneous_wellbore
    from bores.wells.schedule import ActivateCompletions as ActivateCompletions
    from bores.wells.schedule import ActivateWells as ActivateWells
    from bores.wells.schedule import ClearLimits as ClearLimits
    from bores.wells.schedule import GasOilRatioThreshold as GasOilRatioThreshold
    from bores.wells.schedule import MultiplyConnectionFactors as MultiplyConnectionFactors
    from bores.wells.schedule import MultiplyWellTargets as MultiplyWellTargets
    from bores.wells.schedule import OpenWells as OpenWells
    from bores.wells.schedule import RateThreshold as RateThreshold
    from bores.wells.schedule import SetConnectionLimits as SetConnectionLimits
    from bores.wells.schedule import SetConnectionSkins as SetConnectionSkins
    from bores.wells.schedule import SetGroupControl as SetGroupControl
    from bores.wells.schedule import SetGroupLimit as SetGroupLimit
    from bores.wells.schedule import SetGuideRates as SetGuideRates
    from bores.wells.schedule import SetInjectivityMultipliers as SetInjectivityMultipliers
    from bores.wells.schedule import SetLimits as SetLimits
    from bores.wells.schedule import SetProductivityIndex as SetProductivityIndex
    from bores.wells.schedule import SetWellControls as SetWellControls
    from bores.wells.schedule import SetWellLift as SetWellLift
    from bores.wells.schedule import SetWellTargets as SetWellTargets
    from bores.wells.schedule import ShutInWells as ShutInWells
    from bores.wells.schedule import UpdateWellStatuses as UpdateWellStatuses
    from bores.wells.schedule import WaterCutThreshold as WaterCutThreshold
    from bores.wells.summary import FieldGasInjectionRate as FieldGasInjectionRate
    from bores.wells.summary import FieldGasOilRatio as FieldGasOilRatio
    from bores.wells.summary import FieldGasProductionRate as FieldGasProductionRate
    from bores.wells.summary import FieldOilProductionRate as FieldOilProductionRate
    from bores.wells.summary import FieldOilProductionTotal as FieldOilProductionTotal
    from bores.wells.summary import FieldWaterCut as FieldWaterCut
    from bores.wells.summary import FieldWaterInjectionRate as FieldWaterInjectionRate
    from bores.wells.summary import FieldWaterProductionRate as FieldWaterProductionRate
    from bores.wells.summary import WellBottomHolePressure as WellBottomHolePressure
    from bores.wells.summary import WellGasInjectionRate as WellGasInjectionRate
    from bores.wells.summary import WellGasOilRatio as WellGasOilRatio
    from bores.wells.summary import WellGasProductionRate as WellGasProductionRate
    from bores.wells.summary import WellOilProductionRate as WellOilProductionRate
    from bores.wells.summary import WellOilProductionTotal as WellOilProductionTotal
    from bores.wells.summary import WellWaterCut as WellWaterCut
    from bores.wells.summary import WellWaterInjectionRate as WellWaterInjectionRate
    from bores.wells.summary import WellWaterProductionRate as WellWaterProductionRate
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
    __all__.append("__version__")
