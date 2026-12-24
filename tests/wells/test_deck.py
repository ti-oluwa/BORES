"""Tests for `bores.wells.deck`: well keywords read from a deck."""

import math
import types
import typing
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bores.constants import c
from bores.deck import DeckFile
from bores.deck import keywords as k
from bores.errors import NotSupportedError, ValidationError
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.types import FluidPhase, Number, Orientation, UnitSystem
from bores.units import get_conversion_factors
from bores.wells.base import Perforation, Well, convert_perforation
from bores.wells.controls import (
    EconomicQuantity,
    InjectorControl,
    InjectorControlMode,
    ProducerControl,
    ProducerControlMode,
    RateLimit,
    RateQuantity,
)
from bores.wells.deck import (
    FIELD_SUMMARY_VECTORS,
    WELL_SUMMARY_VECTORS,
    apply_weltarg,
    get_connection_factor_well_index,
    get_connection_radius,
    is_status_only_producer_record,
    load_controls_from_records,
    load_group_control_from_record,
    load_group_controls_from_records,
    load_group_economic_limits_from_record,
    load_producer_control_from_record,
    load_summary_quantities,
    load_wells,
    load_wells_from_records,
    positive_or_none,
)
from bores.wells.hydraulics.base import BranchTree, compile_connection_fluids, plan_tree_walk
from bores.wells.hydraulics.vfp import (
    VFPTables,
)
from bores.wells.indices.wells import (
    WellIndex,
    build_well_index,
    compute_equivalent_radius_well_index,
    compute_peaceman_well_index,
    resolve_connection_terms,
)
from bores.wells.model import WellSystem
from bores.wells.workspace import PerforationWorkspace

VFPPROD_BODY = """VFPPROD
 3 2000 LIQ {wfr} {gfr} THP GRAT {units} BHP /
 100 500 /
 20 40 /
 0 1 /
 {gor0} {gor1} /
 0 1000 /
""" + "".join(
    f" {t} {w} {g} {a}  {10 * t + w + g + a} {100 + 10 * t + w + g + a} /\n"
    for t in (1, 2)
    for w in (1, 2)
    for g in (1, 2)
    for a in (1, 2)
)

WCONPROD_AND_WLIFT = """WCONPROD
 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 1* 3 250 /
/
WLIFT
 'P1' 100 OIL 2 400 /
/
"""


def deck_from(tmp_path: Path, text: str, unit: str = "FIELD") -> DeckFile:
    path = tmp_path / "case.DATA"
    path.write_text(f"RUNSPEC\n{unit}\nSCHEDULE\n{text}")
    return DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)


def producer_table(
    tmp_path: Path,
    *,
    wfr: str = "WCT",
    gfr: str = "GOR",
    units: str = "FIELD",
    unit: str = "FIELD",
    flo: str = "LIQ",
) -> DeckFile:
    body = VFPPROD_BODY.format(wfr=wfr, gfr=gfr, units=units, gor0=0.1, gor1=0.5).replace(
        "LIQ", flo, 1
    )
    return deck_from(tmp_path, body, unit=unit)


def build_well_system(**kwargs: typing.Any) -> WellSystem | None:
    from bores.wells.factories import make_producer, make_well_controls, make_wells
    from bores.wells.model import WellSystem

    built = {
        name: make_producer(
            name, surface_location=(0.0, 0.0), perforation_depths=(0.0, 10.0), target_bhp=1000.0
        )
        for name in ("P1", "P2", "P3")
    }
    return WellSystem(
        wells=make_wells(*(well for well, _ in built.values())),
        well_controls=make_well_controls(**{
            name: control for name, (_, control) in built.items()
        }),
        **kwargs,
    )


def scenario(
    *,
    unit_system: UnitSystem,
    geometry: str,
    reference_kind: str,
    rate_kind: str,
    dtype: type[np.floating],
) -> SimpleNamespace:
    """Per-connection inputs for one well in `unit_system`, consistent in its units."""

    from bores.types import PhaseValues
    from bores.units import get_conversion_factors
    from bores.wells.hydraulics.base import compile_connection_fluids
    from bores.wells.state import ConnectionSample

    count = 6
    rng = np.random.RandomState(7)
    if geometry == "vertical":
        depth = np.linspace(100.0, 600.0, count)
        measured = depth.copy()
    elif geometry == "horizontal":
        depth = np.full(count, 500.0)
        measured = np.linspace(900.0, 1900.0, count)
    else:
        depth = np.array([300.0, 250.0, 320.0, 310.0, 280.0, 340.0])
        measured = np.array([1000.0, 1100.0, 1230.0, 1330.0, 1450.0, 1580.0])
    reference_depth = {
        "top": depth.min(),
        "middle": np.median(depth) + 3.0,
        "below": depth.max() + 60.0,
    }[reference_kind]
    reference_measured = {
        "top": measured.min(),
        "middle": np.median(measured) + 3.0,
        "below": measured.max() + 60.0,
    }[reference_kind]
    oil, water, gas = (
        np.zeros(count) if rate_kind == "zero" else rng.uniform(50.0, 900.0, count)
        for _ in range(3)
    )
    raw = [
        ConnectionSample(
            cell_index=i,
            pressure=float(rng.uniform(1500, 3500)),
            temperature=200.0,
            saturations=PhaseValues(0.5, 0.3, 0.2),
            mobilities=PhaseValues(1.0, 1.0, 1.0),
            densities=PhaseValues(float(rng.uniform(40, 55)), 62.0, float(rng.uniform(2, 12))),
            viscosities=PhaseValues(float(rng.uniform(0.3, 3)), 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.2, 1.0, 0.01),
        )
        for i in range(count)
    ]
    factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
    tension = 1e-3 if unit_system is UnitSystem.SI else 1.0
    samples = [
        ConnectionSample(
            cell_index=s.cell_index,
            pressure=s.pressure * factors["pressure"],
            temperature=s.temperature,
            saturations=s.saturations,
            mobilities=s.mobilities,
            densities=PhaseValues(*(v * factors["density"] for v in s.densities)),
            viscosities=PhaseValues(*(v * factors["viscosity"] for v in s.viscosities)),
            gas_liquid_surface_tension=s.gas_liquid_surface_tension * tension,
            formation_volume_factors=s.formation_volume_factors,
        )
        for s in raw
    ]
    rate_factor = factors["reservoir_rate"]
    length = factors["length"]
    return types.SimpleNamespace(
        reference_depth=float(reference_depth * length),
        reference_measured_depth=float(reference_measured * length),
        reference_pressure=1000.0 * factors["pressure"],
        depths=(depth * length).astype(dtype),
        measured_depths=(measured * length).astype(dtype),
        oil=(oil * rate_factor).astype(dtype),
        water=(water * rate_factor).astype(dtype),
        gas=(gas * rate_factor).astype(dtype),
        fluids=compile_connection_fluids(connection_samples=samples, dtype=dtype),
        samples=samples,
        diameter=0.25 * length,
    )


KERNELS = [
    ("homogeneous", "homogeneous_wellbore"),
    ("beggs_and_brill", "beggs_and_brill_wellbore"),
    ("hagedorn_brown", "hagedorn_brown_wellbore"),
    ("gray", "gray_wellbore"),
    ("woldesemayat_ghajar", "woldesemayat_ghajar_wellbore"),
]


def connection_target(**target: int) -> None:
    from bores.datastructures import GridDimensions
    from bores.wells.schedule import get_matching_connection_rows

    dims = GridDimensions(nx=5, ny=5, nz=3)
    cells = np.array([dims.flat_index(2, 3, layer) for layer in range(3)])
    perforations = types.SimpleNamespace(
        connection_rows=lambda *, well_row: range(0, 3), get_cell_index=lambda *, row: cells[row]
    )
    grid = types.SimpleNamespace(dimensions=dims)
    return get_matching_connection_rows(
        perforations=perforations, well_row=0, grid=grid, well_name="P1", **target
    ).tolist()


def welopen_well(
    welopen_records: list[dict[str, int | str]] | list[dict[str, str]],
) -> Well | None:
    from bores.datastructures import GridDimensions
    from bores.wells.deck import load_well_from_records

    dims = GridDimensions(nx=3, ny=3, nz=3)
    cell_count = dims.nx * dims.ny * dims.nz
    depths = np.zeros((cell_count, 3))
    depths[:, 2] = np.arange(cell_count, dtype=float)
    grid = types.SimpleNamespace(
        dimensions=dims,
        cell_min_xyz=depths,
        cell_max_xyz=depths + 1.0,
        get_cell_center_at=lambda i, j, k: np.array([0.0, 0.0, 0.0]),
        is_cell_active=lambda cell: True,
    )
    welspecs = {"well": "P1", "inflow_equation": "STD", "i": 2, "j": 2}
    compdat = [
        {"well": "P1", "i": 2, "j": 2, "k1": layer, "k2": layer, "status": "OPEN", "diameter": 0.5}
        for layer in (1, 2, 3)
    ]
    return load_well_from_records(grid, welspecs, compdat, welopen_records=welopen_records)


def wpimult_perforations(
    wpimult_records: list[dict[str, Number | int | str] | dict[str, Number | str]]
    | list[dict[str, Number | int | str]],
    *,
    current_time: Number,
) -> list[None] | list[Number] | None:
    from bores.datastructures import GridDimensions
    from bores.wells.deck import load_well_from_records

    dims = GridDimensions(nx=3, ny=3, nz=3)
    cell_count = dims.nx * dims.ny * dims.nz
    depths = np.zeros((cell_count, 3))
    depths[:, 2] = np.arange(cell_count, dtype=float)
    grid = types.SimpleNamespace(
        dimensions=dims,
        cell_min_xyz=depths,
        cell_max_xyz=depths + 1.0,
        get_cell_center_at=lambda i, j, k: np.array([0.0, 0.0, 0.0]),
        is_cell_active=lambda cell: True,
    )
    welspecs = {"well": "P1", "inflow_equation": "STD", "i": 2, "j": 2}
    compdat = [
        {"well": "P1", "i": 2, "j": 2, "k1": layer, "k2": layer, "status": "OPEN", "diameter": 0.5}
        for layer in (1, 2, 3)
    ]
    well = load_well_from_records(
        grid, welspecs, compdat, wpimult_records=wpimult_records, current_time=current_time
    )
    return [perforation.connection_factor_multiplier for perforation in well.perforations]


def build_case_workspace(
    *,
    unit_system: UnitSystem,
    geometry: str = "vertical",
    mobility: Number = 1e-4,
    d_factor: Number = float("nan"),
) -> tuple[SimpleNamespace, PerforationWorkspace]:
    """A real perforation workspace for six connections, with rates of an ordinary size."""
    from bores.types import PhaseValues
    from bores.units import get_conversion_factors
    from bores.wells.state import ConnectionSample
    from bores.wells.workspace import build_perforation_workspace

    case = scenario(
        unit_system=unit_system,
        geometry=geometry,
        reference_kind="middle",
        rate_kind="zero",
        dtype=np.float64,
    )
    from bores.wells.resolution.spec import WellControlSpec

    factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
    # The rate is well index * mobility * drawdown * the radial flow constant, so scaling the well
    # index by the other factors keeps the rate the same size, in the unit system's own units, as
    # it is in field units.
    well_index_scale = (
        factors["reservoir_rate"]
        * factors["viscosity"]
        * WellControlSpec(unit_system=UnitSystem.FIELD).radial_flow_constant
        / (WellControlSpec(unit_system=unit_system).radial_flow_constant * factors["pressure"])
    )
    samples = [
        ConnectionSample(
            cell_index=s.cell_index,
            pressure=s.pressure,
            temperature=s.temperature,
            saturations=s.saturations,
            mobilities=PhaseValues(*([mobility / factors["viscosity"]] * 3)),
            densities=s.densities,
            viscosities=s.viscosities,
            gas_liquid_surface_tension=s.gas_liquid_surface_tension,
            formation_volume_factors=s.formation_volume_factors,
        )
        for s in case.samples
    ]
    workspace = build_perforation_workspace(
        well_indices=np.full(6, 400.0 * well_index_scale),
        representative_depths=case.depths,
        representative_measured_depths=case.measured_depths,
        connection_fluids=compile_connection_fluids(connection_samples=samples, dtype=np.float64),
        reference_measured_depth=case.reference_measured_depth,
        connection_conductivities=np.full(6, 4000.0 * well_index_scale),
        d_factor=d_factor / factors["reservoir_rate"],
        dtype=np.float64,
    )
    return case, workspace


def copy_workspace(workspace: PerforationWorkspace) -> PerforationWorkspace:
    """A deep copy of a perforation workspace, since solving updates its arrays in place."""
    import copy

    return copy.deepcopy(workspace)


def solver_arguments(
    solver_name: str,
    case: SimpleNamespace,
    workspace: PerforationWorkspace,
    unit_system: UnitSystem,
) -> typing.Any:
    from bores.units import get_conversion_factors
    from bores.wells.hydraulics.base import get_hydrostatic_divisor
    from bores.wells.hydraulics.hydrostatic import get_pressure_per_density_and_depth
    from bores.wells.resolution.spec import WellControlSpec

    spec = WellControlSpec(unit_system=unit_system)
    pressure = 2000.0 * get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
    common = (True, True, True, False)
    tail = (spec.radial_flow_constant, 20, 1e-6)
    if solver_name == "uniform":
        return (pressure, workspace, *common, *tail)
    if solver_name == "hydrostatic":
        return (
            case.reference_depth,
            pressure,
            workspace,
            *common,
            get_pressure_per_density_and_depth(unit_system),
            *tail,
        )
    import importlib

    factory = dict(KERNELS)[solver_name]
    options = getattr(importlib.import_module(f"bores.wells.hydraulics.{solver_name}"), factory)(
        tubing_inner_diameter=case.diameter, unit_system=unit_system
    ).options
    return (
        options,
        case.reference_depth,
        pressure,
        workspace,
        *common,
        get_hydrostatic_divisor(unit_system),
        *tail,
    )


FIXED_POINT_DRIVERS = ["uniform", "hydrostatic", *[name for name, _ in KERNELS]]


def reentry_records() -> list[dict[str, int | str]]:
    base = {"well": "P1", "i": 2, "j": 2, "k1": 1, "k2": 1, "status": "OPEN", "diameter": 0.5}
    return [
        {**base, "skin": 0.0, "schedule_time": 0.0},
        {**base, "skin": 5.0, "schedule_time": 10.0},
    ]


def load_reentered_well(
    *,
    current_time: Number,
    compdat: list[dict[str, int | str]] | None = None,
    wpimult: list[dict[str, Number | str]] | None = None,
) -> Well | None:
    from bores.datastructures import GridDimensions
    from bores.wells.deck import load_well_from_records

    dims = GridDimensions(nx=3, ny=3, nz=3)
    depths = np.zeros((27, 3))
    depths[:, 2] = np.arange(27, dtype=float)
    grid = types.SimpleNamespace(
        dimensions=dims,
        cell_min_xyz=depths,
        cell_max_xyz=depths + 1.0,
        get_cell_center_at=lambda i, j, k: np.zeros(3),
        is_cell_active=lambda cell: True,
    )
    return load_well_from_records(
        grid,
        {"well": "P1", "inflow_equation": "STD", "i": 2, "j": 2},
        compdat or reentry_records(),
        wpimult_records=wpimult,
        current_time=current_time,
    )


def reentered_compiled_system() -> SimpleNamespace:
    import attrs

    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.types import Orientation
    from bores.wells.base import WellStatus
    from bores.wells.compile import compile_well_system
    from bores.wells.factories import make_producer, make_well_controls, make_wells

    grid = make_cartesian_grid(nx=1, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
    well, control = make_producer(
        "P1", surface_location=(25.0, 25.0), perforation_depths=(0.0, 150.0), target_bhp=1000.0
    )
    first = well.perforations[0]
    versions = (
        first,
        attrs.evolve(first, skin=5.0, schedule_status=WellStatus.PENDING),
        attrs.evolve(first, skin=-2.0, schedule_status=WellStatus.PENDING),
    )
    compiled = compile_well_system(
        make_wells(attrs.evolve(well, perforations=versions)),
        make_well_controls(P1=control),
        grid,
        permeabilities={orientation: np.full(3, 100.0) for orientation in Orientation},
    )
    return types.SimpleNamespace(wells=compiled, reservoir=types.SimpleNamespace(grid=grid))


def vfp_system(
    tables: VFPTables | None,
    *,
    producer_table_number: int = 3,
    injector_table_number: int | None = None,
) -> SimpleNamespace:
    controls = {
        "P1": types.SimpleNamespace(vfp_table=producer_table_number),
        "I1": types.SimpleNamespace(vfp_table=injector_table_number),
    }
    return types.SimpleNamespace(
        wells={
            "P1": types.SimpleNamespace(is_injector=False),
            "I1": types.SimpleNamespace(is_injector=True),
        },
        well_controls=types.SimpleNamespace(get=controls.get),
        get_tubing_performance=lambda name: tables,
    )


HEADER = "RUNSPEC\nFIELD\nSPECGRID\n 10 10 3 1 F /\n"


def load(
    *, i: int = 1, j: int = 1, k1: int = 1, k2: int | None = None, head_i: int = 1, head_j: int = 1
) -> tuple[Grid, Well] | None:
    grid = make_cartesian_grid(nx=10, ny=10, nz=3, dx=100.0, dy=100.0, dz=10.0)
    deck = DeckFile(
        HEADER
        + f"WELSPECS\n 'W' 'G' {head_i} {head_j} 1* 'OIL' /\n/\n"
        + f"COMPDAT\n 'W' {i} {j} {k1} {k1 if k2 is None else k2} 'OPEN' 1* 1* 0.5 /\n/\n",
        encoding="utf-8",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wells = load_wells_from_records(grid, deck.get(k.WELSPECS), deck.get(k.COMPDAT))
    (name,) = [well for well in wells]
    well = wells[name] if isinstance(name, str) else name
    return grid, well


def shut_record(
    status: str, control_mode: str | None = None
) -> dict[str, Number | str | None] | dict[str, Number | str]:
    return {"well": "W1", "status": status, "control_mode": control_mode, "schedule_time": 0.0}


FIELD = UnitSystem.FIELD

METRIC = UnitSystem.METRIC

DECK = (
    "FIELD\nSPECGRID\n 3 3 2 1 F /\nDX\n 18*100 /\nDY\n 18*100 /\nDZ\n 18*20 /\n"
    "TOPS\n 9*8000 /\nPERMX\n 18*100 /\nPERMY\n 18*100 /\nPERMZ\n 18*10 /\nPORO\n 18*0.2 /\n"
)


def grid() -> Grid:
    return Grid.from_deck(DeckFile(DECK))


def terms(
    perforation: Perforation, **kwargs: Number
) -> tuple[Number, None] | tuple[Number, Number]:
    return resolve_connection_terms(
        perforation=perforation,
        grid=grid(),
        cell_index=4,
        partial_penetration_fraction=1.0,
        wellbore_radius=0.25,
        kx=100.0,
        ky=100.0,
        kz=10.0,
        **kwargs,
    )


def vertical(**fields: Number) -> Perforation:
    return Perforation(
        top_depth=8000.0, bottom_depth=8020.0, wellbore_radius=0.25, skin=0.5, **fields
    )


class TestAlqAndLiftKeywords:
    """`WCONPROD` and `WLIFT` carry the artificial lift quantity."""

    def test_wconprod_reads_alq_and_wlift_reads_every_item(self, tmp_path: Path) -> None:
        deck = deck_from(tmp_path, WCONPROD_AND_WLIFT)
        record = deck.get("WCONPROD")[0]
        assert record["alq"] == pytest.approx(250.0) and record["vfp_table"] == 3
        lift = deck.get("WLIFT")[0]
        assert (lift["well"], lift["trigger_limit"], lift["trigger_phase"]) == ("P1", 100.0, "OIL")
        assert (lift["new_vfp_table"], lift["new_alq"], lift["alq_shift"]) == (2, 400.0, 1e20)

    def test_producer_control_carries_the_vfp_table_and_alq(self, tmp_path: Path) -> None:
        record = deck_from(tmp_path, WCONPROD_AND_WLIFT).get("WCONPROD")[0]
        control = load_producer_control_from_record(record, UnitSystem.FIELD)
        assert control.vfp_table == 3 and control.artificial_lift_quantity == pytest.approx(250.0)

    def test_producer_control_defaults_to_no_table_and_no_lift(self, tmp_path: Path) -> None:
        deck = deck_from(tmp_path, "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 /\n/\n")
        control = load_producer_control_from_record(deck.get("WCONPROD")[0], UnitSystem.FIELD)
        assert control.vfp_table is None and control.artificial_lift_quantity == pytest.approx(0.0)

    def test_negative_alq_is_rejected(self, tmp_path: Path) -> None:
        record = dict(deck_from(tmp_path, WCONPROD_AND_WLIFT).get("WCONPROD")[0])
        record["alq"] = -1.0
        with pytest.raises(ValidationError):
            load_producer_control_from_record(record, UnitSystem.FIELD)


class TestTubingPerformanceKeyword:
    """The tubing performance deck keyword."""

    def test_tubing_performance_single_item_applies_to_every_well(self) -> None:
        from bores.wells.hydraulics import homogeneous_wellbore

        model = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        system = build_well_system(tubing_performance=model)
        assert all(system.get_tubing_performance(name) is model for name in ("P1", "P2", "P3"))
        assert build_well_system().get_tubing_performance("P1") is None

    def test_tubing_performance_mapping_uses_the_wildcard_as_the_fallback(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.hydraulics import homogeneous_wellbore

        model = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        tables = VFPTables.from_deck(producer_table(tmp_path))
        system = build_well_system(tubing_performance={"*": model, "P1": tables, "P2": None})
        assert system.get_tubing_performance("P1") is tables
        assert system.get_tubing_performance("P2") is None  # explicitly none, despite "*"
        assert system.get_tubing_performance("P3") is model
        assert (
            build_well_system(tubing_performance={"P1": model}).get_tubing_performance("P3")
            is None
        )

    def test_tubing_performance_rejects_wells_that_do_not_exist(self) -> None:
        from bores.wells.hydraulics import homogeneous_wellbore

        model = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        with pytest.raises(ValidationError, match="not in this system"):
            build_well_system(tubing_performance={"NOPE": model})

    def test_tubing_performance_converts_with_the_system(self, tmp_path: Path) -> None:
        tables = VFPTables.from_deck(producer_table(tmp_path))
        single = build_well_system(tubing_performance=tables).convert(UnitSystem.METRIC)
        assert single.tubing_performance.unit_system == UnitSystem.METRIC
        mapped = build_well_system(tubing_performance={"P1": tables, "P2": None}).convert(
            UnitSystem.METRIC
        )
        assert mapped.tubing_performance["P1"].unit_system == UnitSystem.METRIC
        assert mapped.tubing_performance["P2"] is None


class TestConnectionTargetsAndWelopen:
    """Connection targets and `WELOPEN`."""

    @pytest.mark.parametrize(
        "target",
        [
            {"i": 9, "j": 9, "k1": 1, "k2": 1},
            {"i": 3, "j": 4, "k1": 3, "k2": 1},
            {"i": 3, "j": 4, "k1": 0, "k2": 2},
        ],
    )
    def test_connection_target_that_selects_nothing_or_is_malformed_is_an_error(
        self, target: dict[str, int]
    ) -> None:
        with pytest.raises(ValidationError):
            connection_target(**target)

    def test_welopen_with_defaulted_layers_or_no_match_in_the_deck_loader(self) -> None:
        from bores.datastructures import GridDimensions
        from bores.wells.schedule import match_connection_target

        # specs span layers, the same matcher the runtime actions use
        spec = {"connection_i": 3, "connection_j": 4, "connection_k1": 1, "connection_k2": 3}
        assert match_connection_target(i=3, j=4, k1=0, k2=0, **spec)
        assert match_connection_target(i=0, j=0, k1=2, k2=2, **spec)
        assert not match_connection_target(i=3, j=5, k1=0, k2=0, **spec)
        assert not match_connection_target(i=3, j=4, k1=4, k2=5, **spec)
        with pytest.raises(ValidationError):
            match_connection_target(i=3, j=4, k1=2, k2=0, **spec)
        assert GridDimensions(nx=1, ny=1, nz=1)

    def test_deck_welopen_shuts_only_the_connections_it_targets(self) -> None:
        from bores.wells.base import CompletionStatus

        well = welopen_well([{"status": "SHUT", "i": 2, "j": 2, "k1": 2, "k2": 3}])
        assert [perforation.status for perforation in well.perforations] == [
            CompletionStatus.OPEN,
            CompletionStatus.SHUT,
            CompletionStatus.SHUT,
        ]
        every_layer = welopen_well([{"status": "SHUT", "i": 2, "j": 2, "k1": 0, "k2": 0}])
        assert all(
            perforation.status == CompletionStatus.SHUT for perforation in every_layer.perforations
        )
        # Naming no connection sets the well's own flag, and leaves its connections as they were
        whole_well = welopen_well([{"status": "SHUT"}])
        assert whole_well.open_status == CompletionStatus.SHUT
        assert all(
            perforation.status == CompletionStatus.OPEN for perforation in whole_well.perforations
        )

    def test_deck_welopen_that_matches_no_connection_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="matches no connection"):
            welopen_well([{"status": "SHUT", "i": 1, "j": 1, "k1": 1, "k2": 1}])

    def test_deck_welopen_no_match_error_names_the_layers_of_the_welopen_record(self) -> None:
        # The layers named are the `WELOPEN`'s own, not those of the last `COMPDAT` of the well
        with pytest.raises(ValidationError, match=r"i=1, j=1, k1=1, k2=1 "):
            welopen_well([{"status": "SHUT", "i": 1, "j": 1, "k1": 1, "k2": 1}])


class TestConnectionFactorMultipliers:
    """`WPIMULT` and connection factor multipliers."""

    def test_a_connection_factor_multiplier_also_scales_a_connection_factor_override(self) -> None:
        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.types import Orientation
        from bores.wells.compile import compile_well_system
        from bores.wells.factories import make_producer, make_well_controls, make_wells

        grid = make_cartesian_grid(nx=1, ny=1, nz=1, dx=50.0, dy=50.0, dz=50.0)
        well, control = make_producer(
            "P1",
            surface_location=(25.0, 25.0),
            perforation_depths=(0.0, 50.0),
            target_bhp=1000.0,
            connection_factor_override=10.0,
            connection_factor_multiplier=0.5,
        )
        compiled = compile_well_system(
            make_wells(well),
            make_well_controls(P1=control),
            grid,
            permeabilities={orientation: np.full(1, 100.0) for orientation in Orientation},
        )
        assert compiled.perforations.well_indices[0] == pytest.approx(5.0)

    def test_deck_wpimult_accumulates_and_only_applies_up_to_the_load_time(self) -> None:
        records = [
            {"well": "P1", "multiplier": 0.5, "schedule_time": 0.0},
            {
                "well": "P1",
                "multiplier": 0.5,
                "i": 2,
                "j": 2,
                "k1": 2,
                "k2": 2,
                "schedule_time": 5.0,
            },
            {"well": "P1", "multiplier": 3.0, "schedule_time": 10.0},
        ]
        assert wpimult_perforations(records, current_time=7.0) == pytest.approx([0.5, 0.25, 0.5])
        assert wpimult_perforations(records, current_time=10.0) == pytest.approx([1.5, 0.75, 1.5])
        assert wpimult_perforations(records, current_time=-1.0) == [None, None, None]

    def test_deck_wpimult_that_matches_no_connection_is_an_error(self) -> None:
        records = [
            {
                "well": "P1",
                "multiplier": 2.0,
                "i": 1,
                "j": 1,
                "k1": 1,
                "k2": 1,
                "schedule_time": 0.0,
            }
        ]
        with pytest.raises(ValidationError, match="matches no connection"):
            wpimult_perforations(records, current_time=1.0)

    def test_deck_wpimult_no_match_error_names_the_layers_of_the_wpimult_record(self) -> None:
        records = [
            {
                "well": "P1",
                "multiplier": 2.0,
                "i": 1,
                "j": 1,
                "k1": 1,
                "k2": 1,
                "schedule_time": 0.0,
            }
        ]
        with pytest.raises(ValidationError, match=r"i=1, j=1, k1=1, k2=1 "):
            wpimult_perforations(records, current_time=1.0)

    @pytest.mark.parametrize("solver_name", FIXED_POINT_DRIVERS)
    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    @pytest.mark.parametrize("d_factor", [float("nan"), 0.002])
    def test_each_compiled_solver_matches_the_same_code_run_as_python(
        self, solver_name: str, unit_system: UnitSystem, d_factor: Number
    ) -> None:
        from bores.wells.resolution import fixed_point

        driver = {
            "uniform": fixed_point.solve_uniform,
            "hydrostatic": fixed_point.solve_hydrostatic,
            "homogeneous": fixed_point.solve_homogeneous,
            "beggs_and_brill": fixed_point.solve_beggs_and_brill,
            "hagedorn_brown": fixed_point.solve_hagedorn_brown,
            "gray": fixed_point.solve_gray,
            "woldesemayat_ghajar": fixed_point.solve_woldesemayat_ghajar,
        }[solver_name]
        case, workspace = build_case_workspace(unit_system=unit_system, d_factor=d_factor)
        compiled_workspace, python_workspace = copy_workspace(workspace), copy_workspace(workspace)
        compiled = driver(*solver_arguments(solver_name, case, compiled_workspace, unit_system))
        interpreted = driver.py_func(
            *solver_arguments(solver_name, case, python_workspace, unit_system)
        )
        assert compiled.converged and interpreted.converged
        assert tuple(compiled) == pytest.approx(tuple(interpreted), rel=1e-9)
        for name in (
            "connection_pressures",
            "connection_oil_rates",
            "connection_water_rates",
            "connection_gas_rates",
            "well_indices",
        ):
            assert getattr(compiled_workspace, name) == pytest.approx(
                getattr(python_workspace, name), rel=1e-9
            )
        assert compiled.oil_rate > 0.0


class TestReenteredConnections:
    """Connections re-entered through `COMPDAT`."""

    def test_a_reentered_connection_is_one_connection_at_a_time(self) -> None:
        from bores.wells.base import WellStatus

        early = load_reentered_well(current_time=0.0)
        assert [(p.schedule_status, p.skin) for p in early.perforations] == [
            (WellStatus.ACTIVE, 0.0),
            (WellStatus.PENDING, 5.0),
        ]
        for time in (10.0, 15.0):
            later = load_reentered_well(current_time=time)
            assert [(p.schedule_status, p.skin) for p in later.perforations] == [
                (WellStatus.ACTIVE, 5.0)
            ]

    def test_wpimult_applies_to_the_connection_version_in_effect_and_resets_on_reentry(
        self,
    ) -> None:
        wpimult = [
            {"well": "P1", "multiplier": 0.5, "schedule_time": 5.0},
            {"well": "P1", "multiplier": 0.8, "schedule_time": 12.0},
        ]
        before = load_reentered_well(current_time=7.0, wpimult=wpimult)
        assert [p.connection_factor_multiplier for p in before.perforations] == [0.5, None]
        during = load_reentered_well(current_time=11.0, wpimult=wpimult)
        assert [p.connection_factor_multiplier for p in during.perforations] == [None]
        after = load_reentered_well(current_time=20.0, wpimult=wpimult)
        assert [p.connection_factor_multiplier for p in after.perforations] == [pytest.approx(0.8)]

    def test_wpimult_before_a_connection_starts_is_an_error(self) -> None:
        from bores.errors import ValidationError

        compdat = [{**reentry_records()[0], "schedule_time": 20.0}]
        wpimult = [{"well": "P1", "multiplier": 0.5, "schedule_time": 5.0}]
        with pytest.raises(ValidationError, match="in effect"):
            load_reentered_well(current_time=6.0, compdat=compdat, wpimult=wpimult)

    def test_reentering_part_of_a_layer_range_replaces_only_those_layers(self) -> None:
        base = reentry_records()[0]
        compdat = [
            {**base, "k1": 1, "k2": 3, "schedule_time": 0.0},
            {**base, "k1": 2, "k2": 2, "skin": 5.0, "schedule_time": 10.0},
        ]
        after = load_reentered_well(current_time=10.0, compdat=compdat)
        assert [(p.top_depth, p.skin) for p in after.perforations] == [
            (4.0, 0.0),
            (22.0, 0.0),
            (13.0, 5.0),
        ]

    def test_activating_a_reentered_connection_swaps_versions_in_order(self) -> None:
        from bores.schedule.base import ScheduleContext
        from bores.wells.schedule import ActivateCompletions

        model = reentered_compiled_system()
        statuses = model.wells.perforations.schedule_statuses
        assert statuses.tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0]
        swap = ActivateCompletions(well_names=("P1",), i=1, j=1, k1=1, k2=3)
        swap(model, ScheduleContext(time=10.0))
        assert statuses.tolist() == [0, 0, 0, 1, 1, 1, 0, 0, 0]
        swap(model, ScheduleContext(time=20.0))
        assert statuses.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1]
        swap(model, ScheduleContext(time=30.0))
        assert statuses.tolist() == [0, 0, 0, 0, 0, 0, 1, 1, 1]

    def test_connection_multipliers_and_targeted_status_changes_skip_connections_not_in_effect(
        self,
    ) -> None:
        from bores.schedule.base import ScheduleContext
        from bores.wells.schedule import (
            ActivateCompletions,
            MultiplyConnectionFactors,
            ShutInWells,
        )

        model = reentered_compiled_system()
        perforations = model.wells.perforations
        base_index = perforations.well_indices.copy()
        MultiplyConnectionFactors(well_names=("P1",), multiplier=0.5)(
            model, ScheduleContext(time=5.0)
        )
        assert perforations.well_indices[:3].tolist() == pytest.approx(
            (base_index[:3] * 0.5).tolist()
        )
        assert perforations.well_indices[3:].tolist() == pytest.approx(base_index[3:].tolist())

        ShutInWells(well_names=("P1",), i=1, j=1, k1=1, k2=3)(model, ScheduleContext(time=6.0))
        assert perforations.completion_statuses.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]

        ShutInWells(well_names=("P1",))(model, ScheduleContext(time=7.0))
        assert model.wells.open_statuses.tolist() == [0]
        assert perforations.completion_statuses.tolist() == [0, 0, 0, 1, 1, 1, 1, 1, 1]

        ActivateCompletions(well_names=("P1",), i=1, j=1, k1=1, k2=3)(
            model, ScheduleContext(time=10.0)
        )
        assert perforations.well_indices[3:6].tolist() == pytest.approx(base_index[3:6].tolist())


class TestScheduleTargetsInInactiveCells:
    """A later record that names only cells that are not active has nothing to act on."""

    @staticmethod
    def system(*, inactive_cell: int) -> SimpleNamespace:
        statuses = ["1"] * 3
        statuses[inactive_cell] = "0"
        grid = Grid.from_deck(
            DeckFile(
                "FIELD\nSPECGRID\n 1 1 3 1 F /\nDX\n 3*50 /\nDY\n 3*50 /\nDZ\n 3*50 /\n"
                f"TOPS\n 0 /\nACTNUM\n {' '.join(statuses)} /\n"
            )
        )
        system = reentered_compiled_system()
        return types.SimpleNamespace(
            wells=system.wells, reservoir=types.SimpleNamespace(grid=grid)
        )

    @pytest.mark.parametrize("action_type", ["completions", "factors", "shut"])
    def test_only_a_target_in_an_active_cell_must_match(self, action_type: str) -> None:
        from bores.schedule.base import ScheduleContext
        from bores.wells.schedule import (
            ActivateCompletions,
            MultiplyConnectionFactors,
            ShutInWells,
            targets_inactive_cells,
        )

        system = self.system(inactive_cell=1)
        perforations = system.wells.perforations
        # Leave the well no connection in layer 2, as loading a deck does for an inactive cell
        perforations.cell_indices[perforations.cell_indices == 1] = 0
        before = perforations.well_indices.copy(), perforations.completion_statuses.copy()
        target = {"well_names": ("P1",), "i": 1, "j": 1, "k1": 2, "k2": 2}
        action = {
            "completions": lambda: ActivateCompletions(**target),
            "factors": lambda: MultiplyConnectionFactors(**target, multiplier=0.5),
            "shut": lambda: ShutInWells(**target),
        }[action_type]()

        action(system, ScheduleContext(time=1.0))
        assert np.array_equal(perforations.well_indices, before[0])
        assert np.array_equal(perforations.completion_statuses, before[1])

        with pytest.raises(ValidationError, match="k1=2"):
            action(
                types.SimpleNamespace(
                    wells=system.wells, reservoir=self.system(inactive_cell=2).reservoir
                ),
                ScheduleContext(time=1.0),
            )
        assert not targets_inactive_cells(grid=system.reservoir.grid, i=1, j=1, k1=1, k2=2)


class TestVfpPreflight:
    """VFP tables exist for every well that uses them."""

    def test_vfp_preflight_accepts_tables_that_exist(self, tmp_path: Path) -> None:
        from bores.schedule import RunSequence, at, schedule
        from bores.wells.schedule import SetWellLift, check_vfp_references

        tables = VFPTables.from_deck(producer_table(tmp_path))
        plan = schedule(
            at(time=10.0, action=RunSequence(actions=(SetWellLift(well_name="P1", vfp_table=3),)))
        )
        check_vfp_references(well_system=vfp_system(tables), schedule=plan)
        check_vfp_references(well_system=vfp_system(tables))

    def test_vfp_preflight_reports_every_missing_table_and_where_it_came_from(
        self, tmp_path: Path
    ) -> None:
        from bores.errors import ValidationError
        from bores.schedule import RunSequence, at, schedule
        from bores.wells.schedule import SetWellLift, check_vfp_references

        tables = VFPTables.from_deck(producer_table(tmp_path))
        plan = schedule(
            at(
                time=10.0,
                action=RunSequence(actions=(SetWellLift(well_name="P1", vfp_table=9),)),
                name="swap",
            )
        )
        system = vfp_system(tables, injector_table_number=3)
        with pytest.raises(ValidationError) as caught:
            check_vfp_references(well_system=system, schedule=plan)
        message = str(caught.value)
        assert "well 'P1' (producer) uses VFP table 9 from schedule item 'swap'" in message
        assert "well 'I1' (injector) uses VFP table 3 from its initial control" in message

    def test_vfp_preflight_skips_wells_that_do_not_use_vfp_tables(self) -> None:
        from bores.wells.schedule import check_vfp_references

        check_vfp_references(well_system=vfp_system(None, producer_table_number=7))


class TestThpPreflight:
    """A schedule that asks a well for a tubing head pressure it cannot find is refused."""

    @staticmethod
    def make_plan(*, action: object) -> object:
        from bores.schedule import RunSequence, at, schedule

        return schedule(at(time=10.0, action=RunSequence(actions=(action,)), name="squeeze"))

    def test_a_well_put_under_thp_control_without_tubing_is_named_with_its_source(self) -> None:
        from bores.errors import ValidationError
        from bores.wells.controls import ProducerControlMode
        from bores.wells.schedule import SetWellControls, check_thp_references

        plan = self.make_plan(
            action=SetWellControls(
                well_names=("P1",), mode=ProducerControlMode.THP, target_thp=500.0
            )
        )
        with pytest.raises(
            ValidationError, match=r"well 'P1'.*schedule item 'squeeze' \(control\)"
        ):
            check_thp_references(
                well_system=vfp_system(None, producer_table_number=7), schedule=plan
            )

    def test_a_thp_limit_without_tubing_is_named_with_its_source(self) -> None:
        from bores.errors import ValidationError
        from bores.wells.compile import LimitKind
        from bores.wells.schedule import SetLimits, check_thp_references

        plan = self.make_plan(
            action=SetLimits(well_names=("P1",), kinds=(LimitKind.THP,), min_values=300.0)
        )
        with pytest.raises(ValidationError, match=r"well 'P1'.*\(limit\)"):
            check_thp_references(
                well_system=vfp_system(None, producer_table_number=7), schedule=plan
            )

    def test_a_well_with_tubing_is_accepted(self, tmp_path: Path) -> None:
        from bores.wells.controls import ProducerControlMode
        from bores.wells.schedule import SetWellControls, check_thp_references

        tables = VFPTables.from_deck(producer_table(tmp_path))
        plan = self.make_plan(
            action=SetWellControls(
                well_names=("P1",), mode=ProducerControlMode.THP, target_thp=500.0
            )
        )
        check_thp_references(well_system=vfp_system(tables), schedule=plan)


class TestCompdatOutsideGrid:
    """`COMPDAT` records outside the grid."""

    def test_the_last_cell_of_the_grid_is_accepted(self) -> None:
        grid, well = load(i=10, j=10, k1=3, head_i=10, head_j=10)
        assert grid.ijk_index(well.perforations[0].cell_index) == (9, 9, 2)
        assert tuple(well.surface_location) == pytest.approx((950.0, 950.0))

    @pytest.mark.parametrize(
        "location",
        [
            {"i": 11},
            {"j": 11},
            {"k1": 4},
            {"i": 0},
            {"k1": 3, "k2": 2},
        ],
    )
    def test_a_connection_outside_the_grid_is_rejected(self, location: dict[str, int]) -> None:
        with pytest.raises(ValidationError, match=r"`COMPDAT` connection.*10 x 10 x 3 grid"):
            load(**location)

    def test_a_well_head_outside_the_grid_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"`WELSPECS` head.*10 x 10 grid"):
            load(head_i=11)


class TestDeckControls:
    """Control keywords read from a deck."""

    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.FIELD])
    def test_empty_well_controls_take_the_deck_unit_system(self, unit_system: UnitSystem) -> None:
        controls = load_controls_from_records([], [], unit_system=unit_system)
        assert controls.unit_system is unit_system

    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.FIELD])
    def test_empty_group_controls_take_the_deck_unit_system(self, unit_system: UnitSystem) -> None:
        controls = load_group_controls_from_records([], [], unit_system=unit_system)
        assert controls.unit_system is unit_system

    @pytest.mark.parametrize("status", ["SHUT", "STOP", "shut"])
    def test_shut_or_stopped_record_without_a_control_mode_only_changes_status(
        self, status: str
    ) -> None:
        assert is_status_only_producer_record(shut_record(status))

    @pytest.mark.parametrize(
        "record",
        [shut_record("OPEN"), shut_record("SHUT", control_mode="ORAT"), {"well": "W1"}],
    )
    def test_other_records_are_not_status_only(
        self, record: dict[str, Number | str | None] | dict[str, Number | str] | dict[str, str]
    ) -> None:
        assert not is_status_only_producer_record(record)

    def test_status_only_record_leaves_no_control_in_the_replayed_controls(self) -> None:
        controls = load_controls_from_records(
            [shut_record("SHUT")], [], unit_system=UnitSystem.METRIC
        )
        assert "W1" not in controls
        assert controls.unit_system is UnitSystem.METRIC

    def test_open_producer_without_a_control_mode_raises_a_clear_error(self) -> None:
        with pytest.raises(ValidationError, match="no control mode"):
            load_producer_control_from_record(shut_record("OPEN"), unit_system=UnitSystem.METRIC)


class TestDeckGasUnitConversion:
    """Gas rates read from a deck are converted."""

    class TestGroupTargets:
        def test_a_group_gas_production_target_is_converted(self) -> None:
            record = {"control_mode": "GRAT", "gas_rate": 5000.0}
            assert load_group_control_from_record(
                record, is_injection=False, unit_system=FIELD
            ).target_rate == pytest.approx(5.0e6)
            assert load_group_control_from_record(
                record, is_injection=False, unit_system=METRIC
            ).target_rate == pytest.approx(5000.0)

        def test_other_group_production_targets_are_not_converted(self) -> None:
            record = {"control_mode": "ORAT", "oil_rate": 5000.0}
            control = load_group_control_from_record(record, is_injection=False, unit_system=FIELD)
            assert control.target_rate == pytest.approx(5000.0)

        @pytest.mark.parametrize(
            ("injector_type", "expected"), [("GAS", 5.0e6), ("WATER", 5000.0)]
        )
        def test_only_a_gas_injection_target_is_converted(
            self, injector_type: str, expected: Number
        ) -> None:
            record = {"control_mode": "RATE", "rate": 5000.0, "injector_type": injector_type}
            control = load_group_control_from_record(record, is_injection=True, unit_system=FIELD)
            assert control.target_rate == pytest.approx(expected)

    class TestGroupEconomicLimits:
        def test_a_minimum_gas_rate_is_converted(self) -> None:
            record = {"min_gas_rate": 2000.0, "min_oil_rate": 100.0}
            limits = {
                limit.quantity: limit.min_value
                for limit in load_group_economic_limits_from_record(record, FIELD)
            }
            assert limits[EconomicQuantity.GAS_RATE] == pytest.approx(2.0e6)
            assert limits[EconomicQuantity.OIL_RATE] == pytest.approx(100.0)

        def test_a_minimum_gas_rate_is_unchanged_in_metric(self) -> None:
            limits = load_group_economic_limits_from_record({"min_gas_rate": 2000.0}, METRIC)
            assert limits[0].min_value == pytest.approx(2000.0)

    class TestWeltarg:
        def producer(
            self, mode: ProducerControlMode = ProducerControlMode.OIL_RATE
        ) -> ProducerControl:
            return ProducerControl(mode=mode, target_rate=1.0, unit_system=FIELD)

        def injector(self, phase: FluidPhase) -> InjectorControl:
            return InjectorControl(
                injected_phase=phase,
                mode=InjectorControlMode.RATE,
                target_rate=1.0,
                unit_system=FIELD,
            )

        def test_a_gas_rate_target_is_converted(self) -> None:
            control = apply_weltarg(
                self.producer(), {"control_mode": "GRAT", "value": 3000.0}, FIELD
            )
            assert control.target_rate == pytest.approx(3.0e6)

        def test_an_oil_rate_target_is_not_converted(self) -> None:
            control = apply_weltarg(
                self.producer(), {"control_mode": "ORAT", "value": 3000.0}, FIELD
            )
            assert control.target_rate == pytest.approx(3000.0)

        def test_a_gas_injector_rate_is_converted_and_a_water_injector_rate_is_not(self) -> None:
            record = {"control_mode": "RATE", "value": 3000.0}
            gas = apply_weltarg(self.injector(FluidPhase.GAS), record, FIELD)
            water = apply_weltarg(self.injector(FluidPhase.WATER), record, FIELD)
            assert gas.target_rate == pytest.approx(3.0e6)
            assert water.target_rate == pytest.approx(3000.0)

        def test_a_pressure_target_is_not_converted(self) -> None:
            control = apply_weltarg(
                self.producer(), {"control_mode": "BHP", "value": 1500.0}, FIELD
            )
            assert control.target_bhp == pytest.approx(1500.0)


class TestConnectionOverrides:
    """Connection overrides from `COMPDAT`."""

    class TestPeacemanBranch:
        def test_with_no_override_nothing_changes(self) -> None:
            baseline, _ = terms(vertical())
            assert baseline > 0

        def test_kh_replaces_permeability_times_thickness_and_is_not_scaled_again(self) -> None:
            _, conductivity = terms(vertical(permeability_thickness=3000.0), net_to_gross=0.5)
            assert conductivity == pytest.approx(3000.0)  # no NTG, no partial penetration

            baseline, baseline_conductivity = terms(vertical(), net_to_gross=0.5)
            overridden, _ = terms(vertical(permeability_thickness=3000.0), net_to_gross=0.5)
            assert overridden / baseline == pytest.approx(3000.0 / baseline_conductivity)

        def test_the_equivalent_radius_replaces_the_one_worked_out(self) -> None:
            expected = compute_peaceman_well_index(
                permeability=100.0,
                interval_thickness=20.0,
                wellbore_radius=0.25,
                effective_drainage_radius=15.0,
                skin_factor=0.5,
                net_to_gross=1.0,
                regime_constant=0.0,
            )
            index, _ = terms(vertical(pressure_equivalent_radius=15.0))
            assert index == pytest.approx(expected)

        def test_a_larger_equivalent_radius_gives_a_smaller_index(self) -> None:
            small, _ = terms(vertical(pressure_equivalent_radius=5.0))
            large, _ = terms(vertical(pressure_equivalent_radius=50.0))
            assert large < small

        def test_both_together(self) -> None:
            expected = compute_peaceman_well_index(
                permeability=2000.0,
                interval_thickness=1.0,
                wellbore_radius=0.25,
                effective_drainage_radius=15.0,
                skin_factor=0.5,
                net_to_gross=1.0,
                regime_constant=0.0,
            )
            index, conductivity = terms(
                vertical(permeability_thickness=2000.0, pressure_equivalent_radius=15.0)
            )
            assert index == pytest.approx(expected) and conductivity == pytest.approx(2000.0)

        def test_an_explicit_connection_factor_still_wins_over_both(self) -> None:
            index, conductivity = terms(
                vertical(
                    connection_factor_override=7.0,
                    permeability_thickness=2000.0,
                    pressure_equivalent_radius=15.0,
                )
            )
            assert index == 7.0 and conductivity is None

        def test_the_wpimult_multiplier_still_scales_an_overridden_index(self) -> None:
            plain, _ = terms(vertical(permeability_thickness=2000.0))
            scaled, _ = terms(
                vertical(permeability_thickness=2000.0, connection_factor_multiplier=3.0)
            )
            assert scaled == pytest.approx(3.0 * plain)

    class TestEquivalentRadiusBranch:
        BASE: typing.ClassVar[dict[str, Number]] = dict(
            permeability=100.0,
            cell_volume=200000.0,
            completion_length=20.0,
            wellbore_radius=0.25,
            skin=0.5,
        )

        def test_zero_means_work_it_out(self) -> None:
            default = compute_equivalent_radius_well_index(**self.BASE)
            explicit_zero = compute_equivalent_radius_well_index(
                **self.BASE, equivalent_radius=0.0, permeability_thickness=0.0
            )
            assert default == explicit_zero

        def test_the_overrides_follow_the_formula(self) -> None:
            index = compute_equivalent_radius_well_index(
                **self.BASE, equivalent_radius=12.0, permeability_thickness=1500.0
            )
            assert index == pytest.approx(1500.0 / (np.log(12.0 / 0.25) + 0.5))

    class TestValidationAndUnits:
        def test_non_positive_values_are_rejected(self) -> None:
            with pytest.raises(ValidationError, match="permeability_thickness"):
                vertical(permeability_thickness=0.0)
            with pytest.raises(ValidationError, match="pressure_equivalent_radius"):
                vertical(pressure_equivalent_radius=-1.0)

        def test_conversion_scales_kh_by_permeability_times_length_and_the_radius_by_length(
            self,
        ) -> None:
            factors = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)
            length = factors["length"]
            connection = factors["permeability"] * length
            converted = convert_perforation(
                vertical(permeability_thickness=2000.0, pressure_equivalent_radius=10.0),
                length_factor=length,
                connection_factor=connection,
            )
            assert converted.permeability_thickness == pytest.approx(2000.0 * connection)
            assert converted.pressure_equivalent_radius == pytest.approx(10.0 * length)

        def test_a_deck_value_of_nothing_zero_or_negative_means_work_it_out(self) -> None:
            assert positive_or_none(None) is None and positive_or_none(0.0) is None
            assert positive_or_none(-1.0) is None and positive_or_none(2.5) == 2.5

    class TestFromTheDeck:
        WELLS = (
            "WELSPECS\n 'P' 'G' 1 1 1* OIL 120 /\n 'Q' 'G' 2 2 1* OIL /\n/\n"
            "COMPDAT\n 'P' 1 1 1 1 OPEN 1* 1* 0.5 250 2.5 1* Z 0.9 /\n 'Q' 2 2 1 1 OPEN 1* 1* 0.5 /\n/\n"
        )

        def test_compdat_and_welspecs_values_reach_the_well(self) -> None:
            deck = DeckFile(DECK + self.WELLS)
            wells = load_wells(deck, Grid.from_deck(deck))
            override, plain = wells["P"], wells["Q"]
            assert override.drainage_radius == 120.0
            assert override.perforations[0].permeability_thickness == 250.0
            assert override.perforations[0].pressure_equivalent_radius == 0.9
            assert plain.drainage_radius is None
            assert plain.perforations[0].permeability_thickness is None
            assert plain.perforations[0].pressure_equivalent_radius is None

        def test_a_well_converts_its_drainage_radius(self) -> None:
            deck = DeckFile(DECK + self.WELLS)
            well = load_wells(deck, Grid.from_deck(deck))["P"]
            length = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)["length"]
            assert well.convert(UnitSystem.METRIC).drainage_radius == pytest.approx(120.0 * length)

        def test_a_non_positive_drainage_radius_on_a_well_is_rejected(self) -> None:
            from bores.wells.factories import make_producer

            with pytest.raises(ValidationError, match="drainage_radius"):
                make_producer(
                    name="P",
                    perforation_depths=(8000.0, 8020.0),
                    surface_location=(0.0, 0.0),
                    target_bhp=1000.0,
                    drainage_radius=-5.0,
                )


class TestLoadSummaryQuantities:
    """The `SUMMARY` section's field and well mnemonics become the matching summary vectors."""

    HEADER: typing.ClassVar[str] = "RUNSPEC\nFIELD\nSPECGRID\n 4 4 1 1 F /\n"
    WELSPECS: typing.ClassVar[str] = (
        "WELSPECS\n 'P1' 'G' 1 1 1* OIL /\n 'P2' 'G' 2 2 1* OIL /\n 'I1' 'G' 3 3 1* WATER /\n/\n"
    )

    def load(self, summary: str, *, wells: bool = True) -> list[str]:
        deck = DeckFile(
            self.HEADER
            + f"SUMMARY\n{summary}"
            + "SCHEDULE\n"
            + (self.WELSPECS if wells else "")
            + "TSTEP\n 1 /\n",
            encoding="utf-8",
        )
        return [quantity.key for quantity in load_summary_quantities(deck)]

    @pytest.mark.parametrize("mnemonic", sorted(FIELD_SUMMARY_VECTORS))
    def test_a_field_mnemonic_requests_one_field_vector(self, mnemonic: str) -> None:
        assert self.load(f"{mnemonic}\n") == [mnemonic]

    @pytest.mark.parametrize("mnemonic", sorted(FIELD_SUMMARY_VECTORS))
    def test_a_field_mnemonic_builds_the_vector_it_names(self, mnemonic: str) -> None:
        deck = DeckFile(
            self.HEADER + f"SUMMARY\n{mnemonic}\nSCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8"
        )
        (quantity,) = load_summary_quantities(deck)
        assert type(quantity) is FIELD_SUMMARY_VECTORS[mnemonic]
        assert quantity.mnemonic == mnemonic

    @pytest.mark.parametrize("mnemonic", sorted(WELL_SUMMARY_VECTORS))
    def test_a_well_mnemonic_without_a_list_requests_every_well(self, mnemonic: str) -> None:
        assert self.load(f"{mnemonic}\n") == [f"{mnemonic}:P1", f"{mnemonic}:P2", f"{mnemonic}:I1"]

    @pytest.mark.parametrize("mnemonic", sorted(WELL_SUMMARY_VECTORS))
    def test_a_well_mnemonic_with_a_list_requests_only_those_wells(self, mnemonic: str) -> None:
        assert self.load(f"{mnemonic}\n 'P2' /\n") == [f"{mnemonic}:P2"]

    @pytest.mark.parametrize("mnemonic", sorted(WELL_SUMMARY_VECTORS))
    def test_a_well_mnemonic_builds_the_vector_it_names(self, mnemonic: str) -> None:
        deck = DeckFile(
            self.HEADER + f"SUMMARY\n{mnemonic}\n 'P1' /\nSCHEDULE\nTSTEP\n 1 /\n",
            encoding="utf-8",
        )
        (quantity,) = load_summary_quantities(deck)
        assert type(quantity) is WELL_SUMMARY_VECTORS[mnemonic]
        assert quantity.well_name == "P1"

    def test_field_vectors_come_before_well_vectors(self) -> None:
        assert self.load("WOPR\n 'P1' /\nFOPR\n") == ["FOPR", "WOPR:P1"]

    def test_repeated_well_requests_are_all_kept(self) -> None:
        assert self.load("WOPR\n 'P1' /\nWOPR\n 'P2' /\n") == ["WOPR:P1", "WOPR:P2"]

    def test_a_well_mnemonic_with_no_wells_in_the_deck_requests_nothing(self) -> None:
        assert self.load("WOPR\n", wells=False) == []

    def test_a_deck_that_requests_none_gives_none(self) -> None:
        assert self.load("NEWTON\n") == []

    def test_every_deck_mnemonic_has_a_class_with_the_same_mnemonic(self) -> None:
        for table in (FIELD_SUMMARY_VECTORS, WELL_SUMMARY_VECTORS):
            for mnemonic, vector in table.items():
                assert vector.mnemonic == mnemonic


class TestCompdatConnectionDefaults:
    """`COMPDAT` items left at their defaults mean what Eclipse says they mean."""

    COMPDAT = "WELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\nCOMPDAT\n{rows}/\n"

    def load(self, rows: str) -> Well:
        deck = DeckFile(DECK + self.COMPDAT.format(rows=rows))
        return load_wells(deck, Grid.from_deck(deck))["P"]

    def test_a_missing_diameter_is_one_foot(self) -> None:
        well = self.load(" 'P' 1 1 1 1 OPEN /\n")
        assert well.perforations[0].wellbore_radius == pytest.approx(0.5)

    def test_a_missing_diameter_is_one_foot_in_the_decks_own_units(self) -> None:
        metres = get_conversion_factors(UnitSystem.FIELD, UnitSystem.METRIC)["length"]
        assert get_connection_radius(None, unit_system=UnitSystem.METRIC) == pytest.approx(
            0.5 * metres
        )

    def test_the_diameter_is_halved_into_a_radius(self) -> None:
        assert self.load(" 'P' 1 1 1 1 OPEN 1* 1* 0.5 /\n").perforations[0].wellbore_radius == 0.25

    @pytest.mark.parametrize("item", ["1*", "-1", "0"])
    def test_a_missing_zero_or_negative_connection_factor_is_worked_out(self, item: str) -> None:
        well = self.load(f" 'P' 1 1 1 1 OPEN 1* {item} /\n")
        assert well.perforations[0].connection_factor_override is None

    def test_a_field_connection_factor_gives_that_rate_in_barrels_per_day(self) -> None:
        """`CF` is `cP*rb/day/psi`, so the rate per cP and psi is `CF` barrels a day."""
        well = self.load(" 'P' 1 1 1 1 OPEN 1* 10 /\n")
        index = well.perforations[0].connection_factor_override
        assert index is not None
        rate_in_cubic_feet = float(c.RADIAL_FLOW_CONSTANT_FIELD) * index
        assert rate_in_cubic_feet / c.STB_TO_CUBIC_FEET == pytest.approx(10.0)

    def test_a_metric_connection_factor_gives_that_rate_in_cubic_metres_per_day(self) -> None:
        index = get_connection_factor_well_index(10.0, unit_system=UnitSystem.METRIC)
        assert index is not None
        assert float(c.RADIAL_FLOW_CONSTANT_METRIC) * index == pytest.approx(10.0)


class TestWconprodRateLimits:
    """Every rate in a `WCONPROD` record other than the controlling one is a limit."""

    # well status mode oil water gas liquid resv bhp
    ORAT = "WCONPROD\n 'P1' OPEN ORAT 1000 2* 5000 1* 1000 /\n/\n"

    def control(self, tmp_path: Path, text: str) -> ProducerControl:
        deck = deck_from(tmp_path, text)
        return load_producer_control_from_record(deck.get("WCONPROD")[0], UnitSystem.FIELD)

    def test_the_controlling_rate_is_the_target_and_not_also_a_limit(self, tmp_path: Path) -> None:
        control = self.control(tmp_path, self.ORAT)
        assert control.target_rate == 1000.0
        assert {limit.quantity for limit in control.limits if isinstance(limit, RateLimit)} == {
            RateQuantity.LIQUID
        }

    def test_the_other_rates_become_limits_with_their_values(self, tmp_path: Path) -> None:
        control = self.control(tmp_path, self.ORAT)
        liquid = next(limit for limit in control.limits if isinstance(limit, RateLimit))
        assert liquid.max_value == 5000.0

    def test_a_gas_rate_limit_is_taken_from_the_decks_thousands_of_cubic_feet(
        self, tmp_path: Path
    ) -> None:
        control = self.control(tmp_path, "WCONPROD\n 'P1' OPEN LRAT 1* 1* 40 500 /\n/\n")
        gas = next(
            limit
            for limit in control.limits
            if isinstance(limit, RateLimit) and limit.quantity is RateQuantity.GAS
        )
        assert gas.max_value == pytest.approx(40_000.0)

    def test_a_well_on_bottom_hole_pressure_control_keeps_all_its_rate_limits(
        self, tmp_path: Path
    ) -> None:
        control = self.control(tmp_path, "WCONPROD\n 'P1' OPEN BHP 1000 2* 5000 1* 1500 /\n/\n")
        assert control.target_rate is None
        assert {limit.quantity for limit in control.limits if isinstance(limit, RateLimit)} == {
            RateQuantity.OIL,
            RateQuantity.LIQUID,
        }


def load_segmented_well(text: str, *, current_time: Number = 0.0) -> Well:
    """Loads the well P of a deck."""
    deck = DeckFile(text)
    return load_wells(deck, grid=Grid.from_deck(deck), current_time=current_time)["P"]


class TestWellSegments:
    """`WELSEGS` and `COMPSEGS` give a well's connections their measured depths."""

    WELLS = (
        "WELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\n"
        "COMPDAT\n 'P' 1 1 1 1 OPEN /\n 'P' 1 1 2 2 OPEN /\n/\n"
    )
    COMPSEGS = "COMPSEGS\n 'P' /\n 1 1 1 1 {first} /\n 1 1 2 1 {second} /\n/\n"

    def apply(self, *, welsegs: str, first: str, second: str) -> Well:
        text = DECK + self.WELLS + welsegs + self.COMPSEGS.format(first=first, second=second)
        return load_segmented_well(text)

    @staticmethod
    def stations(well: Well) -> list[tuple[Number, Number]]:
        assert well.trajectory is not None
        return [(station.measured_depth, station.z) for station in well.trajectory.stations]

    def test_a_range_of_segments_steps_down_the_bore_by_its_length_and_depth_change(self) -> None:
        well = self.apply(
            welsegs="WELSEGS\n 'P' 8000 100 1* INC /\n 2 4 1 1 50 40 0.5 /\n/\n",
            first="110 150",
            second="150 240",
        )
        assert self.stations(well) == [
            (100.0, 8000.0),
            (150.0, 8040.0),
            (200.0, 8080.0),
            (250.0, 8120.0),
        ]

    def test_absolute_lengths_and_depths_are_measured_from_the_wellhead_and_the_surface(
        self,
    ) -> None:
        well = self.apply(
            welsegs="WELSEGS\n 'P' 8000 100 1* ABS /\n 2 3 1 1 300 8100 0.5 /\n/\n",
            first="110 200",
            second="200 290",
        )
        assert self.stations(well) == [(100.0, 8000.0), (200.0, 8050.0), (300.0, 8100.0)]

    def test_connection_distances_are_measured_from_the_wellhead(self) -> None:
        well = self.apply(
            welsegs="WELSEGS\n 'P' 8000 100 1* INC /\n 2 2 1 1 100 100 0.5 /\n/\n",
            first="110 150",
            second="150 190",
        )
        assert [(p.top_md, p.bottom_md) for p in well.perforations] == [
            (110.0, 150.0),
            (150.0, 190.0),
        ]

    def test_a_segment_whose_outlet_comes_later_in_the_deck_is_still_placed(self) -> None:
        well = self.apply(
            welsegs=(
                "WELSEGS\n 'P' 8000 0 1* INC /\n 3 3 1 2 50 20 0.5 /\n 2 2 1 1 50 20 0.5 /\n/\n"
            ),
            first="10 50",
            second="50 90",
        )
        assert self.stations(well) == [(0.0, 8000.0), (50.0, 8020.0), (100.0, 8040.0)]

    def test_a_segment_whose_outlet_is_never_defined_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="never defined"):
            self.apply(
                welsegs="WELSEGS\n 'P' 8000 0 1* INC /\n 3 3 1 2 50 20 0.5 /\n/\n",
                first="10 50",
                second="50 90",
            )


class TestDeckLaterals:
    """`WELSEGS` branches other than the main bore become the well's laterals."""

    WELLS = (
        "WELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\n"
        "COMPDAT\n 'P' 1 1 1 1 OPEN /\n 'P' 1 1 2 2 OPEN /\n 'P' 2 1 1 1 OPEN /\n"
        " 'P' 3 1 1 1 OPEN /\n/\n"
    )
    COMPSEGS = (
        "COMPSEGS\n 'P' /\n 1 1 1 1 110 150 /\n 1 1 2 1 150 200 /\n"
        " 2 1 1 2 150 190 /\n 3 1 1 3 190 220 /\n/\n"
    )
    # Main bore down to 200, a lateral off the first main segment, and one off that lateral
    INCREMENTAL = (
        "WELSEGS\n 'P' 8000 100 1* INC /\n 2 3 1 1 50 20 0.5 /\n 4 4 2 2 40 10 0.5 /\n"
        " 5 5 3 4 30 5 0.5 /\n/\n"
    )

    def apply(self, welsegs: str, compsegs: str | None = None) -> Well:
        text = DECK + self.WELLS + welsegs + (compsegs or self.COMPSEGS)
        return load_segmented_well(text)

    @staticmethod
    def stations(trajectory: typing.Any) -> list[tuple[Number, Number]]:
        return [(station.measured_depth, station.z) for station in trajectory.stations]

    def test_the_branches_and_where_they_leave_are_as_the_deck_has_them(self) -> None:
        well = self.apply(self.INCREMENTAL)
        assert [(lat.branch, lat.parent_branch) for lat in well.laterals] == [(2, 1), (3, 2)]
        assert [lat.junction_measured_depth for lat in well.laterals] == [150.0, 190.0]
        assert self.stations(well.trajectory) == [
            (100.0, 8000.0),
            (150.0, 8020.0),
            (200.0, 8040.0),
        ]

    def test_a_lateral_starts_at_its_junction_and_continues_the_tubing_length(self) -> None:
        well = self.apply(self.INCREMENTAL)
        assert self.stations(well.laterals[0].trajectory) == [(150.0, 8020.0), (190.0, 8030.0)]
        assert self.stations(well.laterals[1].trajectory) == [(190.0, 8030.0), (220.0, 8035.0)]

    def test_each_perforation_is_on_the_branch_the_deck_names(self) -> None:
        well = self.apply(self.INCREMENTAL)
        assert [p.branch for p in well.perforations] == [1, 1, 2, 3]
        assert [(p.top_md, p.bottom_md) for p in well.perforations][2:] == [
            (150.0, 190.0),
            (190.0, 220.0),
        ]

    def test_absolute_lengths_give_the_same_branches(self) -> None:
        absolute = (
            "WELSEGS\n 'P' 8000 100 1* ABS /\n 2 3 1 1 200 8040 0.5 /\n 4 4 2 2 190 8030 0.5 /\n"
            " 5 5 3 4 220 8035 0.5 /\n/\n"
        )
        incremental = self.apply(self.INCREMENTAL)
        well = self.apply(absolute)
        assert [
            (lat.branch, lat.parent_branch, lat.junction_measured_depth) for lat in well.laterals
        ] == [
            (lat.branch, lat.parent_branch, lat.junction_measured_depth)
            for lat in incremental.laterals
        ]
        assert [self.stations(lat.trajectory) for lat in well.laterals] == [
            self.stations(lat.trajectory) for lat in incremental.laterals
        ]

    def test_records_in_any_order_give_the_same_well(self) -> None:
        reordered = (
            "WELSEGS\n 'P' 8000 100 1* INC /\n 5 5 3 4 30 5 0.5 /\n 4 4 2 2 40 10 0.5 /\n"
            " 2 3 1 1 50 20 0.5 /\n/\n"
        )
        assert self.apply(reordered).laterals == self.apply(self.INCREMENTAL).laterals

    def test_a_lateral_numbered_from_its_toe_gives_the_same_branches(self) -> None:
        header = "WELSEGS\n 'P' 8000 100 1* INC /\n 2 3 1 1 50 20 0.5 /\n"
        from_heel = header + " 4 4 2 2 20 5 0.5 /\n 5 5 2 4 20 5 0.5 /\n 6 6 3 5 30 5 0.5 /\n/\n"
        from_toe = header + " 5 5 2 2 20 5 0.5 /\n 4 4 2 5 20 5 0.5 /\n 6 6 3 4 30 5 0.5 /\n/\n"
        assert self.apply(from_toe).laterals == self.apply(from_heel).laterals

    @pytest.mark.parametrize(
        "record",
        [
            pytest.param(" 6 6 2 3 40 10 0.5 /\n", id="lateral"),
            pytest.param(" 6 6 1 4 40 10 0.5 /\n", id="main bore"),
        ],
    )
    def test_a_branch_joined_to_the_well_in_two_places_is_rejected(self, record: str) -> None:
        with pytest.raises(ValidationError, match="more than one place"):
            self.apply(self.INCREMENTAL.removesuffix("/\n") + record + "/\n")

    def test_a_connection_past_the_last_node_is_kept(self) -> None:
        # Branch 2's last node is at 190. A node is a point, not the end of the bore.
        compsegs = self.COMPSEGS.replace("3 1 1 3 190 220", "3 1 1 2 190 220")
        last = self.apply(self.INCREMENTAL, compsegs).perforations[-1]
        assert (last.branch, last.top_md, last.bottom_md) == (2, 190.0, 220.0)

    def test_a_branch_the_deck_never_defines_is_rejected(self) -> None:
        compsegs = self.COMPSEGS.replace("3 1 1 3 190 220", "3 1 1 7 190 220")
        with pytest.raises(ValidationError, match="branch 7"):
            self.apply(self.INCREMENTAL, compsegs)

    def test_a_missing_outlet_is_rejected(self) -> None:
        welsegs = self.INCREMENTAL.replace(" 4 4 2 2 40", " 4 4 2 9 40")
        with pytest.raises(ValidationError, match="never defined"):
            self.apply(welsegs)

    def test_segments_that_lead_into_each_other_are_rejected(self) -> None:
        welsegs = (
            "WELSEGS\n 'P' 8000 100 1* INC /\n 2 3 1 1 50 20 0.5 /\n 4 4 2 5 40 10 0.5 /\n"
            " 5 5 3 4 30 5 0.5 /\n/\n"
        )
        with pytest.raises(ValidationError, match="cycle"):
            self.apply(welsegs)


class TestRepeatedSegmentKeywords:
    """A well's `WELSEGS` and `COMPSEGS` keywords are read as one description of it."""

    START = (
        DECK
        + "SCHEDULE\nWELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\n"
        + "COMPDAT\n 'P' 1 1 1 1 OPEN /\n 'P' 1 1 2 2 OPEN /\n/\n"
        + "WELSEGS\n 'P' 8000 100 1* INC /\n 2 3 1 1 50 20 0.5 /\n/\n"
        + "COMPSEGS\n 'P' /\n 1 1 1 1 110 150 /\n 1 1 2 1 150 200 /\n/\n"
    )

    def test_a_later_welsegs_adds_to_the_wells_segments(self) -> None:
        well = load_segmented_well(
            self.START + "TSTEP\n 10 /\nWELSEGS\n 'P' 8000 100 1* INC /\n 4 4 1 3 50 20 0.5 /\n/\n"
        )
        assert well.trajectory is not None
        assert [station.measured_depth for station in well.trajectory.stations] == [
            100.0,
            150.0,
            200.0,
            250.0,
        ]

    def test_a_lateral_drilled_later_is_part_of_the_well(self) -> None:
        well = load_segmented_well(
            self.START
            + "TSTEP\n 10 /\nCOMPDAT\n 'P' 2 1 1 1 OPEN /\n/\n"
            + "WELSEGS\n 'P' 8000 100 1* INC /\n 4 4 2 2 40 10 0.5 /\n/\n"
            + "COMPSEGS\n 'P' /\n 2 1 1 2 150 190 /\n/\n"
        )
        assert [
            (lateral.branch, lateral.junction_measured_depth) for lateral in well.laterals
        ] == [(2, 150.0)]
        assert [perforation.branch for perforation in well.perforations] == [1, 1, 2]
        assert [perforation.is_active for perforation in well.perforations] == [True, True, False]

    def test_moving_the_top_segment_during_the_run_is_not_supported(self) -> None:
        later = "TSTEP\n 100 /\nWELSEGS\n 'P' 7900 100 1* INC /\n 2 3 1 1 50 20 0.5 /\n/\n"
        with pytest.raises(NotSupportedError, match="cannot change during a run"):
            load_segmented_well(self.START + later)
        # A run that starts after the change has it from the beginning
        assert load_segmented_well(self.START + later, current_time=100.0).reference_depth == 7900

    def test_a_well_drilled_later_gets_its_segments_with_its_connections(self) -> None:
        text = self.START.replace("SCHEDULE\n", "SCHEDULE\nTSTEP\n 30 /\n")
        assert load_segmented_well(text).reference_depth == 8000.0


class TestConnectionInAnInactiveCell:
    """A connection in a cell that is not active is left out of the well, with a warning."""

    # Column (1, 1) has cells 1 and 10. The first cell of column (2, 1) is inactive.
    INACTIVE = "ACTNUM\n 1 0 16*1 /\n"
    WELL = "SCHEDULE\nWELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\n"

    def load(self, schedule: str, *, current_time: Number = 0.0) -> Well:
        return load_segmented_well(
            DECK + self.INACTIVE + self.WELL + schedule, current_time=current_time
        )

    @pytest.mark.parametrize("factor", ["1*", "12.5"], ids=["no factor", "factor given"])
    def test_it_is_left_out_with_a_warning_that_says_where_and_why(self, factor: str) -> None:
        with pytest.warns(UserWarning, match=r"'P'.*\(2, 1, 1\).*not active"):
            well = self.load(
                f"COMPDAT\n 'P' 1 1 1 1 OPEN 1* {factor} /\n 'P' 2 1 1 2 OPEN 1* {factor} /\n/\n"
            )
        assert [perforation.cell_index for perforation in well.perforations] == [0, 10]

    def test_a_well_left_with_no_connection_is_an_error(self) -> None:
        with (
            pytest.warns(UserWarning, match="not active"),
            pytest.raises(ValidationError, match="'P' has no connection in an active cell"),
        ):
            self.load("COMPDAT\n 'P' 2 1 1 1 OPEN /\n/\n")

    @pytest.mark.filterwarnings("ignore:.*not active")
    @pytest.mark.parametrize(
        "keyword", ["WELOPEN\n 'P' SHUT 2 1 1 /\n/\n", "WPIMULT\n 'P' 0.5 2 1 1 /\n/\n"]
    )
    def test_a_record_that_names_only_it_changes_nothing(self, keyword: str) -> None:
        compdat = "COMPDAT\n 'P' 1 1 1 1 OPEN /\n 'P' 2 1 1 1 OPEN /\n/\n"
        assert self.load(compdat + keyword).perforations == self.load(compdat).perforations

    @pytest.mark.filterwarnings("ignore")
    def test_its_segment_lengths_are_left_out_too(self) -> None:
        well = self.load(
            "COMPDAT\n 'P' 1 1 1 1 OPEN /\n 'P' 2 1 1 1 OPEN /\n/\n"
            "WELSEGS\n 'P' 8000 8000 1* INC /\n 2 3 1 1 50 10 0.5 /\n/\n"
            "COMPSEGS\n 'P' /\n 1 1 1 1 8000 8020 /\n 2 1 1 1 8020 8080 /\n/\n"
        )
        assert [(p.cell_index, p.top_md) for p in well.perforations] == [(0, 8000.0)]


class TestInvalidSegmentKeywords:
    """`WELSEGS` and `COMPSEGS` keywords that do not fit the well, or that are not supported."""

    START = TestRepeatedSegmentKeywords.START

    def test_segments_without_connection_lengths_still_set_the_reference_depth(self) -> None:
        text = self.START[: self.START.index("COMPSEGS")]
        with pytest.warns(UserWarning, match="no `COMPSEGS`"):
            well = load_segmented_well(text)
        assert well.reference_depth == 8000.0
        assert well.trajectory is None

    def test_connection_lengths_without_segments_are_rejected(self) -> None:
        start, end = self.START.index("WELSEGS"), self.START.index("COMPSEGS")
        with pytest.raises(ValidationError, match="no `WELSEGS`"):
            load_segmented_well(self.START[:start] + self.START[end:])

    @pytest.mark.parametrize("keyword", ["WELSEGS", "COMPSEGS"])
    def test_a_well_the_deck_never_defines_is_rejected(self, keyword: str) -> None:
        text = self.START.replace(f"{keyword}\n 'P'", f"{keyword}\n 'Q'")
        with pytest.raises(ValidationError, match=f"`{keyword}` names well 'Q'"):
            load_segmented_well(text)

    def test_a_connection_that_ends_before_it_starts_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"ends at 110\.0 .* starts at 150\.0"):
            load_segmented_well(self.START.replace("1 110 150 /", "1 150 110 /"))

    def test_a_connection_over_a_range_of_cells_is_not_supported(self) -> None:
        with pytest.raises(NotSupportedError, match="range of cells"):
            load_segmented_well(self.START.replace("1 110 150 /", "1 110 150 Z 2 /"))

    def test_a_main_bore_with_only_the_top_segment_is_not_supported(self) -> None:
        # Every other segment is on a lateral that leaves the top one
        text = self.START.replace("2 3 1 1 50 20", "2 3 2 1 50 20")
        text = text.replace("1 1 1 1 110", "1 1 1 2 110").replace("1 1 2 1 150", "1 1 2 2 150")
        with pytest.raises(NotSupportedError, match="only the top segment"):
            load_segmented_well(text)

    def test_a_warning_names_the_segment_properties_that_have_no_effect(self) -> None:
        with pytest.warns(UserWarning, match=r"diameter.*'P'"):
            load_segmented_well(self.START)


def load_connections(schedule: str, *, permeability_z: Number = 10.0) -> WellIndex:
    """Loads the well P of a deck and resolves its connections."""
    deck = DeckFile(DECK + "SCHEDULE\n" + schedule)
    deck_grid = Grid.from_deck(deck)
    return build_well_index(
        grid=deck_grid,
        well=load_wells(deck, grid=deck_grid)["P"],
        permeabilities={
            Orientation.X: np.full(18, 100.0),
            Orientation.Y: np.full(18, 100.0),
            Orientation.Z: np.full(18, permeability_z),
        },
    )


class TestLayerRanges:
    """A `COMPDAT` record for several layers gives one connection in each."""

    WELSPECS = "WELSPECS\n 'P' 'G' 2 2 1* OIL /\n/\n"
    RANGE = WELSPECS + "COMPDAT\n 'P' 2 2 1 2 OPEN /\n/\n"
    SEGMENTS = (
        "WELSEGS\n 'P' 7990 7990 1* INC /\n 2 3 1 1 30 30 0.5 /\n/\n"
        "COMPSEGS\n 'P' /\n 2 2 1 1 8000 8020 /\n 2 2 2 1 8020 8040 /\n/\n"
    )

    def test_a_segmented_well_connects_to_every_layer(self) -> None:
        connections = load_connections(self.RANGE + self.SEGMENTS).perforations
        assert [connection.cell_index for connection in connections] == [4, 13]
        assert [connection.representative_measured_depth for connection in connections] == [
            8010.0,
            8030.0,
        ]

    def test_a_connection_away_from_the_wellhead_is_in_its_own_column(self) -> None:
        head_elsewhere = self.RANGE.replace("'G' 2 2", "'G' 1 1")
        connections = load_connections(head_elsewhere).perforations
        assert [connection.cell_index for connection in connections] == [4, 13]

    def test_a_range_is_the_same_as_a_record_for_each_layer(self) -> None:
        single = self.WELSPECS + "COMPDAT\n 'P' 2 2 1 1 OPEN /\n 'P' 2 2 2 2 OPEN /\n/\n"
        assert load_connections(self.RANGE) == load_connections(single)


class TestReenteredSegmentConnections:
    """A connection of a segmented well that a later `COMPDAT` gives again."""

    WELL = (
        TestLayerRanges.WELSPECS
        + "COMPDAT\n 'P' 2 2 1 1 OPEN /\n 'P' 2 2 2 2 OPEN /\n/\n"
        + TestLayerRanges.SEGMENTS
    )
    REENTRY = "TSTEP\n 10 /\nCOMPDAT\n 'P' 2 2 2 2 SHUT /\n/\n"

    @pytest.mark.parametrize(
        ("current_time", "expected"),
        [(0.0, [8000.0, 8020.0, 8020.0]), (10.0, [8000.0, 8020.0])],
    )
    def test_a_reentered_connection_keeps_its_measured_depth(
        self, current_time: Number, expected: list[Number]
    ) -> None:
        well = load_segmented_well(
            DECK + "SCHEDULE\n" + self.WELL + self.REENTRY, current_time=current_time
        )
        assert [perforation.top_md for perforation in well.perforations] == expected

    def test_moving_a_connection_during_the_run_is_not_supported(self) -> None:
        moved = "TSTEP\n 10 /\nCOMPSEGS\n 'P' /\n 2 2 2 1 8020 8035 /\n/\n"
        text = DECK + "SCHEDULE\n" + self.WELL + moved
        with pytest.raises(NotSupportedError, match=r"\(2, 2, 2\)"):
            load_segmented_well(text)
        assert load_segmented_well(text, current_time=10.0).perforations[1].bottom_md == 8035.0


class TestSegmentsAndWellIndex:
    """`COMPSEGS` places a connection along the wellbore and leaves its well index alone."""

    DECK = (
        "FIELD\nSPECGRID\n 4 1 1 1 F /\nDX\n 4*100 /\nDY\n 4*100 /\nDZ\n 4*20 /\n"
        "TOPS\n 4*8000 /\nSCHEDULE\nWELSPECS\n 'P' 'G' 1 1 1* OIL /\n/\n"
        "COMPDAT\n 'P' 1 1 1 1 OPEN 2* 0.5 3* {direction} /\n"
        " 'P' 2 1 1 1 OPEN 2* 0.5 3* {direction} /\n"
        " 'P' 3 1 1 1 OPEN 2* 0.5 3* {direction} /\n/\n"
    )
    SEGMENTS = (
        "WELSEGS\n 'P' 8002 8000 1* INC /\n 2 4 1 1 100 0 0.5 /\n/\n"
        "COMPSEGS\n 'P' /\n 1 1 1 1 8000 8100 /\n 2 1 1 1 8140 8155 /\n"
        " 3 1 1 1 8200 8300 /\n/\n"
    )

    def indices(self, text: str) -> list[Number | None]:
        deck = DeckFile(text)
        deck_grid = Grid.from_deck(deck)
        well_index = build_well_index(
            grid=deck_grid,
            well=load_wells(deck, grid=deck_grid)["P"],
            permeabilities={
                Orientation.X: np.full(4, 100.0),
                Orientation.Y: np.full(4, 100.0),
                Orientation.Z: np.full(4, 10.0),
            },
        )
        return [connection.well_index for connection in well_index]

    @pytest.mark.parametrize("direction", ["X", "Y", "Z"])
    def test_segments_do_not_change_a_connections_well_index(self, direction: str) -> None:
        text = self.DECK.format(direction=direction)
        without_segments = self.indices(text)
        assert self.indices(text + self.SEGMENTS) == without_segments
        if direction == "X":
            assert without_segments == pytest.approx([913.775] * 3, rel=1e-6)


class TestHorizontalLateralWell:
    """
    A vertical main bore with a long horizontal lateral, whose toe has a short branch of its own.
    The connections reach past the last node of the main bore, and the one on the short branch
    is centred before the junction it leaves from.
    """

    DECK = (
        "METRIC\nSPECGRID\n 5 1 3 1 F /\nDX\n 15*200 /\nDY\n 15*200 /\nDZ\n 15*25 /\n"
        "TOPS\n 5*2500 /\n"
        "SCHEDULE\nWELSPECS\n 'P' 'G' 5 1 1* OIL /\n/\n"
        "COMPDAT\n 'P' 5 1 1 3 OPEN 2* 0.2 /\n 'P' 4 1 2 2 OPEN 2* 0.2 3* X /\n"
        " 'P' 3 1 2 2 OPEN 2* 0.2 3* X /\n 'P' 2 1 2 2 OPEN 2* 0.2 3* X /\n"
        " 'P' 1 1 2 2 OPEN 2* 0.2 3* X /\n/\n"
        "WELSEGS\n 'P' 2510 2510 1* ABS HF- /\n 2 2 1 1 2535 2535 0.3 /\n"
        " 3 3 1 2 2560 2560 0.2 /\n 4 4 2 2 2735 2536 0.2 /\n 6 6 2 4 3035 2539 0.2 /\n"
        " 7 7 2 6 3335 2533 0.2 /\n 8 8 3 7 3336 2533 0.2 /\n/\n"
        "COMPSEGS\n 'P' /\n 5 1 1 1 2510 2525 /\n 5 1 2 1 2525 2550 /\n"
        " 5 1 3 1 2550 2575 /\n 4 1 2 2 2635 2835 /\n 3 1 2 2 2835 3035 /\n"
        " 2 1 2 2 3035 3235 /\n 1 1 2 3 3230 3430 /\n/\n"
    )

    @pytest.fixture
    def well(self) -> Well:
        return load_segmented_well(self.DECK)

    @pytest.fixture
    def connections(self, well: Well) -> WellIndex:
        return build_well_index(
            grid=Grid.from_deck(DeckFile(self.DECK)),
            well=well,
            permeabilities={orientation: np.full(15, 100.0) for orientation in Orientation},
        )

    def test_it_loads_with_every_connection_on_its_branch(self, well: Well) -> None:
        assert [perforation.branch for perforation in well.perforations] == [1, 1, 1, 2, 2, 2, 3]
        assert [
            (lateral.branch, lateral.parent_branch, lateral.junction_measured_depth)
            for lateral in well.laterals
        ] == [(2, 1, 2535.0), (3, 2, 3335.0)]

    def test_a_connections_depth_is_interpolated_from_its_segments(
        self, connections: WellIndex
    ) -> None:
        # The first is nearest to the top segment, so it takes the depth of its cell
        assert [connection.representative_depth for connection in connections] == pytest.approx([
            2512.5,
            2537.5,
            2562.5,
            2536.0,
            2538.0,
            2537.0,
            2533.0,
        ])

    def test_a_connections_inclination_is_that_of_the_bore_through_it(
        self, connections: WellIndex
    ) -> None:
        inclinations = [connection.inclination_from_vertical for connection in connections]
        assert inclinations[:3] == [0.0, 0.0, 0.0]
        assert inclinations[3:] == pytest.approx([
            math.acos(1 / 200),
            math.acos(3 / 300),
            math.acos(6 / 300),
            math.pi / 2,
        ])

    @pytest.mark.parametrize(
        ("items", "expected"),
        [
            pytest.param("2* 2540", 2540.0, id="given"),
            pytest.param("2* 0", 2538.0, id="zero is defaulted"),
            # From segment 4 at 2735 and depth 2536, on towards segment 6
            pytest.param("4* 4", 2538.0, id="outlet segment given"),
            # From segment 7 at 3335 and depth 2533, back towards segment 6
            pytest.param("4* 7", 2541.0, id="far segment given"),
        ],
    )
    def test_a_record_may_give_the_depth_or_the_segment(
        self, items: str, expected: Number
    ) -> None:
        text = self.DECK.replace("2835 3035 /", f"2835 3035 {items} /")
        assert load_segmented_well(text).perforations[4].center_depth == pytest.approx(expected)

    @pytest.mark.parametrize(
        ("items", "error", "message"),
        [
            pytest.param("4* 99", ValidationError, "segment 99", id="missing segment"),
            pytest.param("4* 3", NotSupportedError, "branch 1", id="another branch"),
            pytest.param("2* -1", NotSupportedError, "negative", id="negative depth"),
        ],
    )
    def test_a_record_that_misplaces_its_connection_is_rejected(
        self, items: str, error: type[Exception], message: str
    ) -> None:
        with pytest.raises(error, match=message):
            load_segmented_well(self.DECK.replace("2835 3035 /", f"2835 3035 {items} /"))

    def test_a_given_depth_follows_the_unit_system(self) -> None:
        deck = DeckFile(self.DECK)
        wells = load_wells(deck, grid=Grid.from_deck(deck)).convert(UnitSystem.FIELD)
        assert wells["P"].perforations[4].center_depth == pytest.approx(2538.0 / 0.3048)

    def test_a_connection_before_its_junction_flows_in_at_the_junction(
        self, connections: WellIndex
    ) -> None:
        # Its centre is at 3330 and its branch starts at 3335
        assert connections.perforations[-1].representative_measured_depth == 3335.0

    def test_every_branch_carries_the_flow_of_what_is_beyond_it(
        self, well: Well, connections: WellIndex
    ) -> None:
        count = len(connections.perforations)
        walk = plan_tree_walk(
            reference_depth=2510.0,
            reference_measured_depth=2510.0,
            representative_depths=np.array([
                connection.representative_depth for connection in connections
            ]),
            representative_measured_depths=np.array([
                connection.representative_measured_depth for connection in connections
            ]),
            connection_oil_rates=np.ones(count),
            connection_water_rates=np.zeros(count),
            connection_gas_rates=np.zeros(count),
            branches=BranchTree(
                branch_indices=np.array([p.branch for p in well.perforations]),
                branch_numbers=np.array([2, 3]),
                branch_parents=np.array([1, 2]),
                junction_measured_depths=np.array([2535.0, 3335.0]),
                junction_depths=np.array([2535.0, 2533.0]),
            ),
        )
        carried = dict(zip(walk.end_nodes.tolist(), walk.carried_oil_rates.tolist(), strict=True))
        # Nodes 7 and 8 are the junctions of branches 2 and 3, after the seven connections
        assert (carried[7], carried[8]) == (6.0, 1.0)
        walked = [-1]
        for previous, end in zip(
            walk.previous_indices.tolist(), walk.end_nodes.tolist(), strict=True
        ):
            assert previous in walked
            walked.append(end)


class TestDeckLateralsCompile:
    """A well read from a deck with laterals compiles to the branches the deck describes."""

    def test_the_compiled_well_has_the_decks_branches_and_junctions(self) -> None:
        from bores.types import Orientation
        from bores.wells.compile import compile_well_system
        from bores.wells.factories import make_producer, make_well_controls, make_wells

        well = TestDeckLaterals().apply(TestDeckLaterals.INCREMENTAL)
        _, control = make_producer(
            "P",
            surface_location=(50.0, 50.0),
            trajectory=well.trajectory,
            perforations=[well.perforations[0]],
            target_bhp=1000.0,
            reference_depth=8000.0,
        )
        deck_grid = grid()
        compiled = compile_well_system(
            make_wells(well),
            make_well_controls(P=control),
            deck_grid,
            permeabilities={orientation: np.full(18, 100.0) for orientation in Orientation},
        )
        assert compiled.branch_numbers.tolist() == [2, 3]
        assert compiled.branch_parents.tolist() == [1, 2]
        assert compiled.junction_measured_depths.tolist() == [150.0, 190.0]
        assert compiled.junction_depths.tolist() == [8020.0, 8030.0]
        assert compiled.perforations.branch_indices.tolist() == [1, 1, 2, 3]


class TestDeckWellReferenceDepth:
    def test_a_multi_segment_well_is_referenced_at_its_top_segment(self) -> None:
        well = TestDeckLaterals().apply(TestDeckLaterals.INCREMENTAL)
        assert well.reference_depth == 8000.0
