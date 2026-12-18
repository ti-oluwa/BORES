"""Tests for `bores.wells.resolution.tubing`: datum shifts, flowing columns and the pressure walk."""

import logging
import types
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.precision import with_precision
from bores.types import FloatArray, Number, OneDimension, UnitSystem
from bores.units import get_conversion_factors
from bores.wells.base import WellType
from bores.wells.compile import CompiledWellSystem, InjectorControlModeTag, ProducerControlModeTag
from bores.wells.controls import RateLimit
from bores.wells.hydraulics.base import WellBoreModel, compile_connection_fluids
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.vfp import (
    VFPData,
    VFPFlowType,
    VFPGasFractionType,
    VFPTable,
    VFPTables,
    VFPWaterFractionType,
)
from bores.wells.resolution.spec import ConnectionPressureMode
from bores.wells.resolution.tubing import FlowingFluid
from bores.wells.state import ConnectionSample
from bores.wells.trajectory import WellTrajectory
from bores.wells.workspace import ConnectionRates, WellsWorkspace
from tests.wells.factories import NORMAL, SURFACE, Well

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


def lookup_table(
    *, flow_type: VFPFlowType, water_type: VFPWaterFractionType, gas_type: VFPGasFractionType
) -> VFPTable:
    return VFPTable(
        VFPData(
            table_number=1,
            well_type=WellType.PRODUCER,
            datum_depth=2000.0,
            flow_type=flow_type,
            water_fraction_type=water_type,
            gas_fraction_type=gas_type,
            flow_rates=np.array([1.0, 10.0]),
            thps=np.array([10.0, 20.0]),
            water_fractions=np.array([0.0, 2.0]),
            gas_fractions=np.array([0.0, 7.0]),
            bhps=np.zeros((2, 2, 2, 2, 1)),
        )
    )


def tubing_stand_ins(
    tmp_path: Path, *, vfp_number: list[int]
) -> tuple[SimpleNamespace, VFPTables]:
    from bores.wells.compile import UNSET_INT

    controls = types.SimpleNamespace(
        artificial_lift_quantities=np.array([0.0, 25.0]),
        well_kinds=np.array([0, 0]),
        get_vfp_table_number=lambda *, well_row: (
            None if vfp_number[well_row] == UNSET_INT else int(vfp_number[well_row])
        ),
    )
    return types.SimpleNamespace(controls=controls), VFPTables.from_deck(producer_table(tmp_path))


def flowing_fluid(*, zero_flow_density: Number = 50.0) -> FlowingFluid:
    from bores.wells.resolution.tubing import FlowingFluid

    return FlowingFluid(
        oil_densities=np.array([50.0, 50.0]),
        water_densities=np.array([62.4, 62.4]),
        gas_densities=np.array([5.0, 5.0]),
        zero_flow_density=zero_flow_density,
    )


def connection_rates(
    *,
    oil: tuple[Number, Number, Number] | tuple[Number, Number],
    water: tuple[Number, Number, Number] | tuple[Number, Number] = (0.0, 0.0),
    gas: tuple[Number, Number, Number] | tuple[Number, Number] = (0.0, 0.0),
) -> ConnectionRates:
    from bores.wells.workspace import ConnectionRates

    return ConnectionRates(oil=np.array(oil), water=np.array(water), gas=np.array(gas))


def resolve_producer(
    *,
    limits: list[RateLimit] | None = None,
    vfp_tables: VFPTables | WellBoreModel = None,
    vfp_number: int | None = None,
    mode: ConnectionPressureMode | None = None,
    target_rate: Number | None = None,
) -> tuple[WellsWorkspace, list[ConnectionSample]] | None:
    """Resolves a three-connection producer on a real compiled system, and returns the workspace."""
    import attrs

    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.types import Orientation, PhaseValues
    from bores.wells.compile import compile_well_system
    from bores.wells.factories import make_producer, make_well_controls, make_wells
    from bores.wells.resolution.engine import resolve_well_control
    from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
    from bores.wells.state import ConnectionSample
    from bores.wells.workspace import build_wells_workspace

    grid = make_cartesian_grid(nx=1, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
    well, control = make_producer(
        "P1",
        surface_location=(25.0, 25.0),
        perforation_depths=(0.0, 150.0),
        target_bhp=None if target_rate else 1000.0,
        target_rate=target_rate,
        reference_depth=75.0,
        limits=limits,
    )
    if vfp_number is not None:
        control = attrs.evolve(control, vfp_table=vfp_number)
    compiled = compile_well_system(
        make_wells(well),
        make_well_controls(P1=control),
        grid,
        permeabilities={orientation: np.full(3, 100.0) for orientation in Orientation},
    )
    samples = [
        ConnectionSample(
            cell_index=i,
            pressure=3000.0 + 10.0 * i,
            temperature=200.0,
            saturations=PhaseValues(0.6, 0.3, 0.1),
            mobilities=PhaseValues(2.0, 1.0, 5.0),
            densities=PhaseValues(50.0 + i, 62.4, 5.0),
            viscosities=PhaseValues(1.0, 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.2, 1.0, 0.01),
        )
        for i in range(3)
    ]
    workspace = build_wells_workspace(n_wells=1, n_connections=3)
    resolve_well_control(
        compiled_system=compiled,
        well_row=0,
        tubing_performance=vfp_tables,
        connection_fluids=compile_connection_fluids(connection_samples=samples),
        workspace=workspace,
        spec=WellControlSpec(connection_pressure_mode=mode or ConnectionPressureMode.UNIFORM_BHP),
    )
    return workspace, samples


def hydrostatic_samples(
    oil_densities: tuple[Number, Number, Number, Number]
    | tuple[Number, Number, Number]
    | tuple[Number, Number] = (40.0, 50.0, 60.0),
    mobility: Number = 1.0,
) -> list[ConnectionSample]:
    from bores.types import PhaseValues
    from bores.wells.state import ConnectionSample

    return [
        ConnectionSample(
            cell_index=i,
            pressure=3000.0,
            temperature=200.0,
            saturations=PhaseValues(0.5, 0.3, 0.2),
            mobilities=PhaseValues(mobility, mobility, mobility),
            densities=PhaseValues(oil_density, 60.0, 10.0),
            viscosities=PhaseValues(1.0, 1.0, 1.0),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.0, 1.0, 1.0),
        )
        for i, oil_density in enumerate(oil_densities)
    ]


def walk(
    *,
    reference_depth: Number,
    depths: list[Number],
    oil: list[Number] | list[int],
    measured_depths: list[Number] | None = None,
    reference_measured_depth: Number | None = None,
    dtype: type[np.floating] = np.float64,
) -> list[SimpleNamespace]:
    from bores.types import PhaseValues
    from bores.wells.hydraulics.base import plan_connection_walk

    depth_array = np.array(depths, dtype=dtype)
    oil_array = np.array(oil, dtype=dtype)
    zeros = np.zeros_like(oil_array)
    planned = plan_connection_walk(
        reference_depth,
        reference_depth if reference_measured_depth is None else reference_measured_depth,
        depth_array,
        depth_array if measured_depths is None else np.array(measured_depths, dtype=dtype),
        oil_array,
        zeros,
        zeros,
    )
    return [
        types.SimpleNamespace(
            connection_index=int(planned.connection_indices[k]),
            previous_index=None
            if planned.previous_indices[k] < 0
            else int(planned.previous_indices[k]),
            vertical_distance=planned.vertical_distances[k],
            segment_length=planned.segment_lengths[k],
            geometric_sign=planned.geometric_signs[k],
            carried_rates=PhaseValues(
                oil=planned.carried_oil_rates[k],
                water=planned.carried_water_rates[k],
                gas=planned.carried_gas_rates[k],
            ),
        )
        for k in range(len(planned.connection_indices))
    ]


def correlation_pressures(
    *,
    is_injector: bool,
    depths: tuple[Number, Number, Number] | tuple[Number, Number] = (100.0, 200.0),
    reference_depth: Number = 150.0,
    measured_depths: tuple[Number, Number, Number] | None = None,
    reference_measured_depth: Number | None = None,
    inclinations: list[Number] | None = None,
    **kwargs: Number,
) -> FloatArray[OneDimension]:
    from bores.wells.hydraulics.homogeneous import (
        compute_perforation_pressures,
        homogeneous_wellbore,
    )

    model = homogeneous_wellbore(tubing_inner_diameter=0.25).options
    count = len(depths)
    return compute_perforation_pressures(
        model=model,
        reference_depth=reference_depth,
        reference_measured_depth=(
            reference_depth if reference_measured_depth is None else reference_measured_depth
        ),
        reference_pressure=1000.0,
        connection_oil_rates=np.full(count, 100.0),
        connection_water_rates=np.zeros(count),
        connection_gas_rates=np.zeros(count),
        representative_depths=np.array(depths),
        representative_measured_depths=np.array(
            depths if measured_depths is None else measured_depths
        ),
        inclinations_from_vertical=np.zeros(count)
        if inclinations is None
        else np.array(inclinations),
        connection_fluids=compile_connection_fluids(
            connection_samples=hydrostatic_samples()[:count], dtype=np.float64
        ),
        is_injector=is_injector,
        **kwargs,
    )


WELLBORE_FACTORIES = [
    ("homogeneous", "homogeneous_wellbore"),
    ("beggs_and_brill", "beggs_and_brill_wellbore"),
    ("hagedorn_brown", "hagedorn_brown_wellbore"),
    ("gray", "gray_wellbore"),
    ("woldesemayat_ghajar", "woldesemayat_ghajar_wellbore"),
]


def trajectory(*points: tuple[Number, Number]) -> WellTrajectory:
    from bores.wells.trajectory import TrajectoryStation, WellTrajectory

    return WellTrajectory(
        stations=[TrajectoryStation(measured_depth=md, x=0.0, y=0.0, z=z) for md, z in points]
    )


def resolve_horizontal_producer(
    *, bhp: Number, mobility: Number = 1e-4, max_fixed_point_iterations: int | None = None
) -> tuple[CompiledWellSystem, WellsWorkspace] | None:
    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.types import Orientation
    from bores.wells.base import Perforation
    from bores.wells.compile import compile_well_system
    from bores.wells.factories import make_producer, make_well_controls, make_wells
    from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
    from bores.wells.resolution.engine import resolve_well_control
    from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
    from bores.wells.workspace import build_wells_workspace

    grid = make_cartesian_grid(nx=5, ny=1, nz=1, dx=100.0, dy=100.0, dz=20.0)
    well_path = trajectory((0.0, 0.0), (10.0, 10.0), (460.0, 10.0))
    well_path = type(well_path)(
        stations=[
            type(station)(
                measured_depth=station.measured_depth,
                x=50.0 + max(station.measured_depth - 10.0, 0.0),
                y=50.0,
                z=station.z,
            )
            for station in well_path.stations
        ]
    )
    well, control = make_producer(
        "H1",
        surface_location=(50.0, 50.0),
        trajectory=well_path,
        perforations=[Perforation(top_md=60.0, bottom_md=450.0)],
        target_bhp=bhp,
        reference_depth=10.0,
    )
    compiled = compile_well_system(
        make_wells(well),
        make_well_controls(H1=control),
        grid,
        permeabilities={orientation: np.full(5, 100.0) for orientation in Orientation},
    )
    count = len(compiled.perforations.well_indices)
    workspace = build_wells_workspace(n_wells=1, n_connections=count)
    resolve_well_control(
        compiled_system=compiled,
        well_row=0,
        tubing_performance=homogeneous_wellbore(tubing_inner_diameter=0.25),
        connection_fluids=compile_connection_fluids(
            connection_samples=hydrostatic_samples(
                oil_densities=(50.0,) * count, mobility=mobility
            )
        ),
        workspace=workspace,
        spec=WellControlSpec(
            connection_pressure_mode=ConnectionPressureMode.HYDRAULIC,
            **(
                {}
                if max_fixed_point_iterations is None
                else {"max_fixed_point_iterations": max_fixed_point_iterations}
            ),
        ),
    )
    return compiled, workspace


def scenario(
    *,
    unit_system: UnitSystem,
    geometry: str,
    reference_kind: str,
    rate_kind: str,
    dtype: type[np.floating],
) -> SimpleNamespace:
    """Per-connection inputs for one well in `unit_system`, consistent in its units."""
    import math

    from bores.types import PhaseValues
    from bores.wells.hydraulics.base import compile_connection_fluids
    from bores.wells.state import ConnectionSample

    count = 6
    rng = np.random.RandomState(7)
    if geometry == "vertical":
        depth = np.linspace(100.0, 600.0, count)
        measured, inclination = depth.copy(), np.zeros(count)
    elif geometry == "horizontal":
        depth = np.full(count, 500.0)
        measured, inclination = np.linspace(900.0, 1900.0, count), np.full(count, math.pi / 2)
    else:
        depth = np.array([300.0, 250.0, 320.0, 310.0, 280.0, 340.0])
        measured = np.array([1000.0, 1100.0, 1230.0, 1330.0, 1450.0, 1580.0])
        inclination = np.full(count, 1.3)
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
        inclinations=inclination.astype(dtype),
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


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with with_precision(np.float64):
        yield


def make_well(*, kind: str, bhp: Number) -> Well:
    return Well(
        kind=kind,
        n=3,
        bhp=bhp,
        mode=ConnectionPressureMode.HYDRAULIC,
        tubing=beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
        surface_sample=SURFACE,
    )


def make_thp_well(*, kind: str, target_thp: Number) -> Well:
    well = make_well(kind=kind, bhp=1000.0)
    tag = ProducerControlModeTag.THP if kind == "producer" else InjectorControlModeTag.THP
    well.system.controls.control_modes[0] = tag
    well.system.controls.target_thps[0] = target_thp
    return well


REACHABLE_BHPS = {
    "producer": (900.0, 1500.0, 2200.0, 2800.0),
    "injector": (3300.0, 4000.0, 5000.0, 6000.0),
}
"""Bottom-hole pressures each kind of well can reach: below the reservoir for a producer, above it for an injector."""


class TestTubingFromControls:
    """Tubing is resolved from the compiled controls."""

    def test_tubing_is_resolved_from_the_compiled_controls_at_solve_time(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.compile import UNSET_INT
        from bores.wells.resolution.tubing import resolve_well_tubing

        system, tables = tubing_stand_ins(tmp_path, vfp_number=[3, UNSET_INT])
        with_table = resolve_well_tubing(
            tubing_performance=tables, compiled_system=system, well_row=0
        )
        assert with_table.vfp_table is tables.producers[3] and with_table.can_evaluate_thp
        without = resolve_well_tubing(
            tubing_performance=tables, compiled_system=system, well_row=1
        )
        assert without.vfp_table is None and not without.can_evaluate_thp
        assert without.artificial_lift_quantity == pytest.approx(25.0)
        none = resolve_well_tubing(tubing_performance=None, compiled_system=system, well_row=0)
        assert not none.can_evaluate_thp

    def test_missing_table_number_in_the_collection_is_reported(self, tmp_path: Path) -> None:
        from bores.wells.resolution.tubing import resolve_well_tubing

        system, tables = tubing_stand_ins(tmp_path, vfp_number=[9, 9])
        with pytest.raises(ValidationError, match="No producer VFP table numbered 9"):
            resolve_well_tubing(tubing_performance=tables, compiled_system=system, well_row=0)


class TestDatumShiftAndFlowingFluid:
    """Datum shift, flowing density and THP through the datum."""

    def test_datum_shift_is_the_weight_of_the_flowing_column(self, tmp_path: Path) -> None:
        from bores.wells.resolution.tubing import compute_datum_pressure_shift

        table = VFPTable.from_deck(producer_table(tmp_path), table_number=3)  # datum 2000 ft
        rates = connection_rates(oil=(60.0, 40.0))
        shift = compute_datum_pressure_shift(
            table=table,
            reference_depth=1900.0,
            flowing_fluid=flowing_fluid(),
            connection_rates=rates,
        )
        assert shift == pytest.approx(50.0 * 100.0 / 144.0)  # psi: density 50 lb/ft3 over 100 ft
        shallower = compute_datum_pressure_shift(
            table=table,
            reference_depth=2100.0,
            flowing_fluid=flowing_fluid(),
            connection_rates=rates,
        )
        assert shallower == pytest.approx(-50.0 * 100.0 / 144.0)
        same = compute_datum_pressure_shift(
            table=table, reference_depth=2000.0, flowing_fluid=None, connection_rates=None
        )
        assert same == pytest.approx(0.0)

    def test_flowing_density_is_mass_rate_over_volume_rate_across_connections(self) -> None:
        from bores.wells.resolution.tubing import FlowingFluid, compute_flowing_density

        fluid = FlowingFluid(
            oil_densities=np.array([40.0, 60.0]),
            water_densities=np.array([62.4, 62.4]),
            gas_densities=np.array([4.0, 6.0]),
            zero_flow_density=55.0,
        )
        rates = connection_rates(oil=(10.0, 30.0), water=(0.0, -20.0), gas=(20.0, 20.0))
        expected = (10 * 40.0 + 30 * 60.0 + 20 * 62.4 + 20 * 4.0 + 20 * 6.0) / 100.0
        assert compute_flowing_density(
            flowing_fluid=fluid, connection_rates=rates
        ) == pytest.approx(expected)
        idle = connection_rates(oil=(0.0, 0.0))
        assert compute_flowing_density(
            flowing_fluid=fluid, connection_rates=idle
        ) == pytest.approx(55.0)

    def test_thp_is_found_through_a_datum_shift(self, tmp_path: Path) -> None:
        from bores.types import PhaseValues
        from bores.wells.resolution.tubing import (
            WellTubing,
            compute_datum_pressure_shift,
            compute_tubing_head_pressure,
        )

        table = VFPTable.from_deck(producer_table(tmp_path), table_number=3)
        rates = PhaseValues(oil=100.0, water=0.0, gas=10_000.0)
        rates_by_connection = connection_rates(oil=(60.0, 40.0), gas=(6000.0, 4000.0))
        tubing = WellTubing(None, table, 0.0, flowing_fluid())
        datum_bhp = float(
            table.query(
                flow_rate=100.0,
                thp=30.0,
                water_fraction=0.0,
                gas_fraction=100.0,
                artificial_lift_quantity=0.0,
            )
        )
        shift = compute_datum_pressure_shift(
            table=table,
            reference_depth=1900.0,
            flowing_fluid=flowing_fluid(),
            connection_rates=rates_by_connection,
        )
        kwargs = {
            "tubing": tubing,
            "reference_depth": 1900.0,
            "reference_pressure": datum_bhp - shift,
            "rates": rates,
            "surface_rates": rates,
            "surface_sample": None,
            "is_injector": False,
        }
        thp = compute_tubing_head_pressure(**kwargs, connection_rates=rates_by_connection)
        assert thp == pytest.approx(30.0)
        with pytest.raises(ValidationError, match="datum depth"):
            compute_tubing_head_pressure(**kwargs)

    def test_attached_flowing_fluid_records_densities_and_a_zero_flow_density(self) -> None:
        from bores.types import PhaseValues
        from bores.wells.resolution.tubing import WellTubing, attach_flowing_fluid

        samples = [
            sample._replace(mobilities=PhaseValues(1.0, 0.0, 2.0))
            for sample in hydrostatic_samples(oil_densities=(40.0, 60.0))
        ]
        workspace = types.SimpleNamespace(
            well_indices=np.array([1.0, 3.0]),
            connection_fluids=compile_connection_fluids(
                connection_samples=samples, dtype=np.float64
            ),
        )
        table = lookup_table(
            flow_type=VFPFlowType.LIQUID,
            water_type=VFPWaterFractionType.WATER_CUT,
            gas_type=VFPGasFractionType.GAS_OIL_RATIO,
        )
        tubing = attach_flowing_fluid(
            tubing=WellTubing(None, table, 0.0),
            workspace=workspace,
            relevant_phases=PhaseValues(oil=1.0, water=1.0, gas=1.0),
        )
        fluid = tubing.flowing_fluid
        assert fluid.oil_densities.tolist() == [40.0, 60.0]
        # Deliverability is oil 4 : gas 8, so the idle column is 1/3 oil (mean 55) and 2/3 gas (10).
        assert fluid.zero_flow_density == pytest.approx(55.0 / 3 + 2 * 10.0 / 3)
        untouched = attach_flowing_fluid(
            tubing=WellTubing(None, None, 0.0),
            workspace=workspace,
            relevant_phases=PhaseValues(oil=1.0, water=1.0, gas=1.0),
        )
        assert untouched.flowing_fluid is None


class TestResolvedThpWithDatum:
    """Resolved THP with a VFP table accounts for the datum depth."""

    def test_resolved_thp_with_a_vfp_table_accounts_for_the_datum_depth(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.workspace import ConnectionRates

        tables = VFPTables.from_deck(producer_table(tmp_path))
        from bores.wells.controls import RateLimit, RateQuantity

        # The rate limit is never violated; it is there to prove the THP uses the nominal rates.
        workspace, samples = resolve_producer(
            vfp_tables=tables,
            vfp_number=3,
            limits=[RateLimit(quantity=RateQuantity.OIL, max_value=1e12)],
        )
        table = tables.table(3, well_type=WellType.PRODUCER)
        rates = ConnectionRates(
            oil=workspace.connection_oil_rates,
            water=workspace.connection_water_rates,
            gas=workspace.connection_gas_rates,
        )
        densities = {
            "oil": np.array([s.densities.oil for s in samples]),
            "water": np.array([s.densities.water for s in samples]),
            "gas": np.array([s.densities.gas for s in samples]),
        }
        mass = sum(float(np.dot(getattr(rates, p), densities[p])) for p in densities)
        volume = sum(float(getattr(rates, p).sum()) for p in densities)
        datum_bhp = workspace.bhps[0] + (mass / volume) * (table.datum_depth - 75.0) / 144.0
        lookup = table.get_lookup_variables(
            oil_rate=workspace.surface_oil_rates[0],
            water_rate=workspace.surface_water_rates[0],
            gas_rate=workspace.surface_gas_rates[0],
        )
        expected = table.get_thp(
            flow_rate=lookup.flow_rate,
            bhp=datum_bhp,
            water_fraction=lookup.water_fraction,
            gas_fraction=lookup.gas_fraction,
            artificial_lift_quantity=0.0,
        )
        assert workspace.thps[0] == pytest.approx(expected)


class TestVfpWellConnectionPressureMode:
    """A VFP well and its connection pressure mode."""

    def test_a_vfp_well_needs_a_connection_pressure_mode_that_does_not_need_hydraulics(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.resolution.spec import ConnectionPressureMode

        tables = VFPTables.from_deck(producer_table(tmp_path))
        with pytest.raises(ValidationError, match="HYDROSTATIC"):
            resolve_producer(
                vfp_tables=tables, vfp_number=3, mode=ConnectionPressureMode.HYDRAULIC
            )

    def test_a_vfp_well_resolves_with_hydrostatic_connection_pressures(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.hydraulics.hydrostatic import compute_perforation_pressures
        from bores.wells.resolution.spec import ConnectionPressureMode

        tables = VFPTables.from_deck(producer_table(tmp_path))
        workspace, samples = resolve_producer(
            vfp_tables=tables, vfp_number=3, mode=ConnectionPressureMode.HYDROSTATIC
        )
        uniform, _ = resolve_producer(
            vfp_tables=tables, vfp_number=3, mode=ConnectionPressureMode.UNIFORM_BHP
        )
        assert workspace.bhps[0] == pytest.approx(
            1000.0
        )  # BHP control, held at the reference depth
        assert np.allclose(uniform.connection_pressures, 1000.0)

        # Connections are at 25, 75 and 125 ft, with the reference depth at 75 ft.
        expected = compute_perforation_pressures(
            reference_depth=75.0,
            reference_pressure=1000.0,
            representative_depths=np.array([25.0, 75.0, 125.0]),
            connection_oil_rates=workspace.connection_oil_rates,
            connection_water_rates=workspace.connection_water_rates,
            connection_gas_rates=workspace.connection_gas_rates,
            connection_fluids=compile_connection_fluids(connection_samples=samples),
            unit_system=UnitSystem.FIELD,
        )
        assert workspace.connection_pressures == pytest.approx(expected, rel=1e-4)
        assert workspace.connection_pressures[0] < 1000.0 < workspace.connection_pressures[2]
        # The profile feeds back into the rates: a flat profile at the same BHP gives different ones.
        assert not np.allclose(workspace.connection_gas_rates, uniform.connection_gas_rates)


class TestWellboreWalk:
    """The wellbore walk: segments, depths, friction and precision."""

    def test_walk_segments_carry_every_connection_beneath_them(self) -> None:
        # Connections at 50, 100, 200 and 400 ft with rates 1, 2, 4, 8 and the reference at 150 ft.
        steps = {
            step.connection_index: step
            for step in walk(
                reference_depth=150.0, depths=[50.0, 100.0, 200.0, 400.0], oil=[1, 2, 4, 8]
            )
        }
        # Downward: the 200 ft connection's segment carries it and the 400 ft one; then only 400 ft.
        assert steps[2].carried_rates.oil == pytest.approx(4 + 8)
        assert steps[3].carried_rates.oil == pytest.approx(8)
        assert steps[2].previous_index is None and steps[3].previous_index == 2
        assert steps[2].geometric_sign == pytest.approx(1.0)
        # Upward: from the reference to 100 ft the flow is everything at or below the reference;
        # past the 100 ft connection it has gained that connection's rate.
        assert steps[1].carried_rates.oil == pytest.approx(4 + 8)
        assert steps[0].carried_rates.oil == pytest.approx(2 + 4 + 8)
        assert steps[1].previous_index is None and steps[0].previous_index == 1
        assert steps[0].geometric_sign == pytest.approx(-1.0)
        assert steps[0].vertical_distance == pytest.approx(50.0)

    def test_walk_with_every_connection_above_the_reference_carries_nothing_into_the_first_segment(
        self,
    ) -> None:
        steps = walk(reference_depth=500.0, depths=[100.0, 200.0], oil=[3, 5])
        first, second = steps  # nearest the reference first: 200 ft, then 100 ft
        assert first.connection_index == 1 and first.carried_rates.oil == pytest.approx(0.0)
        assert second.carried_rates.oil == pytest.approx(5.0)

    def test_segment_length_is_the_distance_along_the_wellbore(self) -> None:
        # A 60 degree section: 100 ft of vertical distance is 200 ft along the hole.
        steps = walk(
            reference_depth=100.0,
            depths=[100.0, 200.0],
            measured_depths=[1000.0, 1200.0],
            oil=[1, 1],
        )
        assert steps[1].vertical_distance == pytest.approx(100.0)
        assert steps[1].segment_length == pytest.approx(200.0)

    def test_a_horizontal_segment_has_length_but_no_vertical_extent(self) -> None:
        steps = walk(
            reference_depth=5000.0,
            depths=[5000.0, 5000.0, 5000.0],
            measured_depths=[8000.0, 8400.0, 8900.0],
            reference_measured_depth=7800.0,
            oil=[1, 1, 1],
        )
        by_connection = {step.connection_index: step for step in steps}
        assert all(step.vertical_distance == pytest.approx(0.0) for step in steps)
        assert by_connection[0].segment_length == pytest.approx(200.0)  # reference to the heel
        assert by_connection[1].segment_length == pytest.approx(400.0)
        assert by_connection[2].segment_length == pytest.approx(500.0)

    def test_an_undulating_lateral_is_walked_in_measured_depth_not_in_depth(self) -> None:
        # The depths go 8000, 8003, 7999, 8002 ft along the hole, so by depth the order would
        # be 0, 3, 1, 2 and the lengths 300, 200 and 200 ft instead of 100 ft each.
        steps = walk(
            reference_depth=8000.0,
            depths=[8000.0, 8003.0, 7999.0, 8002.0],
            measured_depths=[10000.0, 10100.0, 10200.0, 10300.0],
            reference_measured_depth=10000.0,
            oil=[1, 2, 4, 8],
        )
        assert [step.connection_index for step in steps] == [0, 1, 2, 3]
        assert [float(step.segment_length) for step in steps] == pytest.approx([
            0.0,
            100.0,
            100.0,
            100.0,
        ])
        assert [float(step.vertical_distance) for step in steps] == pytest.approx([
            0.0,
            3.0,
            4.0,
            3.0,
        ])

    def test_the_head_of_a_segment_follows_whether_it_ends_deeper_or_shallower(self) -> None:
        steps = walk(
            reference_depth=8000.0,
            depths=[8000.0, 8003.0, 7999.0, 8002.0],
            measured_depths=[10000.0, 10100.0, 10200.0, 10300.0],
            reference_measured_depth=10000.0,
            oil=[1, 1, 1, 1],
        )
        assert [float(step.geometric_sign) for step in steps] == [1.0, 1.0, -1.0, 1.0]

    def test_an_undulating_lateral_carries_the_rate_of_everything_beyond_each_segment(
        self,
    ) -> None:
        steps = walk(
            reference_depth=8000.0,
            depths=[8000.0, 8003.0, 7999.0, 8002.0],
            measured_depths=[10000.0, 10100.0, 10200.0, 10300.0],
            reference_measured_depth=10000.0,
            oil=[1, 2, 4, 8],
        )
        assert [float(step.carried_rates.oil) for step in steps] == pytest.approx([
            15.0,
            14.0,
            12.0,
            8.0,
        ])

    def test_a_lateral_that_rises_to_its_toe_is_walked_toe_ward_from_the_heel(self) -> None:
        # The toe is 20 ft shallower than the heel, so the head falls along the walk.
        steps = walk(
            reference_depth=8000.0,
            depths=[8000.0, 7995.0, 7990.0, 7980.0],
            measured_depths=[10000.0, 10200.0, 10400.0, 10600.0],
            reference_measured_depth=10000.0,
            oil=[1, 1, 1, 1],
        )
        assert [step.connection_index for step in steps] == [0, 1, 2, 3]
        assert all(float(step.geometric_sign) <= 0.0 for step in steps[1:])

    def test_a_segment_is_never_shorter_than_its_vertical_extent(self) -> None:
        steps = walk(
            reference_depth=100.0,
            depths=[100.0, 200.0],
            measured_depths=[1000.0, 1050.0],
            oil=[1, 1],
        )
        assert steps[1].segment_length == pytest.approx(100.0)

    def test_hydrostatic_head_of_an_inclined_segment_is_its_vertical_extent(self) -> None:
        from bores.wells.hydraulics.homogeneous import compute_segment_drop, homogeneous_wellbore

        model = homogeneous_wellbore(tubing_inner_diameter=0.25).options

        def hydrostatic(*, length: Number, inclination: Number) -> Number:
            return compute_segment_drop(
                model=model,
                length=length,
                inclination_from_vertical=inclination,
                mixture_density=50.0,
                mixture_viscosity=1.0,
                mixture_velocity=1.0,
                superficial_gas_velocity=0.0,
                local_pressure=float("nan"),
            ).hydrostatic

        import math

        vertical = hydrostatic(length=100.0, inclination=0.0)
        inclined = hydrostatic(length=200.0, inclination=math.radians(60.0))  # 100 ft vertical
        assert inclined == pytest.approx(vertical)

    def test_friction_opposes_the_flow_on_both_sides_of_the_reference_depth(self) -> None:
        producer = correlation_pressures(is_injector=False)
        injector = correlation_pressures(is_injector=True)
        # Same carried rates and densities, so both have the same head; friction is what differs,
        # and it adds against the flow and subtracts along it. Connection 0 is above the reference
        # depth and connection 1 below it.
        friction_below = (producer[1] - injector[1]) / 2.0
        friction_above = (injector[0] - producer[0]) / 2.0
        assert friction_below > 0.0
        assert friction_above > 0.0

    def test_correlation_pressure_rises_with_depth_when_the_reference_is_the_shallowest_depth(
        self,
    ) -> None:
        # There is no upward branch, so the downward walk is the whole well.
        for is_injector in (False, True):
            pressures = correlation_pressures(
                is_injector=is_injector, depths=(100.0, 200.0, 300.0), reference_depth=100.0
            )
            assert pressures[0] == pytest.approx(1000.0)
            assert np.all(np.diff(pressures) > 0.0)

    def test_hydrostatic_pressures_keep_the_dtype_they_are_given(self) -> None:
        from bores.wells.hydraulics.hydrostatic import compute_perforation_pressures

        kwargs = dict(
            reference_depth=100.0, reference_pressure=1000.0, unit_system=UnitSystem.FIELD
        )
        depths = np.array([100.0, 200.0, 400.0], dtype=np.float32)
        rates = connection_rates(oil=(10.0, 20.0, 30.0), water=(0.0,) * 3, gas=(0.0,) * 3)
        single = compute_perforation_pressures(
            representative_depths=depths,
            connection_oil_rates=rates.oil.astype(np.float32),
            connection_water_rates=rates.water.astype(np.float32),
            connection_gas_rates=rates.gas.astype(np.float32),
            connection_fluids=compile_connection_fluids(
                connection_samples=hydrostatic_samples(), dtype=np.float32
            ),
            dtype=np.float32,
            **kwargs,
        )
        double = compute_perforation_pressures(
            representative_depths=depths.astype(np.float64),
            connection_oil_rates=rates.oil,
            connection_water_rates=rates.water,
            connection_gas_rates=rates.gas,
            connection_fluids=compile_connection_fluids(
                connection_samples=hydrostatic_samples(), dtype=np.float64
            ),
            dtype=np.float64,
            **kwargs,
        )
        assert single.dtype == np.float32 and double.dtype == np.float64
        assert single == pytest.approx(double, rel=1e-5)


class TestRateTargetsAndGeometry:
    """Rate targets, reference depths, horizontal sections and relaxation."""

    def test_a_rate_target_is_met_when_the_pressure_profile_depends_on_every_phase(self) -> None:
        from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
        from bores.wells.resolution.spec import ConnectionPressureMode

        workspace, _ = resolve_producer(
            vfp_tables=homogeneous_wellbore(tubing_inner_diameter=0.25),
            target_rate=1000.0,
            mode=ConnectionPressureMode.HYDRAULIC,
        )
        assert workspace.surface_oil_rates[0] == pytest.approx(1000.0, rel=1e-3)
        # Water and gas flow too, so their rates are recorded at every connection.
        assert np.all(workspace.connection_water_rates > 0.0)
        assert np.all(workspace.connection_gas_rates > 0.0)

    def test_a_rate_target_is_met_with_hydrostatic_connection_pressures(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.resolution.spec import ConnectionPressureMode

        tables = VFPTables.from_deck(producer_table(tmp_path))
        workspace, _ = resolve_producer(
            vfp_tables=tables,
            vfp_number=3,
            target_rate=1000.0,
            mode=ConnectionPressureMode.HYDROSTATIC,
        )
        assert workspace.surface_oil_rates[0] == pytest.approx(1000.0, rel=1e-3)

    def test_a_horizontal_section_loses_pressure_to_friction_along_the_wellbore(self) -> None:
        import math

        # Three connections at one true vertical depth, spread along 1000 ft of horizontal hole, with
        # the reference at the heel: no head differences, only friction.
        kwargs = dict(
            depths=(5000.0, 5000.0, 5000.0),
            measured_depths=(8200.0, 8700.0, 9200.0),
            reference_depth=5000.0,
            reference_measured_depth=8000.0,
            inclinations=[math.pi / 2] * 3,
        )
        producer = correlation_pressures(is_injector=False, **kwargs)
        injector = correlation_pressures(is_injector=True, **kwargs)
        # Against the flow of a producer, pressure rises moving away from the heel; along the flow
        # of an injector it falls.
        assert np.all(np.diff(producer) > 0.0) and producer[0] > 1000.0
        assert np.all(np.diff(injector) < 0.0) and injector[0] < 1000.0
        # Friction scales with the length it acts over: doubling every distance along the hole
        # doubles it.
        doubled = dict(kwargs)
        doubled["measured_depths"] = (8400.0, 9400.0, 10400.0)
        doubled["reference_measured_depth"] = 8000.0
        longer = correlation_pressures(is_injector=False, **doubled)
        assert (longer[2] - 1000.0) == pytest.approx(2.0 * (producer[2] - 1000.0), rel=1e-3)

    def test_a_reference_depth_maps_to_the_shallowest_matching_measured_depth(self) -> None:
        # Straight down to 5000 ft, then 1000 ft horizontally.
        well_path = trajectory((0.0, 0.0), (5000.0, 5000.0), (6000.0, 5000.0))
        assert well_path.get_measured_depth_at(2500.0) == pytest.approx(2500.0)
        assert well_path.get_measured_depth_at(5000.0) == pytest.approx(5000.0)  # the heel

    def test_a_reference_depth_follows_an_inclined_section(self) -> None:
        well_path = trajectory((0.0, 0.0), (1000.0, 1000.0), (2000.0, 1500.0))
        assert well_path.get_measured_depth_at(1250.0) == pytest.approx(1500.0)

    def test_a_reference_depth_the_path_never_reaches_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="never reaches"):
            trajectory((0.0, 0.0), (1000.0, 1000.0)).get_measured_depth_at(2000.0)

    def test_a_horizontal_well_records_measured_depths_and_a_reference_at_its_heel(self) -> None:
        compiled, _ = resolve_horizontal_producer(bhp=1000.0)
        perforations = compiled.perforations
        assert np.all(np.diff(perforations.representative_measured_depths) > 0.0)
        assert np.allclose(perforations.representative_depths, 10.0)
        assert compiled.reference_measured_depths[0] == pytest.approx(10.0)

    def test_a_horizontal_well_has_friction_pressure_loss_along_its_length(self) -> None:
        _, workspace = resolve_horizontal_producer(bhp=1000.0)
        pressures = workspace.connection_pressures
        # One true vertical depth, so there is no head: the whole difference is friction, and a
        # producer's pressure rises moving away from the heel against its flow.
        assert pressures[0] > 1000.0
        assert np.all(np.diff(pressures) > 0.0)

    def test_a_well_whose_rates_swing_between_two_states_is_relaxed_to_one(self) -> None:
        # A mobility of 1 gives millions of rb/d; friction at that rate takes the connection
        # pressures past reservoir pressure, so without relaxation the drawdown and the rate flip
        # between two states and never settle. Taking part of each new pressure settles them.
        _, workspace = resolve_horizontal_producer(bhp=1000.0, mobility=1.0)
        assert np.all(np.isfinite(workspace.connection_pressures))
        assert np.all(np.isfinite(workspace.connection_oil_rates))
        assert np.all(np.diff(workspace.connection_pressures) > 0.0)

    def test_the_iteration_limit_is_enforced(self) -> None:
        from bores.errors import WellConvergenceError

        with pytest.raises(WellConvergenceError, match="did not converge in 1 iterations"):
            resolve_horizontal_producer(bhp=1000.0, max_fixed_point_iterations=1)
        resolve_horizontal_producer(bhp=1000.0, max_fixed_point_iterations=20)

    def test_a_connection_with_nothing_beneath_it_carries_exactly_zero(self) -> None:
        # 0.1 + 0.2 + 0.3 - 0.1 - 0.2 - 0.3 is not exactly zero in floating point, so a total that is
        # subtracted from as the walk goes would leave a spurious rate on the deepest idle connection.
        steps = walk(
            reference_depth=0.0, depths=[10.0, 20.0, 30.0, 40.0], oil=[0.1, 0.2, 0.3, 0.0]
        )
        deepest = next(step for step in steps if step.connection_index == 3)
        assert deepest.carried_rates.oil == pytest.approx(0.0, abs=0.0)
        assert tuple(deepest.carried_rates) == (0.0, 0.0, 0.0)

    def test_a_reference_depth_in_another_precision_still_matches_a_connection_at_that_depth(
        self,
    ) -> None:
        # float32(152.4) is a little less than the float64 152.4. The reference is taken in the depth
        # arrays' data type, so the connection is at the reference depth, not above it.
        steps = walk(
            reference_depth=152.4,
            depths=[152.4, 152.4, 152.4],
            oil=[1, 1, 1],
            measured_depths=[274.32, 335.28, 396.24],
            reference_measured_depth=274.32,
            dtype=np.float32,
        )
        assert all(step.geometric_sign == pytest.approx(1.0) for step in steps)
        first = next(step for step in steps if step.connection_index == 0)
        assert first.vertical_distance == pytest.approx(0.0)
        assert first.segment_length == pytest.approx(0.0)

    @pytest.mark.parametrize("module, factory", KERNELS)
    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    @pytest.mark.parametrize("geometry", ["vertical", "horizontal", "undulating"])
    @pytest.mark.parametrize("rate_kind", ["zero", "flowing"])
    @pytest.mark.parametrize("is_injector", [False, True])
    def test_the_compiled_walk_matches_the_same_code_run_as_python(
        self,
        module: str,
        factory: str,
        unit_system: UnitSystem,
        geometry: str,
        rate_kind: str,
        is_injector: bool,
    ) -> None:
        import importlib

        from bores.wells.hydraulics.base import get_hydrostatic_divisor, make_single_bore_tree

        case = scenario(
            unit_system=unit_system,
            geometry=geometry,
            reference_kind="middle",
            rate_kind=rate_kind,
            dtype=np.float64,
        )
        target = importlib.import_module(f"bores.wells.hydraulics.{module}")
        model = getattr(target, factory)(
            tubing_inner_diameter=case.diameter, unit_system=unit_system
        ).options
        arguments = (
            model,
            case.reference_depth,
            case.reference_measured_depth,
            case.reference_pressure,
            case.oil,
            case.water,
            case.gas,
            case.depths,
            case.measured_depths,
            case.inclinations,
            case.fluids,
            is_injector,
            get_hydrostatic_divisor(unit_system),
            make_single_bore_tree(),
        )
        compiled, interpreted = np.zeros(6), np.zeros(6)
        target.walk_perforation_pressures(*arguments, compiled)
        target.walk_perforation_pressures.py_func(*arguments, interpreted)
        assert compiled == pytest.approx(interpreted, rel=1e-10)

    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_a_static_column_follows_the_unit_systems_own_constants(
        self, unit_system: UnitSystem
    ) -> None:
        from bores.wells.hydraulics.base import (
            compute_hydrostatic_pressure,
            compute_static_mixture_density,
            get_gravitational_acceleration,
        )
        from bores.wells.hydraulics.homogeneous import (
            compute_perforation_pressures,
            homogeneous_wellbore,
        )

        case = scenario(
            unit_system=unit_system,
            geometry="vertical",
            reference_kind="top",
            rate_kind="zero",
            dtype=np.float64,
        )
        model = homogeneous_wellbore(tubing_inner_diameter=case.diameter, unit_system=unit_system)
        pressures = compute_perforation_pressures(
            model.options,
            case.reference_depth,
            case.reference_measured_depth,
            case.reference_pressure,
            case.oil,
            case.water,
            case.gas,
            case.depths,
            case.measured_depths,
            case.inclinations,
            case.fluids,
            False,
        )
        expected = case.reference_pressure
        previous_depth = case.reference_depth
        for i in range(1, 6):
            sample = case.samples[i]
            expected += compute_hydrostatic_pressure(
                density=compute_static_mixture_density(
                    saturations=sample.saturations, densities=sample.densities
                ),
                gravitational_acceleration=get_gravitational_acceleration(unit_system),
                length=case.depths[i] - case.depths[i - 1]
                if i > 1
                else case.depths[i] - previous_depth,
                unit_system=unit_system,
            )
            assert pressures[i] == pytest.approx(expected, rel=1e-9)

    @pytest.mark.parametrize("module, factory", KERNELS)
    def test_the_walk_keeps_the_precision_it_is_given(self, module: str, factory: str) -> None:
        import importlib

        target = importlib.import_module(f"bores.wells.hydraulics.{module}")
        results = {}
        for dtype in (np.float32, np.float64):
            case = scenario(
                unit_system=UnitSystem.FIELD,
                geometry="vertical",
                reference_kind="middle",
                rate_kind="flowing",
                dtype=dtype,
            )
            model = getattr(target, factory)(tubing_inner_diameter=case.diameter).options
            results[dtype] = target.compute_perforation_pressures(
                model,
                dtype(case.reference_depth),
                dtype(case.reference_measured_depth),
                dtype(case.reference_pressure),
                case.oil,
                case.water,
                case.gas,
                case.depths,
                case.measured_depths,
                case.inclinations,
                case.fluids,
                False,
                dtype=dtype,
            )
        assert results[np.float32].dtype == np.float32
        assert results[np.float64].dtype == np.float64
        assert results[np.float32] == pytest.approx(results[np.float64], rel=1e-4)

    def test_per_connection_inputs_of_different_lengths_are_rejected(self) -> None:
        from bores.wells.hydraulics.homogeneous import (
            compute_perforation_pressures,
            homogeneous_wellbore,
        )

        case = scenario(
            unit_system=UnitSystem.FIELD,
            geometry="vertical",
            reference_kind="top",
            rate_kind="flowing",
            dtype=np.float64,
        )
        model = homogeneous_wellbore(tubing_inner_diameter=case.diameter).options
        with pytest.raises(ValueError, match="same length"):
            compute_perforation_pressures(
                model,
                case.reference_depth,
                case.reference_measured_depth,
                case.reference_pressure,
                case.oil[:-1],
                case.water,
                case.gas,
                case.depths,
                case.measured_depths,
                case.inclinations,
                case.fluids,
                False,
            )


class TestThpControlSolution:
    """THP control is solved through the tubing."""

    @pytest.mark.parametrize(
        ("kind", "bhp"), [(kind, bhp) for kind, values in REACHABLE_BHPS.items() for bhp in values]
    )
    def test_a_thp_controlled_well_recovers_the_bhp_that_gave_its_target(
        self, kind: str, bhp: Number
    ) -> None:
        reference = make_well(kind=kind, bhp=bhp)
        reference.resolve(*NORMAL)
        target_thp = float(reference.workspace.thps[0])

        well = make_thp_well(kind=kind, target_thp=target_thp)
        well.resolve(*NORMAL)

        assert well.workspace.bhps[0] == pytest.approx(bhp, rel=2e-3)
        assert well.workspace.thps[0] == pytest.approx(target_thp, rel=2e-3)
        np.testing.assert_allclose(
            well.workspace.connection_oil_rates,
            reference.workspace.connection_oil_rates,
            rtol=5e-3,
        )

    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_higher_thp_target_gives_a_higher_bhp(self, kind: str) -> None:
        bhps = []
        for bhp in REACHABLE_BHPS[kind][1:4]:
            reference = make_well(kind=kind, bhp=bhp)
            reference.resolve(*NORMAL)
            well = make_thp_well(kind=kind, target_thp=float(reference.workspace.thps[0]))
            well.resolve(*NORMAL)
            bhps.append(float(well.workspace.bhps[0]))
        assert bhps == sorted(bhps)
        assert len(set(np.round(bhps, 1))) == 3

    @pytest.mark.parametrize(("target_thp", "warns"), [(2900.0, False), (6000.0, True)])
    def test_a_thp_target_the_well_cannot_reach_is_reported(
        self, caplog: pytest.LogCaptureFixture, target_thp: Number, warns: bool
    ) -> None:
        well = make_thp_well(kind="producer", target_thp=target_thp)
        with caplog.at_level(logging.WARNING, logger="bores.wells.resolution.engine"):
            well.resolve(*NORMAL)
        assert ("did not reach its THP target" in caplog.text) is warns
        if warns:
            assert float(well.workspace.thps[0]) < target_thp
