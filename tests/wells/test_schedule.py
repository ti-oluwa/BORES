"""Tests for `bores.wells.schedule`: lift actions, events and repeating items."""

import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.schedule import ThresholdEvent
from bores.schedule.base import Firings, Schedule, ScheduleContext, ScheduleItem
from bores.types import FloatArray, Number, OneDimension, PhaseValues, UnitSystem
from bores.units import get_conversion_factors
from bores.wells.base import WellType
from bores.wells.compile import CompiledWellControls
from bores.wells.hydraulics.base import compile_connection_fluids
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.resolution.tubing import WellTubing
from bores.wells.workspace import PerforationWorkspace


def deck_from(tmp_path: Path, text: str, unit: str = "FIELD") -> DeckFile:
    path = tmp_path / "case.DATA"
    path.write_text(f"RUNSPEC\n{unit}\nSCHEDULE\n{text}")
    return DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)


def build_compiled_controls() -> CompiledWellControls:
    from bores.types import FluidPhase
    from bores.wells.compile import compile_well_controls
    from bores.wells.controls import (
        InjectorControl,
        InjectorControlMode,
        ProducerControl,
        ProducerControlMode,
    )

    wells = {
        name: types.SimpleNamespace(well_type=well_type)
        for name, well_type in (
            ("P1", WellType.PRODUCER),
            ("I1", WellType.INJECTOR),
            ("P2", WellType.PRODUCER),
        )
    }
    controls = {
        "P1": ProducerControl(
            mode=ProducerControlMode.BHP,
            target_bhp=1000.0,
            vfp_table=3,
            artificial_lift_quantity=250.0,
        ),
        "I1": InjectorControl(
            injected_phase=FluidPhase.WATER,
            mode=InjectorControlMode.BHP,
            target_bhp=4000.0,
            vfp_table=4,
        ),
    }
    return compile_well_controls(names=["P1", "I1", "P2"], controls=controls, wells=wells)


def lift_model() -> SimpleNamespace:
    controls = build_compiled_controls()
    rows = {"P1": 0, "I1": 1, "P2": 2}
    return types.SimpleNamespace(
        wells=types.SimpleNamespace(controls=controls, well_row=lambda *, name: rows[name])
    )


class StubWorkspace:
    """Stands in for `SimulationWorkspace`, which the rate events type-check their input against."""

    def __init__(
        self,
        oil: tuple[Number, Number, Number] | tuple[Number, int, int],
        water: tuple[Number, Number, Number] | tuple[Number, int, int],
        gas: tuple[Number, Number, Number] | tuple[Number, int, int],
    ) -> None:
        self.wells = types.SimpleNamespace(
            surface_oil_rates=np.array(oil, dtype=float),
            surface_water_rates=np.array(water, dtype=float),
            surface_gas_rates=np.array(gas, dtype=float),
            oil_rates=np.array(oil, dtype=float),
            water_rates=np.array(water, dtype=float),
            gas_rates=np.array(gas, dtype=float),
        )


@pytest.fixture
def stub_workspace_type(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("bores.simulation.case.workspace.SimulationWorkspace", StubWorkspace)


def event_context(
    time: Number,
    oil: tuple[Number, Number, Number] | tuple[Number, int, int] = (0.0, 0.0, 0.0),
    water: tuple[Number, Number, Number] | tuple[Number, int, int] = (0.0, 0.0, 0.0),
    gas: tuple[Number, Number, Number] | tuple[Number, int, int] = (0.0, 0.0, 0.0),
) -> SimpleNamespace:
    return types.SimpleNamespace(
        time=time, previous_time=None, extra={"workspace": StubWorkspace(oil, water, gas)}
    )


WLIFT_SCHEDULE = (
    "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 1* 3 250 /\n/\nTSTEP\n 30 /\n"
    "WLIFT\n 'P1' 100 OIL 2 400 0.8 /\n/\nTSTEP\n 60 /\n"
    "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 1* 6 0 /\n/\nTSTEP\n 30 /\n"
)


def wlift_item(tmp_path: Path, text: str = WLIFT_SCHEDULE) -> ScheduleItem:
    from bores.wells.deck import load_well_schedule

    deck = deck_from(tmp_path, text)
    return next(
        item
        for item in load_well_schedule(deck, compiled_at=-1.0)
        if item.name.startswith("wlift:")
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


def control_model() -> SimpleNamespace:
    rows = {"P1": 0, "I1": 1, "P2": 2}

    def well_row(*, name: tuple[str, str] | tuple[str]) -> list[int]:
        return [rows[one] for one in name] if isinstance(name, (list, tuple)) else rows[name]

    return types.SimpleNamespace(
        wells=types.SimpleNamespace(controls=build_compiled_controls(), well_row=well_row)
    )


def connection_target(**target: int) -> list[int]:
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


class FiringProbe:
    """Counts how many times it has run."""

    def __init__(self) -> None:
        self.runs = 0

    def __call__(self, model: None, context: ScheduleContext) -> None:
        self.runs += 1
        return model


def always_high_threshold() -> ThresholdEvent:
    from bores.schedule import ComparisonOperator

    class Always(ThresholdEvent):
        def get_value(self, *, model: None, context: ScheduleContext) -> Number:
            return 10.0

    return Always(op=ComparisonOperator.GT, threshold=1.0)


def run_checks(schedule: Schedule, *, times: list[Number], firings: Firings) -> None:
    for time in times:
        schedule.advance(None, time=time, firings=firings)


def build_case_workspace(
    *,
    unit_system: UnitSystem,
    geometry: str = "vertical",
    mobility: Number = 1e-4,
    d_factor: Number = float("nan"),
) -> tuple[SimpleNamespace, PerforationWorkspace]:
    """A real perforation workspace for six connections, with rates of an ordinary size."""
    from bores.types import PhaseValues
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
        inclinations_from_vertical=case.inclinations,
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


FIXED_POINT_DRIVERS = ["uniform", "hydrostatic", *[name for name, _ in KERNELS]]


def mode_setup(
    solver_name: str, case: SimpleNamespace, unit_system: UnitSystem
) -> tuple[WellTubing, WellControlSpec]:
    """The tubing and control spec that select each of the seven fixed-point solvers."""
    import importlib

    from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
    from bores.wells.resolution.tubing import WellTubing

    if solver_name == "uniform":
        mode, wellbore = ConnectionPressureMode.UNIFORM_BHP, None
    elif solver_name == "hydrostatic":
        mode, wellbore = ConnectionPressureMode.HYDROSTATIC, None
    else:
        mode = ConnectionPressureMode.HYDRAULIC
        wellbore = getattr(
            importlib.import_module(f"bores.wells.hydraulics.{solver_name}"),
            dict(KERNELS)[solver_name],
        )(tubing_inner_diameter=case.diameter, unit_system=unit_system)
    return (
        WellTubing(wellbore, None, 0.0),
        WellControlSpec(connection_pressure_mode=mode, unit_system=unit_system),
    )


def reference_rate_bisection(
    *,
    tubing: WellTubing,
    case: SimpleNamespace,
    workspace: PerforationWorkspace,
    mask: PhaseValues,
    is_injector: bool,
    spec: WellControlSpec,
    target: Number,
    low: Number,
    high: Number,
    condition: str,
) -> tuple[Number, FloatArray[OneDimension], PhaseValues]:
    """The rate bisection written as a plain Python loop over the compiled solve."""
    from bores.wells.resolution.fixed_point import (
        get_trial_pressure,
        make_bracket,
        narrow_bracket,
    )
    from bores.wells.resolution.solvers import solve_connection_pressures_and_rates

    bracket = make_bracket(low=low, high=high)
    average = 0.5 * (low + high)
    for _ in range(spec.max_bisection_iterations):
        average = get_trial_pressure(bracket=bracket)
        pressures, reservoir, surface = solve_connection_pressures_and_rates(
            tubing=tubing,
            reference_depth=case.reference_depth,
            workspace=workspace,
            reference_pressure=average,
            relevant_phases=mask,
            is_injector=is_injector,
            spec=spec,
        )
        rates = reservoir if condition == "reservoir" else surface
        value = rates.oil + rates.water + rates.gas
        gap = value - target
        if abs(gap) <= spec.rate_convergence_tolerance * max(abs(target), 1.0):
            break
        bracket = narrow_bracket(
            bracket=bracket,
            trial=average,
            gap=gap,
            increases_with_pressure=is_injector,
        )
    return average, pressures, reservoir


class TestLiftActionsAndEvents:
    """`WLIFT` actions, triggers and time-window events."""

    def test_set_well_lift_patches_only_what_it_is_given(self) -> None:
        from bores.wells.compile import UNSET_INT
        from bores.wells.schedule import SetWellLift

        model = lift_model()
        SetWellLift(well_name="P1", artificial_lift_quantity=600.0)(model, None)
        assert model.wells.controls.get_vfp_table_number(well_row=0) == 3  # unchanged
        assert model.wells.controls.get_artificial_lift_quantity(well_row=0) == pytest.approx(
            600.0
        )
        SetWellLift(well_name="P1", vfp_table=5, efficiency_factor=0.9)(model, None)
        assert model.wells.controls.get_vfp_table_number(well_row=0) == 5
        assert model.wells.controls.get_artificial_lift_quantity(well_row=0) == pytest.approx(
            600.0
        )
        assert model.wells.controls.efficiency_factors[0] == pytest.approx(0.9)
        SetWellLift(well_name="P1", vfp_table=0)(model, None)  # 0 = no table
        assert model.wells.controls.vfp_table_numbers[0] == UNSET_INT

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"well_name": "I1", "artificial_lift_quantity": 10.0},
            {"well_name": "P1", "artificial_lift_quantity": -1.0},
            {"well_name": "P1", "efficiency_factor": 1.5},
        ],
    )
    def test_set_well_lift_rejects_invalid_requests(self, kwargs: dict[str, Number | str]) -> None:
        from bores.wells.schedule import SetWellLift

        with pytest.raises(ValidationError):
            SetWellLift(**kwargs)(lift_model(), None)

    def test_schedule_turns_wlift_and_reissued_controls_into_lift_actions(
        self, tmp_path: Path
    ) -> None:
        from bores.wells.deck import load_well_schedule
        from bores.wells.schedule import SetWellLift

        deck = deck_from(
            tmp_path,
            "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 1* 3 250 /\n/\nTSTEP\n 30 /\n"
            "WLIFT\n 'P1' 1* 1* 2 400 0.8 /\n/\nTSTEP\n 30 /\n",
        )
        actions = {
            item.name.split("@")[0]: item.action
            for item in load_well_schedule(deck, compiled_at=-1.0)
        }
        assert isinstance(actions["wconprod-lift:P1"], SetWellLift)
        assert actions["wconprod-lift:P1"].vfp_table == 3
        assert actions["wconprod-lift:P1"].artificial_lift_quantity == pytest.approx(250.0)
        lift = actions["wlift:P1"]
        assert (lift.vfp_table, lift.artificial_lift_quantity, lift.efficiency_factor) == (
            2,
            400.0,
            0.8,
        )

    def test_time_window_event_is_live_only_inside_the_window(self) -> None:
        from bores.schedule.events import TimeWindowEvent

        window = TimeWindowEvent(start=30.0, end=90.0)
        assert [
            window(None, types.SimpleNamespace(time=t)) for t in (10.0, 30.0, 60.0, 90.0, 120.0)
        ] == [
            False,
            True,
            True,
            False,
            False,
        ]
        assert TimeWindowEvent(start=30.0)(None, types.SimpleNamespace(time=1e9))

    def test_rate_water_cut_and_gas_oil_ratio_events_read_the_workspace(
        self, stub_workspace_type: None
    ) -> None:
        from bores.schedule.events import ComparisonOperator
        from bores.wells.controls import RateQuantity
        from bores.wells.schedule import GasOilRatioThreshold, RateThreshold, WaterCutThreshold

        model = lift_model()
        context = event_context(1.0, oil=(80.0, 0, 0), water=(20.0, 0, 0), gas=(40000.0, 0, 0))
        liquid = RateThreshold(
            well_name="P1",
            quantity=RateQuantity.LIQUID,
            surface=True,
            op=ComparisonOperator.LT,
            threshold=150.0,
        )
        oil = RateThreshold(
            well_name="P1",
            quantity=RateQuantity.OIL,
            surface=True,
            op=ComparisonOperator.LT,
            threshold=50.0,
        )
        assert liquid(model, context) and not oil(model, context)
        assert WaterCutThreshold(well_name="P1", op=ComparisonOperator.GT, threshold=0.15)(
            model, context
        )
        assert not WaterCutThreshold(well_name="P1", op=ComparisonOperator.GT, threshold=0.25)(
            model, context
        )
        assert GasOilRatioThreshold(well_name="P1", op=ComparisonOperator.GT, threshold=400.0)(
            model, context
        )
        assert not GasOilRatioThreshold(well_name="P1", op=ComparisonOperator.GT, threshold=600.0)(
            model, context
        )

    def test_water_cut_and_gas_oil_ratio_are_safe_for_a_well_with_no_oil_or_liquid(
        self,
        stub_workspace_type: None,
    ) -> None:
        from bores.schedule.events import ComparisonOperator
        from bores.wells.schedule import GasOilRatioThreshold, WaterCutThreshold

        model = lift_model()
        assert not WaterCutThreshold(well_name="P2", op=ComparisonOperator.GT, threshold=0.0)(
            model, event_context(1.0)
        )
        only_gas = event_context(1.0, gas=(0.0, 0.0, 500.0))
        assert GasOilRatioThreshold(well_name="P2", op=ComparisonOperator.GT, threshold=1e9)(
            model, only_gas
        )

    def test_triggered_wlift_is_live_between_the_record_and_the_next_lift_change(
        self, tmp_path: Path, stub_workspace_type: None
    ) -> None:
        item = wlift_item(tmp_path)
        model = lift_model()
        low, high = (50.0, 0, 0), (150.0, 0, 0)
        assert not item.event(model, event_context(20.0, oil=low))  # before the WLIFT record
        assert item.event(
            model, event_context(40.0, oil=low)
        )  # inside the window, rate below limit
        assert not item.event(model, event_context(40.0, oil=high))  # inside the window, rate fine
        assert not item.event(model, event_context(95.0, oil=low))  # after the next WCONPROD

    def test_triggered_wlift_changes_persist_after_the_trigger_clears(
        self, tmp_path: Path, stub_workspace_type: None
    ) -> None:
        item = wlift_item(tmp_path)
        model = lift_model()
        assert item.event(model, event_context(40.0, oil=(50.0, 0, 0)))
        item.action(model, event_context(40.0))
        controls = model.wells.controls
        assert controls.get_vfp_table_number(well_row=0) == 2
        assert controls.get_artificial_lift_quantity(well_row=0) == pytest.approx(400.0)
        # The rate recovers, the trigger no longer holds, and the new settings stay.
        assert not item.event(model, event_context(50.0, oil=(500.0, 0, 0)))
        assert controls.get_vfp_table_number(well_row=0) == 2

    def test_wlift_combines_its_triggers_and_applies_a_new_thp_limit(self, tmp_path: Path) -> None:
        from bores.schedule.actions import RunSequence
        from bores.schedule.events import AllOf, AnyOf

        text = "WLIFT\n 'P1' 100 OIL 2 400 1* 0.7 5 3000 /\n/\nTSTEP\n 30 /\n"
        item = wlift_item(tmp_path, text)
        assert isinstance(item.event, AllOf) and isinstance(item.event.events[1], AnyOf)
        kinds = {type(event).__name__ for event in item.event.events[1].events}
        assert kinds == {"RateThreshold", "WaterCutThreshold", "GasOilRatioThreshold"}
        assert isinstance(item.action, RunSequence) and len(item.action.actions) == 2
        assert item.event.events[0].end is None  # nothing later changes this well's lift

    def test_wlift_with_no_trigger_applies_at_its_own_time_and_shifts_stay_unsupported(
        self, tmp_path: Path
    ) -> None:
        from bores.errors import NotSupportedError
        from bores.schedule.events import TimeEvent
        from bores.wells.deck import load_well_schedule

        assert isinstance(
            wlift_item(tmp_path, "WLIFT\n 'P1' 1* 1* 2 400 /\n/\nTSTEP\n 30 /\n").event, TimeEvent
        )
        deck = deck_from(
            tmp_path, "WLIFT\n 'P1' 100 OIL 2 400 1* 1* 1* 1* 50 /\n/\nTSTEP\n 30 /\n"
        )
        with pytest.raises(NotSupportedError, match="alq_shift"):
            load_well_schedule(deck, compiled_at=-1.0)


class TestEventsAndActions:
    """Interval events and well control actions."""

    def test_interval_event_does_not_miss_a_boundary_to_floating_point_error(self) -> None:
        from bores.schedule.base import ScheduleContext
        from bores.schedule.events import IntervalEvent

        event = IntervalEvent(every=0.1)
        time, fired = 0.0, []
        for _ in range(10):
            previous, time = time, time + 0.1
            fired.append(bool(event(None, ScheduleContext(time=time, previous_time=previous))))
        assert all(fired)
        with pytest.raises(ValueError):
            IntervalEvent(every=0.0)

    def test_default_record_item_names_tell_different_quantities_apart(self) -> None:
        from bores.schedule import record_every

        first = types.SimpleNamespace(key="FOPR")
        second = types.SimpleNamespace(key="FWPR")
        assert (
            record_every(every=30, quantities=[first]).name
            != record_every(every=30, quantities=[second]).name
        )

    def test_control_mode_of_the_wrong_kind_is_rejected_before_anything_changes(self) -> None:
        from bores.wells.controls import ProducerControlMode
        from bores.wells.schedule import SetWellControls

        model = control_model()
        before = model.wells.controls.control_modes.copy()
        with pytest.raises(ValidationError):
            SetWellControls(well_names=("I1",), mode=ProducerControlMode.OIL_RATE)(model, None)
        with pytest.raises(ValidationError):
            SetWellControls(well_names=("P1", "I1"), mode=ProducerControlMode.OIL_RATE)(
                model, None
            )
        assert model.wells.controls.control_modes.tolist() == before.tolist()

    def test_set_well_target_without_a_needed_value_changes_nothing(self) -> None:
        from bores.wells.controls import WellTargetMode
        from bores.wells.schedule import SetWellTargets

        model = control_model()
        before = model.wells.controls.control_modes.copy()
        with pytest.raises(ValidationError):
            SetWellTargets(well_names=("P1",), control_mode=WellTargetMode.OIL_RATE)(model, None)
        assert model.wells.controls.control_modes.tolist() == before.tolist()

    def test_negative_vfp_table_number_is_rejected(self) -> None:
        from bores.wells.schedule import SetWellLift

        with pytest.raises(ValidationError):
            SetWellLift(well_name="P1", vfp_table=-5)(lift_model(), None)

    @pytest.mark.parametrize(
        ("target", "expected"),
        [
            ({"i": 3, "j": 4, "k1": 1, "k2": 3}, [0, 1, 2]),
            ({"i": 3, "j": 4, "k1": 2, "k2": 2}, [1]),
            ({"i": 3, "j": 4, "k1": 0, "k2": 0}, [0, 1, 2]),
            ({"i": 0, "j": 4, "k1": 1, "k2": 2}, [0, 1]),
            ({"i": 0, "j": 0, "k1": 3, "k2": 3}, [2]),
        ],
    )
    def test_connection_targets_treat_zero_as_any(
        self, target: dict[str, int], expected: list[int]
    ) -> None:
        assert connection_target(**target) == expected


class TestRepeatingItems:
    """Schedule items that repeat or wait."""

    def test_a_threshold_item_runs_its_action_once_by_default(self) -> None:
        from bores.schedule import Firings, Schedule, ScheduleItem

        probe, firings = FiringProbe(), Firings()
        item = ScheduleItem(event=always_high_threshold(), action=probe, name="cut")
        run_checks(Schedule(items=(item,)), times=[1.0, 2.0, 3.0, 4.0], firings=firings)
        assert probe.runs == 1
        assert firings.count("cut") == 1
        assert firings.last_time("cut") == pytest.approx(1.0)

    def test_an_item_can_be_told_to_repeat_or_to_wait_between_runs(self) -> None:
        import math

        from bores.schedule import Firings, Schedule, ScheduleItem

        probe, firings = FiringProbe(), Firings()
        repeat = ScheduleItem(
            event=always_high_threshold(), action=probe, name="repeat", max_firings=math.inf
        )
        run_checks(Schedule(items=(repeat,)), times=[1.0, 2.0, 3.0], firings=firings)
        assert probe.runs == 3

        spaced_probe, spaced_firings = FiringProbe(), Firings()
        spaced = ScheduleItem(
            event=always_high_threshold(),
            action=spaced_probe,
            name="spaced",
            max_firings=math.inf,
            min_interval=5.0,
        )
        run_checks(
            Schedule(items=(spaced,)),
            times=[1.0, 2.0, 5.0, 6.0, 7.0, 11.0],
            firings=spaced_firings,
        )
        assert spaced_probe.runs == 3  # at 1.0, 6.0 and 11.0

    def test_events_that_fire_once_by_nature_are_not_limited(self) -> None:
        from bores.schedule import AllOf, ScheduleItem, TimeEvent

        plain = ScheduleItem(event=TimeEvent(at=5.0), action=FiringProbe())
        assert not plain.is_limited
        wrapped = ScheduleItem(
            event=AllOf(events=(TimeEvent(at=5.0), always_high_threshold())), action=FiringProbe()
        )
        assert wrapped.max_firings == 1

    def test_a_limited_item_needs_firings_and_a_distinct_name(self) -> None:
        from bores.errors import ValidationError
        from bores.schedule import Schedule, ScheduleItem

        item = ScheduleItem(event=always_high_threshold(), action=FiringProbe(), name="cut")
        with pytest.raises(ValidationError, match="firings"):
            Schedule(items=(item,)).advance(None, time=1.0)
        with pytest.raises(ValidationError, match="distinct names"):
            Schedule(items=(item, item))

    def test_firings_survive_a_save_and_load(self) -> None:
        from bores.schedule import Firings

        firings = Firings()
        firings.record(name="cut", time=3.0)
        firings.record(name="cut", time=8.0)
        restored = Firings.load(firings.dump())
        assert restored.count("cut") == 2
        assert restored.last_time("cut") == pytest.approx(8.0)


class TestScheduleNames:
    """Schedule names and lookup by name."""

    def test_schedule_names_may_repeat_but_lookup_by_name_must_be_unambiguous(self) -> None:
        from bores.errors import ValidationError
        from bores.schedule import Schedule, ScheduleItem, TimeEvent

        first = ScheduleItem(event=TimeEvent(at=5.0), action=FiringProbe(), name="twice")
        second = ScheduleItem(event=TimeEvent(at=5.0), action=FiringProbe(), name="twice")
        other = ScheduleItem(event=TimeEvent(at=6.0), action=FiringProbe(), name="once")
        plan = Schedule(items=(first, second, other))

        assert len(plan) == 3
        assert plan.get_all("twice") == (first, second)
        assert plan.get("once") is other
        assert plan.get("missing") is None
        with pytest.raises(ValidationError, match="get_all"):
            plan.get("twice")
        with pytest.raises(ValidationError):
            plan["twice"]
        with pytest.raises(KeyError):
            plan["missing"]
        assert "twice" in plan

        # `+` keeps both, `-` removes every item with the name, `|` replaces every item with it.
        assert len(plan + first) == 4
        assert (plan - second).items == (other,)
        replacement = ScheduleItem(event=TimeEvent(at=9.0), action=FiringProbe(), name="twice")
        assert (plan | replacement).items == (other, replacement)

    @pytest.mark.parametrize("solver_name", FIXED_POINT_DRIVERS)
    @pytest.mark.parametrize("is_injector", [False, True])
    @pytest.mark.parametrize("condition", ["surface", "reservoir"])
    @pytest.mark.parametrize("fraction", [0.4, 50.0])
    def test_the_rate_bisection_matches_a_python_loop_over_the_solve(
        self, solver_name: str, is_injector: bool, condition: str, fraction: Number
    ) -> None:
        from bores.types import PhaseValues
        from bores.wells.resolution.solvers import (
            get_column_scale,
            get_pressure_bracket,
            solve_bhp,
            solve_connection_pressures_and_rates,
        )

        unit_system = UnitSystem.FIELD
        case, workspace = build_case_workspace(unit_system=unit_system)
        tubing, spec = mode_setup(solver_name, case, unit_system)
        mask = PhaseValues(0.0, 1.0, 0.0) if is_injector else PhaseValues(1.0, 1.0, 1.0)
        low, high = get_pressure_bracket(
            workspace,
            reference_depth=case.reference_depth,
            column_scale=get_column_scale(tubing=tubing, spec=spec),
            is_injector=is_injector,
            spec=spec,
        )
        _, _, probe = solve_connection_pressures_and_rates(
            tubing=tubing,
            reference_depth=case.reference_depth,
            workspace=copy_workspace(workspace),
            reference_pressure=0.5 * (low + high),
            relevant_phases=mask,
            is_injector=is_injector,
            spec=spec,
        )
        # A fraction of the rate at the middle of the bracket is reachable; fifty times it is not, so
        # the bisection runs out of steps at one end of the bracket.
        target = fraction * (probe.oil + probe.water + probe.gas)

        expected_bhp, expected_pressures, expected_rates = reference_rate_bisection(
            tubing=tubing,
            case=case,
            workspace=copy_workspace(workspace),
            mask=mask,
            is_injector=is_injector,
            spec=spec,
            target=target,
            low=low,
            high=high,
            condition=condition,
        )
        bhp, pressures, rates = solve_bhp(
            tubing=tubing,
            reference_depth=case.reference_depth,
            workspace=copy_workspace(workspace),
            relevant_phases=mask,
            is_injector=is_injector,
            target=target,
            min_pressure=low,
            max_pressure=high,
            spec=spec,
            target_rate_condition=condition,
        )
        # Both stop within the solver's own tolerance, one from a warm start and one from a cold one,
        # so they agree to a small multiple of it and not to rounding.
        agreement = max(1e-9, 10.0 * spec.rate_convergence_tolerance)
        assert bhp == pytest.approx(expected_bhp, rel=agreement)
        assert pressures == pytest.approx(expected_pressures, rel=agreement)
        assert tuple(rates) == pytest.approx(tuple(expected_rates), rel=agreement)


class TestScheduledDeckTargetsAndLimits:
    """A reissued `WELTARG` or `WCONPROD` reaches the schedule in the units the model uses."""

    def items(self, tmp_path: Path, text: str) -> dict[str, ScheduleItem]:
        from bores.wells.deck import load_well_schedule

        deck = deck_from(tmp_path, text)
        return {
            item.name.split("@")[0]: item for item in load_well_schedule(deck, compiled_at=-1.0)
        }

    def test_a_gas_rate_target_is_taken_from_the_decks_thousands_of_cubic_feet(
        self, tmp_path: Path
    ) -> None:
        items = self.items(
            tmp_path,
            "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 /\n/\nTSTEP\n 30 /\n"
            "WELTARG\n 'P1' GRAT 40 /\n/\nTSTEP\n 30 /\n",
        )
        assert items["weltarg:P1"].action.value == pytest.approx(40_000.0)

    def test_a_liquid_rate_target_is_left_as_written(self, tmp_path: Path) -> None:
        items = self.items(
            tmp_path,
            "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 /\n/\nTSTEP\n 30 /\n"
            "WELTARG\n 'P1' LRAT 400 /\n/\nTSTEP\n 30 /\n",
        )
        assert items["weltarg:P1"].action.value == pytest.approx(400.0)

    def test_a_reissued_wconprod_carries_its_rate_limits(self, tmp_path: Path) -> None:
        from bores.wells.compile import LimitKind
        from bores.wells.controls import RateQuantity

        items = self.items(
            tmp_path,
            "WCONPROD\n 'P1' OPEN LRAT 1* 1* 1* 500 1* 80 /\n/\nTSTEP\n 30 /\n"
            "WCONPROD\n 'P1' OPEN ORAT 300 2* 600 1* 80 /\n/\nTSTEP\n 30 /\n",
        )
        action = items["wconprod-ratelimit-liquid:P1"].action
        assert action.kinds == (LimitKind.RATE,)
        assert action.quantities == RateQuantity.LIQUID
        assert action.max_values == pytest.approx(600.0)
