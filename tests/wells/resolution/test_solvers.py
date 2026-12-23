"""Tests for `bores.wells.resolution.solvers`: rate bisection and the compiled solvers."""

import types
import typing
from types import SimpleNamespace

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.types import Number, UnitSystem
from bores.units import get_conversion_factors
from bores.wells.hydraulics.base import compile_connection_fluids
from bores.wells.workspace import PerforationWorkspace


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


def solver_arguments(
    solver_name: str,
    case: SimpleNamespace,
    workspace: PerforationWorkspace,
    unit_system: UnitSystem,
) -> typing.Any:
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


class TestCompiledSolvers:
    """Compiled solvers match their Python versions."""

    def test_a_total_rate_only_settles_when_it_is_finite(self) -> None:
        from bores.wells.resolution.fixed_point import has_settled

        assert has_settled(100.0, 100.0, 1e-6)
        assert has_settled(100.0, 100.0000001, 1e-6)
        assert not has_settled(100.0, 120.0, 1e-6)
        assert not has_settled(float("inf"), float("inf"), 1e-6)
        assert not has_settled(float("inf"), 0.0, 1e-6)
        assert not has_settled(float("nan"), 0.0, 1e-6)

    def test_a_non_finite_rate_raises_instead_of_being_reported_as_converged(self) -> None:
        from bores.errors import WellConvergenceError
        from bores.wells.resolution.solvers import solve_connection_pressures_and_rates
        from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
        from bores.wells.resolution.tubing import WellTubing

        case, workspace = build_case_workspace(unit_system=UnitSystem.FIELD, mobility=float("inf"))
        with pytest.raises(WellConvergenceError, match="did not converge"):
            solve_connection_pressures_and_rates(
                tubing=WellTubing(None, None, 0.0),
                reference_depth=case.reference_depth,
                workspace=workspace,
                reference_pressure=2000.0,
                relevant_phases=types.SimpleNamespace(oil=1.0, water=1.0, gas=1.0),
                is_injector=False,
                spec=WellControlSpec(connection_pressure_mode=ConnectionPressureMode.UNIFORM_BHP),
            )

    def test_an_unknown_wellbore_model_is_rejected_by_name(self) -> None:
        from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
        from bores.wells.resolution.solvers import solve_connection_pressures_and_rates
        from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
        from bores.wells.resolution.tubing import WellTubing

        case, workspace = build_case_workspace(unit_system=UnitSystem.FIELD)
        unknown = homogeneous_wellbore(tubing_inner_diameter=case.diameter)._replace(
            name="invented"
        )
        with pytest.raises(ValidationError, match="Unknown wellbore model 'invented'"):
            solve_connection_pressures_and_rates(
                tubing=WellTubing(unknown, None, 0.0),
                reference_depth=case.reference_depth,
                workspace=workspace,
                reference_pressure=2000.0,
                relevant_phases=types.SimpleNamespace(oil=1.0, water=1.0, gas=1.0),
                is_injector=False,
                spec=WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HYDRAULIC),
            )


class TestRateBisection:
    """The rate bisection matches a Python loop."""

    @pytest.mark.parametrize("solver_name", FIXED_POINT_DRIVERS)
    def test_each_compiled_bisection_matches_the_same_code_run_as_python(
        self, solver_name: str
    ) -> None:
        from bores.wells.resolution import fixed_point

        bisector = {
            "uniform": fixed_point.bisect_uniform,
            "hydrostatic": fixed_point.bisect_hydrostatic,
            "homogeneous": fixed_point.bisect_homogeneous,
            "beggs_and_brill": fixed_point.bisect_beggs_and_brill,
            "hagedorn_brown": fixed_point.bisect_hagedorn_brown,
            "gray": fixed_point.bisect_gray,
            "woldesemayat_ghajar": fixed_point.bisect_woldesemayat_ghajar,
        }[solver_name]
        unit_system = UnitSystem.FIELD
        case, workspace = build_case_workspace(unit_system=unit_system)
        # A solver takes its reference pressure after the model and depth. A bisection chooses its own.
        reference_index = {"uniform": 0, "hydrostatic": 1}.get(solver_name, 2)
        bisection = (1500.0, 800.0, 3100.0, False, 60, 1e-9)

        def arguments(copy: PerforationWorkspace) -> typing.Any:
            solver = list(solver_arguments(solver_name, case, copy, unit_system))
            solver.pop(reference_index)
            return (*solver, *bisection)

        compiled = bisector(*arguments(copy_workspace(workspace)))
        interpreted = bisector.py_func(*arguments(copy_workspace(workspace)))
        assert compiled.result.converged and interpreted.result.converged
        assert compiled.bhp == pytest.approx(interpreted.bhp, rel=1e-12)
        assert tuple(compiled.result) == pytest.approx(tuple(interpreted.result), rel=1e-9)


class TestThpSearch:
    """The search for the bottom-hole pressure that gives a tubing head pressure."""

    @staticmethod
    def search(
        monkeypatch: pytest.MonkeyPatch,
        *,
        outside_table_below: Number,
        is_injector: bool = False,
    ) -> Number:
        from bores.types import PhaseValues
        from bores.wells.resolution import solvers
        from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
        from bores.wells.resolution.tubing import WellTubing

        def thp_of(*, reference_pressure: Number, **_: typing.Any) -> Number:
            if reference_pressure < outside_table_below:
                raise ValidationError("BHP does not increase strictly with THP")
            return 0.5 * reference_pressure

        monkeypatch.setattr(solvers, "compute_tubing_head_pressure", thp_of)
        case, workspace = build_case_workspace(unit_system=UnitSystem.FIELD)
        bhp, _, _ = solvers.solve_bhp(
            tubing=WellTubing(None, typing.cast("typing.Any", SimpleNamespace()), 0.0),
            reference_depth=case.reference_depth,
            workspace=workspace,
            relevant_phases=PhaseValues(1.0, 1.0, 1.0),
            is_injector=is_injector,
            target=1000.0,
            min_pressure=100.0,
            max_pressure=3500.0,
            spec=WellControlSpec(connection_pressure_mode=ConnectionPressureMode.UNIFORM_BHP),
            metric="thp",
        )
        return bhp

    def test_a_trial_outside_the_table_is_taken_for_a_rate_too_high_and_the_bhp_is_raised(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bhp = self.search(monkeypatch, outside_table_below=1900.0)
        assert bhp == pytest.approx(2000.0, rel=1e-3)

    def test_an_answer_that_stays_outside_the_table_raises_the_tables_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with pytest.raises(ValidationError, match="does not increase"):
            self.search(monkeypatch, outside_table_below=1e9)
