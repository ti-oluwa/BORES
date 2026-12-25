"""Tests for `bores.wells.resolution.compiled.resolve`."""

import typing
from collections.abc import Callable, Iterator

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError, WellConvergenceError
from bores.precision import get_compute_dtype, with_precision
from bores.types import FluidPhase, Number
from bores.wells.compile import (
    InjectorControlModeTag,
    ProducerControlModeTag,
)
from bores.wells.controls import (
    BHPLimit,
    EconomicLimit,
    EconomicQuantity,
    RateLimit,
    RateQuantity,
    THPLimit,
    WorkoverAction,
)
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable, build_tubing_fluid_table
from bores.wells.resolution import engine as engine_module
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.status import FIRST_FAILURE_CODE
from bores.wells.resolution.system import resolve_wells
from bores.wells.workspace import WellsWorkspace
from tests.wells.golden import record_golden
from tests.wells.factories import (
    CORRELATIONS,
    FIELDS,
    SURFACE,
    Well,
    make_connection_fluids,
    make_crossflow_fluids,
    make_mixed_wells,
    make_vfp_table,
    make_vfp_tables,
    get_workspace_fields,
    reference_workspace,
    resolve_well_workspace,
    resolve_wells_by_reference,
)


def precision(request: pytest.FixtureRequest) -> Iterator[type[np.floating]]:
    with with_precision(request.param):
        yield request.param


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> list:
    """The wells `resolve_well_control`, the reference implementation, was called for."""
    rows = []
    original = engine_module.resolve_well_control

    def record(**kwargs: typing.Any) -> None:
        rows.append(int(kwargs["well_row"]))
        return original(**kwargs)

    monkeypatch.setattr(engine_module, "resolve_well_control", record)
    return rows


def assert_same(actual: WellsWorkspace, expected: WellsWorkspace) -> None:
    tolerance = 1e-10 if np.dtype(get_compute_dtype()) == np.float64 else 2e-5
    for field in FIELDS:
        np.testing.assert_allclose(
            getattr(actual, field),
            getattr(expected, field),
            rtol=tolerance,
            atol=tolerance,
            equal_nan=True,
            err_msg=field,
        )


def set_control(
    well: Well,
    mode: InjectorControlModeTag | ProducerControlModeTag,
    target_rate: Number | None = None,
) -> None:
    well.system.controls.control_modes[0] = mode
    if target_rate is not None:
        well.system.controls.target_rates[0] = target_rate


def make_well(
    *,
    kind: str,
    correlation: str | None,
    mode: ConnectionPressureMode = ConnectionPressureMode.HELD_HEADS,
    **options: typing.Any,
) -> Well:
    tubing = CORRELATIONS[correlation](tubing_inner_diameter=0.25) if correlation else None
    bhp = options.pop("bhp", 1000.0 if kind == "producer" else 4500.0)
    return Well(
        kind=kind,
        n=3,
        bhp=bhp,
        mode=mode,
        tubing=tubing,
        dtype=get_compute_dtype(),
        **options,
    )


def check_same_as_one_at_a_time(build: Callable[..., typing.Any], spy: list[int]) -> list:
    reference = build()
    expected = reference_workspace(reference)
    well = build()
    spy.clear()
    actual = resolve_well_workspace(well, compiled=True)
    assert_same(actual, expected)
    return spy.copy()


PRODUCER_MODES = [
    (ProducerControlModeTag.OIL_RATE, ("surface_oil_rates",)),
    (ProducerControlModeTag.WATER_RATE, ("surface_water_rates",)),
    (ProducerControlModeTag.GAS_RATE, ("surface_gas_rates",)),
    (ProducerControlModeTag.LIQUID_RATE, ("surface_oil_rates", "surface_water_rates")),
    (ProducerControlModeTag.RESERVOIR_VOLUME_RATE, ("oil_rates", "water_rates", "gas_rates")),
]


def rate_of(kind: str, field: str, **options: FluidPhase) -> Number:
    well = make_well(kind=kind, correlation="beggs_and_brill", **options)
    return float(getattr(resolve_well_workspace(well, compiled=False), field)[0])


def thp_of(*, kind: str, correlation: str) -> Number:
    """The tubing head pressure a well under BHP control reports."""
    well = make_well(kind=kind, correlation=correlation, surface_sample=SURFACE)
    return float(resolve_well_workspace(well, compiled=False).thps[0])


def make_thp_well(*, kind: str, correlation: str, target_thp: Number) -> Well:
    well = make_well(kind=kind, correlation=correlation, surface_sample=SURFACE)
    tag = ProducerControlModeTag.THP if kind == "producer" else InjectorControlModeTag.THP
    well.system.controls.control_modes[0] = tag
    well.system.controls.target_thps[0] = target_thp
    return well


def resolve_mixed(
    *, compiled: bool, chunk_size: int = 1, targets: tuple[Number, Number] | None = None
) -> WellsWorkspace:
    system, workspace = make_mixed_wells()
    n_wells = len(system.names)
    third = n_wells // 3
    shut_well = 1
    system.perforations.completion_statuses[system.perforations.well_offsets[shut_well] + 2] = 0
    if targets is not None:
        rate, thp = targets
        system.controls.control_modes[third : 2 * third] = ProducerControlModeTag.OIL_RATE
        system.controls.target_rates[third : 2 * third] = 0.7 * rate
        system.controls.control_modes[2 * third :] = ProducerControlModeTag.THP
        system.controls.target_thps[2 * third :] = thp
    tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
    counts = np.diff(system.perforations.well_offsets) - np.isin(np.arange(n_wells), [shut_well])
    spec = WellControlSpec(
        connection_pressure_mode=ConnectionPressureMode.HELD_HEADS,
        parallel_chunk_size=chunk_size,
    )
    (resolve_wells if compiled else resolve_wells_by_reference)(
        compiled_system=system,
        workspace=workspace,
        spec=spec,
        get_tubing_performance=lambda row: tubing,
        get_connection_fluids=lambda row: make_connection_fluids(count=int(counts[row])),
        get_surface_sample=lambda row: SURFACE,
    )
    if not compiled and targets is not None:
        record_golden(source="resolve", fields=get_workspace_fields(workspace))
    return workspace


class TestCompiledResolution:
    """Compiled resolution matches the reference implementation."""

    @pytest.mark.parametrize("correlation", list(CORRELATIONS))
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_bhp_controlled_well_matches_for_every_correlation(
        self, correlation: str, kind: str, spy: list
    ) -> None:
        taken_by_python = check_same_as_one_at_a_time(
            lambda: make_well(kind=kind, correlation=correlation), spy
        )
        assert taken_by_python == []

    @pytest.mark.parametrize("mode", ["held", "uniform"])
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_without_a_wellbore_model_matches_for_each_pressure_mode(
        self, mode: str, kind: str, spy: list
    ) -> None:
        pressure_mode = {
            "held": ConnectionPressureMode.HELD_HEADS,
            "uniform": ConnectionPressureMode.UNIFORM_BHP,
        }[mode]
        assert (
            check_same_as_one_at_a_time(
                lambda: make_well(kind=kind, correlation=None, mode=pressure_mode), spy
            )
            == []
        )

    @pytest.mark.parametrize("correlation", ["beggs_and_brill", "gray", "homogeneous"])
    @pytest.mark.parametrize(("mode", "fields"), PRODUCER_MODES)
    def test_a_rate_controlled_producer_matches_and_hits_its_target(
        self,
        mode: ProducerControlModeTag,
        fields: tuple[str, str, str] | tuple[str, str] | tuple[str],
        correlation: str,
        spy: list,
    ) -> None:
        reference = make_well(kind="producer", correlation=correlation)
        workspace = resolve_well_workspace(reference, compiled=False)
        target = sum(float(getattr(workspace, field)[0]) for field in fields)

        def build() -> Well:
            well = make_well(kind="producer", correlation=correlation)
            set_control(well, mode, target_rate=target)
            return well

        assert check_same_as_one_at_a_time(build, spy) == []
        resolved = resolve_well_workspace(build(), compiled=True)
        assert float(resolved.bhps[0]) == pytest.approx(1000.0, rel=5e-3)

    @pytest.mark.parametrize("mode", [mode for mode, _ in PRODUCER_MODES])
    def test_a_producer_held_to_a_zero_rate_is_stopped_as_the_reference_stops_it(
        self, mode: ProducerControlModeTag, spy: list
    ) -> None:
        def build() -> Well:
            well = make_well(
                kind="producer", correlation=None, mode=ConnectionPressureMode.UNIFORM_BHP
            )
            set_control(well, mode, target_rate=0.0)
            return well

        crossflow = make_crossflow_fluids()
        expected = reference_workspace(build(), fluids=crossflow)
        spy.clear()
        actual = resolve_well_workspace(build(), compiled=True, fluids=crossflow)
        assert spy == []
        assert_same(actual, expected)

    @pytest.mark.parametrize(
        "correlation", ["beggs_and_brill", "hagedorn_brown", "woldesemayat_ghajar"]
    )
    @pytest.mark.parametrize(
        ("mode", "phase", "field"),
        [
            (InjectorControlModeTag.RATE, FluidPhase.WATER, "surface_water_rates"),
            (InjectorControlModeTag.RATE, FluidPhase.GAS, "surface_gas_rates"),
            (InjectorControlModeTag.RESERVOIR_VOLUME_RATE, FluidPhase.WATER, "water_rates"),
        ],
    )
    def test_a_rate_controlled_injector_matches_and_hits_its_target(
        self,
        mode: InjectorControlModeTag,
        phase: FluidPhase,
        field: str,
        correlation: str,
        spy: list,
    ) -> None:
        reference = make_well(kind="injector", correlation=correlation, injected=phase)
        target = float(getattr(resolve_well_workspace(reference, compiled=False), field)[0])

        def build() -> Well:
            well = make_well(kind="injector", correlation=correlation, injected=phase)
            set_control(well, mode, target_rate=target)
            return well

        assert check_same_as_one_at_a_time(build, spy) == []
        assert float(resolve_well_workspace(build(), compiled=True).bhps[0]) == pytest.approx(
            4500.0, rel=5e-3
        )

    @pytest.mark.parametrize(
        "limits_for",
        [
            lambda: [BHPLimit(min_value=1800.0)],
            lambda: [BHPLimit(max_value=900.0, min_value=100.0)],
            lambda: [
                RateLimit(
                    quantity=RateQuantity.OIL,
                    max_value=0.4 * rate_of("producer", "surface_oil_rates"),
                )
            ],
            lambda: [
                BHPLimit(min_value=1200.0),
                RateLimit(
                    quantity=RateQuantity.LIQUID,
                    max_value=0.5 * rate_of("producer", "surface_oil_rates"),
                ),
            ],
            lambda: [
                EconomicLimit(
                    quantity=EconomicQuantity.OIL_RATE,
                    min_value=1e12,
                    workover_action=WorkoverAction.WELL,
                )
            ],
            lambda: [
                BHPLimit(min_value=1500.0),
                EconomicLimit(
                    quantity=EconomicQuantity.OIL_RATE,
                    min_value=1e12,
                    workover_action=WorkoverAction.WELL,
                ),
            ],
            lambda: [
                RateLimit(quantity=RateQuantity.OIL, max_value=1e15),
                BHPLimit(min_value=1.0),
            ],
        ],
        ids=[
            "bhp_floor_binds",
            "bhp_cap_not_binding",
            "rate_cap_binds",
            "bhp_and_rate_both",
            "economic_violated",
            "bhp_binds_then_economic",
            "limits_not_binding",
        ],
    )
    def test_a_producer_with_limits_matches(
        self, limits_for: Callable[..., typing.Any], spy: list
    ) -> None:
        assert (
            check_same_as_one_at_a_time(
                lambda: make_well(
                    kind="producer", correlation="beggs_and_brill", limits=limits_for()
                ),
                spy,
            )
            == []
        )

    @pytest.mark.parametrize(
        "limits_for",
        [
            lambda: [BHPLimit(max_value=4200.0)],
            lambda: [
                RateLimit(
                    quantity=RateQuantity.WATER,
                    max_value=0.5
                    * rate_of("injector", "surface_water_rates", injected=FluidPhase.WATER),
                )
            ],
        ],
        ids=["bhp_cap_binds", "rate_cap_binds"],
    )
    def test_an_injector_with_limits_matches(
        self, limits_for: Callable[..., typing.Any], spy: list
    ) -> None:
        assert (
            check_same_as_one_at_a_time(
                lambda: make_well(
                    kind="injector",
                    correlation="beggs_and_brill",
                    injected=FluidPhase.WATER,
                    limits=limits_for(),
                ),
                spy,
            )
            == []
        )

    @pytest.mark.parametrize("d_factor", [None, 3e-6])
    def test_a_non_darcy_well_matches(self, d_factor: Number | None, spy: list) -> None:
        assert (
            check_same_as_one_at_a_time(
                lambda: make_well(kind="producer", correlation="gray", d_factor=d_factor), spy
            )
            == []
        )

    def test_a_well_with_a_surface_sample_reports_the_same_tubing_head_pressure(
        self, spy: list
    ) -> None:
        assert (
            check_same_as_one_at_a_time(
                lambda: make_well(
                    kind="producer", correlation="beggs_and_brill", surface_sample=SURFACE
                ),
                spy,
            )
            == []
        )
        well = make_well(kind="producer", correlation="beggs_and_brill", surface_sample=SURFACE)
        assert np.isfinite(resolve_well_workspace(well, compiled=True).thps[0])

    def test_a_crossflowing_injector_is_reported_as_one_at_a_time_reports_it(
        self, spy: list
    ) -> None:
        def build() -> Well:
            well = make_well(
                kind="injector", correlation="beggs_and_brill", surface_sample=SURFACE
            )
            return well

        check_same_as_one_at_a_time(build, spy)

    @pytest.mark.parametrize("correlation", list(CORRELATIONS))
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_thp_controlled_well_matches_and_recovers_its_bhp(
        self, correlation: str, kind: str, spy: list
    ) -> None:
        target = thp_of(kind=kind, correlation=correlation)
        expected_bhp = 1000.0 if kind == "producer" else 4500.0

        def build() -> Well:
            return make_thp_well(kind=kind, correlation=correlation, target_thp=target)

        assert check_same_as_one_at_a_time(build, spy) == []
        assert float(resolve_well_workspace(build(), compiled=True).bhps[0]) == pytest.approx(
            expected_bhp, rel=5e-3
        )

    @pytest.mark.parametrize("correlation", ["beggs_and_brill", "gray", "homogeneous"])
    @pytest.mark.parametrize(
        "case",
        [
            "producer_floor_binds",
            "producer_floor_not_binding",
            "injector_cap_binds",
            "injector_cap_loose",
        ],
    )
    def test_a_well_with_a_thp_limit_matches(self, correlation: str, case: str, spy: list) -> None:
        kind = "producer" if case.startswith("producer") else "injector"
        nominal = thp_of(kind=kind, correlation=correlation)
        limit = {
            "producer_floor_binds": THPLimit(min_value=nominal + 150.0),
            "producer_floor_not_binding": THPLimit(min_value=nominal - 150.0),
            "injector_cap_binds": THPLimit(max_value=nominal - 200.0),
            "injector_cap_loose": THPLimit(max_value=nominal + 200.0),
        }[case]

        def build() -> Well:
            return make_well(
                kind=kind, correlation=correlation, surface_sample=SURFACE, limits=[limit]
            )

        assert check_same_as_one_at_a_time(build, spy) == []

    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_held_by_thp_bhp_and_rate_limits_matches(self, kind: str, spy: list) -> None:
        nominal = thp_of(kind=kind, correlation="beggs_and_brill")
        if kind == "producer":
            limits = [
                THPLimit(min_value=nominal + 100.0),
                BHPLimit(min_value=1300.0),
                RateLimit(
                    quantity=RateQuantity.OIL,
                    max_value=0.8 * rate_of("producer", "surface_oil_rates"),
                ),
            ]
        else:
            limits = [
                THPLimit(max_value=nominal - 150.0),
                BHPLimit(max_value=4300.0),
            ]

        def build() -> Well:
            return make_well(
                kind=kind, correlation="beggs_and_brill", surface_sample=SURFACE, limits=limits
            )

        assert check_same_as_one_at_a_time(build, spy) == []

    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_thp_controlled_well_without_a_surface_sample_raises_as_one_at_a_time_does(
        self, kind: str, spy: list
    ) -> None:
        def build() -> Well:
            well = make_well(kind=kind, correlation="beggs_and_brill")
            tag = ProducerControlModeTag.THP if kind == "producer" else InjectorControlModeTag.THP
            well.system.controls.control_modes[0] = tag
            well.system.controls.target_thps[0] = 500.0
            return well

        for compiled in (False, True):
            spy.clear()
            with pytest.raises(ValidationError, match="surface_sample"):
                resolve_well_workspace(build(), compiled=compiled)
        assert spy == []

    def test_a_well_with_a_thp_limit_and_no_surface_sample_raises_as_one_at_a_time_does(
        self, spy: list
    ) -> None:
        def build() -> Well:
            return make_well(
                kind="producer", correlation="beggs_and_brill", limits=[THPLimit(min_value=300.0)]
            )

        for compiled in (False, True):
            with pytest.raises(ValidationError):
                resolve_well_workspace(build(), compiled=compiled)

    def test_the_tubing_head_pressure_of_a_stopped_flow_is_reported_as_one_at_a_time_reports_it(
        self, spy: list
    ) -> None:
        def build() -> Well:
            well = make_well(
                kind="producer", correlation="beggs_and_brill", surface_sample=SURFACE
            )
            set_control(well, ProducerControlModeTag.OIL_RATE, target_rate=0.0)
            return well

        check_same_as_one_at_a_time(build, spy)

    @pytest.mark.parametrize("shut_connection", [0, 1, 2])
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_with_a_shut_connection_matches_the_reference_bit_for_bit(
        self, kind: str, shut_connection: int, spy: list
    ) -> None:
        def build() -> Well:
            well = make_well(kind=kind, correlation="beggs_and_brill")
            well.system.perforations.completion_statuses[shut_connection] = 0
            return well

        fluids = make_connection_fluids(count=2)
        expected = reference_workspace(build(), fluids=fluids)
        spy.clear()
        actual = resolve_well_workspace(build(), compiled=True, fluids=fluids)
        assert spy == []
        for field in FIELDS:
            np.testing.assert_array_equal(
                getattr(actual, field), getattr(expected, field), err_msg=field
            )

    def test_a_well_that_cannot_converge_raises_the_error_naming_it_and_keeps_its_last_results(
        self, spy: list
    ) -> None:
        from bores.errors import WellConvergenceError

        well = make_well(kind="producer", correlation="beggs_and_brill")
        well.spec = attrs.evolve(
            well.spec, maximum_well_iterations=1, well_convergence_tolerance=1e-14
        )
        with pytest.raises(WellConvergenceError, match="Well 'W'"):
            resolve_well_workspace(well, compiled=True)
        assert spy == []
        assert well.workspace.statuses[0] >= FIRST_FAILURE_CODE

    @pytest.mark.parametrize(
        ("bhp_cap", "rate_fraction"),
        [(4200.0, 0.5), (4400.0, 0.9), (4100.0, 0.3)],
        ids=["both_bind", "bhp_cap_looser", "rate_cap_tighter"],
    )
    def test_an_injector_held_by_two_limits_follows_the_one_that_allows_less(
        self, bhp_cap: Number, rate_fraction: Number, spy: list
    ) -> None:
        water_rate = rate_of("injector", "surface_water_rates", injected=FluidPhase.WATER)

        def build() -> Well:
            return make_well(
                kind="injector",
                correlation="beggs_and_brill",
                injected=FluidPhase.WATER,
                limits=[
                    BHPLimit(max_value=bhp_cap),
                    RateLimit(quantity=RateQuantity.WATER, max_value=rate_fraction * water_rate),
                ],
            )

        assert check_same_as_one_at_a_time(build, spy) == []
        workspace = resolve_well_workspace(build(), compiled=True)
        assert float(workspace.bhps[0]) <= bhp_cap + 1e-6
        assert float(workspace.surface_water_rates[0]) <= rate_fraction * water_rate * 1.001

    @pytest.mark.parametrize(
        "quantity", [RateQuantity.GAS, RateQuantity.WATER, RateQuantity.RESERVOIR], ids=str
    )
    def test_a_rate_limit_that_does_not_bind_leaves_the_nominal_resolution(
        self, quantity: RateQuantity, spy: list
    ) -> None:
        def build() -> Well:
            return make_well(
                kind="producer",
                correlation="beggs_and_brill",
                d_factor=3e-6,
                limits=[RateLimit(quantity=quantity, max_value=1e15)],
            )

        assert check_same_as_one_at_a_time(build, spy) == []

    @pytest.mark.parametrize("chunk_size", [0, 1, 2, 5])
    def test_a_mixed_pass_of_many_wells_matches_for_every_chunk_size(
        self, chunk_size: int, spy: list
    ) -> None:
        calibration = resolve_mixed(compiled=False)
        targets = (float(calibration.surface_oil_rates[0]), float(calibration.thps[0]))
        expected = resolve_mixed(compiled=False, targets=targets)
        spy.clear()
        actual = resolve_mixed(compiled=True, chunk_size=chunk_size, targets=targets)
        assert_same(actual, expected)
        assert spy == []
        assert np.isfinite(actual.bhps).all()


class TestFailures:
    """A well that cannot be resolved is raised once every other well is written."""

    @staticmethod
    def resolve_with_a_bad_well(*, bad_rows: tuple[int, ...]) -> tuple[WellsWorkspace, str]:
        system, workspace = make_mixed_wells(n_wells=6)
        good = make_connection_fluids(count=3)
        bad = good._replace(pressures=np.full_like(good.pressures, np.nan))
        message = ""
        try:
            resolve_wells(
                compiled_system=system,
                workspace=workspace,
                spec=WellControlSpec(connection_pressure_mode=ConnectionPressureMode.UNIFORM_BHP),
                get_tubing_performance=lambda row: None,
                get_connection_fluids=lambda row: bad if row in bad_rows else good,
            )
        except WellConvergenceError as error:
            message = str(error)
        return workspace, message

    def test_the_wells_that_did_not_fail_are_written_as_if_no_well_had_failed(self) -> None:
        expected, message = self.resolve_with_a_bad_well(bad_rows=())
        assert message == ""
        actual, message = self.resolve_with_a_bad_well(bad_rows=(2,))
        assert "Well 'W2'" in message
        others = np.array([0, 1, 3, 4, 5])
        for field in ("bhps", "surface_oil_rates", "surface_water_rates", "surface_gas_rates"):
            np.testing.assert_array_equal(
                getattr(actual, field)[others], getattr(expected, field)[others], err_msg=field
            )
        assert actual.statuses[2] >= FIRST_FAILURE_CODE
        assert (actual.statuses[others] < FIRST_FAILURE_CODE).all()

    def test_every_failed_well_is_listed_in_the_order_of_its_row(self) -> None:
        _, message = self.resolve_with_a_bad_well(bad_rows=(1, 4))
        assert message.index("Well 'W1'") < message.index("Well 'W4'")
        assert "1 other well(s) failed too" in message

    def test_the_failure_of_a_well_does_not_leave_its_results_stale_as_if_resolved(self) -> None:
        _, _ = self.resolve_with_a_bad_well(bad_rows=(0,))
        workspace, _ = self.resolve_with_a_bad_well(bad_rows=(0, 1))
        assert (workspace.statuses[[0, 1]] >= FIRST_FAILURE_CODE).all()


def pressure_mode(correlation: str | None) -> ConnectionPressureMode:
    return ConnectionPressureMode.HELD_HEADS if correlation else ConnectionPressureMode.UNIFORM_BHP


class TestRateSearchFromTheLastSolve:
    """A well resolved again starts its rate search where it ended, and gets the same answer."""

    @staticmethod
    def resolve_again(build: Callable[[], Well], target: Number, mode: typing.Any) -> tuple:
        """The well resolved at its first target, then at `target`, and the same well at `target` fresh."""
        warm = build()
        set_control(warm, mode, target_rate=1.3 * target)
        resolve_well_workspace(warm, compiled=True)
        set_control(warm, mode, target_rate=target)
        resolve_well_workspace(warm, compiled=True)
        fresh = build()
        set_control(fresh, mode, target_rate=target)
        reference_workspace(fresh)
        return warm.workspace, fresh.workspace

    @pytest.mark.parametrize("correlation", ["beggs_and_brill", "homogeneous", None])
    @pytest.mark.parametrize(("mode", "fields"), PRODUCER_MODES[:3])
    def test_a_producer_whose_target_moved_gets_the_answer_of_a_fresh_search(
        self,
        mode: ProducerControlModeTag,
        fields: tuple[str, ...],
        correlation: str | None,
    ) -> None:
        def build() -> Well:
            return make_well(
                kind="producer", correlation=correlation, mode=pressure_mode(correlation)
            )

        reference = resolve_well_workspace(build(), compiled=False)
        target = 0.9 * sum(float(getattr(reference, field)[0]) for field in fields)
        warm, fresh = self.resolve_again(build, target, mode)
        np.testing.assert_allclose(warm.bhps, fresh.bhps, rtol=1e-4)
        for field in fields:
            np.testing.assert_allclose(getattr(warm, field), getattr(fresh, field), rtol=1e-4)

    @pytest.mark.parametrize("correlation", ["beggs_and_brill", None])
    def test_an_injector_whose_target_moved_gets_the_answer_of_a_fresh_search(
        self, correlation: str | None
    ) -> None:
        def build() -> Well:
            return make_well(
                kind="injector",
                correlation=correlation,
                mode=pressure_mode(correlation),
                injected=FluidPhase.WATER,
            )

        mode = InjectorControlModeTag.RATE
        reference = resolve_well_workspace(build(), compiled=False)
        target = 0.8 * float(reference.surface_water_rates[0])
        warm, fresh = self.resolve_again(build, target, mode)
        np.testing.assert_allclose(warm.bhps, fresh.bhps, rtol=1e-4)
        np.testing.assert_allclose(warm.surface_water_rates, fresh.surface_water_rates, rtol=1e-4)

    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_held_to_its_only_bhp_limit_stays_there_when_its_target_is_out_of_reach(
        self, kind: str
    ) -> None:
        if kind == "producer":
            limits, mode, bound = (
                [BHPLimit(min_value=1200.0)],
                ProducerControlModeTag.OIL_RATE,
                1200.0,
            )
        else:
            limits, mode, bound = [BHPLimit(max_value=4200.0)], InjectorControlModeTag.RATE, 4200.0

        def build() -> Well:
            return make_well(
                kind=kind,
                correlation="beggs_and_brill",
                injected=FluidPhase.WATER,
                limits=limits,
            )

        warm = build()
        set_control(warm, mode, target_rate=1e9)
        resolve_well_workspace(warm, compiled=True)
        held = int(warm.workspace.active_limit_rows[0])
        resolve_well_workspace(warm, compiled=True)
        fresh = build()
        set_control(fresh, mode, target_rate=1e9)
        reference_workspace(fresh)
        assert held >= 0
        assert int(warm.workspace.active_limit_rows[0]) == held
        assert float(warm.workspace.bhps[0]) == pytest.approx(bound)
        assert_same(warm.workspace, fresh.workspace)

    def test_a_well_held_to_its_limit_leaves_it_once_its_target_is_in_reach(self) -> None:
        well = make_well(
            kind="producer",
            correlation=None,
            mode=ConnectionPressureMode.UNIFORM_BHP,
            limits=[BHPLimit(min_value=1200.0)],
        )
        set_control(well, ProducerControlModeTag.OIL_RATE, target_rate=1e9)
        resolve_well_workspace(well, compiled=True)
        assert int(well.workspace.active_limit_rows[0]) >= 0
        reference = resolve_well_workspace(
            make_well(
                kind="producer",
                correlation=None,
                mode=ConnectionPressureMode.UNIFORM_BHP,
                bhp=1300.0,
            ),
            compiled=False,
        )
        set_control(
            well,
            ProducerControlModeTag.OIL_RATE,
            target_rate=float(reference.surface_oil_rates[0]),
        )
        resolve_well_workspace(well, compiled=True)
        assert int(well.workspace.active_limit_rows[0]) < 0
        assert float(well.workspace.bhps[0]) == pytest.approx(1300.0, rel=1e-4)


class TestReferenceDepthBelowTheConnections:
    """A producer whose datum is below its connections needs a BHP above its cell pressures."""

    def make_producer(self, *, mode: ConnectionPressureMode) -> Well:
        return make_well(
            kind="producer", correlation=None, mode=mode, reference_depth=1500.0, bhp=3300.0
        )

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    def test_a_rate_target_that_needs_a_bhp_above_the_cell_pressures_is_reached(
        self, compiled: bool, spy: list
    ) -> None:
        mode = ConnectionPressureMode.HELD_HEADS
        reference = self.make_producer(mode=mode)
        reached = resolve_well_workspace(reference, compiled=False)
        target = float(reached.surface_oil_rates[0])
        well = self.make_producer(mode=mode)
        set_control(well, ProducerControlModeTag.OIL_RATE, target)
        spy.clear()
        workspace = resolve_well_workspace(well, compiled=compiled)
        assert spy == ([] if compiled else [0])
        assert float(workspace.surface_oil_rates[0]) == pytest.approx(target, rel=1e-4)
        assert np.isfinite(float(workspace.bhps[0]))

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    def test_a_datum_below_the_connections_gives_the_same_bhp_in_both_paths(
        self, compiled: bool
    ) -> None:
        mode = ConnectionPressureMode.HELD_HEADS
        target = float(
            resolve_well_workspace(
                self.make_producer(mode=mode), compiled=False
            ).surface_oil_rates[0]
        )
        well = self.make_producer(mode=mode)
        set_control(well, ProducerControlModeTag.OIL_RATE, target)
        expected_well = self.make_producer(mode=mode)
        set_control(expected_well, ProducerControlModeTag.OIL_RATE, target)
        expected = reference_workspace(expected_well)
        assert_same(resolve_well_workspace(well, compiled=compiled), expected)


@pytest.fixture(scope="module")
def tubing_fluids() -> TubingFluidTable:
    from bores.deck import DeckFile
    from bores.simulation.case.deck import load_case

    case = load_case(
        DeckFile.from_file("data/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    return build_tubing_fluid_table(
        pvt_tables=case.model.fluid.pvt.regions[1].tables,
        temperature=200.0,
        gas_liquid_surface_tension=20.0,
    )


def make_vfp_well(
    *,
    kind: str,
    datum_depth: Number = 75.0,
    artificial_lift_quantity: Number = 0.0,
    lifts: tuple[Number, ...] = (0.0,),
    **options: typing.Any,
) -> Well:
    """A well whose tubing is a VFP table, with the table's datum depth as chosen."""
    well = Well(
        kind=kind,
        n=3,
        bhp=options.pop("bhp", 1000.0 if kind == "producer" else 4500.0),
        mode=ConnectionPressureMode.HELD_HEADS,
        tubing=make_vfp_tables(datum_depth=datum_depth, artificial_lift_quantities=lifts),
        dtype=get_compute_dtype(),
        **options,
    )
    well.system.controls.vfp_table_numbers[0] = 3 if kind == "producer" else 4
    well.system.controls.artificial_lift_quantities[0] = artificial_lift_quantity
    return well


def make_table_well(
    *,
    kind: str,
    correlation: str,
    tubing_fluids: TubingFluidTable,
    use_tubing_fluid_table: bool,
    **options: typing.Any,
) -> Well:
    """A well whose correlation has a tubing fluid table, and no surface sample."""
    well = make_well(kind=kind, correlation=correlation, **options)
    well.tubing = CORRELATIONS[correlation](
        tubing_inner_diameter=0.25,
        tubing_fluid_table=tubing_fluids,
        use_tubing_fluid_table=use_tubing_fluid_table,
    )
    return well


def set_thp_control(well: Well, *, kind: str, target_thp: Number) -> Well:
    tag = ProducerControlModeTag.THP if kind == "producer" else InjectorControlModeTag.THP
    well.system.controls.control_modes[0] = tag
    well.system.controls.target_thps[0] = target_thp
    return well


class TestCompiledVfpWells:
    """A well with a VFP table is resolved in the compiled pass as one at a time resolves it."""

    DATUMS: typing.ClassVar[list[float]] = [75.0, 2000.0, 30.0]
    """A datum depth equal to the reference depth, below it and above it."""

    @pytest.mark.parametrize("datum_depth", DATUMS)
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_under_bhp_control_matches_and_reports_its_thp(
        self, kind: str, datum_depth: Number, spy: list
    ) -> None:
        taken_by_python = check_same_as_one_at_a_time(
            lambda: make_vfp_well(kind=kind, datum_depth=datum_depth), spy
        )
        assert taken_by_python == []
        thp = resolve_well_workspace(
            make_vfp_well(kind=kind, datum_depth=datum_depth), compiled=True
        ).thps[0]
        assert np.isfinite(thp)

    @pytest.mark.parametrize("artificial_lift_quantity", [0.0, 30.0])
    def test_the_artificial_lift_quantity_of_the_well_is_read(
        self, artificial_lift_quantity: Number, spy: list
    ) -> None:
        def build() -> Well:
            return make_vfp_well(
                kind="producer",
                lifts=(0.0, 50.0),
                artificial_lift_quantity=artificial_lift_quantity,
            )

        assert check_same_as_one_at_a_time(build, spy) == []
        assert (
            resolve_well_workspace(build(), compiled=True).thps[0]
            != resolve_well_workspace(
                make_vfp_well(kind="producer", lifts=(0.0, 50.0), artificial_lift_quantity=50.0),
                compiled=True,
            ).thps[0]
            or artificial_lift_quantity == 50.0
        )

    @pytest.mark.parametrize("datum_depth", DATUMS)
    @pytest.mark.parametrize(
        ("kind", "mode", "field"),
        [
            ("producer", ProducerControlModeTag.OIL_RATE, "surface_oil_rates"),
            ("producer", ProducerControlModeTag.LIQUID_RATE, "surface_oil_rates"),
            ("injector", InjectorControlModeTag.RATE, "surface_water_rates"),
        ],
    )
    def test_a_well_under_rate_control_matches_and_hits_its_target(
        self,
        kind: str,
        mode: ProducerControlModeTag | InjectorControlModeTag,
        field: str,
        datum_depth: Number,
        spy: list,
    ) -> None:
        reference = make_vfp_well(kind=kind, datum_depth=datum_depth)
        target = 0.9 * float(getattr(resolve_well_workspace(reference, compiled=False), field)[0])

        def build() -> Well:
            well = make_vfp_well(kind=kind, datum_depth=datum_depth)
            set_control(well, mode, target_rate=target)
            return well

        assert check_same_as_one_at_a_time(build, spy) == []

    @pytest.mark.parametrize("datum_depth", DATUMS)
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_held_to_its_thp_matches_and_a_producer_recovers_its_bhp(
        self, kind: str, datum_depth: Number, spy: list
    ) -> None:
        reached = resolve_well_workspace(
            make_vfp_well(kind=kind, datum_depth=datum_depth), compiled=False
        )
        target = float(reached.thps[0])

        def build() -> Well:
            return set_thp_control(
                make_vfp_well(kind=kind, datum_depth=datum_depth), kind=kind, target_thp=target
            )

        assert check_same_as_one_at_a_time(build, spy) == []
        if kind == "producer":
            # An injector's tubing head pressure falls as its rate rises with the pressure, so
            # many pressures give one tubing head pressure and only the match is checked
            assert float(resolve_well_workspace(build(), compiled=True).bhps[0]) == pytest.approx(
                float(reached.bhps[0]), rel=5e-3
            )

    @pytest.mark.parametrize("datum_depth", [75.0, 2000.0])
    @pytest.mark.parametrize(
        "case", ["producer_floor_binds", "producer_floor_loose", "injector_cap_binds"]
    )
    def test_a_well_with_a_thp_limit_matches(
        self, case: str, datum_depth: Number, spy: list
    ) -> None:
        kind = "producer" if case.startswith("producer") else "injector"
        nominal = float(
            resolve_well_workspace(
                make_vfp_well(kind=kind, datum_depth=datum_depth), compiled=False
            ).thps[0]
        )
        limit = {
            "producer_floor_binds": THPLimit(min_value=nominal + 150.0),
            "producer_floor_loose": THPLimit(min_value=nominal - 150.0),
            "injector_cap_binds": THPLimit(max_value=nominal - 150.0),
        }[case]
        assert (
            check_same_as_one_at_a_time(
                lambda: make_vfp_well(kind=kind, datum_depth=datum_depth, limits=[limit]), spy
            )
            == []
        )

    def test_a_table_that_warns_on_extrapolation_matches_the_reference(self, spy: list) -> None:
        def build() -> Well:
            well = make_vfp_well(kind="producer")
            well.tubing = type(well.tubing)(
                producers={3: make_vfp_table(warn_on_extrapolation=True)}
            )
            return well

        assert check_same_as_one_at_a_time(build, spy) == []


class TestCompiledTubingFluidTableWells:
    """A correlation with a tubing fluid table is resolved in the compiled pass."""

    @pytest.mark.parametrize("use_tubing_fluid_table", [False, True])
    @pytest.mark.parametrize("correlation", ["beggs_and_brill", "gray", "homogeneous"])
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_under_bhp_control_matches_with_no_surface_sample(
        self,
        kind: str,
        correlation: str,
        use_tubing_fluid_table: bool,
        tubing_fluids: TubingFluidTable,
        spy: list,
    ) -> None:
        def build() -> Well:
            return make_table_well(
                kind=kind,
                correlation=correlation,
                tubing_fluids=tubing_fluids,
                use_tubing_fluid_table=use_tubing_fluid_table,
            )

        assert check_same_as_one_at_a_time(build, spy) == []
        assert np.isfinite(resolve_well_workspace(build(), compiled=True).thps[0])

    @pytest.mark.parametrize("use_tubing_fluid_table", [False, True])
    @pytest.mark.parametrize("correlation", ["hagedorn_brown", "woldesemayat_ghajar"])
    def test_a_well_under_rate_control_matches(
        self,
        correlation: str,
        use_tubing_fluid_table: bool,
        tubing_fluids: TubingFluidTable,
        spy: list,
    ) -> None:
        def build() -> Well:
            well = make_table_well(
                kind="producer",
                correlation=correlation,
                tubing_fluids=tubing_fluids,
                use_tubing_fluid_table=use_tubing_fluid_table,
            )
            return well

        target = 0.9 * float(resolve_well_workspace(build(), compiled=False).surface_oil_rates[0])

        def build_with_target() -> Well:
            well = build()
            set_control(well, ProducerControlModeTag.OIL_RATE, target_rate=target)
            return well

        assert check_same_as_one_at_a_time(build_with_target, spy) == []

    @pytest.mark.parametrize("use_tubing_fluid_table", [False, True])
    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_well_held_to_its_thp_matches_with_no_surface_sample(
        self, kind: str, use_tubing_fluid_table: bool, tubing_fluids: TubingFluidTable, spy: list
    ) -> None:
        def build() -> Well:
            return make_table_well(
                kind=kind,
                correlation="beggs_and_brill",
                tubing_fluids=tubing_fluids,
                use_tubing_fluid_table=use_tubing_fluid_table,
            )

        target = float(resolve_well_workspace(build(), compiled=False).thps[0])
        assert (
            check_same_as_one_at_a_time(
                lambda: set_thp_control(build(), kind=kind, target_thp=target), spy
            )
            == []
        )

    def test_a_well_with_a_thp_limit_matches(
        self, tubing_fluids: TubingFluidTable, spy: list
    ) -> None:
        def build(limits: typing.Any = None) -> Well:
            return make_table_well(
                kind="producer",
                correlation="gray",
                tubing_fluids=tubing_fluids,
                use_tubing_fluid_table=True,
                limits=limits,
            )

        nominal = float(resolve_well_workspace(build(), compiled=False).thps[0])
        assert (
            check_same_as_one_at_a_time(
                lambda: build(limits=[THPLimit(min_value=nominal + 100.0)]), spy
            )
            == []
        )


class TestCompiledMixedTubing:
    """Wells with every kind of tubing are resolved together in one compiled pass."""

    def test_wells_with_a_correlation_a_vfp_table_and_a_tubing_fluid_table_match(
        self, tubing_fluids: TubingFluidTable, spy: list
    ) -> None:
        system, _ = make_mixed_wells(n_wells=4)
        n_wells = len(system.names)
        correlation = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        with_table = beggs_and_brill_wellbore(
            tubing_inner_diameter=0.25,
            tubing_fluid_table=tubing_fluids,
            use_tubing_fluid_table=True,
        )
        tables = make_vfp_tables(datum_depth=2000.0)
        controls = system.controls
        controls.vfp_table_numbers[1] = 3
        controls.control_modes[0] = ProducerControlModeTag.OIL_RATE
        controls.target_rates[0] = 500.0
        tubing = {0: correlation, 1: tables, 2: with_table, 3: tables}
        # The last well's table warns on extrapolation
        tables_that_warn = type(tables)(producers={3: make_vfp_table(warn_on_extrapolation=True)})
        tubing[3] = tables_that_warn
        controls.vfp_table_numbers[3] = 3

        def resolve(*, compiled: bool) -> WellsWorkspace:
            from bores.wells.workspace import build_wells_workspace

            fresh = build_wells_workspace(
                n_wells=n_wells,
                n_connections=len(system.perforations.well_indices),
                well_offsets=system.perforations.well_offsets,
            )
            spec = WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS)
            (resolve_wells if compiled else resolve_wells_by_reference)(
                compiled_system=system,
                workspace=fresh,
                spec=spec,
                get_tubing_performance=lambda row: tubing[row],
                get_connection_fluids=lambda row: make_connection_fluids(count=3),
                get_surface_sample=lambda row: SURFACE,
            )
            return fresh

        expected = resolve(compiled=False)
        record_golden(source="resolve", fields=get_workspace_fields(expected))
        spy.clear()
        actual = resolve(compiled=True)
        assert spy == []
        assert_same(actual, expected)
