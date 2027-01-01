"""Tests for `bores.wells.summary`: well and field summary vectors."""

import types
import typing

import numpy as np
import pytest

from bores.errors import SummaryError, ValidationError
from bores.schedule.base import ScheduleContext
from bores.simulation.case.workspace import SimulationWorkspace
from bores.types import Number, UnitSystem
from bores.wells import summary as well_summary
from bores.wells.runtime.compile import InjectorControlModeTag, ProducerControlModeTag, WellKind
from bores.wells.runtime.workspace import (
    WellsWorkspace,
    accumulate_well_volumes,
    add_step_volumes,
    build_wells_workspace,
)

NAMES = ("P1", "P2", "I1")
"""Two producers and an injector, in compiled-row order."""

FIRST_STEP = 10.0
SECOND_STEP = 5.0
ELAPSED = FIRST_STEP + SECOND_STEP
"""Two accepted steps, so cumulative volumes are the rates times `ELAPSED`."""

# Every phase of every well has its own rate, so a vector wired to the wrong array or the wrong
# kind of well reads the wrong number.
OIL_RATES = (1000.0, 500.0, 7.0)
WATER_RATES = (400.0, 100.0, 1200.0)
GAS_RATES = (5e5, 1e5, 3e6)

WELL_EXPECTED: dict[str, tuple[Number, Number, Number]] = {
    # Production vectors read zero for the injector.
    "WOPR": (1000.0, 500.0, 0.0),
    "WWPR": (400.0, 100.0, 0.0),
    "WGPR": (5e5, 1e5, 0.0),
    "WLPR": (1400.0, 600.0, 0.0),
    "WWCT": (400.0 / 1400.0, 100.0 / 600.0, 0.0),
    "WGOR": (500.0, 200.0, 0.0),
    "WOPT": (1000.0 * ELAPSED, 500.0 * ELAPSED, 0.0),
    "WWPT": (400.0 * ELAPSED, 100.0 * ELAPSED, 0.0),
    "WGPT": (5e5 * ELAPSED, 1e5 * ELAPSED, 0.0),
    # Injection vectors read zero for the producers.
    "WWIR": (0.0, 0.0, 1200.0),
    "WOIR": (0.0, 0.0, 7.0),
    "WGIR": (0.0, 0.0, 3e6),
    "WWIT": (0.0, 0.0, 1200.0 * ELAPSED),
    "WOIT": (0.0, 0.0, 7.0 * ELAPSED),
    "WGIT": (0.0, 0.0, 3e6 * ELAPSED),
    # Pressures belong to every kind of well, and `NaN` means it was not computed.
    "WBHP": (2500.0, 2400.0, 4000.0),
    "WTHP": (800.0, np.nan, 1500.0),
}

FIELD_EXPECTED: dict[str, Number] = {
    "FOPR": 1500.0,
    "FWPR": 500.0,
    "FGPR": 6e5,
    "FLPR": 2000.0,
    "FWCT": 500.0 / 2000.0,
    "FGOR": 6e5 / 1500.0,
    "FOPT": 1500.0 * ELAPSED,
    "FWPT": 500.0 * ELAPSED,
    "FGPT": 6e5 * ELAPSED,
    "FWIR": 1200.0,
    "FOIR": 7.0,
    "FGIR": 3e6,
    "FWIT": 1200.0 * ELAPSED,
    "FOIT": 7.0 * ELAPSED,
    "FGIT": 3e6 * ELAPSED,
}


class Run(typing.NamedTuple):
    """A model with three wells, the workspace holding their results, and a context carrying it."""

    model: types.SimpleNamespace
    context: ScheduleContext
    wells: types.SimpleNamespace
    results: WellsWorkspace


def build_run() -> Run:
    rows = {name: row for row, name in enumerate(NAMES)}
    wells = types.SimpleNamespace(
        names=NAMES,
        well_kinds=np.array([WellKind.PRODUCER, WellKind.PRODUCER, WellKind.INJECTOR], np.int32),
        schedule_statuses=np.ones(3, dtype=np.int32),
        controls=types.SimpleNamespace(
            control_modes=np.array(
                [
                    ProducerControlModeTag.OIL_RATE,
                    ProducerControlModeTag.BHP,
                    InjectorControlModeTag.RATE,
                ],
                dtype=np.int32,
            )
        ),
        well_row=lambda *, name: rows[name],
    )
    results = build_wells_workspace(n_wells=3, n_connections=3)
    results.surface_oil_rates[:] = OIL_RATES
    results.surface_water_rates[:] = WATER_RATES
    results.surface_gas_rates[:] = GAS_RATES
    results.bhps[:] = [2500.0, 2400.0, 4000.0]
    results.thps[:] = [800.0, np.nan, 1500.0]
    accumulate_well_volumes(workspace=results, step_size=FIRST_STEP)
    accumulate_well_volumes(workspace=results, step_size=SECOND_STEP)
    workspace = SimulationWorkspace(
        reservoir=None,  # type: ignore[arg-type]
        physics=None,  # type: ignore[arg-type]
        transmissibilities=None,  # type: ignore[arg-type]
        wells=results,
        hysteresis=None,
        aquifers=None,
        salinity=None,
    )
    context = ScheduleContext(time=ELAPSED, extra={"workspace": workspace})
    model = types.SimpleNamespace(wells=wells, unit_system=UnitSystem.FIELD)
    return Run(model=model, context=context, wells=wells, results=results)


@pytest.fixture
def run() -> Run:
    return build_run()


def read(vector: typing.Callable[..., Number], run: Run) -> Number:
    return vector(run.model, run.context)


class TestDivide:
    """A ratio with nothing to divide by reads zero."""

    def test_a_zero_denominator_gives_zero(self) -> None:
        assert well_summary.divide(numerator=5.0, denominator=0.0) == 0.0

    def test_otherwise_it_divides(self) -> None:
        assert well_summary.divide(numerator=6.0, denominator=4.0) == 1.5


class TestWellVectors:
    """Every per-well mnemonic reads its own quantity for each well, and zero for the wrong kind."""

    @pytest.mark.parametrize(
        ("mnemonic", "well_name", "expected"),
        [
            pytest.param(mnemonic, name, value, id=f"{mnemonic}-{name}")
            for mnemonic, values in WELL_EXPECTED.items()
            for name, value in zip(NAMES, values, strict=True)
        ],
    )
    def test_reads_the_quantity_for_that_well(
        self, run: Run, mnemonic: str, well_name: str, expected: Number
    ) -> None:
        vector = getattr(well_summary, mnemonic)(well_name=well_name)
        assert read(vector, run) == pytest.approx(expected, nan_ok=True)

    @pytest.mark.parametrize("mnemonic", list(WELL_EXPECTED))
    def test_the_key_is_the_mnemonic_and_the_well(self, mnemonic: str) -> None:
        assert getattr(well_summary, mnemonic)(well_name="P1").key == f"{mnemonic}:P1"

    def test_an_unknown_well_is_an_error(self, run: Run) -> None:
        with pytest.raises(KeyError):
            read(well_summary.WOPR(well_name="NOPE"), run)

    def test_a_model_without_wells_is_an_error(self, run: Run) -> None:
        run.model.wells = None
        with pytest.raises(ValidationError, match="no compiled wells"):
            read(well_summary.WOPR(well_name="P1"), run)

    def test_a_context_without_the_workspace_is_an_error(self, run: Run) -> None:
        with pytest.raises(SummaryError, match="workspace"):
            well_summary.WOPR(well_name="P1")(run.model, ScheduleContext(time=1.0))


class TestFieldVectors:
    """Every field mnemonic totals its wells of the right kind."""

    @pytest.mark.parametrize(("mnemonic", "expected"), list(FIELD_EXPECTED.items()))
    def test_totals_the_wells_of_its_kind(self, run: Run, mnemonic: str, expected: Number) -> None:
        assert read(getattr(well_summary, mnemonic)(), run) == pytest.approx(expected)

    @pytest.mark.parametrize("mnemonic", list(FIELD_EXPECTED))
    def test_the_key_is_the_mnemonic(self, mnemonic: str) -> None:
        assert getattr(well_summary, mnemonic)().key == mnemonic

    @pytest.mark.parametrize("mnemonic", list(FIELD_EXPECTED))
    def test_a_model_without_wells_totals_zero(self, run: Run, mnemonic: str) -> None:
        run.model.wells = None
        assert read(getattr(well_summary, mnemonic)(), run) == 0.0

    def test_the_field_is_the_sum_of_its_wells(self, run: Run) -> None:
        per_well = sum(read(well_summary.WOPR(well_name=name), run) for name in NAMES)
        assert read(well_summary.FOPR(), run) == pytest.approx(per_well)


class TestNothingToDivideBy:
    """Ratios and cuts read zero, not an error or a `NaN`, when there is no liquid or oil."""

    @pytest.fixture
    def dry(self, run: Run) -> Run:
        run.results.surface_oil_rates[:2] = 0.0
        run.results.surface_water_rates[:2] = 0.0
        return run

    @pytest.mark.parametrize("mnemonic", ["FWCT", "FGOR", "FLPR"])
    def test_field(self, dry: Run, mnemonic: str) -> None:
        assert read(getattr(well_summary, mnemonic)(), dry) == 0.0

    @pytest.mark.parametrize("mnemonic", ["WWCT", "WGOR", "WLPR"])
    def test_well(self, dry: Run, mnemonic: str) -> None:
        assert read(getattr(well_summary, mnemonic)(well_name="P1"), dry) == 0.0

    def test_a_well_with_water_and_no_oil_has_a_water_cut_of_one_and_no_gas_oil_ratio(
        self, run: Run
    ) -> None:
        run.results.surface_oil_rates[0] = 0.0
        assert read(well_summary.WWCT(well_name="P1"), run) == pytest.approx(1.0)
        assert read(well_summary.WGOR(well_name="P1"), run) == 0.0


class TestWellsThatHaveNotResolved:
    """A rate that is `NaN` is an error for a well that should be flowing, and zero for one that should not."""

    @pytest.fixture
    def unresolved(self, run: Run) -> Run:
        for rates in (
            run.results.surface_oil_rates,
            run.results.surface_water_rates,
            run.results.surface_gas_rates,
        ):
            rates[0] = np.nan
        return run

    @pytest.mark.parametrize("mnemonic", ["WOPR", "WWPR", "WGPR", "WLPR", "WWCT", "WGOR"])
    def test_a_rate_vector_of_a_well_in_effect_with_a_control_is_an_error(
        self, unresolved: Run, mnemonic: str
    ) -> None:
        with pytest.raises(SummaryError, match="not resolved"):
            read(getattr(well_summary, mnemonic)(well_name="P1"), unresolved)

    @pytest.mark.parametrize("mnemonic", ["FOPR", "FWPR", "FGPR", "FLPR", "FWCT", "FGOR"])
    def test_a_field_rate_that_counts_the_well_is_an_error(
        self, unresolved: Run, mnemonic: str
    ) -> None:
        with pytest.raises(SummaryError, match=r"P1.*no value"):
            read(getattr(well_summary, mnemonic)(), unresolved)

    def test_an_injection_vector_ignores_an_unresolved_producer(self, unresolved: Run) -> None:
        assert read(well_summary.FWIR(), unresolved) == pytest.approx(1200.0)

    def test_a_well_not_yet_in_effect_reads_zero(self, unresolved: Run) -> None:
        unresolved.wells.schedule_statuses[0] = 0
        assert read(well_summary.WOPR(well_name="P1"), unresolved) == 0.0
        assert read(well_summary.FOPR(), unresolved) == pytest.approx(500.0)

    def test_a_well_without_a_control_reads_zero(self, unresolved: Run) -> None:
        unresolved.wells.controls.control_modes[0] = ProducerControlModeTag.UNSET
        assert read(well_summary.WOPR(well_name="P1"), unresolved) == 0.0
        assert read(well_summary.FOPR(), unresolved) == pytest.approx(500.0)

    def test_an_injector_without_a_control_is_judged_by_the_injector_tags(self, run: Run) -> None:
        run.results.surface_water_rates[2] = np.nan
        with pytest.raises(SummaryError):
            read(well_summary.WWIR(well_name="I1"), run)
        run.wells.controls.control_modes[2] = InjectorControlModeTag.UNSET
        assert read(well_summary.WWIR(well_name="I1"), run) == 0.0

    def test_a_pressure_with_no_value_reads_nan_rather_than_failing(self, unresolved: Run) -> None:
        assert np.isnan(read(well_summary.WTHP(well_name="P2"), unresolved))

    def test_the_other_wells_are_unaffected(self, unresolved: Run) -> None:
        assert read(well_summary.WOPR(well_name="P2"), unresolved) == pytest.approx(500.0)

    def test_a_well_with_no_rate_yet_adds_nothing_to_its_cumulative_volume(self) -> None:
        results = build_wells_workspace(n_wells=2, n_connections=2)
        results.surface_oil_rates[:] = [np.nan, 10.0]
        accumulate_well_volumes(workspace=results, step_size=2.0)
        assert results.cumulative_oil_volumes[0] == 0.0
        assert results.cumulative_oil_volumes[1] == pytest.approx(20.0)


class TestStepVolumes:
    def test_what_is_left_of_a_zero_target_and_an_unsolved_rate_add_nothing(self) -> None:
        volumes = np.zeros(4)

        add_step_volumes(
            rates=np.array([3e-10, -3e-10, np.nan, -5.0]), volumes=volumes, step_size=10.0
        )

        np.testing.assert_array_equal(volumes, [0.0, 0.0, 0.0, -50.0])
