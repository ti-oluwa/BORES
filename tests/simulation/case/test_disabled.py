"""Tests for `bores.simulation.case.disabled`: a run that leaves parts of its case out."""

import attrs
import numpy as np
import pytest

from bores.errors import SimulationCaseError, ValidationError
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.reservoir.boundary.types import (
    ConstantFluxBoundary,
    ConstantPressureBoundary,
    ProductivityIndexBoundary,
)
from bores.schedule.base import Schedule
from bores.schedule.utils import at
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.checkpoint import RunCheckpoint
from bores.simulation.case.run import run_case
from bores.simulation.monitoring.observers import RunObserver
from bores.simulation.monitoring.reports import StepReport
from bores.wells.controls import WellTargetMode
from bores.wells.schedule import (
    ActivateWells,
    MultiplyConnectionFactors,
    OpenWells,
    SetWellTargets,
)
from tests.simulation.factories import build_disabled_case, drain
from tests.solvers.factories import make_aquifer, make_bounded_case, make_fresh_case

pytestmark = pytest.mark.integration

END = 8.0
WEST = make_aquifer(model="carter_tracy_bounded", initial_pressure=4600.0, strength=0.01)
EAST = make_aquifer(model="fetkovich", initial_pressure=4650.0, strength=0.01)


def build(*, sides: dict | None = None, schedule: Schedule | None = None) -> SimulationCase:
    """A five-spot with wells PROD and INJ and the aquifers given, short."""
    case, _ = make_bounded_case(
        name="layered_five_spot", sides=sides if sides is not None else {}, with_wells=True
    )
    return case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=END)
        ),
        schedule=schedule if schedule is not None else Schedule(items=()),
    )


class Rates(RunObserver):
    """Keeps the rates of every well at every accepted step."""

    def __init__(self) -> None:
        self.reports: list[StepReport] = []

    def on_step_accepted(self, report: StepReport) -> None:
        self.reports.append(report)


def finish(case: SimulationCase) -> dict[str, object]:
    """Runs a case to its end, and returns the final fields, the totals and the rates."""
    rates = Rates()
    last = None
    for update in run_case(case, yield_states=True, observers=[rates]):
        last = update
    assert last is not None and last.summary.ledger is not None
    return {
        "pressure": np.array(last.state.reservoir.pressure),
        "water": np.array(last.state.reservoir.water_saturation),
        "steps": last.summary.steps,
        "ledger": attrs.asdict(last.summary.ledger),
        "closure": max(abs(error) for error in last.summary.ledger.relative_error_after_residual),
        "rates": [
            {well.name: (well.oil_rate, well.water_rate, well.gas_rate) for well in r.wells}
            for r in rates.reports
        ],
    }


def flows_nothing(rates: tuple[float, ...]) -> bool:
    """Whether a well's rates say it is not flowing, which is `NaN` or zero."""
    return all(rate != rate or rate == 0.0 for rate in rates)


def assert_same(left: dict[str, object], right: dict[str, object]) -> None:
    np.testing.assert_array_equal(left["pressure"], right["pressure"])
    np.testing.assert_array_equal(left["water"], right["water"])
    assert left["steps"] == right["steps"]
    assert left["ledger"] == right["ledger"]


class TestAquifers:
    """A run without an aquifer is the run of a case that never had it."""

    def test_one_named_aquifer_leaves_the_other(self) -> None:
        both = build(sides={"west": WEST, "east": EAST}).disable(aquifers="west")
        assert_same(finish(both), finish(build(sides={"east": EAST})))

    def test_all_of_them_leave_a_case_without_aquifers(self) -> None:
        both = build(sides={"west": WEST, "east": EAST}).disable(aquifers=True)
        assert_same(finish(both), finish(build()))

    def test_the_kind_of_aquifers_is_all_of_them(self) -> None:
        both = build(sides={"west": WEST, "east": EAST}).disable(boundaries=["aquifers"])
        assert_same(finish(both), finish(build()))

    def test_every_boundary_condition_is_left_out_with_none_of_them_left(self) -> None:
        both = build(sides={"west": WEST, "east": EAST}).disable(boundaries=True)
        assert_same(finish(both), finish(build()))

    def test_the_case_it_came_from_is_not_changed(self) -> None:
        case = build(sides={"west": WEST})
        case.disable(aquifers=True)
        assert case.model.boundary_conditions.aquifer_names == ("west",)  # type: ignore[union-attr]
        assert case.runspec.disabled.is_empty


SIDES = {
    "west": ConstantPressureBoundary(pressure=4500.0),
    "east": ConstantFluxBoundary(flux=50.0),
    "north": ProductivityIndexBoundary(pressure_boundary=4600.0, productivity_index=2.0),
    "south": FetkovichAquifer(
        initial_pressure=4650.0,
        aquifer_productivity_index=50.0,
        initial_aquifer_water_volume=1e9,
        aquifer_compressibility=3e-6,
    ),
}


class TestKindsOfBoundary:
    """Leaving a kind out is building the case without the sides of that kind."""

    @pytest.mark.parametrize(
        ("kind", "side"),
        [
            ("constant_pressure", "west"),
            ("constant_flux", "east"),
            ("productivity_index", "north"),
            ("aquifers", "south"),
        ],
    )
    def test_the_run_is_that_of_a_case_without_the_sides_of_the_kind(
        self, kind: str, side: str
    ) -> None:
        kept = {name: condition for name, condition in SIDES.items() if name != side}
        assert_same(finish(build(sides=SIDES).disable(boundaries=kind)), finish(build(sides=kept)))

    def test_every_kind_is_the_case_without_boundary_conditions(self) -> None:
        assert_same(finish(build(sides=SIDES).disable(boundaries=True)), finish(build()))


class TestWells:
    def test_a_disabled_well_flows_nothing_and_the_ledger_closes(self) -> None:
        result = finish(build().disable(wells="INJ"))
        assert all(flows_nothing(rates["INJ"]) for rates in result["rates"])  # type: ignore[attr-defined]
        assert any(not flows_nothing(rates["PROD"]) for rates in result["rates"])  # type: ignore[attr-defined]
        assert result["closure"] < 1e-6

    def test_every_well_disabled_is_a_case_without_wells(self) -> None:
        without = build()
        without = without.update(model=without.model._replace(wells=None), source_model=None)
        assert_same(finish(build().disable(wells=True)), finish(without))

    def test_a_schedule_cannot_bring_a_disabled_well_back(self) -> None:
        activation = at(time=3.0, action=ActivateWells(well_names=("INJ",)))
        revived = build(schedule=Schedule(items=(activation,))).disable(wells="INJ")
        assert_same(finish(revived), finish(build().disable(wells="INJ")))


class TestConnections:
    def test_a_shut_layer_stays_shut_when_the_schedule_opens_the_wells_layers(self) -> None:
        nz = build().model.reservoir.grid.dimensions.nz  # type: ignore[attr-defined]
        opening = at(time=3.0, action=OpenWells(well_names=("PROD",), k1=1, k2=nz))
        with_opening = build(schedule=Schedule(items=(opening,))).disable(connections={"PROD": 1})
        assert_same(finish(with_opening), finish(build().disable(connections={"PROD": 1})))

    def test_shutting_a_layer_changes_the_run(self) -> None:
        shut, plain = finish(build().disable(connections={"PROD": 1})), finish(build())
        assert not np.array_equal(shut["pressure"], plain["pressure"])

    def test_all_connections_of_every_well_is_a_case_with_no_flow_at_the_wells(self) -> None:
        result = finish(build().disable(connections=True))
        assert all(
            flows_nothing(well_rates)
            for rates in result["rates"]  # type: ignore[attr-defined]
            for well_rates in rates.values()
        )


class TestSchedule:
    @staticmethod
    def build_scheduled(name: str = "cut") -> SimulationCase:
        item = at(
            time=3.0,
            action=SetWellTargets(
                well_names=("INJ",), control_mode=WellTargetMode.BHP, value=5200.0
            ),
            name=name,
        )
        return build(schedule=Schedule(items=(item,)))

    def test_a_named_item_is_dropped(self) -> None:
        assert_same(finish(self.build_scheduled().disable(schedule="cut")), finish(build()))

    def test_true_drops_every_item(self) -> None:
        assert_same(finish(self.build_scheduled().disable(schedule=True)), finish(build()))

    def test_an_item_that_stays_still_acts(self) -> None:
        other = at(
            time=5.0,
            action=MultiplyConnectionFactors(well_names=("PROD",), multiplier=0.5),
            name="other",
        )
        both = build(schedule=Schedule(items=(*self.build_scheduled().schedule.items, other)))

        def only_other() -> SimulationCase:
            return build(schedule=Schedule(items=(other,)))

        assert_same(finish(both.disable(schedule="cut")), finish(only_other()))
        assert not np.array_equal(finish(only_other())["pressure"], finish(build())["pressure"])


class TestNames:
    @pytest.mark.parametrize(
        ("choice", "expected"),
        [
            ({"wells": "inj"}, "Did you mean 'INJ'"),
            ({"aquifers": "north"}, "Valid names are \\['west'\\]"),
            ({"schedule": "nothing"}, "no schedule item 'nothing'"),
            ({"connections": {"ZZZ": 1}}, "no well in `connections` 'ZZZ'"),
        ],
    )
    def test_a_name_the_case_does_not_have_is_refused_with_the_valid_ones(
        self, choice: dict, expected: str
    ) -> None:
        with pytest.raises(ValidationError, match=expected):
            build(sides={"west": WEST}).disable(**choice)

    def test_a_disabled_set_put_on_the_run_spec_is_checked_when_the_case_is(self) -> None:
        case = build().update(
            runspec=lambda runspec: runspec.update(
                disabled=lambda disabled: attrs.evolve(disabled, wells=("NOPE",))
            )
        )
        with pytest.raises(ValidationError, match="NOPE"):
            case.validate()

    def test_disabling_twice_adds_up(self) -> None:
        disabled = build().disable(wells="INJ").disable(wells="PROD").runspec.disabled
        assert disabled.wells == ("INJ", "PROD")


class TestRestart:
    def checkpoint_of(self, case: SimulationCase) -> RunCheckpoint:
        for item in run_case(case):
            if item.steps == 2:
                assert item.capture_checkpoint is not None
                return item.capture_checkpoint()
        raise AssertionError("The run ended before step 2.")

    def test_a_restart_of_a_disabled_run_is_the_run_that_was_not_interrupted(self) -> None:
        def make() -> SimulationCase:
            return build(sides={"west": WEST, "east": EAST}).disable(aquifers="west", wells="INJ")

        whole = finish(make())
        checkpoint = self.checkpoint_of(make())
        last = None
        for update in run_case(make(), yield_states=True, restart=checkpoint):
            last = update
        assert last is not None
        np.testing.assert_array_equal(last.state.reservoir.pressure, whole["pressure"])

    def test_a_checkpoint_of_another_set_of_disabled_parts_is_refused(self) -> None:
        checkpoint = self.checkpoint_of(build(sides={"west": WEST}).disable(aquifers="west"))
        with pytest.raises(SimulationCaseError, match="disabled"):
            list(run_case(build(sides={"west": WEST}), restart=checkpoint))


class TestEnsemble:
    def test_a_member_that_disables_parts_runs_in_a_process(self) -> None:
        from bores.simulation.ensemble.base import Ensemble

        _, summary = drain(
            Ensemble([build_disabled_case], executor="process", worker_count=1, thread_count=1)
        )
        assert len(summary.finished) == 1


def build_group_case() -> SimulationCase:
    """SPE1 with a group `G1` of the producer held to an oil rate, short."""
    case, _, _ = make_fresh_case(name="three_phase_group_target")
    return case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=3.0)
        )
    )


class TestGroupControls:
    def test_a_group_whose_wells_are_all_disabled_runs_and_flows_nothing(self) -> None:
        result = finish(build_group_case().disable(wells=True))
        assert result["closure"] < 1e-6
        assert all(
            flows_nothing(well_rates)
            for rates in result["rates"]  # type: ignore[attr-defined]
            for well_rates in rates.values()
        )

    def test_a_group_with_some_wells_disabled_is_held_by_the_others(self) -> None:
        plain = finish(build_group_case())
        result = finish(build_group_case().disable(wells="INJ"))
        assert result["closure"] < 1e-6
        assert all(flows_nothing(rates["INJ"]) for rates in result["rates"])  # type: ignore[attr-defined]
        first = result["rates"][0]["PROD"][0]  # type: ignore[index]
        assert first == pytest.approx(plain["rates"][0]["PROD"][0], rel=1e-6)  # type: ignore[index]


def build_two_producer_case() -> SimulationCase:
    """SPE1 with producers PROD and PROD2 and an injector in a group held to an oil rate, short."""
    case, _, _ = make_fresh_case(name="three_phase_two_producers")
    return case.update(
        runspec=lambda runspec: runspec.update(
            timer=attrs.evolve(runspec.timer, simulation_time=3.0)
        )
    )


def group_oil_rates(result: dict[str, object], names: tuple[str, ...]) -> list[float]:
    """The summed oil rate of the wells `names` at each step, a well that does not flow as zero."""
    return [
        sum(0.0 if rates[name][0] != rates[name][0] else rates[name][0] for name in names)
        for rates in result["rates"]  # type: ignore[attr-defined]
    ]


class TestGroupWithSeveralProducers:
    def test_the_producers_left_carry_the_group_target_as_if_the_disabled_one_never_was(
        self,
    ) -> None:
        result = finish(build_two_producer_case().disable(wells="PROD2"))
        reference = finish(build_group_case())
        assert result["closure"] < 1e-6
        assert all(flows_nothing(rates["PROD2"]) for rates in result["rates"])  # type: ignore[attr-defined]
        carried = group_oil_rates(result, ("PROD", "PROD2"))
        np.testing.assert_allclose(carried, group_oil_rates(reference, ("PROD",)), rtol=1e-9)
        np.testing.assert_allclose(carried, 5000.0, rtol=1e-6)

    def test_the_target_is_shared_by_both_producers_when_none_is_disabled(self) -> None:
        result = finish(build_two_producer_case())
        np.testing.assert_allclose(group_oil_rates(result, ("PROD", "PROD2")), 5000.0, rtol=1e-6)
        assert all(rates["PROD2"][0] > 0.0 for rates in result["rates"])  # type: ignore[attr-defined]

    def test_the_injector_and_a_producer_disabled_together_leave_the_other_on_target(self) -> None:
        result = finish(build_two_producer_case().disable(wells=("INJ", "PROD2")))
        assert result["closure"] < 1e-6
        for name in ("INJ", "PROD2"):
            assert all(flows_nothing(rates[name]) for rates in result["rates"])  # type: ignore[attr-defined]
        carried = group_oil_rates(result, ("PROD",))
        assert all(rate > 0.0 for rate in carried)
        assert carried[0] == pytest.approx(5000.0, rel=1e-6)


class TestResilience:
    def test_the_case_it_was_made_from_is_left_as_it_was(self) -> None:
        item = at(time=3.0, action=ActivateWells(well_names=("INJ",)))
        case = build(sides={"west": WEST}, schedule=Schedule(items=(item,)))
        statuses = case.model.wells.schedule_statuses.copy()  # type: ignore[union-attr]
        disabled = case.disable(wells="INJ", aquifers="west", schedule=True)
        finish(disabled)
        np.testing.assert_array_equal(case.model.wells.schedule_statuses, statuses)  # type: ignore[union-attr]
        assert case.model.boundary_conditions.aquifer_names == ("west",)  # type: ignore[union-attr]
        assert len(case.schedule) == 1

    def test_every_connection_of_a_well_shut_flows_nothing_from_it(self) -> None:
        result = finish(build().disable(connections={"INJ": True}))
        assert all(flows_nothing(rates["INJ"]) for rates in result["rates"])  # type: ignore[attr-defined]

    def test_a_layer_the_well_does_not_have_is_refused_with_its_layers(self) -> None:
        with pytest.raises(ValidationError, match=r"Its layers are \[1, 2, 3\]"):
            build().disable(connections={"PROD": 99})

    def test_the_same_thing_twice_is_once(self) -> None:
        once = build(sides={"west": WEST}).disable(wells="INJ", aquifers="west")
        twice = once.disable(wells="INJ", aquifers="west")
        assert twice.runspec.disabled == once.runspec.disabled

    def test_choosing_nothing_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="Choose"):
            build().disable()
