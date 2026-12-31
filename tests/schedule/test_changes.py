"""Tests for `bores.schedule.changes`: the debug line of every kind of change an action makes."""

import logging
import re
import tempfile
import typing
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import StopSimulation
from bores.reservoir.schedule import SetRegionMultipliers
from bores.reservoir.transmissibility.region_multipliers import RegionMultipliers
from bores.schedule.actions import EndRun, RunSequence
from bores.schedule.base import Action, Schedule, ScheduleContext, ScheduleItem
from bores.schedule.changes import FieldChange, log_target_changes
from bores.schedule.events import TimeEvent
from bores.simulation.case.base import SimulationCase
from bores.timestep.control import Timer
from bores.timestep.schedule import RetuneTimer
from bores.types import UnitSystem
from bores.wells.controls import (
    EconomicQuantity,
    InjectorControlMode,
    LimitKind,
    WellTargetMode,
    WorkoverAction,
)
from bores.wells.groups import GroupControl, GroupProducerControlMode
from bores.wells.runtime.compile import InjectivityModeTag
from bores.wells.schedule import (
    ClearLimits,
    MultiplyConnectionFactors,
    OpenWells,
    SetConnectionLimits,
    SetDFactorCorrelations,
    SetGroupControl,
    SetGroupLimit,
    SetGuideRates,
    SetInjectivityMultipliers,
    SetLimits,
    SetWellControls,
    SetWellLift,
    SetWellTargets,
    ShutInWells,
)
from tests.solvers.factories import DECKS

pytestmark = pytest.mark.integration

LOGGER = "bores.schedule.changes"


def build_case() -> SimulationCase:
    """The SPE1 deck with a group target on `G1`, and economic limits on `PROD` and `G1`."""
    text = DECKS["three_phase_group_target"]()
    text = text.replace(
        "\nWCONINJE",
        "\nWECON\n 'PROD' 1000 0 1* 1* 1* WELL /\n/\n\n"
        "GECON\n 'G1' 1000 1* 1* 1* 1* NONE NO /\n/\n\nWCONINJE",
        1,
    )
    text = text.replace("\nSOLUTION\n", "\nREGIONS\nMULTNUM\n 150*1 150*2 /\n\nSOLUTION\n", 1)
    path = Path(tempfile.mkdtemp()) / "CHANGES.DATA"
    path.write_text(text)
    return SimulationCase.from_deck(
        DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD), temperature=200.0
    )


def multiplier_of_regions_one_and_two(*, value: float) -> RegionMultipliers:
    """The `MULTREGT` multiplier `value` between regions 1 and 2 of `MULTNUM`, on all axes."""
    nothing = np.array([], dtype=np.int64)
    return RegionMultipliers(
        array="multnum",
        pair_keys=np.array([(1 << 32) | 2], dtype=np.int64),
        pair_values=np.array([value]),
        pair_axes=np.array([7]),
        pair_connections=np.array([0]),
        same_keys=nothing,
        same_values=np.array([]),
        same_axes=nothing,
        same_connections=nothing,
    )


ACTIONS: dict[str, tuple[Callable[[], Action], str]] = {
    "shut a well": (
        lambda: ShutInWells(well_names=("PROD",)),
        r"Well PROD open status OPEN -> SHUT at t=12 d\.",
    ),
    "shut a connection": (
        lambda: ShutInWells(well_names=("PROD",), k1=3, k2=3),
        r"Well PROD connection open status 1 OPEN -> SHUT \(cells \(10,10,3\)\) at t=12 d\.",
    ),
    "multiply a connection factor": (
        lambda: MultiplyConnectionFactors(well_names=("PROD",), multiplier=0.5),
        r"Well PROD connection factor total 1498\.24 -> 749\.119 over 1 connection",
    ),
    "change a control": (
        lambda: SetWellControls(
            well_names=("INJ",), mode=InjectorControlMode.BHP, target_bhp=5000.0
        ),
        r"Well INJ control RATE -> BHP; target BHP 9014 psia -> 5000 psia at t=12 d\.",
    ),
    "change a target": (
        lambda: SetWellTargets(
            well_names=("PROD",), control_mode=WellTargetMode.BHP, value=3500.0
        ),
        r"Well PROD BHP limit floor 1000 psia -> 3500 psia at t=12 d\.",
    ),
    "set a limit": (
        lambda: SetLimits(
            well_names=("PROD",),
            kinds=(LimitKind.ECONOMIC,),
            quantities=EconomicQuantity.OIL_RATE,
            min_values=2000.0,
        ),
        r"Well PROD ECONOMIC OIL_RATE limit floor 1000 STB/d -> 2000 STB/d at t=12 d\.",
    ),
    "clear a limit": (
        lambda: ClearLimits(well_names=("PROD",), kinds=(LimitKind.ECONOMIC,)),
        r"Well PROD ECONOMIC OIL_RATE limit floor 1000 STB/d -> none; workover action WELL "
        r"-> NONE at t=12 d\.",
    ),
    "set a guide rate": (
        lambda: SetGuideRates(well_names=("PROD",), guide_rates=2.0),
        r"Well PROD guide rate none -> 2 at t=12 d\.",
    ),
    "change the lift": (
        lambda: SetWellLift(well_name="PROD", efficiency_factor=0.8),
        r"Well PROD efficiency factor 1 -> 0\.8 at t=12 d\.",
    ),
    "set a group limit": (
        lambda: SetGroupLimit(
            group_name="G1", quantity=EconomicQuantity.OIL_RATE, min_value=500.0
        ),
        r"Group G1 OIL_RATE limit floor 1000 STB/d -> 500 STB/d at t=12 d\.",
    ),
    "change a group control": (
        lambda: SetGroupControl(
            group_name="G1",
            control=GroupControl(mode=GroupProducerControlMode.OIL_RATE, target_rate=4000.0),
        ),
        r"Group G1 target rate 5000 STB/d -> 4000 STB/d at t=12 d\.",
    ),
    "change the region multipliers": (
        lambda: SetRegionMultipliers(tables=(multiplier_of_regions_one_and_two(value=0.1),)),
        r"Region multipliers: MULTNUM regions 1-2 transmissibility x1 -> x0\.1 at t=12 d\.",
    ),
    "set an injectivity multiplier": (
        lambda: SetInjectivityMultipliers(
            well_name="INJ",
            fracture_pressure=5000.0,
            gradient=1e-4,
            mode=InjectivityModeTag.IRREVERSIBLE,
        ),
        r"Well INJ injectivity of one connection now grows by 0\.0001 per unit of pressure above "
        r"5000 \(irreversible\) at t=12 d\.",
    ),
    "set a non-Darcy correlation": (
        lambda: SetDFactorCorrelations(well_name="PROD", a=4.9e-6, b=-1.15),
        r"Well PROD non-Darcy coefficient from a correlation \(4\.9e-06 \* K\^-1\.15 \* "
        r"porosity\^0\) on 1 connection\(s\) at t=12 d\.",
    ),
    "set connection limits": (
        lambda: SetConnectionLimits(
            well_name="PROD", maximum_gas_oil_ratio=500.0, workover_action=WorkoverAction.CON
        ),
        r"Well PROD limits of 1 connection\(s\): maximum gas-oil ratio 500, on a breach con "
        r"at t=12 d\.",
    ),
    "run a sequence": (
        lambda: RunSequence(
            actions=(ShutInWells(well_names=("PROD",)), OpenWells(well_names=("INJ",)))
        ),
        r"Well PROD open status OPEN -> SHUT at t=12 d\.",
    ),
}
"""An action of each kind, and the line it logs on the case of `build_case`."""


def fire(action: Action, *, case: SimulationCase, extra: dict[str, typing.Any] | None = None):
    """Fires `action` on the case's model at 12 days."""
    return action(
        case.model,
        ScheduleContext(time=12.0, unit_system=UnitSystem.FIELD, extra=extra or {}),
    )


def logged(caplog: pytest.LogCaptureFixture) -> list[str]:
    """The messages of this log's records."""
    return [record.getMessage() for record in caplog.records if record.name == LOGGER]


class TestChangesLog:
    """What a schedule action says it changed, at `DEBUG`."""

    @pytest.mark.parametrize("kind", list(ACTIONS))
    def test_an_action_logs_what_it_changed_from_and_to(
        self, kind: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        make_action, expected = ACTIONS[kind]
        case = build_case()
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            fire(make_action(), case=case)
        messages = logged(caplog)
        assert len(messages) == 1
        assert re.match(expected, messages[0]), messages[0]

    def test_a_retuned_timer_logs_the_settings_before_and_after(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        timer = Timer(
            initial_step_size=1.0,
            maximum_step_size=10.0,
            minimum_step_size=0.1,
            simulation_time=100.0,
        )
        context = ScheduleContext(time=3.0, unit_system=UnitSystem.FIELD, extra={"timer": timer})
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            RetuneTimer(settings={"maximum_step_size": 5.0})(build_case().model, context)
        assert logged(caplog) == ["Timer maximum step size 10 -> 5 at t=3 d."]

    def test_ending_the_run_logs_the_reason(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level(logging.DEBUG, logger=LOGGER), pytest.raises(StopSimulation):
            fire(EndRun(reason="the deck says END"), case=build_case())
        assert logged(caplog) == ["The run ends (the deck says END) at t=12 d."]

    def test_a_firing_item_is_named_as_the_trigger(self, caplog: pytest.LogCaptureFixture) -> None:
        case = build_case()
        schedule = Schedule([
            ScheduleItem(
                event=TimeEvent(at=5.0),
                action=ShutInWells(well_names=("PROD",)),
                name="close-prod",
            )
        ])
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            schedule.apply(
                case.model,
                ScheduleContext(time=5.0, previous_time=0.0, unit_system=UnitSystem.FIELD),
            )
        assert logged(caplog) == [
            "Well PROD open status OPEN -> SHUT by schedule item 'close-prod' at t=5 d."
        ]

    def test_an_action_that_changes_nothing_logs_nothing(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            fire(OpenWells(well_names=("PROD",)), case=build_case())
        assert logged(caplog) == []

    def test_many_targets_are_one_line_with_the_first_names(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        names = ("A", "B", "C", "D", "E")
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            log_target_changes(
                kind="Well",
                names=names,
                fields={"guide rate": FieldChange(before=[1.0] * 5, after=[2.0] * 5)},
                time=7.0,
                time_unit="d",
            )
        assert logged(caplog) == [
            "5 wells (A, B, C, ...) changed; for A: guide rate 1 -> 2 at t=7 d."
        ]

    @pytest.mark.parametrize(
        "kind", ["shut a well", "set a limit", "change the region multipliers"]
    )
    def test_nothing_is_logged_and_the_change_is_the_same_when_debug_is_off(
        self, kind: str, caplog: pytest.LogCaptureFixture
    ) -> None:
        make_action, _ = ACTIONS[kind]
        quiet, loud = build_case(), build_case()
        with caplog.at_level(logging.INFO, logger=LOGGER):
            fire(make_action(), case=quiet)
        assert logged(caplog) == []
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            fire(make_action(), case=loud)
        assert quiet.model.wells.open_statuses.tolist() == loud.model.wells.open_statuses.tolist()
        assert np.array_equal(
            quiet.model.wells.controls.limits.min_values,
            loud.model.wells.controls.limits.min_values,
            equal_nan=True,
        )
