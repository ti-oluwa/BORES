"""Tests for `bores.wells.resolution.groups.limits`."""

import numpy as np
import pytest

from bores.errors import StopSimulation
from bores.wells.controls import EconomicLimit, EconomicQuantity, WorkoverAction
from bores.wells.resolution.system import resolve_wells
from tests.wells.resolution.groups.factories import GroupDeck, make_group_deck
from tests.wells.resolution.groups.reference import compare_with_reference

IMPOSSIBLE_MINIMUM_RATE = 1e15


def resolve(deck: GroupDeck) -> dict:
    """Resolves a deck through the compiled groups."""
    return resolve_wells(
        compiled_system=deck.compiled,
        workspace=deck.workspace,
        spec=deck.spec,
        get_tubing_performance=deck.get_tubing,
        get_connection_fluids=deck.get_fluids,
    )


def gor_limit(action: WorkoverAction, *, end_run: bool = False) -> EconomicLimit:
    return EconomicLimit(
        quantity=EconomicQuantity.GOR, max_value=2000.0, workover_action=action, end_run=end_run
    )


def oil_floor(action: WorkoverAction, *, end_run: bool = False) -> EconomicLimit:
    return EconomicLimit(
        quantity=EconomicQuantity.OIL_RATE,
        min_value=IMPOSSIBLE_MINIMUM_RATE,
        workover_action=action,
        end_run=end_run,
    )


class TestGroupLimitsMatchReference:
    """The compiled enforcement of group limits gives what the one-member-at-a-time loop gave."""

    @pytest.mark.parametrize(
        ("limit", "heavy"),
        [
            (gor_limit(WorkoverAction.WELL), (0,)),
            (gor_limit(WorkoverAction.WELL), (0, 2, 4)),
            (oil_floor(WorkoverAction.RATE), ()),
            (oil_floor(WorkoverAction.NONE), ()),
            (oil_floor(WorkoverAction.WELL), ()),
        ],
        ids=["one_well_shut", "several_wells_shut", "rate_cut", "no_action", "every_well_shut"],
    )
    def test_the_workspace_targets_and_outcomes_agree(
        self, limit: EconomicLimit, heavy: tuple[int, ...]
    ) -> None:
        compare_with_reference(
            lambda: make_group_deck(gas_heavy_wells=heavy, group_limits=(limit,))
        )

    def test_nested_groups_with_limits_agree(self) -> None:
        compare_with_reference(
            lambda: make_group_deck(
                nested=True, gas_heavy_wells=(0,), group_limits=(gor_limit(WorkoverAction.WELL),)
            )
        )


class TestGroupLimitActions:
    """What each action does to a group."""

    def test_a_group_with_no_limit_violated_is_satisfied_and_untouched(self) -> None:
        outcomes = resolve(make_group_deck(group_limits=(gor_limit(WorkoverAction.WELL),)))
        assert all(outcome.satisfied for outcome in outcomes.values())
        assert not any(outcome.shut_wells for outcome in outcomes.values())

    def test_the_member_with_the_gas_is_shut_until_the_group_is_satisfied(self) -> None:
        deck = make_group_deck(
            gas_heavy_wells=(0,), group_limits=(gor_limit(WorkoverAction.WELL),)
        )
        outcomes = resolve(deck)
        assert outcomes["G0"].shut_wells == ("W0",)
        assert outcomes["G0"].satisfied
        assert deck.workspace.economic_shutins[0] == 1
        assert deck.workspace.surface_oil_rates[0] == 0.0
        assert set(outcomes["G0"].reallocated_wells) == {"W2", "W4", "W6"}

    def test_a_rate_action_cuts_the_target_for_good_each_round(self) -> None:
        deck = make_group_deck(group_limits=(oil_floor(WorkoverAction.RATE),))
        before = deck.compiled.group_controls.target_rates.copy()
        outcomes = resolve(deck)
        assert outcomes["G0"].rate_cutback_applied
        assert not outcomes["G0"].satisfied
        assert (deck.compiled.group_controls.target_rates < before).all()

    def test_a_limit_with_no_action_is_left_violated(self) -> None:
        outcomes = resolve(make_group_deck(group_limits=(oil_floor(WorkoverAction.NONE),)))
        assert not outcomes["G0"].satisfied
        assert outcomes["G0"].shut_wells == ()
        assert not outcomes["G0"].rate_cutback_applied

    def test_a_group_whose_members_are_all_shut_ends_unsatisfied(self) -> None:
        outcomes = resolve(make_group_deck(group_limits=(oil_floor(WorkoverAction.WELL),)))
        assert len(outcomes["G0"].shut_wells) == 4
        assert not outcomes["G0"].satisfied

    @pytest.mark.parametrize(
        ("limit", "message"),
        [
            (oil_floor(WorkoverAction.RATE, end_run=True), "workover action RATE"),
            (oil_floor(WorkoverAction.WELL, end_run=True), "shut in well 'W0'"),
        ],
        ids=["rate_cut", "shut_member"],
    )
    def test_a_limit_that_ends_the_run_raises_naming_the_group(
        self, limit: EconomicLimit, message: str
    ) -> None:
        deck = make_group_deck(group_limits=(limit,))
        with pytest.raises(StopSimulation, match=message) as raised:
            resolve(deck)
        assert "'G0'" in str(raised.value)

    def test_limits_are_not_judged_when_enforcement_is_off(self) -> None:
        deck = make_group_deck(group_limits=(oil_floor(WorkoverAction.WELL),))
        outcomes = resolve_wells(
            compiled_system=deck.compiled,
            workspace=deck.workspace,
            spec=deck.spec,
            get_tubing_performance=deck.get_tubing,
            get_connection_fluids=deck.get_fluids,
            enforce_economic_limits=False,
        )
        assert outcomes == {}
        assert not deck.workspace.economic_shutins.any()
        assert np.isfinite(deck.workspace.bhps).all()
