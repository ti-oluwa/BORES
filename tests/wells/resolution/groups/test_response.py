"""Tests for `bores.wells.resolution.groups.response`."""

import numpy as np

from bores.wells.controls import DrawdownLimit, RateLimit, RateQuantity
from bores.wells.resolution.groups.response import (
    ROLE_HEADROOM,
    ROLE_HELD,
    build_response_inputs,
    classify_members,
)
from bores.wells.resolution.system import resolve_wells
from tests.wells.resolution.groups.factories import GroupDeck, make_group_deck

TINY_CEILING = 1e-6
"""A limit no producer can stay under, so that it binds."""


def classify_first_group(deck: GroupDeck) -> tuple[int, int, np.ndarray]:
    """Resolves a deck and classifies the members of its first group."""
    resolve_wells(
        compiled_system=deck.compiled,
        workspace=deck.workspace,
        options=deck.options,
        get_tubing_performance=deck.get_tubing,
        get_connection_fluids=deck.get_fluids,
    )
    inputs = build_response_inputs(
        compiled_system=deck.compiled,
        workspace=deck.workspace,
        bhp_response=np.zeros((deck.workspace.dq_dx_well.shape[0], 3)),
    )
    roles = np.zeros(inputs.groups.member_wells.shape[0], dtype=np.int64)
    held, headroom, _ = classify_members(group_row=0, inputs=inputs, roles=roles)
    start, end = inputs.groups.member_offsets[0], inputs.groups.member_offsets[1]
    return held, headroom, roles[start:end]


class TestMembersHeldByALimit:
    """Which members the others of their group make up for."""

    def test_a_producer_held_by_a_drawdown_limit_is_held_since_its_rate_follows_its_cells(
        self,
    ) -> None:
        limit = DrawdownLimit(quantity=RateQuantity.LIQUID, max_value=TINY_CEILING)
        held, headroom, roles = classify_first_group(make_group_deck(well_limits={0: (limit,)}))
        assert held == 1
        assert roles[0] == ROLE_HELD
        assert headroom == roles.shape[0] - 1
        assert np.all(roles[1:] == ROLE_HEADROOM)

    def test_a_producer_held_by_a_rate_limit_is_not_made_up_for_by_its_group(self) -> None:
        limit = RateLimit(quantity=RateQuantity.LIQUID, max_value=TINY_CEILING)
        held, headroom, roles = classify_first_group(make_group_deck(well_limits={0: (limit,)}))
        assert held == 0
        assert roles[0] not in (ROLE_HELD, ROLE_HEADROOM)
        assert headroom == roles.shape[0] - 1
