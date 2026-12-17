"""Tests for `bores.timestep.deck`."""

import pytest

from bores.deck import DeckFile
from bores.timestep.deck import load_summary_quantities
from bores.timestep.summary import NewtonIterations, TimeStepSize

HEADER = "RUNSPEC\nFIELD\nSPECGRID\n 2 2 1 1 F /\n"


def load(summary: str) -> list[object]:
    deck = DeckFile(HEADER + f"SUMMARY\n{summary}SCHEDULE\nTSTEP\n 1 /\n", encoding="utf-8")
    return load_summary_quantities(deck)


class TestLoadSummaryQuantities:
    """`TIMESTEP` and `NEWTON` in the `SUMMARY` section become the time stepping vectors."""

    def test_timestep_requests_the_step_size(self) -> None:
        (quantity,) = load("TIMESTEP\n")
        assert isinstance(quantity, TimeStepSize)

    def test_newton_requests_the_iteration_count(self) -> None:
        (quantity,) = load("NEWTON\n")
        assert isinstance(quantity, NewtonIterations)

    def test_both_come_in_a_fixed_order_whatever_the_deck_order(self) -> None:
        quantities = load("NEWTON\nTIMESTEP\n")
        assert [type(quantity) for quantity in quantities] == [TimeStepSize, NewtonIterations]

    @pytest.mark.parametrize("summary", ["", "FOPR\n", "MLINEARS\n"])
    def test_a_deck_that_requests_neither_gives_none(self, summary: str) -> None:
        assert load(summary) == []
