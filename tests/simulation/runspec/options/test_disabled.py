"""Tests for `bores.simulation.runspec.options.disabled`."""

import pytest

from bores.errors import ValidationError
from bores.simulation.runspec.options.disabled import BOUNDARY_KINDS, DisabledComponents


class TestWhatIsGiven:
    """Every selector is `False`, `True` or names, and a name alone is one name."""

    def test_nothing_is_disabled_by_default(self) -> None:
        assert DisabledComponents().is_empty

    def test_a_name_is_a_tuple_of_one(self) -> None:
        assert DisabledComponents(wells="INJ").wells == ("INJ",)

    def test_names_lose_their_repeats_and_keep_their_order(self) -> None:
        assert DisabledComponents(schedule=["b", "a", "b"]).schedule == ("b", "a")

    def test_layers_of_a_well_are_sorted_and_a_single_layer_is_accepted(self) -> None:
        disabled = DisabledComponents(connections={"PROD": [3, 1], "INJ": 2, "OTHER": True})
        assert disabled.connections == (("PROD", (1, 3)), ("INJ", (2,)), ("OTHER", True))

    @pytest.mark.parametrize("field", ["wells", "schedule", "aquifers", "boundaries"])
    def test_an_empty_selection_is_refused(self, field: str) -> None:
        with pytest.raises(ValidationError, match="cannot be empty"):
            DisabledComponents(**{field: []})

    @pytest.mark.parametrize("connections", [{}, {"PROD": []}, {"PROD": [0]}])
    def test_connections_without_a_valid_layer_are_refused(self, connections: dict) -> None:
        with pytest.raises(ValidationError):
            DisabledComponents(connections=connections)

    def test_an_unknown_kind_of_boundary_lists_the_valid_ones(self) -> None:
        with pytest.raises(ValidationError, match="constant_flux"):
            DisabledComponents(boundaries=["aquifer"])

    def test_every_kind_of_boundary_is_accepted(self) -> None:
        assert DisabledComponents(boundaries=BOUNDARY_KINDS).boundaries == BOUNDARY_KINDS


class TestMerge:
    """What either set disables is disabled in the merge."""

    def test_names_are_united(self) -> None:
        merged = DisabledComponents(wells="A").merge(DisabledComponents(wells=["B", "A"]))
        assert merged.wells == ("A", "B")

    def test_true_wins_over_names_and_names_win_over_nothing(self) -> None:
        merged = DisabledComponents(aquifers=True, wells="A").merge(
            DisabledComponents(aquifers="west", schedule="x")
        )
        assert (merged.aquifers, merged.wells, merged.schedule) == (True, ("A",), ("x",))

    def test_layers_of_one_well_are_united(self) -> None:
        merged = DisabledComponents(connections={"PROD": [1]}).merge(
            DisabledComponents(connections={"PROD": [2], "INJ": True})
        )
        assert merged.connections == (("PROD", (1, 2)), ("INJ", True))


class TestCheckNames:
    def test_an_unknown_name_is_listed_with_the_valid_ones_and_the_closest(self) -> None:
        problems = DisabledComponents(wells="inj", aquifers="north").check_names(
            wells=("PROD", "INJ"), schedule=(), aquifers=("west",)
        )
        assert len(problems) == 2
        assert "['PROD', 'INJ']" in problems[0] and "Did you mean 'INJ'" in problems[0]
        assert "['west']" in problems[1]

    def test_known_names_and_selectors_that_are_not_names_have_no_problem(self) -> None:
        disabled = DisabledComponents(
            wells=True, connections={"INJ": [1]}, schedule=("x",), aquifers=("west",)
        )
        assert disabled.check_names(wells=("INJ",), schedule=("x",), aquifers=("west",)) == []
