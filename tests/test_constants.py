"""Tests for `bores.constants`."""

import pytest

from bores.constants import (
    Constant,
    ConstantFactory,
    Constants,
    ConstantsContext,
    c,
    get_constant,
    get_constants,
    set_constants,
)
from bores.errors import ValidationError
from bores.types import Number


@pytest.fixture
def constants() -> Constants:
    """A `Constants` store with two plain entries, one with an alias, and one factory."""
    return Constants(
        defaults={
            "GRAVITY": Constant(value=9.81, description="gravity", unit="m/s2", aliases=("G",)),
            "SIZE": 4,
            "SQUARE": ConstantFactory(factory=lambda: 16),
        }
    )


class TestConstant:
    """A `Constant` carries a value with its description, unit and aliases."""

    def test_str_shows_the_value_with_its_unit(self) -> None:
        assert str(Constant(value=9.81, unit="m/s2")) == "9.81m/s2"
        assert str(Constant(value=3)) == "3"

    def test_aliases_are_stored_as_a_tuple(self) -> None:
        assert Constant(value=1, aliases=["A", "B"]).aliases == ("A", "B")

    def test_is_immutable(self) -> None:
        with pytest.raises(AttributeError):
            Constant(value=1).value = 2  # type: ignore[misc]


class TestConstantFactory:
    """A `ConstantFactory` evaluates its callable every time it is read."""

    def test_value_is_recomputed_on_each_access(self) -> None:
        calls = iter([1, 2, 3])
        factory = ConstantFactory(factory=lambda: next(calls))
        assert [factory.value, factory.value, factory.value] == [1, 2, 3]

    def test_str_survives_a_failing_factory(self) -> None:
        def broken() -> Number:
            raise RuntimeError("no value")

        assert str(ConstantFactory(factory=broken, unit="ft")) == "<unevaluated>ft"


class TestConstants:
    """Reading, writing, deleting and aliasing constants in a `Constants` store."""

    def test_attribute_and_item_access_agree(self, constants: Constants) -> None:
        assert constants.SIZE == 4
        assert constants["SIZE"] == Constant(value=4)
        assert constants.get("SIZE") == 4

    def test_the_default_table_is_available(self) -> None:
        assert len(Constants()) > 100

    def test_defaults_extend_and_override_the_default_table(self) -> None:
        assert Constants(defaults={"ACRE_FOOT_TO_BARRELS": 1.0}).ACRE_FOOT_TO_BARRELS == 1.0

    def test_unknown_name_raises_attribute_error(self, constants: Constants) -> None:
        with pytest.raises(AttributeError, match="MISSING"):
            constants.MISSING  # noqa: B018

    def test_get_returns_the_default_for_an_unknown_name(self, constants: Constants) -> None:
        assert constants.get("MISSING") is None
        assert constants.get("MISSING", default=7) == 7
        assert constants.get_constant("MISSING") is None

    def test_a_factory_is_evaluated_on_read(self, constants: Constants) -> None:
        assert constants.SQUARE == 16
        assert isinstance(constants["SQUARE"], ConstantFactory)

    def test_assigning_a_bare_value_keeps_the_description_unit_and_aliases(
        self, constants: Constants
    ) -> None:
        constants.GRAVITY = 1.62
        stored = constants["GRAVITY"]
        assert constants.GRAVITY == 1.62
        assert (stored.description, stored.unit, stored.aliases) == ("gravity", "m/s2", ("G",))

    def test_assigning_a_callable_turns_the_entry_into_a_factory(
        self, constants: Constants
    ) -> None:
        constants.SIZE = lambda: 99
        assert constants.SIZE == 99
        assert isinstance(constants["SIZE"], ConstantFactory)

    def test_assigning_a_new_name_creates_it(self, constants: Constants) -> None:
        constants["EXTRA"] = 5
        assert "EXTRA" in constants
        assert constants.EXTRA == 5

    def test_an_alias_reads_and_writes_the_one_underlying_value(
        self, constants: Constants
    ) -> None:
        assert constants.G == constants.GRAVITY == 9.81
        constants.G = 3.0
        assert constants.GRAVITY == 3.0
        assert "G" not in constants.keys()

    def test_deleting_an_alias_leaves_the_constant(self, constants: Constants) -> None:
        del constants.G
        assert "G" not in constants
        assert constants.GRAVITY == 9.81

    def test_deleting_a_constant_drops_its_aliases(self, constants: Constants) -> None:
        del constants["GRAVITY"]
        assert "GRAVITY" not in constants
        assert "G" not in constants

    def test_deleting_an_unknown_name_fails(self, constants: Constants) -> None:
        with pytest.raises(AttributeError):
            del constants.MISSING
        with pytest.raises(KeyError):
            del constants["MISSING"]

    def test_an_alias_cannot_shadow_a_constant(self, constants: Constants) -> None:
        with pytest.raises(ValidationError, match="collides"):
            constants["OTHER"] = Constant(value=1, aliases=("SIZE",))

    def test_an_alias_cannot_belong_to_two_constants(self, constants: Constants) -> None:
        with pytest.raises(ValidationError, match="already registered"):
            constants["OTHER"] = Constant(value=1, aliases=("G",))

    def test_iteration_and_length_cover_canonical_names_only(self, constants: Constants) -> None:
        extra = {"GRAVITY", "SIZE", "SQUARE"}
        assert extra <= set(constants)
        assert "G" not in set(constants)
        assert len(constants) == len(list(constants.keys()))

    def test_two_stores_do_not_share_state(self) -> None:
        first, second = Constants(), Constants()
        first["EXTRA"] = 1
        assert "EXTRA" not in second


class TestConstantsContext:
    """A `ConstantsContext` swaps the active constants for the duration of a `with` block."""

    def test_overrides_apply_inside_and_are_restored_after(self) -> None:
        before = c.ACRE_FOOT_TO_BARRELS
        with ConstantsContext(Constants(defaults={"ACRE_FOOT_TO_BARRELS": 1.0})):
            assert c.ACRE_FOOT_TO_BARRELS == 1.0
        assert c.ACRE_FOOT_TO_BARRELS == before

    def test_the_context_is_restored_after_an_error(self) -> None:
        before = get_constants()
        with pytest.raises(RuntimeError):
            with ConstantsContext(Constants(defaults={"EXTRA": 1})):
                raise RuntimeError
        assert get_constants() is before

    def test_enter_returns_the_contexts_constants(self) -> None:
        replacement = Constants()
        with ConstantsContext(replacement) as active:
            assert active is replacement
            assert get_constants() is replacement

    def test_contexts_nest(self) -> None:
        with ConstantsContext(Constants(defaults={"LEVEL": 1})):
            with ConstantsContext(Constants(defaults={"LEVEL": 2})):
                assert c.LEVEL == 2
            assert c.LEVEL == 1

    def test_a_writes_inside_a_context_do_not_leak(self) -> None:
        with ConstantsContext(Constants()) as active:
            active["LEAK"] = 1
        assert "LEAK" not in get_constants()

    def test_re_entering_the_active_context_warns(self) -> None:
        context = ConstantsContext(Constants())
        with context:
            with pytest.warns(UserWarning, match="already active"):
                with context:
                    pass

    def test_the_proxy_reports_whether_it_is_in_the_default_context(self) -> None:
        assert c.in_default_context()
        with ConstantsContext(Constants()):
            assert not c.in_default_context()

    def test_get_constant_reads_from_the_active_context(self) -> None:
        with ConstantsContext(Constants(defaults={"EXTRA": Constant(value=7, unit="ft")})):
            assert get_constant("EXTRA") == Constant(value=7, unit="ft")
        assert get_constant("EXTRA") is None


class TestSetConstants:
    """`set_constants` replaces the default constants, but never inside a context."""

    def test_is_refused_inside_a_context(self) -> None:
        with ConstantsContext(Constants()):
            with pytest.raises(ValidationError, match="ConstantsContext"):
                set_constants(Constants())

    def test_replaces_the_default_constants(self) -> None:
        original = get_constants()
        replacement = Constants(defaults={"EXTRA": 3})
        try:
            set_constants(replacement)
            assert c.EXTRA == 3
        finally:
            set_constants(original)
        assert "EXTRA" not in get_constants()
