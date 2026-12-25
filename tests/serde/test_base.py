"""Tests for `bores.serde.base`."""

import logging

import attrs
import numpy as np
import pytest

from bores.errors import DeserializationError
from bores.serde import Serializable
from bores.serde.base import fallback_union_disambiguator
from bores.types import FloatArray, OneDimension
from tests.serde.factories import Inner


@attrs.define
class Pair(Serializable):
    members: tuple[FloatArray[OneDimension], int]


@attrs.define
class Run(Serializable):
    members: tuple[Inner, ...]


@attrs.define
class Kv(Serializable):
    kv_ratio: float = 0.5
    vertical_ratio: float = 0.1


@attrs.define
class Other(Serializable):
    porosity: float = 0.2
    permeability: float = 100.0


class TestUnknownKeys:
    """Data that does not fit the class is reported instead of becoming an object of defaults."""

    def test_data_of_another_class_is_refused(self) -> None:
        with pytest.raises(DeserializationError, match="porosity"):
            Kv.load(Other(porosity=0.3).dump())

    def test_a_key_that_is_not_a_field_is_warned_about(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        data = {**Kv(kv_ratio=0.7).dump(), "renamed_ratio": 1.0}
        with caplog.at_level(logging.WARNING, logger="bores.serde.base"):
            loaded = Kv.load(data)
        assert loaded.kv_ratio == 0.7
        assert "renamed_ratio" in caplog.text

    def test_empty_data_is_all_defaults(self) -> None:
        assert Kv.load({}) == Kv()


class TestContainers:
    """Containers keep the type of each member."""

    def test_a_fixed_tuple_keeps_each_member_type(self) -> None:
        loaded = Pair.load(Pair(members=(np.ones(2), 3)).dump())
        np.testing.assert_array_equal(loaded.members[0], np.ones(2))
        assert loaded.members[1] == 3
        assert isinstance(loaded.members[1], int)

    def test_a_variable_length_tuple_keeps_its_members(self) -> None:
        inners = tuple(Inner(coefficient=float(i), profile=np.arange(3.0)) for i in range(3))
        loaded = Run.load(Run(members=inners).dump())
        assert all(isinstance(member, Inner) for member in loaded.members)
        assert [member.coefficient for member in loaded.members] == [0.0, 1.0, 2.0]


class TestMessageOfAValueThatFitsNothing:
    """An error shows a short piece of the value, not the whole of what the file held."""

    def test_a_long_value_is_cut(self) -> None:
        with pytest.raises(DeserializationError) as error:
            fallback_union_disambiguator([7] * 5000, int | Pair)
        assert len(str(error.value)) < 1500
