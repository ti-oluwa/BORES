"""Tests for `bores.serde.base`."""

import attrs
import numpy as np

from bores.serde import Serializable
from bores.types import FloatArray, OneDimension
from tests.serde.factories import Inner


@attrs.define
class Pair(Serializable):
    members: tuple[FloatArray[OneDimension], int]


@attrs.define
class Run(Serializable):
    members: tuple[Inner, ...]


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
