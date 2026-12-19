"""Tests for `bores.serde.registry`."""

import attrs
import pytest

from bores.errors import ValidationError
from bores.serde import Serializable
from bores.serde.registry import make_serializable_type_registrar


@attrs.define
class Shape(Serializable):
    """Base of the registry under test."""

    __abstract_serializable__ = True


def make_registrar(registry: dict[str, type[Shape]], *, override: bool = False):
    return make_serializable_type_registrar(
        base_cls=Shape,
        registry=registry,
        override=override,
        auto_register_serializer=False,
        auto_register_deserializer=False,
    )


class TestRegistrar:
    """Classes are registered under a key of their own."""

    def test_a_registered_subclass_gets_its_own_key(self) -> None:
        registry: dict[str, type[Shape]] = {}
        register = make_registrar(registry)

        @register
        @attrs.define
        class Circle(Shape):
            size: float = 1.0

        @register
        @attrs.define
        class Disc(Circle):
            size: float = 1.0

        assert registry == {"circle": Circle, "disc": Disc}

    def test_a_parent_is_still_the_parent_after_a_subclass_registers(self) -> None:
        registry: dict[str, type[Shape]] = {}
        register = make_registrar(registry)

        @register
        @attrs.define
        class Circle(Shape):
            size: float = 1.0

        @register
        @attrs.define
        class Disc(Circle):
            size: float = 1.0

        assert registry["circle"] is Circle

    def test_a_key_taken_by_another_class_is_rejected(self) -> None:
        registry: dict[str, type[Shape]] = {}
        register = make_registrar(registry)

        @register
        @attrs.define
        class Circle(Shape):
            size: float = 1.0

        with pytest.raises(ValidationError, match="already registered"):

            @register
            @attrs.define
            class Other(Shape):
                __type__ = "circle"
                size: float = 1.0

    def test_override_replaces_the_class_under_a_key(self) -> None:
        registry: dict[str, type[Shape]] = {}
        register = make_registrar(registry, override=True)

        @register
        @attrs.define
        class Circle(Shape):
            size: float = 1.0

        @register
        @attrs.define
        class Other(Shape):
            __type__ = "circle"
            size: float = 1.0

        assert registry["circle"] is Other
