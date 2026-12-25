"""`Serializable` base API"""

import datetime
import functools
import logging
import sys
import threading
import types
import typing
import warnings
from collections.abc import Collection, Mapping, Sequence, Set
from enum import Enum

import attrs
import cattrs
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.errors import (
    DeserializationError,
    SerializationError,
    UnsafeDataError,
    ValidationError,
)
from bores.serde.limits import entry_budget
from bores.serde.utils import deserialize_ndarray, dump_ndarray

__all__ = [
    "Serializable",
    "converter",
    "dump",
    "load",
    "ndarray_deserializer",
    "ndarray_serializer",
    "register_ndarray_serializers",
    "register_type_deserializer",
    "register_type_serializer",
]

SerializableT = typing.TypeVar("SerializableT", bound="Serializable")

logger = logging.getLogger(__name__)


def is_generic_alias(typ: typing.Any) -> bool:
    return hasattr(typ, "__origin__") and typ.__origin__ is not None


def get_origin_class(typ: typing.Any) -> type | None:
    if is_generic_alias(typ):
        return typing.get_origin(typ)
    if isinstance(typ, type):
        return typ
    return None


def is_serializable_type(typ: typing.Any) -> bool:
    origin = get_origin_class(typ)
    if origin is None:
        return False
    try:
        return isinstance(origin, type) and issubclass(origin, Serializable)
    except TypeError:
        return False


def is_optional_type(typ: typing.Any) -> bool:
    # `X | None` (PEP 604) is a `types.UnionType`, which has no `__origin__`
    if typing.get_origin(typ) not in (typing.Union, types.UnionType):
        return False
    return type(None) in typing.get_args(typ)


def is_typed_dict_type(typ: typing.Any) -> bool:
    return (
        isinstance(typ, type)
        and issubclass(typ, dict)
        and hasattr(typ, "__annotations__")
        and hasattr(typ, "__total__")
    )


def is_namedtuple_type(typ: typing.Any) -> bool:
    return (
        isinstance(typ, type)
        and issubclass(typ, tuple)
        and hasattr(typ, "_fields")
        and isinstance(typ._fields, tuple)  # type: ignore[attr-defined]
    )


def is_enum_type(typ: typing.Any) -> bool:
    return isinstance(typ, type) and issubclass(typ, Enum)


def is_ndarray_type(typ: typing.Any) -> bool:
    origin = get_origin_class(typ)
    if isinstance(origin, type) and issubclass(origin, np.ndarray):
        return True
    # A union of array types, such as `NumberArray`, with no `None` among its members.
    if typing.get_origin(typ) in (typing.Union, types.UnionType):
        members = typing.get_args(typ)
        return bool(members) and all(
            member is not type(None) and is_ndarray_type(member) for member in members
        )
    return False


def unwrap_optional(typ: typing.Any) -> tuple[list[typing.Any], bool]:
    if not is_optional_type(typ):
        return [typ], False
    args = [arg for arg in typing.get_args(typ) if arg is not type(None)]
    return args, True


TYPE_SERIALIZERS: dict[
    type[typing.Any],
    typing.Callable[[typing.Any], typing.Any],
] = {}
TYPE_DESERIALIZERS: dict[
    type[typing.Any],
    typing.Callable[[typing.Any], typing.Any],
] = {}
_type_serializers_lock = threading.Lock()
_type_deserializers_lock = threading.Lock()


def register_type_serializer(
    typ: type[typing.Any],
    serializer: typing.Callable[[typing.Any], typing.Any],
) -> None:
    """Registers arg global type serializer for arg specific type. `f(value) -> data`."""
    with _type_serializers_lock:
        TYPE_SERIALIZERS[typ] = serializer


def register_type_deserializer(
    typ: type[typing.Any],
    deserializer: typing.Callable[[typing.Any], typing.Any],
) -> None:
    """Registers arg global type deserializer for arg specific type. `f(data) -> value`."""
    with _type_deserializers_lock:
        TYPE_DESERIALIZERS[typ] = deserializer


def get_primary_types(typ: typing.Any) -> list[typing.Any]:
    result: list[typing.Any] = []
    if typ is type(None):
        return result

    origin = typing.get_origin(typ)
    args = typing.get_args(typ)

    if origin is typing.Union:
        seen = set()
        for arg in args:
            if arg is type(None):
                continue
            for typ in get_primary_types(arg):
                if id(typ) not in seen:
                    seen.add(id(typ))
                    result.append(typ)
        return result

    if origin is not None and args:
        result.append(typ)
        for arg in args:
            arg_origin = get_origin_class(arg)
            if arg_origin is not None and arg_origin not in (
                str,
                int,
                float,
                bool,
                bytes,
                type(None),
            ):
                result.extend(get_primary_types(arg))
        return result

    result.append(typ)
    return result


def get_registered_handler(
    typ: typing.Any,
    registry: typing.Mapping[type[typing.Any], typing.Any],
) -> typing.Any | None:
    """
    Looks up `typ` (or its origin class's MRO) directly in `registry` with
    no Optional/Union/container unwrapping.
    """
    origin = get_origin_class(typ)
    if origin is None:
        return None
    if not isinstance(origin, type):
        return registry.get(origin)

    for base in origin.__mro__:  # type: ignore[arg-type]
        handler = registry.get(base)
        if handler is not None:
            return handler
    return None


def find_type_handler(
    typ: typing.Any,
    registry: typing.Mapping[type[typing.Any], typing.Any],
) -> typing.Any | None:
    for candidate in get_primary_types(typ):
        handler = get_registered_handler(candidate, registry)
        if handler is not None:
            return handler
    return None


def discover_type_serializers(
    fields: typing.Mapping[str, typing.Any],
) -> dict[typing.Any, typing.Callable[[typing.Any], typing.Any]]:
    """
    Returns auto-discover per-type serializers from `TYPE_SERIALIZERS`.

    Keys the result by whichever *specific* type actually had arg direct
    registry hit (e.g. `Animal`, for arg `Tuple[Animal, ...]` field) rather
    than the field's own outer type (`Tuple[Animal, ...]`). The latter is
    never itself arg registry key, and recording it that way would make the
    per-field dump/load loop apply the handler to the whole container
    value instead of mapping it over each element.
    """
    discovered: dict[typing.Any, typing.Any] = {}
    with _type_serializers_lock:
        snapshot = dict(TYPE_SERIALIZERS)

    for field_type in fields.values():
        for candidate in get_primary_types(field_type):
            if candidate in discovered:
                continue
            handler = get_registered_handler(candidate, snapshot)
            if handler is not None:
                discovered[candidate] = handler
    return discovered


def discover_type_deserializers(
    fields: typing.Mapping[str, typing.Any],
) -> dict[typing.Any, typing.Callable[[typing.Any], typing.Any]]:
    """Returns deserializer analogue of `discover_type_serializers`."""
    discovered: dict[typing.Any, typing.Any] = {}
    with _type_deserializers_lock:
        snapshot = dict(TYPE_DESERIALIZERS)

    for field_type in fields.values():
        for candidate in get_primary_types(field_type):
            if candidate in discovered:
                continue
            handler = get_registered_handler(candidate, snapshot)
            if handler is not None:
                discovered[candidate] = handler
    return discovered


converter = cattrs.Converter()


def fallback_unstructure(value: typing.Any) -> typing.Any:
    """Passes a value through, except enums and dtypes, which no store can hold as objects."""
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, np.dtype):
        return value.str if value.kind == "V" else value.name
    return value


def fallback_structure(value: typing.Any, typ: typing.Any) -> typing.Any:
    return value


# Anything that isn't arg generic alias, isn't an `attrs` class, and isn't an
# `Enum` passes through unchanged (e.g. arg raw `np.ndarray` before
# `register_ndarray_serializers()` has been called). `Enum` is explicitly
# excluded here so it falls through to `cattrs`'s
# own native `Enum` support instead of this catch-all identity hook, which
# would otherwise shadow it entirely (breaking every `Enum`-typed field,
# not just ones nested inside arg container).
converter.register_unstructure_hook_func(
    check_func=lambda typ: (
        not is_generic_alias(typ) and not attrs.has(typ) and not is_enum_type(typ)
    ),
    func=fallback_unstructure,
)
converter.register_structure_hook_func(
    check_func=lambda typ: (
        not is_generic_alias(typ) and not attrs.has(typ) and not is_enum_type(typ)
    ),
    func=fallback_structure,
)


def structure_serializable(data: typing.Any, cls: type["Serializable"]) -> "Serializable":
    origin = get_origin_class(cls) or cls
    if isinstance(data, origin):
        return data  # already arg live object (e.g. mixed manual construction)
    return origin.load(data)  # type: ignore[return-value]


def unstructure_serializable(obj: "Serializable") -> typing.Mapping[str, typing.Any]:
    return obj.dump()


converter.register_structure_hook_func(is_serializable_type, structure_serializable)
converter.register_unstructure_hook_func(is_serializable_type, unstructure_serializable)


@functools.cache
def get_field_hints(typ: type[typing.Any]) -> Mapping[str, typing.Any]:
    """
    Resolves the type hints of a named tuple class.

    Resolving them takes longer than converting the tuple, and a state holds thousands of tuples of
    a few classes, so the result is kept for each class.

    :param typ: The named tuple class.
    :returns: The type of each field, by name. It is shared, so it cannot be changed.
    """
    return types.MappingProxyType(typing.get_type_hints(typ, include_extras=False))


def unstructure_namedtuple(value: typing.Any) -> dict[str, typing.Any]:
    hints = get_field_hints(type(value))
    return {
        field: converter.unstructure(
            getattr(value, field),
            unstructure_as=hints.get(field, type(getattr(value, field))),
        )
        for field in value._fields
    }


def structure_namedtuple(data: typing.Any, typ: type[typing.Any]) -> typing.Any:
    if not isinstance(data, Mapping):
        return typ(*data)
    hints = get_field_hints(typ)
    return typ(**{
        field: converter.structure(data[field], hints[field])
        for field in getattr(typ, "_fields", ())
        if field in data and field in hints
    })


converter.register_unstructure_hook_func(is_namedtuple_type, unstructure_namedtuple)
converter.register_structure_hook_func(is_namedtuple_type, structure_namedtuple)


MAXIMUM_MESSAGE_VALUE_CHARACTERS = 200
"""Most characters of a value from a file that an error message shows, so that a message does not
carry a whole array or a document."""


def fallback_union_disambiguator(data: typing.Any, typ: typing.Any) -> typing.Any:
    """
    Returns structure arg `Union` `cattrs` couldn't auto-disambiguate (non-`attrs`
    members, or overlapping required field names).

    Three passes, most-reliable first:

    1. **Exact runtime-type match**: arg member `member` where `type(data) is
       get_origin_class(member)`. Tried first and preferred whenever it
       succeeds. Critical for numeric unions like `bores.typing.Number =
       Union[int, float, np.floating, np.integer]`, where cross-type
       structuring rarely raises (`int`-structuring `3.5` silently
       truncates to `3` instead of erroring), so without this pass the
       naive "try each, keep whichever doesn't raise" strategy silently
       picks the wrong member and loses precision. Confirmed by testing.

    2. **`isinstance` match**: broader than #1 (catches e.g. arg `numpy`
       scalar subclass matching an abstract member like `np.floating`).

    3. **Best-effort fallback** (original behavior): try every remaining
       member, most-specific (non-primitive/`attrs`) first, keep whichever
       structures without raising. Only reached when `data`'s runtime type
       doesn't correspond to any member directly (e.g. structuring arg
       `dict` into an `attrs` class. There's no "exact type" to match on
       for that case). Still inherently best-effort for genuinely
       ambiguous data. Prefer giving `Union` members distinguishable
       required fields (or arg `Serializable` registry with arg `__type__`
       tag) wherever possible.
    """
    members, _ = (
        unwrap_optional(typ) if is_optional_type(typ) else (list(typing.get_args(typ)), False)
    )
    if data is None and type(None) in typing.get_args(typ):
        return None
    non_none = [member for member in members if member is not type(None)]

    errors: list[tuple[typing.Any, Exception]] = []

    exact_matches = [member for member in non_none if get_origin_class(member) is type(data)]
    for member in exact_matches:
        try:
            return converter.structure(data, member)
        except UnsafeDataError:
            raise
        except Exception as exc:
            errors.append((member, exc))

    instance_matches = [
        member
        for member in non_none
        if member not in exact_matches
        and isinstance(get_origin_class(member), type)
        and isinstance(data, get_origin_class(member))  # type: ignore[arg-type]
    ]
    for member in instance_matches:
        try:
            return converter.structure(data, member)
        except UnsafeDataError:
            raise
        except Exception as exc:
            errors.append((member, exc))

    remaining = [
        member
        for member in non_none
        if member not in exact_matches and member not in instance_matches
    ]
    ordered = sorted(
        remaining,
        key=lambda member: attrs.has(get_origin_class(member) or member) is False,
    )
    for member in ordered:
        try:
            return converter.structure(data, member)
        except UnsafeDataError:
            raise
        except Exception as exc:
            errors.append((member, exc))

    shown = repr(data)
    if len(shown) > MAXIMUM_MESSAGE_VALUE_CHARACTERS:
        shown = shown[:MAXIMUM_MESSAGE_VALUE_CHARACTERS] + "..."
    raise DeserializationError(
        f"Could not structure {shown} as any member of {typ}: "
        f"{[(member, str(e)) for member, e in errors]}"
    )


def _needs_fallback_union_disambiguation(typ: typing.Any) -> bool:
    """
    Returns `True` for any `Union` with more than one non-`None` member - both bare
    (`Union[A, B]`) and `Optional`-wrapped (`Optional[Union[A, B]]`, i.e.
    `bores.typing.Number = Union[int, float, np.floating, np.integer]`
    wrapped in `Optional`). A simple `Optional[SomeClass]` (exactly one
    non-`None` member) is excluded so `cattrs`'s own fast native path
    handles it - only excluding by "is this Optional" (rather than "how
    many non-`None` members does it have") let `Optional[Number]` fall
    through ungguarded, since it's Optional *and* multi-member. Confirmed
    by testing.
    """
    if typing.get_origin(typ) is not typing.Union:
        return False
    non_none = [arg for arg in typing.get_args(typ) if arg is not type(None)]
    return len(non_none) > 1


converter.register_structure_hook_factory(
    _needs_fallback_union_disambiguation,
    lambda typ: lambda data, _typ=typ: fallback_union_disambiguator(data, _typ),
)


def ndarray_serializer(array: npt.NDArray) -> dict[str, typing.Any] | npt.NDArray:
    return dump_ndarray(array)


def ndarray_deserializer(data: typing.Any) -> npt.NDArray:
    return deserialize_ndarray(data)


def unstructure_ndarray(obj: npt.NDArray) -> dict[str, typing.Any] | npt.NDArray:
    return dump_ndarray(obj)


def structure_ndarray(data: typing.Any, typ: typing.Any) -> npt.NDArray:
    return deserialize_ndarray(data)


_ndarray_serializers_registered = False
_ndarray_registration_lock = threading.Lock()


def register_ndarray_serializers() -> None:
    global _ndarray_serializers_registered
    with _ndarray_registration_lock:
        if _ndarray_serializers_registered:
            return

        register_type_serializer(typ=np.ndarray, serializer=ndarray_serializer)
        register_type_deserializer(typ=np.ndarray, deserializer=ndarray_deserializer)
        converter.register_unstructure_hook_func(is_ndarray_type, unstructure_ndarray)
        converter.register_structure_hook_func(is_ndarray_type, structure_ndarray)
        _ndarray_serializers_registered = True


def find_container_element_handler(
    typ: typing.Any, active: typing.Mapping[typing.Any, typing.Any]
) -> tuple[str, typing.Any, typing.Any] | None:
    origin = typing.get_origin(typ)
    args = typing.get_args(typ)
    if origin is None or not args:
        return None

    if origin in (dict, Mapping) or (isinstance(origin, type) and issubclass(origin, Mapping)):
        value_type = args[1] if len(args) > 1 else None
        if value_type is None:
            return None

        handler = active.get(value_type)
        if handler is None:
            type_handler = find_type_handler(value_type, active)
            handler = active.get(type_handler) if type_handler is not None else None

        if handler is not None:
            return ("mapping", origin, handler)
        return None

    if origin in (list, tuple, set, frozenset, Sequence, Set, Collection) or (
        isinstance(origin, type) and issubclass(origin, Collection)
    ):
        element_type = args[0]
        if origin is tuple and not (
            (len(args) == 2 and args[1] is Ellipsis) or all(arg == element_type for arg in args)
        ):
            # `tuple[A, B]` holds a different type at each position, so no one element handler fits
            return None
        handler = active.get(element_type)
        if handler is None:
            type_handler = find_type_handler(element_type, active)
            handler = active.get(type_handler) if type_handler is not None else None

        if handler is not None:
            return ("sequence", origin, handler)
        return None

    return None


def find_optional_element_handler(
    typ: typing.Any, active: typing.Mapping[typing.Any, typing.Any]
) -> typing.Any | None:
    """
    Finds the handler of `X` when `typ` is `Optional[X]` (exactly one non-`None` member) and `X` has a
    registered handler in `active`. Returns `None` otherwise.

    Arg field typed `Optional[Limit]` (e.g. `WellState.active_limit`) must apply the
    `Limit` registry handler to the value when it's not `None`, not fall
    through to `cattrs`'s native Union dispatch, which unstructures by the
    value's *runtime* type and bypasses the registry wrapper entirely,
    silently dropping the `__type__` tag needed to load the right subclass
    back.
    """
    if not is_optional_type(typ):
        return None

    args = [arg for arg in typing.get_args(typ) if arg is not type(None)]
    handlers = []
    for inner in args:
        handler = active.get(inner)
        if handler is None:
            type_handler = find_type_handler(inner, active)
            handler = active.get(type_handler) if type_handler is not None else None
        handlers.append(handler)

    if len(args) == 1:
        return handlers[0]

    # `Array[1D] | Array[2D] | None`: the members are all arrays, and an array's wire format
    # carries its own dtype and shape, so one handler decodes any of them
    if all(item is not None for item in handlers) and all(
        typing.get_origin(inner) is np.ndarray for inner in args
    ):
        return handlers[0]
    return None


FieldConverter = typing.Callable[[typing.Any], typing.Any]
"""Dumps or loads the value of one field."""


def find_field_converter(
    field: str, typ: typing.Any, active: typing.Mapping[typing.Any, typing.Any]
) -> FieldConverter | None:
    """
    Finds what the registered handlers do with a field: the handler of its name, of its type, or of
    the type of the elements it contains.

    :param field: Name of the field.
    :param typ: Declared type of the field.
    :param active: Handlers by field name and by type.
    :returns: The converter for the field's values, or `None` if no handler applies.
    """
    by_name = active.get(field)
    if by_name is not None:
        return by_name

    by_type = active.get(typ)
    if by_type is not None:
        return by_type

    container_match = find_container_element_handler(typ, active)
    if container_match is not None:
        kind, origin, handler = container_match
        if kind == "mapping":
            return lambda value: {key: handler(item) for key, item in value.items()}
        if origin is tuple:
            return lambda value: tuple([handler(item) for item in value])
        return lambda value: [handler(item) for item in value]

    optional_handler = find_optional_element_handler(typ, active)
    if optional_handler is not None:
        return lambda value: optional_handler(value) if value is not None else None
    return None


def build_field_dumper(
    field: str, typ: typing.Any, active: typing.Mapping[typing.Any, typing.Any]
) -> FieldConverter:
    """
    Builds the function that dumps the values of one field.

    :param field: Name of the field.
    :param typ: Declared type of the field.
    :param active: Serializers by field name and by type.
    :returns: The function.
    """
    registered = find_field_converter(field=field, typ=typ, active=active)
    if registered is not None:
        return registered

    nested = is_serializable_type(typ)

    def dump_value(value: typing.Any) -> typing.Any:
        if nested and value is not None:
            return value.dump()
        try:
            return converter.unstructure(value, unstructure_as=typ)
        except Exception as exc:
            raise SerializationError(f"Failed to dump field {field!r} of type {typ!r}") from exc

    return dump_value


def build_field_loader(
    field: str, typ: typing.Any, active: typing.Mapping[typing.Any, typing.Any]
) -> FieldConverter:
    """
    Builds the function that loads the values of one field.

    :param field: Name of the field.
    :param typ: Declared type of the field.
    :param active: Deserializers by field name and by type.
    :returns: The function.
    """
    registered = find_field_converter(field=field, typ=typ, active=active)
    if registered is not None:
        return registered

    if is_serializable_type(typ):
        origin_cls = typing.cast(type["Serializable"], get_origin_class(typ))

        def load_nested(value: typing.Any) -> typing.Any:
            try:
                return origin_cls.load(value)
            except UnsafeDataError:
                raise
            except Exception as exc:
                raise DeserializationError(
                    f"Failed to load nested `Serializable` field {field!r} of type {typ!r}"
                ) from exc

        return load_nested

    def load_value(value: typing.Any) -> typing.Any:
        try:
            return converter.structure(value, typ)
        except UnsafeDataError:
            raise
        except Exception as exc:
            raise DeserializationError(f"Failed to load field {field!r} of type {typ!r}") from exc

    return load_value


def build_serializer(
    fields: typing.Mapping[str, typing.Any],
    exclude: typing.Iterable[str] | None = None,
    serializers: typing.Mapping[str | type, typing.Callable[[typing.Any], typing.Any]]
    | None = None,
) -> typing.Callable[["Serializable"], dict[str, typing.Any]]:
    exclude_set = set(exclude) if exclude else set()
    explicit = dict(serializers or {})
    dumpers: dict[str, FieldConverter] | None = None

    def serializer(self) -> dict[str, typing.Any]:
        # The handlers of the fields are looked up once, on the first dump, when every type has
        # been registered
        nonlocal dumpers
        if dumpers is None:
            active = {**discover_type_serializers(fields), **explicit}
            dumpers = {
                field: build_field_dumper(field=field, typ=typ, active=active)
                for field, typ in fields.items()
                if field not in exclude_set
            }
        return {field: dump_value(getattr(self, field)) for field, dump_value in dumpers.items()}

    return serializer


def build_deserializer(
    fields: typing.Mapping[str, typing.Any],
    exclude: typing.Iterable[str] | None = None,
    deserializers: typing.Mapping[str | type, typing.Callable[[typing.Any], typing.Any]]
    | None = None,
) -> typing.Callable[..., "Serializable"]:
    exclude_set = set(exclude) if exclude else set()
    explicit = dict(deserializers or {})
    loaders: dict[str, FieldConverter] | None = None

    @classmethod
    def deserializer(
        cls: type[SerializableT],
        data: typing.Mapping[str, typing.Any],
    ) -> SerializableT:
        nonlocal loaders
        if loaders is None:
            active = {**discover_type_deserializers(fields), **explicit}
            loaders = {
                field: build_field_loader(field=field, typ=typ, active=active)
                for field, typ in fields.items()
                if field not in exclude_set
            }

        derived = get_derived_fields(cls)
        check_known_keys(cls, data=data, known=loaders.keys() | derived | exclude_set)
        return cls(**{
            field: load_value(data[field])
            for field, load_value in loaders.items()
            if field in data and field not in derived
        })

    return deserializer


def check_known_keys(
    cls: type[typing.Any], *, data: typing.Mapping[str, typing.Any], known: typing.Collection[str]
) -> None:
    """
    Reports the keys of `data` that no field of `cls` takes.

    Data that has keys but none of the class's fields is not for this class (a store read with
    the wrong type, or every field renamed), and loading it would give an object of defaults.
    Some unknown keys among known ones are logged, since a renamed field loses its value the
    same way. Keys that start with two underscores belong to the serialization itself.

    :param cls: The class that loads `data`.
    :param data: The dumped object.
    :param known: Names of the fields the class loads, derives or leaves out on purpose.
    :raises DeserializationError: If `data` shares no key with the class.
    """
    unknown = [key for key in data if key not in known and not key.startswith("__")]
    if not unknown:
        return
    if len(unknown) == len(data) and known:
        raise DeserializationError(
            f"The data has no field of {cls.__name__!r}; it has {sorted(unknown)}. It was "
            "probably written by another class or an older version."
        )
    logger.warning(f"{cls.__name__!r} has no field {sorted(unknown)}; their values are ignored")


@functools.cache
def get_derived_fields(cls: type[typing.Any]) -> frozenset[str]:
    """
    Finds the fields a class computes itself. They are dumped but cannot be passed back.

    :param cls: The class.
    :returns: Names of its attrs fields that are declared with `init=False`.
    """
    if not attrs.has(cls):
        return frozenset()
    return frozenset(item.name for item in attrs.fields(cls) if not item.init)


def normalize_optional(typ: typing.Any) -> typing.Any:
    """
    Rewrites a `X | None` annotation as `typing.Optional[X]`.

    Before Python 3.14 the two spellings have different runtime types, and the
    serializer only recognises `typing.Optional`, so a field written `Limit | None`
    would otherwise be passed through without being dumped. Unions with more than
    one non-`None` member are left alone.

    :param typ: A field annotation.
    :returns: The annotation, rewritten if it was a single-member `X | None`.
    """
    if not isinstance(typ, types.UnionType):
        return typ
    members = [arg for arg in typing.get_args(typ) if arg is not type(None)]
    if len(members) == 1 and len(members) < len(typing.get_args(typ)):
        return typing.cast(typing.Any, typing.Optional)[members[0]]
    return typ


class SerializableMeta(type):
    """Metaclass for `Serializable` classes."""

    def __init__(
        cls,
        name: str,
        bases: tuple,
        namespace: dict[str, typing.Any],
        fields: typing.Mapping[str, typing.Any] | None = None,
        dump_exclude: typing.Iterable[str] | None = None,
        load_exclude: typing.Iterable[str] | None = None,
        serializers: typing.Mapping[str | type, typing.Callable[[typing.Any], typing.Any]]
        | None = None,
        deserializers: typing.Mapping[str | type, typing.Callable[[typing.Any], typing.Any]]
        | None = None,
    ):
        super().__init__(name, bases, namespace)
        parent_serializers: dict[typing.Any, typing.Any] = {}
        parent_deserializers: dict[typing.Any, typing.Any] = {}
        parent_fields: dict[str, typing.Any] = {}
        for base_cls in reversed(cls.__mro__[1:-1]):
            if serializable_fields := getattr(base_cls, "__serializable_fields__", None):
                parent_fields.update(serializable_fields)
            if serializable_serializers := getattr(base_cls, "__serializable_serializers__", None):
                parent_serializers.update(serializable_serializers)
            if serializable_deserializers := getattr(
                base_cls, "__serializable_deserializers__", None
            ):
                parent_deserializers.update(serializable_deserializers)

        try:
            module = sys.modules.get(cls.__module__)
            annotations = typing.get_type_hints(
                cls,
                globalns=vars(module) if module is not None else {},
                localns=dict(vars(cls)),
                include_extras=False,
            )
        except (NameError, TypeError) as exc:
            annotations = namespace.get("__annotations__", {})
            warnings.warn(
                f"Could not resolve type hints for {cls.__name__}: {exc}. "
                f"Using raw annotations, which may not work well with "
                f"forward references or complex generics.",
                RuntimeWarning,
                stacklevel=2,
            )

        cls_fields = fields or annotations
        all_fields = {**parent_fields, **cls_fields}
        all_fields = {
            key: normalize_optional(value)
            for key, value in all_fields.items()
            if value is not None and not key.startswith("__")
        }

        all_serializers = {**parent_serializers, **(serializers or {})}
        all_deserializers = {**parent_deserializers, **(deserializers or {})}

        is_abstract_cls = bool(namespace.get("__abstract_serializable__"))
        if not is_abstract_cls and not all_fields:
            raise ValidationError(
                "Serializable subclasses must define fields. If the class "
                "is an abstract base class, set `__abstract_serializable__` to True."
            )

        if all_fields:
            if "__dump__" not in namespace or getattr(
                namespace["__dump__"], "_is_placeholder", False
            ):
                cls.__dump__ = build_serializer(
                    fields=all_fields, exclude=dump_exclude, serializers=all_serializers
                )
            if "__load__" not in namespace or getattr(
                namespace["__load__"], "_is_placeholder", False
            ):
                cls.__load__ = build_deserializer(
                    fields=all_fields,
                    exclude=load_exclude,
                    deserializers=all_deserializers,
                )

        cls.__serializable_fields__ = all_fields
        cls.__serializable_serializers__ = all_serializers
        cls.__serializable_deserializers__ = all_deserializers
        if "__abstract_serializable__" not in namespace:
            cls.__abstract_serializable__ = False


class Serializable(metaclass=SerializableMeta):
    """Base class for serializable / deserializable objects."""

    __abstract_serializable__ = True

    def __init_subclass__(cls, *args: typing.Any, **kwargs: typing.Any) -> None:
        super().__init_subclass__()

    def __dump__(self) -> dict[str, typing.Any]:
        """Dumps the object to arg dictionary. Overridable per-class hook."""
        raise NotImplementedError

    @classmethod
    def __load__(cls: type[Self], data: typing.Mapping[str, typing.Any]) -> Self:
        """Loads an object from arg mapping. Overridable per-class hook."""
        raise NotImplementedError

    __dump__._is_placeholder = True  # type: ignore
    __load__._is_placeholder = True  # type: ignore

    def dump(self) -> dict[str, typing.Any]:
        try:
            return self.__dump__()  # type: ignore[arg-type]
        except Exception as exc:
            raise SerializationError(f"Failed to dump {type(self).__name__!r} object") from exc

    @classmethod
    def load(cls, data: typing.Mapping[str, typing.Any]) -> Self:
        try:
            with entry_budget():
                return cls.__load__(data)  # type: ignore[arg-type]
        except (DeserializationError, UnsafeDataError):
            raise
        except Exception as exc:
            raise DeserializationError(f"Failed to load {cls.__name__!r} object") from exc


def dump(o: Serializable, /) -> dict[str, typing.Any]:
    """Dumps arg `Serializable` object to arg dictionary."""
    return o.dump()


def load(cls: type[SerializableT], data: typing.Mapping[str, typing.Any]) -> SerializableT:
    """Loads arg `Serializable` object from arg dictionary."""
    return cls.load(data)


def unstructure_datetime(value: datetime.datetime) -> str:
    return value.isoformat()


def structure_datetime(data: typing.Any, typ: typing.Any) -> datetime.datetime:
    if isinstance(data, datetime.datetime):
        return data
    return datetime.datetime.fromisoformat(data)


converter.register_unstructure_hook(datetime.datetime, unstructure_datetime)
converter.register_structure_hook(datetime.datetime, structure_datetime)
register_ndarray_serializers()
