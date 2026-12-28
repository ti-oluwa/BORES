"""
Changed copies of frozen objects.

`update(obj, **changes)` returns a copy of `obj` with the named fields changed. The main classes
also have it as a method, so `case.update(...)` and `bores.update(case, ...)` are the same call.

```python
case = case.update(schedule=new_schedule)

# A value can also be a function of the field's current value
case = case.update(
    runspec=lambda runspec: runspec.update(
        newton_options=lambda options: options.update(newton_tolerance=1e-4),
        timer=lambda timer: timer.update(simulation_time=3650),
    )
)
```

An update is shallow: what is not named is shared with the original. The class's validators and
`__attrs_post_init__` run again on the copy.
"""

import difflib
import functools
import inspect
import types
import typing

import attrs

from bores.errors import ValidationError

__all__ = [
    "UNSET",
    "Change",
    "Unset",
    "collect_changes",
    "resolve_changes",
    "update",
]

T = typing.TypeVar("T")

Change = typing.Union[T, typing.Callable[[T], T]]  # noqa: UP007
"""A new value for a field, or a function that turns the current value into the new one."""


class Unset:
    """The type of `UNSET`."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET = Unset()
"""The default of an `update` argument: the field is left as it is. `None` is a value, so it cannot play this part."""

TRANSFORM_TYPES = (
    types.FunctionType,
    types.MethodType,
    types.BuiltinFunctionType,
    functools.partial,
)
"""
What counts as a function of the current value when it is given for a field. An object that merely
has `__call__` (an `Action`, a `Metric`) is a value, since it is what some fields hold.
"""


def collect_changes(arguments: typing.Mapping[str, typing.Any]) -> dict[str, typing.Any]:
    """
    Gathers the changes an `update` method was given from its `locals()`.

    :param arguments: The method's `locals()`.
    :returns: The arguments that are not `self` and not `UNSET`.
    """
    return {
        name: value
        for name, value in arguments.items()
        if name != "self" and not isinstance(value, Unset)
    }


@functools.cache
def get_updatable_fields(cls: type) -> dict[str, attrs.Attribute]:
    """
    The fields of an attrs class that `update` may change, by the name a caller uses.

    A field can be changed if it is an argument of `__init__` and is not private. `init=False`
    fields are the object's own cache or runtime state, so they are rebuilt, never copied.

    :param cls: An attrs class.
    :returns: The attribute of each updatable field, by its `__init__` argument name.
    """
    return {
        field.alias: field
        for field in attrs.fields(cls)
        if field.init and not field.name.startswith("_")
    }


@functools.cache
def holds_a_function(field: attrs.Attribute) -> bool:
    """
    Whether a field is declared to hold a function, so a function given for it is the value.

    :param field: An attrs attribute.
    :returns: `True` if its annotation mentions `Callable`.
    """
    return "Callable" in str(field.type)


def is_transform(value: typing.Any) -> bool:
    """
    :param value: What was given for a field.
    :returns: Whether it is a function of the field's current value, to be called.
    """
    return isinstance(value, TRANSFORM_TYPES) and not inspect.isclass(value)


def describe(obj: typing.Any) -> str:
    """
    :param obj: Any object.
    :returns: The name of its class, for messages.
    """
    return type(obj).__name__


def as_validation_error(error: Exception, where: str) -> ValidationError:
    """
    The error an update reports: always a `ValidationError` (so one `except` covers every Python
    version), of the same class if the error already is one, saying where it happened.

    :param error: What was raised.
    :param where: Where, e.g. `while updating RunSpec.timer`.
    :returns: The error to raise from `error`.
    """
    message = (
        f"{where}: {error}"
        if isinstance(error, ValidationError)
        else (f"{where}: {type(error).__name__}: {error}")
    )
    try:
        return (
            type(error)(message)
            if isinstance(error, ValidationError)
            else ValidationError(message)
        )
    except TypeError:
        return ValidationError(message)


def resolve_values(
    owner: str,
    current: typing.Mapping[str, typing.Any],
    changes: typing.Mapping[str, typing.Any],
    *,
    functions: typing.Collection[str] = (),
) -> dict[str, typing.Any]:
    """
    Turns the changes asked for into the values to set: a function is called with the field's
    current value, and a field that ends up unchanged is dropped.

    :param owner: Name of the class being updated, for messages.
    :param current: The updatable fields and their current values.
    :param changes: What the caller asked for, by field name.
    :param functions: Fields that hold a function, which are never called.
    :returns: The new value of each field that really changes.
    :raises ValidationError: If a name is not an updatable field.
    """
    unknown = [name for name in changes if name not in current]
    if unknown:
        hints = []
        for name in unknown:
            match = difflib.get_close_matches(name, list(current), n=1, cutoff=0.6)
            hints.append(f"{name!r}" + (f" (did you mean {match[0]!r}?)" if match else ""))
        raise ValidationError(
            f"{owner} has no updatable field {', '.join(hints)}. "
            f"Updatable: {', '.join(sorted(current))}."
        )

    resolved: dict[str, typing.Any] = {}
    for name, value in changes.items():
        if name not in functions and is_transform(value):
            try:
                value = value(current[name])
            except Exception as error:
                raise as_validation_error(error, f"while updating {owner}.{name}") from error
        if value is not current[name]:
            resolved[name] = value
    return resolved


def resolve_changes(
    obj: typing.Any, changes: typing.Mapping[str, typing.Any]
) -> dict[str, typing.Any]:
    """
    The values an `update` of an attrs object would set, checked against its fields.

    :param obj: An attrs instance.
    :param changes: What the caller asked for, by field name.
    :returns: The new value of each field that really changes.
    :raises ValidationError: If a name is not an updatable field, or `unit_system` is given.
    """
    fields = get_updatable_fields(type(obj))
    if "unit_system" in changes and "unit_system" in fields:
        raise ValidationError(
            f"{describe(obj)}.update cannot change `unit_system`: that would relabel its values "
            "without converting them. Use `.convert(UnitSystem.X)`."
        )
    current = {name: getattr(obj, field.name) for name, field in fields.items()}
    functions = [name for name, field in fields.items() if holds_a_function(field)]
    return resolve_values(describe(obj), current, changes, functions=functions)


def rebuild(obj: typing.Any, resolved: typing.Mapping[str, typing.Any]) -> typing.Any:
    """
    Builds the copy of an attrs object with the resolved values, running its validators.

    :param obj: An attrs instance.
    :param resolved: What `resolve_changes` returned.
    :returns: `obj` itself if nothing changes, otherwise the copy.
    """
    if not resolved:
        return obj
    try:
        return attrs.evolve(obj, **resolved)
    except Exception as error:
        raise as_validation_error(
            error, f"while updating {describe(obj)} with {', '.join(resolved)}"
        ) from error


@functools.singledispatch
def update(obj: T, /, **changes: typing.Any) -> T:
    """
    Returns a copy of `obj` with some fields changed.

    Works on attrs classes, `Reservoir`, `BlackOilModel`, dicts and named tuples. The original is
    left as it is, and what is not changed is shared with the copy.

    A value can be a function of the field's current value:

    ```python
    case = bores.update(
        case,
        runspec=lambda runspec: bores.update(
            runspec, newton_options=lambda options: bores.update(options, newton_tolerance=1e-4)
        ),
    )
    ```

    Only a function, lambda, method or `functools.partial` is called. Any other object is the new
    value, even one that can be called.

    :param obj: The object to update.
    :param changes: The fields to change, by name, as a value or a function of the current one.
    :returns: The copy, or `obj` itself if nothing changes.
    :raises ValidationError: If a name is not an updatable field (the closest one is suggested),
        or the object's own checks reject the result.
    :raises TypeError: If `obj` is of a type that cannot be updated, such as an array.
    """
    if attrs.has(type(obj)):
        return rebuild(obj, resolve_changes(obj, changes))
    method = getattr(type(obj), "update", None)
    if method is not None and not isinstance(obj, (dict, tuple)):
        return method(obj, **changes)
    raise TypeError(
        f"Cannot update a {describe(obj)}. Update works on attrs classes, Reservoir, "
        "BlackOilModel, dicts and tuples; for an array, give the owning object a new array."
    )


@update.register(dict)
def update_dict(obj: dict, /, **changes: typing.Any) -> dict:
    """
    Updates a dict.

    :param obj: The dict.
    :param changes: Keys to set, as values or functions of the current value.
    :returns: A new dict, or `obj` if nothing changes.
    """
    resolved = {}
    for key, value in changes.items():
        if is_transform(value):
            if key not in obj:
                raise ValidationError(f"dict has no key {key!r} to give a function.")
            value = value(obj[key])

        if key not in obj or value is not obj[key]:
            resolved[key] = value
    return {**obj, **resolved} if resolved else obj


@update.register(tuple)
def update_tuple(obj: tuple, /, **changes: typing.Any) -> tuple:
    """
    Updates a named tuple by field name.

    :param obj: The named tuple.
    :param changes: Fields to change, as values or functions of the current value.
    :returns: A new named tuple, or `obj` if nothing changes.
    :raises TypeError: If `obj` is a plain tuple, which has no field names.
    """
    fields = getattr(obj, "_fields", None)
    if fields is None:
        raise TypeError("Only a named tuple can be updated, by field name.")
    
    resolved = resolve_values(describe(obj), dict(zip(fields, obj, strict=True)), changes)
    return obj._replace(**resolved) if resolved else obj  # type: ignore[attr-defined]
