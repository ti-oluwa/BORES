"""The parts of a case that one run leaves out."""

import difflib
import typing

import attrs
from typing_extensions import Self

from bores.errors import ValidationError
from bores.types import Boolean

__all__ = ["BOUNDARY_KINDS", "DisabledComponents"]

BOUNDARY_KINDS: tuple[str, ...] = (
    "aquifers",
    "constant_pressure",
    "constant_flux",
    "productivity_index",
)
"""The kinds of boundary condition `DisabledComponents.boundaries` can switch off."""

Selector = bool | tuple[str, ...]
ConnectionSelector = bool | tuple[tuple[str, bool | tuple[int, ...]], ...]


def as_selector(value: typing.Any) -> Selector:
    """
    Turns what a user gives for a selector into `False`, `True` or a tuple of names.

    :param value: `True`, `False`, `None`, a name or a collection of names.
    :returns: `False` for nothing, `True` for all, or the names as a tuple without repeats.
    :raises ValidationError: If an empty collection is given.
    """
    if value is None or value is False:
        return False
    if value is True:
        return True
    names = (value,) if isinstance(value, str) else tuple(dict.fromkeys(value))
    if not names:
        raise ValidationError("A selector of what to disable cannot be empty. Use `False`.")
    return names


def as_connections(value: typing.Any) -> ConnectionSelector:
    """
    Turns what a user gives for `connections` into `False`, `True` or a tuple of
    `(well, layers)` pairs, where `layers` is `True` for every connection of the well.

    :param value: `True`, `False`, `None`, or a mapping of well name to layer number(s) or `True`.
    :returns: The normal form, which is hashable.
    :raises ValidationError: If a well is given no layer, or a layer is below 1.
    """
    if value is None or value is False:
        return False
    if value is True:
        return True
    pairs: dict[str, Boolean | tuple[int, ...]] = {}
    for well, layers in dict(value).items():
        if layers is True:
            pairs[well] = True
            continue
        layer_numbers = (layers,) if isinstance(layers, int) else tuple(sorted(set(layers)))
        if not layer_numbers or any(layer < 1 for layer in layer_numbers):
            raise ValidationError(
                f"The layers to disable on well {well!r} must be 1-based layer numbers, or True."
            )
        pairs[well] = layer_numbers
    if not pairs:
        raise ValidationError("`connections` cannot be empty. Use `False`.")
    return tuple(pairs.items())  # type: ignore[return-value]


def closest(name: str, valid: typing.Iterable[str]) -> str:
    """The sentence that lists the valid names and the one closest to `name`, if any."""
    valid = tuple(valid)
    by_lower = {item.lower(): item for item in valid}
    near = difflib.get_close_matches(name.lower(), by_lower, n=1)
    hint = f" Did you mean {by_lower[near[0]]!r}?" if near else ""
    return f"Valid names are {list(valid)}.{hint}"


@attrs.frozen(kw_only=True, slots=True)
class DisabledComponents:
    """
    The parts of a case that a run leaves out, as if the case had been built without them.

    Each field is `False` (keep), `True` (leave out all of it) or the names of what to leave
    out. A name that the case does not have is refused when the case is checked.
    """

    wells: Selector = attrs.field(default=False, converter=as_selector)
    """Wells to switch off. They stay in the case but flow nothing, and no schedule item can switch them on."""

    connections: ConnectionSelector = attrs.field(default=False, converter=as_connections)
    """Connections to shut, as a mapping of a well name to its 1-based layer numbers, or `True` for all of the well's connections. The well stays on, and no schedule item can open these."""

    schedule: Selector = attrs.field(default=False, converter=as_selector)
    """Schedule items to drop, by name. `True` drops every item. The report times stay."""

    aquifers: Selector = attrs.field(default=False, converter=as_selector)
    """Aquifers to take out, by name. `True` takes out every aquifer."""

    boundaries: Selector = attrs.field(default=False, converter=as_selector)
    """Kinds of boundary condition to take out, from `BOUNDARY_KINDS`. `True` takes out every boundary condition."""

    @boundaries.validator  # type: ignore[attr-defined,union-attr]
    def _check_boundaries(self, _: attrs.Attribute, value: Selector) -> None:
        if isinstance(value, tuple):
            unknown = [kind for kind in value if kind not in BOUNDARY_KINDS]
            if unknown:
                raise ValidationError(
                    f"Unknown kinds of boundary condition {unknown}. "
                    f"Valid kinds are {list(BOUNDARY_KINDS)}."
                )

    @property
    def is_empty(self) -> Boolean:
        """Whether nothing is disabled."""
        return all(getattr(self, field.name) is False for field in attrs.fields(type(self)))

    def merge(self, other: "DisabledComponents") -> Self:
        """
        Combines two sets, so that what either disables is disabled.

        :param other: The set to add.
        :returns: A new set.
        """
        merged: dict[str, typing.Any] = {}
        for field in attrs.fields(type(self)):
            mine, theirs = getattr(self, field.name), getattr(other, field.name)
            if mine is True or theirs is True:
                merged[field.name] = True
            elif mine is False or theirs is False:
                merged[field.name] = mine or theirs
            elif field.name == "connections":
                combined: dict[str, typing.Any] = dict(mine)
                for well, layers in theirs:
                    old = combined.get(well, ())
                    combined[well] = (
                        True if layers is True or old is True else tuple(sorted({*old, *layers}))
                    )
                merged[field.name] = combined
            else:
                merged[field.name] = tuple(dict.fromkeys((*mine, *theirs)))
        return type(self)(**merged)  # type: ignore[return-value]

    def check_names(
        self,
        *,
        wells: typing.Collection[str],
        schedule: typing.Collection[str],
        aquifers: typing.Collection[str],
    ) -> list[str]:
        """
        Lists what this set names that the case does not have.

        :param wells: The case's well names.
        :param schedule: The case's schedule item names.
        :param aquifers: The case's aquifer names.
        :returns: One message per unknown name, each with the valid names and the closest match.
        """
        problems: list[str] = []
        pairs = (
            ("well", self.wells, wells),
            ("schedule item", self.schedule, schedule),
            ("aquifer", self.aquifers, aquifers),
            (
                "well in `connections`",
                tuple(well for well, _ in self.connections)
                if isinstance(self.connections, tuple)
                else False,
                wells,
            ),
        )
        for label, requested, valid in pairs:
            if isinstance(requested, tuple):
                problems.extend(
                    f"The case has no {label} {name!r}. {closest(name, valid)}"
                    for name in requested
                    if name not in valid
                )
        return problems
