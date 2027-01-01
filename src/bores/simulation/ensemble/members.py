"""
The members of an ensemble: what each one runs, and how much memory it is expected to take.

A member is a built case, a `DeckMember` (a deck and the changes that make the member differ) or a
function that builds the case. A deck or a function is the light form: its case is built just before
the member runs and dropped when it ends, so only running members take memory.
"""

import collections.abc
import contextlib
import hashlib
import os
import re
import typing
from pathlib import Path

import attrs
import numpy as np

from bores.deck.file import DEFAULT_KEYWORDS, DeckFile
from bores.deck.keywords.solution import tvdpf_tracer
from bores.errors import ValidationError
from bores.files.names import is_reserved_name, to_path
from bores.grids.base import CellStatus
from bores.reservoir.temperature import Temperature
from bores.schedule.summary import SummaryReport
from bores.simulation.case.base import SimulationCase
from bores.simulation.ensemble.resources.planning import (
    MEMORY_PER_CELL,
    WORKER_MEMORY_FLOOR,
    estimate_member_memory,
)
from bores.types import Boolean, Integer, Number, TextOrPath, UnitSystem
from bores.wells.model import TubingPerformance

__all__ = ["DeckMember", "Member", "MemberSource", "count_active_cells", "estimate_memory"]

VALID_ID = re.compile(r"[A-Za-z0-9_]([A-Za-z0-9._-]*[A-Za-z0-9_-])?")
"""What a member id or an ensemble name may be, so it can name a directory on every platform."""


ID_LENGTH_LIMIT = 200
"""Characters an id may have. A file name takes 255 bytes on most systems, and the id is part of
paths and of run ids. It is a fact of the systems, so it is not a setting."""


PATH_LENGTH_LIMIT = 4096
"""A `str` at least this long is deck text, not a path."""


class LastDeck:
    """
    The deck a worker parsed last, so that members of one deck parse it once. Parsing is most of
    what building a case from a deck costs when only a few settings differ.

    It holds one deck, since members of an ensemble come in order and a second one would only keep
    more memory. It is off in the process that iterates over the ensemble, which has no use for it.
    """

    def __init__(self) -> None:
        self.is_enabled = False
        """Whether `build` keeps and reuses the deck."""
        self._key: tuple[typing.Any, ...] | None = None
        self._deck: DeckFile | None = None

    @staticmethod
    def make_key(*, source: TextOrPath, settings: typing.Mapping[str, typing.Any]) -> tuple:
        """
        :param source: The path of the deck, or its text as a `str` or `bytes`.
        :param settings: What is given to `DeckFile` besides it.
        :returns: What tells that two members read the same deck: the same file, not changed since,
            or the same text, with the same settings. A deck given as text is told by its length
            and digest, so that the key does not hold a copy of it.
        """
        identity: tuple[typing.Any, ...]
        if isinstance(source, bytes):
            identity = ("bytes", len(source), hashlib.sha256(source).digest())
        elif isinstance(source, str) and (
            "\n" in source or "\r" in source or len(source) >= PATH_LENGTH_LIMIT
        ):
            encoded = source.encode("utf-8", "surrogatepass")
            identity = ("text", len(encoded), hashlib.sha256(encoded).digest())
        else:
            name = os.fsdecode(source)
            stamp: tuple[int | None, int | None] = (None, None)
            # A `str` that names no file is a lone keyword or an error `DeckFile` reports
            with contextlib.suppress(OSError, ValueError):
                status = os.stat(name)
                stamp = (status.st_mtime_ns, status.st_size)
            identity = ("path", name, *stamp)
        return (identity, tuple(sorted((key, repr(value)) for key, value in settings.items())))

    def load(self, *, source: TextOrPath, settings: typing.Mapping[str, typing.Any]) -> DeckFile:
        """
        :param source: The path or the text of the deck.
        :param settings: What is given to `DeckFile` besides it.
        :returns: The parsed deck, the one kept if it is the same.
        """
        if not self.is_enabled:
            return DeckFile(source, **settings)

        key = self.make_key(source=source, settings=settings)
        if self._key != key or self._deck is None:
            self._deck = self._key = None
            self._deck = DeckFile(source, **settings)
            self._key = key
        return self._deck

    def clear(self) -> None:
        """Lets go of the deck."""
        self._key = self._deck = None


LAST_DECK = LastDeck()
"""The deck this process parsed last, if it is a worker."""


def _rebuild_deck_member(fields: dict[str, typing.Any]) -> "DeckMember":
    """Makes a `DeckMember` from its fields, for a pickle."""
    return DeckMember(**fields)


def keep_text(deck: "DeckFile | TextOrPath") -> "DeckFile | str | bytes | Path":
    """
    :param deck: What a `DeckMember` was given.
    :returns: A path-like as a `Path`. A `str` or `bytes`, which may be deck text, and a
        `DeckFile` are kept as they are.
    """
    if isinstance(deck, os.PathLike):
        return to_path(deck)
    return deck


@attrs.frozen(kw_only=True, eq=False)
class DeckMember:
    """
    A member's case as a recipe: a deck, the options to load it with, and the changes that make the
    member differ from the others.

    Give the deck as a path unless it is parsed already. A worker process then reads it itself and
    the parent holds nothing. A `DeckFile` is used as it is in this process, which saves parsing it
    for every member that shares it. It cannot be pickled, so a pickle of the member keeps its path,
    encoding, unit system and strictness, and the deck is read again.
    """

    deck: DeckFile | str | bytes | Path = attrs.field(converter=keep_text)
    """The deck: a path, deck text (whatever `DeckFile` takes) or a parsed `DeckFile`."""

    encoding: str | None = None
    """Text encoding of the deck file, `DeckFile`'s default if not given. Not for a `DeckFile`."""

    unit_system: UnitSystem | None = None
    """Unit system of the deck, found in the deck if not given. Not for a `DeckFile`."""

    strict: Boolean | None = None
    """Whether a malformed deck is an error (see `DeckFile`). Not for a `DeckFile`."""

    title: str | None = None
    """Title of the case, the deck's own if not given."""

    include_root: Path | None = attrs.field(
        default=None, converter=attrs.converters.optional(to_path)
    )
    """The directory every `INCLUDE`d file of the deck has to be in, as `DeckFile` takes it. Not for
    a `DeckFile`, which has its own."""

    maximum_grid_cells: Integer | None = None
    """The most cells the grid of the deck may have, as `DeckFile` takes it. Not for a `DeckFile`,
    which has its own."""

    maximum_copy_operations: Integer | None = None
    """The most records that may be replayed to resolve the `COPY` records of one array, as
    `DeckFile` takes it. Not for a `DeckFile`, which has its own."""

    temperature: Temperature | Number | None = None
    """Reservoir temperature, as `SimulationCase.from_deck` takes it."""

    tubing_performance: (
        TubingPerformance | typing.Mapping[str, TubingPerformance | None] | None
    ) = None
    """What relates each well's BHP to its THP, as `SimulationCase.from_deck` takes it."""

    options: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """Any other argument of `SimulationCase.from_deck`, by name."""

    changes: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """
    Arguments of `SimulationCase.update` for the loaded case, by name. 
    For a worker process, a change that is a function has to be a module-level one.
    """

    def __attrs_post_init__(self) -> None:
        if isinstance(self.deck, DeckFile):
            given = [
                name
                for name in (
                    "encoding",
                    "unit_system",
                    "strict",
                    "include_root",
                    "maximum_grid_cells",
                    "maximum_copy_operations",
                )
                if getattr(self, name) is not None
            ]
            if given:
                raise ValidationError(
                    f"The deck is parsed already, so {', '.join(given)} cannot be changed. Give "
                    "them to its `DeckFile`, or give the path of the deck instead."
                )

    def __reduce__(self) -> tuple[typing.Callable[..., "DeckMember"], tuple[dict]]:
        """
        Pickles a parsed deck as what it takes to read it again.

        :raises ValidationError: If the deck was not read from a file, or has keywords of its own.
        """
        fields = {field.name: getattr(self, field.name) for field in attrs.fields(DeckMember)}
        deck = self.deck
        if isinstance(deck, DeckFile):
            if deck.path is None:
                raise ValidationError(
                    "A deck parsed from text cannot be sent to another process. Give the member "
                    "the path of the deck, or its text."
                )

            defaults = {keyword.name: keyword for keyword in DEFAULT_KEYWORDS}
            custom = sorted(
                name
                for name, keyword in deck._registry.items()
                if defaults.get(name) is not keyword and tvdpf_tracer(name) is None
            )
            if custom:
                raise ValidationError(
                    f"A deck with its own keywords ({', '.join(custom)}) cannot be sent to another "
                    "process. Build the case in a module-level function instead."
                )
            fields.update(
                deck=deck.path,
                encoding=deck.encoding,
                unit_system=deck.unit_system,
                strict=deck.strict,
                include_root=deck.include_root,
                maximum_grid_cells=deck.maximum_grid_cells,
                maximum_copy_operations=deck.maximum_copy_operations,
            )
        return _rebuild_deck_member, (fields,)

    def build(self) -> SimulationCase:
        """
        Loads the deck and applies the changes.

        :returns: The case.
        """
        deck = self.deck
        if not isinstance(deck, DeckFile):
            settings: dict[str, typing.Any] = {
                "encoding": self.encoding,
                "unit_system": self.unit_system,
                "strict": self.strict,
                "include_root": self.include_root,
                "maximum_grid_cells": self.maximum_grid_cells,
                "maximum_copy_operations": self.maximum_copy_operations,
            }
            deck = LAST_DECK.load(
                source=deck,
                settings={name: value for name, value in settings.items() if value is not None},
            )
        case = SimulationCase.from_deck(
            deck,
            title=self.title,
            temperature=self.temperature,
            tubing_performance=self.tubing_performance,
            **self.options,
        )
        return case.update(**self.changes) if self.changes else case


def check_id(*, value: str, what: str) -> None:
    """Refuses an id that could not name a directory."""
    if len(value) > ID_LENGTH_LIMIT:
        raise ValidationError(
            f"{what} {value[:40]!r}... is not valid: it has {len(value)} characters and at most "
            f"{ID_LENGTH_LIMIT} are allowed."
        )
    if not VALID_ID.fullmatch(value):
        raise ValidationError(
            f"{what} {value!r} is not valid: use letters, digits, `_`, `-` and `.`, and do not "
            "start with `-` or `.` or end with `.`."
        )
    if is_reserved_name(value):
        raise ValidationError(
            f"{what} {value!r} is not valid: Windows has a device of that name, so it cannot name a "
            "directory there."
        )


@attrs.frozen(kw_only=True, eq=False)
class Member:
    """One run of an ensemble: its id, its case or how to build it, and what sets it apart."""

    case: SimulationCase | DeckMember | typing.Callable[..., SimulationCase]
    """
    The case, a `DeckMember`, or a function that builds the case and is called with `parameters` as
    its keyword arguments. The function is called where the member runs, just before it does. For a
    worker process it has to be a module-level function.
    """

    id: str | None = None
    """
    Name of the member, unique in the ensemble without regard to case. 
    Its position if not given.
    """

    parameters: typing.Mapping[str, typing.Any] = attrs.field(factory=dict)
    """What sets the member apart, such as one entry of `sample_latin_hypercube`. It is kept with
    the result, and is the arguments of `case` when that is a function."""

    memory: Integer | None = None
    """Bytes the member is expected to use, estimated if not given."""

    priority: Integer = 0
    """Members with a higher priority start first."""

    def __attrs_post_init__(self) -> None:
        if self.id is not None:
            check_id(value=self.id, what="The member id")
        if not isinstance(self.case, (SimulationCase, DeckMember)) and not callable(self.case):
            raise ValidationError(
                "A member's `case` must be a `SimulationCase`, a `DeckMember` or a function that "
                f"builds a case, but is a {type(self.case).__name__}."
            )

    def build_case(self) -> SimulationCase:
        """
        Makes the case the member runs. A case that exists already is copied with
        `SimulationCase.update`, so running the member leaves it as it is.

        :returns: A case that no other run uses.
        :raises ValidationError: If the member's function returns something else.
        """
        if isinstance(self.case, DeckMember):
            return self.case.build()

        case = self.case if isinstance(self.case, SimulationCase) else self.case(**self.parameters)
        if not isinstance(case, SimulationCase):
            raise ValidationError(
                "The function that builds the case must return a `SimulationCase`, but returned "
                f"a {type(case).__name__}."
            )
        # Any change makes a copy, with its own timer and well arrays
        return case.update(summary=SummaryReport())


MemberSource: typing.TypeAlias = (
    Member
    | DeckMember
    | SimulationCase
    | DeckFile
    | TextOrPath
    | typing.Callable[..., SimulationCase]
)
"""What an `Ensemble` makes a member from. A `DeckFile`, a path or deck text is loaded with no
options."""


def build_members(sources: typing.Iterable[MemberSource]) -> tuple[Member, ...]:
    """Makes the members of an ensemble, numbering those without an id."""
    if isinstance(sources, (str, bytes, os.PathLike)) or not isinstance(
        sources, collections.abc.Iterable
    ):
        raise ValidationError(
            "An ensemble takes several cases, decks or members, but was given one "
            f"{type(sources).__name__}. Put it in a list."
        )

    members = []
    for index, source in enumerate(sources):
        if isinstance(source, (str, bytes, os.PathLike, DeckFile)):
            source = DeckMember(deck=source)
        member = source if isinstance(source, Member) else Member(case=source)  # type: ignore[arg-type]
        members.append(member if member.id is not None else attrs.evolve(member, id=str(index)))
    return tuple(members)


def estimate_memory(
    member: Member,
    *,
    worker_floor: Integer = WORKER_MEMORY_FLOOR,
    memory_per_cell: Integer = MEMORY_PER_CELL,
) -> int | None:
    """
    Says how much memory a member is expected to use.

    :param member: The member.
    :param worker_floor: Bytes of a worker that holds no case.
    :param memory_per_cell: Workspace bytes per cell.
    :returns: Bytes: what the member says, or an estimate from the cells of its case. `None` if the
        case is not built yet, so nothing is known.
    """
    if member.memory is not None:
        return int(member.memory)
    if isinstance(member.case, SimulationCase):
        return estimate_member_memory(
            cell_count=count_active_cells(member.case),
            worker_floor=worker_floor,
            memory_per_cell=memory_per_cell,
        )
    return None


def count_active_cells(case: SimulationCase) -> int:
    """
    :param case: A case.
    :returns: The cells its grid marks active. The run may leave out more, such as those with
        almost no pore volume.
    """
    grid = case.model.reservoir.grid
    if grid.cell_statuses is None:
        return int(grid.n_cells)
    return int(np.count_nonzero(grid.cell_statuses == CellStatus.ACTIVE))
