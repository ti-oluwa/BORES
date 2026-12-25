"""
What tells a resumed run whether a member is the one that finished earlier: its parameters and its
source, both as text that is kept in the result file.

Equal values give equal text in every process. Where that cannot be promised for different ones,
such as two lambdas made in one place, the text has the `OPAQUE` mark.
"""

import dataclasses
import enum
import functools
import hashlib
import inspect
import json
import os
import pickle
import typing
from pathlib import Path

import attrs
import numpy as np

from bores.deck.file import DeckFile
from bores.reservoir.model import Reservoir
from bores.schedule.summary import SummaryReport
from bores.simulation.case.base import SimulationCase
from bores.simulation.ensemble.members import DeckMember, Member
from bores.simulation.ensemble.results.files import to_plain
from bores.types import Boolean

__all__ = [
    "Digester",
    "describe_source",
    "describe_source_alternatives",
    "dump_parameters",
    "is_opaque",
    "make_plain",
]

OPAQUE = "cannot be told apart"
"""Mark in the text of a value that another value can have too. It is part of the files' format, so
it is not a setting."""

HASH_BLOCK_BYTES = 1 << 20
"""Bytes of a deck file read at a time to hash it."""

DIGEST_BYTES = 8
"""Length of a digest. It tells the members of one directory apart, so it can be short."""


def is_opaque(text: str) -> Boolean:
    """
    :param text: A text made by `dump_parameters` or `describe_source`.
    :returns: Whether a different value could have the same text.
    """
    return OPAQUE in text


def _has_name(value: typing.Any) -> Boolean:
    """Whether a value is a class or a function, which its module and name stand for."""
    return isinstance(value, type) or (callable(value) and hasattr(value, "__qualname__"))


def _name(value: typing.Any) -> str:
    """The module and name of a class, a function or, for anything else, its class."""
    named = value if _has_name(value) else type(value)
    return f"{getattr(named, '__module__', None)}.{named.__qualname__}"


def _is_local(value: typing.Any) -> Boolean:
    """Whether a class or function was made inside a function, so that others can have its name."""
    return "<" in value.__qualname__


class Digester:
    """
    Makes short digests of values of any kind that are the same in every process.

    A class with fields (`attrs` or `dataclasses`) counts by its class and the fields it is made
    with, so what it caches does not matter. Mappings and sets count without their order. Anything
    else that Python cannot look into counts by its pickle. A value met before is not read again, so
    members that share arrays are cheap.
    """

    def __init__(self) -> None:
        self._known: dict[int, tuple[bytes, Boolean]] = {}
        self._kept: list[typing.Any] = []
        """The values in `_known`, so that no other value gets the id of one."""

    def compute(self, value: typing.Any) -> tuple[str, Boolean]:
        """
        :param value: The value.
        :returns: Its digest, and whether a different value has a different one.
        """
        digest, is_exact = self._visit(value)
        return digest.hex(), is_exact

    def _visit(self, value: typing.Any) -> tuple[bytes, Boolean]:
        """`compute`, with the digest as bytes."""
        if value is None or type(value) in (bool, int, float, str, bytes):
            return self._combine(type(value).__name__, repr(value).encode()), True
        if id(value) in self._known:
            return self._known[id(value)]

        # A value that holds itself is met again before it is done
        self._known[id(value)] = (b"itself", True)
        self._kept.append(value)
        result = self._known[id(value)] = self._read(value)
        return result

    def _read(self, value: typing.Any) -> tuple[bytes, Boolean]:
        """Digests a value that is not a plain number or text."""
        if isinstance(value, enum.Enum):
            return self._combine("enum", _name(value).encode(), value.name.encode()), True
        if isinstance(value, np.ndarray) and not value.dtype.hasobject:
            header = f"{value.dtype.str}{value.shape}".encode()
            return self._combine("array", header, np.ascontiguousarray(value).tobytes()), True
        if inspect.ismethod(value):
            return self._visit_all("method", [value.__func__, value.__self__])
        if _has_name(value):
            return self._combine("name", _name(value).encode()), not _is_local(value)
        if isinstance(value, functools.partial):
            return self._visit_all("partial", [value.func, value.args, value.keywords])
        if isinstance(value, typing.Mapping):
            entries = [self._visit_all("entry", entry) for entry in value.items()]
            return self._combine_all("mapping", sorted(entries))
        if isinstance(value, (set, frozenset)):
            return self._combine_all("set", sorted(self._visit(item) for item in value))
        if isinstance(value, (list, tuple)):
            return self._visit_all(_name(value), value)
        if isinstance(value, Reservoir):
            # It is a plain class, whose pickle has the transmissibilities it computed since
            return self._visit_all(
                _name(value),
                [value.grid, value.rock, value.regions, value.faults, value.unit_system],
            )
        if attrs.has(type(value)):
            names = [
                field.name
                for field in attrs.fields(type(value))
                if field.init and not self._is_unchanged_default(value, field)
            ]
            return self._visit_all(_name(value), [getattr(value, name, None) for name in names])
        if dataclasses.is_dataclass(value):
            names = [field.name for field in dataclasses.fields(value) if field.init]
            return self._visit_all(_name(value), [getattr(value, name, None) for name in names])
        try:
            return self._combine(_name(value), pickle.dumps(value, protocol=4)), True
        except Exception:
            return self._combine(_name(value)), False

    @staticmethod
    def _is_unchanged_default(value: typing.Any, field: "attrs.Attribute[typing.Any]") -> Boolean:
        """
        Whether a field marked `digest_unless_default` still has its default, so that adding the
        field to a class left the digest of every object that does not use it as it was.
        """
        if not field.metadata.get("digest_unless_default"):
            return False

        default = field.default
        if isinstance(default, attrs.Factory):  # type: ignore[arg-type]
            default = default.factory()  # type: ignore[union-attr]
        return getattr(value, field.name) == default

    def _visit_all(self, kind: str, values: typing.Iterable[typing.Any]) -> tuple[bytes, Boolean]:
        """Digests several values in their order."""
        return self._combine_all(kind, [self._visit(value) for value in values])

    def _combine_all(
        self, kind: str, parts: typing.Sequence[tuple[bytes, Boolean]]
    ) -> tuple[bytes, Boolean]:
        """One digest of several, exact if all of them are."""
        digests = [digest for digest, _ in parts]
        return self._combine(kind, *digests), all(is_exact for _, is_exact in parts)

    @staticmethod
    def _combine(kind: str, *parts: bytes) -> bytes:
        """One digest of a kind of value and what it consists of."""
        content = hashlib.blake2b(digest_size=DIGEST_BYTES)
        for part in (kind.encode(), *parts):
            # With the lengths, no two lists of parts read the same
            content.update(len(part).to_bytes(8, "little"))
            content.update(part)
        return content.digest()


def make_plain(value: typing.Any) -> typing.Any:
    """
    Turns a value into what JSON has a form for, so that different values stay different.

    :param value: The value.
    :returns: Text, numbers, lists and mappings with text for keys. An object JSON knows nothing of
        becomes its class and digest, with the `OPAQUE` mark if that says too little.
    """
    if isinstance(value, enum.Enum):
        return make_plain(value.value)
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, typing.Mapping):
        return {_make_key(key): make_plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [make_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((make_plain(item) for item in value), key=json.dumps)
    if _has_name(value):
        return f"<{_name(value)}, {OPAQUE}>" if _is_local(value) else f"<{_name(value)}>"

    plain = to_plain(value)
    if not isinstance(plain, str):
        return make_plain(plain)
    if plain.startswith("<"):
        # `to_plain` only knows its class
        digest, is_exact = Digester().compute(value)
        return f"<{_name(value)} {digest}>" if is_exact else f"<{_name(value)}, {OPAQUE}>"
    return plain


def _make_key(key: typing.Any) -> str:
    """Text for a key of a mapping, the one `json` uses where it has one."""
    plain = make_plain(key)
    return plain if isinstance(plain, str) else json.dumps(plain, sort_keys=True)


def dump_parameters(parameters: typing.Mapping[str, typing.Any]) -> str:
    """
    Writes parameters as text that is the same for equal ones, whether they come from the user or
    were read back from a result file.

    :param parameters: The parameters.
    :returns: The text, with the `OPAQUE` mark if one of them can only be told by its name.
    """
    # Once through JSON, since it turns every key into text and keys are sorted by their type
    return json.dumps(json.loads(json.dumps(make_plain(parameters))), sort_keys=True)


def describe_source(*, member: Member, digester: Digester) -> str:
    """
    Says in one line what a member's case is made from: the path of its deck and a digest of the
    options and changes, the name of the function that builds it, or a digest of a case that is
    built. What is in the files of a deck, or in a function, is not looked at.

    :param member: The member.
    :param digester: Makes the digests. One for all members of an ensemble reads shared arrays once.
    :returns: The text, with the `OPAQUE` mark if another source can have the same.
    """
    return _describe_source(member=member, digester=digester, deck_label=None)


def describe_source_alternatives(
    *, member: Member, digester: Digester, directory: Path
) -> list[str]:
    """
    Says what a member's case is made from in other ways than the absolute path of its deck, for a
    deck that is a file: the path relative to `directory`, and the size and digest of the file's
    bytes. A resume that finds the deck at another mount point or on another drive still matches by
    these. Files that the deck includes are not read.

    :param member: The member.
    :param digester: Makes the digests.
    :param directory: The results directory, which a relative path starts from.
    :returns: The texts, in the form of `describe_source`; empty for a member whose case is not a
        deck file, or whose file cannot be read.
    """
    deck = member.case.deck if isinstance(member.case, DeckMember) else None
    if isinstance(deck, DeckFile):
        deck = deck.path
    if deck is None or (isinstance(deck, str) and "\n" in deck):
        return []

    path = Path(deck).resolve()
    labels: list[str] = []
    try:
        # On Windows, a path on another drive has no relative form
        relative = Path(os.path.relpath(path, Path(directory).resolve())).as_posix()
        labels.append(f"deck at {relative}")
    except ValueError:
        pass
    try:
        content = hashlib.blake2b(digest_size=DIGEST_BYTES)
        with open(path, "rb") as file:
            while block := file.read(HASH_BLOCK_BYTES):
                content.update(block)
        labels.append(f"deck of {path.stat().st_size} bytes {content.hexdigest()}")
    except OSError:
        pass
    return [
        _describe_source(member=member, digester=digester, deck_label=label) for label in labels
    ]


def _describe_source(*, member: Member, digester: Digester, deck_label: str | None) -> str:
    """`describe_source`, with `deck_label` in place of the deck's absolute path if it is given."""
    source = member.case
    if isinstance(source, SimulationCase):
        # Without what a run recorded in it, and the model it was compiled from, which only adds the
        # wells to the states
        kind = "case"
        digested = attrs.evolve(source, summary=SummaryReport(), source_model=None)
    elif isinstance(source, DeckMember):
        deck = source.deck
        fields = {field.name: getattr(source, field.name) for field in attrs.fields(DeckMember)}
        del fields["deck"]
        if isinstance(deck, DeckFile):
            # The settings it was read with are what a pickle of the member gives it, too
            fields.update(
                unit_system=deck.unit_system,
                strict=deck.strict,
                encoding=deck.encoding,
                include_root=deck.include_root,
                maximum_grid_cells=deck.maximum_grid_cells,
            )
            deck = deck.path
        if deck is None:
            kind = f"a deck parsed from text, {OPAQUE},"
        elif isinstance(deck, str) and "\n" in deck:
            kind = f"deck text {digester.compute(deck)[0]}"
        else:
            kind = deck_label or f"deck {Path(deck).resolve()}"
        # What is not given says nothing
        digested = {
            name: value
            for name, value in fields.items()
            if value is not None and not (isinstance(value, typing.Mapping) and not value)
        }
    elif _has_name(source) and not inspect.ismethod(source):
        return f"function {_name(source)}" + (f", {OPAQUE}" if _is_local(source) else "")
    else:
        kind, digested = f"function {_name(source)}", source

    digest, is_exact = digester.compute(digested)
    return f"{kind} {digest}" + ("" if is_exact else f", {OPAQUE}")
