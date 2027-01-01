"""
Base implementation for Eclipse keyword parsers, and concrete implementations
for various common keyword patterns.
"""

import abc
import bisect
import datetime
import fnmatch
import itertools
import logging
import math
import typing
from collections.abc import Collection

import attrs
import numpy as np
import numpy.typing as npt

from bores.constants import c
from bores.datastructures import GridDimensions
from bores.deck.core import (
    Deck,
    DeckParseError,
    NumericRun,
    Record,
    first_segment,
    parse_numeric_runs,
    report,
    split_segments,
    tokenize,
)
from bores.deck.operators import (
    Operation,
    apply_operation,
    get_box_at,
    get_box_view,
    resolve_operations,
)
from bores.types import Boolean, FloatArray, Integer, Number, OneDimension

__all__ = [
    "ArrayKeyword",
    "DateKeyword",
    "DatesKeyword",
    "Field",
    "FlagKeyword",
    "HeaderedScheduledRecordKeyword",
    "Keyword",
    "RecordKeyword",
    "RepeatedRecordKeyword",
    "ScheduledRecordKeyword",
    "TableKeyword",
]

logger = logging.getLogger(__name__)

MAXIMUM_COPY_DEPTH: Integer = 64
"""Most `COPY` records that may be followed one after another to find the array to copy."""

MAXIMUM_COPY_BYTES: Integer = 4 * 1024**3
"""Most bytes of arrays that are kept while the sources of `COPY` records are resolved. Each source
read at a different point of the deck is kept, so that a source read again costs nothing."""

MAXIMUM_EXPANDED_RECORDS: Integer = 1_000_000
"""Most records a keyword may have once its well name patterns are expanded."""

T = typing.TypeVar("T")

Event: typing.TypeAlias = tuple[tuple[int, int], str, typing.Any]
"""One `(order, kind, payload)` event of an array keyword's timeline."""


@attrs.define(slots=True)
class CopyWork:
    """
    What the replays that resolve the sources of `COPY` records share while one array is resolved,
    so that each source is read once however many records copy from it.
    """

    maximum_operations: Integer | None = None
    """Most records that may be replayed for the sources, `None` for no limit."""

    operations: Integer = 0
    """Records replayed for the sources so far."""

    states: dict[tuple[str, int], FloatArray[OneDimension]] = attrs.field(factory=dict)
    """Arrays already resolved, by `(source name, number of that source's records replayed)`.
    They are only read."""

    counts: dict[str, list[int]] = attrs.field(factory=dict)
    """For each source name, the ascending numbers of records replayed in `states`."""

    timelines: dict[str, tuple[list[Event], list[tuple[int, int]]]] = attrs.field(factory=dict)
    """For each source name, its timeline and the order of each event in it."""


@attrs.frozen(slots=True, frozen=True)
class Field(typing.Generic[T]):
    """
    One positional field in a `RecordKeyword` or `RepeatedRecordKeyword` layout.

    :param name: Field name (used as key in the returned `dict`).
    :param type: Callable that converts the raw token string to the field
        value (e.g. `int`, `float`, `str`, or a function/validator).
    :param required: Whether this field must be present. Trailing optional
        fields fall back to `default` when the record has fewer tokens.
    :param default: Default value when the field is absent and
        `required=False`. Must be one of `options` when `options` is given.
    :param options: The complete set of values the field may take, compared
        against the value *after* `type` has converted it. When given, any other
        value is rejected with a `DeckParseError`.
    :param allow_infinite: Whether a number field may be infinite. A number that is NaN is never
        accepted, and an infinite one only when this is set.
    """

    name: str
    type: typing.Callable[[str], T]
    required: bool = True
    default: T | None = None
    options: Collection[T] | None = None
    allow_infinite: Boolean = False

    def __attrs_post_init__(self) -> None:
        if not self.name:
            raise ValueError("Field name required. `name` can not be empty.")

        options = frozenset(self.options) if self.options else None
        if options and self.default is not None and self.default not in options:
            raise ValueError(
                f"Invalid default value for {self.name!r} - {self.default!r}. "
                f"Default should be one of {', '.join(sorted(map(str, options)))}"
            )
        object.__setattr__(self, "options", options)

    def parse(self, raw: str | None, keyword: str) -> T | None:
        """
        Parses one deck field value.

        - `raw=None` means the field was omitted entirely.
        - `raw="1*"` is the explicit "use the default value" designator.

        :param raw: Raw token string, or `None` if the field is absent.
        :param keyword: Keyword name for error messages.
        :returns: Parsed value (or the field default).
        :raises DeckParseError: If the field is missing, contains an invalid
            value, or violates the declared option set.
        """
        # Field omitted entirely.
        if raw is None:
            if self.required:
                raise DeckParseError(f"{keyword} record: missing required field {self.name!r}.")
            return self.default

        # Explicit default ("1*").
        if raw == "1*":
            if self.required:
                raise DeckParseError(
                    f"{keyword} record: required field {self.name!r} "
                    "cannot use the default designator ('1*')."
                )
            return self.default

        try:
            value = self.type(raw)
        except (TypeError, ValueError) as exc:
            raise DeckParseError(
                f"{keyword} record: {self.name!r} got invalid value {raw!r}: {exc}"
            ) from exc

        if isinstance(value, float) and (
            math.isnan(value) or (math.isinf(value) and not self.allow_infinite)
        ):
            raise DeckParseError(
                f"{keyword} record: {self.name!r} got {raw!r}, which is not a finite number."
            )

        if self.options is not None and value not in self.options:
            raise DeckParseError(
                f"{keyword} record: {self.name!r} got unrecognised value {raw!r}. "
                f"Value should be one of "
                f"{', '.join(sorted(map(str, self.options)))}."
            )
        return value


class Keyword(typing.Generic[T], abc.ABC):
    """
    Base class for a single supported deck keyword.

    A `Keyword` is pure parsing / shape logic: given the
    `bores.deck.core.Record`(s) that belong to it (already located by
    `bores.deck.core.Deck`) plus the deck's resolved grid dimensions,
    produce the keyword's Python value.

    Each concrete subclass only has to declare *shape*: field names/types
    for record keywords, expected array length for grid-array keywords, or
    nothing extra for nullary keywords. All cross-cutting deck mechanics
    (comments, includes, repeats, operators, boxing, caching) live in
    `bores.deck.file.DeckFile` and are shared by every
    keyword for free.
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name.upper()

    @abc.abstractmethod
    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> T | None:
        """
        Parses this keyword's value out of `deck`.

        :param deck: The scanned deck to read records from.
        :param dims: Resolved grid dimensions, or `None` if
            `SPECGRID` / `DIMENS` has not been parsed yet (some
            keywords, e.g. `MAPAXES`, do not need it; array keywords
            will raise if it is required and missing).
        :returns: The parsed value, or `None` if the keyword is absent
            from the deck.
        """
        ...

    def __hash__(self) -> int:
        return hash(self.name)


def parse_tokens(
    keyword: str, fields: typing.Sequence[Field[T]], tokens: typing.Sequence[str]
) -> dict[str, T | None]:
    """
    Converts a flat token sequence to a `{field_name: value}` dict
    according to `fields`.

    :param keyword: Keyword name, used only in error messages.
    :param fields: Field descriptors in positional order.
    :param tokens: Already-expanded token list for this record.
    :returns: Parsed field dict.
    :raises DeckParseError: If a required field is missing or has an
        invalid value.
    """
    result: dict[str, T | None] = {}
    n_tokens = len(tokens)
    for idx, field in enumerate(fields):
        raw = tokens[idx] if idx < n_tokens else None
        result[field.name] = field.parse(raw, keyword)
    return result


class RecordKeyword(Keyword[dict[str, T | None]]):
    """
    A keyword holding exactly one fixed-layout record of mixed-type fields
    (`SPECGRID`, `MAPAXES`, `GRIDUNIT`, `PINCH`).

    Subclasses declare `fields: Sequence[Field]` describing each
    positional token; `parse` returns a `dict` keyed by field name.
    Trailing optional fields (`required=False`) fall back to their
    `default` when the deck record has fewer tokens than declared fields.
    """

    __slots__ = ("fields",)

    def __init__(self, name: str, fields: typing.Sequence[Field[T]]) -> None:
        super().__init__(name)
        self.fields = list(fields)

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> dict[str, T | None] | None:
        record = deck.get_single_record_for(self.name)
        if record is None:
            return None

        # `record.body` spans up to the next keyword line, since some
        # keywords need multiple internal `/` segments. We only
        # want the first (and only) `/`-terminated record here.
        body = first_segment(record.body)
        tokens = tokenize(body)
        return self.parse_tokens(tokens)

    def parse_tokens(self, tokens: typing.Sequence[str]) -> dict[str, T | None]:
        return parse_tokens(self.name, self.fields, tokens)


class RepeatedRecordKeyword(Keyword[list[dict[str, T | None]]]):
    """
    A keyword whose body holds zero or more individually `/`-terminated
    records sharing one field layout (`FAULTS`, `MULTFLT`, `NNC`).

    Multiple occurrences of the keyword in the deck (e.g. several
    `FAULTS` blocks) are concatenated in file order.

    Note:
        The body is split on `"/"` before tokenising individual lines.
        Quoted field values that contain a literal `"/"` character are
        therefore not supported (they are vanishingly rare in decks
        practice).
    """

    __slots__ = ("fields",)

    def __init__(self, name: str, fields: typing.Sequence[Field[T]]) -> None:
        super().__init__(name)
        self.fields = list(fields)

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[dict[str, T | None]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        results: list[dict[str, T | None]] = []
        for record in records:
            for line in split_segments(record.body):
                tokens = tokenize(line)
                if not tokens:
                    continue
                results.append(self.parse_tokens(tokens))
        return results or None

    def parse_tokens(self, tokens: typing.Sequence[str]) -> dict[str, T | None]:
        return parse_tokens(self.name, self.fields, tokens)


class ArrayKeyword(Keyword[FloatArray[OneDimension]]):
    """
    A flat per-cell array keyword of length `nx * ny * nz`
    (`PORO`, `PERMX`, `ACTNUM`, `MULTX`, `TOPS`, …).

    Handles `N*value` repeat expansion and is automatically a valid
    target for `BOX` / `EQUALS` / `ADD` / `MULTIPLY` / `COPY` /
    `MAXVALUE` / `MINVALUE` operator records anywhere in the deck.
    Operator resolution is shared across all instances via
    `bores.deck.file.DeckFile`; no individual keyword
    subclass needs to implement it.

    If the keyword itself never appears as a standalone data block but *is*
    the target of one or more operator records (a common deck idiom for
    keywords like `MULTX` that are only ever set via `BOX`/`EQUALS`),
    the array still starts from `default_value` and operators are applied
    on top.
    """

    __slots__ = ("column_shape", "default_value", "dtype", "is_multiplier", "minimum_value")

    def __init__(
        self,
        name: str,
        *,
        dtype: npt.DTypeLike = np.float64,
        default_value: Number = 0.0,
        is_multiplier: bool = False,
        column_shape: tuple[str, ...] | None = None,
        minimum_value: Integer | None = None,
    ) -> None:
        """
        Creates a keyword with the given name.

        :param name: Keyword name (e.g. `"PORO"`).
        :param dtype: Output array dtype. The internal accumulation is
            always `float64`; the result is cast to `dtype` at the end.
        :param default_value: Value cells start at before any explicit data
            block or operator is applied.
        :param is_multiplier: Convenience flag; when `True`, overrides
            `default_value` to `1.0` (the multiplicative identity)
            regardless of what was passed for `default_value`. Use for
            `MULTX`, `MULTY`, `MULTZ`, and their `-` variants.
        :param column_shape: Optional tuple of dimension-name strings declaring
            a valid "short form" token count for this keyword. Each string
            must be one of `"nx"`, `"ny"`, `"nz"`. When the token count
            equals the product of the named dimensions, the parsed values are
            broadcast (tiled) along the remaining axes to fill `n_cells`.

            **For example** - `TOPS` accepts either `nx*ny` column tops or a full
            `nx*ny*nz` per-cell array:

            ```python
            TOPS = ArrayKeyword("TOPS", column_shape=("nx", "ny"))
            ```

            Supported broadcast patterns (axes not listed in `column_shape`
            are tiled):

            ```
            ======================  ========================  =====================
            `column_shape`          Short-form token count    Broadcast direction
            ======================  ========================  =====================
            `("nx", "ny")`          `nx * ny`                 repeated `nz` times
            `("nx", "nz")`          `nx * nz`                 repeated `ny` times
            `("ny", "nz")`          `ny * nz`                 repeated `nx` times
            `("nx",)`               `nx`                      repeated `ny*nz` times
            `("ny",)`               `ny`                      repeated `nx*nz` times
            `("nz",)`               `nz`                      repeated `nx*ny` times
            ======================  ========================  =====================
            ```
        :param minimum_value: For an integer array, the lowest number an entry may be (`0` for a
            region number, where `0` marks a cell that is not used). `None` allows any number the
            `dtype` holds.
        """
        super().__init__(name)
        self.minimum_value = minimum_value
        self.dtype = np.dtype(dtype)
        self.default_value = 1.0 if is_multiplier else default_value
        self.is_multiplier = is_multiplier

        if column_shape and len(column_shape) > 3:
            raise ValueError(f"Invalid size for `column_shape`: {column_shape!r}")
        self.column_shape = [column.lower() for column in column_shape] if column_shape else None

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> FloatArray[OneDimension] | None:
        """
        Parses and returns the resolved per-cell array.

        :param deck: The scanned deck.
        :param dims: Resolved grid dimensions (required).
        :returns: Shape `(n_cells,)` array in flat order
            (i-fastest), or `None` if the keyword is absent from the
            deck and no operator targets it.
        :raises DeckParseError: If `dims` is `None` or the keyword
            body is malformed.
        """
        if dims is None:
            raise DeckParseError(
                f"Cannot parse grid array keyword {self.name!r} without "
                "resolved grid dimensions (`SPECGRID`/`DIMENS` not found)."
            )
        return self._resolve(deck, dims, operations=operations, stop_before_order=None)

    def _resolve(
        self,
        deck: Deck,
        dims: GridDimensions,
        *,
        operations: list[Operation] | None = None,
        stop_before_order: tuple[int, int] | None,
        work: CopyWork | None = None,
        copy_depth: Integer = 0,
    ) -> FloatArray[OneDimension] | None:
        """
        Replays every event affecting this keyword's array - its own
        explicit data block(s) *and* every operator record targeting it -
        strictly in the order they occur in the deck.

        This is what makes e.g. `MULTX` set via `EQUALS` and later
        overwritten by an explicit `MULTX ... /` block (or vice versa)
        behave like a deck, that is, whichever event is last in the file wins for
        the cells it touches.

        :param deck: Scanned deck.
        :param dims: Resolved grid dimensions.
        :param stop_before_order: If given, only replay events with
            `order < stop_before_order`. Used by `COPY` to resolve a
            source keyword's value *as of* the point in the file where the
            `COPY` record itself occurs.
        :param work: What the resolution of the sources of `COPY` records shares during this
            parse. Reading a source more than once, or through a chain of copies, then costs one
            replay, and a source that is read again later starts from the array it had.
        :param copy_depth: How many `COPY` records were followed to reach this array.
        :returns: The resolved array, or `None` if this keyword has no
            data block and no operator ever targets it.
        :raises DeckParseError: If more than `MAXIMUM_COPY_DEPTH` `COPY` records are followed, or
            more records are replayed for them than `deck.maximum_copy_operations`.
        """
        if operations is None:
            operations = resolve_operations(deck, dims)
        if work is None:
            work = CopyWork(maximum_operations=deck.maximum_copy_operations)

        events, orders = self._events(deck, dims, operations, work)
        count = (
            len(events)
            if stop_before_order is None
            else bisect.bisect_left(orders, stop_before_order)
        )
        if count == 0:
            return None

        # A source read before, a few records ago, is the start of this one
        start = 0
        array = None
        earlier = work.counts.get(self.name, ())
        if copy_depth > 0 and earlier:
            position = bisect.bisect_left(earlier, count)
            if position > 0:
                start = earlier[position - 1]
                array = work.states[self.name, start].copy()
        if array is None:
            array = np.full(dims.n_cells, self.default_value, dtype=np.float64)

        if copy_depth > 0:
            work.operations += count - start
            if work.maximum_operations is not None and work.operations > work.maximum_operations:
                raise DeckParseError(
                    f"The `COPY` records of the deck replay more than maximum_copy_operations "
                    f"({work.maximum_operations:,}) records, at the source `{self.name}`."
                )

        for _, kind, payload in events[start:count]:
            if kind == "assign":
                self._assign(array, payload, dims, strict=deck.strict, deck=deck)
            else:  # kind == "operate"
                operation: Operation = payload
                apply_operation(
                    array,
                    operation,
                    dims,
                    resolve_source=lambda _name, _operation=operation: self._resolve_source(
                        deck, dims, _operation, _name, operations, work, copy_depth + 1
                    ),
                )
        if np.issubdtype(self.dtype, np.integer):
            self._check_whole_numbers(array)
        return array.astype(self.dtype, copy=False)  # type: ignore[return-value]

    def _check_whole_numbers(self, array: FloatArray[OneDimension]) -> None:
        """
        Checks that every value of the array can become an entry of `dtype` without changing: a
        whole number in its range. A cast would turn `1.9` into `1` and `nan` or `1e300` into
        the lowest number, which a region number or `ACTNUM` would then take for a real one.

        :param array: The resolved `float64` array.
        :raises DeckParseError: If a value is not finite, has a fraction, or is outside the range
            of `dtype` or below `minimum_value`.
        """
        limits = np.iinfo(self.dtype)  # type: ignore
        lowest = limits.min if self.minimum_value is None else max(limits.min, self.minimum_value)
        if (
            not np.isfinite(array).all()
            or (array != np.floor(array)).any()
            or array.min() < lowest
            or array.max() > limits.max
        ):
            raise DeckParseError(
                f"{self.name} must hold whole numbers from {lowest} to {limits.max}, and "
                "has a value that is not."
            )

    @staticmethod
    def _resolve_source(
        deck: Deck,
        dims: GridDimensions,
        operation: Operation,
        name: str,
        operations: list[Operation],
        work: CopyWork,
        copy_depth: Integer,
    ) -> FloatArray[OneDimension] | None:
        """
        Resolves an array the operation reads (the source of a `COPY`, the source or the region
        numbers of an operator over regions or an expression) *as of* the point in the file where
        the operation itself occurs, not as the array ends up after later events.

        :param deck: Scanned deck.
        :param dims: Resolved grid dimensions.
        :param operation: The operation that reads the array.
        :param name: Upper-cased name of the array to read.
        :param operations: Every resolved operation in the deck.
        :param work: See `_resolve`.
        :param copy_depth: Depth of the source array in the chain of copies, `1` for a source
            that is not itself a copy.
        :returns: The source array (read-only, shared), or `None` if the source has no events
            before the `COPY`.
        :raises DeckParseError: If `copy_depth` is past `MAXIMUM_COPY_DEPTH`, the arrays kept
            for the sources are more than `MAXIMUM_COPY_BYTES`, or more records are replayed for
            them than the deck allows.
        """
        if copy_depth > MAXIMUM_COPY_DEPTH:
            raise DeckParseError(
                f"`COPY` records are chained more than MAXIMUM_COPY_DEPTH ({MAXIMUM_COPY_DEPTH}) "
                f"deep, at the source `{name}`."
            )

        # The source's own default and short form, when known from the keyword registry. The name
        # based guess (multiplier arrays start at 1.0, others at 0.0) is only a fallback.
        if name == operation.source:
            default, column_shape = operation.source_default, operation.source_column_shape
        else:
            default, column_shape = operation.region_default, None
        if default is None:
            default = 1.0 if name.startswith("MULT") else 0.0
        probe = ArrayKeyword(name, default_value=default, column_shape=column_shape)

        _, orders = probe._events(deck, dims, operations, work)
        replayed = bisect.bisect_left(orders, operation.order)
        if replayed == 0:
            return None

        key = (name, replayed)
        state = work.states.get(key)
        if state is None:
            state = probe._resolve(
                deck,
                dims,
                operations=operations,
                stop_before_order=operation.order,
                work=work,
                copy_depth=copy_depth,
            )
            assert state is not None
            state.flags.writeable = False
            work.states[key] = state
            bisect.insort(work.counts.setdefault(name, []), replayed)
            if len(work.states) * state.nbytes > MAXIMUM_COPY_BYTES:
                raise DeckParseError(
                    f"The `COPY` records of the deck keep more than MAXIMUM_COPY_BYTES "
                    f"({MAXIMUM_COPY_BYTES:,}) bytes of arrays, at the source `{name}`."
                )
        return state

    def _assign(
        self,
        array: FloatArray[OneDimension],
        record: Record,
        dims: GridDimensions,
        *,
        strict: bool,
        deck: Deck | None = None,
    ) -> None:
        """
        Writes one explicit data block of this keyword into `array`.

        Inside a `BOX` a block may hold one value per cell of the box, which are then the cells
        written. Otherwise the block must hold one value per cell, or (when the keyword has a `column_shape`) one per
        column. A single value standing for the whole array is accepted unless `strict`. Defaulted
        (`N*`) entries cannot be given a value, so they are dropped from the block (which moves
        every value after them) with a warning, or rejected when `strict`.

        :param array: Flat `float64` working array, modified in place.
        :param record: The record holding the data block.
        :param dims: Resolved grid dimensions.
        :param strict: Raise instead of warning.
        :param deck: The deck of the record, whose `BOX` in force at the record is taken. `None`
            takes no box.
        :raises DeckParseError: If a value is not a number or the block has the wrong size.
        """
        runs = parse_numeric_runs(first_segment(record.body), name=self.name)

        defaulted = sum(run.entry_count for run in runs if run.values is None)
        if defaulted:
            report(
                f"{self.name}: record body contains bare 'N*' repeat(s) (empty-value tokens); "
                f"{defaulted} token(s) dropped, which moves every value after them.",
                strict=strict,
                stacklevel=4,
            )
            runs = [run for run in runs if run.values is not None]

        total_count = sum(run.entry_count for run in runs)
        if total_count == 0:
            report(
                f"{self.name}: assign event has zero tokens; skipping.",
                strict=strict,
                stacklevel=4,
            )
            return

        if total_count == dims.n_cells:
            fill_from_runs(array, runs)
            return

        # A short form (one value per column) is small by construction, so it is cheap to
        # expand before tiling it over the grid.
        box = get_box_at(deck, dims, record.start) if deck is not None else None
        if box is not None:
            view = get_box_view(array, box, dims)
            if total_count == view.size:
                boxed = np.empty(total_count, dtype=np.float64)
                fill_from_runs(boxed, runs)
                view[...] = boxed.reshape(view.shape)
                return

        short_count = self._short_form_count(dims) if self.column_shape is not None else None
        if short_count is not None and total_count == short_count:
            short_array = np.empty(total_count, dtype=np.float64)
            fill_from_runs(short_array, runs)
            array[:] = self._broadcast_short_form(short_array, dims)
            return

        if total_count == 1:
            # One value for the whole grid. That is not allowed (an array needs a value
            # per cell), but it is unambiguous, so it is accepted unless asked to be strict.
            if strict:
                raise DeckParseError(
                    f"{self.name} has a single value but the grid has {dims.n_cells} cells. "
                    "Write one value per cell, or `N*value` to repeat a value. "
                    "This is an error because the deck is being parsed with `strict=True`."
                )
            value = runs[0].values
            array[:] = value if isinstance(value, float) else float(value[0])  # type: ignore[index]
            return

        expected_desc = f"1 or {dims.n_cells}"
        if short_count is not None:
            expected_desc += f" or {short_count} (short form: {' * '.join(self.column_shape)})"  # type: ignore[arg-type]
        raise DeckParseError(f"{self.name} expected {expected_desc} value(s); got {total_count}.")

    def _short_form_count(self, dims: GridDimensions) -> int:
        """
        Returns the number of tokens accepted in the short (column) form.

        :param dims: Resolved grid dimensions.
        :returns: Product of the dimensions named in `self.column_shape`.
        """
        assert self.column_shape is not None
        dim_map = {"nx": dims.nx, "ny": dims.ny, "nz": dims.nz}
        result = 1
        for axis in self.column_shape:
            result *= dim_map[axis]
        return result

    def _broadcast_short_form(
        self,
        short_array: npt.NDArray[np.float64],
        dims: GridDimensions,
    ) -> npt.NDArray[np.float64]:
        """
        Broadcasts a short-form array to full `n_cells` length.

        The short array covers the axes in `self.column_shape` in deck
        flat order (i fastest). The missing axes are tiled so that the
        result is in standard flat order `i + j*nx + k*nx*ny`.

        :param short_array: 1-D float64 array of length `_short_form_count(dims)`.
        :param dims: Resolved grid dimensions.
        :returns: 1-D float64 array of length `n_cells`.
        """
        assert self.column_shape is not None
        dim_map = {"nx": dims.nx, "ny": dims.ny, "nz": dims.nz}

        # Reshape short array into its natural (i,j,k) sub-space
        shape_present = tuple(dim_map[ax] for ax in self.column_shape)
        array = short_array.reshape(shape_present, order="F")  # i fastest

        # Expand missing axes by inserting new dimensions and tiling
        # We build the full (nx, ny, nz) array then ravel in Fortran order
        full = np.empty((dims.nx, dims.ny, dims.nz), dtype=np.float64)

        # Map axis names to indices in the full (nx,ny,nz) array
        axis_indices = {"nx": 0, "ny": 1, "nz": 2}

        # Reshape array to align with full array dimensions
        # Insert size-1 dims for missing axes, then broadcast
        target_shape = [1, 1, 1]
        for _local_i, ax in enumerate(self.column_shape):
            target_shape[axis_indices[ax]] = int(dim_map[ax])
        arr_expanded = array.reshape(target_shape)
        full[:] = np.broadcast_to(arr_expanded, (int(dims.nx), int(dims.ny), int(dims.nz)))
        return full.ravel(order="F")  # Flat order: i fastest

    def _events(
        self,
        deck: Deck,
        dims: GridDimensions,
        operations: list[Operation],
        work: CopyWork,
    ) -> tuple[list[Event], list[tuple[int, int]]]:
        """
        Gives the timeline of this keyword, built once for all the replays of one resolution.

        :param deck: Scanned deck.
        :param dims: Resolved grid dimensions.
        :param operations: Every resolved operation in the deck.
        :param work: What the replays of one resolution share.
        :returns: `(events, orders)`: the timeline (see `_timeline`) and the order of each event.
        """
        cached = work.timelines.get(self.name)
        if cached is None:
            events = self._timeline(deck, dims, operations=operations)
            cached = (events, [event[0] for event in events])
            work.timelines[self.name] = cached
        return cached

    def _timeline(
        self,
        deck: Deck,
        dims: GridDimensions,
        *,
        operations: list[Operation],
    ) -> list[Event]:
        """
        Builds the ordered `(order, kind, payload)` events affecting this
        keyword: `("assign", Record)` for each of its own explicit
        data-block records, interleaved with `("operate", Operation)`
        for every operator record that targets it.

        Both event kinds share one `order` namespace - a
        `(record_start, line_index)` tuple. Nothing is parsed here: a data block is only read when
        it is replayed.

        :param deck: Scanned deck.
        :param dims: Resolved grid dimensions.
        :param operations: Every resolved operation in the deck.
        :returns: Events sorted ascending (earliest in file first).
        """
        events: list[Event] = [
            ((record.start, 0), "assign", record) for record in deck.get_records_for(self.name)
        ]

        for operation in operations:
            if operation.target == self.name:
                events.append((operation.order, "operate", operation))

        events.sort(key=lambda e: e[0])
        return events


def fill_from_runs(array: FloatArray[OneDimension], runs: typing.Iterable[NumericRun]) -> None:
    """
    Writes `runs` (as read by `parse_numeric_runs`, with no defaulted runs) into `array`, one
    after another from its start.

    :param array: Flat array with room for every run. Modified in place.
    :param runs: The runs to write.
    """
    position = 0
    for count, values in runs:
        array[position : position + count] = values
        position += count


MONTH_MAP: dict[str, int] = {
    "JAN": 1,
    "FEB": 2,
    "MAR": 3,
    "APR": 4,
    "MAY": 5,
    "JUN": 6,
    "JUL": 7,
    "AUG": 8,
    "SEP": 9,
    "OCT": 10,
    "NOV": 11,
    "DEC": 12,
}


def _parse_date(tokens: typing.Sequence[str], name: str) -> datetime.date:
    """
    Parses a three-token deck date `[day, month, year]` into a `datetime.date`.

    Month tokens may be bare (`JAN`) or quoted (`'JAN'`);
    quoting is already stripped by `bores.deck.core.tokenize`.

    :param tokens: At least three string tokens: day, month abbreviation, year.
    :param name: Keyword name for error messages.
    :returns: Parsed date.
    :raises DeckParseError: If the tokens cannot be parsed as a valid date.
    """
    if len(tokens) < 3:
        raise DeckParseError(
            f"{name}: expected 3 tokens for a date (DAY MON YEAR); "
            f"got {len(tokens)}: {list(tokens)!r}."
        )
    try:
        day = int(tokens[0])
    except ValueError as exc:
        raise DeckParseError(f"{name}: day token {tokens[0]!r} is not an integer.") from exc

    month_str = tokens[1].upper()
    month = MONTH_MAP.get(month_str)
    if month is None:
        raise DeckParseError(
            f"{name}: unrecognised month abbreviation {tokens[1]!r}. "
            f"Expected one of {sorted(MONTH_MAP)}."
        )

    try:
        year = int(tokens[2])
    except ValueError as exc:
        raise DeckParseError(f"{name}: year token {tokens[2]!r} is not an integer.") from exc

    try:
        return datetime.date(year, month, day)
    except ValueError as exc:
        raise DeckParseError(f"{name}: invalid date {day}/{month}/{year}: {exc}") from exc


def _parse_time_of_day(token: str, name: str) -> datetime.timedelta:
    """
    Parses a deck time of day `HH:MM:SS` or `HH:MM:SS.SSS` into the time elapsed since
    midnight.

    :param token: The time token.
    :param name: Keyword name for error messages.
    :returns: Time since midnight.
    :raises DeckParseError: If the token is not a valid time of day.
    """
    parts = token.split(":")
    if len(parts) != 3:
        raise DeckParseError(
            f"{name}: time {token!r} is not of the form HH:MM:SS or HH:MM:SS.SSS."
        )
    try:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
    except ValueError as exc:
        raise DeckParseError(f"{name}: time {token!r} is not numeric.") from exc
    if not (0 <= hours <= 24 and 0 <= minutes < 60 and 0 <= seconds < 60):
        raise DeckParseError(f"{name}: time {token!r} is out of range.")
    return datetime.timedelta(hours=hours, minutes=minutes, seconds=seconds)


def _parse_datetime(tokens: typing.Sequence[str], name: str) -> datetime.datetime:
    """
    Parses a deck date with an optional time of day, `[day, month, year]` or
    `[day, month, year, time]`, into a `datetime.datetime`. A date without a time is midnight.

    :param tokens: Three or four string tokens: day, month abbreviation, year and, optionally,
        a time of day such as `12:00:00`.
    :param name: Keyword name for error messages.
    :returns: Parsed date and time.
    :raises DeckParseError: If the tokens cannot be parsed.
    """
    date = _parse_date(tokens, name)
    moment = datetime.datetime(date.year, date.month, date.day)
    if len(tokens) >= 4:
        moment += _parse_time_of_day(tokens[3], name)
    return moment


class FlagKeyword(Keyword[bool]):
    """
    A bare presence-only switch keyword that carries no data section.

    Examples: `OIL`, `GAS`, `WATER`, `DISGAS`, `VAPOIL`,
    `FIELD`, `METRIC`, `LAB`, `NOSIM`, `UNIFIN`, `UNIFOUT`.

    `parse` returns `True` when the keyword appears anywhere in
    the deck, `False` otherwise. It never returns `None` so callers
    can always do a truthiness test.
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> bool:
        """
        Parses the keyword as a flag, returning `True` if it is present in the deck.

        :returns: `True` if the keyword is present in the deck,
            `False` if absent.
        """
        return deck.has(self.name)


class OptionListKeyword(Keyword[list[str]]):
    """
    A keyword whose one record is a free-length list of option mnemonics (`SATOPTS`, `EQLOPTS`).

    Which options are switched on is the whole content, so `parse` returns them as a list of
    upper-case names in the order written, e.g. `["HYSTER"]` for `SATOPTS HYSTER /`. Defaulted
    (`1*`) positions switch nothing on and are left out. The keyword being present with no options
    gives `[]`, so it stays distinguishable from `None`, the keyword being absent.

    The names are not checked against a list: the accepted options differ between simulator versions, and
    reading a deck is not the place to reject one.
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[str] | None:
        record = deck.get_single_record_for(self.name)
        if record is None:
            return None
        return [token.upper() for token in tokenize(first_segment(record.body)) if token != "1*"]


class DateKeyword(Keyword[datetime.datetime]):
    """
    A keyword whose single record is an deck-format date
    `D MON YYYY /`, optionally followed by a time of day, `D MON YYYY HH:MM:SS /`.

    Used for `START`.

    `parse` returns a `datetime.datetime` (midnight if the deck gives no time), or `None`
    when the keyword is absent.
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> datetime.datetime | None:
        record = deck.get_single_record_for(self.name)
        if record is None:
            return None

        body = first_segment(record.body)
        tokens = tokenize(body)
        return _parse_datetime(tokens, self.name)


class DatesKeyword(Keyword[list[datetime.datetime]]):
    """
    The `DATES` keyword: a sequence of one or more `/`-terminated
    date entries inside one `DATES … /` block, each of the form
    `D MON YYYY /` or `D MON YYYY HH:MM:SS /`.

    Multiple `DATES` blocks in the same deck are concatenated in file
    order and returned as a single flat list.

    `parse` returns a list of `datetime.datetime` objects (midnight for an entry with no time),
    or `None` when the keyword is absent.

    Example deck fragment:

        DATES
         1 JAN 2020 /
         1 FEB 2020 /
        /
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[datetime.datetime] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        dates: list[datetime.datetime] = []
        for record in records:
            for segment in split_segments(record.body):
                tokens = tokenize(segment)
                if not tokens:
                    continue
                dates.append(_parse_datetime(tokens, self.name))
        return dates or None


TableRow = dict[str, T]
"""One row of a PVT/saturation/... table: a `{column_name: value}` dict."""

Table = list[TableRow[T]]
"""One saturation/PVT/... table: a list of row dicts in ascending primary-key order."""


def fill_defaulted_table_entries(
    columns: typing.Sequence[Field[typing.Any]],
    rows: list[list[str]],
    *,
    keyword: str,
    table_number: Integer,
    scope: str = "",
) -> None:
    """
    Fills the defaulted (`1*`) entries of a table's required columns by linear interpolation.

    A defaulted entry takes the value on the straight line between the nearest given entries above
    and below it in the same column, against the first column of the table. One below the last
    given entry takes that last given value, as there is nothing under it to draw a line to. A
    defaulted entry in the first column or the first row, or in a column with no given entry at
    all, is an error.

    :param columns: The columns of the table, in order.
    :param rows: The tokens of each row, `len(columns)` per row. Changed in place.
    :param keyword: Name of the keyword, for error messages.
    :param table_number: One-based number of the table in the keyword, for error messages.
    :param scope: Names the part of the table the rows belong to, such as one key of a nested
        table, for error messages. Empty for a flat table.
    :raises DeckParseError: If a first column or first row entry is defaulted, or a column has no
        given entry.
    """
    for column, field in enumerate(columns):
        if not field.required:
            continue

        defaulted = [index for index, row in enumerate(rows) if row[column] == "1*"]
        if not defaulted:
            continue

        if column == 0 or defaulted[0] == 0:
            raise DeckParseError(
                f"{keyword}: required field {field.name!r} cannot use the default designator "
                f"('1*') in table {table_number}{scope}, row {defaulted[0] + 1}"
                + (
                    "."
                    if column == 0 or len(defaulted) < len(rows)
                    else ": no row of the table gives a value to interpolate from."
                )
            )

        known = [index for index, row in enumerate(rows) if row[column] != "1*"]
        try:
            known_x = [float(rows[index][0]) for index in known]
            known_y = [float(rows[index][column]) for index in known]
            defaulted_x = [float(rows[index][0]) for index in defaulted]
        except ValueError:
            continue

        if any(later < earlier for earlier, later in itertools.pairwise(known_x)):
            continue

        for index, value in zip(defaulted, np.interp(defaulted_x, known_x, known_y), strict=True):
            rows[index][column] = repr(float(value))


class TableKeyword(Keyword[list[Table[Number]]]):
    """
    A keyword whose body contains tabulated data, one `/`-terminated segment per region.

    This covers two sub-patterns:

    **Simple (immiscible) tables**: each non-empty `/`-terminated segment is one region's table,
    and the table is the rows packed in that segment, `n_columns` values per row. The parsed value
    has one entry per region, in order, so entry `i` belongs to region `i + 1`. That holds for
    both layouts these keywords use:

    - one table per region, rows separated only by whitespace and the whole table closed by one
      `/` (`SWOF`, `SGOF`, `SWFN`, `SGFN`, `SOF2`, `SOF3`, `PVDG`, `PVDO`, `RSVD`, ...), and
    - one row per region, each closed by its own `/` (`DENSITY`, `PVTW`, `ROCK`), which is the
      same thing with a single-row table.

    **Compact style**: rows that are each closed by their own `/`, with the table closed by a
    lone `/` after them (`SWOF\n 0.2 0 1 0 /\n 1 1 0 0 /\n/`), are read as the rows of one
    table. That is only done when the body ends in a lone `/` and every segment before it holds
    exactly one row; anything else is read one table per segment.

    **Miscible (saturated/under-saturated) tables**: a single primary-key
    value on its own `/`-separated segment introduces a new "inner table",
    and subsequent segments are rows belonging to that inner table until the
    next primary-key segment or a double `//` terminates the table.
    Examples: `PVTO`, `PVTG`.

    :param name: Keyword name.
    :param columns: Column descriptors for each field in a data row.
    :param primary_key: If not `None`, this column name is the
        "outer" key used in miscible (bracketed) PVT tables such as
        `PVTO` / `PVTG`. When `None`, the table is flat (immiscible
        / simple-tabular).

    The parsed value is `List[List[Dict]]`; a list of tables (one per region, in order across the
    keyword occurrences), each table being a list of row dicts.
    For miscible tables the `primary_key` field is duplicated into every
    inner-table row for convenience.
    """

    __slots__ = ("columns", "primary_key")

    def __init__(
        self,
        name: str,
        columns: typing.Sequence[Field[Number]],
        *,
        primary_key: str | None = None,
    ) -> None:
        super().__init__(name)
        self.columns: list[Field] = list(columns)
        self.primary_key = primary_key

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
    ) -> list[Table[Number]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        all_tables: list[Table] = []
        for record in records:
            if self.primary_key is not None:
                tables = self._parse_miscible(record.body)
                all_tables.extend(tables)
            else:
                all_tables.extend(self._parse_flat_tables(record.body))

        return all_tables or None

    def _row_from_tokens(self, tokens: typing.Sequence[str]) -> TableRow[Number]:
        """
        Converts a token list to a row dict using `self.columns`.

        Trailing optional columns that are absent from `tokens` fall back
        to their declared `default` values. The `1*` default
        designator is treated as absent (falls back to `default`).
        """
        return typing.cast("TableRow[Number]", parse_tokens(self.name, self.columns, tokens))

    def _parse_flat_tables(self, body: str) -> list[Table[Number]]:
        """
        Parses a flat (immiscible/simple) keyword body into one table per region.

        Each non-empty `/`-delimited segment is one table: its tokens are chunked into
        `n_columns`-sized rows. A segment shorter than one row whose missing items are all
        optional is one record that stops early, and takes their defaults. The one exception is
        the compact style, in which every segment is a single row and a lone `/` closes the
        whole: those rows are one table (see the class documentation).

        :param body: Keyword body.
        :returns: The tables, in order. Segments without data are skipped.
        :raises DeckParseError: If a segment does not hold a whole number of rows.
        """
        n_columns = len(self.columns)
        segments = split_segments(body)
        token_lists = [tokenize(segment) for segment in segments]
        for tokens in token_lists:
            first_optional = next(
                (index for index, field in enumerate(self.columns) if not field.required),
                n_columns,
            )
            if tokens and first_optional <= len(tokens) < n_columns:
                # A record that stops early takes the defaults of the items it leaves out, which
                # the deck is free to do for trailing items that have one
                tokens.extend(["1*"] * (n_columns - len(tokens)))

            if len(tokens) % n_columns != 0:
                raise DeckParseError(
                    f"{self.name}: row segment has {len(tokens)} token(s); "
                    f"expected a multiple of {n_columns} (one row per "
                    f"{n_columns} tokens)."
                )

        data = [tokens for tokens in token_lists if tokens]
        # `[..., rows, "", remainder]`: the segment before the remainder is the lone `/`.
        closed_by_lone_slash = len(token_lists) >= 2 and not token_lists[-2]
        if (
            closed_by_lone_slash
            and len(data) >= 2
            and all(len(tokens) == n_columns for tokens in data)
        ):
            data = [[token for tokens in data for token in tokens]]

        tables: list[Table[Number]] = []
        for table_number, tokens in enumerate(data, start=1):
            rows = [
                tokens[start : start + n_columns] for start in range(0, len(tokens), n_columns)
            ]
            fill_defaulted_table_entries(
                self.columns, rows, keyword=self.name, table_number=table_number
            )
            tables.append([self._row_from_tokens(row) for row in rows])
        return tables

    def _parse_miscible(self, body: str) -> list[Table[Number]]:
        """
        Parses a miscible (PVTO/PVTG-style) keyword body.

        Each `/`-terminated segment holds either:

        - Zero or more *continuation* rows for the current primary-key group
        (`n_columns` tokens each) - e.g. several undersaturated pressure
        points sharing one closing `/`, or
        - A *new-group* introduction (`n_columns + 1` tokens: the primary-key
        value followed by its first row), optionally followed by more
        continuation rows for that same, just-introduced group, all still
        sharing that one closing `/`.

        The two shapes are distinguished by token count modulo `n_columns`
        (`0` -> pure continuation, `1` -> new group + continuations), which is
        unambiguous since every registered miscible table has `n_columns >= 2`.
        A segment with exactly one token is the degenerate new-group case with
        zero rows - a standalone primary-key line with no row data on it,
        which some decks use instead of the inline form.
        """
        tables: list[Table] = []
        # One table is a list of groups, each a key and the token rows under it
        groups: list[tuple[float, list[list[str]]]] = []
        pk_column_name = self.primary_key
        assert pk_column_name is not None  # guarded by caller
        n_columns = len(self.columns)
        assert n_columns >= 2, f"{self.name}: miscible tables need >= 2 data columns."

        def close_table() -> None:
            if not groups:
                return
            table_number = len(tables) + 1
            table: Table = []
            for key, rows in groups:
                fill_defaulted_table_entries(
                    self.columns,
                    rows,
                    keyword=self.name,
                    table_number=table_number,
                    scope=f", {pk_column_name} {key:g}",
                )
                for tokens in rows:
                    row = self._row_from_tokens(tokens)
                    row[pk_column_name] = key
                    table.append(row)
            tables.append(table)
            groups.clear()

        for segment in split_segments(body):
            tokens = tokenize(segment)
            n_tokens = len(tokens)

            if n_tokens == 0:
                close_table()
                continue

            idx = 0
            if n_tokens % n_columns == 1:
                # New primary-key group: leading token introduces it.
                if tokens[0] == "1*":
                    raise DeckParseError(
                        f"{self.name}: the {pk_column_name!r} value that introduces a group "
                        f"cannot use the default designator ('1*') in table "
                        f"{len(tables) + 1}, group {len(groups) + 1}."
                    )
                try:
                    key = float(tokens[0])
                except ValueError as exc:
                    raise DeckParseError(
                        f"{self.name}: expected a numeric {pk_column_name!r} "
                        f"value, got {tokens[0]!r}."
                    ) from exc
                groups.append((key, []))
                idx = 1
            elif n_tokens % n_columns != 0:
                raise DeckParseError(
                    f"{self.name}: row segment has {n_tokens} token(s); expected "
                    f"a multiple of {n_columns} (continuation rows), optionally "
                    f"prefixed by one {pk_column_name!r} value."
                )

            while idx < n_tokens:
                if not groups:
                    raise DeckParseError(
                        f"{self.name}: data row encountered before any "
                        f"{pk_column_name!r} value was introduced."
                    )
                groups[-1][1].append(list(tokens[idx : idx + n_columns]))
                idx += n_columns

        close_table()
        return tables


TimeUnit = typing.Literal["days", "hours", "seconds"]


def timedelta_to_timeunit(delta: datetime.timedelta, time_unit: TimeUnit) -> float:
    """
    Converts the difference between two deck dates, including any time of day, to `time_unit`.

    :param delta: Difference between two deck dates.
    :param time_unit: Unit to express the difference in.
    :returns: The difference in `time_unit`.
    """
    seconds = delta.total_seconds()
    if time_unit == "seconds":
        return seconds
    days = seconds / c.SECONDS_PER_DAY
    if time_unit == "days":
        return days
    return days * c.HOURS_PER_DAY


def get_schedule_clock(
    deck: Deck,
    time_unit: TimeUnit = "days",
    *,
    restart_time: Number = 0.0,
    restart_report_step: Integer = 0,
) -> tuple[dict[int, float], list[float]]:
    """
    Takes one linear pass over `deck.records` (already in file order), tracking the elapsed-time
    clock that `TSTEP` and `DATES` advance.

    `TSTEP` advances the clock by each of its entries in turn, and every entry is a report time.
    `DATES` jumps the clock to each listed calendar date in order, and every date is a report time.

    Each record's `.start` offset is mapped to the clock value in effect at that point. A `TSTEP`
    or `DATES` record gets the clock value after its last entry, since every record that follows
    comes after all of them. Records before the first `TSTEP` or `DATES` get `0.0`.

    A `TSTEP` entry that is not a number always raises. Other problems are reported with
    `deck.strict` deciding between a warning and an error: a `START` that cannot be read (the
    first `DATES` is then time zero), a `DATES` entry that is not a date (it is skipped), and a
    `TSTEP` step or `DATES` entry that would move the clock backwards.

    :param deck: Scanned deck.
    :param time_unit: Time unit for elapsed time values (`"days"`, `"hours"`, or `"seconds"`).
        `TSTEP` entries are read in the deck's own time unit, which this must match.
    :param restart_time: For a deck that restarts without `SKIPREST`, the elapsed time of the
        restart, from which the `TSTEP` entries count. Records before the first `TSTEP` or
        `DATES` keep `0.0`, as they are in effect at the restart.
    :param restart_report_step: The report step of the restart. That many report times, evenly
        spaced up to `restart_time`, stand for the steps before it, so that the report steps
        after it are numbered from there.
    :returns: `({record.start: elapsed_time}, report_times)`. `report_times` is sorted, has no
        repeats, and always starts with `0.0`.
    :raises DeckParseError: If a `TSTEP` entry is not a number, or (when `deck.strict`) for any of
        the problems above.
    """
    # Resolve the simulation start date from `START` keyword, if present.
    # This makes sure `DATES`-based elapsed time is correct even when the first `DATES`
    # entry is not the same as `START`.
    start_record = deck.get_first_record_for("START")
    start_date: datetime.datetime | None = None
    if start_record is not None:
        start_body = first_segment(start_record.body)
        start_tokens = tokenize(start_body, expand_repeats=True)
        try:
            start_date = _parse_datetime(start_tokens, "START")
        except DeckParseError as exc:
            # Malformed `START`. Fall back to lazy discovery
            report(
                f"`START` cannot be read ({exc}). The first `DATES` entry is taken as time zero.",
                strict=deck.strict,
                stacklevel=3,
            )

    times: dict[int, float] = {}
    report_times: set[float] = {0.0}
    current_time = 0.0
    if restart_time > 0:
        steps = max(int(restart_report_step), 1)
        report_times.update(float(restart_time) * step / steps for step in range(1, steps + 1))

    for record in deck.records:
        if record.keyword == "TSTEP":
            current_time = max(current_time, float(restart_time))
            body = first_segment(record.body)
            for token in tokenize(body, expand_repeats=True):
                if token:
                    try:
                        step = float(token)
                    except ValueError:
                        hint = (
                            " A defaulted ('N*') step has no value." if token.endswith("*") else ""
                        )
                        raise DeckParseError(
                            f"TSTEP: non-numeric time-step value {token!r}.{hint}"
                        ) from None
                    if not math.isfinite(step):
                        raise DeckParseError(f"TSTEP: time-step value {token!r} is not finite.")
                    if step < 0:
                        report(
                            f"`TSTEP` step {token} moves the clock backwards.",
                            strict=deck.strict,
                            stacklevel=3,
                        )
                    current_time += step
                    report_times.add(current_time)
            times[record.start] = current_time

        elif record.keyword == "DATES":
            # A single `DATES` block may carry multiple date entries, each
            # terminated by its own '/'. Walk every segment that has tokens.
            for segment in split_segments(record.body):
                tokens = tokenize(segment, expand_repeats=True)
                if not tokens:
                    continue
                try:
                    parsed_date = _parse_datetime(tokens, "DATES")
                except DeckParseError as exc:
                    report(
                        f"`DATES` entry {tokens!r} cannot be read ({exc}). It is skipped.",
                        strict=deck.strict,
                        stacklevel=3,
                    )
                    continue

                if start_date is None:
                    # First `DATES` seen with no `START`. We treat it as time-zero.
                    start_date = parsed_date
                    current_time = 0.0
                else:
                    delta = parsed_date - start_date
                    previous_time = current_time
                    current_time = timedelta_to_timeunit(delta, time_unit)
                    if current_time < previous_time:
                        report(
                            f"`DATES` entry {' '.join(tokens)} is earlier than the deck's clock "
                            f"already reached. It is read as an earlier time.",
                            strict=deck.strict,
                            stacklevel=3,
                        )
                report_times.add(current_time)

            times[record.start] = current_time

        else:
            times[record.start] = current_time
    return times, sorted(report_times)


def get_schedule_times(deck: Deck, time_unit: TimeUnit = "days") -> dict[int, float]:
    """
    Maps each record's `.start` offset to the elapsed-time clock value in effect at that point.
    See `get_schedule_clock` for how `TSTEP` and `DATES` advance the clock.

    :param deck: Scanned deck.
    :param time_unit: Time unit for elapsed time values (`"days"`, `"hours"`, or `"seconds"`).
    :returns: `{record.start: elapsed_time}` for every record in `deck`.
    """
    return get_schedule_clock(deck, time_unit)[0]


def get_report_times(deck: Deck, time_unit: TimeUnit = "days") -> list[float]:
    """
    Returns every report time a deck asks for: each entry of every `TSTEP` and each date of every
    `DATES`, as elapsed time since the start, and `0.0`. A `TSTEP 5*30 /` gives a report time
    after each of its five 30 day entries, not only after their sum.

    :param deck: Scanned deck.
    :param time_unit: Time unit for elapsed time values (`"days"`, `"hours"`, or `"seconds"`).
    :returns: Sorted report times without repeats, starting with `0.0`.
    """
    return get_schedule_clock(deck, time_unit)[1]


class ScheduledRecordKeyword(RepeatedRecordKeyword[T | float]):
    """
    A `RepeatedRecordKeyword` whose parsed records are also stamped with `"schedule_time"`

    `"schedule_time"` elapsed time in the deck's unit system (days/hours/seconds)
    since simulation start.

    Expects `schedule_times` (from `DeckFile._schedule_times`, computed once per
    file, same lifecycle as `operations`) to be passed in by the caller.
    Falls back to computing it fresh from `deck` if called directly without
    one, so this still works standalone, just less efficiently.

    A keyword made with `expands_well_patterns` has a first field that names a well, which may be
    a pattern (`PRODU*`, `?-1H`). Each such record becomes one record per well it fits, among the
    wells `WELSPECS` had defined by the record's time.
    """

    __slots__ = ("defaults_from", "expands_well_patterns", "keeps_position")

    def __init__(
        self,
        name: str,
        fields: typing.Sequence[Field[T]],
        *,
        expands_well_patterns: bool = False,
        defaults_from: typing.Mapping[str, tuple[str, Integer]] | None = None,
        keeps_position: bool = False,
    ) -> None:
        """
        :param name: The keyword's name.
        :param fields: The fields of a record.
        :param expands_well_patterns: Whether the first field names wells that a pattern or a well
            list may stand for.
        :param defaults_from: For a field that another keyword gives the default of, the field's
            name mapped to that keyword's name and the position of the item that holds the default
            (from 0). A record that leaves the field out takes the value the latest occurrence of
            that keyword before it gives, if it gives one.
        :param keeps_position: Whether each record also has `deck_position`, where its keyword
            starts in the deck, for a keyword whose records must be applied in deck order with
            those of another.
        """
        super().__init__(name, fields)  # type: ignore[arg-type]
        self.expands_well_patterns = expands_well_patterns
        self.defaults_from = dict(defaults_from or {})
        self.keeps_position = keeps_position

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
        time_unit: TimeUnit = "days",
    ) -> list[dict[str, T | float | None]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        times = (
            schedule_times if schedule_times is not None else get_schedule_times(deck, time_unit)
        )
        results: list[dict[str, T | float | None]] = []
        positions: list[Integer] = []
        for record in records:
            schedule_time = times.get(record.start, 0.0)
            for line in split_segments(record.body):
                tokens = tokenize(line, expand_repeats=True)
                if not tokens:
                    continue

                parsed = self.parse_tokens(tokens)
                parsed["schedule_time"] = schedule_time
                if self.keeps_position:
                    parsed["deck_position"] = record.start

                for field, (source, item) in self.defaults_from.items():
                    if parsed.get(field) is None:
                        given = get_given_default(deck, source, item=item, before=record.start)
                        if given is not None:
                            parsed[field] = given  # type: ignore[arg-type]

                results.append(parsed)
                positions.append(record.start)

        if self.expands_well_patterns:
            defined_wells = get_defined_wells(deck, times)
            results = expand_well_patterns(
                results,
                keyword=self.name,
                defined_wells=defined_wells,
                well_lists=get_well_list_edits(deck, times, defined_wells=defined_wells),
                positions=positions,
            )
        return results or None


def get_given_default(
    deck: Deck, keyword: str, *, item: Integer, before: Integer
) -> Number | None:
    """
    Reads an item of the latest occurrence of a keyword before a place in the deck. An item the
    latest occurrence leaves out is not taken from an earlier one.

    :param deck: The deck to read.
    :param keyword: The keyword that gives the default.
    :param item: Position of the item in the keyword's record, from 0.
    :param before: Where in the deck the record that wants the default starts.
    :returns: The item as a number, or `None` when no occurrence before `before` gives the item (it
        is left out or written as `1*`).
    :raises DeckParseError: If the item is not a number.
    """
    found: Number | None = None
    for record in deck.get_records_for(keyword) or []:
        if record.start >= before:
            break

        tokens = tokenize(first_segment(record.body), expand_repeats=True)
        found = None
        if item < len(tokens) and tokens[item] != "1*":
            try:
                found = float(tokens[item])
            except ValueError as exc:
                raise DeckParseError(
                    f"{keyword} record: item {item + 1} got {tokens[item]!r}, which is not a number."
                ) from exc
    return found


def get_defined_wells(deck: Deck, schedule_times: dict[int, float]) -> list[tuple[str, float]]:
    """
    Reads the wells `WELSPECS` defines and when, from the first item of each of its records.

    :param deck: The deck to read.
    :param schedule_times: Schedule time of each record, by where it starts.
    :returns: `(well name, schedule time)` for each record, in deck order.
    """
    wells: list[tuple[str, float]] = []
    for record in deck.get_records_for("WELSPECS") or []:
        schedule_time = schedule_times.get(record.start, 0.0)
        for line in split_segments(record.body):
            tokens = tokenize(line, expand_repeats=True)
            if tokens:
                wells.append((tokens[0], schedule_time))
    return wells


@attrs.frozen(slots=True)
class WellListEdit:
    """One `WLIST` record: a change to a well list."""

    position: Integer
    """Where in the deck the keyword that holds the record starts."""

    name: str
    """The list's name, which starts with `*`."""

    action: str
    """`NEW`, `ADD`, `DEL` or `MOV`."""

    wells: tuple[str, ...]
    """The wells the record names, each well name pattern already replaced by the wells it fits."""


WELL_LIST_ACTIONS: frozenset[str] = frozenset({"NEW", "ADD", "DEL", "MOV"})
"""What a `WLIST` record may do to a well list."""


def get_well_list_edits(
    deck: Deck,
    schedule_times: dict[int, float],
    *,
    defined_wells: typing.Sequence[tuple[str, float]],
) -> list[WellListEdit]:
    """
    Reads the records of every `WLIST` in the deck.

    :param deck: The deck to read.
    :param schedule_times: Schedule time of each record, by where it starts.
    :param defined_wells: `(well name, schedule time)` of each well, from `get_defined_wells`.
    :returns: The edits in deck order. A well name pattern in a record is replaced by the wells
        defined by the record's time that it fits.
    :raises DeckParseError: If a record has no list name or action, or an action that is not one
        of `WELL_LIST_ACTIONS`.
    """
    edits: list[WellListEdit] = []
    for record in deck.get_records_for("WLIST") or []:
        time = schedule_times.get(record.start, 0.0)
        for line in split_segments(record.body):
            tokens = tokenize(line, expand_repeats=True)
            if not tokens:
                continue

            if len(tokens) < 2:
                raise DeckParseError("WLIST record: the list name and the action are required.")
            action = tokens[1].upper()
            if action not in WELL_LIST_ACTIONS:
                raise DeckParseError(
                    f"WLIST record: got unrecognised action {tokens[1]!r}. Action should be one "
                    f"of {', '.join(sorted(WELL_LIST_ACTIONS))}."
                )
            known = [well for well, defined_at in defined_wells if defined_at <= time]
            wells: list[str] = []
            for token in tokens[2:]:
                if "*" in token or "?" in token:
                    wells.extend(well for well in known if fnmatch.fnmatchcase(well, token))
                else:
                    wells.append(token)
            edits.append(
                WellListEdit(
                    position=record.start,
                    name=tokens[0],
                    action=action,
                    wells=tuple(dict.fromkeys(wells)),
                )
            )
    return edits


def get_well_list(
    edits: typing.Sequence[WellListEdit], *, name: str, position: Integer
) -> tuple[str, ...] | None:
    """
    Replays the edits of the well lists up to a place in the deck.

    `NEW` makes the list of the wells given, `ADD` appends the wells it lacks, `DEL` takes wells
    out and `MOV` appends them while taking them out of every other list.

    :param edits: Every edit of the deck, in deck order, from `get_well_list_edits`.
    :param name: The list's name.
    :param position: Where the keyword that uses the list starts. Only the edits before it count.
    :returns: The wells of the list, or `None` when no list of that name exists there.
    """
    lists: dict[str, dict[str, None]] = {}
    for edit in edits:
        if edit.position >= position:
            break

        members = lists.get(edit.name)
        if edit.action == "NEW":
            lists[edit.name] = dict.fromkeys(edit.wells)
        elif edit.action == "ADD":
            if members is None:
                members = lists[edit.name] = {}
            members.update(dict.fromkeys(edit.wells))
        elif edit.action == "DEL":
            if members is not None:
                for well in edit.wells:
                    members.pop(well, None)
        else:
            for other_name, other in lists.items():
                if other_name != edit.name:
                    for well in edit.wells:
                        other.pop(well, None)
            if members is None:
                members = lists[edit.name] = {}
            members.update(dict.fromkeys(edit.wells))
    found = lists.get(name)
    return None if found is None else tuple(found)


def expand_well_patterns(
    records: list[dict[str, typing.Any]],
    *,
    keyword: str,
    defined_wells: typing.Sequence[tuple[str, float]],
    well_lists: typing.Sequence[WellListEdit] = (),
    positions: typing.Sequence[Integer] | None = None,
) -> list[dict[str, typing.Any]]:
    """
    Replaces each record whose well name is a pattern or a well list by one record for every well
    it fits.

    A pattern that fits no well defined by the record's time is dropped with a warning, since it
    would otherwise fail the lookup of a well that does not exist. A name that begins with `*` and
    is a list as of the record's place in the deck takes the list's wells, which are not matched
    against the defined wells, as a list may be named before its wells are defined.

    :param records: The keyword's parsed records, in deck order.
    :param keyword: The keyword's name, for the warning.
    :param defined_wells: `(well name, schedule time)` of each well, from `get_defined_wells`.
    :param well_lists: The `WLIST` edits of the deck, from `get_well_list_edits`.
    :param positions: Where in the deck each record's keyword starts, for the lists. Without it
        no name is taken for a list.
    :returns: The records, with each pattern or list expanded in place.
    :raises DeckParseError: If the expanded records are more than `MAXIMUM_EXPANDED_RECORDS`.
    """
    expanded: list[dict[str, typing.Any]] = []
    wells_by_time: dict[float, list[str]] = {}
    fitted_by_pattern: dict[tuple[str, float], list[str]] = {}
    for index, record in enumerate(records):
        name = record.get("well")
        if not (isinstance(name, str) and ("*" in name or "?" in name)):
            expanded.append(record)
            continue

        if well_lists and positions is not None and name.startswith("*"):
            members = get_well_list(well_lists, name=name, position=positions[index])
            if members is not None:
                expanded.extend({**record, "well": well} for well in members)
                continue

        time = record["schedule_time"]
        fitted = fitted_by_pattern.get((name, time))
        if fitted is None:
            wells = wells_by_time.get(time)
            if wells is None:
                wells = list(
                    dict.fromkeys(well for well, defined_at in defined_wells if defined_at <= time)
                )
                wells_by_time[time] = wells

            fitted = [well for well in wells if fnmatch.fnmatchcase(well, name)]
            fitted_by_pattern[name, time] = fitted

        if not fitted:
            logger.warning(
                "The well name pattern '%s' of %s fits no well defined by day %g, so its record "
                "is ignored.",
                name,
                keyword,
                time,
            )
        expanded.extend({**record, "well": well} for well in fitted)
        if len(expanded) > MAXIMUM_EXPANDED_RECORDS:
            raise DeckParseError(
                f"The well name patterns of {keyword} expand it past MAXIMUM_EXPANDED_RECORDS "
                f"({MAXIMUM_EXPANDED_RECORDS:,}) records."
            )
    return expanded


class HeaderedScheduledRecordKeyword(Keyword[list[dict[str, typing.Any]]]):
    """
    A keyword whose body is one header record followed by zero or more
    detail records with a different field layout (`WELSEGS`, `COMPSEGS`),
    each occurrence stamped with `"schedule_time"` the same way
    `ScheduledRecordKeyword` stamps a flat `RepeatedRecordKeyword`.

    One dict per keyword occurrence in the deck, not one per detail
    record: `{**header_fields, "schedule_time": ..., "details": [{**detail_fields}, ...]}`.
    """

    __slots__ = ("detail_fields", "header_fields")

    def __init__(
        self,
        name: str,
        *,
        header_fields: typing.Sequence[Field[typing.Any]],
        detail_fields: typing.Sequence[Field[typing.Any]],
    ) -> None:
        super().__init__(name)
        self.header_fields = list(header_fields)
        self.detail_fields = list(detail_fields)

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
        time_unit: TimeUnit = "days",
    ) -> list[dict[str, typing.Any]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        times = (
            schedule_times if schedule_times is not None else get_schedule_times(deck, time_unit)
        )
        results: list[dict[str, typing.Any]] = []
        for record in records:
            lines = [tokenize(line) for line in split_segments(record.body)]
            lines = [line for line in lines if line]
            if not lines:
                continue

            parsed = parse_tokens(self.name, self.header_fields, lines[0])
            parsed["schedule_time"] = times.get(record.start, 0.0)
            parsed["details"] = [
                parse_tokens(self.name, self.detail_fields, line) for line in lines[1:]
            ]
            results.append(parsed)
        return results or None


class SettingsKeyword(Keyword[list[dict[str, typing.Any]]]):
    """
    A keyword that may appear many times in the `SCHEDULE` section, each occurrence holding a list
    of `NAME=VALUE` settings (`ZIPPY2`) that take effect from its `schedule_time` onwards.

    `parse` returns one dict per occurrence, in file order:

    - `"settings"`: `{NAME: value_or_None}`. `NAME` is upper-cased. The value is the text after the
      `=`, exactly as written (so it is for the caller to turn into a number), or `None` for a name
      written without `=value`. A later setting of the same name replaces an earlier one.
    - `"schedule_time"`: elapsed time at which the occurrence takes effect, in the deck's time
      unit.
    """

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
        time_unit: TimeUnit = "days",
    ) -> list[dict[str, typing.Any]] | None:
        records = deck.get_records_for(self.name)
        if not records:
            return None

        times = (
            schedule_times if schedule_times is not None else get_schedule_times(deck, time_unit)
        )
        results: list[dict[str, typing.Any]] = []
        for record in records:
            settings: dict[str, str | None] = {}
            for token in tokenize(first_segment(record.body)):
                if token == "1*":
                    continue
                name, equals, value = token.partition("=")
                settings[name.strip().upper()] = value.strip() if equals else None
            results.append({"settings": settings, "schedule_time": times.get(record.start, 0.0)})
        return results


class MultiRecordScheduledKeyword(Keyword[list[dict[str, typing.Any]]]):
    """
    A keyword that may appear many times in the `SCHEDULE` section, each occurrence being a fixed
    sequence of differently laid out `/`-terminated records (`TUNING`).

    Every record is positional and every item optional, so an empty record (a lone `/`) is the way
    to leave the whole record at the simulator's defaults.

    `parse` returns one dict per occurrence, in file order: one entry per record, keyed by the
    record's name and holding that record's fields, plus `"schedule_time"` (elapsed time at which
    the occurrence takes effect, in the deck's time unit).

    An occurrence with fewer terminated records than the keyword has is reported (a warning, or a
    `DeckParseError` when `deck.strict`), and the records it lacks are read as empty. Anything
    after the last record that is not a lone `/` is reported the same way and ignored.
    """

    __slots__ = ("records",)

    def __init__(
        self,
        name: str,
        records: typing.Sequence[tuple[str, typing.Sequence[Field[typing.Any]]]],
    ) -> None:
        """
        Creates a keyword with the given name.

        :param name: Keyword name.
        :param records: `(record name, fields)` for each record, in the order they are written.
        """
        super().__init__(name)
        self.records = [(record_name, list(fields)) for record_name, fields in records]

    def parse(
        self,
        deck: Deck,
        dims: GridDimensions | None,
        *,
        operations: list[Operation] | None = None,
        schedule_times: dict[int, float] | None = None,
        time_unit: TimeUnit = "days",
    ) -> list[dict[str, typing.Any]] | None:
        occurrences = deck.get_records_for(self.name)
        if not occurrences:
            return None

        times = (
            schedule_times if schedule_times is not None else get_schedule_times(deck, time_unit)
        )
        results: list[dict[str, typing.Any]] = []
        for occurrence in occurrences:
            # Everything before a `/` is a record; what follows the last `/` is not.
            segments = split_segments(occurrence.body)[:-1]
            if len(segments) < len(self.records):
                report(
                    f"{self.name} has {len(segments)} `/`-terminated record(s) but needs "
                    f"{len(self.records)}. The missing record(s) are read as empty, so every item "
                    "in them takes its default.",
                    strict=deck.strict,
                    stacklevel=3,
                )
            extra = [segment for segment in segments[len(self.records) :] if segment.strip()]
            if extra:
                report(
                    f"{self.name} has data after its {len(self.records)} records, which is "
                    "ignored.",
                    strict=deck.strict,
                    stacklevel=3,
                )

            parsed: dict[str, typing.Any] = {}
            for index, (record_name, fields) in enumerate(self.records):
                segment = segments[index] if index < len(segments) else ""
                parsed[record_name] = parse_tokens(
                    self.name, fields, tokenize(segment, expand_repeats=True)
                )
            parsed["schedule_time"] = times.get(occurrence.start, 0.0)
            results.append(parsed)
        return results
