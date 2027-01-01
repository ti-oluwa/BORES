"""
The `BOX` / `ENDBOX` / `EQUALS` / `ADD` / `MULTIPLY` /
`COPY` / `MAXVALUE` / `MINVALUE` operator resolution, and the operators over regions and
expressions: `EQUALREG` / `ADDREG` / `MULTIREG` / `COPYREG` and `OPERATE` / `OPERATER`.

Operators allow bulk modification of per-cell arrays without
re-stating the full array. They work in file order: every
`EQUALS`/`ADD`/`MULTIPLY`/`COPY`/`MAXVALUE`/`MINVALUE`
record targets a named keyword array and is applied to a sub-grid box.
The active box is set by the most recent `BOX` record in file order
(or reset to the full grid by `ENDBOX`); individual operator records
may also carry an inline box override as six trailing integers.

`EQUALREG`, `ADDREG`, `MULTIREG` and `COPYREG` apply to the cells of one region of a region array
(`MULTNUM`, `FLUXNUM` or `OPERNUM`, as `M`, `F` or `O`), wherever they are. `OPERATE` and
`OPERATER` set an array from an expression of another array (see `OPERATE_FUNCTIONS`), over a box
or over the cells of a region. The arrays an operator reads are their values at the point in the
deck where the operator is written. An array no keyword names, such as `WORK1`, is a work array:
it holds `0` until an operator writes it.
"""

import typing
import warnings

import numpy as np

from bores.datastructures import GridDimensions
from bores.deck.core import Deck, first_segment, report, split_segments, tokenize
from bores.types import FloatArray, Integer, Number, NumberArray, OneDimension, ThreeDimensions

__all__ = [
    "OPERATE_FUNCTIONS",
    "OPERATOR_CONTROL_KEYWORDS",
    "Operation",
    "apply_operation",
    "resolve_operations",
]

BOX_KEYWORD = "BOX"
ENDBOX_KEYWORD = "ENDBOX"
REGION_OPERATOR_KEYWORDS: frozenset[str] = frozenset({"EQUALREG", "ADDREG", "MULTIREG", "COPYREG"})
"""The operators that apply to the cells of one region of a region array."""

EXPRESSION_OPERATOR_KEYWORDS: frozenset[str] = frozenset({"OPERATE", "OPERATER"})
"""The operators that set an array from an expression of another: over a box, or over a region."""

OPERATOR_KEYWORDS: frozenset[str] = (
    frozenset({
        "EQUALS",
        "ADD",
        "MULTIPLY",
        "COPY",
        "MAXVALUE",
        "MINVALUE",
    })
    | REGION_OPERATOR_KEYWORDS
    | EXPRESSION_OPERATOR_KEYWORDS
)

REGION_SET_NAMES: dict[str, str] = {"M": "MULTNUM", "F": "FLUXNUM", "O": "OPERNUM"}
"""The region arrays a region operator names with one letter, by that letter."""

DEFAULT_REGION_SET = "F"
"""The region set a region operator that names none takes."""

DEFAULT_EXPRESSION_REGION_ARRAY = "OPERNUM"
"""The region array `OPERATER` takes when its record names none."""

OPERATE_FUNCTIONS: tuple[str, ...] = (
    "ABS",
    "ADDX",
    "COPY",
    "INV",
    "LOG10",
    "LOGE",
    "MAXLIM",
    "MINLIM",
    "MULTA",
    "MULTIPLY",
    "MULTP",
    "MULTX",
    "POLY",
    "SLOG",
)
"""
What `OPERATE` and `OPERATER` can do, with `R` the value of the target array, `A` the value of the
source array and `P1` and `P2` the two parameters (`0` when a record leaves them out):

- `ABS`: `R = |A|`
- `ADDX`: `R = A + P1`
- `COPY`: `R = A`
- `INV`: `R = 1 / A`
- `LOG10`: `R = log10(A)`
- `LOGE`: `R = ln(A)`
- `MAXLIM`: `R = min(A, P1)`
- `MINLIM`: `R = max(A, P1)`
- `MULTA`: `R = A * P1 + P2`
- `MULTIPLY`: `R = R * A`
- `MULTP`: `R = P1 * A ** P2`
- `MULTX`: `R = A * P1`
- `POLY`: `R = R + P1 * A ** P2`
- `SLOG`: `R = 10 ** (P1 + P2 * A)`
"""

OPERATOR_CONTROL_KEYWORDS: frozenset[str] = (
    frozenset({BOX_KEYWORD, ENDBOX_KEYWORD}) | OPERATOR_KEYWORDS
)
"""
Keywords that scope or drive operators rather than holding their own
per-cell data; never matched as a plain `bores.deck.keywords.base.ArrayKeyword` value.
"""


class Operation(typing.NamedTuple):
    """One resolved operator instruction (`EQUALS` / `ADD` / etc.)."""

    op: str
    """
    Operator name: one of `EQUALS`, `ADD`, `MULTIPLY`, `COPY`,
    `MAXVALUE`, `MINVALUE`.
    """

    target: str
    """Upper-cased name of the keyword array being modified."""

    value: Number | None
    """
    Scalar operand for `EQUALS` / `ADD` / `MULTIPLY` / `MAXVALUE` /
    `MINVALUE`; `None` for `COPY`.
    """

    source: str | None
    """Upper-cased source keyword name for `COPY`; `None` otherwise."""

    box: tuple[Integer, Integer, Integer, Integer, Integer, Integer]
    """**0-based** inclusive `(i1, i2, j1, j2, k1, k2)` sub-grid box."""

    order: tuple[int, int]
    """
    `(record_start, line_index)` sort key.

    `record_start` is the character offset of the operator keyword's own
    `bores.deck.core.Record` in the source text (same offset space
    used by data-block assign events), and `line_index` breaks ties between
    multiple operation lines within the same operator block.
    """

    source_default: Number | None = None
    """
    For `COPY`: the value cells of the source array have before anything is written to them (the
    source keyword's own default, e.g. `1.0` for `NTG`). `None` when the source is not a known
    array keyword, in which case a name-based guess is used.
    """

    source_column_shape: tuple[str, ...] | None = None
    """For `COPY`: the short-form `column_shape` of the source array keyword, if it has one."""

    region: Integer | None = None
    """For the region operators and `OPERATER`: the region number whose cells the record applies to."""

    region_array: str | None = None
    """
    For the region operators and `OPERATER`: the upper-cased name of the array that holds the
    region numbers.
    """

    region_default: Number | None = None
    """The value cells of `region_array` have before anything is written to them."""

    function: str | None = None
    """For `OPERATE` and `OPERATER`: the upper-cased name of the function (see `OPERATE_FUNCTIONS`)."""

    parameters: tuple[Number, Number] = (0.0, 0.0)
    """For `OPERATE` and `OPERATER`: the first and second parameter of the function."""


ArrayInfo = typing.Mapping[str, tuple[Number, tuple[str, ...] | None]]
"""
What the operator resolver needs to know about array keywords, by name: `(default_value,
column_shape)`. Built by `bores.deck.file.DeckFile` from its registry.
"""


def get_default_box(dims: GridDimensions) -> tuple[int, int, int, int, int, int]:
    """Returns the 0-based inclusive box covering every cell in the grid."""
    return (0, dims.nx - 1, 0, dims.ny - 1, 0, dims.nz - 1)


def clamp_box(
    i1: Integer,
    i2: Integer,
    j1: Integer,
    j2: Integer,
    k1: Integer,
    k2: Integer,
    dims: GridDimensions,
) -> tuple[Integer, Integer, Integer, Integer, Integer, Integer]:
    """Clamps a raw (possibly out-of-bounds) box to grid extents and sorts each pair."""
    i1, i2 = sorted((max(0, min(i1, dims.nx - 1)), max(0, min(i2, dims.nx - 1))))
    j1, j2 = sorted((max(0, min(j1, dims.ny - 1)), max(0, min(j2, dims.ny - 1))))
    k1, k2 = sorted((max(0, min(k1, dims.nz - 1)), max(0, min(k2, dims.nz - 1))))
    return i1, i2, j1, j2, k1, k2


def parse_box(
    tokens: typing.Sequence[str],
    fallback: tuple[Integer, Integer, Integer, Integer, Integer, Integer],
    dims: GridDimensions,
    *,
    label: str,
    strict: bool,
) -> tuple[Integer, Integer, Integer, Integer, Integer, Integer] | None:
    """
    Turns up to six 1-based box tokens (`I1 I2 J1 J2 K1 K2`) into a 0-based inclusive box.

    As in any deck record, items left off the end are defaulted, and a bound written `1*` is
    defaulted too. A defaulted bound takes the matching bound of `fallback`.

    A box that does not fit the grid (a bound outside it, or a lower bound above its upper bound)
    is reported, and in a lenient parse is then clamped to the grid and sorted.

    :param tokens: Box tokens, as many as the record gave (extra tokens are ignored).
    :param fallback: 0-based box that supplies defaulted bounds.
    :param dims: Grid extent.
    :param label: What the box belongs to, for messages (e.g. "`BOX` record").
    :param strict: Raise instead of warning.
    :returns: The box, or `None` if a bound is not an integer (reported first).
    """
    padded = [*tokens[:6], *["1*"] * (6 - len(tokens[:6]))]
    bounds: list[Integer] = []
    for token, default in zip(padded, fallback, strict=True):
        if token == "1*":
            bounds.append(default)
            continue
        try:
            # Minus 1, to move from 1-based to 0-based indexing used internally.
            bounds.append(int(token) - 1)
        except ValueError:
            report(
                f"{label} has the non-integer box bound {token!r} (expected I1 I2 J1 J2 K1 K2).",
                strict=strict,
                stacklevel=3,
            )
            return None

    problems: list[str] = []
    for axis, (lower, upper), size in zip(
        "IJK",
        zip(bounds[0::2], bounds[1::2], strict=True),
        (dims.nx, dims.ny, dims.nz),
        strict=True,
    ):
        if lower < 0 or upper < 0 or lower >= size or upper >= size:
            problems.append(f"{axis} bounds {lower + 1}-{upper + 1} fall outside 1-{size}")
        elif lower > upper:
            problems.append(f"{axis}1 ({lower + 1}) is above {axis}2 ({upper + 1})")

    if problems:
        report(
            f"{label} does not fit the {dims.nx}x{dims.ny}x{dims.nz} grid: {'; '.join(problems)}. "
            "The box is clamped to the grid and its bounds sorted.",
            strict=strict,
            stacklevel=3,
        )
    return clamp_box(*bounds, dims=dims)


def resolve_operations(
    deck: Deck, dims: GridDimensions, *, array_info: ArrayInfo | None = None
) -> list[Operation]:
    """
    Walks every `BOX` / `ENDBOX` / operator record in deck order and
    resolve each operator record to a concrete `Operation`.

    `BOX` updates the active box for all subsequent operator records until
    `ENDBOX` resets it to the full grid extent. The active box is
    deck-order state, independent of which keyword each operator record
    targets.

    :param deck: Pre-scanned `bores.deck.core.Deck`.
    :param dims: Grid extent, needed to clamp/resolve box bounds and the
        default (whole-grid) box.
    :param array_info: Default value and short form of known array keywords, by name. Lets a
        `COPY` read its source array the way the source keyword itself would.
    :returns: Resolved operations in file order (by `order`).
    """
    default_box = get_default_box(dims)
    current_box = default_box
    operations: list[Operation] = []

    for record in deck.records:
        if record.keyword == BOX_KEYWORD:
            # A box that cannot be read must not be dropped quietly: the operators after it
            # would then act on the previous box (usually the whole grid).
            box = parse_box(
                tokenize(first_segment(record.body)),
                default_box,
                dims,
                label="`BOX` record",
                strict=deck.strict,
            )
            if box is None:
                warn_box_ignored(deck.strict)
                continue
            current_box = box

        elif record.keyword == ENDBOX_KEYWORD:
            current_box = default_box

        elif record.keyword in OPERATOR_KEYWORDS:
            for line_index, op in enumerate(
                parse_operator_records(
                    record.body,
                    record.keyword,
                    current_box,
                    dims,
                    strict=deck.strict,
                    array_info=array_info,
                )
            ):
                operations.append(op._replace(order=(record.start, line_index)))

    return operations


def get_box_at(
    deck: Deck, dims: GridDimensions, position: Integer
) -> tuple[Integer, Integer, Integer, Integer, Integer, Integer] | None:
    """
    Gives the box in force at a place in the deck.

    :param deck: Scanned deck.
    :param dims: Grid extent.
    :param position: Character offset of a record in the deck.
    :returns: The 0-based inclusive box of the last `BOX` before `position`, or `None` if none is
        in force: there is none, or an `ENDBOX` follows it.
    """
    if not deck.has(BOX_KEYWORD):
        return None

    latest = None
    for record in (*deck.get_records_for(BOX_KEYWORD), *deck.get_records_for(ENDBOX_KEYWORD)):
        if record.start < position and (latest is None or record.start > latest.start):
            latest = record

    if latest is None or latest.keyword == ENDBOX_KEYWORD:
        return None
    return parse_box(
        tokenize(first_segment(latest.body)),
        get_default_box(dims),
        dims,
        label="`BOX` record",
        strict=deck.strict,
    )


def warn_box_ignored(strict: bool) -> None:
    """Warns that an unreadable `BOX` was ignored and the previous box stays in force."""
    if not strict:
        report(
            "The unreadable `BOX` record is ignored, so the operators after it apply to the "
            "previous box.",
            strict=False,
            stacklevel=3,
        )


def parse_operator_records(
    body: str,
    op: str,
    box: tuple[Integer, Integer, Integer, Integer, Integer, Integer],
    dims: GridDimensions,
    *,
    strict: bool = False,
    array_info: ArrayInfo | None = None,
) -> typing.Iterator[Operation]:
    """
    Parses the (possibly multi-record) body of a single operator block.

    Each `/`-delimited line is one record. An optional trailing 6
    integers on the same record override the ambient `BOX` for that
    record only (standard deck shorthand). The per-record override is
    clamped to grid bounds, just like an explicit `BOX` keyword.

    :param body: Raw record body (between the operator keyword and its
        terminating `/`), which may itself contain embedded `/`
        characters separating individual records.
    :param op: Operator name.
    :param box: Ambient box active at this point in the deck. A bound written as
        `1*` in a record's own box takes the matching bound from this box. (An `OPERATE` record
        that names a box sets the box of the records after it in the same keyword.)
    :param dims: Grid dimensions, used to clamp per-record box overrides.
    :param strict: Raise a `DeckParseError` for a malformed record (or box) instead of skipping it
        with a warning.
    :param array_info: See `resolve_operations`.
    :yields: One `Operation` per record line (`order` field is
        a placeholder `(0, 0)` — the caller replaces it).
    """
    for line in split_segments(body):
        tokens = tokenize(line)
        if not tokens:
            continue

        if op in REGION_OPERATOR_KEYWORDS:
            operation = parse_region_record(tokens, op, box, strict=strict, array_info=array_info)
            if operation is not None:
                yield operation
            continue
        if op in EXPRESSION_OPERATOR_KEYWORDS:
            operation = parse_expression_record(
                tokens, op, box, dims, strict=strict, array_info=array_info
            )
            if operation is not None:
                yield operation
                if op == "OPERATE":
                    # The box an `OPERATE` record names holds for the records after it that name
                    # none.
                    box = operation.box
            continue

        record_box = box

        if op == "COPY":
            if len(tokens) < 2:
                report(
                    f"`COPY` record {tokens!r} needs a source and target keyword; skipping it.",
                    strict=strict,
                    stacklevel=3,
                )
                continue
            source, target = tokens[0].upper(), tokens[1].upper()
            value = None
            extra = tokens[2:]
        else:
            if len(tokens) < 2:
                report(
                    f"`{op}` record {tokens!r} needs a target keyword and value; skipping it.",
                    strict=strict,
                    stacklevel=3,
                )
                continue
            target = tokens[0].upper()
            source = None
            try:
                value = float(tokens[1])
            except ValueError:
                report(
                    f"`{op}` record for {target!r} has non-numeric value {tokens[1]!r}; "
                    "skipping it.",
                    strict=strict,
                    stacklevel=3,
                )
                continue
            extra = tokens[2:]

        if extra:
            # A defaulted bound (`1*`, or one left off the end) keeps the ambient box's own bound.
            parsed = parse_box(
                extra,
                box,
                dims,
                label=f"`{op}` record for {target!r}",
                strict=strict,
            )
            # An unreadable inline box was reported above; the record then uses the ambient box.
            if parsed is not None:
                record_box = parsed

        source_default, source_column_shape = (
            (array_info or {}).get(source, (None, None)) if source is not None else (None, None)
        )
        yield Operation(
            op=op,
            target=target,
            value=value,
            source=source,
            box=record_box,
            order=(0, 0),
            source_default=source_default,
            source_column_shape=source_column_shape,
        )


def parse_region_record(
    tokens: typing.Sequence[str],
    op: str,
    box: tuple[Integer, Integer, Integer, Integer, Integer, Integer],
    *,
    strict: bool,
    array_info: ArrayInfo | None,
) -> Operation | None:
    """
    Reads one record of `EQUALREG`, `ADDREG`, `MULTIREG` or `COPYREG`.

    `EQUALREG`, `ADDREG` and `MULTIREG` read `array value region [set]`, and `COPYREG` reads
    `source target region [set]`. The set is `M`, `F` or `O` for `MULTNUM`, `FLUXNUM` or
    `OPERNUM`, and `F` when the record leaves it out.

    :param tokens: The record's tokens.
    :param op: The operator's name.
    :param box: The ambient box, kept on the operation for uniform handling (the operator itself
        reaches every cell of the region).
    :param strict: Raise instead of warning for a record that cannot be read.
    :param array_info: See `resolve_operations`.
    :returns: The operation, or `None` if the record cannot be read (reported first).
    """
    needed = 3
    if len(tokens) < needed:
        report(
            f"`{op}` record {list(tokens)!r} needs {'a source, a target' if op == 'COPYREG' else 'an array, a value'} "
            "and a region number; skipping it.",
            strict=strict,
            stacklevel=4,
        )
        return None
    if len(tokens) > 4:
        report(
            f"`{op}` record {list(tokens)!r} has more than four items; the extra items are ignored.",
            strict=strict,
            stacklevel=4,
        )

    try:
        region = int(tokens[2])
    except ValueError:
        report(
            f"`{op}` record {list(tokens)!r} has the region number {tokens[2]!r}, which is not an "
            "integer; skipping it.",
            strict=strict,
            stacklevel=4,
        )
        return None

    set_token = tokens[3].upper() if len(tokens) > 3 and tokens[3] != "1*" else DEFAULT_REGION_SET
    region_array = REGION_SET_NAMES.get(set_token)
    if region_array is None:
        report(
            f"`{op}` record {list(tokens)!r} names the region set {tokens[3]!r}, which is not "
            "`M`, `F` or `O`; skipping it.",
            strict=strict,
            stacklevel=4,
        )
        return None
    region_default = (array_info or {}).get(region_array, (1.0, None))[0]

    value: Number | None = None
    source: str | None = None
    if op == "COPYREG":
        source, target = tokens[0].upper(), tokens[1].upper()
    else:
        target = tokens[0].upper()
        try:
            value = float(tokens[1])
        except ValueError:
            report(
                f"`{op}` record for {target!r} has non-numeric value {tokens[1]!r}; skipping it.",
                strict=strict,
                stacklevel=4,
            )
            return None

    source_default, source_column_shape = (
        (array_info or {}).get(source, (None, None)) if source is not None else (None, None)
    )
    return Operation(
        op=op,
        target=target,
        value=value,
        source=source,
        box=box,
        order=(0, 0),
        source_default=source_default,
        source_column_shape=source_column_shape,
        region=region,
        region_array=region_array,
        region_default=region_default,
    )


def parse_expression_record(
    tokens: typing.Sequence[str],
    op: str,
    box: tuple[Integer, Integer, Integer, Integer, Integer, Integer],
    dims: GridDimensions,
    *,
    strict: bool,
    array_info: ArrayInfo | None,
) -> Operation | None:
    """
    Reads one record of `OPERATE` or `OPERATER`.

    `OPERATE` reads `target i1 i2 j1 j2 k1 k2 function source parameter1 parameter2`; a record
    that names none of its box bounds works on the box in force (the ambient box, or the box of the
    record before it that named one), and one that names some takes the whole grid for the others. `OPERATER`
    reads `target region function source parameter1 parameter2 [region_array]`, with
    `OPERNUM` as the region array when the record leaves it out. A parameter left out or
    defaulted is `0`.

    :param tokens: The record's tokens.
    :param op: `OPERATE` or `OPERATER`.
    :param box: The ambient box, which an `OPERATE` record that names no bound works on.
    :param dims: Grid extent.
    :param strict: Raise instead of warning for a record that cannot be read.
    :param array_info: See `resolve_operations`.
    :returns: The operation, or `None` if the record cannot be read (reported first).
    """
    if op == "OPERATE":
        head, rest = 7, list(tokens[7:])
    else:
        head, rest = 2, list(tokens[2:])
    if len(tokens) < head + 2:
        report(
            f"`{op}` record {list(tokens)!r} needs at least a target, a function and a source "
            "array; skipping it.",
            strict=strict,
            stacklevel=4,
        )
        return None

    target = tokens[0].upper()
    function = rest[0].upper()
    source = rest[1].upper()
    if function not in OPERATE_FUNCTIONS:
        report(
            f"`{op}` record for {target!r} has the function {rest[0]!r}, which is not one of "
            f"{', '.join(OPERATE_FUNCTIONS)}; skipping it.",
            strict=strict,
            stacklevel=4,
        )
        return None

    parameters: list[Number] = []
    for token in [*rest[2:4], "1*", "1*"][:2]:
        if token == "1*":
            parameters.append(0.0)
            continue
        try:
            parameters.append(float(token))
        except ValueError:
            report(
                f"`{op}` record for {target!r} has the non-numeric parameter {token!r}; "
                "skipping it.",
                strict=strict,
                stacklevel=4,
            )
            return None

    record_box = box
    region: Integer | None = None
    region_array: str | None = None
    region_default: Number | None = None
    if op == "OPERATE":
        bounds = tokens[1:7]
        # A record that gives no bound at all works on the ambient box. One that gives some bounds
        # takes the whole grid for the others.
        named = any(token != "1*" for token in bounds)
        parsed = parse_box(
            bounds,
            get_default_box(dims) if named else box,
            dims,
            label=f"`OPERATE` record for {target!r}",
            strict=strict,
        )
        if parsed is not None:
            record_box = parsed
    else:
        try:
            region = int(tokens[1])
        except ValueError:
            report(
                f"`OPERATER` record for {target!r} has the region number {tokens[1]!r}, which is "
                "not an integer; skipping it.",
                strict=strict,
                stacklevel=4,
            )
            return None
        named = rest[4] if len(rest) > 4 else "1*"
        region_array = DEFAULT_EXPRESSION_REGION_ARRAY if named == "1*" else named.upper()
        region_default = (array_info or {}).get(region_array, (1.0, None))[0]

    source_default, source_column_shape = (array_info or {}).get(source, (None, None))
    return Operation(
        op=op,
        target=target,
        value=None,
        source=source,
        box=record_box,
        order=(0, 0),
        source_default=source_default,
        source_column_shape=source_column_shape,
        region=region,
        region_array=region_array,
        region_default=region_default,
        function=function,
        parameters=(parameters[0], parameters[1]),
    )


def evaluate_function(
    function: str,
    current: NumberArray[OneDimension] | NumberArray[ThreeDimensions],
    source: NumberArray[OneDimension] | NumberArray[ThreeDimensions],
    parameters: tuple[Number, Number],
) -> NumberArray[OneDimension] | NumberArray[ThreeDimensions]:
    """
    Evaluates one of the `OPERATE_FUNCTIONS` over arrays of the same shape.

    :param function: The function's name.
    :param current: The values of the target array, `R` in `OPERATE_FUNCTIONS`.
    :param source: The values of the source array, `A` in `OPERATE_FUNCTIONS`.
    :param parameters: The function's first and second parameter.
    :returns: The new values of the target array.
    :raises ValueError: If `function` is not one of the `OPERATE_FUNCTIONS`.
    """
    first, second = parameters
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if function == "ABS":
            return np.abs(source)
        if function == "ADDX":
            return source + first
        if function == "COPY":
            return source.copy()
        if function == "INV":
            return 1.0 / source
        if function == "LOG10":
            return np.log10(source)
        if function == "LOGE":
            return np.log(source)
        if function == "MAXLIM":
            return np.minimum(source, first)
        if function == "MINLIM":
            return np.maximum(source, first)
        if function == "MULTA":
            return source * first + second
        if function == "MULTIPLY":
            return current * source
        if function == "MULTP":
            return first * np.power(source, second)
        if function == "MULTX":
            return source * first
        if function == "POLY":
            return current + first * np.power(source, second)
        if function == "SLOG":
            return np.power(10.0, first + second * source)
    raise ValueError(f"{function!r} is not one of {', '.join(OPERATE_FUNCTIONS)}.")


def get_box_view(
    array: FloatArray[OneDimension],
    box: tuple[Integer, Integer, Integer, Integer, Integer, Integer],
    dims: GridDimensions,
) -> FloatArray[ThreeDimensions]:
    """
    Returns the cells of `box` as a writable 3-D view of the flat per-cell `array`.

    A flat array in deck order (`i` fastest, then `j`, then `k`) is a `(nz, ny, nx)` array in
    C order, so a box is a plain slice of it. Working on that view needs no index array and
    copies nothing, however large the box: a full-grid operator is the common case, and an
    index array for it would be as large as the grid itself.

    :param array: Flat `(n_cells,)` array. It must be contiguous, as every array built here is.
    :param box: **0-based** inclusive `(i1, i2, j1, j2, k1, k2)` box inside the grid.
    :param dims: Grid extent.
    :returns: A view of `array` over the box, indexed `[k, j, i]`.
    """
    if not array.flags.c_contiguous:
        # `reshape` of a strided array copies, and a write to the copy would be lost.
        raise ValueError("A box can only be taken from a contiguous array.")
    i1, i2, j1, j2, k1, k2 = box
    grid = array.reshape(dims.nz, dims.ny, dims.nx)
    return typing.cast("FloatArray[ThreeDimensions]", grid[k1 : k2 + 1, j1 : j2 + 1, i1 : i2 + 1])


def apply_operation(
    array: FloatArray[OneDimension],
    operation: Operation,
    dims: GridDimensions,
    resolve_source: typing.Callable[[str], FloatArray[OneDimension] | None],
) -> None:
    """
    Applies one resolved `Operation` to `array` in place, over its box.

    :param array: Flat `(n_cells,)` array for the operation's target
        keyword (already validated to belong to that keyword).
    :param operation: The resolved operation to apply.
    :param dims: Grid extent (for IJK -> flat index mapping).
    :param resolve_source: Callback returning the current array for a given
        keyword name, used by `COPY` to fetch the source array. May
        return `None` if the source keyword has no data yet. The returned array is only read.
    """
    if operation.op in REGION_OPERATOR_KEYWORDS or operation.op == "OPERATER":
        apply_region_operation(array, operation, resolve_source)
        return

    cells = get_box_view(array, operation.box, dims)

    if operation.op == "OPERATE":
        assert operation.source is not None and operation.function is not None
        source_array = resolve_source(operation.source)
        if source_array is None:
            warnings.warn(
                f"`OPERATE` source {operation.source!r} has no data; skipping `OPERATE` into "
                f"{operation.target!r}.",
                stacklevel=2,
            )
            return
        cells[...] = evaluate_function(
            operation.function,
            cells,
            get_box_view(source_array, operation.box, dims),
            operation.parameters,
        )
    elif operation.op == "EQUALS":
        cells[...] = operation.value
    elif operation.op == "ADD":
        cells += operation.value  # type: ignore
    elif operation.op == "MULTIPLY":
        cells *= operation.value  # type: ignore
    elif operation.op == "MAXVALUE":
        np.maximum(cells, operation.value, out=cells)  # type: ignore
    elif operation.op == "MINVALUE":
        np.minimum(cells, operation.value, out=cells)  # type: ignore
    elif operation.op == "COPY":
        assert operation.source is not None
        source_array = resolve_source(operation.source)
        if source_array is None:
            warnings.warn(
                f"`COPY` source {operation.source!r} has no data; skipping "
                f"`COPY` into {operation.target!r}.",
                stacklevel=2,
            )
            return
        cells[...] = get_box_view(source_array, operation.box, dims)


def apply_region_operation(
    array: NumberArray[OneDimension],
    operation: Operation,
    resolve_source: typing.Callable[[str], NumberArray[OneDimension] | None],
) -> None:
    """
    Applies one `EQUALREG`, `ADDREG`, `MULTIREG`, `COPYREG` or `OPERATER` to the cells of its
    region.

    :param array: Flat `(n_cells,)` array for the operation's target keyword, modified in place.
    :param operation: The resolved operation.
    :param resolve_source: Callback returning the array for a given keyword name as it is at the
        operation's place in the deck, or `None` if it has no data then.
    """
    assert operation.region_array is not None and operation.region is not None
    numbers = resolve_source(operation.region_array)
    if numbers is None:
        if operation.region_default is None:
            warnings.warn(
                f"`{operation.op}` region array {operation.region_array!r} has no data; skipping "
                f"`{operation.op}` into {operation.target!r}.",
                stacklevel=3,
            )
            return
        numbers = np.full(array.shape, operation.region_default)
    mask = numbers == operation.region
    if not mask.any():
        return

    if operation.op == "EQUALREG":
        array[mask] = operation.value
    elif operation.op == "ADDREG":
        array[mask] += operation.value  # type: ignore[operator]
    elif operation.op == "MULTIREG":
        array[mask] *= operation.value  # type: ignore[operator]
    else:
        assert operation.source is not None
        source_array = resolve_source(operation.source)
        if source_array is None:
            warnings.warn(
                f"`{operation.op}` source {operation.source!r} has no data; skipping "
                f"`{operation.op}` into {operation.target!r}.",
                stacklevel=3,
            )
            return
        if operation.op == "COPYREG":
            array[mask] = source_array[mask]
        else:
            assert operation.function is not None
            array[mask] = evaluate_function(
                operation.function, array[mask], source_array[mask], operation.parameters
            )
