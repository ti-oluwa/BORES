"""
Saturation function tables that a deck writes in another form than `SWOF` and `SGOF`, read as
the `SWOF` and `SGOF` tables they stand for.

- `SLGOF` is the `SGOF` table indexed by the liquid saturation.
- `SWOFLET` and `SGOFLET` give the parameters of the LET correlation of each region, from which
  the `SWOF` and `SGOF` rows are computed.

The curves are evaluated by the LET model of `bores.blackoil.satfunc.relperm.models.let`, which
writes a relative permeability from a normalized saturation `x` in `[0, 1]` and the parameters
`L`, `E` and `T` as `x**L / (x**L + E * (1 - x)**T)`, scaled by the end point relative
permeability. The capillary pressure uses the same shape between two end point pressures.

References:
    Lomeland, F., Ebeltoft, E., Thomas, W. H. (2005). A new versatile relative permeability
    correlation. Paper SCA2005-32, International Symposium of the Society of Core Analysts,
    Toronto.

    Lomeland, F. (2018). Overview of the LET family of versatile correlations for flow functions.
    Paper SCA2018-056, International Symposium of the Society of Core Analysts. (to verify)

    How the normalized saturations and the end points are placed for each curve, and for the
    capillary pressure, follows the documented behaviour of a reference simulator, checked
    against its output.
"""

import typing

import numpy as np

from bores.blackoil.satfunc.relperm.models.let import (
    LETParameters,
    compute_let_capillary_curve,
    compute_let_phase_curve,
)
from bores.deck.core import DeckParseError
from bores.types import Number, NumberArray, OneDimension

if typing.TYPE_CHECKING:
    from bores.deck.file import DeckFile

__all__ = [
    "LET_POINTS",
    "TABLE_SOURCES",
    "read_table_source",
    "sgof_rows_from_let",
    "sgof_rows_from_slgof",
    "swof_rows_from_let",
]

LET_POINTS = 200
"""Number of intervals the saturation range of a LET table is cut into, before its end points are added."""

TABLE_SOURCES: typing.Mapping[str, tuple[str, ...]] = {
    "SWOF": ("SWOFLET",),
    "SGOF": ("SLGOF", "SGOFLET"),
}
"""The keywords a deck can write in place of a table keyword, by the table keyword they stand for."""

Row = dict[str, Number]
"""One row of a table, by the name of its columns."""


def get_curve(
    record: Row,
    prefix: str,
    *,
    saturation: NumberArray[OneDimension],
    lower: Number,
    mobile: Number,
) -> NumberArray[OneDimension]:
    """
    Evaluates the relative permeability curve of one phase of a LET record.

    :param record: The row of the record.
    :param prefix: `water`, `gas` or `oil`, the start of the names of the curve's items.
    :param saturation: Saturation at which the curve is read, counted so that the phase is
        mobile above `lower`.
    :param lower: Saturation below which the phase does not flow.
    :param mobile: Width of the saturation interval over which the phase flows.
    :returns: The relative permeability at each saturation.
    """
    relperm, _ = compute_let_phase_curve(
        saturation=saturation,
        lower_saturation=lower,
        mobile_range=mobile,
        parameters=LETParameters(
            L=record[f"{prefix}_l"], E=record[f"{prefix}_e"], T=record[f"{prefix}_t"]
        ),
        maximum_relperm=record[f"{prefix}_end_point_relative_permeability"],
        minimum_mobile_pore_space=0.0,
        zeros=np.zeros_like(saturation),
    )
    return relperm


def get_capillary_pressure(
    record: Row,
    *,
    normalized: NumberArray[OneDimension],
    value_at_zero: Number,
    value_at_one: Number,
) -> NumberArray[OneDimension]:
    """
    Evaluates the capillary pressure curve of a LET record.

    :param record: The row of the record.
    :param normalized: Saturations scaled to `[0, 1]` along the direction the pressure rises from
        `value_at_zero`.
    :param value_at_zero: Pressure at a normalized saturation of 0.
    :param value_at_one: Pressure at a normalized saturation of 1.
    :returns: The capillary pressure at each saturation.
    """
    return compute_let_capillary_curve(
        normalized_saturation=normalized,
        parameters=LETParameters(
            L=record["capillary_pressure_l"],
            E=record["capillary_pressure_e"],
            T=record["capillary_pressure_t"],
        ),
        value_at_zero=value_at_zero,
        value_at_one=value_at_one,
    )


def saturation_grid(
    lower: Number, upper: Number, breakpoints: typing.Iterable[Number]
) -> NumberArray[OneDimension]:
    """
    Builds the saturations of a LET table: evenly spaced from `lower` to `upper`, with the
    breakpoints of the curves added where they fall between.

    :param lower: Lowest saturation.
    :param upper: Highest saturation.
    :param breakpoints: Saturations where a curve changes shape.
    :returns: Ascending saturations without repeats.
    """
    points = [np.linspace(lower, upper, LET_POINTS + 1)]
    points.append(np.array([point for point in breakpoints if lower < point < upper]))
    return np.unique(np.concatenate(points))  # type: ignore[return-value]


def check_denominator(value: Number, *, keyword: str, region: int, what: str) -> None:
    """
    Checks that the span a saturation is normalized by is positive.

    :param value: The span.
    :param keyword: The keyword being read, for the message.
    :param region: 1-based region number, for the message.
    :param what: How the span is written, for the message.
    :raises DeckParseError: If `value` is not above zero.
    """
    if value <= 0.0:
        raise DeckParseError(
            f"{keyword} region {region}: the saturations leave no mobile range ({what} is "
            f"{value:g}, not above zero)."
        )


def swof_rows_from_let(record: Row, *, region: int) -> list[Row]:
    """
    Computes the rows of a `SWOF` table from one `SWOFLET` record.

    With `Sw` the water saturation, the water curve is
    `Krtw * LET((Sw - Swcr) / (1 - Swcr - Sowcr))` and the oil curve is
    `Krto * LET((1 - Sw - Sowcr) / (1 - Swcr - Sowcr))`, with the L, E and T of each.
    The capillary pressure runs from the value at `Swco` to the value at `1 - Sorw`
    through `LET((Sw - Swco) / (1 - Swco - Sorw))` reversed. The table covers `Swco` to `1`. Above
    `1 - Sorw` it holds the end point values.

    :param record: The row of the `SWOFLET` record.
    :param region: 1-based region number, for messages.
    :returns: The rows `sw`, `krw`, `krow` and `pcow`.
    :raises DeckParseError: If a saturation range is empty.
    """
    swco = record["connate_water_saturation"]
    swcr = record["critical_water_saturation"]
    sorw = record["residual_oil_saturation"]
    sowcr = record["critical_oil_saturation"]
    mobile = 1.0 - swcr - sowcr
    check_denominator(mobile, keyword="SWOFLET", region=region, what="1 - Swcr - Sowcr")
    span = 1.0 - swco - sorw
    check_denominator(span, keyword="SWOFLET", region=region, what="1 - Swco - Sorw")

    upper = 1.0 - sorw
    grid = saturation_grid(swco, upper, (swcr, 1.0 - sowcr))
    if upper < 1.0:
        grid = np.append(grid, 1.0)

    krw = get_curve(record, "water", saturation=grid, lower=swcr, mobile=mobile)  # type: ignore[arg-type]
    krow = get_curve(record, "oil", saturation=1.0 - grid - sowcr, lower=0.0, mobile=mobile)  # type: ignore[arg-type]
    pcow = get_capillary_pressure(
        record,
        normalized=1.0 - (grid - swco) / span,  # type: ignore[arg-type]
        value_at_zero=record["capillary_pressure_at_residual_oil"],
        value_at_one=record["capillary_pressure_at_connate_water"],
    )
    return [
        {"sw": float(a), "krw": float(b), "krow": float(c), "pcow": float(d)}
        for a, b, c, d in zip(grid, krw, krow, pcow, strict=True)
    ]


def sgof_rows_from_let(record: Row, *, connate_water: Number, region: int) -> list[Row]:
    """
    Computes the rows of a `SGOF` table from one `SGOFLET` record.

    With `Sg` the gas saturation, the gas curve is
    `Krtg * LET((Sg - Sgcr) / (1 - Sgcr - Sogcr - Swco))` and the oil curve is
    `Krtog * LET((1 - Sg - Swco - Sogcr) / (1 - Sgcr - Sogcr - Swco))`. The capillary pressure
    rises from the value at `Sgl` to the value at `1 - Swco - Sorg` through
    `LET((Sg - Sgl) / (1 - Sgl - Swco - Sorg))`. The table covers `Sgl` to `1 - Swco - Sorg`.

    :param record: The row of the `SGOFLET` record.
    :param connate_water: Connate water saturation `Swco` of the region.
    :param region: 1-based region number, for messages.
    :returns: The rows `sg`, `krg`, `krog` and `pcog`.
    :raises DeckParseError: If a saturation range is empty.
    """
    sgl = record["minimum_gas_saturation"]
    sgcr = record["critical_gas_saturation"]
    sorg = record["residual_oil_saturation"]
    sogcr = record["critical_oil_saturation"]
    mobile = 1.0 - sgcr - sogcr - connate_water
    check_denominator(mobile, keyword="SGOFLET", region=region, what="1 - Sgcr - Sogcr - Swco")
    span = 1.0 - sgl - connate_water - sorg
    check_denominator(span, keyword="SGOFLET", region=region, what="1 - Sgl - Swco - Sorg")

    grid = saturation_grid(sgl, 1.0 - connate_water - sorg, (sgcr, 1.0 - connate_water - sogcr))
    krg = get_curve(record, "gas", saturation=grid, lower=sgcr, mobile=mobile)
    krog = get_curve(
        record,
        "oil",
        saturation=1.0 - grid - connate_water - sogcr,  # type: ignore[arg-type]
        lower=0.0,
        mobile=mobile,
    )
    pcog = get_capillary_pressure(
        record,
        normalized=(grid - sgl) / span,  # type: ignore[arg-type]
        value_at_zero=record["capillary_pressure_at_smallest_gas"],
        value_at_one=record["capillary_pressure_at_largest_gas"],
    )
    return [
        {"sg": float(a), "krg": float(b), "krog": float(c), "pcog": float(d)}
        for a, b, c, d in zip(grid, krg, krog, pcog, strict=True)
    ]


def sgof_rows_from_slgof(rows: typing.Sequence[Row]) -> list[Row]:
    """
    Turns the rows of a `SLGOF` table into those of the `SGOF` table it stands for.

    :param rows: The rows `sl`, `krg`, `krog` and `pcog`, in ascending `sl`.
    :returns: The rows `sg`, `krg`, `krog` and `pcog`, in ascending `sg`, with `sg = 1 - sl`.
    """
    return [
        {
            "sg": 1.0 - row["sl"],
            "krg": row["krg"],
            "krog": row["krog"],
            "pcog": row["pcog"],
        }
        for row in reversed(rows)
    ]


def flatten_regions(tables: typing.Sequence[typing.Sequence[Row]]) -> list[Row]:
    """
    Gives one record per region from the tables of a LET keyword.

    A LET region is one record, but a lone `/` that closes the keyword makes a deck of several
    records read as one table of several rows, so the rows of every table are taken in order.

    :param tables: The parsed tables of the keyword.
    :returns: The records, one for each region.
    """
    return [row for table in tables for row in table]


def read_table_source(deck_file: "DeckFile", table: str) -> list[list[Row]] | None:
    """
    Reads the table keyword `table` from the keyword the deck writes in its place.

    :param deck_file: The deck.
    :param table: `SWOF` or `SGOF`.
    :returns: The tables, one for each region, or `None` if the deck writes none of the keywords
        in `TABLE_SOURCES` for `table`.
    :raises DeckParseError: If the deck writes more than one of them, or an `SGOFLET` record has
        no connate water saturation to take from a `SWOFLET` record or a `SWOF` table.
    """
    present = [name for name in TABLE_SOURCES.get(table, ()) if deck_file.has(name)]
    if not present:
        return None
    if len(present) > 1:
        raise DeckParseError(
            f"The deck writes {' and '.join(present)}, which both stand for {table}; use one."
        )
    source = present[0]
    parsed = deck_file.get_shared(source)
    if not parsed:
        return None

    if source == "SLGOF":
        return [sgof_rows_from_slgof(rows) for rows in parsed]
    if source == "SWOFLET":
        return [
            swof_rows_from_let(record, region=region)
            for region, record in enumerate(flatten_regions(parsed), start=1)
        ]

    connate = [
        record["connate_water_saturation"]
        for record in flatten_regions(deck_file.get_shared("SWOFLET") or [])
    ] or [rows[0]["sw"] for rows in deck_file.get_shared("SWOF") or [] if rows]
    tables = []
    for region, record in enumerate(flatten_regions(parsed), start=1):
        if not connate:
            raise DeckParseError(
                "SGOFLET needs the connate water saturation of each region, from the first item "
                "of a SWOFLET record or the first water saturation of a SWOF table, and the deck "
                "writes neither."
            )
        swco = connate[min(region, len(connate)) - 1]
        tables.append(sgof_rows_from_let(record, connate_water=swco, region=region))
    return tables
