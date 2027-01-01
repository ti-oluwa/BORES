"""
What the summary files of a run share: which vectors they hold, in what units, and the
records of the specification that say so.
"""

import datetime
import logging
import typing

import attrs
import numpy as np

from bores.constants import c
from bores.errors import ValidationError
from bores.logs.utils import warn_once
from bores.outputs.keywords import (
    VectorName,
    VectorScope,
    parse_key,
    quantity_of,
)
from bores.outputs.naming import to_file_text
from bores.outputs.records import ElementType, Record
from bores.outputs.units import (
    FileQuantity,
    file_unit_system,
    get_units,
    to_file_factor,
    unit_code,
    unit_label,
)
from bores.types import (
    Boolean,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    UnitSystem,
)

__all__ = [
    "DEFAULT_START_DATE",
    "SIMULATOR_CODE",
    "SPECIFICATION_NAME_WIDTH",
    "SummaryLayout",
    "build_layout",
    "factors_for",
    "layout_records",
]

logger = logging.getLogger(__name__)


SIMULATOR_CODE: Integer = 100
"""The simulator code a file states, which readers branch on."""


DEFAULT_START_DATE = datetime.datetime(1983, 1, 1)
"""The start date of a run that has none: the default of a deck without `START`."""


TIME_KEYWORD = "TIME"
"""The first vector of every summary file, the elapsed time."""


YEARS_KEYWORD = "YEARS"
"""The second vector of every summary file, the elapsed time in years."""


SPECIFICATION_NAME_WIDTH: Integer = 8
"""The most characters of a well, group or other name that a specification file holds."""


TEXT_TYPES = (ElementType.CHARACTER, ElementType.STRING)
"""The element types of a record of strings."""


@attrs.frozen(kw_only=True, slots=True)
class SummaryLayout:
    """Which vectors a summary file holds, and how they are named: the content of an SMSPEC."""

    unit_system: UnitSystem
    """The unit system the file states: metric, field or lab."""

    dimensions: tuple[Integer, Integer, Integer]
    """The cells of the grid along `i`, `j` and `k`."""

    start_date: datetime.datetime
    """The date that elapsed time `0` stands for."""

    vectors: tuple[VectorName, ...]
    """What names each vector, `TIME` and `YEARS` first."""

    units: tuple[str, ...]
    """The unit label of each vector."""

    keys: tuple[str, ...]
    """The key of each vector in a `SummaryReport`, `TIME` and `YEARS` included."""

    columns: tuple[Integer, ...]
    """Where each vector stands among the vectors of the file it was read from."""


def build_layout(
    *,
    keys: typing.Sequence[str],
    unit_system: UnitSystem,
    dimensions: tuple[Integer, Integer, Integer],
    start_date: datetime.datetime | None,
) -> SummaryLayout:
    """
    Works out which vectors of a report a file can hold, and names them.

    A vector that BORES records but that has no keyword or unit here, or a key that does not fit
    its scope, is left out and named in one warning, since a file with a wrong unit would be worse.

    :param keys: The keys of the vectors, such as `"FOPR"` and `"WBHP:PROD"`.
    :param unit_system: The unit system of the model that the values are in.
    :param dimensions: The cells of the grid along `i`, `j` and `k`.
    :param start_date: The date elapsed time `0` stands for, `1983-01-01` if `None`.
    :returns: The layout, with `TIME` and `YEARS` before the vectors.
    """
    if start_date is None:
        logger.info(
            "The run has no start date, so the summary files start on %s.", DEFAULT_START_DATE
        )
        start_date = DEFAULT_START_DATE
    vectors = [
        VectorName(mnemonic=TIME_KEYWORD, scope=VectorScope.FIELD),
        VectorName(mnemonic=YEARS_KEYWORD, scope=VectorScope.FIELD),
    ]
    units = [unit_label(quantity=FileQuantity.TIME, unit_system=unit_system), "YEARS"]
    kept = [TIME_KEYWORD, YEARS_KEYWORD]
    left_out: list[str] = []
    for key in keys:
        try:
            vector = parse_key(key=key, dimensions=dimensions)
        except ValidationError:
            left_out.append(key)
            continue
        quantity = quantity_of(vector.mnemonic)
        if quantity is None:
            left_out.append(key)
            continue
        vectors.append(vector)
        units.append(unit_label(quantity=quantity, unit_system=unit_system))
        kept.append(key)
    if left_out:
        logger.warning(
            "The summary files leave out %d vectors with no known unit or name: %s.",
            len(left_out),
            ", ".join(left_out[:20]) + (" ..." if len(left_out) > 20 else ""),
        )
    return SummaryLayout(
        unit_system=file_unit_system(unit_system),
        dimensions=(int(dimensions[0]), int(dimensions[1]), int(dimensions[2])),
        start_date=start_date,
        vectors=tuple(vectors),
        units=tuple(units),
        keys=tuple(kept),
        columns=tuple(range(len(kept))),
    )


def start_date_record(date: datetime.datetime) -> list[int]:
    """
    Gives a date as the six numbers of a `STARTDAT` record.

    :param date: The date.
    :returns: The day, month, year, hour, minute, and the seconds in microseconds.
    """
    return [
        date.day,
        date.month,
        date.year,
        date.hour,
        date.minute,
        date.second * 1_000_000 + date.microsecond,
    ]


def layout_records(layout: SummaryLayout, *, formatted: Boolean = False) -> list[Record]:
    """
    Builds the records of a summary specification file.

    :param layout: The vectors of the file.
    :param formatted: Whether they are written as text.
    :returns: The records, in order.
    """
    whole = [to_file_text(vector.name, formatted=formatted) for vector in layout.vectors]
    names = [name[:SPECIFICATION_NAME_WIDTH] for name in whole]
    changed = [
        vector.name
        for vector, name in zip(layout.vectors, whole, strict=True)
        if name != vector.name
    ]
    if changed:
        warn_once(
            logger,
            "specification-names-changed",
            "The names %s hold characters a file cannot hold, so the specification file holds "
            "them as plain ASCII.",
            ", ".join(sorted(set(changed))[:10]),
        )
    cut = [vector.name for vector in layout.vectors if len(vector.name) > SPECIFICATION_NAME_WIDTH]
    if cut:
        logger.warning(
            "The names of %d vectors are longer than %d characters. The specification file "
            "holds them cut to that length, as other programs do, and only the column summary "
            "(ESMRY) holds them whole.",
            len(cut),
            SPECIFICATION_NAME_WIDTH,
        )
    names_record = Record(name="WGNAMES", element_type=ElementType.CHARACTER, values=names)
    nx, ny, nz = layout.dimensions
    return [
        Record(
            name="INTEHEAD",
            element_type=ElementType.INTEGER,
            values=[unit_code(layout.unit_system), SIMULATOR_CODE],
        ),
        Record(name="RESTART", element_type=ElementType.CHARACTER, values=[""] * 9),
        Record(
            name="DIMENS",
            element_type=ElementType.INTEGER,
            values=[len(layout.vectors), nx, ny, nz, 0, 0],
        ),
        Record(
            name="KEYWORDS",
            element_type=ElementType.CHARACTER,
            values=[vector.mnemonic for vector in layout.vectors],
        ),
        names_record,
        Record(
            name="NUMS",
            element_type=ElementType.INTEGER,
            values=[vector.number for vector in layout.vectors],
        ),
        Record(name="UNITS", element_type=ElementType.CHARACTER, values=list(layout.units)),
        Record(
            name="STARTDAT",
            element_type=ElementType.INTEGER,
            values=start_date_record(layout.start_date),
        ),
    ]


def factors_for(
    *, layout: SummaryLayout, model_unit_system: UnitSystem
) -> NumberArray[OneDimension]:
    """
    Gives the number to multiply each vector of a model by to get the value in the file.

    :param layout: The vectors of the file.
    :param model_unit_system: The unit system the values are in.
    :returns: One factor for each vector, `TIME` and `YEARS` included. `YEARS` is worked out from
        the time, so its factor is 1.
    """
    factors = np.ones(len(layout.vectors), dtype=np.float64)
    for position, vector in enumerate(layout.vectors):
        if position == 1:
            continue
        quantity = FileQuantity.TIME if position == 0 else quantity_of(vector.mnemonic)
        if quantity is not None:
            factors[position] = to_file_factor(quantity=quantity, unit_system=model_unit_system)
    return factors


def years_per_file_time(*, unit_system: UnitSystem) -> Number:
    """
    Gives the years in one unit of the elapsed time of a file.

    :param unit_system: The unit system of the file.
    :returns: Years per day, or per hour for a lab file.
    """
    seconds = get_units(FileQuantity.TIME).file_si[file_unit_system(unit_system)]
    return seconds / (c.SECONDS_PER_DAY * c.DAYS_PER_YEAR)
