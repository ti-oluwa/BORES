"""
The summary vectors of BORES and the keywords of the files: which quantity each holds, what scope
it has, and how a key such as `WBHP:PROD` or `BPR:7,7,4` is turned into the keyword, the name and
the number a summary specification file holds, and back.

A vector is named by its mnemonic. Its scope is the first letter: `F` for the whole field, `W` for
one well, `R` for one region, `B` for one cell, `A` for one aquifer and `G` for one group. A well
or a group is named. A region or an aquifer is numbered. A cell is numbered as
`i + nx * (j - 1) + nx * ny * (k - 1)`, with `i`, `j` and `k` counted from 1. The flow from one
region to another (`ROFR:1-2`) is numbered as `first + 32768 * (second + 10)`.
"""

import enum
import re

import attrs

from bores.errors import ValidationError
from bores.outputs.units import FileQuantity
from bores.types import Integer

__all__ = [
    "NO_NAME",
    "NO_NUMBER",
    "VECTOR_QUANTITIES",
    "VectorName",
    "VectorScope",
    "build_key",
    "parse_key",
    "quantity_of",
]

NO_NAME = ":+:+:+:+"
"""What a file holds as the well name of a vector that belongs to no well."""

NO_NUMBER: Integer = 0
"""What a file holds as the number of a vector that has none."""

PAIR_QUALIFIER = re.compile(r"^(\d+)-(\d+)$")
"""The qualifier of a vector of the flow between two regions: the two region numbers."""

REGION_FLOW_MNEMONICS = frozenset({
    "ROFR",
    "ROFT",
    "ROFTL",
    "ROFTG",
    "RGFR",
    "RGFT",
    "RGFTL",
    "RGFTG",
    "RWFR",
    "RWFT",
})
"""The vectors of the flow from one region to another. A file numbers the pair of regions."""

PAIR_SHIFT = 32768
"""What the second region of a pair, counted from ten above its number, is multiplied by in the
number a file holds for the pair."""

PAIR_OFFSET = 10
"""What is added to the number of the second region of a pair before it is multiplied."""

CELL_QUALIFIER = re.compile(r"^(\d+),(\d+),(\d+)$")
"""The qualifier of a vector of one cell: the three indices counted from 1."""


class VectorScope(enum.Enum):
    """What a summary vector is about, given by the first letter of its mnemonic."""

    FIELD = "F"
    """The whole field."""

    GROUP = "G"
    """A group of wells, named."""

    WELL = "W"
    """One well, named."""

    REGION = "R"
    """One region, numbered."""

    BLOCK = "B"
    """One cell, numbered from its indices."""

    AQUIFER = "A"
    """One aquifer, numbered."""


def group_quantities(
    *, quantity: FileQuantity, mnemonics: tuple[str, ...]
) -> dict[str, FileQuantity]:
    """
    Gives the same kind of quantity to several vectors.

    :param quantity: The kind of quantity.
    :param mnemonics: The vectors that hold it.
    :returns: The kind of quantity by mnemonic.
    """
    return dict.fromkeys(mnemonics, quantity)


VECTOR_QUANTITIES: dict[str, FileQuantity] = {
    **group_quantities(
        quantity=FileQuantity.LIQUID_RATE,
        mnemonics=(
            "FOPR",
            "FWPR",
            "FLPR",
            "FOIR",
            "FWIR",
            "WOPR",
            "WWPR",
            "WLPR",
            "WOIR",
            "WWIR",
            "ROFR",
            "RWFR",
        ),
    ),
    **group_quantities(
        quantity=FileQuantity.GAS_RATE, mnemonics=("FGPR", "FGIR", "WGPR", "WGIR", "RGFR")
    ),
    **group_quantities(
        quantity=FileQuantity.LIQUID_VOLUME,
        mnemonics=(
            "FOPT",
            "FWPT",
            "FOIT",
            "FWIT",
            "WOPT",
            "WWPT",
            "WOIT",
            "WWIT",
            "ROFT",
            "ROFTL",
            "ROFTG",
            "RWFT",
        ),
    ),
    **group_quantities(
        quantity=FileQuantity.IN_PLACE_LIQUID_VOLUME,
        mnemonics=(
            "FOIP",
            "FOIPL",
            "FOIPG",
            "FWIP",
            "FWIPL",
            "FWIPG",
            "ROIP",
            "ROIPL",
            "ROIPG",
            "RWIP",
            "RWIPL",
            "RWIPG",
        ),
    ),
    **group_quantities(
        quantity=FileQuantity.GAS_VOLUME,
        mnemonics=(
            "FGPT",
            "FGIT",
            "WGPT",
            "WGIT",
            "FGIP",
            "FGIPL",
            "FGIPG",
            "RGIP",
            "RGIPL",
            "RGIPG",
            "RGFT",
            "RGFTL",
            "RGFTG",
        ),
    ),
    # The influx of an analytic aquifer is a volume at reservoir conditions (`AAQT`, `AAQR`),
    # and that of a numerical aquifer a stock-tank volume of water, which a `FIELD` model holds
    # in cubic feet (`ANQT`, `ANQR`)
    **group_quantities(
        quantity=FileQuantity.RESERVOIR_VOLUME, mnemonics=("FPORV", "RPORV", "BPORV", "AAQT")
    ),
    **group_quantities(quantity=FileQuantity.IN_PLACE_LIQUID_VOLUME, mnemonics=("ANQT",)),
    **group_quantities(quantity=FileQuantity.RESERVOIR_RATE, mnemonics=("AAQR",)),
    **group_quantities(quantity=FileQuantity.IN_PLACE_LIQUID_RATE, mnemonics=("ANQR",)),
    **group_quantities(
        quantity=FileQuantity.PRESSURE,
        mnemonics=(
            "WBHP",
            "WTHP",
            "FPR",
            "FPRH",
            "FPRP",
            "RPR",
            "RPRH",
            "RPRP",
            "BPR",
            "BPRESSUR",
            "AAQP",
            "ANQP",
        ),
    ),
    **group_quantities(quantity=FileQuantity.GAS_OIL_RATIO, mnemonics=("FGOR", "WGOR")),
    **group_quantities(
        quantity=FileQuantity.FRACTION,
        mnemonics=(
            "FWCT",
            "WWCT",
            "BGSAT",
            "BOSAT",
            "BWSAT",
            "BSGAS",
            "BSOIL",
            "BSWAT",
            "BOKR",
            "BWKR",
            "BGKR",
        ),
    ),
    **group_quantities(quantity=FileQuantity.SOLUTION_GAS_OIL_RATIO, mnemonics=("BRS",)),
    **group_quantities(quantity=FileQuantity.OIL_GAS_RATIO, mnemonics=("BRV",)),
}
"""The kind of quantity of every summary vector that BORES records, by its mnemonic."""


@attrs.frozen(kw_only=True, slots=True)
class VectorName:
    """What a summary specification file holds to name one vector."""

    mnemonic: str
    """The keyword, such as `"WBHP"`."""

    scope: VectorScope
    """What the vector is about."""

    name: str = NO_NAME
    """The well or group, `NO_NAME` for a vector of no well."""

    number: Integer = NO_NUMBER
    """The region, aquifer or cell number, `NO_NUMBER` for none."""


def quantity_of(mnemonic: str) -> FileQuantity | None:
    """
    Gives the kind of quantity of a summary vector.

    :param mnemonic: The keyword, such as `"FOPR"`.
    :returns: The kind of quantity, `None` if BORES does not know the vector.
    """
    return VECTOR_QUANTITIES.get(mnemonic)


def parse_key(*, key: str, dimensions: tuple[Integer, Integer, Integer]) -> VectorName:
    """
    Turns the key of a vector of a `SummaryReport` into what a file holds to name it.

    :param key: The key, `MNEMONIC` or `MNEMONIC:QUALIFIER`, such as `"WBHP:PROD"`, `"ROIP:2"`,
        `"ROFR:1-2"` (the flow from region 1 to region 2) or `"BPR:7,7,4"`.
    :param dimensions: The cells of the grid along `i`, `j` and `k`, which number a cell.
    :returns: The keyword, the scope, the name and the number.
    :raises ValidationError: If the scope has no meaning for the key, the qualifier is missing or
        does not fit the scope, or a cell is outside the grid.
    """
    mnemonic, separator, qualifier = key.partition(":")
    if not mnemonic or len(mnemonic) > 8 or not mnemonic.isascii():
        raise ValidationError(f"{key!r} does not start with a keyword of up to 8 characters.")

    try:
        scope = VectorScope(mnemonic[0])
    except ValueError:
        raise ValidationError(f"{key!r}: no scope has the letter {mnemonic[0]!r}.") from None

    if scope is VectorScope.FIELD:
        if separator:
            raise ValidationError(f"{key!r} is a vector of the field and takes no qualifier.")
        return VectorName(mnemonic=mnemonic, scope=scope)

    if not qualifier:
        raise ValidationError(f"{key!r} needs a qualifier after its colon.")

    if scope in (VectorScope.WELL, VectorScope.GROUP):
        return VectorName(mnemonic=mnemonic, scope=scope, name=qualifier)
    if mnemonic in REGION_FLOW_MNEMONICS:
        pair = PAIR_QUALIFIER.match(qualifier)
        if pair is None or int(pair.group(1)) < 1 or int(pair.group(2)) < 1:
            raise ValidationError(
                f"{key!r} needs `from-to` region numbers from 1 as its qualifier."
            )
        first, second = int(pair.group(1)), int(pair.group(2))
        return VectorName(
            mnemonic=mnemonic,
            scope=scope,
            number=first + PAIR_SHIFT * (second + PAIR_OFFSET),
        )
    if scope in (VectorScope.REGION, VectorScope.AQUIFER):
        if not qualifier.isdigit() or int(qualifier) < 1:
            raise ValidationError(f"{key!r} needs a number from 1 as its qualifier.")
        return VectorName(mnemonic=mnemonic, scope=scope, number=int(qualifier))

    cell = CELL_QUALIFIER.match(qualifier)
    if cell is None:
        raise ValidationError(f"{key!r} needs `i,j,k` as its qualifier.")

    i, j, k = (int(part) for part in cell.groups())
    nx, ny, nz = (int(size) for size in dimensions)
    if not (1 <= i <= nx and 1 <= j <= ny and 1 <= k <= nz):
        raise ValidationError(f"{key!r} is outside the {nx} x {ny} x {nz} grid.")
    return VectorName(mnemonic=mnemonic, scope=scope, number=i + nx * (j - 1) + nx * ny * (k - 1))


def build_key(*, vector: VectorName, dimensions: tuple[Integer, Integer, Integer]) -> str:
    """
    Turns what a file holds to name a vector into the key of a `SummaryReport`.

    :param vector: The keyword, scope, name and number.
    :param dimensions: The cells of the grid along `i`, `j` and `k`, which locate a cell.
    :returns: The key, such as `"WBHP:PROD"` or `"BPR:7,7,4"`.
    """
    scope = vector.scope
    if scope is VectorScope.FIELD:
        return vector.mnemonic
    if scope in (VectorScope.WELL, VectorScope.GROUP):
        return f"{vector.mnemonic}:{vector.name}"

    if scope is VectorScope.BLOCK:
        nx, ny, _ = (int(size) for size in dimensions)
        k, rest = divmod(int(vector.number) - 1, nx * ny)
        j, i = divmod(rest, nx)
        return f"{vector.mnemonic}:{i + 1},{j + 1},{k + 1}"

    if vector.mnemonic in REGION_FLOW_MNEMONICS:
        second, first = divmod(int(vector.number), PAIR_SHIFT)
        return f"{vector.mnemonic}:{first}-{second - PAIR_OFFSET}"
    return f"{vector.mnemonic}:{int(vector.number)}"
