"""Loading the reservoir summary vectors a deck requests."""

import typing

import numpy as np

from bores.deck.core import DeckParseError
from bores.deck.file import DeckFile
from bores.reservoir import summary as rs
from bores.schedule.base import Schedule
from bores.schedule.summary import Summary, build_summary_schedule
from bores.types import Integer, Number, UnitSystem

if typing.TYPE_CHECKING:
    from bores.blackoil.compile import CompiledBlackOilModel

__all__ = [
    "ANALYTIC_AQUIFER_SUMMARY_VECTORS",
    "AQUIFER_SUMMARY_VECTORS",
    "BLOCK_SUMMARY_VECTORS",
    "FIELD_SUMMARY_VECTORS",
    "REGION_FLOW_SUMMARY_VECTORS",
    "REGION_SUMMARY_VECTORS",
    "get_fluid_in_place_regions",
    "load_summary_quantities",
    "load_summary_schedule",
]

FIELD_SUMMARY_VECTORS: dict[str, type[rs.FieldVector]] = {
    "FPR": rs.FieldAveragePressure,
    "FPRH": rs.FieldHydrocarbonAveragePressure,
    "FPRP": rs.FieldPoreVolumeAveragePressure,
    "FPORV": rs.FieldPoreVolume,
    "FOIP": rs.FieldOilInPlace,
    "FOIPL": rs.FieldOilInPlaceInOil,
    "FOIPG": rs.FieldOilInPlaceInGas,
    "FGIP": rs.FieldGasInPlace,
    "FGIPL": rs.FieldGasInPlaceDissolved,
    "FGIPG": rs.FieldGasInPlaceFree,
    "FWIP": rs.FieldWaterInPlace,
    "FWIPL": rs.FieldWaterInPlaceInWater,
    "FWIPG": rs.FieldWaterInPlaceInGas,
}
"""Deck mnemonic to the `bores.reservoir.summary` class it requests. Field-wide, no object list."""

REGION_SUMMARY_VECTORS: dict[str, type[rs.RegionVector]] = {
    "RPR": rs.RegionAveragePressure,
    "RPRH": rs.RegionHydrocarbonAveragePressure,
    "RPRP": rs.RegionPoreVolumeAveragePressure,
    "RPORV": rs.RegionPoreVolume,
    "ROIP": rs.RegionOilInPlace,
    "ROIPL": rs.RegionOilInPlaceInOil,
    "ROIPG": rs.RegionOilInPlaceInGas,
    "RGIP": rs.RegionGasInPlace,
    "RGIPL": rs.RegionGasInPlaceDissolved,
    "RGIPG": rs.RegionGasInPlaceFree,
    "RWIP": rs.RegionWaterInPlace,
    "RWIPL": rs.RegionWaterInPlaceInWater,
    "RWIPG": rs.RegionWaterInPlaceInGas,
}
"""Deck mnemonic to the `bores.reservoir.summary` class it requests. One instance per `FIPNUM` region."""

REGION_FLOW_SUMMARY_VECTORS: dict[str, type[rs.RegionFlowVector]] = {
    "ROFR": rs.RegionOilFlowRate,
    "ROFT": rs.RegionOilFlowTotal,
    "ROFTL": rs.RegionOilFlowTotalInOil,
    "ROFTG": rs.RegionOilFlowTotalInGas,
    "RGFR": rs.RegionGasFlowRate,
    "RGFT": rs.RegionGasFlowTotal,
    "RGFTL": rs.RegionGasFlowTotalDissolved,
    "RGFTG": rs.RegionGasFlowTotalFree,
    "RWFR": rs.RegionWaterFlowRate,
    "RWFT": rs.RegionWaterFlowTotal,
}
"""Deck mnemonic to the `bores.reservoir.summary` class it requests. One instance per listed pair of `FIPNUM` regions."""

AQUIFER_SUMMARY_VECTORS: dict[str, type[rs.AquiferVector]] = {
    "ANQT": rs.AquiferWaterInflux,
    "ANQR": rs.AquiferWaterRate,
    "ANQP": rs.AquiferAveragePressure,
}
"""Deck mnemonic to the `bores.reservoir.summary` class it requests. One instance per `AQUNUM` aquifer."""

ANALYTIC_AQUIFER_SUMMARY_VECTORS: dict[str, type[rs.AnalyticAquiferVector]] = {
    "AAQT": rs.AnalyticAquiferWaterInflux,
    "AAQR": rs.AnalyticAquiferWaterRate,
    "AAQP": rs.AnalyticAquiferPressure,
}
"""Deck mnemonic to the `bores.reservoir.summary` class it requests. One instance per `AQUCT` or `AQUFETP` aquifer."""

BLOCK_SUMMARY_VECTORS: dict[str, type[rs.BlockVector]] = {
    "BPORV": rs.BlockPoreVolume,
    "BPR": rs.BlockPressure,
    "BPRESSUR": rs.BlockPressureBPRESSUR,
    "BGSAT": rs.BlockGasSaturation,
    "BSGAS": rs.BlockGasSaturationBSGAS,
    "BOSAT": rs.BlockOilSaturation,
    "BSOIL": rs.BlockOilSaturationBSOIL,
    "BWSAT": rs.BlockWaterSaturation,
    "BSWAT": rs.BlockWaterSaturationBSWAT,
    "BRS": rs.BlockGasOilRatio,
    "BRV": rs.BlockVaporizedOilGasRatio,
    "BOKR": rs.BlockOilRelativePermeability,
    "BWKR": rs.BlockWaterRelativePermeability,
    "BGKR": rs.BlockGasRelativePermeability,
}
"""
Deck mnemonic to the `bores.reservoir.summary` class it requests. One instance per listed cell.
A vector with two names (`BPR` and `BPRESSUR`) has a class for each, so it is written under the name asked for.
"""


def get_fluid_in_place_regions(deck_file: DeckFile) -> list[int]:
    """
    Returns every fluid-in-place region number a deck defines.

    :param deck_file: The deck to read `FIPNUM` from.
    :returns: The distinct positive `FIPNUM` values in ascending order, or `[1]` if the deck has
        none. Cells numbered 0 belong to no region.
    """
    fip_numbers = deck_file.get("FIPNUM")
    if fip_numbers is None:
        return [1]
    return sorted(int(region) for region in np.unique(np.asarray(fip_numbers)) if region > 0)


def load_summary_quantities(
    deck_file: DeckFile, *, aquifer_water: typing.Mapping[Integer, Number] | None = None
) -> list[Summary]:
    """
    Loads every reservoir summary vector the deck's `SUMMARY` section requests.

    - Field vectors (`FOIP`, `FPR`, ...) take no object list and request one vector for the field.
    - Region vectors (`ROIP`, `RPR`, ...) request one vector per listed fluid-in-place region. With
      no region list they request every `FIPNUM` region in the deck, or region 1 if the deck has
      none.
    - Region flow vectors (`ROFR`, `RGFT`, ...) request one vector per listed pair of `FIPNUM`
      regions. A pair listed twice is recorded once.
    - Numerical aquifer vectors (`ANQT`, `ANQR`, `ANQP`) request one vector per listed aquifer, or
      per `AQUNUM` aquifer with no list.
    - Block vectors (`BPR`, `BPORV`, `BGSAT`, `BOSAT`, `BWSAT`, `BRS`, `BRV`, `BOKR`, `BWKR`, `BGKR` and
      their alternative spellings `BPRESSUR`, `BSGAS`, `BSOIL`, `BSWAT`) request one vector per
      listed cell. A cell listed more than once for the same vector is recorded once.

    :param deck_file: The deck to read the `SUMMARY` section from.
    :param aquifer_water: The water each numerical aquifer holds at the start, by aquifer number,
        which its influx is measured from. Without it an aquifer's influx is measured from the
        first time it is read.
    :returns: The requested vectors, in the order field, region, aquifer, block. Empty if the deck
        requests none.
    :raises DeckParseError: If a block vector lists a cell outside the deck's grid, or the deck
        has no grid dimensions to place it in.
    """
    quantities: list[Summary] = []
    for mnemonic, field_summary_cls in FIELD_SUMMARY_VECTORS.items():
        if deck_file.has(mnemonic):
            quantities.append(field_summary_cls())

    for mnemonic, region_summary_cls in REGION_SUMMARY_VECTORS.items():
        requested = deck_file.get(mnemonic)
        if requested is None:
            continue
        regions = [int(region) for region in requested] or get_fluid_in_place_regions(deck_file)
        quantities.extend(region_summary_cls(region=region) for region in regions)

    flow_keys: set[str] = set()
    for mnemonic, flow_summary_cls in REGION_FLOW_SUMMARY_VECTORS.items():
        pairs = deck_file.get(mnemonic)
        if pairs is None:
            continue
        for pair in pairs:
            first, second = int(pair["first"]), int(pair["second"])
            if first < 1 or second < 1:
                raise DeckParseError(
                    f"{mnemonic}: the regions of a pair are numbered from 1, but got {first} "
                    f"and {second}."
                )
            flow = flow_summary_cls(first=first, second=second)
            if flow.key not in flow_keys:
                flow_keys.add(flow.key)
                quantities.append(flow)

    for mnemonic, analytic_summary_cls in ANALYTIC_AQUIFER_SUMMARY_VECTORS.items():
        requested = deck_file.get(mnemonic)
        if requested is None:
            continue
        analytic = [int(aquifer) for aquifer in requested] or sorted({
            int(record["aquifer_id"])
            for keyword in ("AQUCT", "AQUFETP")
            for record in deck_file.get(keyword) or ()
        })
        quantities.extend(analytic_summary_cls(aquifer=aquifer) for aquifer in analytic)

    for mnemonic, aquifer_summary_cls in AQUIFER_SUMMARY_VECTORS.items():
        requested = deck_file.get(mnemonic)
        if requested is None:
            continue
        aquifers = [int(aquifer) for aquifer in requested] or sorted({
            int(record["aquifer_id"]) for record in deck_file.get("AQUNUM") or ()
        })
        quantities.extend(
            aquifer_summary_cls(
                aquifer=aquifer,
                initial_water_volume=(aquifer_water or {}).get(aquifer),
            )
            for aquifer in aquifers
        )

    dimensions = deck_file.dimensions
    block_keys: set[str] = set()
    for mnemonic, block_summary_cls in BLOCK_SUMMARY_VECTORS.items():
        requested = deck_file.get(mnemonic)
        if requested is None:
            continue
        if dimensions is None:
            raise DeckParseError(
                f"{mnemonic}: cannot place block vectors without grid dimensions "
                "(`SPECGRID`/`DIMENS` not found)."
            )

        for cell in requested:
            i, j, k = cell["i"], cell["j"], cell["k"]
            if not (
                1 <= i <= dimensions.nx and 1 <= j <= dimensions.ny and 1 <= k <= dimensions.nz
            ):
                raise DeckParseError(
                    f"{mnemonic}: cell ({i}, {j}, {k}) is outside the {dimensions.nx} x "
                    f"{dimensions.ny} x {dimensions.nz} grid."
                )

            quantity = block_summary_cls(i=i - 1, j=j - 1, k=k - 1)
            # A cell listed twice, or under two names for the same vector, is recorded once.
            if quantity.key in block_keys:
                continue
            block_keys.add(quantity.key)
            quantities.append(quantity)
    return quantities


def load_summary_schedule(
    deck_file: DeckFile,
    *,
    compiled_at: Number = 0.0,
    unit_system: UnitSystem | None = None,
) -> Schedule["CompiledBlackOilModel"]:
    """
    Loads a schedule that records only the reservoir summary vectors the deck requests.

    :param deck_file: The deck to read the `SUMMARY` section from.
    :param compiled_at: The point on the schedule clock the model was compiled at, in the deck's
        time unit. Only report times strictly after this are recorded.
    :param unit_system: The unit system the schedule's times are expressed in. Defaults to the
        deck's own.
    :returns: A `Schedule` with one item per qualifying report time. Empty if the deck requests
        none of these vectors.
    """
    return build_summary_schedule(
        load_summary_quantities(deck_file),
        deck_file=deck_file,
        compiled_at=compiled_at,
        unit_system=unit_system,
    )
