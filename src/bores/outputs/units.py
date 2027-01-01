"""
The units of the values in a result file, and how to get there from the units of a model.

A result file states its unit system (metric, field or lab) and labels each vector with its unit.
The labels are part of the file, and BORES does not count the way the files do. In `FIELD` the
surface oil and water rates and volumes of a well are held in stock-tank barrels, the gas in
standard cubic feet, and the volumes of the reservoir (fluids in place, pore volumes) in cubic
feet. A file holds stock-tank barrels (`STB`), thousands of standard cubic feet (`MSCF`) and
reservoir barrels (`RB`), as other programs expect to find them. A plain copy of a value would
be wrong by 1000 or by 5.6146, and it would look plausible, so every quantity is converted through
its SI value here, and nowhere else.

A model in `UnitSystem.SI` has no code in the files, so its files are written in `METRIC`.

Every factor comes from the constants in force (`bores.constants.c`) at the moment a file is
written or read, so a user's own conversion factors are respected. The file side carries the
conventional labels, and reading converts back to the units BORES holds, with the same
constants. A file read under the constants it was written under gives back the values written.
Nothing is read when this module is imported.
"""

import enum
import typing

import attrs

from bores.constants import c
from bores.errors import ValidationError
from bores.types import Integer, Number, UnitSystem

__all__ = [
    "FILE_UNIT_SYSTEMS",
    "FileQuantity",
    "file_unit_system",
    "from_file_factor",
    "get_units",
    "infer_unit_system",
    "to_file_factor",
    "unit_code",
    "unit_label",
    "unit_system_of_code",
]

FILE_UNIT_SYSTEMS: tuple[UnitSystem, ...] = (UnitSystem.METRIC, UnitSystem.FIELD, UnitSystem.LAB)
"""The unit systems a file can state, in the order of their codes 1, 2 and 3."""


class FileQuantity(enum.Enum):
    """The kind of quantity a summary vector holds, which decides its unit label and conversion."""

    TIME = "TIME"
    """Elapsed time."""

    PRESSURE = "PRESSURE"
    """A pressure."""

    LIQUID_VOLUME = "LIQUID_VOLUME"
    """A volume of oil or water produced or injected, at surface conditions."""

    IN_PLACE_LIQUID_VOLUME = "IN_PLACE_LIQUID_VOLUME"
    """A volume of oil or water in place, as a stock-tank volume held in cubic feet in `FIELD`."""

    IN_PLACE_LIQUID_RATE = "IN_PLACE_LIQUID_RATE"
    """A rate of oil or water as a stock-tank volume held in cubic feet a day in `FIELD`."""

    GAS_VOLUME = "GAS_VOLUME"
    """A volume of gas at surface conditions."""

    RESERVOIR_VOLUME = "RESERVOIR_VOLUME"
    """A volume at reservoir conditions, such as a pore volume. Held in cubic feet in `FIELD`."""

    LIQUID_RATE = "LIQUID_RATE"
    """A rate of oil or water at surface conditions."""

    GAS_RATE = "GAS_RATE"
    """A rate of gas at surface conditions."""

    RESERVOIR_RATE = "RESERVOIR_RATE"
    """A rate at reservoir conditions."""

    GAS_OIL_RATIO = "GAS_OIL_RATIO"
    """A gas rate over an oil rate."""

    SOLUTION_GAS_OIL_RATIO = "SOLUTION_GAS_OIL_RATIO"
    """Gas dissolved in oil, per stock-tank volume of oil."""

    OIL_GAS_RATIO = "OIL_GAS_RATIO"
    """Oil vaporized in gas, per standard volume of gas."""

    FRACTION = "FRACTION"
    """A number with no unit: a saturation, a water cut, a relative permeability."""

    PERMEABILITY = "PERMEABILITY"
    """A permeability, in millidarcies in every file system. A model in `SI` holds square metres."""

    TRANSMISSIBILITY = "TRANSMISSIBILITY"
    """A flow transmissibility: a reservoir rate times a viscosity over a pressure, such as
    `RB/DAY` times `CP` over `PSI` in `FIELD`."""


@attrs.frozen(kw_only=True, slots=True)
class QuantityUnits:
    """The unit of one kind of quantity in every system, as a size in SI units."""

    labels: dict[UnitSystem, str]
    """The label a file of each file unit system gives it."""

    file_si: dict[UnitSystem, Number]
    """How many SI units the unit of a file of each file unit system is."""

    model_si: dict[UnitSystem, Number]
    """How many SI units the unit a model of each unit system holds the quantity in is."""


def uniform(*, metric: Number, field: Number, lab: Number) -> dict[UnitSystem, Number]:
    """
    Builds the sizes of a unit in the three file unit systems.

    :param metric: SI units in the unit of a metric file.
    :param field: SI units in the unit of a field file.
    :param lab: SI units in the unit of a lab file.
    :returns: The sizes by unit system.
    """
    return {UnitSystem.METRIC: metric, UnitSystem.FIELD: field, UnitSystem.LAB: lab}


def model_sizes(*, field: Number, metric: Number, lab: Number) -> dict[UnitSystem, Number]:
    """
    Builds the sizes of the unit a model holds a quantity in, in the four unit systems.

    :param field: SI units in the unit of a `FIELD` model.
    :param metric: SI units in the unit of a `METRIC` model.
    :param lab: SI units in the unit of a `LAB` model.
    :returns: The sizes by unit system, with `SI` as 1.
    """
    return {
        UnitSystem.FIELD: field,
        UnitSystem.METRIC: metric,
        UnitSystem.LAB: lab,
        UnitSystem.SI: 1.0,
    }


def per(
    *, top: dict[UnitSystem, Number], bottom: dict[UnitSystem, Number]
) -> dict[UnitSystem, Number]:
    """
    Divides the size of one unit by another for every unit system.

    :param top: The sizes of the unit on top.
    :param bottom: The sizes of the unit below.
    :returns: The sizes of the quotient.
    """
    return {system: top[system] / bottom[system] for system in top}


def labelled(**labels: str) -> dict[UnitSystem, str]:
    """
    Builds the labels of a quantity in the three file unit systems.

    :param labels: The label of each, as `metric=`, `field=` and `lab=`.
    :returns: The labels by unit system.
    """
    return {
        UnitSystem.METRIC: labels["metric"],
        UnitSystem.FIELD: labels["field"],
        UnitSystem.LAB: labels["lab"],
    }


def build_units(quantity: FileQuantity) -> QuantityUnits:
    """
    Builds the unit of one kind of quantity from the constants in force. Only the sizes the
    quantity needs are worked out, as it is asked for at every record that is written.

    :param quantity: The kind of quantity.
    :returns: Its unit in every system.
    :raises ValidationError: If the quantity is not one of `FileQuantity`.
    """
    day = c.SECONDS_PER_DAY
    hour = c.SECONDS_PER_HOUR
    if quantity is FileQuantity.TIME:
        return QuantityUnits(
            labels=labelled(metric="DAYS", field="DAYS", lab="HOURS"),
            file_si=uniform(metric=day, field=day, lab=hour),
            model_si=model_sizes(field=day, metric=day, lab=hour),
        )
    if quantity is FileQuantity.PRESSURE:
        psi = c.PSI_TO_PASCAL
        bar = 1.0 / c.PASCAL_TO_BAR
        atmosphere = c.ATM_TO_PASCAL
        return QuantityUnits(
            labels=labelled(metric="BARSA", field="PSIA", lab="ATMA"),
            file_si=uniform(metric=bar, field=psi, lab=atmosphere),
            model_si=model_sizes(field=psi, metric=bar, lab=atmosphere),
        )
    if quantity is FileQuantity.FRACTION:
        return QuantityUnits(
            labels=labelled(metric="", field="", lab=""),
            file_si=uniform(metric=1.0, field=1.0, lab=1.0),
            model_si=model_sizes(field=1.0, metric=1.0, lab=1.0),
        )
    if quantity is FileQuantity.PERMEABILITY:
        millidarcy = c.MILLIDARCY_TO_SQUARE_METER
        return QuantityUnits(
            labels=labelled(metric="MD", field="MD", lab="MD"),
            file_si=uniform(metric=millidarcy, field=millidarcy, lab=millidarcy),
            model_si=model_sizes(field=millidarcy, metric=millidarcy, lab=millidarcy),
        )

    barrel = c.BARRELS_TO_CUBIC_METER
    cubic_foot = c.FEET_TO_METERS**3
    cubic_centimetre = c.CUBIC_CENTIMETERS_TO_CUBIC_METERS
    model_time = model_sizes(field=day, metric=day, lab=hour)
    file_time = uniform(metric=day, field=day, lab=hour)
    # Surface oil and water of a well, then the volumes held in cubic feet in `FIELD`
    model_liquid_volume = model_sizes(field=barrel, metric=1.0, lab=cubic_centimetre)
    model_cubic_volume = model_sizes(field=cubic_foot, metric=1.0, lab=cubic_centimetre)
    file_liquid_volume = uniform(metric=1.0, field=barrel, lab=cubic_centimetre)
    file_gas_volume = uniform(metric=1.0, field=1000.0 * cubic_foot, lab=cubic_centimetre)

    if quantity is FileQuantity.LIQUID_VOLUME:
        return QuantityUnits(
            labels=labelled(metric="SM3", field="STB", lab="SCC"),
            file_si=file_liquid_volume,
            model_si=model_liquid_volume,
        )
    if quantity is FileQuantity.IN_PLACE_LIQUID_VOLUME:
        return QuantityUnits(
            labels=labelled(metric="SM3", field="STB", lab="SCC"),
            file_si=file_liquid_volume,
            model_si=model_cubic_volume,
        )
    if quantity is FileQuantity.IN_PLACE_LIQUID_RATE:
        return QuantityUnits(
            labels=labelled(metric="SM3/DAY", field="STB/DAY", lab="SCC/HR"),
            file_si=per(top=file_liquid_volume, bottom=file_time),
            model_si=per(top=model_cubic_volume, bottom=model_time),
        )
    if quantity is FileQuantity.GAS_VOLUME:
        return QuantityUnits(
            labels=labelled(metric="SM3", field="MSCF", lab="SCC"),
            file_si=file_gas_volume,
            model_si=model_cubic_volume,
        )
    if quantity is FileQuantity.RESERVOIR_VOLUME:
        return QuantityUnits(
            labels=labelled(metric="RM3", field="RB", lab="RCC"),
            file_si=file_liquid_volume,
            model_si=model_cubic_volume,
        )
    if quantity is FileQuantity.LIQUID_RATE:
        return QuantityUnits(
            labels=labelled(metric="SM3/DAY", field="STB/DAY", lab="SCC/HR"),
            file_si=per(top=file_liquid_volume, bottom=file_time),
            model_si=per(top=model_liquid_volume, bottom=model_time),
        )
    if quantity is FileQuantity.GAS_RATE:
        return QuantityUnits(
            labels=labelled(metric="SM3/DAY", field="MSCF/DAY", lab="SCC/HR"),
            file_si=per(top=file_gas_volume, bottom=file_time),
            model_si=per(top=model_cubic_volume, bottom=model_time),
        )
    if quantity is FileQuantity.RESERVOIR_RATE:
        return QuantityUnits(
            labels=labelled(metric="RM3/DAY", field="RB/DAY", lab="RCC/HR"),
            file_si=per(top=file_liquid_volume, bottom=file_time),
            model_si=per(top=model_cubic_volume, bottom=model_time),
        )
    if quantity is FileQuantity.GAS_OIL_RATIO:
        # A gas rate over an oil rate, both from the model's rates: standard cubic feet over
        # stock-tank barrels in `FIELD`
        return QuantityUnits(
            labels=labelled(metric="SM3/SM3", field="MSCF/STB", lab="SCC/SCC"),
            file_si=per(top=file_gas_volume, bottom=file_liquid_volume),
            model_si=per(top=model_cubic_volume, bottom=model_liquid_volume),
        )
    if quantity is FileQuantity.SOLUTION_GAS_OIL_RATIO:
        # Rs, which a `FIELD` model holds in standard cubic feet per stock-tank barrel
        return QuantityUnits(
            labels=labelled(metric="SM3/SM3", field="MSCF/STB", lab="SCC/SCC"),
            file_si=per(top=file_gas_volume, bottom=file_liquid_volume),
            model_si=model_sizes(field=cubic_foot / barrel, metric=1.0, lab=1.0),
        )
    if quantity is FileQuantity.OIL_GAS_RATIO:
        # Rv, which a `FIELD` model holds in stock-tank barrels per standard cubic foot
        return QuantityUnits(
            labels=labelled(metric="SM3/SM3", field="STB/MSCF", lab="SCC/SCC"),
            file_si=per(top=file_liquid_volume, bottom=file_gas_volume),
            model_si=model_sizes(field=barrel / cubic_foot, metric=1.0, lab=1.0),
        )
    if quantity is FileQuantity.TRANSMISSIBILITY:
        centipoise = c.CENTIPOISE_TO_PASCAL_SECONDS
        psi = c.PSI_TO_PASCAL
        bar = 1.0 / c.PASCAL_TO_BAR
        atmosphere = c.ATM_TO_PASCAL
        # A reservoir rate times a viscosity over a pressure, as an SI size (cubic metres)
        return QuantityUnits(
            labels=labelled(metric="CP.RM3/DAY/BARS", field="CP.RB/DAY/PSI", lab="CP.RCC/HR/ATM"),
            file_si={
                system: file_liquid_volume[system] * centipoise / file_time[system] / pressure
                for system, pressure in uniform(metric=bar, field=psi, lab=atmosphere).items()
            },
            model_si={
                UnitSystem.FIELD: cubic_foot * centipoise / day / psi,
                UnitSystem.METRIC: centipoise / day / bar,
                UnitSystem.LAB: cubic_centimetre * centipoise / hour / atmosphere,
                UnitSystem.SI: 1.0,
            },
        )
    raise ValidationError(f"{quantity} is not a quantity of a result file.")


def get_units(quantity: FileQuantity) -> QuantityUnits:
    """
    Gives the unit of one kind of quantity, from the constants in force now.

    :param quantity: The kind of quantity.
    :returns: Its unit in every system.
    """
    return build_units(quantity)


UNIT_CODES: dict[UnitSystem, int] = {
    UnitSystem.METRIC: 1,
    UnitSystem.FIELD: 2,
    UnitSystem.LAB: 3,
}
"""The code a file gives each unit system in its header."""


def file_unit_system(unit_system: UnitSystem) -> UnitSystem:
    """
    Gives the unit system a file of a model is written in.

    :param unit_system: The unit system of the model.
    :returns: The same, or `METRIC` for `SI`, which has no code in a file.
    """
    return UnitSystem.METRIC if unit_system is UnitSystem.SI else unit_system


def unit_code(unit_system: UnitSystem) -> Integer:
    """
    Gives the code a file states for a unit system.

    :param unit_system: The unit system of the model.
    :returns: 1 for metric, 2 for field, 3 for lab. `SI` is written as metric.
    """
    return UNIT_CODES[file_unit_system(unit_system)]


def unit_system_of_code(code: Integer) -> UnitSystem:
    """
    Gives the unit system a code of a file stands for.

    :param code: The code in the header of the file.
    :returns: The unit system.
    :raises ValidationError: If the code is not 1, 2 or 3.
    """
    for system, known in UNIT_CODES.items():
        if known == int(code):
            return system
    raise ValidationError(f"{code} is not the code of a unit system. The codes are 1, 2 and 3.")


def unit_label(*, quantity: FileQuantity, unit_system: UnitSystem) -> str:
    """
    Gives the label a file puts on a quantity.

    :param quantity: The kind of quantity.
    :param unit_system: The unit system of the model.
    :returns: The label, such as `"STB/DAY"`, blank for a quantity with no unit.
    """
    return get_units(quantity).labels[file_unit_system(unit_system)]


def to_file_factor(*, quantity: FileQuantity, unit_system: UnitSystem) -> Number:
    """
    Gives the number to multiply a value of a model by to get the value in the file.

    :param quantity: The kind of quantity.
    :param unit_system: The unit system of the model.
    :returns: The factor.
    """
    units = get_units(quantity)
    return units.model_si[unit_system] / units.file_si[file_unit_system(unit_system)]


def from_file_factor(
    *, quantity: FileQuantity, file_system: UnitSystem, unit_system: UnitSystem
) -> Number:
    """
    Gives the number to multiply a value of a file by to get the value in a model.

    :param quantity: The kind of quantity.
    :param file_system: The unit system the file states.
    :param unit_system: The unit system of the model to give the value in.
    :returns: The factor.
    """
    units = get_units(quantity)
    return units.file_si[file_unit_system(file_system)] / units.model_si[unit_system]


def infer_unit_system(*, labels: typing.Iterable[tuple[FileQuantity, str]]) -> UnitSystem:
    """
    Finds which unit system labels belong to, for a file that does not state it.

    :param labels: Pairs of a kind of quantity and the label the file gives it.
    :returns: The unit system whose labels all agree. `METRIC` if the labels do not decide.
    """
    candidates = list(FILE_UNIT_SYSTEMS)
    for quantity, label in labels:
        agreeing = [
            system for system in candidates if get_units(quantity).labels[system] == label.strip()
        ]
        if agreeing:
            candidates = agreeing
    return UnitSystem.METRIC if UnitSystem.METRIC in candidates else candidates[0]
