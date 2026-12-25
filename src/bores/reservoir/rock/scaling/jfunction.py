"""
`JFUNC`: capillary pressure curves given as dimensionless J-functions.

References:
    Leverett, M. C. (1941). Capillary behavior in porous solids. Transactions of the AIME 142,
        152-169.

The J-function is `J = Pc sqrt(k / phi) / (sigma cos(theta))` (Leverett, 1941); `JFUNC` supplies
the surface tension and contact angle, and the exponents and the permeability direction of the
keyword.
"""

import typing

import attrs
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.types import CellArray, Number, UnitSystem
from bores.units import get_conversion_factors
from bores.validation import ValidationReport, validator

__all__ = ["JFunctionScaling"]

JFunctionCurves = typing.Literal["water", "gas", "both"]
JFunctionDirection = typing.Literal["xy", "x", "y", "z"]


@attrs.frozen(slots=True)
class JFunctionScaling:
    """
    What turns the capillary pressure column of the saturation tables, a dimensionless J-function,
    into a pressure in each cell: `Pc = J * sigma * U * phi**beta / K**alpha`, with `K` in mD and
    `U` the unit constant (`0.318316` bar, `4.61678` psi for exponents of one half).

    The height of each cell's curve is the table's largest `J` times
    `sigma * U * phi**beta / K**alpha`, see `get_capillary_pressure_scale`.
    """

    curves: JFunctionCurves = "both"
    """Which curves are J-functions: oil-water (`water`), gas-oil (`gas`) or both."""

    oil_water_surface_tension: Number | None = None
    """Oil-water (and gas-water) surface tension, dyne/cm. Required when `curves` has water."""

    gas_oil_surface_tension: Number | None = None
    """Gas-oil surface tension, dyne/cm. Required when `curves` has gas."""

    alpha: Number = 0.5
    """Permeability exponent."""

    beta: Number = 0.5
    """Porosity exponent."""

    direction: JFunctionDirection = "xy"
    """Permeability the J-function reads: one direction, or `xy`, the mean of `x` and `y`."""

    def __attrs_post_init__(self) -> None:
        for name, needed, tension in (
            ("oil-water", self.scales_water, self.oil_water_surface_tension),
            ("gas-oil", self.scales_gas, self.gas_oil_surface_tension),
        ):
            if needed and (tension is None or tension <= 0.0):
                raise ValidationError(
                    f"`JFUNC` needs a positive {name} surface tension for `{self.curves}` curves."
                )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the exponents and surface tensions for values that make no physical sense, and for
        surface tensions the chosen curves never use.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for name, value in (("alpha", self.alpha), ("beta", self.beta)):
            if not report.require(
                condition=bool(np.isfinite(value) and value >= 0.0),
                source=self,
                message=f"`JFUNC` exponent `{name}` must be finite and not negative; got {value}.",
            ):
                continue

            if value > 2.0:
                report.warn(
                    source=self,
                    message=f"`JFUNC` exponent `{name}` is {value}, far from the usual 0.5.",
                )

        for name, used, tension in (
            ("oil-water", self.scales_water, self.oil_water_surface_tension),
            ("gas-oil", self.scales_gas, self.gas_oil_surface_tension),
        ):
            if tension is None:
                continue

            if not used:
                report.warn(
                    source=self,
                    message=f"`JFUNC` gives a {name} surface tension, but its `{self.curves}` "
                    "curves never use it.",
                )
            elif not np.isfinite(tension) or tension <= 0.0 or tension > 100.0:
                report.warn(
                    source=self,
                    message=f"The {name} surface tension of `JFUNC`, {tension} dyne/cm, is "
                    "outside the range of real fluids (0 to 100).",
                )

    @property
    def scales_water(self) -> bool:
        """Whether the oil-water (or gas-water) curve is a J-function."""
        return self.curves in ("water", "both")

    @property
    def scales_gas(self) -> bool:
        """Whether the gas-oil curve is a J-function."""
        return self.curves in ("gas", "both")

    @classmethod
    def from_deck(cls, deck_file: DeckFile) -> Self | None:
        """
        Reads `JFUNC`.

        :param deck_file: The parsed deck.
        :returns: The scaling, or `None` when the deck has no `JFUNC`.
        """
        record = deck_file.get("JFUNC")
        if record is None:
            return None
        return cls(
            curves=str(record.get("curves") or "BOTH").lower(),  # type: ignore[arg-type]
            oil_water_surface_tension=record.get("oil_water_surface_tension"),
            gas_oil_surface_tension=record.get("gas_oil_surface_tension"),
            alpha=0.5 if record.get("alpha") is None else record["alpha"],
            beta=0.5 if record.get("beta") is None else record["beta"],
            direction=str(record.get("direction") or "XY").lower(),  # type: ignore[arg-type]
        )

    def get_capillary_pressure_scale(
        self,
        *,
        surface_tension: Number,
        porosity: CellArray,
        permeability_x: CellArray,
        permeability_y: CellArray,
        permeability_z: CellArray,
        unit_system: UnitSystem,
    ) -> CellArray:
        """
        Returns `sigma * U * phi**beta / K**alpha` of every cell, in `unit_system`'s pressure
        and with `K` read as mD, which a table's largest `J` multiplies into the cell's `PCW`
        or `PCG`. A cell without porosity or permeability has no pore space to hold a capillary
        pressure, so its factor is zero.

        :param surface_tension: Surface tension of the curve, dyne/cm.
        :param porosity: Porosity of each cell.
        :param permeability_x: Permeability of each cell in the x direction, in `unit_system`.
        :param permeability_y: Permeability of each cell in the y direction.
        :param permeability_z: Permeability of each cell in the z direction.
        :param unit_system: The unit system of the rock, which the pressure comes out in.
        :returns: The factor of every cell.
        """
        if self.direction == "x":
            permeability = permeability_x
        elif self.direction == "y":
            permeability = permeability_y
        elif self.direction == "z":
            permeability = permeability_z
        else:
            permeability = 0.5 * (permeability_x + permeability_y)

        to_field = get_conversion_factors(unit_system, UnitSystem.FIELD)
        to_unit = get_conversion_factors(UnitSystem.FIELD, unit_system)
        constant = c.DYNE_PER_CENTIMETER_TO_PSI * to_unit["pressure"]
        permeability_in_md = np.asarray(permeability, dtype=np.float64) * to_field["permeability"]
        has_pores = (permeability_in_md > 0.0) & (porosity > 0.0)
        factor = np.zeros(porosity.shape, dtype=np.float64)
        np.divide(
            surface_tension * constant * porosity**self.beta,
            permeability_in_md**self.alpha,
            out=factor,
            where=has_pores,
        )
        return typing.cast(CellArray, factor)
