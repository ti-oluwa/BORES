import attrs
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.reservoir.rock.model import load_cell_array
from bores.types import CellArray, UnitSystem
from bores.units import UnitConversionTable, get_conversion_factors, resolve_unit_conversion_table
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = ["DRAINAGE_ENDPOINT_KEYWORDS", "DrainageEndpoints"]

RELATIVE_PERMEABILITY_FIELDS: tuple[tuple[str, str], ...] = (
    ("KRW", "maximum_water_relative_permeability"),
    ("KRWR", "water_relative_permeability_at_residual_oil"),
    ("KRO", "maximum_oil_relative_permeability"),
    ("KRORW", "oil_relative_permeability_at_critical_water"),
    ("KRORG", "oil_relative_permeability_at_critical_gas"),
    ("KRG", "maximum_gas_relative_permeability"),
    ("KRGR", "gas_relative_permeability_at_residual_oil"),
)
PRESSURE_FIELDS: tuple[tuple[str, str], ...] = (
    ("PCW", "maximum_oil_water_capillary_pressure"),
    ("PCG", "maximum_gas_oil_capillary_pressure"),
)
DRAINAGE_ENDPOINT_KEYWORDS: tuple[str, ...] = tuple(
    keyword for keyword, _ in (*RELATIVE_PERMEABILITY_FIELDS, *PRESSURE_FIELDS)
)
"""Every deck keyword that sets a per-cell relative permeability or capillary pressure value."""


@attrs.frozen(slots=True)
class DrainageEndpoints:
    """
    Per-cell relative permeability and capillary pressure values of the drainage curves, from the
    deck's `KR*` and `PC*` keywords. They scale the height of the curves, where the saturation
    end-points on `Rock` scale their width.

    Each array is `None` when the deck does not give that keyword. Inside a given array a `NaN`
    cell was not assigned by any record, so that cell keeps the value of its table. The
    relative permeabilities are dimensionless. The two capillary pressures are in `unit_system`.
    """

    maximum_water_relative_permeability: CellArray | None = None
    """`KRW`: maximum water relative permeability."""

    water_relative_permeability_at_residual_oil: CellArray | None = None
    """`KRWR`: water relative permeability at the critical oil-in-water saturation."""

    maximum_oil_relative_permeability: CellArray | None = None
    """`KRO`: maximum oil relative permeability."""

    oil_relative_permeability_at_critical_water: CellArray | None = None
    """`KRORW`: oil relative permeability at the critical water saturation."""

    oil_relative_permeability_at_critical_gas: CellArray | None = None
    """`KRORG`: oil relative permeability at the critical gas saturation."""

    maximum_gas_relative_permeability: CellArray | None = None
    """`KRG`: maximum gas relative permeability."""

    gas_relative_permeability_at_residual_oil: CellArray | None = None
    """`KRGR`: gas relative permeability at the critical oil-in-gas saturation."""

    maximum_oil_water_capillary_pressure: CellArray | None = None
    """`PCW`: maximum oil-water capillary pressure, in `unit_system`."""

    maximum_gas_oil_capillary_pressure: CellArray | None = None
    """`PCG`: maximum gas-oil capillary pressure, in `unit_system`."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system of the two capillary pressure arrays."""

    def __attrs_post_init__(self) -> None:
        for keyword, field in RELATIVE_PERMEABILITY_FIELDS:
            array = getattr(self, field)
            if array is not None and (
                np.nanmin(array, initial=0.0) < 0.0 or np.nanmax(array, initial=0.0) > 1.0
            ):
                raise ValidationError(f"`{keyword}` must lie between 0 and 1 in every cell.")
        for keyword, field in PRESSURE_FIELDS:
            array = getattr(self, field)
            if array is not None and np.nanmin(array, initial=0.0) < 0.0:
                raise ValidationError(f"`{keyword}` must not be negative in any cell.")

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the per-cell values for infinities, for keywords that give no value anywhere, and
        for values that sit above the maximum they are a fraction of.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for keyword, field in (*RELATIVE_PERMEABILITY_FIELDS, *PRESSURE_FIELDS):
            array = getattr(self, field)
            if array is None:
                continue
            if np.isinf(array).any():
                report.error(source=self, message=f"`{keyword}` contains infinite values.")
            elif array.size and np.isnan(array).all():
                report.warn(source=self, message=f"`{keyword}` gives no value in any cell.")

        for lower, upper in (
            ("water_relative_permeability_at_residual_oil", "maximum_water_relative_permeability"),
            ("oil_relative_permeability_at_critical_water", "maximum_oil_relative_permeability"),
            ("oil_relative_permeability_at_critical_gas", "maximum_oil_relative_permeability"),
            ("gas_relative_permeability_at_residual_oil", "maximum_gas_relative_permeability"),
        ):
            low, high = getattr(self, lower), getattr(self, upper)
            if low is None or high is None:
                continue
            with np.errstate(invalid="ignore"):
                above = int(np.count_nonzero(low > high))
            if above:
                report.warn(
                    source=self,
                    message=f"`{lower}` is above `{upper}` in {above} cell(s), so the curve "
                    "falls from its end point to a lower maximum.",
                )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns the values in `target` units. Only the capillary pressures change.

        :param target: Desired `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the default.
        :returns: New `DrainageEndpoints` in `target` units.
        """
        if target == self.unit_system:
            return self
        factor = get_conversion_factors(
            self.unit_system, target, table=resolve_unit_conversion_table(table)
        )["pressure"]
        return attrs.evolve(
            self,
            maximum_oil_water_capillary_pressure=scale(
                self.maximum_oil_water_capillary_pressure, factor
            ),
            maximum_gas_oil_capillary_pressure=scale(
                self.maximum_gas_oil_capillary_pressure, factor
            ),
            unit_system=target,
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        n_cells: int,
        dtype: npt.DTypeLike = None,
    ) -> Self | None:
        """
        Loads the values from a deck, in the deck's unit system.

        :param deck_file: The deck to read.
        :param n_cells: Number of cells in the grid.
        :param dtype: Floating point type of the arrays, the library default if not given.
        :returns: The values, or `None` when the deck has none of the `KR*` and `PC*` keywords.
        :raises ValidationError: If an array does not have one value per cell, or a value is out
            of range.
        """
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
        arrays: dict[str, CellArray] = {}
        for keyword, field in (*RELATIVE_PERMEABILITY_FIELDS, *PRESSURE_FIELDS):
            array = load_cell_array(
                deck_file=deck_file, keyword=keyword, n_cells=n_cells, dtype=dtype
            )
            if array is not None:
                arrays[field] = array

        if not arrays:
            return None
        return cls(**arrays, unit_system=deck_file.unit_system)
