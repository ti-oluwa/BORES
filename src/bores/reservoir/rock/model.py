import typing
import warnings

import attrs
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.deck.file import DeckFile
from bores.deck.precheck import find_missing
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.precision import get_compute_dtype
from bores.reservoir.regions import load_region_array
from bores.reservoir.transmissibility.edits import TransmissibilityEdits
from bores.units import UnitConversionTable, get_conversion_factors, resolve_unit_conversion_table
from bores.validation import ValidationReport, validator

if typing.TYPE_CHECKING:
    from bores.blackoil.satfunc.regions import SatFunc
    from bores.reservoir.rock.scaling.drainage import DrainageEndpoints
    from bores.reservoir.rock.scaling.imbibition import ImbibitionEndpoints
from bores.reservoir.rock.compressibility import (
    RegionCells,
    RockCompressibility,
    RockCompressibilityTables,
)
from bores.reservoir.rock.scaling.jfunction import JFunctionScaling
from bores.types import (
    Boolean,
    CellArray,
    IntCellArray,
    InterpolationMethod,
    Number,
    UnitSystem,
)
from bores.updates import update
from bores.utils import scale

__all__ = [
    "ENDPOINT_SCALING_KEYWORDS",
    "ROCK_POROSITY_KEYWORDS",
    "ROCK_REQUIRED_KEYWORDS",
    "Permeability",
    "Rock",
]

ROCK_REQUIRED_KEYWORDS = ("PERMX",)
"""The keywords a `Rock` cannot be loaded from a deck without, besides one of `ROCK_POROSITY_KEYWORDS`."""

ENDPOINT_SCALING_KEYWORDS = (
    "SWL",
    "SWCON",
    "SWCR",
    "SWCRIT",
    "SWU",
    "SGL",
    "SGCR",
    "SGU",
    "SOWCR",
    "SOGCR",
    "SWLPC",
    "SGLPC",
    "KRW",
    "KRWR",
    "KRO",
    "KRORW",
    "KRORG",
    "KRG",
    "KRGR",
    "PCW",
    "PCG",
)
"""The per-cell end point arrays a deck can give, which only apply when end point scaling is on."""

ROCK_POROSITY_KEYWORDS = ("PORO", "PORV")
"""The keywords that give a `Rock` its pore space: the porosity, or the pore volume directly."""


def load_cell_array(
    deck_file: DeckFile, keyword: str, n_cells: int, dtype: npt.DTypeLike = None
) -> CellArray | None:
    array = deck_file.get(keyword)
    if array is None:
        return None

    array = array.astype(dtype, copy=False)
    if array.size != n_cells:
        raise ValidationError(f"{keyword} has {array.size} values; expected {n_cells}.")
    return typing.cast(CellArray, array)


@attrs.frozen(slots=True)
class Permeability:
    """
    Absolute permeability tensor stored as three orthogonal components.

    If only `x` is supplied, `y` and `z` default to copies of `x` (isotropic assumption).
    The geometric-mean `mean` is computed automatically when not provided.

    Units should follow the parent `Rock.unit_system`.
    """

    x: CellArray
    """
    Shape (n_cells,) - permeability in the x-direction.

    Units: mD (FIELD / METRIC / LAB) or m² (SI).
    Must be strictly positive for every active cell.
    """

    y: CellArray = attrs.field(factory=lambda: np.empty(0))
    """
    Shape (n_cells,) - permeability in the y-direction.

    Defaults to `x` (isotropic y) when not supplied.
    Units: same as `x`.
    """

    z: CellArray = attrs.field(factory=lambda: np.empty(0))
    """
    Shape (n_cells,) - permeability in the z-direction.

    Defaults to `x` (isotropic z) when not supplied.
    Units: same as `x`.
    """

    mean: CellArray = attrs.field(factory=lambda: np.empty(0))
    """
    Shape (n_cells,) - geometric-mean permeability (Kx·Ky·Kz)^(1/3).

    Computed automatically from `x`, `y`, `z` when not supplied.
    Units: same as `x`.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """
    Unit system in which all quantities on this object are expressed.
    """

    def __attrs_post_init__(self) -> None:
        if self.y.size == 0:
            object.__setattr__(self, "y", self.x.copy())
        if self.z.size == 0:
            object.__setattr__(self, "z", self.x.copy())
        if self.mean.size == 0:
            if np.array_equal(self.x, self.y) and np.array_equal(self.x, self.z):
                object.__setattr__(self, "mean", self.x.copy())
            else:
                object.__setattr__(self, "mean", (self.x * self.y * self.z) ** (1.0 / 3.0))

    def scale(self, factor: Number) -> Self:
        """Returns a new instance with all components multiplied by *factor*."""
        if factor == 1:
            return self
        return attrs.evolve(
            self,
            x=scale(self.x, factor),
            y=scale(self.y, factor),
            z=scale(self.z, factor),
            mean=scale(self.mean, factor),
        )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
        factor: Number | None = None,
    ) -> Self:
        """
        Returns a new `Permeability` with all quantities rescaled
        to *target*.

        Conversion factors are sourced from `get_conversion_factors`.

        :param target: Desired `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the default.
        :returns: New `Permeability` in *target* units.
        """
        if target == self.unit_system:
            return self

        if factor is None:
            factors = get_conversion_factors(self.unit_system, target, table=table)
            factor = factors["permeability"]
        if factor == 1:
            return self

        return attrs.evolve(
            self,
            x=scale(self.x, factor),
            y=scale(self.y, factor),
            z=scale(self.z, factor),
            mean=scale(self.mean, factor),
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        n_cells: int,
        dtype: npt.DTypeLike = None,
    ) -> Self:
        unit_system = deck_file.unit_system
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()

        permx = load_cell_array(deck_file, "PERMX", n_cells, dtype=dtype)
        if permx is None:
            raise ValidationError("`PERMX` is required but not found in the DeckFile.")

        # An absent `PERMY`/`PERMZ` is left out so the class gives it its own copy of `PERMX`.
        permy = load_cell_array(deck_file, "PERMY", n_cells, dtype=dtype)
        permz = load_cell_array(deck_file, "PERMZ", n_cells, dtype=dtype)
        return cls(
            x=permx,
            **({"y": permy} if permy is not None else {}),
            **({"z": permz} if permz is not None else {}),
            unit_system=unit_system,
        )


@attrs.frozen(slots=True)
class Rock:
    """
    Static petrophysical properties of the reservoir rock.

    These arrays are constant between simulation time steps and are populated
    from deck keywords such as `PORO`, `PERMX/Y/Z`, `NTG`, `SWL` (alias `SWCON`),
    `SWCR` (alias `SWCRIT`), and `TEMPVD`.

    All saturation arrays are dimensionless fractions in [0, 1].
    Use `convert(target)` to rescale dimensional quantities to another
    unit system.
    """

    porosity: CellArray
    """
    Shape (n_cells,) - pore volume fraction (dimensionless, [0, 1]).

    Used to compute pore volume: PV = φ x NTG x V_cell.
    """

    absolute_permeability: Permeability
    """
    Absolute permeability tensor.

    Units: mD (FIELD / METRIC / LAB), m² (SI).
    """

    net_to_gross: CellArray
    """
    Shape (n_cells,) - net-to-gross ratio (dimensionless, [0, 1]).

    Fraction of the gross cell volume that is net reservoir rock.
    Applied as a multiplier in pore-volume and transmissibility calculations.
    """

    connate_water_saturation: CellArray
    """
    Shape (n_cells,) - connate (initial irreducible) water saturation
    (fraction).

    Lower bound on water saturation; set from geological initial conditions.
    """

    irreducible_water_saturation: CellArray
    """
    Shape (n_cells,) - irreducible water saturation during imbibition
    (fraction).

    Equal to or greater than `connate_water_saturation`.
    """

    residual_oil_saturation_water: CellArray
    """
    Shape (n_cells,) - residual oil saturation at end of water flooding
    (Sor,w - fraction).

    Oil is immobile below this saturation during water-flood imbibition.
    """

    residual_oil_saturation_gas: CellArray
    """
    Shape (n_cells,) - residual oil saturation at end of gas flooding
    (Sor,g - fraction).

    Oil is immobile below this saturation during gas injection.
    """

    residual_gas_saturation: CellArray
    """
    Shape (n_cells,) - residual gas saturation during imbibition (fraction).

    Gas is immobile below this saturation when water or liquid displaces gas.
    """

    connate_gas_saturation: CellArray | None = None
    """
    Shape (n_cells,) - connate gas saturation (fraction), the smallest gas saturation the
    saturation functions apply to (`SGL`). `None` when the deck gave none.
    """

    maximum_gas_saturation: CellArray | None = None
    """
    Shape (n_cells,) - the largest gas saturation the saturation functions apply to (fraction,
    `SGU`). `None` when the deck gave none.
    """

    maximum_water_saturation: CellArray | None = None
    """
    Shape (n_cells,) - the largest water saturation the saturation functions apply to (fraction,
    `SWU`). `None` when the deck gave none.
    """

    capillary_connate_water_saturation: CellArray | None = None
    """
    Shape (n_cells,) - the connate water saturation used only to scale the capillary pressure
    curves (fraction, `SWLPC`). `None` when the deck gave none.
    """

    capillary_connate_gas_saturation: CellArray | None = None
    """
    Shape (n_cells,) - the connate gas saturation used only to scale the capillary pressure
    curves (fraction, `SGLPC`). `None` when the deck gave none.
    """

    j_function: JFunctionScaling | None = None
    """
    The deck's `JFUNC`, which says the capillary pressure tables hold dimensionless J-functions.
    Each cell's `PCW` and `PCG` then follow from its porosity and permeability, wherever the deck
    does not give them. `None` when the deck has no `JFUNC`.
    """

    initial_water_saturation: CellArray | None = None
    """
    Shape (n_cells,) - the water saturation each cell is to start at (fraction, `SWATINIT`), `NaN`
    where the deck gave none and the cell keeps what equilibration finds. After equilibration
    the cell's oil-water capillary pressure curve is rescaled so it holds that saturation, see
    `bores.initialization.scale_capillary_pressure_to_initial_water`. `None` when the deck gave none.
    """

    drainage_endpoints: "DrainageEndpoints | None" = None
    """
    The per-cell relative permeability and capillary pressure values of the drainage curves
    (`KRW`, `PCW`, ...), which scale the height of the curves. `None` when the deck gave none.
    """

    imbibition_endpoints: "ImbibitionEndpoints | None" = None
    """The per-cell end-points of the imbibition curves (`ISWL`, `IKRW`, ...). `None` when the deck gave none."""

    endpoint_scaling: Boolean | None = None
    """
    Whether the saturation functions are scaled cell by cell with the end-points of this rock.
    `None` turns it on only where an end-point differs from the saturation function's own, which
    keeps the end-points of a rock built in code working. A deck turns it on with `ENDSCALE`.
    """

    scale_critical_saturations: Boolean = False
    """
    Whether the critical saturations are scaled with the end-points, so the curves go through
    them as well as through the ends (`SCALECRS YES`). Only read when end-point scaling is on.
    """

    compressibility: RockCompressibilityTables | None = None
    """
    Formation compressibility tables - one per `ROCKNUM` region in `unit_system`.

    Use `get_compressibility(...)` to get a `RockCompressibility` for given pressures
    """

    pore_volume_multipliers: CellArray | None = None
    """
    Shape (n_cells,) - what the pore volume of each cell is multiplied by (`MULTPV`), or `None` for
    none. It scales the pore volume only: the porosity, the transmissibilities and the quantities
    that depend on porosity (such as a J-function capillary pressure) are not changed, so a
    multiplier may take a cell's pore volume past its bulk volume.
    """

    transmissibility_edits: TransmissibilityEdits | None = None
    """
    The transmissibilities the deck gives (`TRANX`, `TRANY`, `TRANZ`) and the edits it makes to
    connections (`EDITNNC`, `EDITNNCR`), or `None` when it has none. They take the place of
    what the permeability and the geometry give, in `compute_connection_transmissibilities`.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """
    Unit system in which all dimensional quantities on this object are expressed.

    Dimensionless arrays (porosity, NTG, saturations) are unaffected by
    unit conversion.
    """

    def __attrs_post_init__(self) -> None:
        initial = self.initial_water_saturation
        if initial is not None and initial.size > 0:
            given = initial[np.isfinite(initial)]
            if given.size and (given.min() < 0.0 or given.max() > 1.0):
                raise ValidationError(
                    f"`initial_water_saturation` must lie between 0 and 1; found range "
                    f"[{given.min():.6g}, {given.max():.6g}]."
                )
        for name, array, upper in (
            ("porosity", self.porosity, 1.0),
            ("net_to_gross", self.net_to_gross, 1.0),
            ("connate_water_saturation", self.connate_water_saturation, 1.0),
            ("irreducible_water_saturation", self.irreducible_water_saturation, 1.0),
            ("residual_oil_saturation_water", self.residual_oil_saturation_water, 1.0),
            ("residual_oil_saturation_gas", self.residual_oil_saturation_gas, 1.0),
            ("residual_gas_saturation", self.residual_gas_saturation, 1.0),
            ("connate_gas_saturation", self.connate_gas_saturation, 1.0),
            ("maximum_gas_saturation", self.maximum_gas_saturation, 1.0),
            ("maximum_water_saturation", self.maximum_water_saturation, 1.0),
            (
                "capillary_connate_water_saturation",
                self.capillary_connate_water_saturation,
                1.0,
            ),
            ("capillary_connate_gas_saturation", self.capillary_connate_gas_saturation, 1.0),
            ("absolute_permeability.x", self.absolute_permeability.x, None),
            ("absolute_permeability.y", self.absolute_permeability.y, None),
            ("absolute_permeability.z", self.absolute_permeability.z, None),
        ):
            if array is None or array.size == 0:
                continue

            if not np.all(np.isfinite(array)):
                raise ValidationError(f"`{name}` contains NaN or infinite values.")

            if float(array.min()) < 0.0 or (upper is not None and float(array.max()) > upper):
                bound = "" if upper is None else f" and {upper}"
                raise ValidationError(
                    f"`{name}` must lie between 0{bound}; found range "
                    f"[{float(array.min()):.6g}, {float(array.max()):.6g}]."
                )

        if (
            self.irreducible_water_saturation.shape == self.connate_water_saturation.shape
            and np.any(self.irreducible_water_saturation < self.connate_water_saturation - 1e-6)
        ):
            raise ValidationError(
                "`irreducible_water_saturation` is below `connate_water_saturation` in at "
                "least one cell."
            )

        if (
            self.compressibility is not None
            and self.compressibility.unit_system != self.unit_system
        ):
            raise ValidationError(
                "`compressibility.unit_system does` not match `unit_system`: "
                f"{self.compressibility.unit_system} != {self.unit_system}"
            )

    def get_compressibility(
        self,
        *,
        pressure: CellArray,
        rock_region: IntCellArray | None = None,
        unit_system: UnitSystem | None = None,
        dtype: npt.DTypeLike = None,
    ) -> RockCompressibility:
        """
        Returns formation compressibility tensor.

        Units: 1/psi (FIELD), 1/bar (METRIC), 1/atm (LAB), 1/Pa (SI).
        """
        target_unit_system = unit_system if unit_system is not None else self.unit_system
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
        if self.compressibility is None:
            return RockCompressibility(
                reference_pressure=pressure,
                compressibility=typing.cast("CellArray", np.zeros_like(pressure, dtype=dtype)),
                unit_system=target_unit_system,
            )

        compressibility = self.compressibility.get_compressibility(
            pressure=pressure,
            rock_region=rock_region,
            unit_system=target_unit_system,
            dtype=dtype,
        )
        return compressibility

    def get_pore_volume_multiplier(
        self,
        *,
        pressure: CellArray,
        rock_region: IntCellArray | None = None,
        dtype: npt.DTypeLike = None,
    ) -> CellArray:
        """
        Returns pore volume at `pressure` divided by pore volume at the rock's reference pressure.

        Rock compaction here is reversible and depends on pressure alone, so the compacted
        pore volume never has to be stored. Multiply the reference pore volume by this.
        All ones when the rock has no compressibility data.

        :param pressure: Shape `(n_cells,)` pressures in `unit_system`.
        :param rock_region: Shape `(n_cells,)` 1-based `ROCKNUM` values, region 1 when `None`.
        :param dtype: Output dtype. `bores.precision.get_compute_dtype()` if not given.
        :returns: Shape `(n_cells,)` multipliers.
        """
        dtype = np.dtype(dtype if dtype is not None else get_compute_dtype())
        if self.compressibility is None:
            return typing.cast("CellArray", np.ones(np.shape(pressure), dtype=dtype))
        return typing.cast(
            "CellArray",
            self.compressibility.evaluate(
                quantity="pore_volume_multiplier", pressure=pressure, rock_region=rock_region
            ).astype(dtype, copy=False),
        )

    def get_pore_volume_multiplier_derivative(
        self,
        *,
        pressure: CellArray,
        rock_region: IntCellArray | None = None,
        dtype: npt.DTypeLike = None,
    ) -> CellArray:
        """
        Returns derivative of `get_pore_volume_multiplier` with respect to pressure, per unit of
        pressure in `unit_system`. Zeros when the rock has no compressibility data.

        :param pressure: Shape `(n_cells,)` pressures in `unit_system`.
        :param rock_region: Shape `(n_cells,)` 1-based `ROCKNUM` values, region 1 when `None`.
        :param dtype: Output dtype. `bores.precision.get_compute_dtype()` if not given.
        :returns: Shape `(n_cells,)` derivatives.
        """
        dtype = np.dtype(dtype if dtype is not None else get_compute_dtype())
        if self.compressibility is None:
            return typing.cast(CellArray, np.zeros(np.shape(pressure), dtype=dtype))
        return typing.cast(
            CellArray,
            self.compressibility.evaluate(
                quantity="pore_volume_multiplier_dp", pressure=pressure, rock_region=rock_region
            ).astype(dtype, copy=False),
        )

    def get_transmissibility_multiplier(
        self,
        *,
        pressure: CellArray,
        rock_region: IntCellArray | None = None,
        dtype: npt.DTypeLike = None,
        out: CellArray | None = None,
        region_cells: RegionCells | None = None,
    ) -> CellArray:
        """
        Returns pressure-dependent transmissibility multiplier (`ROCKTAB`), all ones when the rock
        has no compressibility data.

        :param pressure: Shape `(n_cells,)` pressures in `unit_system`.
        :param rock_region: Shape `(n_cells,)` 1-based `ROCKNUM` values, region 1 when `None`.
        :param dtype: Output dtype. `bores.precision.get_compute_dtype()` if not given.
        :param out: Array to write the values into and return, for a caller that evaluates
            every iteration. Its dtype is then the output dtype.
        :param region_cells: Where the cells of each region are kept between calls with `out`.
        :returns: Shape `(n_cells,)` multipliers.
        """
        dtype = np.dtype(dtype if dtype is not None else get_compute_dtype())
        if out is not None:
            return self.evaluate_into(
                quantity="transmissibility_multiplier",
                pressure=pressure,
                rock_region=rock_region,
                out=out,
                region_cells=region_cells,
            )
        if self.compressibility is None:
            return typing.cast(CellArray, np.ones(np.shape(pressure), dtype=dtype))
        return typing.cast(
            CellArray,
            self.compressibility.evaluate(
                quantity="transmissibility_multiplier",
                pressure=pressure,
                rock_region=rock_region,
            ).astype(dtype, copy=False),
        )

    def get_transmissibility_multiplier_derivative(
        self,
        *,
        pressure: CellArray,
        rock_region: IntCellArray | None = None,
        dtype: npt.DTypeLike = None,
        out: CellArray | None = None,
        region_cells: RegionCells | None = None,
    ) -> CellArray:
        """
        Returns derivative of `get_transmissibility_multiplier` with respect to pressure, per unit
        of pressure in `unit_system`. Zeros when the rock has no compressibility data.

        :param pressure: Shape `(n_cells,)` pressures in `unit_system`.
        :param rock_region: Shape `(n_cells,)` 1-based `ROCKNUM` values, region 1 when `None`.
        :param dtype: Output dtype. `bores.precision.get_compute_dtype()` if not given.
        :param out: Array to write the values into and return, for a caller that evaluates
            every iteration. Its dtype is then the output dtype.
        :param region_cells: Where the cells of each region are kept between calls with `out`.
        :returns: Shape `(n_cells,)` derivatives.
        """
        dtype = np.dtype(dtype if dtype is not None else get_compute_dtype())
        if out is not None:
            return self.evaluate_into(
                quantity="transmissibility_multiplier_dp",
                pressure=pressure,
                rock_region=rock_region,
                out=out,
                region_cells=region_cells,
            )
        if self.compressibility is None:
            return typing.cast(CellArray, np.zeros(np.shape(pressure), dtype=dtype))
        return typing.cast(
            CellArray,
            self.compressibility.evaluate(
                quantity="transmissibility_multiplier_dp",
                pressure=pressure,
                rock_region=rock_region,
            ).astype(dtype, copy=False),
        )

    def evaluate_into(
        self,
        *,
        quantity: typing.Literal["transmissibility_multiplier", "transmissibility_multiplier_dp"],
        pressure: CellArray,
        rock_region: IntCellArray | None,
        out: CellArray,
        region_cells: RegionCells | None = None,
    ) -> CellArray:
        """
        Writes a transmissibility quantity into `out`: the value of the tables, or the identity
        (ones for the multiplier, zeros for its derivative) when the rock has none.

        :param quantity: Which quantity.
        :param pressure: Shape `(n_cells,)` pressures in `unit_system`.
        :param rock_region: Shape `(n_cells,)` 1-based `ROCKNUM` values, region 1 when `None`.
        :param out: Shape `(n_cells,)`, written and returned.
        :param region_cells: Where the cells of each region are kept between calls.
        :returns: `out`.
        """
        if self.compressibility is None:
            out[:] = 1.0 if quantity == "transmissibility_multiplier" else 0.0
            return out
        return self.compressibility.evaluate(
            quantity=quantity,
            pressure=pressure,
            rock_region=rock_region,
            out=out,
            region_cells=region_cells,
        )

    @property
    def has_pressure_dependent_transmissibility(self) -> bool:
        """
        Whether any region's table makes transmissibility change with pressure (a `ROCKTAB`
        transmissibility column that is not all ones), so a solver can skip the multiplier and
        its derivative when it does not.
        """
        if self.compressibility is None:
            return False
        return any(
            not np.all(table.transmissibility_multipliers == 1.0)
            for table in self.compressibility.tables.values()
        )

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the rock properties for values a simulation cannot use, and for values that are
        allowed but unusual.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        permeability = self.absolute_permeability
        for name, values in (
            ("porosity", self.porosity),
            ("net_to_gross", self.net_to_gross),
            ("absolute_permeability.x", permeability.x),
            ("absolute_permeability.y", permeability.y),
            ("absolute_permeability.z", permeability.z),
            ("connate_water_saturation", self.connate_water_saturation),
            ("irreducible_water_saturation", self.irreducible_water_saturation),
            ("residual_oil_saturation_water", self.residual_oil_saturation_water),
            ("residual_oil_saturation_gas", self.residual_oil_saturation_gas),
            ("residual_gas_saturation", self.residual_gas_saturation),
        ):
            if values.size and not np.isfinite(values).all():
                report.error(source=self, message=f"`{name}` contains NaN or infinite values.")

        multipliers = self.pore_volume_multipliers
        if multipliers is not None:
            report.require(
                condition=bool((np.isfinite(multipliers) & (multipliers >= 0.0)).all()),
                source=self,
                message="`pore_volume_multipliers` must be finite and not negative in every cell.",
            )

        porosity, net_to_gross = self.porosity, self.net_to_gross
        if report.require(
            condition=bool(((porosity >= 0.0) & (porosity <= 1.0) | ~np.isfinite(porosity)).all()),
            source=self,
            message="`porosity` must lie in [0, 1] in every cell.",
        ):
            if (porosity > 0.6).any():
                report.warn(
                    source=self,
                    message=f"{int((porosity > 0.6).sum())} cell(s) have porosity above 0.6.",
                )

        report.require(
            condition=bool(
                ((net_to_gross >= 0.0) & (net_to_gross <= 1.0) | ~np.isfinite(net_to_gross)).all()
            ),
            source=self,
            message="`net_to_gross` must lie in [0, 1] in every cell.",
        )
        for axis, values in (("x", permeability.x), ("y", permeability.y), ("z", permeability.z)):
            if values.size == 0:
                continue
            if (values < 0.0).any():
                report.error(
                    source=self, message=f"`absolute_permeability.{axis}` has negative values."
                )
            elif (values <= 0.0).any():
                report.warn(
                    source=self,
                    message=f"{int((values <= 0.0).sum())} cell(s) have zero `{axis}` permeability, "
                    "so no flow crosses them in that direction.",
                )

        for name, values in (
            ("connate_water_saturation", self.connate_water_saturation),
            ("irreducible_water_saturation", self.irreducible_water_saturation),
            ("residual_oil_saturation_water", self.residual_oil_saturation_water),
            ("residual_oil_saturation_gas", self.residual_oil_saturation_gas),
            ("residual_gas_saturation", self.residual_gas_saturation),
        ):
            report.require(
                condition=bool(((values >= 0.0) & (values <= 1.0) | ~np.isfinite(values)).all()),
                source=self,
                message=f"`{name}` must lie in [0, 1] in every cell.",
            )
            
        if (self.irreducible_water_saturation < self.connate_water_saturation).any():
            report.warn(
                source=self,
                message="`irreducible_water_saturation` is below `connate_water_saturation` in some cells.",
            )
        immobile = self.connate_water_saturation + self.residual_oil_saturation_water
        if (immobile >= 1.0).any():
            report.warn(
                source=self,
                message=f"In {int((immobile >= 1.0).sum())} cell(s) the connate water and residual oil "
                "saturations leave no room for mobile oil.",
            )

        for lower_name, lower, upper_name, upper in (
            (
                "irreducible_water_saturation",
                self.irreducible_water_saturation,
                "maximum_water_saturation",
                self.maximum_water_saturation,
            ),
            (
                "connate_water_saturation",
                self.connate_water_saturation,
                "maximum_water_saturation",
                self.maximum_water_saturation,
            ),
            (
                "connate_gas_saturation",
                self.connate_gas_saturation,
                "residual_gas_saturation",
                self.residual_gas_saturation,
            ),
            (
                "residual_gas_saturation",
                self.residual_gas_saturation,
                "maximum_gas_saturation",
                self.maximum_gas_saturation,
            ),
        ):
            if lower is None or upper is None:
                continue
            above = int(np.count_nonzero(lower > upper))
            if above:
                report.warn(
                    source=self,
                    message=f"`{lower_name}` is above `{upper_name}` in {above} cell(s).",
                )

        initial_water = self.initial_water_saturation
        if initial_water is not None:
            if np.isinf(initial_water).any():
                report.error(
                    source=self, message="`initial_water_saturation` contains infinite values."
                )
            elif initial_water.size and np.isnan(initial_water).all():
                report.warn(source=self, message="`SWATINIT` gives no value in any cell.")

        for label, part in (
            ("drainage end points", self.drainage_endpoints),
            ("imbibition end points", self.imbibition_endpoints),
            ("J-function", self.j_function),
        ):
            if part is not None:
                with report.scope(label=label):
                    part.validate(report=report)

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `Rock` with all dimensional quantities rescaled
        to *target*.

        Dimensionless arrays (porosity, NTG, saturations) are copied unchanged.
        Conversion factors are sourced from `get_conversion_factors`.

        :param target: Desired `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the default.
        :returns: New `Rock` in *target* units.
        """
        if target == self.unit_system:
            return self
        table = resolve_unit_conversion_table(table)

        factors = get_conversion_factors(self.unit_system, target, table=table)
        return attrs.evolve(
            self,
            porosity=self.porosity,
            absolute_permeability=self.absolute_permeability.scale(factors["permeability"]),
            net_to_gross=self.net_to_gross,
            compressibility=self.compressibility.convert(target, table=table)
            if self.compressibility is not None
            else None,
            transmissibility_edits=self.transmissibility_edits.convert(target, table=table)
            if self.transmissibility_edits is not None
            else None,
            connate_water_saturation=self.connate_water_saturation,
            irreducible_water_saturation=self.irreducible_water_saturation,
            residual_oil_saturation_water=self.residual_oil_saturation_water,
            residual_oil_saturation_gas=self.residual_oil_saturation_gas,
            residual_gas_saturation=self.residual_gas_saturation,
            drainage_endpoints=self.drainage_endpoints.convert(target, table=table)
            if self.drainage_endpoints is not None
            else None,
            imbibition_endpoints=self.imbibition_endpoints.convert(target, table=table)
            if self.imbibition_endpoints is not None
            else None,
            unit_system=target,
        )

    @staticmethod
    def get_saturation_endpoints(
        satfunc: "SatFunc",
        saturation_region: IntCellArray,
        n_cells: int,
        dtype: npt.DTypeLike,
    ) -> dict[str, CellArray]:
        """
        Derives per-cell saturation-endpoint fallbacks from each cell's
        SATNUM relative-permeability model, for whichever of the five
        endpoint keywords (`SWL`/`SWCON`, `SWCR`/`SWCRIT`, `SOWCR`, `SOGCR`, `SGCR`)
        aren't present in the deck.

        Uses `RelativePermeabilityTable.get_saturation_endpoints()`.

        This is what a simulator would do automatically when
        explicit endpoint arrays are absent (rather than silently treating
        every cell as having zero connate water / zero residual
        saturations, as a large error whenever the reservoir engineer defined
        endpoints only through the relative-permeability model/tables, as
        many hand-built decks do).

        `irreducible_water_saturation` (`SWCR`) is the critical water saturation of the table,
        where its water relative permeability starts. `maximum_water_saturation` (`SWU`),
        `connate_gas_saturation` (`SGL`) and `maximum_gas_saturation` (`SGU`) are the ends of the
        table's own axes.

        :returns: Dictionary keyed by `Rock` field name, each shape `(n_cells,)`.
        """
        connate_water_saturation = np.zeros(n_cells, dtype=dtype)
        residual_oil_saturation_water = np.zeros(n_cells, dtype=dtype)
        residual_oil_saturation_gas = np.zeros(n_cells, dtype=dtype)
        residual_gas_saturation = np.zeros(n_cells, dtype=dtype)
        critical_water_saturation = np.zeros(n_cells, dtype=dtype)
        maximum_water_saturation = np.ones(n_cells, dtype=dtype)
        connate_gas_saturation = np.zeros(n_cells, dtype=dtype)
        maximum_gas_saturation = np.ones(n_cells, dtype=dtype)

        for satnum in np.unique(saturation_region):
            mask = saturation_region == satnum
            endpoints = satfunc.region(satnum).relative_permeability.get_saturation_endpoints()
            connate_water_saturation[mask] = endpoints.connate_water
            residual_oil_saturation_water[mask] = endpoints.residual_oil_water
            residual_oil_saturation_gas[mask] = endpoints.residual_oil_gas
            residual_gas_saturation[mask] = endpoints.residual_gas
            critical_water_saturation[mask] = endpoints.critical_water
            maximum_water_saturation[mask] = endpoints.maximum_water
            connate_gas_saturation[mask] = endpoints.connate_gas
            maximum_gas_saturation[mask] = endpoints.maximum_gas

        return {
            "connate_water_saturation": connate_water_saturation,
            "irreducible_water_saturation": critical_water_saturation,
            "residual_oil_saturation_water": residual_oil_saturation_water,
            "residual_oil_saturation_gas": residual_oil_saturation_gas,
            "residual_gas_saturation": residual_gas_saturation,
            "maximum_water_saturation": maximum_water_saturation,
            "connate_gas_saturation": connate_gas_saturation,
            "maximum_gas_saturation": maximum_gas_saturation,
        }

    @staticmethod
    def load_porosity(
        deck_file: DeckFile,
        *,
        grid: Grid,
        net_to_gross: CellArray,
        dtype: npt.DTypeLike = None,
    ) -> CellArray:
        """
        Returns the porosity of every cell, from `PORO` and `PORV`.

        `PORV` gives each cell's pore volume directly and overrides what `PORO`, `NTG` and the cell
        volume would give. Here the pore volume is `porosity x NTG x cell volume`, so
        a `PORV` is honoured by taking the porosity that reproduces it: `PORV / (NTG x cell
        volume)`. A cell `PORV` does not set (an unassigned entry) keeps its `PORO`.

        :param deck_file: The deck to read.
        :param grid: The grid, for its cell volumes.
        :param net_to_gross: Net-to-gross of every cell, shape `(n_cells,)`.
        :param dtype: Array dtype. Defaults to `bores.precision.get_compute_dtype()`.
        :returns: The porosity, shape `(n_cells,)`.
        :raises ValidationError: If neither keyword is in the deck, if `PORV` leaves a cell without
            any porosity, if a cell with no bulk volume has a pore volume, or if a `PORV` needs a
            porosity above 1.
        """
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
        n_cells = grid.n_cells
        porosity = load_cell_array(deck_file, "PORO", n_cells, dtype=dtype)
        pore_volume = load_cell_array(deck_file, "PORV", n_cells, dtype=dtype)
        if porosity is None and pore_volume is None:
            raise ValidationError("`PORO` or `PORV` is required but neither is in the deck file.")

        if pore_volume is None:
            return typing.cast("CellArray", porosity)

        if grid.cell_volumes is None:
            raise ValidationError("`PORV` needs the grid's cell volumes, which it does not have.")

        bulk_volume = np.asarray(net_to_gross, dtype=dtype) * np.asarray(
            grid.cell_volumes, dtype=dtype
        )
        assigned = ~np.isnan(pore_volume)
        if (pore_volume[assigned] < 0).any():
            raise ValidationError("`PORV` has negative pore volumes.")

        has_bulk = bulk_volume > 0
        no_bulk = assigned & ~has_bulk & (pore_volume > 0)
        if no_bulk.any():
            raise ValidationError(
                f"`PORV` gives a pore volume to {int(no_bulk.sum())} cell(s) that have no bulk "
                "volume (zero `NTG` or cell volume)."
            )

        derived = np.zeros(n_cells, dtype=dtype)
        np.divide(pore_volume, bulk_volume, out=derived, where=assigned & has_bulk)
        too_high = derived > 1.0 + 1e-6
        if too_high.any():
            raise ValidationError(
                f"`PORV` needs a porosity above 1 in {int(too_high.sum())} cell(s) (the largest "
                f"is {float(derived.max()):.4g}): a cell's pore volume cannot exceed its bulk volume."
            )
        if porosity is None:
            if not assigned.all():
                raise ValidationError(
                    f"`PORV` does not set {int((~assigned).sum())} cell(s) and there is no `PORO` "
                    "to give them a porosity."
                )
            return derived

        unset = np.isnan(porosity) & ~assigned
        if unset.any():
            raise ValidationError(
                f"{int(unset.sum())} cell(s) have neither a `PORO` nor a `PORV`."
            )
        return typing.cast(
            "CellArray", np.where(assigned, derived, porosity).astype(dtype, copy=False)
        )

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        grid: Grid,
        satfunc: "SatFunc | None" = None,
        saturation_region: IntCellArray | None = None,
        interpolation_method: InterpolationMethod = "linear",
        dtype: npt.DTypeLike = None,
        endpoint_scaling: Boolean | None = None,
        scale_critical_saturations: Boolean = False,
    ) -> Self:
        """
        Builds a `Rock` from a parsed `DeckFile` and an already-loaded `Grid`.

        Reads `PORO`, `PERMX/Y/Z`, `NTG`, `SWL`, `SWCR`, `SOWCR`, `SOGCR`, `SGCR`, and
        `ROCK`/`ROCKTAB`. Rock regions (`ROCKNUM`) are carried by `Regions`, not by `Rock`.

        `SWL`/`SWCR`/`SOWCR`/`SOGCR`/`SGCR` are the deck's per-cell saturation *endpoint*
        scaling arrays. `SWCON` and `SWCRIT` are BORES-specific aliases of `SWL` and `SWCR`
        and are only read when the deck name is absent. The deck name always wins.
        Decks usually define these endpoints implicitly through the saturation function
        tables (`SWOF`/`SGOF`) instead, which is what is used when none is given.

        Whichever of the five is absent from the deck (under both names) is derived from
        `satfunc`'s per-SATNUM tables when `satfunc` is supplied (see
        `get_saturation_endpoints`); only truly defaults to `0.0`
        if `satfunc` isn't given either. Explicit deck arrays always take
        precedence, per keyword independently. An absent `SWCR` (and `SWCRIT`) defaults to the
        connate saturation when `SWL` (or `SWCON`) is given or no `satfunc` is, and to the
        tables' own critical water saturation otherwise.

        :param deck_file: Parsed `DeckFile` containing PROPS/GRID keywords.
        :param grid: Already-loaded `Grid` (provides `n_cells` and cell
            centroid depths for temperature interpolation).
        :param satfunc: Optional `SatFunc`, used to derive any
            of the five saturation-endpoint arrays not explicitly present
            in `deck_file`, from each cell's SATNUM saturation-function
            table. Strongly recommended. Without it, any endpoint the deck
            doesn't supply explicitly silently defaults to `0.0` for every
            cell, which is rarely physically correct.
        :param endpoint_scaling: Whether the deck's per-cell end point arrays are used. They are
            only meaningful when end point scaling is on, which a deck does with `ENDSCALE`, so
            by default (`None`) they are read only if the deck has it. When they are off, any
            end point arrays in the deck are ignored with a warning and the end points come from
            the saturation function tables.
        :param saturation_region: Optional per-cell SATNUM array, used
            (only) for the `satfunc`-based derivation above. If omitted,
            loaded from the deck's own `SATNUM` keyword (defaulting to
            region 1 everywhere if that's absent too).
        :returns: `Rock` in the deck's unit system.
        :raises ValidationError: If required keywords (`PORO`, `PERMX`) are
            missing.
        """
        unit_system = deck_file.unit_system
        n_cells = grid.n_cells
        dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()

        missing = find_missing(
            deck_file, all_of=ROCK_REQUIRED_KEYWORDS, any_of=(ROCK_POROSITY_KEYWORDS,)
        )
        if missing:
            raise ValidationError(
                f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} required but not "
                "found in the DeckFile."
            )

        def optional(keyword: str, default: float) -> CellArray:
            data = load_cell_array(deck_file, keyword, n_cells, dtype=dtype)
            if data is None:
                return np.full(n_cells, default, dtype=dtype)
            return data

        if endpoint_scaling is None:
            endpoint_scaling = deck_file.has("ENDSCALE") or deck_file.has("JFUNC")
        if not endpoint_scaling:
            ignored = [name for name in ENDPOINT_SCALING_KEYWORDS if deck_file.has(name)]
            if ignored:
                warnings.warn(
                    f"{', '.join(f'`{name}`' for name in ignored)} "
                    f"{'is' if len(ignored) == 1 else 'are'} in the deck but end point scaling "
                    "is off (the deck has no `ENDSCALE`), so "
                    f"{'it is' if len(ignored) == 1 else 'they are'} ignored and the end points "
                    "come from the saturation function tables.",
                    category=UserWarning,
                    stacklevel=3,
                )

        def load_endpoint_array(*keywords: str) -> CellArray | None:
            # Keywords in order of preference: the deck name, then any BORES alias
            if not endpoint_scaling:
                return None
            for keyword in keywords:
                data = load_cell_array(deck_file, keyword, n_cells, dtype=dtype)
                if data is not None:
                    return data
            return None

        def fill_unset(data: CellArray, fallback: CellArray) -> CellArray:
            # A cell no record assigns is `NaN`: it takes its end-point from the table
            unset = np.isnan(data)
            if not unset.any():
                return data
            return typing.cast(
                CellArray, np.where(unset, fallback, data).astype(dtype, copy=False)
            )

        def get_saturation_endpoint(
            keywords: tuple[str, ...],
            field: str,
            table_derived: typing.Mapping[str, CellArray] | None,
        ) -> CellArray:
            fallback = (
                table_derived[field]
                if table_derived is not None
                else np.zeros(n_cells, dtype=dtype)
            )
            data = load_endpoint_array(*keywords)
            if data is not None:
                return fill_unset(data, fallback)
            return fallback

        permeability = Permeability.from_deck(deck_file, n_cells=n_cells, dtype=dtype)
        compressibility: RockCompressibilityTables | None = None
        if deck_file.has("ROCK") or deck_file.has("ROCKTAB"):
            compressibility = RockCompressibilityTables.from_deck(
                deck_file, interpolation_method=interpolation_method, dtype=dtype
            )

        table_derived_endpoints: dict[str, CellArray] | None = None
        if satfunc is not None:
            if saturation_region is None:
                saturation_region = load_region_array(deck_file, "SATNUM", n_cells)
            if saturation_region is not None:
                table_derived_endpoints = cls.get_saturation_endpoints(
                    satfunc=satfunc,
                    saturation_region=saturation_region,
                    n_cells=n_cells,
                    dtype=dtype,
                )
            else:
                warnings.warn(
                    "`satfunc` was provided but rock saturation regions (`SATNUM`) could not be determined from deck"
                    "Pass `saturation_region` or exclude `satfunc` to silence this warning",
                    category=UserWarning,
                    stacklevel=3,
                )

        connate_water_saturation = get_saturation_endpoint(
            ("SWL", "SWCON"), "connate_water_saturation", table_derived_endpoints
        )
        if table_derived_endpoints is None:
            # With no saturation functions to ask, an absent `SWCR` is the connate saturation.
            default_irreducible = connate_water_saturation.copy()
        else:
            default_irreducible = table_derived_endpoints["irreducible_water_saturation"]

        critical_water_saturation = load_endpoint_array("SWCR", "SWCRIT")
        irreducible_water_saturation = (
            default_irreducible
            if critical_water_saturation is None
            else fill_unset(critical_water_saturation, default_irreducible)
        )

        # An end point the deck leaves unset in a cell takes the value of the saturation functions:
        # the ends of the table's own axes, and with no tables no connate gas, the largest water
        # saturation of 1 and the largest gas saturation of what connate water leaves. Capillary
        # end points equal the ordinary ones.
        def load_optional_endpoint(
            keywords: tuple[str, ...], fallback: CellArray
        ) -> CellArray | None:
            data = load_endpoint_array(*keywords)
            return None if data is None else fill_unset(data, fallback)

        def table_endpoint(name: str, fallback: CellArray) -> CellArray:
            if table_derived_endpoints is None:
                return fallback
            return table_derived_endpoints[name]

        connate_gas_saturation = load_optional_endpoint(
            ("SGL",), table_endpoint("connate_gas_saturation", np.zeros(n_cells, dtype=dtype))
        )
        maximum_gas_saturation = load_optional_endpoint(
            ("SGU",),
            table_endpoint(
                "maximum_gas_saturation",
                typing.cast(
                    "CellArray", (1.0 - connate_water_saturation).astype(dtype, copy=False)
                ),
            ),
        )
        maximum_water_saturation = load_optional_endpoint(
            ("SWU",), table_endpoint("maximum_water_saturation", np.ones(n_cells, dtype=dtype))
        )
        zeros = np.zeros(n_cells, dtype=dtype)
        capillary_connate_water_saturation = load_optional_endpoint(
            ("SWLPC",), connate_water_saturation
        )
        capillary_connate_gas_saturation = load_optional_endpoint(
            ("SGLPC",), zeros if connate_gas_saturation is None else connate_gas_saturation
        )

        drainage_endpoints = None
        imbibition_endpoints = None
        if endpoint_scaling:
            from bores.reservoir.rock.scaling.drainage import DrainageEndpoints
            from bores.reservoir.rock.scaling.imbibition import ImbibitionEndpoints

            drainage_endpoints = DrainageEndpoints.from_deck(
                deck_file, n_cells=n_cells, dtype=dtype
            )
            imbibition_endpoints = ImbibitionEndpoints.from_deck(
                deck_file, n_cells=n_cells, dtype=dtype
            )

        j_function = JFunctionScaling.from_deck(deck_file)
        net_to_gross = optional("NTG", 1.0)
        return cls(
            porosity=cls.load_porosity(
                deck_file,
                grid=grid,
                net_to_gross=net_to_gross,
                dtype=dtype,
            ),
            absolute_permeability=permeability,
            net_to_gross=net_to_gross,
            compressibility=compressibility,
            pore_volume_multipliers=load_cell_array(deck_file, "MULTPV", n_cells, dtype=dtype),
            transmissibility_edits=TransmissibilityEdits.from_deck(
                deck_file, dimensions=deck_file.dimensions, unit_system=unit_system
            ),
            connate_water_saturation=connate_water_saturation,
            irreducible_water_saturation=irreducible_water_saturation,
            residual_oil_saturation_water=get_saturation_endpoint(
                ("SOWCR",), "residual_oil_saturation_water", table_derived_endpoints
            ),
            residual_oil_saturation_gas=get_saturation_endpoint(
                ("SOGCR",), "residual_oil_saturation_gas", table_derived_endpoints
            ),
            residual_gas_saturation=get_saturation_endpoint(
                ("SGCR",), "residual_gas_saturation", table_derived_endpoints
            ),
            connate_gas_saturation=connate_gas_saturation,
            maximum_gas_saturation=maximum_gas_saturation,
            maximum_water_saturation=maximum_water_saturation,
            capillary_connate_water_saturation=capillary_connate_water_saturation,
            capillary_connate_gas_saturation=capillary_connate_gas_saturation,
            j_function=j_function,
            initial_water_saturation=load_cell_array(deck_file, "SWATINIT", n_cells, dtype=dtype),
            drainage_endpoints=drainage_endpoints,
            imbibition_endpoints=imbibition_endpoints,
            endpoint_scaling=bool(endpoint_scaling) or j_function is not None,
            scale_critical_saturations=scale_critical_saturations,
            unit_system=unit_system,
        )

    def update(self, **changes: typing.Any) -> Self:
        """
        Returns a copy with the fields given changed, each as a new value or a function of the
        current one. See `bores.update`.

        :param changes: The fields to change, by name.
        :returns: The new object, or this one if nothing changes.
        :raises ValidationError: If a name is not a field that can be updated, or the result is
            not valid.
        """
        return update(self, **changes)
