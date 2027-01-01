import enum
import os
import typing
from typing import TypeAlias

import attrs
import numpy as np
import numpy.typing as npt
from typing_extensions import Self, TypedDict

__all__ = [
    "AnyDimension",
    "Array1D",
    "ArrayLike",
    "CapillaryPressures",
    "Coordinates",
    "FiveDimensions",
    "FluidPhase",
    "Interpolator",
    "MiscibilityModel",
    "MixingRuleFunc",
    "NDimension",
    "OneDimension",
    "OneDimensionalGrid",
    "Orientation",
    "PhaseValues",
    "Phases",
    "RelPermHysteresisModel",
    "RelativePermeabilities",
    "ThreeDimensionalGrid",
    "ThreeDimensions",
    "TwoDimensionalGrid",
    "TwoDimensions",
    "UnitSystem",
    "WellFluidType",
    "Wettability",
]

T = typing.TypeVar("T")
Tco = typing.TypeVar("Tco", covariant=True)
S = typing.TypeVar("S")
P = typing.ParamSpec("P")
R = typing.TypeVar("R")
ScalarT = typing.TypeVar("ScalarT", bound=np.generic)


class UnitSystem(enum.Enum):
    """
    Declared unit system.

    Systems follow the usual deck conventions:

    ```
    =========  =======  ======  =======  =========  =======  ========  ========
    System     Length   Area    Volume   Perm.     Press.  Temp.    Rates (/day)
    =========  =======  ======  =======  =========  =======  ========  ========
    FIELD      ft       ft²     ft³      mD         psi      °F        STB/SCF
    METRIC     m        m²      m³       mD         bar      °C        Sm³
    LAB        cm       cm²     cm³      mD         atm      °C        cm³ or cc
    SI         m        m²      m³       m²         Pa       K         m³
    =========  =======  ======  =======  =========  =======  ========  ========
    ```
    """

    FIELD = "field"
    """Oilfield units (ft, ft², ft³, mD, psi, °F)."""

    METRIC = "metric"
    """Metric deck units (m, m², m³, mD, bar, °C)."""

    LAB = "lab"
    """Laboratory units (cm, cm², cm³, mD, atm, °C)."""

    SI = "si"
    """SI units (m, m², m³, m², Pa, K)."""

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


NDimension = typing.TypeVar("NDimension", bound=tuple[int, ...])
"""A tuple describing the dimensional shape of an array."""

Coordinates = typing.TypeVar("Coordinates", bound=tuple[int, ...])
"""A tuple of integer indices identifying a location in an array."""

AnyDimension: TypeAlias = tuple[int, ...]
"""Any number of dimensions, for arrays whose shape is not tied to that of an input"""
ThreeDimensions: TypeAlias = tuple[int, int, int]
"""3D indices"""
TwoDimensions: TypeAlias = tuple[int, int]
"""2D indices"""
OneDimension: TypeAlias = tuple[int]
"""1D index"""
FiveDimensions: TypeAlias = tuple[int, int, int, int, int]
"""5D index"""

Integer: TypeAlias = int | np.integer
"""A Python or NumPy integer value."""

Float: TypeAlias = float | np.floating
"""A Python or NumPy floating-point value."""

Number: TypeAlias = int | float | np.floating | np.integer
"""A Python or NumPy integer or floating-point value."""

Boolean: TypeAlias = bool | np.bool_
"""A Python or NumPy boolean value."""

FloatArray: TypeAlias = np.ndarray[NDimension, np.dtype[np.floating]]
"""A NumPy array with a parametrizable shape containing floating-point values."""

IntArray: TypeAlias = np.ndarray[NDimension, np.dtype[np.integer]]
"""A NumPy array with a parametrizable shape containing integer values."""

NumberArray: TypeAlias = FloatArray[NDimension] | IntArray[NDimension]
"""A NumPy array containing integer or floating-point values."""

BooleanArray: TypeAlias = np.ndarray[NDimension, np.dtype[np.bool_]]
"""A NumPy array with a parametrizable shape containing boolean values."""

IntOrArray: TypeAlias = Integer | IntArray[NDimension]
"""An integer scalar or an integer NumPy array."""

FloatOrArray: TypeAlias = Float | FloatArray[NDimension]
"""A floating-point scalar or a floating-point NumPy array."""

NumberOrArray: TypeAlias = Number | FloatArray[NDimension] | IntArray[NDimension]
"""A numeric scalar or a NumPy array containing numeric values."""

Array1D: TypeAlias = np.ndarray[OneDimension, np.dtype[ScalarT]]
"""A one-dimensional array of one scalar type, `Array1D[np.bool_]` for example."""


CellArray: typing.TypeAlias = NumberArray[OneDimension]
"""Shape (n_cells,) per-cell integer or floating array."""

IntCellArray: typing.TypeAlias = IntArray[OneDimension]
"""Shape (n_cells,) per-cell integer array."""

BooleanCellArray: typing.TypeAlias = BooleanArray[OneDimension]
"""Shape (n_cells,) per-cell boolean array."""


NDimensionalGrid: TypeAlias = np.ndarray[NDimension, np.dtype[np.floating]]
"""NumPy array of floating-point values with a parametrizable number of dimensions."""
ThreeDimensionalGrid = NDimensionalGrid[ThreeDimensions]
"""3D grid type for simulation data, represented as a 3D NumPy array of `float`s"""
TwoDimensionalGrid = NDimensionalGrid[TwoDimensions]
"""2D grid type for simulation data, represented as a 2D NumPy array of `float`s"""
OneDimensionalGrid = NDimensionalGrid[OneDimension]
"""1D grid type for simulation data, represented as a 1D NumPy array of `float`s"""


TableQuery = NumberOrArray[NDimension] | npt.ArrayLike
"""Scalar or array-like value used to query a table."""
TableResult = NumberOrArray[NDimension]
"""Scalar or array result produced by a table lookup or interpolation."""
InterpolationMethod = typing.Literal["linear", "cubic"]
"""Supported interpolation methods for table lookup."""

PVTExtrapolation = typing.Literal["linear", "hold"]
"""
What a linear PVT table does outside its pressures: `"linear"` continues it in a straight line
from its two end rows, `"hold"` keeps the end values.
"""


class Orientation(enum.Enum):
    """
    Enum representing directional orientation in a 2D/3D simulation.
    """

    X = "x"
    """X-axis orientation."""

    Y = "y"
    """Y-axis orientation."""

    Z = "z"
    """Z-axis orientation."""

    UNSET = "unset"
    """Unspecified orientation."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


class RelPermHysteresisModel(enum.Enum):
    """Construction used for the scanning curves of relative permeability hysteresis."""

    NONE = "none"
    """No relative permeability hysteresis: every cell stays on its drainage curves."""

    CARLSON = "carlson"
    """Carlson's scanning curves for the non-wetting phase, which is the default of a deck."""

    KILLOUGH = "killough"
    """
    Killough's scanning curves: the non-wetting phase scans along its imbibition curve, stretched to
    the trapped saturation, and the wetting phase has a scheme of its own.
    """

    KILLOUGH_BLENDED = "killough_blended"
    """
    Killough-style scanning where every phase is a weighted blend between its drainage and
    imbibition curves, with the weight set by how far the saturation has moved between the reversal
    and the end of the scanning range. It is not reachable from `EHYSTR`, only by choosing it
    explicitly.
    """

    def __str__(self) -> str:
        return self.value


class FluidPhase(enum.Enum):
    """Enum representing the phase of the fluid in the reservoir."""

    WATER = "water"
    GAS = "gas"
    DISSOLVED_GAS = "disgas"
    OIL = "oil"
    LIQUID_OIL = "liq"
    VAPOURIZED_OIL = "vapoil"

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
            if lowered == "wat":
                return cls("water")
        return None


FrictionMethod = typing.Literal["simplified", "colebrook"]
"""
Supported method for calculating friction loss.

``"simplified"`` uses the simplified friction model, while ``"colebrook"``
uses the Colebrook friction model.
"""


class Side(enum.Enum):
    """
    One of the six axis-aligned flanks of a grid's bounding box/domain
    boundary, classified by dominant outward-normal axis and sign.

    `WEST`/`EAST`: the X axis (negative / positive outward normal).
    `SOUTH`/`NORTH`: the Y axis (negative / positive).
    `TOP`/`BOTTOM`: the Z axis. Depth increases downward throughout BORES
    (positive-down convention), so `TOP` is the shallowest (min-Z, negative
    outward normal) flank and `BOTTOM` is the deepest (max-Z, positive
    outward normal) flank.
    """

    WEST = "west"
    """The west-facing flank (negative X outward normal)."""

    EAST = "east"
    """The east-facing flank (positive X outward normal)."""

    SOUTH = "south"
    """The south-facing flank (negative Y outward normal)."""

    NORTH = "north"
    """The north-facing flank (positive Y outward normal)."""

    TOP = "top"
    """The shallowest, top-facing flank (minimum Z)."""

    BOTTOM = "bottom"
    """The deepest, bottom-facing flank (maximum Z)."""

    def __str__(self) -> str:
        return self.value

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        lowered = str(value).lower()
        for member in cls:
            if member.value == lowered:
                return member
        return None


WellFluidType = typing.Literal["water", "oil", "gas"]
"""Types of fluids that can be injected in the simulation"""

MiscibilityModel = typing.Literal["immiscible", "todd-longstaff"]
"""Miscibility models for fluid interactions in the simulation"""

Spacing = typing.Literal["cosine", "linear"]
"""
Spacing methods for distributing points along a grid axis.

- `"cosine"`: Cosine spacing
- `"linear"`: Uniform linear spacing
"""


class ArrayLike(typing.Protocol[Tco]):
    """
    Protocol for an array-like object that supports
    basic operations like length, indexing, iteration, and containment checks.
    """

    def __len__(self) -> int:
        """Returns the length of the array-like object."""
        ...

    def __getitem__(self, index: int, /) -> Tco:
        """Returns the item at the specified index."""
        ...

    def __iter__(self) -> typing.Iterator[Tco]:
        """Returns an iterator over the items in the array-like object."""
        ...

    def __contains__(self, obj: typing.Any, /) -> bool:
        """Checks if the object is in the array-like object."""
        ...


Interpolator = typing.Callable[[Number], Number]
"""A one-dimensional interpolation function that maps a `Number` to a `Number`."""


PreconditionerStr = typing.Literal["cpr", "amg", "block_ilu0", "block_jacobi"]
"""
Name of a preconditioner of the linear solver: `"cpr"` (the constrained pressure residual
preconditioner), `"amg"` (multigrid on the coupled system), `"block_ilu0"` or `"block_jacobi"`.
"""

SolverStr = typing.Literal["auto", "bicgstab", "fgmres", "gmres", "gcrot", "idrs", "direct"]
"""
Name of a linear solver: `"bicgstab"`, `"fgmres"`, `"gmres"`, `"gcrot"`, `"idrs"` or `"direct"`,
or `"auto"`, which `NewtonOptions.linear_solver` takes to mean the solvers of `AUTOMATIC_SOLVERS`
for each preconditioner.
"""

ScalingStr = typing.Literal["row", "column", "diagonal"]
"""Name of a scaling of the linear system: `"row"`, `"column"` or `"diagonal"`."""

LinearScaling = typing.Literal[False] | ScalingStr | tuple[ScalingStr, ...]
"""The scaling of the linear system: `False` for none, a name, or names applied in order."""

AMGSmootherStr = typing.Literal["gauss_seidel", "jacobi"]
"""Name of the smoother of a multigrid cycle."""

AMGCycleStr = typing.Literal["v", "k"]
"""Name of a multigrid cycle: the V-cycle `"v"` or the K-cycle `"k"`."""


class MixingRuleFunc(typing.Protocol):
    """
    Protocol for a mixing rule function that combines two-phase oil relative
    permeabilities into a three-phase estimate.

    `kro_w`, `kro_g` and `kr_max` must be on the same scale, and a rule must be
    positively homogeneous in them. A rule should honor the two-phase limits: `kro = kro_w`
    with no gas, `kro = kro_g` at connate water, and `kro = kr_max` for both.

    Parameters that a simple rule does not need can simply be ignored in the implementation.
    """

    def __call__(
        self,
        *,
        kro_w: NumberOrArray[NDimension],
        kro_g: NumberOrArray[NDimension],
        krw: NumberOrArray[NDimension],
        krg: NumberOrArray[NDimension],
        kr_max: NumberOrArray[NDimension],
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        irreducible_water_saturation: NumberOrArray[NDimension],
        residual_oil_saturation_water: NumberOrArray[NDimension],
        residual_oil_saturation_gas: NumberOrArray[NDimension],
    ) -> NumberOrArray[NDimension]:
        """
        Computes the three-phase oil relative permeability.

        :param kro_w: Two-phase oil relative permeability from the oil-water
            table at the current water saturation.
        :param kro_g: Two-phase oil relative permeability from the gas-oil
            table at the current gas (or oil) saturation.
        :param krw: Two-phase water relative permeability from the oil-water
            table at the current water saturation.
        :param krg: Two-phase gas relative permeability from the gas-oil
            table at the current gas saturation.
        :param kr_max: Usually oil relative permeability at connate water
            saturation (kro at Sw=swc, Sg=0).
        :param water_saturation: Current water saturation.
        :param oil_saturation: Current oil saturation.
        :param gas_saturation: Current gas saturation.
        :param irreducible_water_saturation: Connate/irreducible water saturation
            (`swc`).
        :param residual_oil_saturation_water: Residual oil saturation to water flood
            (`sorw`).
        :param residual_oil_saturation_gas: Residual oil saturation to gas flood
            (`sorg`).
        :return: Three-phase oil relative permeability.
        """
        ...


class MixingRulePartialDerivatives(TypedDict):
    """
    The seven partial derivatives of a three-phase oil relative permeability
    mixing rule with respect to each of its seven saturation-dependent
    arguments.

    The mixing rule signature is:

        kro = rule(kro_w, kro_g, krw, krg, kr_max,
                   water_saturation, oil_saturation, gas_saturation,
                   irreducible_water_saturation,
                   residual_oil_saturation_water,
                   residual_oil_saturation_gas)

    The derivatives here are taken with respect to the *inputs that vary
    with saturation* in a way that is explicit in the mixing rule itself.
    The chain-rule terms through `kro_w`, `kro_g`, `krw`, and `krg`
    back to physical saturations are assembled at the call site in the table
    derivative methods.

    Fields:

    dkro_dkro_w :
        ∂kro / ∂kro_w  - sensitivity to the oil-water two-phase oil kr.
    dkro_dkro_g :
        ∂kro / ∂kro_g  - sensitivity to the gas-oil two-phase oil kr.
    dkro_dkrw :
        ∂kro / ∂krw  - sensitivity to the two-phase water kr.
        Zero for rules that do not use `krw` directly (most simple rules).
    dkro_dkrg :
        ∂kro / ∂krg  - sensitivity to the two-phase gas kr.
        Zero for rules that do not use `krg` directly (most simple rules).
    dkro_dsw_explicit :
        ∂kro / ∂Sw  through the explicit water-saturation argument of the
        mixing rule (e.g. the saturation weights in `baker_linear_rule`).
        Zero for rules that do not depend directly on saturation.
    dkro_dso_explicit :
        ∂kro / ∂So  through the explicit oil-saturation argument.
    dkro_dsg_explicit :
        ∂kro / ∂Sg  through the explicit gas-saturation argument.
    """

    dkro_dkro_w: NumberOrArray[AnyDimension]
    """Partial derivative of three-phase oil relative permeability with respect to the oil-water two-phase oil relative permeability, ∂kro/∂kro_w."""

    dkro_dkro_g: NumberOrArray[AnyDimension]
    """Partial derivative of three-phase oil relative permeability with respect to the gas-oil two-phase oil relative permeability, ∂kro/∂kro_g."""

    dkro_dkrw: NumberOrArray[AnyDimension]
    """Explicit partial derivative of three-phase oil relative permeability with respect to the two-phase water relative permeability, ∂kro/∂krw. Zero for rules that do not use krw directly."""

    dkro_dkrg: NumberOrArray[AnyDimension]
    """Explicit partial derivative of three-phase oil relative permeability with respect to the two-phase gas relative permeability, ∂kro/∂krg. Zero for rules that do not use krg directly."""

    dkro_dsw_explicit: NumberOrArray[AnyDimension]
    """Explicit partial derivative of three-phase oil relative permeability with respect to water saturation, ∂kro/∂Sw. This excludes chain-rule terms through kro_w or krw."""

    dkro_dso_explicit: NumberOrArray[AnyDimension]
    """Explicit partial derivative of three-phase oil relative permeability with respect to oil saturation, ∂kro/∂So. This excludes chain-rule terms through kro_w, kro_g, krw, or krg."""

    dkro_dsg_explicit: NumberOrArray[AnyDimension]
    """Explicit partial derivative of three-phase oil relative permeability with respect to gas saturation, ∂kro/∂Sg. This excludes chain-rule terms through kro_g or krg."""


class MixingRuleDFunc(typing.Protocol):
    """
    Protocol for a mixing rule partial derivatives function.
    """

    def __call__(
        self,
        *,
        kro_w: NumberOrArray[NDimension],
        kro_g: NumberOrArray[NDimension],
        krw: NumberOrArray[NDimension],
        krg: NumberOrArray[NDimension],
        kr_max: NumberOrArray[NDimension],
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        irreducible_water_saturation: NumberOrArray[NDimension],
        residual_oil_saturation_water: NumberOrArray[NDimension],
        residual_oil_saturation_gas: NumberOrArray[NDimension],
    ) -> (
        MixingRulePartialDerivatives
        | tuple[
            NumberOrArray[NDimension],
            NumberOrArray[NDimension],
            NumberOrArray[NDimension],
            NumberOrArray[NDimension],
            NumberOrArray[NDimension],
            NumberOrArray[NDimension],
            NumberOrArray[NDimension],
        ]
    ):
        """
        Returns the seven partial derivatives of the mixing rule.

        The tuple order (when not returning a `MixingRulePartialDerivatives` dict) is:

        `(dkro_dkro_w, dkro_dkro_g, dkro_dkrw, dkro_dkrg,
           dkro_dsw_explicit, dkro_dso_explicit, dkro_dsg_explicit)`

        :param kro_w: Two-phase oil kr from oil-water table.
        :param kro_g: Two-phase oil kr from gas-oil table.
        :param krw: Two-phase water kr from oil-water table.
        :param krg: Two-phase gas kr from gas-oil table.
        :param kr_max: Oil kr at connate water (normalization reference).
        :param water_saturation: Current water saturation.
        :param oil_saturation: Current oil saturation.
        :param gas_saturation: Current gas saturation.
        :param irreducible_water_saturation: Connate/irreducible water saturation
            (`swc`).
        :param residual_oil_saturation_water: Residual oil saturation to water flood
            (`sorw`).
        :param residual_oil_saturation_gas: Residual oil saturation to gas flood
            (`sorg`).
        :return: The seven partial derivatives, either as a
            `MixingRulePartialDerivatives` dict or a 7-tuple.
        """
        ...


class PhaseValues(typing.NamedTuple):
    """A value for each of the three fluid phases."""

    oil: Number
    """The value for the oil phase."""

    water: Number
    """The value for the water phase."""

    gas: Number
    """The value for the gas phase."""


class FieldDict(dict[str, typing.Any]):
    """
    A dictionary that also gives its keys as attributes, so a result reads `result.oil` as well as
    `result["oil"]`. It is a plain `dict` otherwise.
    """

    __slots__ = ()

    def __getattr__(self, name: str) -> typing.Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class RelativePermeabilities(FieldDict):
    """Dictionary holding relative permeabilities for different phases."""

    water: NumberOrArray
    """Relative permeability of the water phase."""

    oil: NumberOrArray
    """Relative permeability of the oil phase."""

    gas: NumberOrArray
    """Relative permeability of the gas phase."""

    def __init__(
        self,
        *,
        water: NumberOrArray[AnyDimension],
        oil: NumberOrArray[AnyDimension],
        gas: NumberOrArray[AnyDimension],
    ) -> None:
        super().__init__(water=water, oil=oil, gas=gas)


class RelativePermeabilityDerivatives(FieldDict):
    """Dictionary holding derivatives of relative permeabilities with respect to saturation."""

    # w.r.t water
    dkrw_dsw: NumberOrArray[AnyDimension]
    """Derivative of water relative permeability with respect to water saturation."""

    dkro_dsw: NumberOrArray[AnyDimension]
    """Derivative of oil relative permeability with respect to water saturation."""

    dkrg_dsw: NumberOrArray[AnyDimension]
    """Derivative of gas relative permeability with respect to water saturation."""

    # w.r.t oil
    dkrw_dso: NumberOrArray[AnyDimension]
    """Derivative of water relative permeability with respect to oil saturation."""

    dkro_dso: NumberOrArray[AnyDimension]
    """Derivative of oil relative permeability with respect to oil saturation."""

    dkrg_dso: NumberOrArray[AnyDimension]
    """Derivative of gas relative permeability with respect to oil saturation."""

    # w.r.t gas
    dkrw_dsg: NumberOrArray[AnyDimension]
    """Derivative of water relative permeability with respect to gas saturation."""

    dkro_dsg: NumberOrArray[AnyDimension]
    """Derivative of oil relative permeability with respect to gas saturation."""

    dkrg_dsg: NumberOrArray[AnyDimension]
    """Derivative of gas relative permeability with respect to gas saturation."""

    def __init__(
        self,
        *,
        dkrw_dsw: NumberOrArray[AnyDimension],
        dkro_dsw: NumberOrArray[AnyDimension],
        dkrg_dsw: NumberOrArray[AnyDimension],
        dkrw_dso: NumberOrArray[AnyDimension],
        dkro_dso: NumberOrArray[AnyDimension],
        dkrg_dso: NumberOrArray[AnyDimension],
        dkrw_dsg: NumberOrArray[AnyDimension],
        dkro_dsg: NumberOrArray[AnyDimension],
        dkrg_dsg: NumberOrArray[AnyDimension],
    ) -> None:
        super().__init__(
            dkrw_dsw=dkrw_dsw,
            dkro_dsw=dkro_dsw,
            dkrg_dsw=dkrg_dsw,
            dkrw_dso=dkrw_dso,
            dkro_dso=dkro_dso,
            dkrg_dso=dkrg_dso,
            dkrw_dsg=dkrw_dsg,
            dkro_dsg=dkro_dsg,
            dkrg_dsg=dkrg_dsg,
        )


class CapillaryPressures(FieldDict):
    """
    Capillary pressures of the phase pairs.

    A model with oil uses `oil_water` and `gas_oil`, and the gas-water capillary pressure is their
    sum. A model with gas and water and no oil uses `gas_water` and leaves the other two at zero.
    """

    oil_water: NumberOrArray[AnyDimension]
    """Oil-water capillary pressure, Pcow = Po - Pw."""

    gas_oil: NumberOrArray[AnyDimension]
    """Gas-oil capillary pressure, Pcgo = Pg - Po."""

    gas_water: NumberOrArray[AnyDimension]
    """Gas-water capillary pressure, Pcgw = Pg - Pw, for a model with no oil. Zero otherwise."""

    def __init__(
        self,
        *,
        oil_water: NumberOrArray[AnyDimension],
        gas_oil: NumberOrArray[AnyDimension],
        gas_water: NumberOrArray[AnyDimension],
    ) -> None:
        super().__init__(oil_water=oil_water, gas_oil=gas_oil, gas_water=gas_water)


class CapillaryPressureDerivatives(FieldDict):
    """Derivatives of the capillary pressures of the phase pairs with respect to saturation."""

    dpcow_dsw: NumberOrArray[AnyDimension]
    """Derivative of the oil-water capillary pressure with respect to water saturation."""

    dpcow_dso: NumberOrArray[AnyDimension]
    """Derivative of the oil-water capillary pressure with respect to oil saturation."""

    dpcgo_dsg: NumberOrArray[AnyDimension]
    """Derivative of the gas-oil capillary pressure with respect to gas saturation."""

    dpcgo_dso: NumberOrArray[AnyDimension]
    """Derivative of the gas-oil capillary pressure with respect to oil saturation."""

    dpcgw_dsg: NumberOrArray[AnyDimension]
    """
    Total derivative of the gas-water capillary pressure with respect to gas saturation along
    `Sw = 1 - Sg`, for a model with no oil, so `dPcgw/dSw = -dpcgw_dsg`. Zero otherwise.
    """

    def __init__(
        self,
        *,
        dpcow_dsw: NumberOrArray[AnyDimension],
        dpcow_dso: NumberOrArray[AnyDimension],
        dpcgo_dsg: NumberOrArray[AnyDimension],
        dpcgo_dso: NumberOrArray[AnyDimension],
        dpcgw_dsg: NumberOrArray[AnyDimension],
    ) -> None:
        super().__init__(
            dpcow_dsw=dpcow_dsw,
            dpcow_dso=dpcow_dso,
            dpcgo_dsg=dpcgo_dsg,
            dpcgo_dso=dpcgo_dso,
            dpcgw_dsg=dpcgw_dsg,
        )


class Wettability(enum.Enum):
    """Wettability type of the reservoir rock."""

    WATER_WET = "water_wet"
    """Water is the wetting phase, preferentially coating the rock surface."""

    OIL_WET = "oil_wet"
    """Oil is the wetting phase, preferentially coating the rock surface."""

    MIXED_WET = "mixed_wet"
    """The rock surface has regions with both water-wet and oil-wet behavior."""

    def __str__(self) -> str:
        return self.value


Kcon = typing.TypeVar("Kcon", contravariant=True)
Vcon = typing.TypeVar("Vcon", contravariant=True)


ZFactorMethod = typing.Literal["papay", "hall-yarborough", "dak"]
"""
Methods for calculating the gas compressibility factor (Z-factor).

- `papay`: Papay correlation.
- `hall-yarborough`: Hall-Yarborough correlation.
- `dak`: Dranchuk-Abou-Kassem correlation.
"""

GridIntersectionMethod = typing.Literal["aabb", "exact"]
"""
Methods for testing intersections between grid elements.

- `aabb`: Axis-aligned bounding-box test.
- `exact`: Exact geometric intersection test.
"""


class UnitConversionFactors(TypedDict):
    """
    Multiplicative conversion factors from one `UnitSystem` to another.

    Every factor converts a value expressed in the source unit system into
    the corresponding value in the target unit system by simple multiplication.
    Temperature is the only exception, requiring both a multiplicative factor
    and an additive offset:

        T_target = T_source * temperature + temperature_offset

    All factors are dimensionless ratios; negative values are never valid.
    """

    # Fundamental units

    pressure: Number
    """
    Pressure conversion factor.

    FIELD : psi
    METRIC: bar
    LAB   : atm
    SI    : Pa
    """

    length: Number
    """
    Length conversion factor.

    FIELD : ft
    METRIC: m
    LAB   : cm
    SI    : m
    """

    area: Number
    """
    Area conversion factor (= length²).

    FIELD : ft²
    METRIC: m²
    LAB   : cm²
    SI    : m²
    """

    volume: Number
    """
    Reservoir (in-situ) volume conversion factor (= length³).

    FIELD : ft³  (reservoir cubic feet)
    METRIC: m³   (reservoir cubic metres)
    LAB   : cm³  (reservoir cubic centimetres)
    SI    : m³   (reservoir cubic metres)
    """

    time: Number
    """
    Time conversion factor.

    FIELD : day
    METRIC: day
    LAB   : hour
    SI    : second
    """

    mass: Number
    """
    Mass conversion factor.

    FIELD : lbm
    METRIC: kg
    LAB   : g
    SI    : kg
    """

    temperature: Number
    """
    Multiplicative temperature conversion factor.

    Applied as: `T_target = T_source * temperature + temperature_offset`.
    """

    temperature_offset: Number
    """
    Additive temperature conversion offset (in target units).

    Applied after the multiplicative factor:
    `T_target = T_source * temperature + temperature_offset`.
    """

    # Derived units

    density: Number
    """
    Density conversion factor (= mass / volume = mass / length³).

    FIELD : lbm/ft³
    METRIC: kg/m³
    LAB   : g/cm³
    SI    : kg/m³
    """

    viscosity: Number
    """
    Dynamic viscosity conversion factor.

    FIELD : cP
    METRIC: cP
    LAB   : cP
    SI    : Pa·s
    """

    permeability: Number
    """
    Permeability conversion factor.

    FIELD : mD
    METRIC: mD
    LAB   : mD
    SI    : m²
    """

    compressibility: Number
    """
    Compressibility conversion factor (= 1 / pressure).

    FIELD : 1/psi
    METRIC: 1/bar
    LAB   : 1/atm
    SI    : 1/Pa
    """

    # Surface volumes

    liquid_surface_volume: Number
    """
    Surface liquid volume conversion factor.

    FIELD : STB  (stock-tank barrel)
    METRIC: Sm³  (standard cubic metre)
    LAB   : scc  (standard cubic centimetre)
    SI    : Sm³
    """

    gas_surface_volume: Number
    """
    Surface gas volume conversion factor.

    FIELD : SCF  (standard cubic foot)
    METRIC: Sm³
    LAB   : scc
    SI    : Sm³
    """

    # Reservoir-volume ratios (formation volume factors)

    liquid_fvf: Number
    """
    Liquid formation volume factor conversion factor.

    Converts the ratio reservoir-volume / surface-volume:

    FIELD  -> METRIC: rb/STB  -> rm³/Sm³  (ratio stays 1.0 since both sides
                                          use the same volume system)
    FIELD  -> LAB:   rb/STB  -> rcc/scc
    FIELD  -> SI:    rb/STB  -> rm³/Sm³
    """

    gas_fvf: Number
    """
    Gas formation volume factor conversion factor.

    Converts the ratio reservoir-volume / surface-volume:

    FIELD  -> METRIC: rcf/SCF -> rm³/Sm³
    FIELD  -> LAB:   rcf/SCF -> rcc/scc
    FIELD  -> SI:    rcf/SCF -> rm³/Sm³
    """

    # Solution ratios

    gas_oil_ratio: Number
    """
    Solution gas-oil ratio (GOR) conversion factor.

    FIELD : SCF/STB
    METRIC: Sm³/Sm³
    LAB   : scc/scc
    SI    : Sm³/Sm³
    """

    oil_gas_ratio: Number
    """
    Vaporised oil ratio (OGR / Rv) conversion factor.

    FIELD : STB/SCF
    METRIC: Sm³/Sm³
    LAB   : scc/scc
    SI    : Sm³/Sm³
    """

    # Flow rates

    liquid_surface_rate: Number
    """
    Surface liquid volumetric flow rate conversion factor.

    FIELD : STB/day
    METRIC: Sm³/day
    LAB   : scc/hour
    SI    : Sm³/second
    """

    gas_surface_rate: Number
    """
    Surface gas volumetric flow rate conversion factor.

    FIELD : SCF/day
    METRIC: Sm³/day
    LAB   : scc/hour
    SI    : Sm³/second
    """

    reservoir_rate: Number
    """
    Reservoir (in-situ) volumetric flow rate conversion factor.

    FIELD : ft³/day
    METRIC: m³/day
    LAB   : cm³/hour
    SI    : m³/second
    """


UnitConversionTable = dict[tuple[UnitSystem, UnitSystem], UnitConversionFactors]
"""Mapping of unit system pairs `(from, target)` to unit conversion factors"""


class SupportsUnitSystem(typing.Protocol):
    """Protocol defining `UnitSystem` support."""

    unit_system: UnitSystem

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self: ...


PathOrStr = str | os.PathLike
TextOrPath = str | bytes | os.PathLike


@attrs.frozen(kw_only=True, slots=True)
class Phases:
    """
    The fluid phases a model has and the components that can move between them.

    This describes the model, whatever it was built from. Which tables or keywords carry each
    phase's properties is not part of it.

    The phases are required. Every exchange of components between them is off unless it is
    switched on, as in a deck without its keyword.
    """

    oil: Boolean
    """Whether the model has an oil phase."""

    water: Boolean
    """Whether the model has a water (aqueous) phase."""

    gas: Boolean
    """Whether the model has a gas phase."""

    dissolved_gas_in_oil: Boolean = False
    """Whether gas can dissolve in the oil phase (`DISGAS` in a model with oil)."""

    vaporized_oil: Boolean = False
    """Whether oil can vaporize into the gas phase (`VAPOIL`)."""

    dissolved_gas_in_water: Boolean = False
    """Whether gas can dissolve in the water phase (`DISGASW`, or `DISGAS` in a CO2 storage deck)."""

    vaporized_water: Boolean = False
    """Whether water can vaporize into the gas phase (`VAPWAT`)."""

    co2_storage: Boolean = False
    """Whether the model is CO2 storage in brine, whose fluid properties are computed rather than tabulated."""

    @property
    def phases(self) -> tuple[FluidPhase, ...]:
        """Returns the active phases in the order oil, water, gas."""
        active: list[FluidPhase] = []
        if self.oil:
            active.append(FluidPhase.OIL)
        if self.water:
            active.append(FluidPhase.WATER)
        if self.gas:
            active.append(FluidPhase.GAS)
        return tuple(active)

    @property
    def phase_count(self) -> Integer:
        """Returns how many phases the model has."""
        return int(self.oil) + int(self.water) + int(self.gas)

    @property
    def is_three_phase(self) -> Boolean:
        """Checks whether the model has oil, water and gas."""
        return self.oil and self.water and self.gas

    @property
    def is_gas_water(self) -> Boolean:
        """Checks whether the model has gas and water and no oil."""
        return self.gas and self.water and not self.oil

    @property
    def is_single_phase(self) -> Boolean:
        """Checks whether the model has only one phase."""
        return self.phase_count == 1

    @property
    def reference_phase(self) -> FluidPhase:
        """
        Returns the phase whose pressure `ReservoirState.pressure` holds.

        It is oil when the model has an oil phase, and water otherwise. Water is present in every
        cell of a model without oil, so the reference never has to change from one cell to the
        next. The other phase pressures follow from it and the capillary pressures.
        """
        if self.oil:
            return FluidPhase.OIL
        return FluidPhase.WATER
