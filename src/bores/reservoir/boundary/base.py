import enum
import math
import typing

from typing_extensions import Self

from bores.errors import ValidationError
from bores.types import Number, UnitConversionTable, UnitSystem

__all__ = [
    "BoundaryCondition",
    "BoundaryConditionType",
    "InitialPressureFactory",
    "require_finite",
    "require_positive",
]

InitialPressureFactory: typing.TypeAlias = typing.Callable[
    [typing.Mapping[str, typing.Any]], Number
]
"""
Callable that works out the initial pressure of an aquifer whose deck record leaves it
defaulted (`1*`), given that record.
"""


def require_finite(name: str, value: Number) -> None:
    """
    Checks that a boundary parameter is a finite number.

    :param name: The parameter's name, for the message.
    :param value: The value to check.
    :raises ValidationError: If the value is `NaN` or infinite.
    """
    if not math.isfinite(value):
        raise ValidationError(f"`{name}` must be a finite number; got {value!r}.")


def require_positive(name: str, value: Number) -> None:
    """
    Checks that a boundary parameter is a finite number above zero.

    :param name: The parameter's name, for the message.
    :param value: The value to check.
    :raises ValidationError: If the value is not above zero, or is `NaN` or infinite.
    """
    if not (math.isfinite(value) and value > 0.0):
        raise ValidationError(f"`{name}` must be a finite number above zero; got {value!r}.")


class BoundaryConditionType(enum.Enum):
    """
    Discriminator that controls how the solver uses a boundary condition's output.

    `PRESSURE`
        A prescribed pressure (psi / bar / atm / Pa depending on
        `unit_system`) at each boundary face. The solver applies a
        Dirichlet constraint: it adds `T_face * p_boundary` to the RHS
        and `T_face` to the diagonal of the flow equation for each face.

    `FLUX`
        A volumetric flow rate into the reservoir (`ft³/day` / `m³/day` /
        etc.) at each boundary face. The solver applies a Neumann source
        term: it adds the flux directly to the RHS of the cell owning the
        face. A flux of zero is a sealed (no-flow) boundary.
    """

    PRESSURE = "pressure"
    FLUX = "flux"


class FluxBasis(enum.Enum):
    """
    Defines how a `ConstantFluxBoundary` interprets its `flux` value.

    Attributes:
        `TOTAL`:
            Total flow through the region. The flux is divided among faces
            according to `face_weights`, or face area when weights are absent,
            while preserving the specified region total.
        `PER_FACE`:
            Flow rate per face, multiplied by the face's `face_weight` when
            present. The region's total therefore changes with the number of faces.
        `PER_AREA`:
            Flow rate per unit of face area, multiplied by the face area and
            `face_weight` when present. The region's total therefore follows
            the combined face area.
    """

    TOTAL = "total"
    PER_FACE = "per_face"
    PER_AREA = "per_area"


class BoundaryCondition:
    """
    Base class for every boundary-condition parameter container.

    Subclasses declare:

    - `condition_type: typing.ClassVar[BoundaryConditionType]` - static
      per concrete class, not computed per instance.
    - `unit_system: UnitSystem` field.
    - `convert` method: returns a unit-rescaled copy.

    **Unit system contract**

    Every concrete subclass that carries dimensional parameters (pressures,
    rates, permeabilities) must implement the `SupportsUnitSystem` protocol.
    """

    unit_system: UnitSystem
    condition_type: typing.ClassVar[BoundaryConditionType]

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        raise NotImplementedError
