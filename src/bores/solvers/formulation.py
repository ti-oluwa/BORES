"""
What a fully implicit black-oil system solves for: its components, the (component, phase) pairs
that carry them, the primary variables of each cell and the meaning of the variable that switches.

**Variables.** A cell has up to three: the reference-phase pressure `p`, the water saturation
`Sw`, and a third, `X`, that is the gas saturation while gas is present and otherwise the
dissolved or vaporized ratio that stands in for it. The `VariableTag` of a cell says which. A
tag has one meaning in every phase system, so a kernel branches on the tag alone.

**Columns of `x`.** Compact, with no unused column: `p` is column 0, then `Sw` when the system has
water and another phase, then `X` when there is a third unknown. A gas-water system has `p` and
`X` only, because `Sw = 1 - Sg` while gas is free and `Sw` stays free when it is not.

**Reference state.** The first release of the solver refuses what it cannot yet solve (vaporized
water, miscibility, oil and gas without water) instead of solving it wrongly.
"""

import enum
import typing
import warnings

import numba
import numpy as np

from bores.errors import ValidationError
from bores.simulation.options import PhysicsOptions
from bores.types import (
    BooleanArray,
    FluidPhase,
    IntArray,
    Integer,
    OneDimension,
    Phases,
    TwoDimensions,
)

__all__ = [
    "Formulation",
    "PhaseSystem",
    "VariableTag",
    "build_phase_system",
    "regime_flags_from_tag",
]


class Formulation(enum.Enum):
    """How the equations are discretized in time."""

    FULLY_IMPLICIT = "implicit"
    """Every cell's pressure, saturation and switching variable are solved together."""

    IMPES = "impes"
    """Reserved. The explicit-saturation scheme is not part of the implicit solver."""


class VariableTag(enum.IntEnum):
    """What the third unknown `X` of a cell is. Stored as int8."""

    SATURATED = 0
    """`X` is the gas saturation `Sg`. Also the tag of every cell that cannot switch."""

    UNDERSATURATED_OIL = 1
    """`X` is the solution gas-oil ratio `Rs`, and there is no free gas."""

    UNDERSATURATED_GAS = 2
    """`X` is the vaporized oil-gas ratio `Rv`, and there is no mobile oil."""

    UNDERSATURATED_WATER = 3
    """`X` is the dissolved gas ratio in water `Rsw`, in a gas-water system with no free gas."""


COMPONENT_OIL = 0
COMPONENT_WATER = 1
COMPONENT_GAS = 2
"""Position of each component in oil, water, gas order, whatever of them a system has."""

FULL_ORDER = (FluidPhase.OIL, FluidPhase.WATER, FluidPhase.GAS)

PAIR_ORDER = (
    (COMPONENT_WATER, COMPONENT_WATER),
    (COMPONENT_GAS, COMPONENT_WATER),
    (COMPONENT_OIL, COMPONENT_OIL),
    (COMPONENT_GAS, COMPONENT_OIL),
    (COMPONENT_GAS, COMPONENT_GAS),
    (COMPONENT_OIL, COMPONENT_GAS),
)
"""(component, phase) pairs in the order `ww, gw, oo, go, gg, og`."""


class PhaseSystem(typing.NamedTuple):
    """The components, pairs and variables of one black-oil system."""

    components: tuple[FluidPhase, ...]
    """The components the system balances, in the order oil, water, gas, over what exists."""

    component_row: IntArray[OneDimension]
    """Shape `(3,)`, int8. Position of oil, water and gas among `components`, `-1` where absent."""

    n_components: Integer
    """How many balances each cell has."""

    n_variables: Integer
    """How many unknowns each cell has. Equal to `n_components`."""

    water_column: Integer
    """Column of `x` that holds `Sw`, or `-1` when `Sw` is not a primary variable."""

    switch_column: Integer
    """Column of `x` that holds the third unknown `X`, or `-1` when there is none."""

    pairs: IntArray[TwoDimensions]
    """Shape `(n_pairs, 2)`, int8. The (component, phase) pairs that carry mass, in `PAIR_ORDER`."""

    allowed_tags: tuple[VariableTag, ...]
    """The tags a cell may take. `SATURATED` alone when nothing switches."""

    reference_phase: FluidPhase
    """The phase whose pressure is the primary variable: oil if there is oil, otherwise water."""


def build_phase_system(*, phases: Phases, physics_options: PhysicsOptions) -> PhaseSystem:
    """
    Works out the components, pairs and variables of a model.

    :param phases: The phases and dissolution options of the model.
    :param physics_options: Supplies the miscibility model and `freeze_saturation_pressure`.
    :returns: The phase system.
    :raises ValidationError: For vaporized water, a miscibility model other than `immiscible`,
        oil and gas without water, gas dissolved in water beside oil, and a limit on the growth rate
        of `Rs` or `Rv`, none of which the implicit solver handles yet.
    """
    if phases.vaporized_water:
        raise ValidationError(
            "`vaporized_water` (VAPWAT) is not supported by the implicit solver."
        )
    if physics_options.miscibility != "immiscible":
        raise ValidationError(
            f"`miscibility={physics_options.miscibility!r}` is not supported by the implicit "
            "solver; use 'immiscible'."
        )
    if phases.oil and phases.gas and not phases.water:
        raise ValidationError(
            "An oil-gas model without water is not supported by the implicit solver yet; it is "
            "planned. Add a water phase."
        )

    if phases.is_three_phase and phases.dissolved_gas_in_water:
        raise ValidationError(
            "`dissolved_gas_in_water` (DISGASW) together with oil is not supported by the "
            "implicit solver yet: the dissolved gas in water is not a primary variable there."
        )
    for name in (
        "maximum_solution_gor_increase_rate",
        "maximum_vaporized_oil_gas_ratio_increase_rate",
    ):
        if getattr(physics_options, name) is not None:
            warnings.warn(
                f"`{name}` (DRSDT/DRVDT) is not applied by the implicit solver yet, so gas may "
                "dissolve (or oil vaporize) at any rate. Results differ from a simulator that "
                "applies the limit.",
                UserWarning,
                stacklevel=2,
            )

    components = tuple(phase for phase in FULL_ORDER if getattr(phases, phase.value))
    component_row = np.full(3, -1, dtype=np.int8)
    for row, component in enumerate(components):
        component_row[FULL_ORDER.index(component)] = row

    gas_and_oil = phases.oil and phases.gas
    gas_and_water_only = phases.gas and phases.water and not phases.oil
    dissolved_gas_in_oil = phases.dissolved_gas_in_oil and gas_and_oil
    vaporized_oil = phases.vaporized_oil and gas_and_oil
    dissolved_gas_in_water = phases.dissolved_gas_in_water and phases.gas and phases.water

    present = {COMPONENT_OIL: phases.oil, COMPONENT_WATER: phases.water, COMPONENT_GAS: phases.gas}
    wanted = {
        (COMPONENT_GAS, COMPONENT_WATER): dissolved_gas_in_water,
        (COMPONENT_GAS, COMPONENT_OIL): dissolved_gas_in_oil,
        (COMPONENT_OIL, COMPONENT_GAS): vaporized_oil,
    }
    pairs = [
        pair
        for pair in PAIR_ORDER
        if present[pair[0]] and present[pair[1]] and wanted.get(pair, True)
    ]

    n_components = len(components)
    column = 1
    water_column = switch_column = -1
    if n_components > 1 and not gas_and_water_only:
        water_column = column
        column += 1
    if n_components > 2 or gas_and_water_only:
        switch_column = column

    allowed = [VariableTag.SATURATED]
    if not physics_options.freeze_saturation_pressure:
        if dissolved_gas_in_oil:
            allowed.append(VariableTag.UNDERSATURATED_OIL)
        if vaporized_oil:
            allowed.append(VariableTag.UNDERSATURATED_GAS)
        if gas_and_water_only and dissolved_gas_in_water:
            allowed.append(VariableTag.UNDERSATURATED_WATER)

    return PhaseSystem(
        components=components,
        component_row=component_row,
        n_components=n_components,
        n_variables=n_components,
        water_column=water_column,
        switch_column=switch_column,
        pairs=np.array(pairs, dtype=np.int8).reshape(-1, 2),
        allowed_tags=tuple(allowed),
        reference_phase=phases.reference_phase,
    )


@numba.njit(cache=True, parallel=True)
def regime_flags_from_tag(
    tag: IntArray[OneDimension],
    row_to_cell: IntArray[OneDimension],
    out_oil_is_saturated: BooleanArray[OneDimension],
    out_gas_is_saturated: BooleanArray[OneDimension],
    out_water_is_saturated: BooleanArray[OneDimension],
) -> None:
    """
    Turns each row's tag into the three regime flags `compute_pvt_cache` takes, written at the
    row's cell. Cells that have no row keep whatever the arrays hold.

    :param tag: Shape `(n_rows,)` `VariableTag` of each row.
    :param row_to_cell: Shape `(n_rows,)` cell of each row.
    :param out_oil_is_saturated: Shape `(n_cells,)`, `False` where the tag is `UNDERSATURATED_OIL`.
    :param out_gas_is_saturated: Shape `(n_cells,)`, `False` where it is `UNDERSATURATED_GAS`.
    :param out_water_is_saturated: Shape `(n_cells,)`, `False` where it is `UNDERSATURATED_WATER`.
    """
    for row in numba.prange(tag.shape[0]):
        cell = row_to_cell[row]
        out_oil_is_saturated[cell] = tag[row] != 1
        out_gas_is_saturated[cell] = tag[row] != 2
        out_water_is_saturated[cell] = tag[row] != 3
