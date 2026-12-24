"""
Derivatives of a resolved well's rates and tubing head pressure with respect to the unknowns a
fully implicit solver iterates on: the pressure, water saturation and gas saturation of each
connected cell, and the well's own bottom-hole pressure.

A connection's rate depends on the pressure in the wellbore beside it, and that pressure depends
on the rates of the connections it is fed by, through the weight and friction of what they carry.
So every rate depends on every other, and the derivatives are those of the whole set of
equations, found by implicit differentiation of the system the fixed-point solve settles on. Only
the pressure change that a change in rate makes in the wellbore is found numerically, by
differencing the wellbore correlation itself, so that every correlation is covered. That
covers both how the pressure in the wellbore responds to the rates and how it responds to the
fluid properties at the connections, which change with the cells' pressure and saturations.
Everything else is analytic.

The tubing head pressure's own dependence on the cell fluids, which only a VFP table or a tubing
fluid table has, through its datum shift and its zero-flow density, is not included.

The computation is compiled end to end and works in the buffers of `DerivativeScratch`, so it
allocates nothing per well beyond what the linear solve itself needs.
"""

import math
import typing

import numba
import numpy as np
from numba.extending import overload as numba_overload

from bores.errors import ValidationError, WellConvergenceError
from bores.types import (
    AnyDimension,
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
    ThreeDimensions,
    TwoDimensions,
)
from bores.wells.compile import (
    STOPPED_WELL_TAG,
    UNSET_INT,
    CompiledWellControls,
    CompiledWellSystem,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
    RateQuantityTag,
    WellKind,
)
from bores.wells.hydraulics.base import (
    ConnectionDerivatives,
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
    plan_tree_walk,
)
from bores.wells.hydraulics.beggs_and_brill import (
    walk_perforation_pressures as walk_beggs_and_brill,
)
from bores.wells.hydraulics.beggs_and_brill import (
    walk_perforation_pressures_from_table as walk_beggs_and_brill_from_table,
)
from bores.wells.hydraulics.gray import walk_perforation_pressures as walk_gray
from bores.wells.hydraulics.gray import (
    walk_perforation_pressures_from_table as walk_gray_from_table,
)
from bores.wells.hydraulics.hagedorn_brown import (
    walk_perforation_pressures as walk_hagedorn_brown,
)
from bores.wells.hydraulics.hagedorn_brown import (
    walk_perforation_pressures_from_table as walk_hagedorn_brown_from_table,
)
from bores.wells.hydraulics.homogeneous import walk_perforation_pressures as walk_homogeneous
from bores.wells.hydraulics.homogeneous import (
    walk_perforation_pressures_from_table as walk_homogeneous_from_table,
)
from bores.wells.hydraulics.hydrostatic import walk_hydrostatic_pressures
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.hydraulics.woldesemayat_ghajar import (
    walk_perforation_pressures as walk_woldesemayat_ghajar,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    walk_perforation_pressures_from_table as walk_woldesemayat_ghajar_from_table,
)
from bores.wells.resolution.engine import (
    build_well_perforation_workspace,
    is_held_to_zero_rate,
)
from bores.wells.resolution.solvers import (
    ALL_PHASES,
    RATE_QUANTITY_PHASES,
    get_fixed_point_setup,
    phase_mask,
)
from bores.wells.resolution.spec import WellControlSpec
from bores.wells.resolution.tubing import (
    WellTubing,
    attach_flowing_fluid,
    compute_tubing_head_pressure,
    resolve_well_tubing,
)
from bores.wells.workspace import (
    STREAM_COMPONENTS,
    ConnectionRates,
    PerforationWorkspace,
    WellsWorkspace,
    apply_non_darcy_correction_to_well_indices,
    get_mixture_fractions,
)

__all__ = [
    "ControlDerivatives",
    "WalkSetup",
    "WellDerivatives",
    "compute_well_derivatives",
    "get_control_derivatives",
    "get_control_quantity",
    "get_group_rate_derivatives",
    "get_well_derivatives",
]

RELATIVE_STEP = 1e-5
"""Relative size of the step finite differences take through the wellbore correlation."""


class WalkSetup(typing.NamedTuple):
    """What a pressure walk needs beyond the connection rates and the reference pressure."""

    model: typing.Any
    """The correlation's options. `None` for a hydrostatic or uniform walk."""

    unit_scale: Number | None
    """The hydrostatic divisor of a correlation, or the pressure of a unit column. `None` if uniform."""

    tubing_fluid_table: TubingFluidTable | None
    """The well's tubing fluid table, for a walk that reads the fluids from it."""

    reference_depth: Number
    """Depth the reference pressure refers to."""

    is_injector: Boolean
    """Whether the well is an injector."""


WALK_HYDROSTATIC = 0
WALK_HOMOGENEOUS = 1
WALK_HOMOGENEOUS_FROM_TABLE = 11
WALK_BEGGS_BRILL = 2
WALK_BEGGS_BRILL_FROM_TABLE = 12
WALK_HAGEDORN_BROWN = 3
WALK_HAGEDORN_BROWN_FROM_TABLE = 13
WALK_GRAY = 4
WALK_GRAY_FROM_TABLE = 14
WALK_WOLDESEMAYAT_GHAJAR = 5
WALK_WOLDESEMAYAT_GHAJAR_FROM_TABLE = 15
"""Codes of the pressure walks. A walk is chosen by code, not by passing the jitted function, so
that numba can cache the kernels across processes (a function argument is typed by identity)."""

TABLE_OFFSET = 10

KIND_BY_NAME: dict[str, int] = {
    "homogeneous": WALK_HOMOGENEOUS,
    "beggs_brill": WALK_BEGGS_BRILL,
    "hagedorn_brown": WALK_HAGEDORN_BROWN,
    "gray": WALK_GRAY,
    "woldesemayat_ghajar": WALK_WOLDESEMAYAT_GHAJAR,
    "beggs_and_brill": WALK_BEGGS_BRILL,
}
"""Code of the hydraulics walk of each correlation, by the name of its `WellBoreModel`."""


def make_walk_tokens() -> dict[int, typing.Any]:
    """
    Returns an empty tuple of its own type for each walk code.

    A jitted kernel is told which walk to take by the type of its token, which numba keeps in the
    kernel's cache key by name, so the kernel is cached across processes and needs no recompiling
    for each call (a literal argument or a function argument would not give either).

    :returns: The token of each code.
    """
    names = {
        value: name
        for name, value in globals().items()
        if name.startswith("WALK_") and isinstance(value, int)
    }
    tokens: dict[int, typing.Any] = {}
    for code, name in names.items():
        class_name = f"{name.title().replace('_', '')}Token"
        token_class = typing.NamedTuple(class_name, [])  # noqa: UP014
        # Numba pickles the type of a token into the cache index by the name of its class, so the
        # class has to be found under that name in this module when the index is read again
        token_class.__module__ = __name__
        globals()[class_name] = token_class
        tokens[code] = token_class()
    return tokens


WALK_TOKENS = make_walk_tokens()
"""The token that tells a kernel to take each walk, by code."""


def run_walk(
    kind: typing.Any,
    setup: WalkSetup,
    workspace: PerforationWorkspace,
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    reference_pressure: Number,
    pressures: NumberArray[OneDimension],
) -> None:
    """
    Writes the pressure at every connection into `pressures` with the walk `kind` names.

    Only for jitted callers. The walk is chosen from the type of the token while the caller
    compiles, so no function is ever an argument and the callers cache across processes.

    :param kind: A token from `WALK_TOKENS`.
    :param setup: How the walk is set up.
    :param workspace: The well's perforation workspace.
    :param oil_rates: Oil rate at each connection.
    :param water_rates: Water rate at each connection.
    :param gas_rates: Gas rate at each connection.
    :param reference_pressure: Pressure at the reference depth.
    :param pressures: Output, the pressure at each connection.
    """
    raise NotImplementedError("`run_walk` is only available inside jitted code")


def make_hydrostatic_walk_impl() -> typing.Callable[..., None]:
    """
    Returns the implementation of `run_walk` for the hydrostatic walk.

    :returns: The function numba compiles in place of the call.
    """

    def impl(
        kind, setup, workspace, oil_rates, water_rates, gas_rates, reference_pressure, pressures
    ):
        walk_hydrostatic_pressures(
            reference_depth=setup.reference_depth,
            reference_measured_depth=workspace.reference_measured_depth,
            reference_pressure=reference_pressure,
            representative_depths=workspace.representative_depths,
            representative_measured_depths=workspace.representative_measured_depths,
            connection_fluids=workspace.connection_fluids,
            connection_oil_rates=oil_rates,
            connection_water_rates=water_rates,
            connection_gas_rates=gas_rates,
            branches=workspace.branches,
            pressure_per_density_and_depth=setup.unit_scale,
            pressures=pressures,
        )

    return impl


def make_hydraulic_walk_impl(walk: typing.Any) -> typing.Callable[..., None]:
    """
    Returns the implementation of `run_walk` for a correlation's walk.

    :param walk: The correlation's `walk_perforation_pressures`.
    :returns: The function numba compiles in place of the call.
    """

    def impl(
        kind, setup, workspace, oil_rates, water_rates, gas_rates, reference_pressure, pressures
    ):
        walk(
            model=setup.model,
            reference_depth=setup.reference_depth,
            reference_measured_depth=workspace.reference_measured_depth,
            reference_pressure=reference_pressure,
            connection_oil_rates=oil_rates,
            connection_water_rates=water_rates,
            connection_gas_rates=gas_rates,
            representative_depths=workspace.representative_depths,
            representative_measured_depths=workspace.representative_measured_depths,
            branches=workspace.branches,
            connection_fluids=workspace.connection_fluids,
            is_injector=setup.is_injector,
            hydrostatic_divisor=setup.unit_scale,
            pressures=pressures,
        )

    return impl


def make_table_walk_impl(walk: typing.Any) -> typing.Callable[..., None]:
    """
    Returns the implementation of `run_walk` for a correlation's walk over a tubing fluid table.

    :param walk: The correlation's `walk_perforation_pressures_from_table`.
    :returns: The function numba compiles in place of the call.
    """

    def impl(
        kind, setup, workspace, oil_rates, water_rates, gas_rates, reference_pressure, pressures
    ):
        walk(
            model=setup.model,
            reference_depth=setup.reference_depth,
            reference_measured_depth=workspace.reference_measured_depth,
            reference_pressure=reference_pressure,
            connection_oil_rates=oil_rates,
            connection_water_rates=water_rates,
            connection_gas_rates=gas_rates,
            representative_depths=workspace.representative_depths,
            representative_measured_depths=workspace.representative_measured_depths,
            branches=workspace.branches,
            connection_fluids=workspace.connection_fluids,
            tubing_fluid_table=setup.tubing_fluid_table,
            is_injector=setup.is_injector,
            pressures=pressures,
        )

    return impl


WALK_IMPLEMENTATIONS: dict[int, typing.Callable[..., None]] = {
    WALK_HYDROSTATIC: make_hydrostatic_walk_impl(),
    WALK_HOMOGENEOUS: make_hydraulic_walk_impl(walk_homogeneous),
    WALK_BEGGS_BRILL: make_hydraulic_walk_impl(walk_beggs_and_brill),
    WALK_HAGEDORN_BROWN: make_hydraulic_walk_impl(walk_hagedorn_brown),
    WALK_GRAY: make_hydraulic_walk_impl(walk_gray),
    WALK_WOLDESEMAYAT_GHAJAR: make_hydraulic_walk_impl(walk_woldesemayat_ghajar),
    WALK_HOMOGENEOUS_FROM_TABLE: make_table_walk_impl(walk_homogeneous_from_table),
    WALK_BEGGS_BRILL_FROM_TABLE: make_table_walk_impl(walk_beggs_and_brill_from_table),
    WALK_HAGEDORN_BROWN_FROM_TABLE: make_table_walk_impl(walk_hagedorn_brown_from_table),
    WALK_GRAY_FROM_TABLE: make_table_walk_impl(walk_gray_from_table),
    WALK_WOLDESEMAYAT_GHAJAR_FROM_TABLE: make_table_walk_impl(walk_woldesemayat_ghajar_from_table),
}
"""The function numba compiles for each walk code."""


@numba_overload(run_walk)
def overload_run_walk(
    kind,
    setup,
    workspace,
    oil_rates,
    water_rates,
    gas_rates,
    reference_pressure,
    pressures,
):  # numba compares these parameters with the implementation's, so they carry no annotations
    """
    Picks the walk for a token while the caller is typed.

    :param kind: The type of the token.
    :returns: The implementation, or `None` to decline.
    """
    for code, token in WALK_TOKENS.items():
        if kind.instance_class is type(token):
            return WALK_IMPLEMENTATIONS[code]
    return None


@numba.njit(cache=True, error_model="numpy")
def get_step(value: Number, scale: Number) -> Number:
    """
    Returns the size of a finite-difference step for a quantity.

    :param value: The quantity's value.
    :param scale: A typical size of the quantity, so a quantity of zero still gets a step.
    :returns: The step.
    """
    return RELATIVE_STEP * max(abs(value), 1e-3 * scale, 1e-12)


@numba.njit(cache=True, error_model="numpy")
def differentiate_pressures(
    walk_kind: typing.Any,
    setup: WalkSetup,
    workspace: PerforationWorkspace,
    count: Integer,
    reference_pressure: Number,
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    shifted_oil_rates: NumberArray[OneDimension],
    shifted_water_rates: NumberArray[OneDimension],
    shifted_gas_rates: NumberArray[OneDimension],
    forward_pressures: NumberArray[OneDimension],
    backward_pressures: NumberArray[OneDimension],
    dpc_dq_buffer: NumberArray[OneDimension],
    dpc_dbhp: NumberArray[OneDimension],
) -> None:
    """
    Finds how the pressure at every connection changes with every connection rate and with the
    reference pressure, by differencing the pressure walk.

    Each rate is differenced centrally, except one too small to step down from without changing
    direction, which is differenced forward. The rates are differenced one after another. Running
    them in parallel gives identical numbers, but needs the walk adapters to take the fluid arrays
    individually and rebuild `ConnectionFluids` inside the loop, and only pays off for a well with
    many connections on a machine with many cores.

    :param walk_kind: Which walk to take, a token from `WALK_TOKENS`.
    :param setup: How the walk is set up.
    :param workspace: The well's perforation workspace.
    :param count: Number of flowing connections.
    :param reference_pressure: The reference pressure the well was solved at.
    :param oil_rates: Buffer holding the oil rate at each connection in its first `count` entries.
    :param water_rates: As `oil_rates`, for water.
    :param gas_rates: As `oil_rates`, for gas.
    :param shifted_oil_rates: Buffer of at least `3 * count * count` entries to difference in.
    :param shifted_water_rates: As `shifted_oil_rates`.
    :param shifted_gas_rates: As `shifted_oil_rates`.
    :param forward_pressures: As `shifted_oil_rates`.
    :param backward_pressures: As `shifted_oil_rates`.
    :param dpc_dq_buffer: Output buffer, filled as shape `(count, 3 * count)`. Entry
        `(i, 3 * k + b)` is the change of pressure at connection `i` with phase `b`'s rate at
        connection `k`.
    :param dpc_dbhp: Output buffer of `count` entries: the change of pressure at
        each connection with the reference pressure.
    """
    size = 3 * count
    base_oil = oil_rates[:count]
    base_water = water_rates[:count]
    base_gas = gas_rates[:count]
    shifted_oil = shifted_oil_rates[: size * count].reshape(size, count)
    shifted_water = shifted_water_rates[: size * count].reshape(size, count)
    shifted_gas = shifted_gas_rates[: size * count].reshape(size, count)
    forward = forward_pressures[: size * count].reshape(size, count)
    backward = backward_pressures[: size * count].reshape(size, count)
    dpc_dq = dpc_dq_buffer[: count * size].reshape(count, size)

    scale = 1.0
    for index in range(count):
        scale = max(scale, abs(base_oil[index]), abs(base_water[index]), abs(base_gas[index]))

    for task in range(size):
        connection = task // 3
        phase = task % 3
        row_oil = shifted_oil[task]
        row_water = shifted_water[task]
        row_gas = shifted_gas[task]
        row_oil[:] = base_oil
        row_water[:] = base_water
        row_gas[:] = base_gas
        if phase == 0:
            value = base_oil[connection]
        elif phase == 1:
            value = base_water[connection]
        else:
            value = base_gas[connection]

        step = get_step(value=value, scale=scale)
        lower = -step if abs(value) > 2.0 * step else 0.0

        if phase == 0:
            row_oil[connection] = value + step
        elif phase == 1:
            row_water[connection] = value + step
        else:
            row_gas[connection] = value + step

        run_walk(
            kind=walk_kind,
            setup=setup,
            workspace=workspace,
            oil_rates=row_oil,
            water_rates=row_water,
            gas_rates=row_gas,
            reference_pressure=reference_pressure,
            pressures=forward[task],
        )

        if phase == 0:
            row_oil[connection] = value + lower
        elif phase == 1:
            row_water[connection] = value + lower
        else:
            row_gas[connection] = value + lower

        run_walk(
            kind=walk_kind,
            setup=setup,
            workspace=workspace,
            oil_rates=row_oil,
            water_rates=row_water,
            gas_rates=row_gas,
            reference_pressure=reference_pressure,
            pressures=backward[task],
        )

        denominator = step - lower
        for index in range(count):
            dpc_dq[index, task] = (forward[task, index] - backward[task, index]) / denominator

    reference_step = get_step(value=reference_pressure, scale=1.0)
    run_walk(
        kind=walk_kind,
        setup=setup,
        workspace=workspace,
        oil_rates=base_oil,  # type: ignore[arg-type]
        water_rates=base_water,  # type: ignore[arg-type]
        gas_rates=base_gas,  # type: ignore[arg-type]
        reference_pressure=reference_pressure + reference_step,
        pressures=forward[0],
    )
    run_walk(
        kind=walk_kind,
        setup=setup,
        workspace=workspace,
        oil_rates=base_oil,  # type: ignore[arg-type]
        water_rates=base_water,  # type: ignore[arg-type]
        gas_rates=base_gas,  # type: ignore[arg-type]
        reference_pressure=reference_pressure - reference_step,
        pressures=backward[0],
    )
    for index in range(count):
        dpc_dbhp[index] = (forward[0, index] - backward[0, index]) / (2.0 * reference_step)


FLUID_FIELDS = 20
"""Number of fields of `ConnectionFluids`, the rows of `DerivativeScratch.fluids`."""

PRESSURE_FIELD = 0
"""Row of the cell pressure in `DerivativeScratch.fluids`."""

WATER_SATURATION_FIELD = 9
"""Row of the water saturation in `DerivativeScratch.fluids`."""

GAS_SATURATION_FIELD = 10
"""Row of the gas saturation in `DerivativeScratch.fluids`."""


@numba.njit(cache=True, error_model="numpy")
def fill_fluid_direction(
    direction: NumberArray[OneDimension],
    derivatives: ConnectionDerivatives,
    connection: Integer,
    unknown: Integer,
) -> None:
    """
    Writes how every fluid property of one connection changes with one unknown of its cell, in
    the order of the fields of `ConnectionFluids`.

    :param direction: Output, `FLUID_FIELDS` entries.
    :param derivatives: How the fluid properties change with the cells' unknowns.
    :param connection: Index of the connection.
    :param unknown: Which unknown: 0 pressure, 1 water saturation, 2 the third unknown.
    """
    direction[0] = 1.0 if unknown == 0 else 0.0
    direction[1] = derivatives.dσ_dx[connection, unknown]
    for phase in range(3):
        direction[2 + phase] = derivatives.dρ_dx[connection, phase, unknown]
        direction[5 + phase] = derivatives.dμ_dx[connection, phase, unknown]
        direction[8 + phase] = derivatives.ds_dx[connection, phase, unknown]
        direction[11 + phase] = derivatives.dʎ_dx[connection, phase, unknown]
        direction[14 + phase] = derivatives.db_dx[connection, phase, unknown]
    direction[17] = derivatives.dr_dx[connection, 0, unknown]
    direction[18] = derivatives.dr_dx[connection, 1, unknown]
    direction[19] = derivatives.dr_dx[connection, 2, unknown]


@numba.njit(cache=True, error_model="numpy")
def differentiate_pressures_with_cells(
    walk_kind: typing.Any,
    setup: WalkSetup,
    workspace: PerforationWorkspace,
    derivatives: ConnectionDerivatives,
    count: Integer,
    reference_pressure: Number,
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    fluids: NumberArray[AnyDimension],
    fluid_base: NumberArray[OneDimension],
    fluid_direction: NumberArray[OneDimension],
    forward_pressures: NumberArray[OneDimension],
    backward_pressures: NumberArray[OneDimension],
    dpc_dx_buffer: NumberArray[OneDimension],
) -> None:
    """
    Finds how the pressure at every connection changes with the unknowns of every connection's
    cell through the fluid properties the wellbore pressure is computed from, with the rates held
    fixed, by differencing the pressure walk.

    The walk reads every field of the connection fluids, so for each connection and each of its
    cell's unknowns all of that connection's fluid properties are shifted together, each along its
    own derivative with respect to the unknown. The difference of the walk over that shift is then
    the derivative with respect to the unknown. An unknown too small to step down from without
    leaving its valid range, such as a gas saturation of zero, is differenced forward.

    :param walk_kind: Which walk to take, a token from `WALK_TOKENS`.
    :param setup: How the walk is set up.
    :param workspace: The well's perforation workspace, whose connection fluids are the rows of
        `fluids`.
    :param derivatives: How the fluid properties change with the cells' unknowns.
    :param count: Number of flowing connections.
    :param reference_pressure: The reference pressure the well was solved at.
    :param oil_rates: Buffer holding the oil rate at each connection in its first `count` entries.
    :param water_rates: As `oil_rates`, for water.
    :param gas_rates: As `oil_rates`, for gas.
    :param fluids: Shape `(FLUID_FIELDS, count)`. The memory of the workspace's connection fluids,
        shifted in place and restored.
    :param fluid_base: Buffer of `FLUID_FIELDS` entries.
    :param fluid_direction: Buffer of `FLUID_FIELDS` entries.
    :param forward_pressures: Buffer of at least `count` entries.
    :param backward_pressures: Buffer of at least `count` entries.
    :param dpc_dx_buffer: Output buffer, filled as shape `(count, 3 * count)`.
    """
    size = 3 * count
    dpc_dx = dpc_dx_buffer[: count * size].reshape(count, size)
    base_oil = oil_rates[:count]
    base_water = water_rates[:count]
    base_gas = gas_rates[:count]
    forward = forward_pressures[:count]
    backward = backward_pressures[:count]

    for connection in range(count):
        for field in range(FLUID_FIELDS):
            fluid_base[field] = fluids[field, connection]

        for unknown in range(3):
            fill_fluid_direction(
                direction=fluid_direction,
                derivatives=derivatives,
                connection=connection,
                unknown=unknown,
            )
            if unknown == 0:
                value = fluid_base[PRESSURE_FIELD]
            elif unknown == 1:
                value = fluid_base[WATER_SATURATION_FIELD]
            else:
                value = fluid_base[GAS_SATURATION_FIELD]

            step = get_step(value=value, scale=1.0)
            lower = -step if abs(value) > 2.0 * step else 0.0

            for field in range(FLUID_FIELDS):
                fluids[field, connection] = fluid_base[field] + step * fluid_direction[field]

            run_walk(
                kind=walk_kind,
                setup=setup,
                workspace=workspace,
                oil_rates=base_oil,  # type: ignore[arg-type]
                water_rates=base_water,  # type: ignore[arg-type]
                gas_rates=base_gas,  # type: ignore[arg-type]
                reference_pressure=reference_pressure,
                pressures=forward,  # type: ignore[arg-type]
            )
            for field in range(FLUID_FIELDS):
                fluids[field, connection] = fluid_base[field] + lower * fluid_direction[field]

            run_walk(
                kind=walk_kind,
                setup=setup,
                workspace=workspace,
                oil_rates=base_oil,  # type: ignore[arg-type]
                water_rates=base_water,  # type: ignore[arg-type]
                gas_rates=base_gas,  # type: ignore[arg-type]
                reference_pressure=reference_pressure,
                pressures=backward,  # type: ignore[arg-type]
            )
            for field in range(FLUID_FIELDS):
                fluids[field, connection] = fluid_base[field]

            denominator = step - lower
            for index in range(count):
                dpc_dx[index, 3 * connection + unknown] = (forward[index] - backward[index]) / (
                    denominator
                )


@numba.njit(cache=True, error_model="numpy")
def get_segment_drop(
    pressures: NumberArray[OneDimension],
    connection: Integer,
    previous: Integer,
    reference_pressure: Number,
) -> Number:
    """
    Returns the pressure drop of the walk segment that ends at a connection.

    :param pressures: The pressure the walk gave at each connection.
    :param connection: The connection the segment ends at.
    :param previous: The connection it starts from, or a negative number for the reference depth.
    :param reference_pressure: The pressure at the reference depth.
    :returns: The pressure at `connection` less the pressure it started from.
    """
    start = reference_pressure if previous < 0 else pressures[previous]
    return pressures[connection] - start


@numba.njit(cache=True, error_model="numpy")
def differentiate_pressures_by_segment(
    walk_kind: typing.Any,
    setup: WalkSetup,
    workspace: PerforationWorkspace,
    derivatives: ConnectionDerivatives,
    count: Integer,
    reference_pressure: Number,
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    fluids: NumberArray[AnyDimension],
    fluids_saved: NumberArray[AnyDimension],
    fluid_direction: NumberArray[OneDimension],
    shifted_oil_rates: NumberArray[OneDimension],
    shifted_water_rates: NumberArray[OneDimension],
    shifted_gas_rates: NumberArray[OneDimension],
    forward_pressures: NumberArray[OneDimension],
    backward_pressures: NumberArray[OneDimension],
    segments: NumberArray[OneDimension],
    dpc_dq_buffer: NumberArray[OneDimension],
    dpc_dx_buffer: NumberArray[OneDimension],
    dpc_dbhp: NumberArray[OneDimension],
) -> None:
    """
    Finds how the pressure at every connection changes with every connection rate, with the
    fluid properties at every connection, and with the reference pressure, in a constant number of
    walks however many connections the well has, and whether it has laterals or not.

    The pressure at a node (a connection, or a junction of a lateral) is the pressure of the node
    its segment starts from plus the drop of that segment, and a segment's drop depends only on
    the combined rate it carries and on the fluid properties at the connection whose fluids it
    reads. Two consequences give every derivative from twelve walks:

    - The rate a segment carries is the sum of the rates of the connections beyond it. Shifting
      the rate of every tip of the tree below the reference (a connection nothing branches on
      beyond) by a step of its own therefore changes the rate every segment carries by the sum of
      the steps of the tips beyond that segment, and the change of the segment's drop over that
      sum is how its drop changes with the rate it carries. The segments between the reference and
      the surface carry everything below, so they change by the sum of all the steps. A
      connection's rate changes the drop of exactly the segments on its path to the reference, so
      the pressure at another connection changes by the drops along the part of their two paths
      the connections share, up to the lowest segment they have in common.
    - Each segment's drop depends on the fluids of one connection alone, so the fluids of every
      connection can be shifted at once, and the change of each segment's drop is its own. A
      connection's fluids are read by its own segment and by the two halves of a segment a
      junction splits, which all lie on the path of the connections beyond them.

    This holds for any walk whose segments depend on the pressure only through the node they start
    from, which excludes a walk that reads its fluids from a table at the local pressure. The
    reference pressure then changes every pressure by the same amount.

    :param walk_kind: Which walk to take, a token from `WALK_TOKENS`.
    :param setup: How the walk is set up.
    :param workspace: The well's perforation workspace, whose connection fluids are the rows of
        `fluids`.
    :param derivatives: How the fluid properties change with the cells' unknowns.
    :param count: Number of flowing connections.
    :param reference_pressure: The reference pressure the well was solved at.
    :param oil_rates: Buffer holding the oil rate at each connection in its first `count` entries.
    :param water_rates: As `oil_rates`, for water.
    :param gas_rates: As `oil_rates`, for gas.
    :param fluids: Shape `(FLUID_FIELDS, count)`. The memory of the workspace's connection fluids.
    :param fluids_saved: Shape `(FLUID_FIELDS, count)` buffer.
    :param fluid_direction: Buffer of `FLUID_FIELDS` entries.
    :param shifted_oil_rates: Buffer of at least `count` entries.
    :param shifted_water_rates: Buffer of at least `count` entries.
    :param shifted_gas_rates: Buffer of at least `count` entries.
    :param forward_pressures: Buffer of at least one entry per node, the connections and then the
        junctions.
    :param backward_pressures: Buffer of at least one entry per node.
    :param segments: Buffer of `13 * nodes + 2 * count` entries.
    :param dpc_dq_buffer: Output buffer, filled as shape `(count, 3 * count)`.
    :param dpc_dx_buffer: Output buffer, filled as shape `(count, 3 * count)`.
    :param dpc_dbhp: Output buffer of `count` entries.
    """
    size = 3 * count
    base_oil = oil_rates[:count]
    base_water = water_rates[:count]
    base_gas = gas_rates[:count]
    shifted_oil = shifted_oil_rates[:count]
    shifted_water = shifted_water_rates[:count]
    shifted_gas = shifted_gas_rates[:count]
    dpc_dq = dpc_dq_buffer[: count * size].reshape(count, size)
    dpc_dx = dpc_dx_buffer[: count * size].reshape(count, size)
    dpc_dbhp[:count] = 1.0

    plan = plan_tree_walk(
        reference_depth=setup.reference_depth,
        reference_measured_depth=workspace.reference_measured_depth,
        representative_depths=workspace.representative_depths,
        representative_measured_depths=workspace.representative_measured_depths,
        connection_oil_rates=base_oil,  # type: ignore[arg-type]
        connection_water_rates=base_water,  # type: ignore[arg-type]
        connection_gas_rates=base_gas,  # type: ignore[arg-type]
        branches=workspace.branches,
    )
    steps = plan.end_nodes.shape[0]
    if steps == 0:
        return
    end_nodes = plan.end_nodes
    previous = plan.previous_indices
    fluid_of = plan.connection_indices
    below_count = plan.branch_split
    forward = forward_pressures[: plan.node_count]
    backward = backward_pressures[: plan.node_count]

    # Every segment is a node of the walk, so each array of segments has one entry per node
    dq_segment = segments[: 3 * steps].reshape(3, steps)
    dq_running = segments[3 * steps : 6 * steps].reshape(3, steps)
    dx_segment = segments[6 * steps : 9 * steps].reshape(3, steps)
    parent_step = segments[9 * steps : 10 * steps]
    marks = segments[10 * steps : 11 * steps]
    shift_up = segments[11 * steps : 12 * steps]
    shift_down = segments[12 * steps : 13 * steps]
    step_of = segments[13 * steps : 13 * steps + count]
    unknown_step = segments[13 * steps + count : 13 * steps + 2 * count]

    # The segment each node ends, and the segment each segment starts from
    for step in range(steps):
        marks[end_nodes[step]] = step
        if end_nodes[step] < count:
            step_of[end_nodes[step]] = step
    for step in range(steps):
        parent_step[step] = -1.0 if previous[step] < 0 else marks[previous[step]]

    # A node with a segment starting from it has something beyond it
    for step in range(steps):
        marks[step] = 0.0
    for step in range(steps):
        if previous[step] >= 0:
            marks[previous[step]] = 1.0

    scale = 1.0
    for connection in range(count):
        scale = max(
            scale,
            abs(base_oil[connection]),
            abs(base_water[connection]),
            abs(base_gas[connection]),
        )

    for phase in range(3):
        # A tip is a connection below the reference that nothing lies beyond. A well with nothing
        # below the reference is stepped at the connection nearest to it instead.
        for step in range(steps):
            shift_up[step] = 0.0
            shift_down[step] = 0.0
            node = end_nodes[step]
            is_tip = (step < below_count and node < count and marks[node] == 0.0) or (
                below_count == 0 and step == 0
            )
            if not is_tip:
                continue
            if phase == 0:
                value = base_oil[node]
            elif phase == 1:
                value = base_water[node]
            else:
                value = base_gas[node]
            step_size = get_step(value=value, scale=scale)  # type: ignore[arg-type]
            shift_up[step] = step_size
            shift_down[step] = -step_size if abs(value) > 2.0 * step_size else 0.0

        for pass_index in range(2):
            shifted_oil[:] = base_oil
            shifted_water[:] = base_water
            shifted_gas[:] = base_gas
            for step in range(steps):
                node = end_nodes[step]
                tip_shift = shift_up[step] if pass_index == 0 else shift_down[step]
                if shift_up[step] == 0.0 and shift_down[step] == 0.0:
                    continue
                if phase == 0:
                    shifted_oil[node] = base_oil[node] + tip_shift
                elif phase == 1:
                    shifted_water[node] = base_water[node] + tip_shift
                else:
                    shifted_gas[node] = base_gas[node] + tip_shift
            run_walk(
                kind=walk_kind,
                setup=setup,
                workspace=workspace,
                oil_rates=shifted_oil,  # type: ignore[arg-type]
                water_rates=shifted_water,  # type: ignore[arg-type]
                gas_rates=shifted_gas,  # type: ignore[arg-type]
                reference_pressure=reference_pressure,
                pressures=forward if pass_index == 0 else backward,  # type: ignore[arg-type]
            )

        # What each segment carries changes by the steps of the tips beyond it, and what the
        # segments above the reference carry by all of them
        total_up = 0.0
        total_down = 0.0
        for step in range(below_count - 1, -1, -1):
            parent = int(parent_step[step])
            if parent >= 0:
                shift_up[parent] += shift_up[step]
                shift_down[parent] += shift_down[step]
            else:
                total_up += shift_up[step]
                total_down += shift_down[step]
        if below_count == 0:
            total_up = shift_up[0]
            total_down = shift_down[0]
        for step in range(below_count, steps):
            shift_up[step] = total_up
            shift_down[step] = total_down

        for step in range(steps):
            change = shift_up[step] - shift_down[step]
            if change == 0.0:
                dq_segment[phase, step] = 0.0
            else:
                dq_segment[phase, step] = (
                    get_segment_drop(
                        pressures=forward,  # type: ignore[arg-type]
                        connection=end_nodes[step],
                        previous=previous[step],
                        reference_pressure=reference_pressure,
                    )
                    - get_segment_drop(
                        pressures=backward,  # type: ignore[arg-type]
                        connection=end_nodes[step],
                        previous=previous[step],
                        reference_pressure=reference_pressure,
                    )
                ) / change
            parent = int(parent_step[step])
            dq_running[phase, step] = dq_segment[phase, step] + (
                dq_running[phase, parent] if parent >= 0 else 0.0
            )

    # The pressure at a connection changes with another's rate by the drops along the part of
    # their paths to the reference that they share, which ends at their lowest common segment.
    for step in range(steps):
        marks[step] = 0.0
    for source in range(count):
        column = int(step_of[source])
        source_is_up = column >= below_count
        if not source_is_up:
            step = column
            while step >= 0:
                marks[step] = 1.0
                step = int(parent_step[step])
        for connection in range(count):
            row = int(step_of[connection])
            row_is_up = row >= below_count
            shared = -1
            if not row_is_up and not source_is_up:
                step = row
                while step >= 0:
                    if marks[step] > 0.0:
                        shared = step
                        break
                    step = int(parent_step[step])
            for phase in range(3):
                if not row_is_up:
                    value = 0.0 if shared < 0 else dq_running[phase, shared]
                elif not source_is_up:
                    value = dq_running[phase, row]
                elif row > column:
                    value = dq_running[phase, row] - dq_running[phase, column]
                else:
                    value = 0.0
                dpc_dq[connection, 3 * source + phase] = value
        if not source_is_up:
            step = column
            while step >= 0:
                marks[step] = 0.0
                step = int(parent_step[step])

    for connection in range(count):
        for field in range(FLUID_FIELDS):
            fluids_saved[field, connection] = fluids[field, connection]

    for unknown in range(3):
        for connection in range(count):
            fill_fluid_direction(
                direction=fluid_direction,
                derivatives=derivatives,
                connection=connection,
                unknown=unknown,
            )
            if unknown == 0:
                value = fluids_saved[PRESSURE_FIELD, connection]
            elif unknown == 1:
                value = fluids_saved[WATER_SATURATION_FIELD, connection]
            else:
                value = fluids_saved[GAS_SATURATION_FIELD, connection]
            step_size = get_step(value=value, scale=1.0)
            unknown_step[connection] = step_size
            for field in range(FLUID_FIELDS):
                fluids[field, connection] = (
                    fluids_saved[field, connection] + step_size * fluid_direction[field]
                )

        run_walk(
            kind=walk_kind,
            setup=setup,
            workspace=workspace,
            oil_rates=base_oil,  # type: ignore[arg-type]
            water_rates=base_water,  # type: ignore[arg-type]
            gas_rates=base_gas,  # type: ignore[arg-type]
            reference_pressure=reference_pressure,
            pressures=forward,  # type: ignore[arg-type]
        )
        for connection in range(count):
            fill_fluid_direction(
                direction=fluid_direction,
                derivatives=derivatives,
                connection=connection,
                unknown=unknown,
            )
            step_size = unknown_step[connection]
            if unknown == 0:
                value = fluids_saved[PRESSURE_FIELD, connection]
            elif unknown == 1:
                value = fluids_saved[WATER_SATURATION_FIELD, connection]
            else:
                value = fluids_saved[GAS_SATURATION_FIELD, connection]

            lower = -step_size if abs(value) > 2.0 * step_size else 0.0

            for field in range(FLUID_FIELDS):
                fluids[field, connection] = (
                    fluids_saved[field, connection] + lower * fluid_direction[field]
                )

        run_walk(
            kind=walk_kind,
            setup=setup,
            workspace=workspace,
            oil_rates=base_oil,  # type: ignore[arg-type]
            water_rates=base_water,  # type: ignore[arg-type]
            gas_rates=base_gas,  # type: ignore[arg-type]
            reference_pressure=reference_pressure,
            pressures=backward,  # type: ignore[arg-type]
        )
        for connection in range(count):
            for field in range(FLUID_FIELDS):
                fluids[field, connection] = fluids_saved[field, connection]

        for step in range(steps):
            connection = int(fluid_of[step])
            step_size = unknown_step[connection]
            if unknown == 0:
                value = fluids_saved[PRESSURE_FIELD, connection]
            elif unknown == 1:
                value = fluids_saved[WATER_SATURATION_FIELD, connection]
            else:
                value = fluids_saved[GAS_SATURATION_FIELD, connection]

            lower = -step_size if abs(value) > 2.0 * step_size else 0.0

            dx_segment[unknown, step] = (
                get_segment_drop(
                    pressures=forward,  # type: ignore[arg-type]
                    connection=end_nodes[step],
                    previous=previous[step],
                    reference_pressure=reference_pressure,
                )
                - get_segment_drop(
                    pressures=backward,  # type: ignore[arg-type]
                    connection=end_nodes[step],
                    previous=previous[step],
                    reference_pressure=reference_pressure,
                )
            ) / (step_size - lower)

    # A connection's fluids are read by every segment on the path to the reference whose fluids
    # they are, which is its own segment and the halves of a segment a junction splits
    dpc_dx[:, :] = 0.0
    for connection in range(count):
        step = int(step_of[connection])
        while step >= 0:
            source = int(fluid_of[step])
            for unknown in range(3):
                dpc_dx[connection, 3 * source + unknown] += dx_segment[unknown, step]
            step = int(parent_step[step])


@numba.njit(cache=True, error_model="numpy")
def compute_stream_partials(
    workspace: PerforationWorkspace,
    derivatives: ConnectionDerivatives,
    count: Integer,
    cell_pressures: NumberArray[OneDimension],
    connection_pressures: NumberArray[OneDimension],
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    dstream_dq: NumberArray[OneDimension],
    dstream_dx: NumberArray[OneDimension],
) -> tuple[Number, Number, Number]:
    """
    Finds the surface stream of the connections that produce into a producer, and how it changes
    with their rates and the unknowns of their cells.

    A producing connection's phase rates `q` make the surface stream `S = X q`: oil is its oil over
    `Bo * f` plus its gas times `Rv` over `Bg`, water is its water over `Bw * f`, and gas is its
    free gas over `Bg` plus its oil times `Rs` over `Bo * f` plus its water times `Rsw` over
    `Bw * f`. The stream of the well is the sum over the connections.

    :param workspace: The well's perforation workspace, in double precision.
    :param derivatives: How the fluid properties at each connection change with the cell's unknowns.
    :param count: Number of flowing connections.
    :param cell_pressures: Pressure of each connection's cell.
    :param connection_pressures: Final pressure at each connection.
    :param oil_rates: Final oil rate at each connection.
    :param water_rates: Final water rate at each connection.
    :param gas_rates: Final gas rate at each connection.
    :param dstream_dq: Output buffer of `3 * STREAM_COMPONENTS * count` entries, filled as
        `(count, STREAM_COMPONENTS, 3)`: entry `(k, c, a)` is how component `c` of the stream
        changes with phase `a` rate of forward connection `k`. The components are the surface oil,
        water and gas of the stream, then the reservoir volume of each phase the forward
        connections flow. Zero for the others.
    :param dstream_dx: Output buffer of the same size, filled the same way: entry `(k, c, v)` is
        how component `c` changes with unknown `v` of forward connection `k`'s cell, its rates
        held. The reservoir volumes do not depend on the cell. Zero for the others.
    :returns: The surface oil, water and gas rates of the stream.
    """
    fluids = workspace.connection_fluids
    oil_volume_factors = fluids.oil_formation_volume_factors
    water_volume_factors = fluids.water_formation_volume_factors
    gas_volume_factors = fluids.gas_formation_volume_factors
    solution_ratios = workspace.dissolved_gas_ratios
    water_solution_ratios = workspace.dissolved_gas_water_ratios
    vaporized_ratios = workspace.vaporized_oil_ratios
    db_dx = derivatives.db_dx
    dr_dx = derivatives.dr_dx
    factor = workspace.stb_to_volume_factor
    stream_dq = dstream_dq[: 3 * STREAM_COMPONENTS * count].reshape(count, STREAM_COMPONENTS, 3)
    stream_dx = dstream_dx[: 3 * STREAM_COMPONENTS * count].reshape(count, STREAM_COMPONENTS, 3)
    stream_dq[:, :, :] = 0.0
    stream_dx[:, :, :] = 0.0

    stream_oil = 0.0
    stream_water = 0.0
    stream_gas = 0.0
    for index in range(count):
        if not cell_pressures[index] - connection_pressures[index] > 0.0:
            continue

        oil_scale = 1.0 / (oil_volume_factors[index] * factor)
        water_scale = 1.0 / (water_volume_factors[index] * factor)
        gas_scale = 1.0 / gas_volume_factors[index]
        solution_ratio = solution_ratios[index]
        vaporized_ratio = vaporized_ratios[index]
        water_solution_ratio = water_solution_ratios[index]
        surface_oil = oil_rates[index] * oil_scale
        surface_water = water_rates[index] * water_scale
        surface_free_gas = gas_rates[index] * gas_scale
        stream_oil += surface_oil + surface_free_gas * vaporized_ratio
        stream_water += surface_water
        stream_gas += (
            surface_free_gas + surface_oil * solution_ratio + surface_water * water_solution_ratio
        )

        # The reservoir volumes of the forward connections are components 3 to 5
        stream_dq[index, 3, 0] = 1.0
        stream_dq[index, 4, 1] = 1.0
        stream_dq[index, 5, 2] = 1.0
        stream_dq[index, 0, 0] = oil_scale
        stream_dq[index, 2, 0] = solution_ratio * oil_scale
        stream_dq[index, 1, 1] = water_scale
        stream_dq[index, 2, 1] = water_solution_ratio * water_scale
        stream_dq[index, 2, 2] = gas_scale
        stream_dq[index, 0, 2] = vaporized_ratio * gas_scale
        for unknown in range(3):
            d_surface_oil = -surface_oil * db_dx[index, 0, unknown] / oil_volume_factors[index]
            d_surface_water = (
                -surface_water * db_dx[index, 1, unknown] / water_volume_factors[index]
            )
            d_surface_free_gas = (
                -surface_free_gas * db_dx[index, 2, unknown] / gas_volume_factors[index]
            )
            stream_dx[index, 0, unknown] = (
                d_surface_oil
                + d_surface_free_gas * vaporized_ratio
                + surface_free_gas * dr_dx[index, 1, unknown]
            )
            stream_dx[index, 1, unknown] = d_surface_water
            stream_dx[index, 2, unknown] = (
                d_surface_free_gas
                + d_surface_oil * solution_ratio
                + surface_oil * dr_dx[index, 0, unknown]
                + d_surface_water * water_solution_ratio
                + surface_water * dr_dx[index, 2, unknown]
            )
    return stream_oil, stream_water, stream_gas


@numba.njit(cache=True, error_model="numpy")
def compute_connection_partials(
    workspace: PerforationWorkspace,
    derivatives: ConnectionDerivatives,
    count: Integer,
    radial_flow_constant: Number,
    is_injector: Boolean,
    relevant_oil: Number,
    relevant_water: Number,
    relevant_gas: Number,
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    connection_pressures: NumberArray[OneDimension],
    well_indices: NumberArray[OneDimension],
    dq_dpc_buffer: NumberArray[OneDimension],
    dq_dx_direct_buffer: NumberArray[OneDimension],
    dq_dqg_buffer: NumberArray[OneDimension],
    dq_dstream_buffer: NumberArray[OneDimension],
    dstream_dq_buffer: NumberArray[OneDimension],
    dstream_dx_buffer: NumberArray[OneDimension],
) -> Integer:
    """
    Differentiates the rate each connection has directly, for the status it has in the final
    solution.

    A connection that flows with the well has `rate = k * WI * mobility * drawdown`. One that flows
    against it, on a well that allows that, has the same with the drawdown reversed, for an
    injector, which takes back its injected phase with the total mobility of its cell, and takes the fluid of the well's stream in its proportions, for a producer: the
    reservoir volume `R` it takes is split by the phases the stream makes at its own cell, so that
    its rate is `-R * phi(stream)` and it depends on the stream. One with no drawdown has no rate
    and no derivative. A well index that depends on the connection's own gas rate, through the
    non-Darcy correction, adds that dependence.

    The outputs are filled as: `dq_dpc` `(count, 3)` against the pressure in
    the wellbore beside the connection; `dq_dx_direct` `(count, 3, 3)` against the cell's
    pressure, water saturation and gas saturation; `dq_dqg` `(count, 3)` against the
    connection's own gas rate; `dq_dstream` `(count, 3, 3)`, where entry `(i, a, c)` is the change
    of reversed producer connection `i`'s phase `a` with component `c` of the stream; and
    `dstream_dq` and `dstream_dx` as `compute_stream_partials` fills them. A reversed producer
    connection whose phase fractions cannot be found at its cell takes the proportions of the
    forward reservoir-condition rates, held fixed, and so has no `dq_dstream`.

    :param workspace: The well's perforation workspace, in double precision.
    :param derivatives: How the fluid properties at each connection change with the cell's unknowns.
    :param count: Number of flowing connections.
    :param radial_flow_constant: The unit system's radial flow constant.
    :param is_injector: Whether the well is an injector.
    :param relevant_oil: Positive if a forward connection flows oil.
    :param relevant_water: Positive if a forward connection flows water.
    :param relevant_gas: Positive if a forward connection flows gas.
    :param oil_rates: Final oil rate at each connection.
    :param water_rates: Final water rate at each connection.
    :param gas_rates: Final gas rate at each connection.
    :param connection_pressures: Final pressure at each connection.
    :param well_indices: Each connection's well index after the non-Darcy correction.
    :param dq_dpc_buffer: Output buffer.
    :param dq_dx_direct_buffer: Output buffer.
    :param dq_dqg_buffer: Output buffer.
    :param dq_dstream_buffer: Output buffer of `3 * STREAM_COMPONENTS * count` entries.
    :param dstream_dq_buffer: Output buffer of `3 * STREAM_COMPONENTS * count` entries.
    :param dstream_dx_buffer: Output buffer of `3 * STREAM_COMPONENTS * count` entries.
    :returns: How many connections take their fluid from the stream.
    """
    fluids = workspace.connection_fluids
    cell_pressures = fluids.pressures
    oil_mobilities = fluids.oil_mobilities
    water_mobilities = fluids.water_mobilities
    gas_mobilities = fluids.gas_mobilities
    oil_volume_factors = fluids.oil_formation_volume_factors
    water_volume_factors = fluids.water_formation_volume_factors
    gas_volume_factors = fluids.gas_formation_volume_factors
    solution_ratios = workspace.dissolved_gas_ratios
    water_solution_ratios = workspace.dissolved_gas_water_ratios
    vaporized_ratios = workspace.vaporized_oil_ratios
    volume_factor = workspace.stb_to_volume_factor
    conductivities = workspace.connection_conductivities
    d_factor = workspace.d_factor
    allows_crossflow = workspace.allows_crossflow
    dʎ_dx = derivatives.dʎ_dx
    db_dx = derivatives.db_dx
    dr_dx = derivatives.dr_dx
    sign = -1.0 if is_injector else 1.0
    relevant = (relevant_oil > 0.0, relevant_water > 0.0, relevant_gas > 0.0)
    # The injected phase flows with the total mobility of the cell (as `accumulate_rates` has it),
    # so its rate depends on every phase's mobility. A reversed connection takes it back the same way
    injects_with_total_mobility = is_injector and (
        int(relevant[0]) + int(relevant[1]) + int(relevant[2]) == 1
    )
    has_non_darcy = not math.isnan(d_factor)

    dq_dpc_buffer[: count * 3] = 0.0
    dq_dx_direct_buffer[: count * 9] = 0.0
    dq_dqg_buffer[: count * 3] = 0.0
    dq_dstream_buffer[: count * 3 * STREAM_COMPONENTS] = 0.0
    dstream_dq_buffer[: count * 3 * STREAM_COMPONENTS] = 0.0
    dstream_dx_buffer[: count * 3 * STREAM_COMPONENTS] = 0.0
    dq_dpc = dq_dpc_buffer[: count * 3].reshape(count, 3)
    dq_dx_direct = dq_dx_direct_buffer[: count * 9].reshape(count, 3, 3)
    dq_dqg = dq_dqg_buffer[: count * 3].reshape(count, 3)
    dq_dstream = dq_dstream_buffer[: count * 3 * STREAM_COMPONENTS].reshape(
        count, 3, STREAM_COMPONENTS
    )

    forward_oil = 0.0
    forward_water = 0.0
    forward_gas = 0.0
    reversed_count = 0
    for index in range(count):
        signed = sign * (cell_pressures[index] - connection_pressures[index])
        if signed > 0.0:
            forward_oil += oil_rates[index]
            forward_water += water_rates[index]
            forward_gas += gas_rates[index]
        elif signed < 0.0:
            reversed_count += 1

    forward_total = forward_oil + forward_water + forward_gas
    forward_fractions = (
        (forward_oil / forward_total, forward_water / forward_total, forward_gas / forward_total)
        if forward_total > 0.0
        else (0.0, 0.0, 0.0)
    )

    stream_oil = 0.0
    stream_water = 0.0
    stream_gas = 0.0
    if allows_crossflow and not is_injector and forward_total > 0.0 and reversed_count > 0:
        stream_oil, stream_water, stream_gas = compute_stream_partials(
            workspace=workspace,
            derivatives=derivatives,
            count=count,
            cell_pressures=cell_pressures,
            connection_pressures=connection_pressures,
            oil_rates=oil_rates,
            water_rates=water_rates,
            gas_rates=gas_rates,
            dstream_dq=dstream_dq_buffer,
            dstream_dx=dstream_dx_buffer,
        )

    stream_count = 0
    for index in range(count):
        signed = sign * (cell_pressures[index] - connection_pressures[index])
        if signed == 0:
            continue

        mobilities = (
            oil_mobilities[index],
            water_mobilities[index],
            gas_mobilities[index],
        )
        dʎ = (
            dʎ_dx[index, 0, 0],
            dʎ_dx[index, 0, 1],
            dʎ_dx[index, 0, 2],
            dʎ_dx[index, 1, 0],
            dʎ_dx[index, 1, 1],
            dʎ_dx[index, 1, 2],
            dʎ_dx[index, 2, 0],
            dʎ_dx[index, 2, 1],
            dʎ_dx[index, 2, 2],
        )
        factor = radial_flow_constant * well_indices[index]
        dwi_dqg = 0.0
        conductivity = conductivities[index]
        if has_non_darcy and not math.isnan(conductivity):
            gas_direction = (
                1.0 if gas_rates[index] > 0.0 else (-1.0 if gas_rates[index] < 0.0 else 0.0)
            )
            dwi_dqg = -(well_indices[index] ** 2) * d_factor * gas_direction / conductivity

        if signed > 0.0:
            for phase in range(3):
                if not relevant[phase]:
                    continue
                if injects_with_total_mobility:
                    mobility = mobilities[0] + mobilities[1] + mobilities[2]
                    dʎ_pressure = dʎ[0] + dʎ[3] + dʎ[6]
                    dʎ_water = dʎ[1] + dʎ[4] + dʎ[7]
                    dʎ_gas = dʎ[2] + dʎ[5] + dʎ[8]
                else:
                    mobility = mobilities[phase]
                    dʎ_pressure = dʎ[3 * phase + 0]
                    dʎ_water = dʎ[3 * phase + 1]
                    dʎ_gas = dʎ[3 * phase + 2]
                dq_dpc[index, phase] = -factor * mobility * sign
                dq_dx_direct[index, phase, 0] = factor * (dʎ_pressure * signed + mobility * sign)
                dq_dx_direct[index, phase, 1] = factor * dʎ_water * signed
                dq_dx_direct[index, phase, 2] = factor * dʎ_gas * signed
                dq_dqg[index, phase] = radial_flow_constant * mobility * signed * dwi_dqg
        elif allows_crossflow:
            reverse_drawdown = -signed
            if is_injector:
                for phase in range(3):
                    if not relevant[phase]:
                        continue
                    if injects_with_total_mobility:
                        mobility = mobilities[0] + mobilities[1] + mobilities[2]
                        dʎ_pressure = dʎ[0] + dʎ[3] + dʎ[6]
                        dʎ_water = dʎ[1] + dʎ[4] + dʎ[7]
                        dʎ_gas = dʎ[2] + dʎ[5] + dʎ[8]
                    else:
                        mobility = mobilities[phase]
                        dʎ_pressure = dʎ[3 * phase + 0]
                        dʎ_water = dʎ[3 * phase + 1]
                        dʎ_gas = dʎ[3 * phase + 2]
                    dq_dpc[index, phase] = factor * mobility
                    dq_dx_direct[index, phase, 0] = -factor * (
                        dʎ_pressure * reverse_drawdown + mobility
                    )
                    dq_dx_direct[index, phase, 1] = -factor * dʎ_water * reverse_drawdown
                    dq_dx_direct[index, phase, 2] = -factor * dʎ_gas * reverse_drawdown
                    dq_dqg[index, phase] = (
                        -radial_flow_constant * mobility * reverse_drawdown * dwi_dqg
                    )
            elif forward_total > 0.0:
                total_mobility = mobilities[0] + mobilities[1] + mobilities[2]
                total_pressure_derivative = dʎ[0] + dʎ[3] + dʎ[6]
                total_water_derivative = dʎ[1] + dʎ[4] + dʎ[7]
                total_gas_derivative = dʎ[2] + dʎ[5] + dʎ[8]
                reverse_rate = factor * total_mobility * reverse_drawdown
                oil_fraction, water_fraction, gas_fraction, volume, composed = (
                    get_mixture_fractions(
                        oil=stream_oil,
                        water=stream_water,
                        gas=stream_gas,
                        oil_formation_volume_factor=oil_volume_factors[index],
                        water_formation_volume_factor=water_volume_factors[index],
                        gas_formation_volume_factor=gas_volume_factors[index],
                        dissolved_gas_ratio=solution_ratios[index],
                        vaporized_oil_ratio=vaporized_ratios[index],
                        dissolved_gas_water_ratio=water_solution_ratios[index],
                        stb_to_volume_factor=volume_factor,
                    )
                )
                fractions = (
                    (oil_fraction, water_fraction, gas_fraction) if composed else forward_fractions
                )
                for phase in range(3):
                    fraction = fractions[phase]
                    dq_dpc[index, phase] = -factor * total_mobility * fraction
                    dq_dx_direct[index, phase, 0] = (
                        -factor
                        * (total_pressure_derivative * reverse_drawdown - total_mobility)
                        * fraction
                    )
                    dq_dx_direct[index, phase, 1] = (
                        -factor * total_water_derivative * reverse_drawdown * fraction
                    )
                    dq_dx_direct[index, phase, 2] = (
                        -factor * total_gas_derivative * reverse_drawdown * fraction
                    )
                    dq_dqg[index, phase] = (
                        -radial_flow_constant
                        * total_mobility
                        * reverse_drawdown
                        * dwi_dqg
                        * fraction
                    )

                if not composed:
                    # The split is that of the forward connections' reservoir volumes, `F_a / F`,
                    # so each phase of this connection follows them: the rates are `-R * F_a / F`
                    stream_count += 1
                    for phase in range(3):
                        for volume_phase in range(3):
                            dq_dstream[index, phase, 3 + volume_phase] = (
                                -reverse_rate
                                * ((1.0 if phase == volume_phase else 0.0) - fractions[phase])
                                / forward_total
                            )
                if composed:
                    stream_count += 1
                    add_phase_fraction_partials(
                        reverse_rate=reverse_rate,
                        fractions=fractions,
                        volume=volume,
                        stream=(stream_oil, stream_water, stream_gas),
                        oil_volume_factor=oil_volume_factors[index],
                        water_volume_factor=water_volume_factors[index],
                        gas_volume_factor=gas_volume_factors[index],
                        solution_ratio=solution_ratios[index],
                        vaporized_ratio=vaporized_ratios[index],
                        water_solution_ratio=water_solution_ratios[index],
                        volume_factor=volume_factor,
                        db_dx=db_dx[index],
                        dr_dx=dr_dx[index],
                        dq_dx_direct=dq_dx_direct[index],
                        dq_dstream=dq_dstream[index],
                    )
    return stream_count


@numba.njit(cache=True, error_model="numpy")
def add_phase_fraction_partials(
    reverse_rate: Number,
    fractions: tuple[Number, Number, Number],
    volume: Number,
    stream: tuple[Number, Number, Number],
    oil_volume_factor: Number,
    water_volume_factor: Number,
    gas_volume_factor: Number,
    solution_ratio: Number,
    vaporized_ratio: Number,
    water_solution_ratio: Number,
    volume_factor: Number,
    db_dx: NumberArray[TwoDimensions],
    dr_dx: NumberArray[TwoDimensions],
    dq_dx_direct: NumberArray[TwoDimensions],
    dq_dstream: NumberArray[TwoDimensions],
) -> None:
    """
    Adds the part of a reversed producer connection's rates that comes from how the phases the
    stream makes at its cell are split, `-R * phi`, to its derivatives.

    The split `phi = u / V` depends on the stream, which fills `dq_dstream`, and on the cell's own
    formation volume factors and gas ratios, which add to `dq_dx_direct`.

    :param reverse_rate: The reservoir volume `R` the connection takes.
    :param fractions: The oil, water and gas fractions `phi` of the volume the stream makes.
    :param volume: The volume `V` the stream makes at the cell.
    :param stream: The surface oil, water and gas rates of the stream.
    :param oil_volume_factor: `Bo` of the cell.
    :param water_volume_factor: `Bw` of the cell.
    :param gas_volume_factor: `Bg` of the cell.
    :param solution_ratio: `Rs` of the cell.
    :param vaporized_ratio: `Rv` of the cell.
    :param water_solution_ratio: `Rsw` of the cell.
    :param volume_factor: Reservoir volume of a stock-tank barrel.
    :param db_dx: Shape `(3, 3)`, how `Bo`, `Bw` and `Bg` of the cell change with its unknowns.
    :param dr_dx: Shape `(3, 3)`, how `Rs`, `Rv` and `Rsw` of the cell change with its unknowns.
    :param dq_dx_direct: Shape `(3, 3)`, added to.
    :param dq_dstream: Shape `(3, STREAM_COMPONENTS)`, whose first three columns are written.
    """
    denominator = 1.0 - solution_ratio * vaporized_ratio
    oil_scale = oil_volume_factor * volume_factor / denominator
    water_scale = water_volume_factor * volume_factor
    gas_scale = gas_volume_factor / denominator
    # How each phase volume `u` changes with each component of the stream
    dq_dstream[0, 0] = oil_scale
    dq_dstream[0, 1] = vaporized_ratio * water_solution_ratio * oil_scale
    dq_dstream[0, 2] = -vaporized_ratio * oil_scale
    dq_dstream[1, 0] = 0.0
    dq_dstream[1, 1] = water_scale
    dq_dstream[1, 2] = 0.0
    dq_dstream[2, 0] = -solution_ratio * gas_scale
    dq_dstream[2, 1] = -water_solution_ratio * gas_scale
    dq_dstream[2, 2] = gas_scale
    for component in range(3):
        total = dq_dstream[0, component] + dq_dstream[1, component] + dq_dstream[2, component]
        for phase in range(3):
            dq_dstream[phase, component] = (
                -reverse_rate * (dq_dstream[phase, component] - fractions[phase] * total) / volume
            )

    free_gas = stream[2] - water_solution_ratio * stream[1]
    oil_numerator = stream[0] - vaporized_ratio * free_gas
    gas_numerator = free_gas - solution_ratio * stream[0]
    for unknown in range(3):
        d_denominator = -(dr_dx[0, unknown] * vaporized_ratio + solution_ratio * dr_dx[1, unknown])
        d_free_gas = -dr_dx[2, unknown] * stream[1]
        d_oil_volume = (
            (-dr_dx[1, unknown] * free_gas - vaporized_ratio * d_free_gas)
            * oil_volume_factor
            * volume_factor
            / denominator
            + oil_numerator * db_dx[0, unknown] * volume_factor / denominator
            - oil_numerator * oil_volume_factor * volume_factor * d_denominator / denominator**2
        )
        d_water_volume = stream[1] * db_dx[1, unknown] * volume_factor
        d_gas_volume = (
            (d_free_gas - dr_dx[0, unknown] * stream[0]) * gas_volume_factor / denominator
            + gas_numerator * db_dx[2, unknown] / denominator
            - gas_numerator * gas_volume_factor * d_denominator / denominator**2
        )
        d_total = d_oil_volume + d_water_volume + d_gas_volume
        d_volumes = (d_oil_volume, d_water_volume, d_gas_volume)
        for phase in range(3):
            d_fraction = (d_volumes[phase] - fractions[phase] * d_total) / volume
            dq_dx_direct[phase, unknown] -= reverse_rate * d_fraction


@numba.njit(cache=True, error_model="numpy")
def solve_system(
    system: NumberArray[AnyDimension], right_hand_side: NumberArray[AnyDimension]
) -> NumberArray[AnyDimension]:
    """
    Solves `system @ x = right_hand_side`, in the least-squares sense if `system` is singular.

    :param system: Square matrix.
    :param right_hand_side: One column per right-hand side.
    :returns: The solution, all `NaN` if either input has a value that is not finite.
    """
    if not (np.isfinite(system).all() and np.isfinite(right_hand_side).all()):
        return np.full(right_hand_side.shape, np.nan)
    try:
        solution = np.linalg.solve(system, right_hand_side)
    except Exception:
        solution = np.linalg.lstsq(system, right_hand_side)[0]
    return solution


@numba.njit(cache=True, error_model="numpy")
def solve_rate_derivatives_by_pressure(
    count: Integer,
    stream_count: Integer,
    dq_dpc_buffer: NumberArray[OneDimension],
    dq_dx_direct_buffer: NumberArray[OneDimension],
    dq_dqg_buffer: NumberArray[OneDimension],
    dq_dstream_buffer: NumberArray[OneDimension],
    dstream_dq_buffer: NumberArray[OneDimension],
    dstream_dx_buffer: NumberArray[OneDimension],
    dpc_dq_buffer: NumberArray[OneDimension],
    dpc_dx_buffer: NumberArray[OneDimension],
    dpc_dbhp: NumberArray[OneDimension],
    stream_dpc_buffer: NumberArray[OneDimension],
    stream_dcells_buffer: NumberArray[OneDimension],
    stream_total_buffer: NumberArray[OneDimension],
    system_buffer: NumberArray[OneDimension],
    right_hand_side_buffer: NumberArray[OneDimension],
    dq_dx_buffer: NumberArray[OneDimension],
    dq_dbhp: NumberArray[OneDimension],
) -> None:
    """
    Solves for the total derivatives of the connection rates by implicit differentiation, in the
    `count` unknown pressures at the connections.

    Each connection's rates depend on the others only through the pressures in the wellbore, and
    on their own gas rate through the non-Darcy correction, which is a three by three solve at the
    connection. With that folded in, the rates are a function of the pressures, and substituting
    them into how the pressures depend on the rates leaves a system `count` by `count`.

    A producer's reversed connections take their fluid from the stream the forward ones make, so
    each of their rates also depends on the three components of that stream. The stream depends
    on the forward connections only through their pressures and cells, so it adds a rank three
    term to the system, and the rates follow from the pressures and the stream's own change. With
    uniform pressures, or pressures that do not depend on the rates, no system is solved at all.

    `dq_dpc_buffer`, `dq_dx_direct_buffer` and `dq_dstream_buffer` are overwritten with the same
    derivatives after the non-Darcy correction.

    :param count: Number of flowing connections.
    :param stream_count: How many connections take their fluid from the stream, as
        `compute_connection_partials` returns it. With none, the system is that of the
        connections alone.
    :param dq_dpc_buffer: As `compute_connection_partials` fills it.
    :param dq_dx_direct_buffer: As `compute_connection_partials` fills it.
    :param dq_dqg_buffer: As `compute_connection_partials` fills it.
    :param dq_dstream_buffer: As `compute_connection_partials` fills it.
    :param dstream_dq_buffer: As `compute_connection_partials` fills it.
    :param dstream_dx_buffer: As `compute_connection_partials` fills it.
    :param dpc_dq_buffer: As `differentiate_pressures` fills it.
    :param dpc_dx_buffer: As `differentiate_pressures_with_cells` fills it.
    :param dpc_dbhp: As `differentiate_pressures` fills it.
    :param stream_dpc_buffer: Buffer of at least `STREAM_COMPONENTS * count` entries.
    :param stream_dcells_buffer: Buffer of at least `3 * STREAM_COMPONENTS * count` entries.
    :param stream_total_buffer: Buffer of at least `STREAM_COMPONENTS * (3 * count + 1)` entries.
    :param system_buffer: Buffer of at least `count ** 2` entries.
    :param right_hand_side_buffer: Buffer of at least `count * (3 * count + 1)` entries.
    :param dq_dx_buffer: Output buffer, filled as shape `(3 * count, 3 * count)`.
    :param dq_dbhp: Output buffer of `3 * count` entries.
    """
    size = 3 * count
    dq_dpc = dq_dpc_buffer[: 3 * count].reshape(count, 3)
    dq_dx_direct = dq_dx_direct_buffer[: 9 * count].reshape(count, 3, 3)
    dq_dqg = dq_dqg_buffer[: 3 * count].reshape(count, 3)
    dq_dstream = dq_dstream_buffer[: 3 * STREAM_COMPONENTS * count].reshape(
        count, 3, STREAM_COMPONENTS
    )
    dpc_dq = dpc_dq_buffer[: count * size].reshape(count, size)
    dpc_dx = dpc_dx_buffer[: count * size].reshape(count, size)
    system = system_buffer[: count * count].reshape(count, count)
    right_hand_side = right_hand_side_buffer[: count * (size + 1)].reshape(count, size + 1)
    dq_dx = dq_dx_buffer[: size * size].reshape(size, size)

    for index in range(count):
        gas_scale = 1.0 / (1.0 - dq_dqg[index, 2])
        dq_dpc[index, 2] *= gas_scale
        dq_dpc[index, 1] += dq_dqg[index, 1] * dq_dpc[index, 2]
        dq_dpc[index, 0] += dq_dqg[index, 0] * dq_dpc[index, 2]
        for unknown in range(3):
            dq_dx_direct[index, 2, unknown] *= gas_scale
            dq_dx_direct[index, 1, unknown] += dq_dqg[index, 1] * dq_dx_direct[index, 2, unknown]
            dq_dx_direct[index, 0, unknown] += dq_dqg[index, 0] * dq_dx_direct[index, 2, unknown]
        if stream_count > 0:
            for component in range(STREAM_COMPONENTS):
                dq_dstream[index, 2, component] *= gas_scale
                dq_dstream[index, 1, component] += (
                    dq_dqg[index, 1] * dq_dstream[index, 2, component]
                )
                dq_dstream[index, 0, component] += (
                    dq_dqg[index, 0] * dq_dstream[index, 2, component]
                )

    if stream_count > 0:
        solve_stream_pressures(
            count=count,
            dq_dpc=dq_dpc,
            dq_dx_direct=dq_dx_direct,
            dq_dstream=dq_dstream,
            dstream_dq=dstream_dq_buffer[: 3 * STREAM_COMPONENTS * count].reshape(
                count, STREAM_COMPONENTS, 3
            ),
            dstream_dx=dstream_dx_buffer[: 3 * STREAM_COMPONENTS * count].reshape(
                count, STREAM_COMPONENTS, 3
            ),
            dpc_dq=dpc_dq,
            dpc_dx=dpc_dx,
            dpc_dbhp=dpc_dbhp,
            stream_dpc=stream_dpc_buffer[: STREAM_COMPONENTS * count].reshape(
                STREAM_COMPONENTS, count
            ),
            stream_dcells=stream_dcells_buffer[: STREAM_COMPONENTS * size].reshape(
                STREAM_COMPONENTS, size
            ),
            stream_total=stream_total_buffer[: STREAM_COMPONENTS * (size + 1)].reshape(
                STREAM_COMPONENTS, size + 1
            ),
            system=system,
            right_hand_side=right_hand_side,
            dq_dx=dq_dx,
            dq_dbhp=dq_dbhp,
        )
        return

    for row in range(count):
        for column in range(count):
            total = 0.0
            for phase in range(3):
                total += dpc_dq[row, 3 * column + phase] * dq_dpc[column, phase]
            system[row, column] = -total
        system[row, row] += 1.0
        for column in range(count):
            for unknown in range(3):
                total = dpc_dx[row, 3 * column + unknown]
                for phase in range(3):
                    total += dpc_dq[row, 3 * column + phase] * dq_dx_direct[column, phase, unknown]
                right_hand_side[row, 3 * column + unknown] = total
        right_hand_side[row, size] = dpc_dbhp[row]

    solution = solve_system(system=system, right_hand_side=right_hand_side)

    for index in range(count):
        for phase in range(3):
            row = 3 * index + phase
            for column in range(size):
                dq_dx[row, column] = dq_dpc[index, phase] * solution[index, column]
            for unknown in range(3):
                dq_dx[row, 3 * index + unknown] += dq_dx_direct[index, phase, unknown]
            dq_dbhp[row] = dq_dpc[index, phase] * solution[index, size]


@numba.njit(cache=True, error_model="numpy")
def solve_stream_pressures(
    count: Integer,
    dq_dpc: NumberArray[TwoDimensions],
    dq_dx_direct: NumberArray[ThreeDimensions],
    dq_dstream: NumberArray[ThreeDimensions],
    dstream_dq: NumberArray[ThreeDimensions],
    dstream_dx: NumberArray[ThreeDimensions],
    dpc_dq: NumberArray[TwoDimensions],
    dpc_dx: NumberArray[TwoDimensions],
    dpc_dbhp: NumberArray[OneDimension],
    stream_dpc: NumberArray[TwoDimensions],
    stream_dcells: NumberArray[TwoDimensions],
    stream_total: NumberArray[TwoDimensions],
    system: NumberArray[TwoDimensions],
    right_hand_side: NumberArray[TwoDimensions],
    dq_dx: NumberArray[TwoDimensions],
    dq_dbhp: NumberArray[OneDimension],
) -> None:
    """
    Solves the rate derivatives of a well whose reversed producer connections take their fluid from
    the stream of the forward ones, as `solve_rate_derivatives_by_pressure` describes.

    With `dW = stream_dpc * dpc + stream_dcells * dx` the change of the stream, every connection's
    rate is `dq = dq_dpc * dpc + dq_dx_direct * dx + dq_dstream * dW`, and the pressures solve
    `dpc = dpc_dq * dq + dpc_dx * dx + dpc_dbhp * dbhp`. Folding the stream into the pressures
    leaves `count` equations whose matrix is the connections' own less a low rank term.

    :param count: Number of flowing connections.
    :param dq_dpc: Shape `(count, 3)`, after the non-Darcy correction.
    :param dq_dx_direct: Shape `(count, 3, 3)`, after the non-Darcy correction.
    :param dq_dstream: Shape `(count, 3, STREAM_COMPONENTS)`, after the non-Darcy correction.
    :param dstream_dq: Shape `(count, STREAM_COMPONENTS, 3)`, as `compute_stream_partials` fills it.
    :param dstream_dx: Shape `(count, STREAM_COMPONENTS, 3)`, as `compute_stream_partials` fills it.
    :param dpc_dq: Shape `(count, 3 * count)`.
    :param dpc_dx: Shape `(count, 3 * count)`.
    :param dpc_dbhp: Shape `(count,)`.
    :param stream_dpc: Shape `(STREAM_COMPONENTS, count)`, written.
    :param stream_dcells: Shape `(STREAM_COMPONENTS, 3 * count)`, written.
    :param stream_total: Shape `(STREAM_COMPONENTS, 3 * count + 1)`, written.
    :param system: Shape `(count, count)`, written.
    :param right_hand_side: Shape `(count, 3 * count + 1)`, written.
    :param dq_dx: Output, shape `(3 * count, 3 * count)`.
    :param dq_dbhp: Output of `3 * count` entries.
    """
    size = 3 * count
    for index in range(count):
        for component in range(STREAM_COMPONENTS):
            along = 0.0
            for phase in range(3):
                along += dstream_dq[index, component, phase] * dq_dpc[index, phase]
            stream_dpc[component, index] = along
            for unknown in range(3):
                across = dstream_dx[index, component, unknown]
                for phase in range(3):
                    across += (
                        dstream_dq[index, component, phase] * dq_dx_direct[index, phase, unknown]
                    )
                stream_dcells[component, 3 * index + unknown] = across

    pressures_ignore_rates = True
    for row in range(count):
        for column in range(size):
            if dpc_dq[row, column] != 0.0 or dpc_dx[row, column] != 0.0:
                pressures_ignore_rates = False
                break
        if not pressures_ignore_rates:
            break

    if pressures_ignore_rates:
        for row in range(count):
            for column in range(size):
                right_hand_side[row, column] = 0.0
            right_hand_side[row, size] = dpc_dbhp[row]
    else:
        for row in range(count):
            # How the pressure here depends on each component of the stream, through the reversed
            # connections. The last column of `stream_total` holds it, which is written after
            for component in range(STREAM_COMPONENTS):
                through = 0.0
                for other in range(count):
                    for phase in range(3):
                        through += (
                            dpc_dq[row, 3 * other + phase] * dq_dstream[other, phase, component]
                        )
                stream_total[component, size] = through
            for column in range(count):
                total = 0.0
                for phase in range(3):
                    total += dpc_dq[row, 3 * column + phase] * dq_dpc[column, phase]
                for component in range(STREAM_COMPONENTS):
                    total += stream_total[component, size] * stream_dpc[component, column]
                system[row, column] = -total
            system[row, row] += 1.0
            for column in range(count):
                for unknown in range(3):
                    total = dpc_dx[row, 3 * column + unknown]
                    for phase in range(3):
                        total += (
                            dpc_dq[row, 3 * column + phase] * dq_dx_direct[column, phase, unknown]
                        )
                    for component in range(STREAM_COMPONENTS):
                        total += (
                            stream_total[component, size]
                            * stream_dcells[component, 3 * column + unknown]
                        )
                    right_hand_side[row, 3 * column + unknown] = total
            right_hand_side[row, size] = dpc_dbhp[row]
        solved = solve_system(system=system, right_hand_side=right_hand_side)
        for row in range(count):
            for column in range(size + 1):
                right_hand_side[row, column] = solved[row, column]
    solution = right_hand_side

    for component in range(STREAM_COMPONENTS):
        for column in range(size):
            total = stream_dcells[component, column]
            for index in range(count):
                total += stream_dpc[component, index] * solution[index, column]
            stream_total[component, column] = total
        total = 0.0
        for index in range(count):
            total += stream_dpc[component, index] * solution[index, size]
        stream_total[component, size] = total

    for index in range(count):
        for phase in range(3):
            row = 3 * index + phase
            for column in range(size):
                value = dq_dpc[index, phase] * solution[index, column]
                for component in range(STREAM_COMPONENTS):
                    value += dq_dstream[index, phase, component] * stream_total[component, column]
                dq_dx[row, column] = value
            for unknown in range(3):
                dq_dx[row, 3 * index + unknown] += dq_dx_direct[index, phase, unknown]
            value = dq_dpc[index, phase] * solution[index, size]
            for component in range(STREAM_COMPONENTS):
                value += dq_dstream[index, phase, component] * stream_total[component, size]
            dq_dbhp[row] = value


@numba.njit(cache=True, error_model="numpy")
def convert_to_surface(
    workspace: PerforationWorkspace,
    derivatives: ConnectionDerivatives,
    count: Integer,
    is_injector: Boolean,
    oil_rates: NumberArray[OneDimension],
    water_rates: NumberArray[OneDimension],
    gas_rates: NumberArray[OneDimension],
    dq_dx_buffer: NumberArray[OneDimension],
    dq_dbhp: NumberArray[OneDimension],
    dqs_dx_buffer: NumberArray[OneDimension],
    dqs_dbhp: NumberArray[OneDimension],
) -> None:
    """
    Turns the derivatives of the reservoir-condition connection rates into those of the
    surface-condition component rates: stock-tank oil, stock-tank water and standard gas.

    A producing connection brings the gas its oil holds in solution and the oil its gas carries as
    vapor to the surface. An injector's phase is pure, so none of its connections do. The
    formation volume factors, `Rs` and `Rv` change with the cell's pressure, which adds to the
    derivative against that pressure.

    :param workspace: The well's perforation workspace, in double precision.
    :param derivatives: How the fluid properties at each connection change with the cell's unknowns.
    :param count: Number of flowing connections.
    :param is_injector: Whether the well is an injector.
    :param oil_rates: Final oil rate at each connection.
    :param water_rates: Final water rate at each connection.
    :param gas_rates: Final gas rate at each connection.
    :param dq_dx_buffer: The connection rates against the cell unknowns, as `(3n, 3n)`.
    :param dq_dbhp: The connection rates against the bottom-hole pressure.
    :param dqs_dx_buffer: Output buffer, filled as `(3n, 3n)`.
    :param dqs_dbhp: Output buffer of `3n` entries.
    """
    fluids = workspace.connection_fluids
    oil_volume_factors = fluids.oil_formation_volume_factors
    water_volume_factors = fluids.water_formation_volume_factors
    gas_volume_factors = fluids.gas_formation_volume_factors
    solution_ratios = workspace.dissolved_gas_ratios
    water_solution_ratios = workspace.dissolved_gas_water_ratios
    vaporized_ratios = workspace.vaporized_oil_ratios
    db_dx = derivatives.db_dx
    dr_dx = derivatives.dr_dx
    size = 3 * count
    factor = workspace.stb_to_volume_factor
    dq_dx = dq_dx_buffer[: size * size].reshape(size, size)
    dqs_dx = dqs_dx_buffer[: size * size].reshape(size, size)

    for index in range(count):
        oil_rate = oil_rates[index]
        water_rate = water_rates[index]
        gas_rate = gas_rates[index]
        oil_volume_factor = oil_volume_factors[index]
        water_volume_factor = water_volume_factors[index]
        gas_volume_factor = gas_volume_factors[index]
        solution_ratio = solution_ratios[index]
        vaporized_ratio = vaporized_ratios[index]
        water_solution_ratio = water_solution_ratios[index]
        carries = 0.0 if is_injector else 1.0

        oil_to_oil = 1.0 / (oil_volume_factor * factor)
        gas_to_oil = carries * vaporized_ratio / gas_volume_factor
        water_to_water = 1.0 / (water_volume_factor * factor)
        oil_to_gas = carries * solution_ratio / (oil_volume_factor * factor)
        water_to_gas = carries * water_solution_ratio / (water_volume_factor * factor)
        gas_to_gas = 1.0 / gas_volume_factor

        surface_oil_base = oil_rate * oil_to_oil
        free_gas_base = gas_rate * gas_to_gas
        surface_water_base = water_rate * water_to_water

        oil_row = 3 * index
        for column in range(size):
            dqs_dx[oil_row, column] = (
                oil_to_oil * dq_dx[oil_row, column] + gas_to_oil * dq_dx[oil_row + 2, column]
            )
            dqs_dx[oil_row + 1, column] = water_to_water * dq_dx[oil_row + 1, column]
            dqs_dx[oil_row + 2, column] = (
                oil_to_gas * dq_dx[oil_row, column]
                + water_to_gas * dq_dx[oil_row + 1, column]
                + gas_to_gas * dq_dx[oil_row + 2, column]
            )

        for unknown in range(3):
            dqo_base_dx = -oil_rate * db_dx[index, 0, unknown] / (oil_volume_factor**2 * factor)
            dqg_base_dx = -gas_rate * db_dx[index, 2, unknown] / gas_volume_factor**2
            dqs_dx[oil_row, oil_row + unknown] += dqo_base_dx + carries * (
                dr_dx[index, 1, unknown] * free_gas_base + vaporized_ratio * dqg_base_dx
            )
            dqw_base_dx = (
                -water_rate * db_dx[index, 1, unknown] / (water_volume_factor**2 * factor)
            )
            dqs_dx[oil_row + 1, oil_row + unknown] += dqw_base_dx
            dqs_dx[oil_row + 2, oil_row + unknown] += dqg_base_dx + carries * (
                dr_dx[index, 0, unknown] * surface_oil_base
                + solution_ratio * dqo_base_dx
                + dr_dx[index, 2, unknown] * surface_water_base
                + water_solution_ratio * dqw_base_dx
            )

        dqs_dbhp[oil_row] = oil_to_oil * dq_dbhp[oil_row] + gas_to_oil * dq_dbhp[oil_row + 2]
        dqs_dbhp[oil_row + 1] = water_to_water * dq_dbhp[oil_row + 1]
        dqs_dbhp[oil_row + 2] = (
            oil_to_gas * dq_dbhp[oil_row]
            + water_to_gas * dq_dbhp[oil_row + 1]
            + gas_to_gas * dq_dbhp[oil_row + 2]
        )


@numba.njit(cache=True, error_model="numpy")
def write_well_derivatives(
    count: Integer,
    active_rows: NumberArray[OneDimension],
    start: Integer,
    n_compiled: Integer,
    well_row: Integer,
    block_start: Integer,
    dq_dx_buffer: NumberArray[OneDimension],
    dq_dbhp: NumberArray[OneDimension],
    dqs_dx_buffer: NumberArray[OneDimension],
    dqs_dbhp: NumberArray[OneDimension],
    dq_dx_connection: NumberArray[OneDimension],
    dqs_dx_connection: NumberArray[OneDimension],
    dq_dbhp_connection: NumberArray[AnyDimension],
    dqs_dbhp_connection: NumberArray[AnyDimension],
    dq_dx_well: NumberArray[AnyDimension],
    dqs_dx_well: NumberArray[AnyDimension],
    dq_dbhp_well: NumberArray[AnyDimension],
    dqs_dbhp_well: NumberArray[AnyDimension],
) -> None:
    """
    Writes a well's derivatives into its place in the workspace arrays, and sums them into the
    derivatives of the well's own total rates.

    The well's compiled connections that are not flowing get zero rows and columns.

    :param count: Number of flowing connections.
    :param active_rows: The flowing connections' rows in the compiled system, in order.
    :param start: The well's first connection row in the compiled system.
    :param n_compiled: The number of connections the well has, flowing or not.
    :param well_row: The well's row.
    :param block_start: Where the well's block starts in the flat block arrays.
    :param dq_dx_buffer: Scratch `(3 * count, 3 * count)`: connection rates against cells.
    :param dq_dbhp: Scratch `(3 * count,)`: connection rates against the BHP.
    :param dqs_dx_buffer: Scratch `(3 * count, 3 * count)`: surface rates against cells.
    :param dqs_dbhp: Scratch `(3 * count,)`: surface rates against the BHP.
    :param dq_dx_connection: Workspace array written.
    :param dqs_dx_connection: Workspace array written.
    :param dq_dbhp_connection: Workspace array written.
    :param dqs_dbhp_connection: Workspace array written.
    :param dq_dx_well: Workspace array written.
    :param dqs_dx_well: Workspace array written.
    :param dq_dbhp_well: Workspace array written.
    :param dqs_dbhp_well: Workspace array written.
    """
    size = 3 * count
    full_size = 3 * n_compiled
    dq_dx = dq_dx_buffer[: size * size].reshape(size, size)
    dqs_dx = dqs_dx_buffer[: size * size].reshape(size, size)
    block_end = block_start + full_size * full_size

    dq_dx_connection[block_start:block_end] = 0.0
    dqs_dx_connection[block_start:block_end] = 0.0
    dq_dbhp_connection[start : start + n_compiled] = 0.0
    dqs_dbhp_connection[start : start + n_compiled] = 0.0
    dq_dx_well[start : start + n_compiled] = 0.0
    dqs_dx_well[start : start + n_compiled] = 0.0

    for index in range(count):
        local_row = active_rows[index] - start
        for phase in range(3):
            row = 3 * index + phase
            for other in range(count):
                local_column = active_rows[other] - start
                for unknown in range(3):
                    offset = block_start + (3 * local_row + phase) * full_size + 3 * local_column
                    dq_dx_connection[offset + unknown] = dq_dx[row, 3 * other + unknown]
                    dqs_dx_connection[offset + unknown] = dqs_dx[row, 3 * other + unknown]
            dq_dbhp_connection[active_rows[index], phase] = dq_dbhp[row]
            dqs_dbhp_connection[active_rows[index], phase] = dqs_dbhp[row]

    for other in range(count):
        for phase in range(3):
            for unknown in range(3):
                total = 0.0
                surface_total = 0.0
                for index in range(count):
                    total += dq_dx[3 * index + phase, 3 * other + unknown]
                    surface_total += dqs_dx[3 * index + phase, 3 * other + unknown]
                dq_dx_well[active_rows[other], phase, unknown] = total
                dqs_dx_well[active_rows[other], phase, unknown] = surface_total

    for phase in range(3):
        total = 0.0
        surface_total = 0.0
        for index in range(count):
            total += dq_dbhp[3 * index + phase]
            surface_total += dqs_dbhp[3 * index + phase]
        dq_dbhp_well[well_row, phase] = total
        dqs_dbhp_well[well_row, phase] = surface_total


class WellDerivatives(typing.NamedTuple):
    """
    One well's derivatives, as views of its place in a `WellsWorkspace`.

    Phases are ordered oil, water, gas, and a cell's unknowns pressure, water saturation, gas
    saturation. The connections are all of the well's compiled connections, in order, and a
    connection that is not flowing has zero rows and columns.
    """

    dq_dx: NumberArray[AnyDimension]
    """Shape `(3 * n, 3 * n)`. Reservoir-condition connection rates against every cell's unknowns."""

    dqs_dx: NumberArray[AnyDimension]
    """Shape `(3 * n, 3 * n)`. Surface-condition component rates against every cell's unknowns."""

    dq_dbhp: NumberArray[AnyDimension]
    """Shape `(n, 3)`. Reservoir-condition connection rates against the bottom-hole pressure."""

    dqs_dbhp: NumberArray[AnyDimension]
    """Shape `(n, 3)`. Surface-condition component rates against the bottom-hole pressure."""

    dq_dx_well: NumberArray[AnyDimension]
    """Shape `(n, 3, 3)`. The well's total reservoir-condition rates against each cell's unknowns."""

    dqs_dx_well: NumberArray[AnyDimension]
    """Shape `(n, 3, 3)`. The well's total surface-condition rates against each cell's unknowns."""

    dq_dbhp_well: NumberArray[AnyDimension]
    """Shape `(3,)`. The well's total reservoir-condition rates against its bottom-hole pressure."""

    dqs_dbhp_well: NumberArray[AnyDimension]
    """Shape `(3,)`. The well's total surface-condition rates against its bottom-hole pressure."""

    dthp_dbhp: Number
    """The well's tubing head pressure against its bottom-hole pressure. `NaN` if it has none."""

    dthp_dx: NumberArray[AnyDimension]
    """Shape `(n, 3)`. The well's tubing head pressure against each cell's unknowns."""


class ControlDerivatives(typing.NamedTuple):
    """
    The derivatives of the quantity a well is controlled on, as the row of the well's control
    equation `quantity - target = 0` in a fully implicit Jacobian.
    """

    quantity: str
    """
    What the well is controlled on: `"bhp"`, `"thp"`, `"surface_rate"`, `"reservoir_rate"`, or
    `"none"` for a well that is shut, shut in by an economic limit, or has no control.
    """

    dr_dx: NumberArray[AnyDimension]
    """
    Shape `(n, 3)`, over all of the well's compiled connections. How the quantity changes with the
    pressure, water saturation and third unknown of each connection's cell.
    """

    dr_dbhp: Number
    """How the quantity changes with the well's bottom-hole pressure."""


def get_mode_quantity(
    *, controls: CompiledWellControls, well_row: Integer, mode: Integer, is_injector: Boolean
) -> tuple[str, PhaseValues]:
    """
    Finds the quantity a control mode holds a well to.

    :param controls: The compiled controls the well belongs to.
    :param well_row: The well's row.
    :param mode: The control mode tag, of an injector or of a producer.
    :param is_injector: Whether the well is an injector.
    :returns: `"bhp"`, `"thp"`, `"reservoir_rate"`, `"surface_rate"` or `"none"` for a mode that
        holds the well to nothing, and the weights of the phases a rate counts.
    """
    quantity: str
    phases = ALL_PHASES

    if is_injector:
        injected = phase_mask(controls.injected_phases[well_row])
        if mode == InjectorControlModeTag.BHP:
            quantity = "bhp"
        elif mode == InjectorControlModeTag.THP:
            quantity = "thp"
        elif mode == InjectorControlModeTag.RATE:
            quantity, phases = "surface_rate", injected
        elif mode == InjectorControlModeTag.RESERVOIR_VOLUME_RATE:
            quantity, phases = "reservoir_rate", injected
        else:
            return "none", ALL_PHASES
    elif mode == ProducerControlModeTag.BHP:
        quantity = "bhp"
    elif mode == ProducerControlModeTag.THP:
        quantity = "thp"
    elif mode == ProducerControlModeTag.RESERVOIR_VOLUME_RATE:
        quantity = "reservoir_rate"
    elif mode == ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE:
        oil, water, gas = controls.surface_rate_weights[well_row]
        quantity, phases = "surface_rate", PhaseValues(oil=oil, water=water, gas=gas)
    elif mode in (
        ProducerControlModeTag.OIL_RATE,
        ProducerControlModeTag.WATER_RATE,
        ProducerControlModeTag.GAS_RATE,
        ProducerControlModeTag.LIQUID_RATE,
    ):
        quantity = "surface_rate"
        phases = RATE_QUANTITY_PHASES[
            {  # type: ignore[arg-type]
                ProducerControlModeTag.OIL_RATE: RateQuantityTag.OIL,
                ProducerControlModeTag.WATER_RATE: RateQuantityTag.WATER,
                ProducerControlModeTag.GAS_RATE: RateQuantityTag.GAS,
                ProducerControlModeTag.LIQUID_RATE: RateQuantityTag.LIQUID,
            }[mode]
        ]
    else:
        return "none", ALL_PHASES
    return quantity, phases


def get_control_quantity(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> tuple[str, PhaseValues]:
    """
    Finds the quantity a well is held to, which is its binding limit if one limited it in the last
    solve, else the control it was given, else the control its group allocated it.

    :param compiled_system: The compiled well system `workspace` was resolved against.
    :param workspace: A workspace the well has been resolved into.
    :param well_row: The well's row in `compiled_system`.
    :returns: `"bhp"`, `"thp"`, `"reservoir_rate"`, `"surface_rate"` or `"none"` (a well that is
        shut, shut in or held to nothing), and the weights of the phases a rate counts.
    """
    if math.isnan(workspace.bhps[well_row]) or workspace.economic_shutins[well_row]:
        return "none", ALL_PHASES

    controls = compiled_system.controls
    is_injector = bool(controls.well_kinds[well_row] == WellKind.INJECTOR)
    limit_row = workspace.active_limit_rows[well_row]
    mode = controls.control_modes[well_row]
    target_rate = controls.target_rates[well_row]
    group_mode = workspace.group_control_modes[well_row]
    group_tag = InjectorControlModeTag.GROUP if is_injector else ProducerControlModeTag.GROUP
    if mode == group_tag and group_mode != UNSET_INT:
        mode = group_mode
        target_rate = workspace.group_target_rates[well_row]

    if compiled_system.open_statuses[well_row] == STOPPED_WELL_TAG or is_held_to_zero_rate(
        is_injector=is_injector, control_mode=mode, target_rate=target_rate
    ):
        # Resolved as a stopped well, whatever it was asked for: held to no flow in total, of
        # every phase at the surface for a producer and of the injected phase at the reservoir
        # for an injector
        if is_injector:
            return "reservoir_rate", phase_mask(controls.injected_phases[well_row])
        return "surface_rate", ALL_PHASES

    quantity: str
    phases = ALL_PHASES
    if limit_row != UNSET_INT:
        kind = controls.limits.kinds[limit_row]
        if kind == LimitKind.BHP:
            quantity = "bhp"
        elif kind == LimitKind.THP:
            quantity = "thp"
        elif kind == LimitKind.RATE:
            rate_quantity = controls.limits.quantities[limit_row]
            phases = RATE_QUANTITY_PHASES[rate_quantity]  # type: ignore[arg-type]
            quantity = (
                "reservoir_rate" if rate_quantity == RateQuantityTag.RESERVOIR else "surface_rate"
            )
        else:
            return "none", ALL_PHASES
    else:
        quantity, phases = get_mode_quantity(
            controls=controls, well_row=well_row, mode=mode, is_injector=is_injector
        )
    return quantity, phases


def get_control_derivatives(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> ControlDerivatives:
    """
    Reads the derivatives of the quantity a well is held to, which is its binding limit if one
    limited it in the last solve, else the control it was given, else the control its group
    allocated it.

    A bottom-hole pressure control depends only on the bottom-hole pressure. A tubing head
    pressure control depends on the rates, through the tubing. A rate control is the sum of the
    well's derivatives over the phases it counts, in surface or reservoir conditions. The
    derivatives must have been computed by `compute_well_derivatives`.

    :param compiled_system: The compiled well system `workspace` was resolved against.
    :param workspace: A workspace whose derivatives have been computed.
    :param well_row: The well's row in `compiled_system`.
    :returns: The derivatives of the quantity the well is held to.
    """
    perforations = compiled_system.perforations
    start, end = (
        perforations.well_offsets[well_row],
        perforations.well_offsets[well_row + 1],
    )
    count = end - start
    quantity, phases = get_control_quantity(
        compiled_system=compiled_system, workspace=workspace, well_row=well_row
    )
    if quantity == "none":
        return ControlDerivatives(quantity="none", dr_dx=np.zeros((count, 3)), dr_dbhp=0.0)

    if quantity == "bhp":
        return ControlDerivatives(quantity=quantity, dr_dx=np.zeros((count, 3)), dr_dbhp=1.0)
    if quantity == "thp":
        return ControlDerivatives(
            quantity=quantity,
            dr_dx=workspace.dthp_dx[start:end],
            dr_dbhp=workspace.dthp_dbhp[well_row],
        )

    return get_rate_derivatives(
        workspace=workspace,
        well_row=well_row,
        start=start,
        end=end,
        quantity=quantity,
        phases=phases,
    )


def get_rate_derivatives(
    *,
    workspace: WellsWorkspace,
    well_row: Integer,
    start: Integer,
    end: Integer,
    quantity: str,
    phases: PhaseValues,
) -> ControlDerivatives:
    """
    Reads the derivatives of a rate: the sum of the phase rates a quantity counts.

    :param workspace: A workspace whose derivatives have been computed.
    :param well_row: The well's row.
    :param start: Where the well's connections start in the flat arrays.
    :param end: Where they end.
    :param quantity: `"reservoir_rate"` or `"surface_rate"`.
    :param phases: The weights of the phases the rate counts.
    :returns: The derivatives of the rate, with the bottom-hole pressure held.
    """
    weights = np.array([phases.oil, phases.water, phases.gas])
    if quantity == "reservoir_rate":
        dq_dx, dq_dbhp = workspace.dq_dx_well[start:end], workspace.dq_dbhp_well[well_row]
    else:
        dq_dx, dq_dbhp = workspace.dqs_dx_well[start:end], workspace.dqs_dbhp_well[well_row]
    return ControlDerivatives(
        quantity=quantity,
        dr_dx=np.einsum("p,kpv->kv", weights, dq_dx),
        dr_dbhp=weights @ dq_dbhp,
    )


def get_group_rate_derivatives(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> ControlDerivatives | None:
    """
    Reads the derivatives of the rate a group allocated a member, whatever limit holds it now.

    A member that sits at its bottom-hole pressure limit still delivers that rate, and what it
    delivers is what the group's other members make up for, so the other members' targets move
    with it.

    :param compiled_system: The compiled well system `workspace` was resolved against.
    :param workspace: A workspace whose derivatives have been computed.
    :param well_row: The member's row.
    :returns: The derivatives of the allocated rate, or `None` if the well has no allocated rate.
    """
    mode = workspace.group_control_modes[well_row]
    if mode == UNSET_INT or math.isnan(workspace.bhps[well_row]):
        return None
    controls = compiled_system.controls
    quantity, phases = get_mode_quantity(
        controls=controls,
        well_row=well_row,
        mode=mode,
        is_injector=bool(controls.well_kinds[well_row] == WellKind.INJECTOR),
    )
    if quantity not in ("reservoir_rate", "surface_rate"):
        return None
    offsets = compiled_system.perforations.well_offsets
    return get_rate_derivatives(
        workspace=workspace,
        well_row=well_row,
        start=offsets[well_row],
        end=offsets[well_row + 1],
        quantity=quantity,
        phases=phases,
    )


def get_well_derivatives(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: Integer
) -> WellDerivatives:
    """
    Reads one well's derivatives from a `WellsWorkspace`.

    :param compiled_system: The compiled well system `workspace` was resolved against.
    :param workspace: A workspace whose derivatives have been computed.
    :param well_row: The well's row in `compiled_system`.
    :returns: Views of the well's derivatives, which change if the workspace is solved again.
    :raises ValidationError: If the workspace was built without room for derivatives.
    """
    perforations = compiled_system.perforations
    start, end = perforations.well_offsets[well_row], perforations.well_offsets[well_row + 1]
    count = end - start
    block_start = workspace.derivative_offsets[well_row]
    block_end = workspace.derivative_offsets[well_row + 1]
    if block_end - block_start != (3 * count) ** 2:
        raise ValidationError(
            "This `WellsWorkspace` has no room for well derivatives. Build it with `well_offsets`."
        )

    size = 3 * count
    return WellDerivatives(
        dq_dx=workspace.dq_dx_connection[block_start:block_end].reshape(size, size),
        dqs_dx=workspace.dqs_dx_connection[block_start:block_end].reshape(size, size),
        dq_dbhp=workspace.dq_dbhp_connection[start:end],
        dqs_dbhp=workspace.dqs_dbhp_connection[start:end],
        dq_dx_well=workspace.dq_dx_well[start:end],
        dqs_dx_well=workspace.dqs_dx_well[start:end],
        dq_dbhp_well=workspace.dq_dbhp_well[well_row],
        dqs_dbhp_well=workspace.dqs_dbhp_well[well_row],
        dthp_dbhp=workspace.dthp_dbhp[well_row],
        dthp_dx=workspace.dthp_dx[start:end],
    )


def differentiate_tubing_head_pressure(
    *,
    tubing: WellTubing,
    reference_depth: Number,
    reference_pressure: Number,
    relevant_phases: PhaseValues,
    is_injector: Boolean,
    surface_sample: SurfaceSample | None,
    rates: tuple[Number, Number, Number],
    surface_rates: tuple[Number, Number, Number],
    connection_rates: ConnectionRates,
) -> tuple[Number, list[Number], list[Number], list[Number]]:
    """
    Differentiates the tubing head pressure against what it is computed from: the bottom-hole
    pressure, the well's reservoir-condition and surface-condition rates, and, for a VFP table
    whose datum depth differs from the reference depth, the rate at each connection.

    The tubing head pressure is found through VFP tables and tubing fluid tables, which are not
    compiled, so this is evaluated directly. It takes seven evaluations. A VFP table reads surface
    rates only, so its derivatives with the reservoir-condition rates are zero without being
    evaluated, and its derivatives with the rate at each connection are zero too, unless the
    table's datum depth differs from the reference depth, when the weight of the column between
    them depends on them and they cost three evaluations per connection.

    :param tubing: The well's `WellTubing`.
    :param reference_depth: Depth the bottom-hole pressure refers to.
    :param reference_pressure: The bottom-hole pressure.
    :param relevant_phases: The phases the tubing head pressure is computed with the rates of:
        all for a producer, the injected phase for an injector.
    :param is_injector: Whether the well is an injector.
    :param surface_sample: Surface fluid properties, where the tubing head pressure needs them.
    :param rates: The well's reservoir-condition oil, water and gas rates.
    :param surface_rates: The well's surface-condition oil, water and gas rates.
    :param connection_rates: The reservoir-condition rates at each connection. Perturbed and
        restored in place for a VFP table.
    :returns: `(dthp_dbhp, dthp_dq, dthp_dqs_rates, d_connection_rates)`. The connection derivatives
        are flat, ordered connection by connection, oil, water, gas.
    """
    mask = (relevant_phases.oil > 0.0, relevant_phases.water > 0.0, relevant_phases.gas > 0.0)
    reservoir = list(rates)
    surface = list(surface_rates)
    arrays = (connection_rates.oil, connection_rates.water, connection_rates.gas)

    def evaluate(*, pressure: Number) -> Number:
        return compute_tubing_head_pressure(
            tubing=tubing,
            reference_depth=reference_depth,
            reference_pressure=pressure,
            rates=PhaseValues(*(reservoir[phase] if mask[phase] else 0.0 for phase in range(3))),
            surface_rates=PhaseValues(
                *(surface[phase] if mask[phase] else 0.0 for phase in range(3))
            ),
            surface_sample=surface_sample,
            is_injector=is_injector,
            connection_rates=connection_rates,
        )

    def difference(
        target: list[Number] | NumberArray[OneDimension], position: Integer, scale: Number
    ) -> Number:
        value = target[position]
        step = get_step(value=value, scale=scale)
        if abs(value) > 2.0 * step:
            target[position] = value + step
            upper = evaluate(pressure=reference_pressure)
            target[position] = value - step
            lower = evaluate(pressure=reference_pressure)
            target[position] = value
            return (upper - lower) / (2.0 * step)

        target[position] = value + step
        upper = evaluate(pressure=reference_pressure)
        target[position] = value
        return (upper - evaluate(pressure=reference_pressure)) / step

    bhp_step = get_step(value=reference_pressure, scale=1.0)
    dthp_dbhp = (
        evaluate(pressure=reference_pressure + bhp_step)
        - evaluate(pressure=reference_pressure - bhp_step)
    ) / (2.0 * bhp_step)
    rate_scale = max(max(abs(value) for value in rates), 1.0)
    surface_scale = max(max(abs(value) for value in surface_rates), 1.0)
    vfp_table = tubing.vfp_table
    dthp_dq = [
        0.0
        if vfp_table is not None or not mask[phase]
        else difference(reservoir, phase, rate_scale)
        for phase in range(3)
    ]
    dthp_dqs = [
        difference(surface, phase, surface_scale) if mask[phase] else 0.0 for phase in range(3)
    ]
    dthp_dq_connection: list[Number] = []
    if vfp_table is not None:
        weighs_column = not math.isclose(
            vfp_table.datum_depth - reference_depth, 0.0, abs_tol=1e-6
        )
        for connection in range(arrays[0].shape[0]):
            for phase in range(3):
                dthp_dq_connection.append(
                    difference(arrays[phase], connection, rate_scale) if weighs_column else 0.0
                )
    return dthp_dbhp, dthp_dq, dthp_dqs, dthp_dq_connection


def take_into(
    source: NumberArray[OneDimension],
    indices: IntArray[OneDimension],
    out: NumberArray[OneDimension],
) -> None:
    """
    Copies `source[indices]` into `out`, widening it when `source` is in single precision.

    :param source: Array to read from, in the workspace's precision.
    :param indices: Positions to read. Out-of-range positions are clipped.
    :param out: Double precision buffer to write into.
    """
    if source.dtype == out.dtype:
        np.take(source, indices, out=out, mode="clip")
    else:
        # `np.take(out=...)` refuses to narrow or widen, so go through a temporary.
        out[:] = np.take(source, indices, mode="clip")


def compute_well_derivatives(
    *,
    compiled_system: CompiledWellSystem,
    well_row: Integer,
    tubing_performance: WellBoreModel | VFPTables | None,
    connection_fluids: ConnectionFluids,
    connection_derivatives: ConnectionDerivatives,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    surface_sample: SurfaceSample | None = None,
    exhaustive: Boolean = False,
    only_binding_thp: Boolean = False,
) -> None:
    """
    Computes one resolved well's derivatives and writes them into `workspace`, in the well's place
    in the arrays that `WellsWorkspace` describes.

    Nothing here assumes a constant mobility, a constant well index or a pressure profile that does
    not respond to the rates. A change in the pressure of any connection's cell, or in the well's
    bottom-hole pressure, changes the rate of every connection, because the pressure in the
    wellbore beside each depends on the rates of the others. Those derivatives are solved for
    together. A well that is shut, shut in by an economic limit, or that has no flowing
    connection has zero derivatives, and one that is not yet in effect is left as it is.

    The well must have been resolved into `workspace` already. The derivatives are those of the
    solution it holds, at the pressure and saturations the connection fluids describe.

    :param compiled_system: The compiled well system.
    :param well_row: Which well, by row index into `compiled_system`.
    :param tubing_performance: What relates the well's BHP to its THP, as given to
        `resolve_well_control`.
    :param connection_fluids: The reservoir conditions the well was resolved with.
    :param connection_derivatives: How those conditions change with the cells' unknowns, for the
        same connections in the same order.
    :param workspace: The workspace the well was resolved into. Its derivative arrays are written.
    :param spec: The tunables the well was resolved with.
    :param surface_sample: The surface fluid properties the well was resolved with, if it needed
        them.
    :param exhaustive: Whether to difference the wellbore walk once per connection instead of by
        segment. The two agree. This is only slower, and is how the segment-wise result is checked.
    :param only_binding_thp: Compute the tubing head pressure derivatives only for a well whose
        binding quantity is its tubing head pressure, which is the only place they are read. The
        others are left `NaN`.
    :raises ValidationError: If the workspace was built without room for derivatives, or
        `connection_derivatives` does not have one entry per flowing connection.
    """
    if compiled_system.schedule_statuses[well_row] == 0:
        return

    perforations = compiled_system.perforations
    start, end = (
        perforations.well_offsets[well_row],
        perforations.well_offsets[well_row + 1],
    )
    n_compiled = end - start
    block_start = workspace.derivative_offsets[well_row]
    block_end = workspace.derivative_offsets[well_row + 1]
    if block_end - block_start != (3 * n_compiled) ** 2:
        raise ValidationError(
            "This `WellsWorkspace` has no room for well derivatives. Build it with `well_offsets`."
        )

    bhp = workspace.bhps[well_row]
    active_open = compiled_system.get_flowing_connection_rows(well_row=well_row)
    count = len(active_open)
    if count == 0 or math.isnan(bhp) or workspace.economic_shutins[well_row]:
        workspace.dq_dx_connection[block_start:block_end] = 0.0
        workspace.dqs_dx_connection[block_start:block_end] = 0.0
        workspace.dq_dbhp_connection[start:end] = 0.0
        workspace.dqs_dbhp_connection[start:end] = 0.0
        workspace.dq_dx_well[start:end] = 0.0
        workspace.dqs_dx_well[start:end] = 0.0
        workspace.dq_dbhp_well[well_row] = 0.0
        workspace.dqs_dbhp_well[well_row] = 0.0
        workspace.dthp_dbhp[well_row] = math.nan
        workspace.dthp_dx[start:end] = math.nan
        return

    if len(connection_derivatives.dʎ_dx) != count:
        raise ValidationError(
            f"`connection_derivatives` has {len(connection_derivatives.dʎ_dx)} "
            f"connections but the well has {count} flowing connections. They must match 1:1."
        )

    controls = compiled_system.controls
    is_injector = controls.well_kinds[well_row] == WellKind.INJECTOR
    relevant_phases = phase_mask(controls.injected_phases[well_row]) if is_injector else ALL_PHASES
    # Double precision like the rest of the walk's inputs, so that a compiled system built in single
    # precision does not compile and cache a second specialization of every walk
    reference_depth = np.float64(compiled_system.reference_depths[well_row])

    perforation_workspace = build_well_perforation_workspace(
        compiled_system=compiled_system,
        well_row=well_row,
        active_open=active_open,
        connection_fluids=connection_fluids,
        dtype=np.float64,
    )
    derivatives = ConnectionDerivatives(
        *(
            typing.cast("NumberArray[AnyDimension]", np.asarray(array, dtype=np.float64))  # type: ignore[arg-type]
            for array in connection_derivatives
        )
    )
    tubing = attach_flowing_fluid(
        tubing=resolve_well_tubing(
            tubing_performance=tubing_performance,
            compiled_system=compiled_system,
            well_row=well_row,
        ),
        workspace=perforation_workspace,
        relevant_phases=relevant_phases,
    )
    fixed_point = get_fixed_point_setup(tubing=tubing, spec=spec)
    wellbore_name = tubing.wellbore.name if tubing.wellbore is not None else ""
    if fixed_point.kind == "uniform":
        walk_kind = WALK_HYDROSTATIC  # not used: a uniform walk is not differentiated
    elif fixed_point.kind == "hydrostatic":
        walk_kind = WALK_HYDROSTATIC
    else:
        walk_kind = KIND_BY_NAME[wellbore_name]
        if fixed_point.tubing_fluid_table is not None:
            walk_kind += TABLE_OFFSET
    walk_token = WALK_TOKENS[walk_kind]

    setup = WalkSetup(
        model=fixed_point.model,
        unit_scale=fixed_point.unit_scale,
        tubing_fluid_table=fixed_point.tubing_fluid_table,
        reference_depth=reference_depth,
        is_injector=is_injector,
    )

    scratch = workspace.derivative_scratch
    fluid_rows = scratch.fluids[: FLUID_FIELDS * count].reshape(FLUID_FIELDS, count)
    for row, source in zip(fluid_rows, perforation_workspace.connection_fluids, strict=True):
        np.copyto(row, source)

    perforation_workspace = perforation_workspace._replace(
        connection_fluids=ConnectionFluids(*fluid_rows)  # type: ignore[arg-type]
    )
    for source, buffer in (
        (workspace.connection_oil_rates, scratch.oil_rates),
        (workspace.connection_water_rates, scratch.water_rates),
        (workspace.connection_gas_rates, scratch.gas_rates),
        (workspace.connection_pressures, scratch.connection_pressures),
    ):
        take_into(source, active_open, buffer[:count])  # type: ignore[arg-type]

    apply_non_darcy_correction_to_well_indices(
        static_well_indices=perforation_workspace.static_well_indices,
        connection_conductivities=perforation_workspace.connection_conductivities,
        connection_gas_rates=typing.cast("NumberArray[OneDimension]", scratch.gas_rates[:count]),
        d_factor=perforation_workspace.d_factor,
        out_well_indices=typing.cast("NumberArray[OneDimension]", scratch.well_indices[:count]),
    )

    separable = (
        not exhaustive
        and fixed_point.kind not in ("uniform", "hydrostatic")
        and fixed_point.tubing_fluid_table is None
    )
    # The walk finds the pressure at the junctions of the laterals as well as at the connections
    nodes = count + perforation_workspace.branches.branch_numbers.shape[0]
    segments_needed = 13 * nodes + 2 * count
    if fixed_point.kind == "uniform":
        scratch.dpc_dq[: count * 3 * count] = 0.0
        scratch.dpc_dx[: count * 3 * count] = 0.0
        scratch.dpc_dbhp[:count] = 1.0
    elif separable:
        differentiate_pressures_by_segment(
            walk_kind=walk_token,
            setup=setup,
            workspace=perforation_workspace,
            derivatives=derivatives,
            count=count,
            reference_pressure=bhp,
            oil_rates=scratch.oil_rates,
            water_rates=scratch.water_rates,
            gas_rates=scratch.gas_rates,
            fluids=fluid_rows,
            fluids_saved=scratch.fluids_saved[: FLUID_FIELDS * count].reshape(FLUID_FIELDS, count),
            fluid_direction=scratch.fluid_direction,
            shifted_oil_rates=scratch.shifted_oil_rates,
            shifted_water_rates=scratch.shifted_water_rates,
            shifted_gas_rates=scratch.shifted_gas_rates,
            forward_pressures=(
                scratch.forward_pressures
                if scratch.forward_pressures.shape[0] >= nodes
                else np.empty(nodes, dtype=np.float64)
            ),
            backward_pressures=(
                scratch.backward_pressures
                if scratch.backward_pressures.shape[0] >= nodes
                else np.empty(nodes, dtype=np.float64)
            ),
            segments=(
                scratch.segments
                if scratch.segments.shape[0] >= segments_needed
                else np.empty(segments_needed, dtype=np.float64)
            ),
            dpc_dq_buffer=scratch.dpc_dq,
            dpc_dx_buffer=scratch.dpc_dx,
            dpc_dbhp=scratch.dpc_dbhp,
        )
    else:
        differentiate_pressures(
            walk_kind=walk_token,
            setup=setup,
            workspace=perforation_workspace,
            count=count,
            reference_pressure=bhp,
            oil_rates=scratch.oil_rates,
            water_rates=scratch.water_rates,
            gas_rates=scratch.gas_rates,
            shifted_oil_rates=scratch.shifted_oil_rates,
            shifted_water_rates=scratch.shifted_water_rates,
            shifted_gas_rates=scratch.shifted_gas_rates,
            forward_pressures=scratch.forward_pressures,
            backward_pressures=scratch.backward_pressures,
            dpc_dq_buffer=scratch.dpc_dq,
            dpc_dbhp=scratch.dpc_dbhp,
        )
        differentiate_pressures_with_cells(
            walk_kind=walk_token,
            setup=setup,
            workspace=perforation_workspace,
            derivatives=derivatives,
            count=count,
            reference_pressure=bhp,
            oil_rates=scratch.oil_rates,
            water_rates=scratch.water_rates,
            gas_rates=scratch.gas_rates,
            fluids=fluid_rows,
            fluid_base=scratch.fluid_base,
            fluid_direction=scratch.fluid_direction,
            forward_pressures=scratch.forward_pressures,
            backward_pressures=scratch.backward_pressures,
            dpc_dx_buffer=scratch.dpc_dx,
        )

    stream_count = compute_connection_partials(
        workspace=perforation_workspace,
        derivatives=derivatives,
        count=count,
        radial_flow_constant=spec.radial_flow_constant,
        is_injector=is_injector,
        relevant_oil=relevant_phases.oil,
        relevant_water=relevant_phases.water,
        relevant_gas=relevant_phases.gas,
        oil_rates=scratch.oil_rates,
        water_rates=scratch.water_rates,
        gas_rates=scratch.gas_rates,
        connection_pressures=scratch.connection_pressures,
        well_indices=scratch.well_indices,
        dq_dpc_buffer=scratch.dq_dpc,
        dq_dx_direct_buffer=scratch.dq_dx_direct,
        dq_dqg_buffer=scratch.dq_dqg,
        dq_dstream_buffer=scratch.dq_dstream,
        dstream_dq_buffer=scratch.dstream_dq,
        dstream_dx_buffer=scratch.dstream_dx,
    )
    solve_rate_derivatives_by_pressure(
        count=count,
        stream_count=stream_count,
        dq_dpc_buffer=scratch.dq_dpc,
        dq_dx_direct_buffer=scratch.dq_dx_direct,
        dq_dqg_buffer=scratch.dq_dqg,
        dq_dstream_buffer=scratch.dq_dstream,
        dstream_dq_buffer=scratch.dstream_dq,
        dstream_dx_buffer=scratch.dstream_dx,
        dpc_dq_buffer=scratch.dpc_dq,
        dpc_dx_buffer=scratch.dpc_dx,
        dpc_dbhp=scratch.dpc_dbhp,
        stream_dpc_buffer=scratch.stream_dpc,
        stream_dcells_buffer=scratch.stream_dcells,
        stream_total_buffer=scratch.stream_total,
        system_buffer=scratch.system,
        right_hand_side_buffer=scratch.right_hand_side,
        dq_dx_buffer=scratch.dq_dx,
        dq_dbhp=scratch.dq_dbhp,
    )
    size = 3 * count
    if not (
        np.isfinite(scratch.dq_dx[: size * size]).all()
        and np.isfinite(scratch.dq_dbhp[:size]).all()
    ):
        raise WellConvergenceError(
            f"Well {compiled_system.names[well_row]!r}: the derivatives of its connection rates "
            "are not finite."
        )

    convert_to_surface(
        workspace=perforation_workspace,
        derivatives=derivatives,
        count=count,
        is_injector=is_injector,
        oil_rates=scratch.oil_rates,
        water_rates=scratch.water_rates,
        gas_rates=scratch.gas_rates,
        dq_dx_buffer=scratch.dq_dx,
        dq_dbhp=scratch.dq_dbhp,
        dqs_dx_buffer=scratch.dqs_dx,
        dqs_dbhp=scratch.dqs_dbhp,
    )
    write_well_derivatives(
        count=count,
        active_rows=active_open,
        start=start,
        n_compiled=n_compiled,
        well_row=well_row,
        block_start=block_start,
        dq_dx_buffer=scratch.dq_dx,
        dq_dbhp=scratch.dq_dbhp,
        dqs_dx_buffer=scratch.dqs_dx,
        dqs_dbhp=scratch.dqs_dbhp,
        dq_dx_connection=workspace.dq_dx_connection,
        dqs_dx_connection=workspace.dqs_dx_connection,
        dq_dbhp_connection=workspace.dq_dbhp_connection,
        dqs_dbhp_connection=workspace.dqs_dbhp_connection,
        dq_dx_well=workspace.dq_dx_well,
        dqs_dx_well=workspace.dqs_dx_well,
        dq_dbhp_well=workspace.dq_dbhp_well,
        dqs_dbhp_well=workspace.dqs_dbhp_well,
    )

    workspace.dthp_dbhp[well_row] = math.nan
    workspace.dthp_dx[start:end] = math.nan
    if math.isnan(workspace.thps[well_row]):
        return
    if (
        only_binding_thp
        and get_control_quantity(
            compiled_system=compiled_system, workspace=workspace, well_row=well_row
        )[0]
        != "thp"
    ):
        return

    size = 3 * count
    dq_dx = scratch.dq_dx[: size * size].reshape(size, size)
    dq_dbhp = scratch.dq_dbhp[:size]
    well_rates = (
        workspace.oil_rates[well_row],
        workspace.water_rates[well_row],
        workspace.gas_rates[well_row],
    )
    well_surface_rates = (
        workspace.surface_oil_rates[well_row],
        workspace.surface_water_rates[well_row],
        workspace.surface_gas_rates[well_row],
    )
    dthp_dbhp_direct, dthp_dq, dthp_dqs, dthp_dq_connection = differentiate_tubing_head_pressure(
        tubing=tubing,
        reference_depth=reference_depth,
        reference_pressure=bhp,
        relevant_phases=relevant_phases,
        is_injector=is_injector,
        surface_sample=surface_sample,
        rates=well_rates,
        surface_rates=well_surface_rates,
        connection_rates=ConnectionRates(
            oil=typing.cast("NumberArray[OneDimension]", scratch.oil_rates[:count]),
            water=typing.cast("NumberArray[OneDimension]", scratch.water_rates[:count]),
            gas=typing.cast("NumberArray[OneDimension]", scratch.gas_rates[:count]),
        ),
    )
    dq_dx_well = workspace.dq_dx_well[active_open]
    dqs_dx_well = workspace.dqs_dx_well[active_open]
    dthp_dbhp = (
        dthp_dbhp_direct
        + np.dot(dthp_dq, workspace.dq_dbhp_well[well_row])  # type: ignore[arg-type]
        + np.dot(dthp_dqs, workspace.dqs_dbhp_well[well_row])  # type: ignore[arg-type]
    )
    dthp_dx = np.einsum("a,kav->kv", dthp_dq, dq_dx_well) + np.einsum(  # type: ignore
        "a,kav->kv",
        dthp_dqs,  # type: ignore
        dqs_dx_well,
    )
    if dthp_dq_connection:
        gradient = np.asarray(dthp_dq_connection)
        dthp_dbhp += gradient @ dq_dbhp
        dthp_dx += (gradient @ dq_dx).reshape(count, 3)

    workspace.dthp_dbhp[well_row] = dthp_dbhp
    workspace.dthp_dx[active_open] = dthp_dx
