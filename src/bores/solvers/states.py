"""
The reservoir part of a model state, read from what the solver evaluated at the accepted iterate.

A state reports each cell's pressure, saturations, dissolved and vaporized ratios, saturation
pressures and the six masses. The solver already holds the formation volume factors, the ratios and
the pore volumes of every active cell at its accepted iterate, so a state is written from them in one
compiled pass and no table is read again. That also makes the reported ratios and masses those of
the solve: the full-grid ratios the solver unpacks are written only where a ratio is an unknown, and
a cell with free gas would otherwise report the ratio it had before the gas appeared.

What cannot change in a run is built once, read-only, and shared by every state: the temperature,
and the ratios and saturation pressures of a phase system that has no such ratio. Every other array
is new for each state, so a state does not change when the run goes on.

This module stays with the solvers: it reads the solver workspace and its property evaluation, and
`reservoir` is imported by the solvers, so a builder in `reservoir` would import them back.
"""

import typing

import numba
import numpy as np
import numpy.typing as npt

from bores.errors import ValidationError
from bores.precision import get_compute_dtype
from bores.reservoir.state import Hysteresis, ReservoirState
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.unknowns.variables import (
    DRY_UNDERSATURATED_GAS,
    UNDERSATURATED_GAS,
    UNDERSATURATED_OIL,
    UNDERSATURATED_WATER,
)
from bores.solvers.workspace import SolverWorkspace
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
    UnitSystem,
)

__all__ = [
    "CellReporting",
    "ConstantCells",
    "ReportedCells",
    "ReservoirStateBuilder",
    "describe_non_finite",
    "properties_describe_state",
    "write_reported_cells",
]

OIL, WATER, GAS = 0, 1, 2
VAPOR_WATER = 3
"""Column of `CellProperties.ratios` that holds `Rvw`, the water the gas carries."""

CHECKED_FIELDS: tuple[str, ...] = (
    "pressure",
    "oil_saturation",
    "water_saturation",
    "gas_saturation",
    "solution_gor",
    "vaporized_oil_gas_ratio",
    "gas_solubility_in_water",
    "oil_mass",
    "water_mass",
    "free_gas_mass",
    "dissolved_gas_mass_in_oil",
    "dissolved_gas_mass_in_water",
    "vaporized_oil_mass_in_gas",
    "vaporized_water_gas_ratio",
    "vaporized_water_mass_in_gas",
)
"""
The fields of a state that must be finite. A saturation pressure is left out, as a model without
the table for it reports `NaN` there.
"""


class ReportedCells(typing.NamedTuple):
    """
    The cell arrays of one state, each of shape `(n_cells,)`. A field the state shares with the
    other states of the run is an empty array here.
    """

    pressure: NumberArray[OneDimension]
    """Pressure of the reference phase."""

    oil_saturation: NumberArray[OneDimension]
    """Oil saturation."""

    water_saturation: NumberArray[OneDimension]
    """Water saturation."""

    gas_saturation: NumberArray[OneDimension]
    """Gas saturation."""

    solution_gor: NumberArray[OneDimension]
    """Solution gas-oil ratio, `Rs`."""

    vaporized_oil_gas_ratio: NumberArray[OneDimension]
    """Vaporized oil-gas ratio, `Rv`."""

    gas_solubility_in_water: NumberArray[OneDimension]
    """Gas dissolved in water, `Rsw`."""

    oil_bubble_point_pressure: NumberArray[OneDimension]
    """Bubble-point pressure of the oil."""

    gas_dew_point_pressure: NumberArray[OneDimension]
    """Dew-point pressure of the gas."""

    water_bubble_point_pressure: NumberArray[OneDimension]
    """Bubble-point pressure of the water."""

    oil_mass: NumberArray[OneDimension]
    """Stock-tank oil mass, without its dissolved gas."""

    water_mass: NumberArray[OneDimension]
    """Stock-tank water mass."""

    free_gas_mass: NumberArray[OneDimension]
    """Free gas mass."""

    dissolved_gas_mass_in_oil: NumberArray[OneDimension]
    """Mass of the gas dissolved in the oil."""

    dissolved_gas_mass_in_water: NumberArray[OneDimension]
    """Mass of the gas dissolved in the water."""

    vaporized_oil_mass_in_gas: NumberArray[OneDimension]
    """Mass of the oil vaporized in the gas."""

    vaporized_water_gas_ratio: NumberArray[OneDimension]
    """Vaporized water-gas ratio, `Rvw`."""

    vaporized_water_mass_in_gas: NumberArray[OneDimension]
    """Mass of the water vaporized in the gas."""


class ConstantCells(typing.NamedTuple):
    """
    What every state of a run shares, in the output dtype and read-only. A field the phase system
    can change is an empty array.
    """

    temperature: NumberArray[OneDimension]
    """Temperature of each cell."""

    solution_gor: NumberArray[OneDimension]
    """`Rs`, of a system without dissolved gas in oil."""

    vaporized_oil_gas_ratio: NumberArray[OneDimension]
    """`Rv`, of a system without vaporized oil."""

    gas_solubility_in_water: NumberArray[OneDimension]
    """`Rsw`, of a system without dissolved gas in water."""

    oil_bubble_point_pressure: NumberArray[OneDimension]
    """Oil bubble-point pressure, of a system without dissolved gas in oil or with it frozen."""

    gas_dew_point_pressure: NumberArray[OneDimension]
    """Gas dew-point pressure, of a system without vaporized oil or with it frozen."""

    water_bubble_point_pressure: NumberArray[OneDimension]
    """Water bubble-point pressure, of a system without dissolved gas in water."""

    vaporized_water_gas_ratio: NumberArray[OneDimension]
    """`Rvw`, of a system without vaporized water."""


class CellReporting(typing.NamedTuple):
    """Which phases a phase system has and which fields of a state change in a run."""

    has_oil: Boolean
    """Whether the system has an oil component."""

    has_water: Boolean
    """Whether the system has a water component."""

    has_gas: Boolean
    """Whether the system has a gas component."""

    reports_solution_gor: Boolean
    """Whether gas dissolves in the oil, so `Rs` changes."""

    reports_vaporized_oil_gas_ratio: Boolean
    """Whether oil vaporizes in the gas, so `Rv` changes."""

    reports_gas_solubility_in_water: Boolean
    """Whether gas dissolves in the water, so `Rsw` changes."""

    reports_vaporized_water_gas_ratio: Boolean
    """Whether water vaporizes in the gas, so `Rvw` changes."""

    reports_oil_bubble_point: Boolean
    """Whether the oil bubble point changes: `Rs` changes and the saturation pressure is not frozen."""

    reports_gas_dew_point: Boolean
    """Whether the gas dew point changes: `Rv` changes and the saturation pressure is not frozen."""

    reports_water_bubble_point: Boolean
    """Whether the water bubble point changes."""


def get_cell_reporting(
    *, workspace: SolverWorkspace, freeze_saturation_pressure: Boolean
) -> CellReporting:
    """
    Works out which fields of a state change in the run of a solver workspace.

    :param workspace: The solver workspace.
    :param freeze_saturation_pressure: Whether the run holds its saturation pressures fixed.
    :returns: The phases of the system and the fields that change.
    """
    system = workspace.phase_system
    pairs = {(int(component), int(phase)) for component, phase in system.pairs.tolist()}
    dissolved_in_oil = (GAS, OIL) in pairs
    vaporized_in_gas = (OIL, GAS) in pairs
    dissolved_in_water = (GAS, WATER) in pairs
    vaporized_in_gas_as_water = (WATER, GAS) in pairs
    return CellReporting(
        has_oil=bool(system.component_row[OIL] >= 0),
        has_water=bool(system.component_row[WATER] >= 0),
        has_gas=bool(system.component_row[GAS] >= 0),
        reports_solution_gor=dissolved_in_oil,
        reports_vaporized_oil_gas_ratio=vaporized_in_gas,
        reports_gas_solubility_in_water=dissolved_in_water,
        reports_vaporized_water_gas_ratio=vaporized_in_gas_as_water,
        reports_oil_bubble_point=dissolved_in_oil and not freeze_saturation_pressure,
        reports_gas_dew_point=vaporized_in_gas and not freeze_saturation_pressure,
        reports_water_bubble_point=dissolved_in_water,
    )


def read_only(array: NumberArray[OneDimension]) -> NumberArray[OneDimension]:
    """
    Marks an array as not writable.

    :param array: The array, which is changed in place.
    :returns: `array`.
    """
    array.flags.writeable = False
    return array


def copy_read_only(
    *, array: NumberArray[OneDimension], dtype: npt.DTypeLike
) -> NumberArray[OneDimension]:
    """
    Copies an array into `dtype` and marks the copy as not writable.

    :param array: The array to copy.
    :param dtype: The dtype of the copy.
    :returns: The copy.
    """
    return read_only(np.array(array, dtype=dtype, copy=True))  # type: ignore[arg-type]


def build_constant_cells(
    *, initial_state: ReservoirState, reporting: CellReporting, dtype: npt.DTypeLike
) -> ConstantCells:
    """
    Builds the arrays the states of a run share.

    :param initial_state: The state the run started from.
    :param reporting: The fields that change in the run.
    :param dtype: The output dtype.
    :returns: The temperature, and the ratios and saturation pressures that do not change.
    """
    empty = read_only(np.empty(0, dtype=dtype))

    def share(*, array: NumberArray[OneDimension], changes: Boolean) -> NumberArray[OneDimension]:
        return empty if changes else copy_read_only(array=array, dtype=dtype)

    return ConstantCells(
        temperature=copy_read_only(array=initial_state.temperature, dtype=dtype),
        solution_gor=share(
            array=initial_state.solution_gor,
            changes=reporting.reports_solution_gor,
        ),
        vaporized_oil_gas_ratio=share(
            array=initial_state.vaporized_oil_gas_ratio,
            changes=reporting.reports_vaporized_oil_gas_ratio,
        ),
        gas_solubility_in_water=share(
            array=initial_state.gas_solubility_in_water,
            changes=reporting.reports_gas_solubility_in_water,
        ),
        oil_bubble_point_pressure=share(
            array=initial_state.oil_bubble_point_pressure,
            changes=reporting.reports_oil_bubble_point,
        ),
        gas_dew_point_pressure=share(
            array=initial_state.gas_dew_point_pressure,
            changes=reporting.reports_gas_dew_point,
        ),
        water_bubble_point_pressure=share(
            array=initial_state.water_bubble_point_pressure,
            changes=reporting.reports_water_bubble_point,
        ),
        vaporized_water_gas_ratio=share(
            array=initial_state.vaporized_water_gas_ratio,
            changes=reporting.reports_vaporized_water_gas_ratio,
        ),
    )


def build_inactive_cells(
    *, initial_state: ReservoirState, reporting: CellReporting, dtype: npt.DTypeLike
) -> ReportedCells:
    """
    Keeps what the cells without a row report, which is what the run started with. A field that
    is not read for them is an empty array.

    :param initial_state: The state the run started from.
    :param reporting: The fields that change in the run.
    :param dtype: The output dtype.
    :returns: Read-only copies of the fields the cells without a row take from the initial state.
    """
    empty = read_only(np.empty(0, dtype=dtype))

    def keep(*, array: NumberArray[OneDimension], wanted: Boolean) -> NumberArray[OneDimension]:
        return copy_read_only(array=array, dtype=dtype) if wanted else empty

    return ReportedCells(
        pressure=empty,
        oil_saturation=empty,
        water_saturation=empty,
        gas_saturation=empty,
        solution_gor=keep(array=initial_state.solution_gor, wanted=reporting.reports_solution_gor),
        vaporized_oil_gas_ratio=keep(
            array=initial_state.vaporized_oil_gas_ratio,
            wanted=reporting.reports_vaporized_oil_gas_ratio,
        ),
        gas_solubility_in_water=keep(
            array=initial_state.gas_solubility_in_water,
            wanted=reporting.reports_gas_solubility_in_water,
        ),
        oil_bubble_point_pressure=keep(
            array=initial_state.oil_bubble_point_pressure,
            wanted=reporting.reports_oil_bubble_point,
        ),
        gas_dew_point_pressure=keep(
            array=initial_state.gas_dew_point_pressure,
            wanted=reporting.reports_gas_dew_point,
        ),
        water_bubble_point_pressure=keep(
            array=initial_state.water_bubble_point_pressure,
            wanted=reporting.reports_water_bubble_point,
        ),
        oil_mass=keep(array=initial_state.oil_mass, wanted=True),
        water_mass=keep(array=initial_state.water_mass, wanted=True),
        free_gas_mass=keep(array=initial_state.free_gas_mass, wanted=True),
        dissolved_gas_mass_in_oil=keep(array=initial_state.dissolved_gas_mass_in_oil, wanted=True),
        dissolved_gas_mass_in_water=keep(
            array=initial_state.dissolved_gas_mass_in_water, wanted=True
        ),
        vaporized_oil_mass_in_gas=keep(array=initial_state.vaporized_oil_mass_in_gas, wanted=True),
        vaporized_water_gas_ratio=keep(
            array=initial_state.vaporized_water_gas_ratio,
            wanted=reporting.reports_vaporized_water_gas_ratio,
        ),
        vaporized_water_mass_in_gas=keep(
            array=initial_state.vaporized_water_mass_in_gas, wanted=True
        ),
    )


@numba.njit(cache=True, parallel=True, error_model="numpy", boundscheck=False)
def write_reported_cells(
    *,
    cell_to_row: IntArray[OneDimension],
    tag: IntArray[OneDimension],
    pressure: NumberArray[OneDimension],
    oil_saturation: NumberArray[OneDimension],
    water_saturation: NumberArray[OneDimension],
    gas_saturation: NumberArray[OneDimension],
    phase_pressures: NumberArray[TwoDimensions],
    volume_factors: NumberArray[TwoDimensions],
    ratios: NumberArray[TwoDimensions],
    surface_densities: NumberArray[TwoDimensions],
    pore_volumes: NumberArray[OneDimension],
    stb_to_volume_factor: Number,
    has_oil: Boolean,
    has_water: Boolean,
    has_gas: Boolean,
    reports_solution_gor: Boolean,
    reports_vaporized_oil_gas_ratio: Boolean,
    reports_gas_solubility_in_water: Boolean,
    reports_vaporized_water_gas_ratio: Boolean,
    reports_oil_bubble_point: Boolean,
    reports_gas_dew_point: Boolean,
    reports_water_bubble_point: Boolean,
    constants: ConstantCells,
    inactive: ReportedCells,
    out: ReportedCells,
) -> Integer:
    """
    Writes the cell arrays of one state from the properties of the accepted iterate.

    Every ratio comes from `ratios`, the value the solve evaluated, and every mass from the pore
    volume, the saturation, the formation volume factor and the stock-tank density the solve used.
    A saturated row's bubble or dew point is its own phase pressure. An undersaturated row's is
    left `NaN`, for the caller to evaluate from the table. A cell without a row takes its
    ratios, saturation pressures and masses from `inactive`, and the pressure and saturations from
    the workspace like every other cell.

    :param cell_to_row: Shape `(n_cells,)`. The row of each cell, negative for a cell without one.
    :param tag: Shape `(n_rows,)`. The `VariableTag` of each row.
    :param pressure: Shape `(n_cells,)`. Pressure of the reference phase.
    :param oil_saturation: Shape `(n_cells,)`.
    :param water_saturation: Shape `(n_cells,)`.
    :param gas_saturation: Shape `(n_cells,)`.
    :param phase_pressures: Shape `(n_rows, 3)`. Oil, water and gas phase pressures.
    :param volume_factors: Shape `(n_rows, 3)`. Formation volume factors of the iterate.
    :param ratios: Shape `(n_rows, 4)`. The ratios `Rs`, `Rsw`, `Rv` and `Rvw`, in that order.
    :param surface_densities: Shape `(n_rows, 3)`. Stock-tank oil, water and gas densities.
    :param pore_volumes: Shape `(n_cells,)`. Pore volumes at `pressure`.
    :param stb_to_volume_factor: Volume of a stock-tank barrel in the volume unit of the gas.
    :param has_oil: Whether the system has oil.
    :param has_water: Whether the system has water.
    :param has_gas: Whether the system has gas.
    :param reports_solution_gor: Whether `Rs` is written. If not, it is read from `constants`.
    :param reports_vaporized_oil_gas_ratio: Whether `Rv` is written.
    :param reports_gas_solubility_in_water: Whether `Rsw` is written.
    :param reports_vaporized_water_gas_ratio: Whether `Rvw` and the mass of the water in the gas
        are written.
    :param reports_oil_bubble_point: Whether the oil bubble point is written.
    :param reports_gas_dew_point: Whether the gas dew point is written.
    :param reports_water_bubble_point: Whether the water bubble point is written.
    :param constants: The ratios the states share, read where a ratio is not written.
    :param inactive: What a cell without a row reports.
    :param out: The arrays to write. A field that is not written is empty.
    :returns: How many cells hold a value that is not finite in a field that must be finite.
    """
    o_pressure = out.pressure
    o_oil_saturation = out.oil_saturation
    o_water_saturation = out.water_saturation
    o_gas_saturation = out.gas_saturation
    o_solution_gor = out.solution_gor
    o_vaporized = out.vaporized_oil_gas_ratio
    o_dissolved = out.gas_solubility_in_water
    o_bubble = out.oil_bubble_point_pressure
    o_dew = out.gas_dew_point_pressure
    o_water_bubble = out.water_bubble_point_pressure
    o_oil_mass = out.oil_mass
    o_water_mass = out.water_mass
    o_free_gas_mass = out.free_gas_mass
    o_dissolved_in_oil = out.dissolved_gas_mass_in_oil
    o_dissolved_in_water = out.dissolved_gas_mass_in_water
    o_vaporized_in_gas = out.vaporized_oil_mass_in_gas
    o_water_vapor = out.vaporized_water_gas_ratio
    o_water_vapor_in_gas = out.vaporized_water_mass_in_gas
    inverse_factor = 1.0 / stb_to_volume_factor

    bad = 0
    for cell in numba.prange(cell_to_row.shape[0]):
        row = cell_to_row[cell]
        p = pressure[cell]
        so = oil_saturation[cell]
        sw = water_saturation[cell]
        sg = gas_saturation[cell]
        o_pressure[cell] = p
        o_oil_saturation[cell] = so
        o_water_saturation[cell] = sw
        o_gas_saturation[cell] = sg
        finite = np.isfinite(p) and np.isfinite(so) and np.isfinite(sw) and np.isfinite(sg)

        if row < 0:
            if reports_solution_gor:
                o_solution_gor[cell] = inactive.solution_gor[cell]
            if reports_vaporized_oil_gas_ratio:
                o_vaporized[cell] = inactive.vaporized_oil_gas_ratio[cell]
            if reports_gas_solubility_in_water:
                o_dissolved[cell] = inactive.gas_solubility_in_water[cell]
            if reports_oil_bubble_point:
                o_bubble[cell] = inactive.oil_bubble_point_pressure[cell]
            if reports_gas_dew_point:
                o_dew[cell] = inactive.gas_dew_point_pressure[cell]
            if reports_water_bubble_point:
                o_water_bubble[cell] = inactive.water_bubble_point_pressure[cell]
            o_oil_mass[cell] = inactive.oil_mass[cell]
            o_water_mass[cell] = inactive.water_mass[cell]
            o_free_gas_mass[cell] = inactive.free_gas_mass[cell]
            o_dissolved_in_oil[cell] = inactive.dissolved_gas_mass_in_oil[cell]
            o_dissolved_in_water[cell] = inactive.dissolved_gas_mass_in_water[cell]
            o_vaporized_in_gas[cell] = inactive.vaporized_oil_mass_in_gas[cell]
            if reports_vaporized_water_gas_ratio:
                o_water_vapor[cell] = inactive.vaporized_water_gas_ratio[cell]
            o_water_vapor_in_gas[cell] = inactive.vaporized_water_mass_in_gas[cell]
        else:
            row_tag = tag[row]
            rs = ratios[row, OIL] if reports_solution_gor else constants.solution_gor[cell]
            rv = (
                ratios[row, GAS]
                if reports_vaporized_oil_gas_ratio
                else constants.vaporized_oil_gas_ratio[cell]
            )
            rsw = (
                ratios[row, WATER]
                if reports_gas_solubility_in_water
                else constants.gas_solubility_in_water[cell]
            )
            rvw = (
                ratios[row, VAPOR_WATER]
                if reports_vaporized_water_gas_ratio
                else constants.vaporized_water_gas_ratio[cell]
            )
            if reports_solution_gor:
                o_solution_gor[cell] = rs
                finite = finite and np.isfinite(rs)
            if reports_vaporized_oil_gas_ratio:
                o_vaporized[cell] = rv
                finite = finite and np.isfinite(rv)
            if reports_vaporized_water_gas_ratio:
                o_water_vapor[cell] = rvw
                finite = finite and np.isfinite(rvw)
            if reports_gas_solubility_in_water:
                o_dissolved[cell] = rsw
                finite = finite and np.isfinite(rsw)
            if reports_oil_bubble_point:
                o_bubble[cell] = (
                    phase_pressures[row, OIL] if row_tag != UNDERSATURATED_OIL else np.nan
                )
            if reports_gas_dew_point:
                o_dew[cell] = (
                    phase_pressures[row, GAS]
                    if row_tag != UNDERSATURATED_GAS and row_tag != DRY_UNDERSATURATED_GAS
                    else np.nan
                )
            if reports_water_bubble_point:
                o_water_bubble[cell] = (
                    phase_pressures[row, WATER] if row_tag != UNDERSATURATED_WATER else np.nan
                )

            pore_volume = pore_volumes[cell]
            oil_mass = 0.0
            water_mass = 0.0
            free_gas_mass = 0.0
            if has_oil:
                oil_mass = (
                    so * pore_volume / volume_factors[row, OIL] * surface_densities[row, OIL]
                )
            if has_water:
                water_mass = (
                    sw * pore_volume / volume_factors[row, WATER] * surface_densities[row, WATER]
                )
            if has_gas:
                free_gas_mass = (
                    sg * pore_volume / volume_factors[row, GAS] * surface_densities[row, GAS]
                )
            dissolved_in_oil = 0.0
            dissolved_in_water = 0.0
            vaporized_in_gas = 0.0
            water_in_gas = 0.0
            if has_gas:
                gas_density = surface_densities[row, GAS]
                if has_oil:
                    oil_density = surface_densities[row, OIL]
                    dissolved_in_oil = rs * oil_mass * (gas_density / oil_density) * inverse_factor
                    vaporized_in_gas = (
                        rv * free_gas_mass * (oil_density / gas_density) * stb_to_volume_factor
                    )
                if has_water:
                    water_density = surface_densities[row, WATER]
                    dissolved_in_water = (
                        rsw * water_mass * (gas_density / water_density) * inverse_factor
                    )
                    if reports_vaporized_water_gas_ratio:
                        water_in_gas = (
                            rvw
                            * free_gas_mass
                            * (water_density / gas_density)
                            * stb_to_volume_factor
                        )

            o_oil_mass[cell] = oil_mass
            o_water_mass[cell] = water_mass
            o_free_gas_mass[cell] = free_gas_mass
            o_dissolved_in_oil[cell] = dissolved_in_oil
            o_dissolved_in_water[cell] = dissolved_in_water
            o_vaporized_in_gas[cell] = vaporized_in_gas
            o_water_vapor_in_gas[cell] = water_in_gas
            finite = (
                finite
                and np.isfinite(oil_mass)
                and np.isfinite(water_mass)
                and np.isfinite(free_gas_mass)
                and np.isfinite(dissolved_in_oil)
                and np.isfinite(dissolved_in_water)
                and np.isfinite(vaporized_in_gas)
                and np.isfinite(water_in_gas)
            )

        if not finite:
            bad += 1
    return bad


def properties_describe_state(*, workspace: SolverWorkspace) -> Boolean:
    """
    Whether `workspace.properties` and the caches were evaluated at the unknowns now in `x`.

    A schedule item that fires clears the `evaluated` flag, as it may have edited what the
    properties were evaluated from, so they are evaluated again for the state that follows it.

    :param workspace: The solver workspace.
    :returns: `True` if the properties are marked as evaluated, and the evaluated iterate and tags
        equal the current ones.
    """
    state = workspace.state
    return (
        state.evaluated[0]
        and np.array_equal(state.evaluated_tag, state.tag)
        and np.array_equal(state.evaluated_x, state.x)
    )


def describe_non_finite(*, cells: ReportedCells) -> str | None:
    """
    Finds the fields of a state that hold a value that is not finite, which a state with a count
    above zero from `write_reported_cells` has.

    :param cells: The arrays that were written.
    :returns: A description naming each such field and its first cell, `None` if there is none.
    """
    found: list[str] = []
    for name in CHECKED_FIELDS:
        array = getattr(cells, name)
        if array.shape[0] == 0:
            continue

        finite = np.isfinite(array)
        if not finite.all():
            cell = int(np.argmin(finite))
            found.append(f"`{name}` is {array[cell]!r} in cell {cell}")
    return "; ".join(found) if found else None


class ReservoirStateBuilder:
    """
    Builds the reservoir states of one run from its solver workspace.

    Made once, after the workspaces. The checks of shapes, the arrays the states share and what
    cells without a row report are done here, so a state costs one compiled pass.
    """

    def __init__(
        self,
        *,
        workspace: SolverWorkspace,
        initial_state: ReservoirState,
        unit_system: UnitSystem,
        dtype: npt.DTypeLike = None,
        freeze_saturation_pressure: Boolean = False,
    ) -> None:
        """
        :param workspace: The solver workspace of the run.
        :param initial_state: The state the run started from.
        :param unit_system: The unit system of the states.
        :param dtype: The dtype of the arrays of a state. `bores.precision.get_compute_dtype()` if
            not given.
        :param freeze_saturation_pressure: Whether the run holds its saturation pressures fixed.
        :raises ValidationError: If an array of the workspace or of the initial state does not have
            the size its cells, rows or phases need. Every mismatch is named.
        """
        self.workspace = workspace
        self.unit_system = unit_system
        self.dtype = np.dtype(dtype) if dtype is not None else get_compute_dtype()
        self.reporting = get_cell_reporting(
            workspace=workspace, freeze_saturation_pressure=freeze_saturation_pressure
        )
        self.check_shapes(initial_state=initial_state)
        self.constants = build_constant_cells(
            initial_state=initial_state, reporting=self.reporting, dtype=self.dtype
        )
        cell_to_row = workspace.topology.active.cell_to_row
        self.has_inactive_cells = bool((cell_to_row < 0).any())
        self.inactive = (
            build_inactive_cells(
                initial_state=initial_state, reporting=self.reporting, dtype=self.dtype
            )
            if self.has_inactive_cells
            else ReportedCells(
                *([read_only(np.empty(0, dtype=self.dtype))] * len(ReportedCells._fields))
            )
        )
        self.empty = np.empty(0, dtype=self.dtype)

    def check_shapes(self, *, initial_state: ReservoirState) -> None:
        """
        Checks the sizes of every array a state is built from.

        :param initial_state: The state the run started from.
        :raises ValidationError: Naming every array of the wrong size.
        """
        workspace = self.workspace
        n_cells = workspace.topology.active.cell_to_row.shape[0]
        n_rows = workspace.topology.active.row_to_cell.shape[0]
        inputs = workspace.inputs
        expected: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {}
        for name in (
            "pressure",
            "oil_saturation",
            "water_saturation",
            "gas_saturation",
            "solution_gor",
            "vaporized_oil_gas_ratio",
            "gas_solubility_in_water",
        ):
            expected[f"the workspace's `{name}`"] = (
                getattr(inputs.reservoir, name).shape,
                (n_cells,),
            )

        expected["the pore volumes"] = (inputs.pore_volumes.shape, (n_cells,))
        for name in ("phase_pressures", "volume_factors"):
            expected[f"`properties.{name}`"] = (
                getattr(workspace.properties, name).shape,
                (n_rows, 3),
            )
        expected["`properties.ratios`"] = (workspace.properties.ratios.shape, (n_rows, 4))

        expected["`state.tag`"] = (workspace.state.tag.shape, (n_rows,))
        expected["the surface densities"] = (workspace.static.surface_densities.shape, (n_rows, 3))
        for name in ("temperature", "oil_mass", "water_mass", "free_gas_mass"):
            expected[f"the initial state's `{name}`"] = (
                getattr(initial_state, name).shape,
                (n_cells,),
            )

        wrong = [
            f"{label} has shape {found}, not {wanted}"
            for label, (found, wanted) in expected.items()
            if found != wanted
        ]
        if wrong:
            raise ValidationError(
                "The arrays a model state is built from do not fit the cells of the run: "
                + "; ".join(wrong)
                + "."
            )

    def evaluate(self) -> None:
        """Evaluates the properties at the accepted iterate if they describe another one."""
        if not properties_describe_state(workspace=self.workspace):
            evaluate_properties(workspace=self.workspace)

    def build(self, *, hysteresis: Hysteresis | None = None) -> tuple[ReservoirState, str | None]:
        """
        Builds the reservoir state at the accepted iterate of the workspace.

        :param hysteresis: The hysteresis history the state carries, `None` for none.
        :returns: The state, and a description of every field that holds a value that is not
            finite, `None` if all are finite.
        """
        self.evaluate()
        workspace = self.workspace
        reporting = self.reporting
        constants = self.constants
        n_cells = workspace.topology.active.cell_to_row.shape[0]
        dtype = self.dtype
        empty = self.empty

        def fresh(*, changes: Boolean = True) -> NumberArray[OneDimension]:
            return np.empty(n_cells, dtype=dtype) if changes else empty

        cells = ReportedCells(
            pressure=fresh(),
            oil_saturation=fresh(),
            water_saturation=fresh(),
            gas_saturation=fresh(),
            solution_gor=fresh(changes=reporting.reports_solution_gor),
            vaporized_oil_gas_ratio=fresh(changes=reporting.reports_vaporized_oil_gas_ratio),
            gas_solubility_in_water=fresh(changes=reporting.reports_gas_solubility_in_water),
            oil_bubble_point_pressure=fresh(changes=reporting.reports_oil_bubble_point),
            gas_dew_point_pressure=fresh(changes=reporting.reports_gas_dew_point),
            water_bubble_point_pressure=fresh(changes=reporting.reports_water_bubble_point),
            oil_mass=fresh(),
            water_mass=fresh(),
            free_gas_mass=fresh(),
            dissolved_gas_mass_in_oil=fresh(),
            dissolved_gas_mass_in_water=fresh(),
            vaporized_oil_mass_in_gas=fresh(),
            vaporized_water_gas_ratio=fresh(changes=reporting.reports_vaporized_water_gas_ratio),
            vaporized_water_mass_in_gas=fresh(),
        )
        reservoir = workspace.inputs.reservoir
        properties = workspace.properties
        bad = write_reported_cells(
            cell_to_row=workspace.topology.active.cell_to_row,
            tag=workspace.state.tag,
            pressure=reservoir.pressure,
            oil_saturation=reservoir.oil_saturation,
            water_saturation=reservoir.water_saturation,
            gas_saturation=reservoir.gas_saturation,
            phase_pressures=properties.phase_pressures,
            volume_factors=properties.volume_factors,
            ratios=properties.ratios,
            surface_densities=workspace.static.surface_densities,
            pore_volumes=workspace.inputs.pore_volumes,
            stb_to_volume_factor=workspace.static.stb_to_volume_factor,
            has_oil=reporting.has_oil,
            has_water=reporting.has_water,
            has_gas=reporting.has_gas,
            reports_solution_gor=reporting.reports_solution_gor,
            reports_vaporized_oil_gas_ratio=reporting.reports_vaporized_oil_gas_ratio,
            reports_gas_solubility_in_water=reporting.reports_gas_solubility_in_water,
            reports_vaporized_water_gas_ratio=reporting.reports_vaporized_water_gas_ratio,
            reports_oil_bubble_point=reporting.reports_oil_bubble_point,
            reports_gas_dew_point=reporting.reports_gas_dew_point,
            reports_water_bubble_point=reporting.reports_water_bubble_point,
            constants=constants,
            inactive=self.inactive,
            out=cells,
        )
        self.evaluate_undersaturated_pressures(cells=cells)
        fault = describe_non_finite(cells=cells) if bad > 0 else None
        state = ReservoirState(
            pressure=cells.pressure,
            temperature=constants.temperature,
            oil_saturation=cells.oil_saturation,
            water_saturation=cells.water_saturation,
            gas_saturation=cells.gas_saturation,
            solution_gor=cells.solution_gor
            if reporting.reports_solution_gor
            else constants.solution_gor,
            oil_bubble_point_pressure=(
                cells.oil_bubble_point_pressure
                if reporting.reports_oil_bubble_point
                else constants.oil_bubble_point_pressure
            ),
            vaporized_oil_gas_ratio=(
                cells.vaporized_oil_gas_ratio
                if reporting.reports_vaporized_oil_gas_ratio
                else constants.vaporized_oil_gas_ratio
            ),
            gas_dew_point_pressure=(
                cells.gas_dew_point_pressure
                if reporting.reports_gas_dew_point
                else constants.gas_dew_point_pressure
            ),
            gas_solubility_in_water=(
                cells.gas_solubility_in_water
                if reporting.reports_gas_solubility_in_water
                else constants.gas_solubility_in_water
            ),
            water_bubble_point_pressure=(
                cells.water_bubble_point_pressure
                if reporting.reports_water_bubble_point
                else constants.water_bubble_point_pressure
            ),
            oil_mass=cells.oil_mass,
            water_mass=cells.water_mass,
            free_gas_mass=cells.free_gas_mass,
            dissolved_gas_mass_in_oil=cells.dissolved_gas_mass_in_oil,
            dissolved_gas_mass_in_water=cells.dissolved_gas_mass_in_water,
            vaporized_oil_mass_in_gas=cells.vaporized_oil_mass_in_gas,
            vaporized_water_gas_ratio=(
                cells.vaporized_water_gas_ratio
                if reporting.reports_vaporized_water_gas_ratio
                else constants.vaporized_water_gas_ratio
            ),
            vaporized_water_mass_in_gas=cells.vaporized_water_mass_in_gas,
            hysteresis=hysteresis,
            unit_system=self.unit_system,
        )
        return state, fault

    def evaluate_undersaturated_pressures(self, *, cells: ReportedCells) -> None:
        """
        Fills the saturation pressures of the rows that are undersaturated, from the tables, as
        `write_reported_cells` left them `NaN`. Only those rows are evaluated.

        :param cells: The arrays `write_reported_cells` wrote, changed in place.
        """
        reporting = self.reporting
        workspace = self.workspace
        tag = workspace.state.tag
        row_to_cell = workspace.topology.active.row_to_cell
        inputs = workspace.inputs
        pvt = inputs.fluid.pvt

        if reporting.reports_oil_bubble_point:
            rows = np.flatnonzero(tag == UNDERSATURATED_OIL)
            if rows.shape[0] > 0:
                from bores.blackoil.caches.pvt import compute_saturation_pressures

                at = row_to_cell[rows]
                bubble, _ = compute_saturation_pressures(
                    temperature=inputs.temperature[at],  # type: ignore[arg-type]
                    solution_gas_oil_ratio=cells.solution_gor[at].astype(np.float64),  # type: ignore[arg-type]
                    pvt_region=inputs.pvt_region[at],
                    pvt=pvt,
                    dtype=np.float64,
                )
                cells.oil_bubble_point_pressure[at] = bubble

        if reporting.reports_gas_dew_point:
            rows = np.flatnonzero((tag == UNDERSATURATED_GAS) | (tag == DRY_UNDERSATURATED_GAS))
            if rows.shape[0] > 0:
                from bores.blackoil.caches.pvt import compute_saturation_pressures

                at = row_to_cell[rows]
                _, dew = compute_saturation_pressures(
                    temperature=inputs.temperature[at],  # type: ignore[arg-type]
                    solution_gas_oil_ratio=np.zeros(rows.shape[0], dtype=np.float64),
                    pvt_region=inputs.pvt_region[at],
                    pvt=pvt,
                    vaporized_oil_ratio=cells.vaporized_oil_gas_ratio[at].astype(np.float64),  # type: ignore[arg-type]
                    dtype=np.float64,
                )
                cells.gas_dew_point_pressure[at] = dew

        if reporting.reports_water_bubble_point:
            rows = np.flatnonzero(tag == UNDERSATURATED_WATER)
            if rows.shape[0] > 0:
                from bores.initialization import initialize_water_gas_state

                at = row_to_cell[rows]
                _, bubble = initialize_water_gas_state(
                    pvt=pvt,
                    pvt_region_index=inputs.pvt_region[at],  # type: ignore[arg-type]
                    pressure=workspace.properties.phase_pressures[rows, WATER],
                    temperature=inputs.temperature[at],  # type: ignore[arg-type]
                    gas_solubility_in_water=cells.gas_solubility_in_water[at].astype(np.float64),  # type: ignore[arg-type]
                    salinity=inputs.salinity[at] if inputs.salinity is not None else None,  # type: ignore[arg-type]
                    dtype=np.float64,
                )
                cells.water_bubble_point_pressure[at] = bubble
