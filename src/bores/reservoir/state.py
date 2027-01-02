import typing

import attrs
import numba
import numpy as np
import numpy.typing as npt
from typing_extensions import Self

from bores.constants import c
from bores.dataframes import (
    AnyDataFrame,
    Backend,
    Column,
    build_dataframe,
    get_grid_columns,
    get_label_column,
    resolve_backend,
    resolve_backend_name,
    resolve_times,
    select_cells,
)
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.precision import COMPUTE_DTYPE
from bores.serde.stores import StoreSerializable
from bores.types import (
    Boolean,
    BooleanCellArray,
    CellArray,
    Integer,
    Number,
    UnitSystem,
)
from bores.units import UnitConversionTable, get_conversion_factors
from bores.updates import update
from bores.utils import scale, scale_and_offset
from bores.validation import ValidationReport, validator

if typing.TYPE_CHECKING:
    import pandas as pd  # type: ignore[import]
    import polars as pl  # type: ignore[import]

__all__ = [
    "DEFAULT_DATAFRAME_FIELDS",
    "DERIVED_DATAFRAME_FIELDS",
    "HYSTERESIS_DATAFRAME_FIELDS",
    "STORED_DATAFRAME_FIELDS",
    "Hysteresis",
    "ReservoirState",
    "as_dataframe",
]


@numba.njit(cache=True, error_model="numpy")
def advance_phase_hysteresis_kernel(
    new_saturation: CellArray,
    previous_saturation: CellArray,
    max_saturation: CellArray,
    imbibition_flag: BooleanCellArray,
    reversal_saturation: CellArray,
    tolerance: Number,
    imbibition_when_increasing: Boolean,
    out_max_saturation: CellArray,
    out_imbibition_flag: BooleanCellArray,
    out_reversal_saturation: CellArray,
    track_minimum: Boolean,
    min_saturation: CellArray,
    out_min_saturation: CellArray,
) -> None:
    """
    Advances one phase's saturation history for every cell in a single pass.

    Every input may share memory with its output, because each cell reads all of its inputs
    before writing any of its outputs. No temporary array is created. The historical minimum is
    only read and written when `track_minimum` is set, otherwise `min_saturation` and
    `out_min_saturation` are placeholders.
    """
    for i in range(new_saturation.size):
        saturation = new_saturation[i]
        change = saturation - previous_saturation[i]
        previous_max = max_saturation[i]
        was_imbibing = imbibition_flag[i]
        reversal = reversal_saturation[i]

        moving_up = change > tolerance
        moving_down = change < -tolerance
        imbibing = was_imbibing
        if moving_up:
            imbibing = imbibition_when_increasing
        elif moving_down:
            imbibing = not imbibition_when_increasing

        new_max = max(previous_max, saturation)
        if imbibition_when_increasing:
            # Wetting phase: imbibition is the climb away from the lowest saturation reached,
            # and the turn back to drainage is where that climb ended.
            if imbibing and not was_imbibing:
                reversal = previous_saturation[i]
            elif not imbibing and was_imbibing:
                # Where imbibition actually turned around, which is below the historical maximum
                # whenever it did not reach it.
                reversal = previous_saturation[i]
        else:
            # Non-wetting phase: imbibition is the fall away from the highest saturation reached,
            # so the reversal sits at that peak for as long as the peak stands.
            reversal = new_max

        out_max_saturation[i] = new_max
        out_imbibition_flag[i] = imbibing
        out_reversal_saturation[i] = reversal
        if track_minimum:
            out_min_saturation[i] = min(min_saturation[i], saturation)


def advance_phase_hysteresis(
    *,
    new_saturation: CellArray,
    previous_saturation: CellArray,
    max_saturation: CellArray,
    imbibition_flag: BooleanCellArray,
    reversal_saturation: CellArray,
    imbibition_when_increasing: Boolean,
    tolerance: Number | None = None,
    out_max_saturation: CellArray | None = None,
    out_imbibition_flag: BooleanCellArray | None = None,
    out_reversal_saturation: CellArray | None = None,
    min_saturation: CellArray | None = None,
    out_min_saturation: CellArray | None = None,
) -> tuple[CellArray, BooleanCellArray, CellArray]:
    """
    Updates one phase's tracked saturation history for one new saturation
    value, per cell.

    Which way a phase moves during imbibition depends on its role. A wetting phase imbibes
    while its saturation rises, so its reversal sits at the lowest saturation reached before
    the rise. A non-wetting phase imbibes while its saturation falls, so its reversal sits at
    the highest saturation it has reached, which is also the saturation that sets how much of
    it gets trapped. The previous saturation is needed as well as the historical maximum,
    because a phase can turn around well before it reaches its own peak. A change no larger
    than `tolerance` counts as no movement, so solver round-off cannot flip the regime.

    Passing the `out_*` arrays writes the result into them, which may be the input
    arrays themselves, so no memory is allocated. All arrays must be C-contiguous.

    :param new_saturation: This timestep's saturation, per cell.
    :param previous_saturation: The saturation this phase had before this update.
    :param max_saturation: The historical maximum before this update.
    :param imbibition_flag: Whether the phase was on its imbibition path before this update.
    :param reversal_saturation: The saturation at the last known reversal,
        before this update.
    :param imbibition_when_increasing: `True` for a wetting phase, whose imbibition raises its
        saturation. `False` for a non-wetting phase, whose imbibition lowers it.
    :param tolerance: Smallest saturation change that counts as movement.
        `HYSTERESIS_SATURATION_TOLERANCE` if not given.
    :param out_max_saturation: Receives the new historical maximum.
    :param out_imbibition_flag: Receives the new imbibition flag.
    :param out_reversal_saturation: Receives the new reversal saturation.
    :param min_saturation: The historical minimum before this update. Give it, with
        `out_min_saturation`, to track the minimum as well, which a wetting phase needs when the
        non-wetting phase's peak is read off it. Not tracked when omitted.
    :param out_min_saturation: Receives the new historical minimum. Required with
        `min_saturation`, and may be that same array.
    :returns: `(new_max_saturation, new_imbibition_flag, new_reversal_saturation)`. The minimum is
        written to `out_min_saturation`.
    :raises ValidationError: If only one of `min_saturation` and `out_min_saturation` is given.
    """
    tolerance = typing.cast(
        Number, c.HYSTERESIS_SATURATION_TOLERANCE if tolerance is None else tolerance
    )
    new_max = np.empty_like(max_saturation) if out_max_saturation is None else out_max_saturation
    new_flag = (
        np.empty_like(imbibition_flag) if out_imbibition_flag is None else out_imbibition_flag
    )
    new_reversal = (
        np.empty_like(reversal_saturation)
        if out_reversal_saturation is None
        else out_reversal_saturation
    )
    for name, array in (
        ("out_max_saturation", new_max),
        ("out_imbibition_flag", new_flag),
        ("out_reversal_saturation", new_reversal),
    ):
        if not array.flags.c_contiguous:
            raise ValidationError(f"`{name}` must be C-contiguous so it can be written in place.")

    track_minimum = min_saturation is not None
    if track_minimum != (out_min_saturation is not None):
        raise ValidationError("`min_saturation` and `out_min_saturation` must be given together.")
    if out_min_saturation is not None and not out_min_saturation.flags.c_contiguous:
        raise ValidationError(
            "`out_min_saturation` must be C-contiguous so it can be written in place."
        )

    placeholder = np.empty(1, dtype=max_saturation.dtype)
    advance_phase_hysteresis_kernel(
        new_saturation=new_saturation.reshape(-1),
        previous_saturation=previous_saturation.reshape(-1),
        max_saturation=max_saturation.reshape(-1),
        imbibition_flag=imbibition_flag.reshape(-1),
        reversal_saturation=reversal_saturation.reshape(-1),
        tolerance=tolerance,
        imbibition_when_increasing=imbibition_when_increasing,
        out_max_saturation=new_max.reshape(-1),
        out_imbibition_flag=new_flag.reshape(-1),
        out_reversal_saturation=new_reversal.reshape(-1),
        track_minimum=track_minimum,
        min_saturation=typing.cast(
            "CellArray", placeholder if min_saturation is None else min_saturation.reshape(-1)
        ),
        out_min_saturation=typing.cast(
            "CellArray",
            placeholder if out_min_saturation is None else out_min_saturation.reshape(-1),
        ),
    )
    return new_max, new_flag, new_reversal


@attrs.frozen(slots=True, kw_only=True)
class Hysteresis(StoreSerializable):
    """
    Drainage/imbibition hysteresis tracking for Killough scanning curves.

    Maintains historical saturation extrema and displacement-regime flags
    required to compute effective residual saturations on the scanning curves.

    All arrays are dimensionless (saturations, flags) and therefore require
    no unit conversion.
    """

    max_water_saturation: CellArray
    """
    Shape (n_cells,) - historical maximum water saturation reached in each
    cell (fraction).

    Updated whenever the current water saturation exceeds the stored maximum. 
    Determines the imbibition end-point on the scanning curve when drainage reverses.
    """

    max_gas_saturation: CellArray
    """
    Shape (n_cells,) - historical maximum gas saturation reached in each
    cell (fraction).

    Analogous to `max_water_saturation` for the gas phase.
    """

    min_water_saturation: CellArray
    """
    Shape (n_cells,) - historical minimum water saturation reached in each cell (fraction).

    Updated whenever the current water saturation falls below the stored minimum. In a water-wet
    system the oil is the non-wetting phase, so the highest oil saturation it has reached is read
    off this minimum, and the oil scanning curves start from it.
    """

    min_gas_saturation: CellArray
    """
    Shape (n_cells,) - historical minimum gas saturation reached in each cell (fraction).

    Updated whenever the current gas saturation falls below the stored minimum. Gas is the
    non-wetting phase, so a gas scanning curve runs from the peak (`max_gas_saturation`) down to
    this minimum, where it meets the imbibition curve.
    """

    water_imbibition_flag: BooleanCellArray
    """
    Shape (n_cells,) - `True` if water is currently on its imbibition path.

    For a water-wet system that is water saturation rising, and for an oil-wet system it is
    water saturation falling. `False` indicates drainage.
    """

    gas_imbibition_flag: BooleanCellArray
    """
    Shape (n_cells,) - `True` if gas is currently on its imbibition path.

    Gas is the non-wetting phase, so imbibition is gas saturation falling away from
    `max_gas_saturation`. `False` indicates drainage, gas saturation rising.
    """

    water_reversal_saturation: CellArray
    """
    Shape (n_cells,) - water saturation at the most recent
    drainage-to-imbibition (or reverse) reversal point (fraction).

    The saturation the water phase turned around at: the lowest it had reached when it began
    to imbibe, and the highest the imbibition reached when it turned back to drain. Starting
    saturation of a scanning curve when the displacement regime changes.
    """

    gas_reversal_saturation: CellArray
    """
    Shape (n_cells,) - gas saturation at the most recent reversal point
    (fraction).

    Gas imbibes while its saturation falls, so the reversal is the highest gas saturation
    reached, which is the saturation Land's relation turns into trapped gas.
    """

    @classmethod
    def from_saturation(
        cls,
        *,
        water_saturation: npt.ArrayLike,
        gas_saturation: npt.ArrayLike,
    ) -> Self:
        """
        Loads a `Hysteresis` from saturation arrays.

        Sets maximum saturations to the current values, marks all cells as
        drainage (not yet reversing), and places reversal points at the
        current saturation values.

        :param water_saturation: Array-like (n_cells,) - water saturation per cell (fraction).
        :param gas_saturation: Array-like (n_cells,) - gas saturation per cell (fraction).
        :returns: Initialised `Hysteresis`.
        """
        sw = np.asarray(water_saturation, dtype=COMPUTE_DTYPE)
        sg = np.asarray(gas_saturation, dtype=COMPUTE_DTYPE)
        return cls(
            max_water_saturation=typing.cast(CellArray, sw.copy()),
            max_gas_saturation=typing.cast(CellArray, sg.copy()),
            min_water_saturation=typing.cast(CellArray, sw.copy()),
            min_gas_saturation=typing.cast(CellArray, sg.copy()),
            water_imbibition_flag=typing.cast(
                BooleanCellArray, np.zeros(sw.shape, dtype=np.bool_)
            ),
            gas_imbibition_flag=typing.cast(BooleanCellArray, np.zeros(sg.shape, dtype=np.bool_)),
            water_reversal_saturation=typing.cast(CellArray, sw.copy()),
            gas_reversal_saturation=typing.cast(CellArray, sg.copy()),
        )

    def advance(
        self,
        *,
        water_saturation: npt.ArrayLike,
        gas_saturation: npt.ArrayLike,
        previous_water_saturation: npt.ArrayLike,
        previous_gas_saturation: npt.ArrayLike,
        water_imbibition_when_increasing: Boolean,
        gas_imbibition_when_increasing: Boolean,
        tolerance: Number | None = None,
    ) -> Self:
        """
        Returns a new `Hysteresis` updated for the current timestep's saturations.

        For each phase, the imbibition flag says whether it is moving the way its wettability
        role calls imbibition (rising for a wetting phase, falling for a non-wetting one).
        The historical maximum extends whenever the saturation rises past it, and the reversal
        point moves to where the phase last turned into imbibition.

        Call this once per timestep, after the new saturations for that
        step are known, to keep the tracked history current for the next
        saturation-function evaluation.

        :param water_saturation: Array-like (n_cells,) - this timestep's
            water saturation per cell (fraction).
        :param gas_saturation: Array-like (n_cells,) - this timestep's gas
            saturation per cell (fraction).
        :param previous_water_saturation: Array-like (n_cells,) - the water
            saturation this cell had before this timestep, needed to tell
            which way it is currently moving.
        :param previous_gas_saturation: Array-like (n_cells,) - the gas
            saturation this cell had before this timestep.
        :param water_imbibition_when_increasing: `True` when water is the wetting phase of the
            oil-water system, so that water imbibes while its saturation rises.
        :param gas_imbibition_when_increasing: `True` only when gas is the wetting phase of the
            gas-oil system. Gas is normally non-wetting, so this is normally `False`.
        :param tolerance: Smallest saturation change that counts as a phase moving.
            `HYSTERESIS_SATURATION_TOLERANCE` if not given.
        :returns: New `Hysteresis` reflecting this timestep.
        """
        sw = np.asarray(water_saturation, dtype=COMPUTE_DTYPE)
        sg = np.asarray(gas_saturation, dtype=COMPUTE_DTYPE)
        previous_sw = np.asarray(previous_water_saturation, dtype=COMPUTE_DTYPE)
        previous_sg = np.asarray(previous_gas_saturation, dtype=COMPUTE_DTYPE)

        new_min_water_saturation = np.empty_like(self.min_water_saturation)
        new_min_gas_saturation = np.empty_like(self.min_gas_saturation)
        new_max_water_saturation, new_water_imbibition_flag, new_water_reversal_saturation = (
            advance_phase_hysteresis(
                new_saturation=typing.cast(CellArray, sw),
                previous_saturation=typing.cast(CellArray, previous_sw),
                max_saturation=self.max_water_saturation,
                imbibition_flag=self.water_imbibition_flag,
                reversal_saturation=self.water_reversal_saturation,
                imbibition_when_increasing=water_imbibition_when_increasing,
                tolerance=tolerance,
                min_saturation=self.min_water_saturation,
                out_min_saturation=typing.cast(CellArray, new_min_water_saturation),
            )
        )
        new_max_gas_saturation, new_gas_imbibition_flag, new_gas_reversal_saturation = (
            advance_phase_hysteresis(
                new_saturation=typing.cast(CellArray, sg),
                previous_saturation=typing.cast(CellArray, previous_sg),
                max_saturation=self.max_gas_saturation,
                imbibition_flag=self.gas_imbibition_flag,
                reversal_saturation=self.gas_reversal_saturation,
                imbibition_when_increasing=gas_imbibition_when_increasing,
                tolerance=tolerance,
                min_saturation=self.min_gas_saturation,
                out_min_saturation=typing.cast(CellArray, new_min_gas_saturation),
            )
        )
        return attrs.evolve(
            self,
            max_water_saturation=new_max_water_saturation,
            max_gas_saturation=new_max_gas_saturation,
            min_water_saturation=typing.cast(CellArray, new_min_water_saturation),
            min_gas_saturation=typing.cast(CellArray, new_min_gas_saturation),
            water_imbibition_flag=new_water_imbibition_flag,
            gas_imbibition_flag=new_gas_imbibition_flag,
            water_reversal_saturation=new_water_reversal_saturation,
            gas_reversal_saturation=new_gas_reversal_saturation,
        )


@attrs.frozen(slots=True, kw_only=True)
class ReservoirState(StoreSerializable):
    """
    Reservoir (dynamic) per-cell state, updated at every time step.

    This is the canonical state that the solver integrates forward in time.
    It holds exactly the quantities that cannot be recomputed from static
    data alone:

    **Primary unknowns** (solved implicitly):

    - `pressure` - pressure of the reference phase, which is oil, or water in a model without oil.
    - `oil_saturation`, `water_saturation`, `gas_saturation` - phase
      saturations (must sum to 1 in every cell).
    - `solution_gor` (Rs) - gas dissolved in oil per unit stock-tank oil
      volume. *Primary variable in saturated cells* (Sg > 0); capped at
      bubble-point Rs in undersaturated cells.
    - `oil_bubble_point_pressure` - *primary variable in undersaturated oil
      cells* (Sg = 0, where Po >= Pbub, so Pbub is the bubble-point the oil keeps).
      In saturated cells (Sg > 0) it equals the oil pressure, and holds no information
      of its own.
    - `vaporized_oil_gas_ratio` (Rv) - stock-tank oil vaporized in gas per unit
      standard gas volume. Primary variable for volatile-oil / gas-condensate
      models when So = 0.
    - `water_bubble_point_pressure` - bubble-point pressure of the water
      phase with respect to dissolved gas (Rsw). Relevant for CO₂ or sour-gas
      reservoirs where gas solubility in water is non-negligible.
    - `gas_dew_point_pressure` - dew-point pressure of the gas phase; primary
      variable in condensate models when So = 0.
    - `gas_solubility_in_water` (Rsw) - gas dissolved in water per unit
      stock-tank water volume.

    **Component masses**: computed from the variables above, the pore volume at the current
    pressure and each PVT region's tables when a state is read out of a running simulation,
    and are never advanced by the solver:

    - `oil_mass`, `water_mass`, `free_gas_mass`
    - `dissolved_gas_mass_in_oil`, `dissolved_gas_mass_in_water`
    - `vaporized_oil_mass_in_gas`, `vaporized_water_mass_in_gas`

    Use `convert(target)` to rescale to another unit system, or
    `evolve(**kwargs)` to produce a new state with selected fields replaced.
    """

    pressure: CellArray
    """
    Shape (n_cells,) - pressure of the reference phase, which is oil, or water in a model
    without oil (`Phases.reference_phase`).

    Units: psi (FIELD), bar (METRIC), atm (LAB), Pa (SI).
    Primary implicit unknown in the pressure equation.
    Phase pressures for water and gas are recovered via capillary pressure:
    Pw = Po - Pcow,  Pg = Po + Pcgo. With a water reference, Pg = Pw + Pcgw.
    """

    temperature: CellArray
    """
    Shape (n_cells,) - reservoir temperature, one value per cell.

    Units: °F (FIELD), °C (METRIC / LAB), K (SI).

    For standard isothermal black-oil the array is uniform (a single
    reservoir temperature broadcast across all cells) or a per-region temperature distribution.
    """

    oil_saturation: CellArray
    """
    Shape (n_cells,) - oil-phase saturation (fraction, [0, 1]).

    Derived as So = 1 - Sw - Sg after updating Sw and Sg.
    Must satisfy So + Sw + Sg = 1 in every cell.
    """

    water_saturation: CellArray
    """Shape (n_cells,) - water-phase saturation (fraction, [0, 1])."""

    gas_saturation: CellArray
    """
    Shape (n_cells,) - free gas-phase saturation (fraction, [0, 1]).

    Includes only free (non-dissolved, non-vaporized) gas.
    """

    solution_gor: CellArray
    """
    Shape (n_cells,) - solution gas-to-oil ratio (Rs).

    Units: SCF/STB (FIELD), sm³/sm³ (METRIC / SI), scc/scc (LAB).

    Gas dissolved in oil per unit stock-tank oil volume at current pressure.

    *Primary variable in saturated cells* (Sg > 0): updated by the solver.
    *In undersaturated cells* (Sg = 0): fixed at the bubble-point value
    corresponding to `oil_bubble_point_pressure`; not independently solved.
    """

    oil_bubble_point_pressure: CellArray
    """
    Shape (n_cells,) - bubble-point pressure of the oil phase (Pbub).

    Units: psi (FIELD), bar (METRIC), atm (LAB), Pa (SI).

    *In saturated cells* (Sg > 0): computed from Rs via the PVT table - not
    a stored primary variable; could be derived from `solution_gor`.

    *In undersaturated cells* (Sg = 0): this IS a primary variable, tracking
    the evolving bubble-point as the reservoir depletes while remaining single-
    phase. Must be stored and checkpointed in this regime.

    The two-regime handling is the same saturated/undersaturated switching
    used by a bubble-point/dew-point switching scheme.
    """

    vaporized_oil_gas_ratio: CellArray
    """
    Shape (n_cells,) - vaporized oil ratio (Rv).

    Units: STB/SCF (FIELD), sm³/sm³ (METRIC / SI), scc/scc (LAB).

    Stock-tank oil vaporized in gas per unit standard gas volume.

    Non-zero only for volatile-oil and gas-condensate reservoirs.
    Set to all-zeros for standard dry-gas black-oil.
    """

    gas_dew_point_pressure: CellArray
    """
    Shape (n_cells,) - dew-point pressure of the gas phase (Pdew).

    Units: same as `oil_bubble_point_pressure`.

    Analogous to `oil_bubble_point_pressure` but for the gas phase in
    volatile-oil / gas-condensate models:

    *In two-phase cells* (So > 0): derived from Rv via the PVT table.
    *In single-phase gas cells* (So = 0): primary variable, tracking the
    evolving dew-point as the condensate reservoir depletes.

    Set to all-zeros for standard black-oil.
    """

    gas_solubility_in_water: CellArray
    """
    Shape (n_cells,) - gas solubility in water (Rsw).

    Units: same as `solution_gor`.

    Non-negligible for CO₂ or sour-gas injection scenarios; zero for
    standard black-oil with no dissolved gas in the water phase.
    """

    water_bubble_point_pressure: CellArray
    """
    Shape (n_cells,) - bubble-point pressure of the water phase with respect
    to dissolved gas (Pbub,w).

    Units: same as `oil_bubble_point_pressure`.

    Tracks the pressure at which dissolved gas (Rsw) begins to exsolve from
    water. Relevant for CO₂ or sour-gas reservoirs. In the undersaturated
    water regime (no free gas exsolving from water), this is a primary
    variable analogous to `oil_bubble_point_pressure`.

    Set to all-zeros for standard black-oil with Rsw = 0.
    """

    oil_mass: CellArray
    """
    Shape (n_cells,) - oil-component mass in each cell.

    Units: lbm (FIELD), kg (METRIC / SI), g (LAB).

    Conserved quantity in the oil-component material balance.
    Tracks only the liquid oil phase; vaporized oil in gas is accumulated
    separately in `vaporized_oil_mass_in_gas`.
    """

    water_mass: CellArray
    """
    Shape (n_cells,) - water-component mass in each cell.

    Units: same as `oil_mass`.
    """

    free_gas_mass: CellArray
    """
    Shape (n_cells,) - free gas-component mass in each cell.

    Units: same as `oil_mass`.

    The total gas material balance is:
    free_gas_mass + dissolved_gas_mass_in_oil + dissolved_gas_mass_in_water.
    """

    dissolved_gas_mass_in_oil: CellArray
    """
    Shape (n_cells,) - gas dissolved in the oil phase.

    Units: same as `oil_mass`.

    Equal to Rs x oil_mass x (ρg_STC / ρo_STC) at standard conditions.
    Tracked separately so the gas material balance can be assembled without
    recomputing Rs at every cell.
    """

    dissolved_gas_mass_in_water: CellArray
    """
    Shape (n_cells,) - gas dissolved in the water phase.

    Units: same as `oil_mass`.

    Non-negligible for CO₂ injection or sour-gas reservoirs (Rsw > 0).
    Zero for standard black-oil.
    """

    vaporized_oil_mass_in_gas: CellArray
    """
    Shape (n_cells,) - oil (condensate) vaporized in the gas phase.

    Units: same as `oil_mass`.

    Equal to Rv x free_gas_mass x (ρo_STC / ρg_STC) at standard conditions.
    Part of the *oil-component* material balance, not the gas balance.
    Zero for standard dry-gas black-oil; required for volatile-oil and
    gas-condensate simulations.
    """

    vaporized_water_gas_ratio: CellArray
    """
    Shape (n_cells,) - vaporized water ratio (Rvw).

    Units: same as `vaporized_oil_gas_ratio`.

    Stock-tank water vaporized in gas per unit standard gas volume. Zero for a model whose gas
    carries no water.
    """

    vaporized_water_mass_in_gas: CellArray
    """
    Shape (n_cells,) - water vaporized in the gas phase.

    Units: same as `oil_mass`.

    Equal to Rvw x free_gas_mass x (ρw_STC / ρg_STC) at standard conditions. Part of the
    *water-component* material balance, with `water_mass`. Zero for a model whose gas carries no
    water.
    """

    solvent_concentration: CellArray = attrs.field(
        factory=lambda: np.zeros(0, dtype=COMPUTE_DTYPE)
    )
    """
    Shape (n_cells,) - solvent volume fraction in the oil-phase mixture
    (dimensionless, [0, 1]).

    0 = pure oil; 1 = pure solvent. Populated only for Todd-Longstaff or
    similar EOR miscibility models. Defaults to an empty array for standard
    black-oil (zero memory cost).
    """

    hysteresis: Hysteresis | None = None
    """
    Optional `Hysteresis` for Killough scanning curves.
    `None` (default) for simulations without hysteresis.
    """

    unit_system: UnitSystem = UnitSystem.FIELD
    """
    Unit system in which all dimensional quantities are expressed.

    Use `convert(target)` to produce a rescaled copy.
    """

    @property
    def total_gas_mass(self) -> CellArray:
        """
        Returns shape (n_cells,) - total gas-component mass per cell.

        m_g,total = free_gas_mass + dissolved_gas_mass_in_oil
                    + dissolved_gas_mass_in_water

        This is the conserved quantity in the gas-component material balance.
        Note that `vaporized_oil_mass_in_gas` belongs to the *oil* component
        balance, not the gas balance.
        """
        return typing.cast(
            CellArray,
            self.free_gas_mass + self.dissolved_gas_mass_in_oil + self.dissolved_gas_mass_in_water,
        )

    @property
    def total_oil_mass(self) -> CellArray:
        """
        Returns shape (n_cells,) - total oil-component mass per cell.

        m_o,total = oil_mass + vaporized_oil_mass_in_gas

        This is the conserved quantity in the oil-component material balance
        for volatile-oil / gas-condensate models.
        """
        return typing.cast(CellArray, self.oil_mass + self.vaporized_oil_mass_in_gas)

    @property
    def total_water_mass(self) -> CellArray:
        """
        Returns shape (n_cells,) - total water-component mass per cell.

        m_w,total = water_mass + vaporized_water_mass_in_gas

        This is the conserved quantity in the water-component material balance.
        """
        return typing.cast(CellArray, self.water_mass + self.vaporized_water_mass_in_gas)

    def evolve(self, **kwargs: typing.Any) -> Self:
        """
        Returns a new `ReservoirState` with selected fields replaced.

        All fields not present in *kwargs* are carried forward unchanged.
        Preferred solver pattern:

        ```python
        new_state = state.evolve(
            pressure=new_pressure,
            oil_saturation=new_oil_saturation,
            water_saturation=new_water_saturation,
            gas_saturation=new_gas_Saturation,
            oil_mass=new_oil_mass,
            free_gas_mass=new_gas_mass,
        )
        ```

        :param kwargs: Field names and their replacement values.
        :returns: New immutable `ReservoirState`.
        :raises TypeError: If an unknown field name is passed.
        """
        return attrs.evolve(self, **kwargs)

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the state's values: finite, with positive pressure and temperature, phase
        saturations that lie in [0, 1] and add up to 1 in every cell, and no negative gas ratio,
        saturation pressure or mass.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        n_cells = self.pressure.shape[0]
        arrays = {
            "pressure": self.pressure,
            "temperature": self.temperature,
            "oil_saturation": self.oil_saturation,
            "water_saturation": self.water_saturation,
            "gas_saturation": self.gas_saturation,
            "solution_gor": self.solution_gor,
            "oil_bubble_point_pressure": self.oil_bubble_point_pressure,
            "vaporized_oil_gas_ratio": self.vaporized_oil_gas_ratio,
            "gas_dew_point_pressure": self.gas_dew_point_pressure,
            "gas_solubility_in_water": self.gas_solubility_in_water,
            "water_bubble_point_pressure": self.water_bubble_point_pressure,
            "oil_mass": self.oil_mass,
            "water_mass": self.water_mass,
            "free_gas_mass": self.free_gas_mass,
            "dissolved_gas_mass_in_oil": self.dissolved_gas_mass_in_oil,
            "dissolved_gas_mass_in_water": self.dissolved_gas_mass_in_water,
            "vaporized_oil_mass_in_gas": self.vaporized_oil_mass_in_gas,
            "vaporized_water_gas_ratio": self.vaporized_water_gas_ratio,
            "vaporized_water_mass_in_gas": self.vaporized_water_mass_in_gas,
        }
        usable = True
        for name, values in arrays.items():
            if values.shape != (n_cells,):
                report.error(
                    source=self,
                    message=f"`{name}` has shape {values.shape}; expected ({n_cells},).",
                )
                usable = False
            elif not np.isfinite(values).all():
                report.error(source=self, message=f"`{name}` contains NaN or infinite values.")
                usable = False

        if not usable:
            return

        report.require(
            condition=(self.pressure > 0.0).all(),
            source=self,
            message="`pressure` must be positive.",
        )
        report.require(
            condition=(self.temperature > 0.0).all(),
            source=self,
            message="`temperature` must be positive.",
        )
        non_negative = {
            name: values
            for name, values in arrays.items()
            if name
            not in (
                "pressure",
                "temperature",
                "oil_saturation",
                "water_saturation",
                "gas_saturation",
            )
        }
        for name, values in non_negative.items():
            report.require(
                condition=(values >= 0.0).all(),
                source=self,
                message=f"`{name}` must not be negative.",
            )
        saturations = (self.oil_saturation, self.water_saturation, self.gas_saturation)
        for name, values in zip(("oil", "water", "gas"), saturations, strict=True):
            report.require(
                condition=((values >= -1e-9) & (values <= 1.0 + 1e-9)).all(),
                source=self,
                message=f"`{name}_saturation` must lie in [0, 1] in every cell.",
            )
        total_error = np.abs(sum(saturations) - 1.0)
        if (total_error > 1e-3).any():
            report.error(
                source=self,
                message=f"Saturations do not add up to 1 in {int((total_error > 1e-3).sum())} cell(s) "
                f"(worst off by {float(total_error.max()):.2e}).",
            )
        elif (total_error > 1e-6).any():
            report.warn(
                source=self,
                message=f"Saturations are off from 1 by up to {float(total_error.max()):.2e} in some cells.",
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `ReservoirState` with all dimensional quantities rescaled
        to *target*.

        Dimensionless fields (saturations, `solvent_concentration`) are
        copied unchanged. Rs and Rsw are scaled by the gas-oil ratio factor and Rv by the oil-gas ratio factor.
        Pressures use the pressure factor. Masses use the combined density x length³ factor.

        :param target: Desired `UnitSystem`.
        :param table: Optional custom conversion table; `None` uses the default.
        :returns: New `ReservoirState` in *target* units.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        mass_factor = factors["mass"]
        pressure_factor = factors["pressure"]
        gor_factor = factors["gas_oil_ratio"]
        ogr_factor = factors["oil_gas_ratio"]
        return attrs.evolve(
            self,
            pressure=scale(self.pressure, pressure_factor),
            temperature=scale_and_offset(
                self.temperature,
                factor=factors["temperature"],
                offset=factors["temperature_offset"],
            ),
            oil_saturation=self.oil_saturation,
            water_saturation=self.water_saturation,
            gas_saturation=self.gas_saturation,
            solution_gor=scale(self.solution_gor, gor_factor),
            oil_bubble_point_pressure=scale(self.oil_bubble_point_pressure, pressure_factor),
            vaporized_oil_gas_ratio=scale(self.vaporized_oil_gas_ratio, ogr_factor),
            gas_dew_point_pressure=scale(self.gas_dew_point_pressure, pressure_factor),
            gas_solubility_in_water=scale(self.gas_solubility_in_water, gor_factor),
            water_bubble_point_pressure=scale(self.water_bubble_point_pressure, pressure_factor),
            oil_mass=scale(self.oil_mass, mass_factor),
            water_mass=scale(self.water_mass, mass_factor),
            free_gas_mass=scale(self.free_gas_mass, mass_factor),
            dissolved_gas_mass_in_oil=scale(self.dissolved_gas_mass_in_oil, mass_factor),
            dissolved_gas_mass_in_water=scale(self.dissolved_gas_mass_in_water, mass_factor),
            vaporized_oil_mass_in_gas=scale(self.vaporized_oil_mass_in_gas, mass_factor),
            solvent_concentration=self.solvent_concentration,
            vaporized_water_gas_ratio=scale(self.vaporized_water_gas_ratio, ogr_factor),
            vaporized_water_mass_in_gas=scale(self.vaporized_water_mass_in_gas, mass_factor),
            hysteresis=self.hysteresis,
            unit_system=target,
        )

    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: None = None,
        fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
        time: Number | None = ...,
        cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
        grid: Grid | None = ...,
        active_only: Boolean = ...,
        centroids: Boolean = ...,
        unit_system: UnitSystem | None = ...,
        dtype: npt.DTypeLike = ...,
    ) -> AnyDataFrame: ...
    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: typing.Literal["pandas"],
        fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
        time: Number | None = ...,
        cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
        grid: Grid | None = ...,
        active_only: Boolean = ...,
        centroids: Boolean = ...,
        unit_system: UnitSystem | None = ...,
        dtype: npt.DTypeLike = ...,
    ) -> "pd.DataFrame": ...
    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: typing.Literal["polars"],
        fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
        time: Number | None = ...,
        cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
        grid: Grid | None = ...,
        active_only: Boolean = ...,
        centroids: Boolean = ...,
        unit_system: UnitSystem | None = ...,
        dtype: npt.DTypeLike = ...,
    ) -> "pl.DataFrame": ...
    @typing.overload
    def as_dataframe(
        self,
        *,
        backend: Backend,
        fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
        time: Number | None = ...,
        cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
        grid: Grid | None = ...,
        active_only: Boolean = ...,
        centroids: Boolean = ...,
        unit_system: UnitSystem | None = ...,
        dtype: npt.DTypeLike = ...,
    ) -> AnyDataFrame: ...
    def as_dataframe(
        self,
        *,
        backend: Backend | None = None,
        fields: typing.Sequence[str] | typing.Literal["all"] | None = None,
        time: Number | None = None,
        cells: typing.Sequence[Integer] | npt.NDArray | None = None,
        grid: Grid | None = None,
        active_only: Boolean = False,
        centroids: Boolean = False,
        unit_system: UnitSystem | None = None,
        dtype: npt.DTypeLike = None,
    ) -> AnyDataFrame:
        """
        Turns this state into a pandas or polars data frame with one row for each cell.

        To stack the states of a run into one data frame, pass them to the module-level
        `as_dataframe`.

        :param backend: `"pandas"` or `"polars"`. The library must be installed.
        :param fields: Fields to include, or `"all"`. Defaults to pressure, temperature, the
            saturations, solution gas-oil ratio and bubble point pressure. May include the
            hysteresis arrays when this state tracks hysteresis.
        :param time: Elapsed time of this state, which adds a `time` column.
        :param cells: Cells to include, as flat indices or a boolean mask. Every cell if not given.
        :param grid: The grid this state was computed on. Adds `i`, `j` and `k` when it is
            structured, and is needed by `active_only` and `centroids`.
        :param active_only: Leave out the cells the grid marks inactive.
        :param centroids: Add the cell centroid coordinates as `x`, `y` and `z`.
        :param unit_system: Unit system to report in. This state's own if not given.
        :param dtype: Floating point dtype of the field columns. Each keeps its own if not given.
        :returns: A `pandas.DataFrame` or `polars.DataFrame`.
        """
        return as_dataframe(
            self,
            backend=backend,
            fields=fields,
            times=time,
            cells=cells,
            grid=grid,
            active_only=active_only,
            centroids=centroids,
            unit_system=unit_system,
            dtype=dtype,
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


STORED_DATAFRAME_FIELDS: tuple[str, ...] = (
    "pressure",
    "temperature",
    "oil_saturation",
    "water_saturation",
    "gas_saturation",
    "solution_gor",
    "oil_bubble_point_pressure",
    "vaporized_oil_gas_ratio",
    "gas_dew_point_pressure",
    "gas_solubility_in_water",
    "water_bubble_point_pressure",
    "oil_mass",
    "water_mass",
    "free_gas_mass",
    "dissolved_gas_mass_in_oil",
    "dissolved_gas_mass_in_water",
    "vaporized_oil_mass_in_gas",
    "vaporized_water_gas_ratio",
    "vaporized_water_mass_in_gas",
    "solvent_concentration",
)
"""Every per-cell array a `ReservoirState` stores, which `as_dataframe` can report."""

DERIVED_DATAFRAME_FIELDS: tuple[str, ...] = (
    "total_gas_mass",
    "total_oil_mass",
    "total_water_mass",
)
"""Per-cell quantities a `ReservoirState` works out from the stored arrays, which `as_dataframe` can also report."""

HYSTERESIS_DATAFRAME_FIELDS: tuple[str, ...] = (
    "max_water_saturation",
    "max_gas_saturation",
    "min_water_saturation",
    "min_gas_saturation",
    "water_imbibition_flag",
    "gas_imbibition_flag",
    "water_reversal_saturation",
    "gas_reversal_saturation",
)
"""The per-cell arrays of a state's `Hysteresis`, which `as_dataframe` can also report when the states track hysteresis."""

DEFAULT_DATAFRAME_FIELDS: tuple[str, ...] = (
    "pressure",
    "temperature",
    "oil_saturation",
    "water_saturation",
    "gas_saturation",
    "solution_gor",
    "oil_bubble_point_pressure",
)
"""The fields `as_dataframe` reports when none are chosen."""


def get_dataframe_field(state: ReservoirState, name: str) -> typing.Any:
    """
    Reads a field's per-cell array from a reservoir state for reporting.

    :param state: A reservoir state.
    :param name: A name from `STORED_DATAFRAME_FIELDS`, `DERIVED_DATAFRAME_FIELDS` or
        `HYSTERESIS_DATAFRAME_FIELDS`.
    :returns: The field's per-cell array, or `None` for a hysteresis field of a state that does
        not track hysteresis.
    """
    if name in HYSTERESIS_DATAFRAME_FIELDS:
        return None if state.hysteresis is None else getattr(state.hysteresis, name)
    return getattr(state, name)


@typing.overload
def as_dataframe(
    states: ReservoirState | typing.Iterable[ReservoirState],
    *,
    backend: None = None,
    fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
    times: Number | typing.Sequence[Number] | None = ...,
    cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
    active_only: Boolean = ...,
    grid: Grid | None = ...,
    centroids: Boolean = ...,
    unit_system: UnitSystem | None = ...,
    dtype: npt.DTypeLike = ...,
) -> AnyDataFrame: ...
@typing.overload
def as_dataframe(
    states: ReservoirState | typing.Iterable[ReservoirState],
    *,
    backend: typing.Literal["pandas"],
    fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
    times: Number | typing.Sequence[Number] | None = ...,
    cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
    grid: Grid | None = ...,
    active_only: Boolean = ...,
    centroids: Boolean = ...,
    unit_system: UnitSystem | None = ...,
    dtype: npt.DTypeLike = ...,
) -> "pd.DataFrame": ...
@typing.overload
def as_dataframe(
    states: ReservoirState | typing.Iterable[ReservoirState],
    *,
    backend: typing.Literal["polars"],
    fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
    times: Number | typing.Sequence[Number] | None = ...,
    cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
    grid: Grid | None = ...,
    active_only: Boolean = ...,
    centroids: Boolean = ...,
    unit_system: UnitSystem | None = ...,
    dtype: npt.DTypeLike = ...,
) -> "pl.DataFrame": ...
@typing.overload
def as_dataframe(
    states: ReservoirState | typing.Iterable[ReservoirState],
    *,
    backend: Backend,
    fields: typing.Sequence[str] | typing.Literal["all"] | None = ...,
    times: Number | typing.Sequence[Number] | None = ...,
    cells: typing.Sequence[Integer] | npt.NDArray | None = ...,
    grid: Grid | None = ...,
    active_only: Boolean = ...,
    centroids: Boolean = ...,
    unit_system: UnitSystem | None = ...,
    dtype: npt.DTypeLike = ...,
) -> AnyDataFrame: ...
def as_dataframe(
    states: ReservoirState | typing.Iterable[ReservoirState],
    *,
    backend: Backend | None = None,
    fields: typing.Sequence[str] | typing.Literal["all"] | None = None,
    times: Number | typing.Sequence[Number] | None = None,
    cells: typing.Sequence[Integer] | npt.NDArray | None = None,
    grid: Grid | None = None,
    active_only: Boolean = False,
    centroids: Boolean = False,
    unit_system: UnitSystem | None = None,
    dtype: npt.DTypeLike = None,
) -> AnyDataFrame:
    """
    Turns one reservoir state, or a sequence of them, into a pandas or polars data frame with
    one row for each cell of each state.

    The columns are, in order: `time` if `times` is given, or `snapshot` (0, 1, 2, ...) when
    several states are given without times, then `cell_index`, then `i`, `j` and `k` and
    optionally `x`, `y` and `z` when a `grid` is given, then one column for each field. Rows of
    one state are together, and states follow in the order given.

    The result has as many rows as cells times states, so choose `fields` and `cells` to suit
    the size of the grid when reporting many states.

    :param states: A reservoir state, or states in time order, for example the reservoir of each
        state of a run.
    :param backend: `"pandas"` or `"polars"`. The library must be installed.
    :param fields: Fields to include. They are named like the attributes of `ReservoirState`,
        and may also be `total_gas_mass`, `total_oil_mass` and `total_water_mass`, or any of the hysteresis arrays
        (`max_water_saturation`, `max_gas_saturation`, `min_water_saturation`, `min_gas_saturation`, `water_imbibition_flag`,
        `gas_imbibition_flag`, `water_reversal_saturation`, `gas_reversal_saturation`), which
        need states that track hysteresis. The two imbibition flags are boolean columns.
        `"all"` includes every stored field and hysteresis array that has values, so a state
        without a solvent concentration or hysteresis has no such columns. Defaults to
        pressure, temperature, the three saturations, solution gas-oil ratio and bubble point
        pressure.
    :param times: The elapsed time of each state, in the order given, which adds a `time`
        column. A single number is enough for a single state.
    :param cells: Cells to include, as flat cell indices or a boolean mask with one entry for
        each cell. Every cell if not given.
    :param grid: The grid the states were computed on. Adds each cell's `i`, `j` and `k`
        indices when the grid is structured, and is needed by `active_only` and `centroids`.
    :param active_only: Leave out the cells the grid marks inactive.
    :param centroids: Add the cell centroid coordinates as `x`, `y` and `z`.
    :param unit_system: Unit system to report in. Every state is converted to it. If not given,
        the states must all share one unit system, which is used as it is.
    :param dtype: Floating point dtype of the field columns. Each field keeps the dtype it has
        if not given.
    :returns: A `pandas.DataFrame` or `polars.DataFrame`.
    :raises ValidationError: If a field is unknown or has no values, `dtype` is not a floating
        point type, the states differ in cell count or unit system, `times` does not match the states, or `cells`, `grid`,
        `active_only` or `centroids` are inconsistent with the states.
    :raises ImportError: If the library behind `backend` is not installed.
    """
    backend_name = resolve_backend_name(backend)
    resolve_backend(backend_name)
    is_single = isinstance(states, ReservoirState)
    snapshots = [states] if isinstance(states, ReservoirState) else list(states)
    for position, snapshot in enumerate(snapshots):
        if not isinstance(snapshot, ReservoirState):
            raise ValidationError(
                f"`states` must hold `ReservoirState`s; item {position} is a "
                f"{type(snapshot).__name__}."
            )

    if dtype is not None and not np.issubdtype(np.dtype(dtype), np.floating):
        raise ValidationError(f"`dtype` must be a floating point dtype; got {np.dtype(dtype)}.")

    time_values = resolve_times(times, count=len(snapshots))

    if unit_system is None:
        systems = {snapshot.unit_system for snapshot in snapshots}
        if len(systems) > 1:
            raise ValidationError(
                "The states use different unit systems, "
                f"{sorted(system.value for system in systems)}. Pass `unit_system` to report "
                "them all in one."
            )
    else:
        snapshots = [snapshot.convert(unit_system) for snapshot in snapshots]

    known = (*STORED_DATAFRAME_FIELDS, *DERIVED_DATAFRAME_FIELDS, *HYSTERESIS_DATAFRAME_FIELDS)
    if fields is None:
        chosen = list(DEFAULT_DATAFRAME_FIELDS)
    elif isinstance(fields, str):
        if fields != "all":
            raise ValidationError(
                f"`fields` must be 'all' or a sequence of names; got {fields!r}."
            )
        chosen = [
            name
            for name in (*STORED_DATAFRAME_FIELDS, *HYSTERESIS_DATAFRAME_FIELDS)
            if all(
                (values := get_dataframe_field(snapshot, name)) is not None and values.size
                for snapshot in snapshots
            )
        ]
        if not snapshots:
            chosen = [name for name in STORED_DATAFRAME_FIELDS if name != "solvent_concentration"]
    else:
        chosen = list(fields)
        unknown = [name for name in chosen if name not in known]
        if unknown:
            raise ValidationError(
                f"Unknown reservoir fields {unknown}. Known fields: {list(known)}."
            )
        repeated = sorted({name for name in chosen if chosen.count(name) > 1})
        if repeated:
            raise ValidationError(f"`fields` repeats {repeated}.")

    label_name = "time" if time_values is not None else "snapshot"
    if not snapshots:
        columns = [
            Column(
                name=label_name, values=np.empty(0), kind="float" if times is not None else "int"
            ),
            Column(name="cell_index", values=np.empty(0, dtype=np.int64), kind="int"),
            *get_grid_columns(
                grid=grid, cell_indices=np.empty(0, dtype=np.int64), centroids=centroids
            ),
            *(Column(name=name, values=np.empty(0)) for name in chosen),
        ]
        return build_dataframe(columns, backend=backend_name)

    n_cells = snapshots[0].pressure.shape[0]
    for position, snapshot in enumerate(snapshots):
        for name in chosen:
            values = get_dataframe_field(snapshot, name)
            if values is None or values.shape != (n_cells,):
                if values is None:
                    reason = "is not available because the state does not track hysteresis"
                elif values.size == 0:
                    reason = "has no values"
                else:
                    reason = f"has shape {values.shape}, not ({n_cells},)"
                raise ValidationError(
                    f"Reservoir field {name!r} {reason}"
                    + (f" in state {position}." if not is_single else ".")
                )

    selected = select_cells(n_cells=n_cells, cells=cells, grid=grid, active_only=active_only)
    count = len(snapshots)
    n_selected = selected.shape[0]

    columns = []
    label = get_label_column(
        times=time_values, row_counts=[n_selected] * count, is_single=is_single
    )
    if label is not None:
        columns.append(label)

    columns.append(Column(name="cell_index", values=np.tile(selected, count), kind="int"))
    for column in get_grid_columns(grid=grid, cell_indices=selected, centroids=centroids):
        columns.append(attrs.evolve(column, values=np.tile(column.values, count)))

    for name in chosen:
        values = np.concatenate([
            get_dataframe_field(snapshot, name)[selected] for snapshot in snapshots
        ])
        if values.dtype == np.bool_:
            columns.append(Column(name=name, values=values, kind="bool"))
        else:
            columns.append(
                Column(
                    name=name, values=values if dtype is None else values.astype(dtype, copy=False)
                )
            )
    return build_dataframe(columns, backend=backend_name)
