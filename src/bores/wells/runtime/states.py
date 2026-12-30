"""The states of the wells of a run, read from the compiled arrays and the workspace they resolved."""

import math
import typing
import warnings

import numba
import numpy as np

from bores.types import BooleanArray, FloatArray, Integer, OneDimension, PhaseValues, TwoDimensions
from bores.utils import none_if_nan
from bores.wells.base import Perforation, Wells
from bores.wells.controls import Limit, WellControl
from bores.wells.runtime.compile import UNSET_INT, CompiledWellControls, CompiledWellSystem
from bores.wells.runtime.decompile import (
    decompile_limit,
    decompile_perforation,
    decompile_well_control,
    has_decompilable_control,
)
from bores.wells.runtime.workspace import WellsWorkspace
from bores.wells.state import PerforationState, WellState, WellStates

__all__ = ["WellStatesBuilder", "load_wells_states", "mark_changed_rows"]

CONTROL_COLUMNS = 12
"""Columns of the control stamp: what `decompile_well_control` reads of a well's row."""

LIMIT_COLUMNS = 6
"""Columns of the limit stamp: what `decompile_limit` reads of a limit row."""

CONNECTION_COLUMNS = 6
"""Columns of the connection stamp: what `decompile_perforation` reads of a connection row."""

SHUT_WELL_TAG = 0
"""The value `CompiledWellSystem.open_statuses` holds for a shut well."""

UNBUILT: typing.Any = object()
"""Marks a cached description that has to be built, as opposed to one that could not be."""


@numba.njit(cache=True, error_model="numpy")
def mark_changed_rows(
    *,
    current: FloatArray[TwoDimensions],
    kept: FloatArray[TwoDimensions],
    out_changed: BooleanArray[OneDimension],
) -> Integer:
    """
    Flags the rows of `current` that differ from `kept`, and copies those rows over `kept`. Two
    `NaN` values count as equal, so an unset target is not a change.

    :param current: Shape `(n_rows, n_columns)`.
    :param kept: Shape `(n_rows, n_columns)`. What the rows were when last compared.
    :param out_changed: Shape `(n_rows,)`, written.
    :returns: How many rows changed.
    """
    changed = 0
    for row in range(current.shape[0]):
        differs = False
        for column in range(current.shape[1]):
            new = current[row, column]
            old = kept[row, column]
            if new != old and not (math.isnan(new) and math.isnan(old)):
                differs = True
                kept[row, column] = new
        out_changed[row] = differs
        if differs:
            changed += 1
    return changed


class WellStatesBuilder:
    """
    Builds the `WellStates` of one run from the compiled wells and the workspace they resolve into.

    Made once. What a well reports each state, its rates, pressures and connection rates, is
    read again every time. What it only reports and rarely changes, its control, its limits and the
    description of each connection, is rebuilt only for the rows of the compiled arrays that differ
    from what the last state was built from, and the frozen objects are shared between states.
    A row is compared by its content, so every writer of the arrays (a schedule action, a group
    allocation, a history target, an economic limit) is seen without telling the builder.
    """

    def __init__(
        self, *, wells: Wells, compiled_system: CompiledWellSystem, workspace: WellsWorkspace
    ) -> None:
        """
        :param wells: The rich `Wells` the system was compiled from, which supplies each
            `PerforationState.perforation`.
        :param compiled_system: The system `workspace` is resolved against.
        :param workspace: The workspace the wells resolve into.
        """
        controls = compiled_system.controls
        perforations = compiled_system.perforations
        n_wells = len(compiled_system.names)
        n_limits = int(controls.limits.kinds.shape[0])
        n_connections = int(perforations.well_indices.shape[0])
        self.wells = wells
        self.compiled_system = compiled_system
        self.workspace = workspace
        self.control_now = np.empty((n_wells, CONTROL_COLUMNS), dtype=np.float64)
        self.control_kept = np.full((n_wells, CONTROL_COLUMNS), np.nan, dtype=np.float64)
        self.control_changed = np.zeros(n_wells, dtype=np.bool_)
        self.limit_now = np.empty((n_limits, LIMIT_COLUMNS), dtype=np.float64)
        self.limit_kept = np.full((n_limits, LIMIT_COLUMNS), np.nan, dtype=np.float64)
        self.limit_changed = np.zeros(n_limits, dtype=np.bool_)
        self.connection_now = np.empty((n_connections, CONNECTION_COLUMNS), dtype=np.float64)
        self.connection_kept = np.full(
            (n_connections, CONNECTION_COLUMNS), np.nan, dtype=np.float64
        )
        self.connection_changed = np.zeros(n_connections, dtype=np.bool_)
        self.controls: list[WellControl | None] = [UNBUILT] * n_wells
        self.limits: list[Limit | None] = [UNBUILT] * n_limits
        self.connections: list[Perforation | None] = [UNBUILT] * n_connections
        self.started = False

    def fill_stamps(self) -> CompiledWellControls:
        """
        Writes what the rich objects are built from into the stamp arrays.

        :returns: The controls the stamps describe: the compiled ones, with the mode and target a
            group allocated to its members this pass in place of their own.
        """
        controls = self.compiled_system.controls
        workspace = self.workspace
        allocated = workspace.group_control_modes != UNSET_INT
        if allocated.any():
            control_modes = controls.control_modes.copy()
            target_rates = controls.target_rates.copy()
            control_modes[allocated] = workspace.group_control_modes[allocated]
            target_rates[allocated] = workspace.group_target_rates[allocated]
            controls = controls._replace(control_modes=control_modes, target_rates=target_rates)

        now = self.control_now
        now[:, 0] = controls.control_modes
        now[:, 1] = controls.target_rates
        now[:, 2] = controls.target_bhps
        now[:, 3] = controls.target_thps
        now[:, 4] = controls.efficiency_factors
        now[:, 5] = controls.guide_rates
        now[:, 6] = controls.artificial_lift_quantities
        now[:, 7:10] = controls.observed_rates
        now[:, 10] = controls.vfp_table_numbers
        now[:, 11] = controls.injected_phases

        limits = controls.limits
        now = self.limit_now
        now[:, 0] = limits.kinds
        now[:, 1] = limits.quantities
        now[:, 2] = limits.min_values
        now[:, 3] = limits.max_values
        now[:, 4] = limits.workover_actions
        now[:, 5] = limits.end_run_flags

        perforations = self.compiled_system.perforations
        now = self.connection_now
        now[:, 0] = perforations.completion_statuses
        now[:, 1] = perforations.schedule_statuses
        now[:, 2] = perforations.skins
        now[:, 3] = perforations.wellbore_radii
        now[:, 4] = perforations.saturation_regions
        now[:, 5] = perforations.well_indices
        return controls

    def mark_changes(self) -> None:
        """
        Compares the stamps with the ones the last state was built from, and drops the cached
        objects of every row that differs.
        """
        mark_changed_rows(
            current=self.control_now, kept=self.control_kept, out_changed=self.control_changed
        )
        mark_changed_rows(
            current=self.limit_now, kept=self.limit_kept, out_changed=self.limit_changed
        )
        mark_changed_rows(
            current=self.connection_now,
            kept=self.connection_kept,
            out_changed=self.connection_changed,
        )
        for well_row in np.flatnonzero(self.control_changed).tolist():
            self.controls[well_row] = UNBUILT
        for row in np.flatnonzero(self.connection_changed).tolist():
            self.connections[row] = UNBUILT

        limit_rows = np.flatnonzero(self.limit_changed)
        if limit_rows.shape[0]:
            offsets = self.compiled_system.controls.limits.well_offsets
            for row in limit_rows.tolist():
                self.limits[row] = UNBUILT
            # A control holds its well's limits, so it follows them
            for well_row in np.unique(np.searchsorted(offsets, limit_rows, side="right") - 1):
                self.controls[int(well_row)] = UNBUILT

    def invalidate(self) -> None:
        """Drops every cached object, so the next state builds them all."""
        self.controls[:] = [UNBUILT] * len(self.controls)
        self.limits[:] = [UNBUILT] * len(self.limits)
        self.connections[:] = [UNBUILT] * len(self.connections)

    def build(self) -> WellStates:
        """
        Builds the states of the wells as the workspace holds them now.

        A report does not end a run that solves. A control or a limit that its rich class cannot
        describe, such as a schedule edit that left a bottom-hole pressure floor above its ceiling,
        is `None` with a warning that names the well, and a connection that cannot be described is
        left out of the well's `perforation_states` with one. The rates and pressures of the well
        are reported in both cases.

        :returns: One `WellState` per resolved well, keyed by well name. A well still `PENDING`
            is left out. A well resolved as shut, shut by an economic limit, or whose open status
            is `SHUT`, is reported with `is_open=False` and no perforation states, and its
            connections are not described.
        :warns UserWarning: For each well whose control, limit or connection cannot be described.
        """
        try:
            return self.read_states()
        except Exception:
            # What was compared is no longer what was built, so build everything the next time
            self.invalidate()
            raise

    def read_states(self) -> WellStates:
        """
        Reads the states of the wells, as `build` does.

        :returns: The states of the wells.
        """
        controls = self.fill_stamps()
        if self.started:
            self.mark_changes()
        else:
            for stamps, kept in (
                (self.control_now, self.control_kept),
                (self.limit_now, self.limit_kept),
                (self.connection_now, self.connection_kept),
            ):
                np.copyto(kept, stamps)
            self.started = True

        compiled_system = self.compiled_system
        workspace = self.workspace
        perforations = compiled_system.perforations
        unit_system = compiled_system.unit_system
        well_offsets = perforations.well_offsets.tolist()
        bhps = workspace.bhps.tolist()
        oil_rates = workspace.oil_rates.tolist()
        water_rates = workspace.water_rates.tolist()
        gas_rates = workspace.gas_rates.tolist()
        surface_oil_rates = workspace.surface_oil_rates.tolist()
        surface_water_rates = workspace.surface_water_rates.tolist()
        surface_gas_rates = workspace.surface_gas_rates.tolist()
        thps = workspace.thps.tolist()
        active_limit_rows = workspace.active_limit_rows.tolist()
        economic_shutins = workspace.economic_shutins.tolist()
        open_statuses = compiled_system.open_statuses.tolist()

        states: dict[str, WellState] = {}
        for well_row, well_name in enumerate(compiled_system.names):
            bhp = bhps[well_row]
            # A well resolved as shut flowed nothing, which `record_shut_well` writes as zero rates
            # with no flowing pressure. A well never resolved has no rates either.
            is_shut = math.isnan(bhp) and not math.isnan(oil_rates[well_row])
            if math.isnan(bhp) and not is_shut:
                continue  # Not resolved this pass (PENDING, or UNSET control)

            # An economic limit that was judged on the converged step has shut the well by now:
            # its flag is cleared and its open status is `SHUT`. The rates are those the step
            # flowed at, which the totals and the material balance ledger hold too, and the well is
            # reported shut with no connections from this step on; the next solve writes zero rates
            is_open = (
                not is_shut
                and not economic_shutins[well_row]
                and open_statuses[well_row] != SHUT_WELL_TAG
            )
            perforation_states: list[PerforationState] = []
            if is_open:
                start = well_offsets[well_row]
                stop = well_offsets[well_row + 1]
                pressures = workspace.connection_pressures[start:stop].tolist()
                flowing = [
                    offset for offset, pressure in enumerate(pressures) if not math.isnan(pressure)
                ]
                if flowing:
                    ordinals = perforations.perforation_indices[start:stop].tolist()
                    cell_indices = perforations.cell_indices[start:stop].tolist()
                    connection_oil = workspace.connection_oil_rates[start:stop].tolist()
                    connection_water = workspace.connection_water_rates[start:stop].tolist()
                    connection_gas = workspace.connection_gas_rates[start:stop].tolist()
                    for offset in flowing:
                        perforation = self.describe_connection(
                            well_name=well_name,
                            row=start + offset,
                            ordinal=ordinals[offset],
                        )
                        if perforation is None:
                            continue
                        perforation_states.append(
                            PerforationState(
                                perforation=perforation,
                                cell_index=cell_indices[offset],
                                flowing_pressure=pressures[offset],
                                rates=PhaseValues(
                                    oil=connection_oil[offset],
                                    water=connection_water[offset],
                                    gas=connection_gas[offset],
                                ),
                                unit_system=unit_system,
                            )
                        )

            active_limit_row = active_limit_rows[well_row]
            states[well_name] = WellState(
                well_name=well_name,
                is_open=is_open,
                active_control=self.describe_control(
                    well_name=well_name, well_row=well_row, controls=controls
                ),
                bhp=bhp,
                perforation_states=tuple(perforation_states),
                rates=PhaseValues(
                    oil=oil_rates[well_row], water=water_rates[well_row], gas=gas_rates[well_row]
                ),
                surface_rates=PhaseValues(
                    oil=surface_oil_rates[well_row],
                    water=surface_water_rates[well_row],
                    gas=surface_gas_rates[well_row],
                ),
                active_limit=None
                if active_limit_row == UNSET_INT
                else self.describe_limit(
                    well_name=well_name, row=active_limit_row, controls=controls
                ),
                thp=none_if_nan(thps[well_row]),
                unit_system=unit_system,
            )

        return WellStates(states=states, unit_system=unit_system)

    def describe_connection(
        self, *, well_name: str, row: Integer, ordinal: Integer
    ) -> Perforation | None:
        """
        Describes one connection, from the cache if its row has not changed.

        :param well_name: The well the connection belongs to.
        :param row: The connection's compiled row.
        :param ordinal: Which rich perforation of the well the row belongs to.
        :returns: The rich perforation, `None` with a warning if it cannot be described.
        """
        cached = self.connections[row]
        if cached is not UNBUILT:
            return cached
        try:
            cached = decompile_perforation(
                perforation=self.wells[well_name].perforations[ordinal],
                perforations=self.compiled_system.perforations,
                row=row,
            )
        except Exception as error:
            warnings.warn(
                f"A connection of well {well_name!r} cannot be described in its state and is "
                f"left out of it ({error}).",
                stacklevel=3,
            )
            cached = None
        self.connections[row] = cached
        return cached

    def describe_limit(
        self, *, well_name: str, row: Integer, controls: CompiledWellControls
    ) -> Limit | None:
        """
        Describes the limit that binds a well, from the cache if its row has not changed.

        :param well_name: The well.
        :param row: The limit's compiled row.
        :param controls: The controls the limit is read from.
        :returns: The rich limit, `None` with a warning if it cannot be described.
        """
        cached = self.limits[row]
        if cached is not UNBUILT:
            return cached
        try:
            cached = decompile_limit(
                controls=controls, row=row, unit_system=self.compiled_system.unit_system
            )
        except Exception as error:
            warnings.warn(
                f"The limit that binds well {well_name!r} cannot be described in its state and "
                f"is reported as `None` ({error}).",
                stacklevel=3,
            )
            cached = None
        self.limits[row] = cached
        return cached

    def describe_control(
        self, *, well_name: str, well_row: Integer, controls: CompiledWellControls
    ) -> WellControl | None:
        """
        Describes the control of a well, from the cache if it and its limits have not changed.

        :param well_name: The well.
        :param well_row: The well's row.
        :param controls: The controls the control is read from.
        :returns: The rich control, `None` for a well without one or with a warning if it cannot
            be described.
        """
        cached = self.controls[well_row]
        if cached is not UNBUILT:
            return cached
        cached = None
        if has_decompilable_control(controls, well_row):
            try:
                cached = decompile_well_control(
                    controls=controls,
                    well_row=well_row,
                    unit_system=self.compiled_system.unit_system,
                )
            except Exception as error:
                warnings.warn(
                    f"The control of well {well_name!r} cannot be described in its state and is "
                    f"reported as `None` ({error}).",
                    stacklevel=3,
                )
        self.controls[well_row] = cached
        return cached


def load_wells_states(
    *, wells: Wells, compiled_system: CompiledWellSystem, workspace: WellsWorkspace
) -> WellStates:
    """
    Loads `WellStates` from a resolved `WellsWorkspace`, once. A run keeps a `WellStatesBuilder`
    instead, which shares what did not change between its states.

    :param wells: The original rich `Wells` the system was compiled from.
    :param compiled_system: The system `workspace` was resolved against.
    :param workspace: A `WellsWorkspace` from a completed resolve pass.
    :returns: The states, as `WellStatesBuilder.build` gives them.
    :warns UserWarning: For each well whose control, limit or connection cannot be described.
    """
    return WellStatesBuilder(
        wells=wells, compiled_system=compiled_system, workspace=workspace
    ).build()
