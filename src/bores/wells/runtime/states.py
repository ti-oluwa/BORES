"""The states of the wells of a run, read from the compiled arrays and the workspace they resolved."""

import math
import warnings

from bores.types import PhaseValues
from bores.utils import none_if_nan
from bores.wells.base import Wells
from bores.wells.runtime.compile import UNSET_INT, CompiledWellSystem
from bores.wells.runtime.decompile import (
    decompile_limit,
    decompile_perforation,
    decompile_well_control,
    has_decompilable_control,
)
from bores.wells.runtime.workspace import WellsWorkspace
from bores.wells.state import PerforationState, WellState, WellStates

__all__ = ["load_wells_states"]


def load_wells_states(
    *, wells: Wells, compiled_system: CompiledWellSystem, workspace: WellsWorkspace
) -> WellStates:
    """
    Loads `WellStates` from a resolved `WellsWorkspace`.

    Only covers the wells resolved this pass. A well whose `WellStatus` is still `PENDING` (its
    bottom-hole pressure is left `NaN`) is skipped rather than reported with meaningless values. A
    group-controlled well is reported with the control its group allocated it this pass. A well
    that was resolved as shut, because it is shut, has no open connection in effect or is held shut
    by an economic limit, is reported with `is_open=False`, no perforation states and a `NaN`
    bottom-hole pressure, and its connections are not rebuilt.

    A report does not end a run that solves. A control or a limit that its rich class cannot
    describe, such as a schedule edit that left a bottom-hole pressure floor above its ceiling, is
    reported as `None` with a warning that names the well. A connection that its rich class cannot
    describe is left out of the well's `perforation_states` with a warning. The rates and
    pressures of the well are reported in both cases.

    :param wells: The original rich `Wells` the system was compiled from, which supplies each
        `PerforationState.perforation`.
    :param compiled_system: The system `workspace` was resolved against.
    :param workspace: A `WellsWorkspace` from a completed resolve pass.
    :returns: One `WellState` per resolved well, keyed by well name.
    :warns UserWarning: For each well whose control, limit or connection cannot be described.
    """
    controls = compiled_system.controls
    allocated = workspace.group_control_modes != UNSET_INT
    if allocated.any():
        control_modes = controls.control_modes.copy()
        target_rates = controls.target_rates.copy()
        control_modes[allocated] = workspace.group_control_modes[allocated]
        target_rates[allocated] = workspace.group_target_rates[allocated]
        controls = controls._replace(control_modes=control_modes, target_rates=target_rates)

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

    states: dict[str, WellState] = {}
    for well_row, well_name in enumerate(compiled_system.names):
        bhp = bhps[well_row]
        # A well resolved as shut flowed nothing, which `record_shut_well` writes as zero rates
        # with no flowing pressure. A well never resolved has no rates either.
        is_shut = math.isnan(bhp) and not math.isnan(oil_rates[well_row])
        if math.isnan(bhp) and not is_shut:
            continue  # Not resolved this pass (PENDING, or UNSET control)

        is_open = not is_shut and not economic_shutins[well_row]
        perforation_states: list[PerforationState] = []
        if is_open:
            start = well_offsets[well_row]
            stop = well_offsets[well_row + 1]
            pressures = workspace.connection_pressures[start:stop].tolist()
            flowing = [
                offset for offset, pressure in enumerate(pressures) if not math.isnan(pressure)
            ]
            if flowing:
                rich_perforations = wells[well_name].perforations
                ordinals = perforations.perforation_indices[start:stop].tolist()
                cell_indices = perforations.cell_indices[start:stop].tolist()
                connection_oil = workspace.connection_oil_rates[start:stop].tolist()
                connection_water = workspace.connection_water_rates[start:stop].tolist()
                connection_gas = workspace.connection_gas_rates[start:stop].tolist()
                for offset in flowing:
                    try:
                        perforation = decompile_perforation(
                            perforation=rich_perforations[ordinals[offset]],
                            perforations=perforations,
                            row=start + offset,
                        )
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
                    except Exception as error:
                        warnings.warn(
                            f"A connection of well {well_name!r} cannot be described in its "
                            f"state and is left out of it ({error}).",
                            stacklevel=2,
                        )

        active_limit = None
        active_limit_row = active_limit_rows[well_row]
        if active_limit_row != UNSET_INT:
            try:
                active_limit = decompile_limit(
                    controls=controls, row=active_limit_row, unit_system=unit_system
                )
            except Exception as error:
                warnings.warn(
                    f"The limit that binds well {well_name!r} cannot be described in its state "
                    f"and is reported as `None` ({error}).",
                    stacklevel=2,
                )

        active_control = None
        if has_decompilable_control(controls, well_row):
            try:
                active_control = decompile_well_control(
                    controls=controls, well_row=well_row, unit_system=unit_system
                )
            except Exception as error:
                warnings.warn(
                    f"The control of well {well_name!r} cannot be described in its state and is "
                    f"reported as `None` ({error}).",
                    stacklevel=2,
                )

        states[well_name] = WellState(
            well_name=well_name,
            is_open=is_open,
            active_control=active_control,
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
            active_limit=active_limit,
            thp=none_if_nan(thps[well_row]),
            unit_system=unit_system,
        )

    return WellStates(states=states, unit_system=unit_system)
