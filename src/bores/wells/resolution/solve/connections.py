"""
Fixed-point iteration between a well's connection pressures and its connection rates.
"""

import math
import typing

import numba

from bores.types import Boolean, Integer, Number, NumberArray, OneDimension
from bores.wells.runtime.workspace import (
    PerforationWorkspace,
    apply_connection_factor_corrections,
)
from bores.wells.runtime.workspace import accumulate_rates as accumulate_phase_rates


class FixedPointResult(typing.NamedTuple):
    """What a fixed-point solve ended with."""

    converged: Boolean
    """Whether the total rate stopped changing within the iteration limit."""

    previous_total_rate: Number
    """Total rate of the iteration before the last one."""

    total_rate: Number
    """Total rate of the last iteration."""

    oil_rate: Number
    """Oil rate at reservoir conditions, zero if oil isn't one of the phases counted."""

    water_rate: Number
    """Water rate at reservoir conditions, zero if water isn't one of the phases counted."""

    gas_rate: Number
    """Gas rate at reservoir conditions, zero if gas isn't one of the phases counted."""

    surface_oil_rate: Number
    """Oil rate at surface conditions, zero if oil isn't one of the phases counted."""

    surface_water_rate: Number
    """Water rate at surface conditions, zero if water isn't one of the phases counted."""

    surface_gas_rate: Number
    """Gas rate at surface conditions, zero if gas isn't one of the phases counted."""


@numba.njit(cache=True, error_model="numpy")
def accumulate_rates(
    workspace: PerforationWorkspace,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    radial_flow_constant: Number,
) -> tuple[Number, Number, Number, Number, Number, Number]:
    """
    Updates a well's connection rates from the pressure profile now in its workspace.

    A producer's connection rates always include every phase, since all of them flow. The returned
    totals are only those of the phases counted toward the controlled quantity.

    :param workspace: The well's workspace. Its well indices and connection rates are updated.
    :param relevant_oil: Whether oil counts toward the controlled quantity.
    :param relevant_water: Whether water counts toward the controlled quantity.
    :param relevant_gas: Whether gas counts toward the controlled quantity.
    :param is_injector: Whether the well is an injector.
    :param radial_flow_constant: The constant in the radial flow equation, in the well's unit
        system.
    :returns: The well's oil, water and gas rates at reservoir conditions, then at surface
        conditions, each zero if the phase isn't counted.
    """
    count_oil = relevant_oil or not is_injector
    count_water = relevant_water or not is_injector
    count_gas = relevant_gas or not is_injector
    apply_connection_factor_corrections(
        static_well_indices=workspace.static_well_indices,
        connection_conductivities=workspace.connection_conductivities,
        connection_gas_rates=workspace.connection_gas_rates,
        connection_pressures=workspace.connection_pressures,
        gas_densities=workspace.connection_fluids.gas_densities,
        gas_viscosities=workspace.connection_fluids.gas_viscosities,
        d_factor=workspace.d_factor,
        d_coefficients=workspace.d_coefficients,
        injectivity_pressures=workspace.injectivity_pressures,
        injectivity_gradients=workspace.injectivity_gradients,
        injectivity_modes=workspace.injectivity_modes,
        injectivity_peaks=workspace.injectivity_peaks,
        out_well_indices=workspace.well_indices,
    )
    (
        oil_rate,
        water_rate,
        gas_rate,
        surface_oil_rate,
        surface_water_rate,
        surface_gas_rate,
    ) = accumulate_phase_rates(
        connection_pressures=workspace.connection_pressures,
        well_indices=workspace.well_indices,
        reservoir_pressures=workspace.connection_fluids.pressures,
        oil_mobilities=workspace.connection_fluids.oil_mobilities,
        water_mobilities=workspace.connection_fluids.water_mobilities,
        gas_mobilities=workspace.connection_fluids.gas_mobilities,
        oil_formation_volume_factors=workspace.connection_fluids.oil_formation_volume_factors,
        water_formation_volume_factors=workspace.connection_fluids.water_formation_volume_factors,
        gas_formation_volume_factors=workspace.connection_fluids.gas_formation_volume_factors,
        dissolved_gas_ratios=workspace.dissolved_gas_ratios,
        dissolved_gas_water_ratios=workspace.dissolved_gas_water_ratios,
        vaporized_oil_ratios=workspace.vaporized_oil_ratios,
        vaporized_water_ratios=workspace.vaporized_water_ratios,
        stb_to_volume_factor=workspace.stb_to_volume_factor,
        relevant_oil=count_oil,
        relevant_water=count_water,
        relevant_gas=count_gas,
        is_injector=is_injector,
        radial_flow_constant=radial_flow_constant,
        allows_crossflow=workspace.allows_crossflow,
        out_connection_oil_rates=workspace.connection_oil_rates,
        out_connection_water_rates=workspace.connection_water_rates,
        out_connection_gas_rates=workspace.connection_gas_rates,
    )
    return (
        oil_rate if relevant_oil else 0.0,
        water_rate if relevant_water else 0.0,
        gas_rate if relevant_gas else 0.0,
        surface_oil_rate if relevant_oil else 0.0,
        surface_water_rate if relevant_water else 0.0,
        surface_gas_rate if relevant_gas else 0.0,
    )


@numba.njit(cache=True, error_model="numpy")
def has_settled(new_total_rate: Number, total_rate: Number, tolerance: Number) -> Boolean:
    """
    Checks whether a total rate has stopped changing.

    :param new_total_rate: The total rate of this iteration.
    :param total_rate: The total rate of the iteration before.
    :param tolerance: Relative tolerance, against the larger of the new rate and one.
    :returns: `True` if the new total rate is finite and the change is within the tolerance.
    """
    return math.isfinite(new_total_rate) and (
        abs(new_total_rate - total_rate) <= tolerance * max(abs(new_total_rate), 1.0)
    )


@numba.njit(cache=True, error_model="numpy")
def solve_uniform(
    reference_pressure: Number,
    workspace: PerforationWorkspace,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    radial_flow_constant: Number,
    max_iterations: Integer,
    tolerance: Number,
) -> FixedPointResult:
    """
    Solves a well's connection rates with the reference pressure applied unchanged at every
    connection.

    :param reference_pressure: Pressure at every connection.
    :param workspace: The well's workspace. Its connection pressures, well indices and connection
        rates are updated.
    :param relevant_oil: Whether oil counts toward the controlled quantity.
    :param relevant_water: Whether water counts toward the controlled quantity.
    :param relevant_gas: Whether gas counts toward the controlled quantity.
    :param is_injector: Whether the well is an injector.
    :param radial_flow_constant: The constant in the radial flow equation, in the well's unit
        system.
    :param max_iterations: The most iterations to run.
    :param tolerance: Relative tolerance on the total rate.
    :returns: What the solve ended with.
    """
    workspace.connection_pressures[:] = reference_pressure

    total_rate = 0.0
    previous_total_rate = 0.0
    oil_rate = 0.0
    water_rate = 0.0
    gas_rate = 0.0
    surface_oil_rate = 0.0
    surface_water_rate = 0.0
    surface_gas_rate = 0.0
    converged = False
    for _ in range(max_iterations):
        (
            oil_rate,
            water_rate,
            gas_rate,
            surface_oil_rate,
            surface_water_rate,
            surface_gas_rate,
        ) = accumulate_rates(
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            radial_flow_constant=radial_flow_constant,
        )
        new_total_rate = oil_rate + water_rate + gas_rate
        if has_settled(new_total_rate=new_total_rate, total_rate=total_rate, tolerance=tolerance):
            total_rate = new_total_rate
            converged = True
            break
        previous_total_rate = total_rate
        total_rate = new_total_rate

    return FixedPointResult(
        converged=converged,
        previous_total_rate=previous_total_rate,
        total_rate=total_rate,
        oil_rate=oil_rate,
        water_rate=water_rate,
        gas_rate=gas_rate,
        surface_oil_rate=surface_oil_rate,
        surface_water_rate=surface_water_rate,
        surface_gas_rate=surface_gas_rate,
    )


@numba.njit(cache=True, error_model="numpy")
def save_connection_rates(
    workspace: PerforationWorkspace,
) -> tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]]:
    """
    Copies the connection rates a solve left in a workspace, to start another solve from.

    :param workspace: The well's workspace.
    :returns: The oil, water and gas rate at each connection.
    """
    return (
        workspace.connection_oil_rates.copy(),
        workspace.connection_water_rates.copy(),
        workspace.connection_gas_rates.copy(),
    )


@numba.njit(cache=True, error_model="numpy")
def restore_connection_rates(
    workspace: PerforationWorkspace,
    saved: tuple[NumberArray[OneDimension], NumberArray[OneDimension], NumberArray[OneDimension]],
) -> None:
    """
    Puts connection rates saved by `save_connection_rates` back in a workspace.

    :param workspace: The well's workspace.
    :param saved: The oil, water and gas rate at each connection.
    """
    workspace.connection_oil_rates[:] = saved[0]
    workspace.connection_water_rates[:] = saved[1]
    workspace.connection_gas_rates[:] = saved[2]
