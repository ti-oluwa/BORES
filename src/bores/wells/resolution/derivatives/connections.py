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

import numba
import numpy as np

from bores.types import (
    AnyDimension,
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)
from bores.wells.hydraulics.base import (
    ConnectionDerivatives,
)
from bores.wells.runtime.workspace import (
    STREAM_COMPONENTS,
    PerforationWorkspace,
    get_injectivity_multiplier,
    get_mixture_fractions,
)

"""Codes of the pressure walks. A walk is chosen by code, not by passing the jitted function, so
that numba can cache the kernels across processes (a function argument is typed by identity)."""


"""Code of the hydraulics walk of each correlation, by the name of its `WellBoreModel`."""


"""The token that tells a kernel to take each walk, by code."""


"""The function numba compiles for each walk code."""


@numba.njit(cache=True, error_model="numpy")
def get_step(value: Number, scale: Number, relative_step: Number) -> Number:
    """
    Returns the size of a finite-difference step for a quantity.

    :param value: The quantity's value.
    :param scale: A typical size of the quantity, so a quantity of zero still gets a step.
    :param relative_step: Size of the step relative to the quantity.
    :returns: The step.
    """
    return relative_step * max(abs(value), 1e-3 * scale, 1e-12)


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
    `Bw * f`. Its water is also its free gas times `Rvw` over `Bg`. The stream of the well is the
    sum over the connections.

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
    water_vapor_ratios = workspace.vaporized_water_ratios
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
        water_vapor_ratio = water_vapor_ratios[index]
        surface_oil = oil_rates[index] * oil_scale
        surface_water = water_rates[index] * water_scale
        surface_free_gas = gas_rates[index] * gas_scale
        stream_oil += surface_oil + surface_free_gas * vaporized_ratio
        stream_water += surface_water + surface_free_gas * water_vapor_ratio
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
        stream_dq[index, 1, 2] = water_vapor_ratio * gas_scale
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
            stream_dx[index, 1, unknown] = (
                d_surface_water
                + d_surface_free_gas * water_vapor_ratio
                + surface_free_gas * dr_dx[index, 3, unknown]
            )
            stream_dx[index, 2, unknown] = (
                d_surface_free_gas
                + d_surface_oil * solution_ratio
                + surface_oil * dr_dx[index, 0, unknown]
                + d_surface_water * water_solution_ratio
                + surface_water * dr_dx[index, 2, unknown]
            )
    return stream_oil, stream_water, stream_gas


@numba.njit(cache=True, error_model="numpy")
def get_applied_multiplier(
    index: Integer,
    count: Integer,
    connection_pressures: NumberArray[OneDimension],
    injectivity_pressures: NumberArray[OneDimension],
    injectivity_gradients: NumberArray[OneDimension],
    injectivity_modes: IntArray[OneDimension],
    injectivity_peaks: NumberArray[OneDimension],
) -> Number:
    """
    Gives the multiplier `apply_connection_factor_corrections` applied to a connection's factor.

    :param index: The connection.
    :param count: Number of flowing connections.
    :param connection_pressures: The flowing connections' pressures.
    :param injectivity_pressures: The pressure above which each connection's multiplier grows.
    :param injectivity_gradients: How much it grows for a unit of pressure.
    :param injectivity_modes: The `InjectivityModeTag` of each connection.
    :param injectivity_peaks: The largest multiplier each connection has had.
    :returns: The multiplier, one for a connection with no rule.
    """
    pressure = connection_pressures[index]
    if injectivity_modes[index] == 3:
        pressure = 0.0
        for other in range(count):
            pressure += connection_pressures[other]
        pressure /= count
    return get_injectivity_multiplier(
        pressure=pressure,
        fracture_pressure=injectivity_pressures[index],
        gradient=injectivity_gradients[index],
        peak=injectivity_peaks[index],
        is_irreversible=injectivity_modes[index] == 1,
    )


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
    water_vapor_ratios = workspace.vaporized_water_ratios
    volume_factor = workspace.stb_to_volume_factor
    conductivities = workspace.connection_conductivities
    d_factor = workspace.d_factor
    d_coefficients = workspace.d_coefficients
    injectivity_pressures = workspace.injectivity_pressures
    injectivity_gradients = workspace.injectivity_gradients
    injectivity_modes = workspace.injectivity_modes
    injectivity_peaks = workspace.injectivity_peaks
    gas_densities = fluids.gas_densities
    gas_viscosities = fluids.gas_viscosities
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
        multiplier = 1.0
        if injectivity_modes[index] != 0:
            multiplier = get_applied_multiplier(
                index=index,
                count=count,
                connection_pressures=connection_pressures,
                injectivity_pressures=injectivity_pressures,
                injectivity_gradients=injectivity_gradients,
                injectivity_modes=injectivity_modes,
                injectivity_peaks=injectivity_peaks,
            )

        dwi_dqg = 0.0
        conductivity = conductivities[index]
        # The skin of the well's own factor and that of the connection's correlation add, as the
        # connection factor corrections have them. The correlation's density and viscosity are
        # held at the iterate.
        has_correlation = not math.isnan(d_coefficients[index])
        if (has_non_darcy or has_correlation) and not math.isnan(conductivity):
            gas_direction = (
                1.0 if gas_rates[index] > 0.0 else (-1.0 if gas_rates[index] < 0.0 else 0.0)
            )
            skin_per_rate = d_factor if has_non_darcy else 0.0
            if has_correlation:
                skin_per_rate += (
                    d_coefficients[index] * gas_densities[index] / gas_viscosities[index]
                )
            dwi_dqg = (
                -(well_indices[index] ** 2) * skin_per_rate * gas_direction / conductivity
            ) / multiplier

        # The factor follows the pressure of the connection above the fracture pressure, unless an
        # irreversible connection is held at the peak it has had
        pressure_slope = 0.0
        mode = injectivity_modes[index]
        if mode != 0:
            raw_multiplier = 1.0
            if mode == 3:
                mean_pressure = 0.0
                for other in range(count):
                    mean_pressure += connection_pressures[other]
                mean_pressure /= count
                if mean_pressure > injectivity_pressures[index]:
                    raw_multiplier = 1.0 + injectivity_gradients[index] * (
                        mean_pressure - injectivity_pressures[index]
                    )
                    pressure_slope = injectivity_gradients[index]
            elif connection_pressures[index] > injectivity_pressures[index]:
                raw_multiplier = 1.0 + injectivity_gradients[index] * (
                    connection_pressures[index] - injectivity_pressures[index]
                )
                pressure_slope = injectivity_gradients[index]
            if mode == 1 and raw_multiplier < injectivity_peaks[index]:
                pressure_slope = 0.0
            pressure_slope /= multiplier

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
                dq_dpc[index, phase] = (
                    -factor * mobility * sign + factor * mobility * signed * pressure_slope
                )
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
                    dq_dpc[index, phase] = (
                        factor * mobility + factor * mobility * signed * pressure_slope
                    )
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
                        vaporized_water_ratio=water_vapor_ratios[index],
                        stb_to_volume_factor=volume_factor,
                    )
                )
                fractions = (
                    (oil_fraction, water_fraction, gas_fraction) if composed else forward_fractions
                )
                for phase in range(3):
                    fraction = fractions[phase]
                    dq_dpc[index, phase] = (
                        -factor * total_mobility * fraction
                        + factor * total_mobility * signed * fraction * pressure_slope
                    )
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
                        water_vapor_ratio=water_vapor_ratios[index],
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
    water_vapor_ratio: Number,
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
    formation volume factors and gas ratios, which add to `dq_dx_direct`. The phase volumes are
    those `get_mixture_fractions` finds.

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
    :param water_vapor_ratio: `Rvw` of the cell.
    :param volume_factor: Reservoir volume of a stock-tank barrel.
    :param db_dx: Shape `(3, 3)`, how `Bo`, `Bw` and `Bg` of the cell change with its unknowns.
    :param dr_dx: Shape `(4, 3)`, how `Rs`, `Rv`, `Rsw` and `Rvw` of the cell change with its
        unknowns.
    :param dq_dx_direct: Shape `(3, 3)`, added to.
    :param dq_dstream: Shape `(3, STREAM_COMPONENTS)`, whose first three columns are written.
    """
    denominator = 1.0 - solution_ratio * vaporized_ratio - water_solution_ratio * water_vapor_ratio
    oil_scale = oil_volume_factor * volume_factor / denominator
    gas_scale = gas_volume_factor / denominator
    has_water_vapor = water_vapor_ratio != 0.0
    # How each phase volume `u` changes with each component of the stream
    dq_dstream[0, 0] = (
        oil_scale * (1.0 - water_solution_ratio * water_vapor_ratio)
        if has_water_vapor
        else oil_scale
    )
    dq_dstream[0, 1] = vaporized_ratio * water_solution_ratio * oil_scale
    dq_dstream[0, 2] = -vaporized_ratio * oil_scale
    if has_water_vapor:
        water_scale = water_volume_factor * volume_factor / denominator
        dq_dstream[1, 0] = water_vapor_ratio * solution_ratio * water_scale
        dq_dstream[1, 1] = water_scale * (1.0 - solution_ratio * vaporized_ratio)
        dq_dstream[1, 2] = -water_vapor_ratio * water_scale
    else:
        dq_dstream[1, 0] = 0.0
        dq_dstream[1, 1] = water_volume_factor * volume_factor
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

    if has_water_vapor:
        free_gas = (
            stream[2] - solution_ratio * stream[0] - water_solution_ratio * stream[1]
        ) / denominator
        for unknown in range(3):
            d_denominator = -(
                dr_dx[0, unknown] * vaporized_ratio
                + solution_ratio * dr_dx[1, unknown]
                + dr_dx[2, unknown] * water_vapor_ratio
                + water_solution_ratio * dr_dx[3, unknown]
            )
            d_free_gas = (
                -(dr_dx[0, unknown] * stream[0] + dr_dx[2, unknown] * stream[1]) / denominator
                - free_gas * d_denominator / denominator
            )
            d_oil_volume = (
                (-dr_dx[1, unknown] * free_gas - vaporized_ratio * d_free_gas) * oil_volume_factor
                + (stream[0] - vaporized_ratio * free_gas) * db_dx[0, unknown]
            ) * volume_factor
            d_water_volume = (
                (-dr_dx[3, unknown] * free_gas - water_vapor_ratio * d_free_gas)
                * water_volume_factor
                + (stream[1] - water_vapor_ratio * free_gas) * db_dx[1, unknown]
            ) * volume_factor
            d_gas_volume = d_free_gas * gas_volume_factor + free_gas * db_dx[2, unknown]
            d_total = d_oil_volume + d_water_volume + d_gas_volume
            d_volumes = (d_oil_volume, d_water_volume, d_gas_volume)
            for phase in range(3):
                d_fraction = (d_volumes[phase] - fractions[phase] * d_total) / volume
                dq_dx_direct[phase, unknown] -= reverse_rate * d_fraction
        return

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

    A producing connection brings the gas its oil and water hold in solution and the oil and water
    its gas carries as vapor to the surface. An injector's phase is pure, so none of its
    connections do. The formation volume factors and the gas ratios change with the cell's pressure, which adds to the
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
    water_vapor_ratios = workspace.vaporized_water_ratios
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
        water_vapor_ratio = water_vapor_ratios[index]
        carries = 0.0 if is_injector else 1.0

        oil_to_oil = 1.0 / (oil_volume_factor * factor)
        gas_to_oil = carries * vaporized_ratio / gas_volume_factor
        water_to_water = 1.0 / (water_volume_factor * factor)
        gas_to_water = carries * water_vapor_ratio / gas_volume_factor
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
            dqs_dx[oil_row + 1, column] = (
                water_to_water * dq_dx[oil_row + 1, column]
                + gas_to_water * dq_dx[oil_row + 2, column]
            )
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
            dqs_dx[oil_row + 1, oil_row + unknown] += dqw_base_dx + carries * (
                dr_dx[index, 3, unknown] * free_gas_base + water_vapor_ratio * dqg_base_dx
            )
            dqs_dx[oil_row + 2, oil_row + unknown] += dqg_base_dx + carries * (
                dr_dx[index, 0, unknown] * surface_oil_base
                + solution_ratio * dqo_base_dx
                + dr_dx[index, 2, unknown] * surface_water_base
                + water_solution_ratio * dqw_base_dx
            )

        dqs_dbhp[oil_row] = oil_to_oil * dq_dbhp[oil_row] + gas_to_oil * dq_dbhp[oil_row + 2]
        dqs_dbhp[oil_row + 1] = (
            water_to_water * dq_dbhp[oil_row + 1] + gas_to_water * dq_dbhp[oil_row + 2]
        )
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
