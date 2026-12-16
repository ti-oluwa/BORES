"""
The pressure of each phase, derived from the reference pressure and the capillary pressures.

`ReservoirState.pressure` is the pressure of the reference phase, which is oil in a model with oil
and water in one without (`Phases.reference_phase`). The other phase pressures follow from it:

- With an oil reference, `Pw = P - Pcow` and `Pg = P + Pcgo`.
- With a water reference, `Pw = P` and `Pg = P + Pcgw`.

They are never stored. Every consumer derives them from the reference pressure and the capillary
pressures, which the saturation function cache already holds, so there is no second copy to keep
in step with the first. Each phase's properties (formation volume factor, viscosity, density,
solubility) are evaluated at that phase's own pressure, in the PVT cache, in the masses of the
initial state and in the fluxes, so that all of them describe the same fluid.
"""

import typing

from bores.types import Boolean, CellArray, FluidPhase

__all__ = ["compute_phase_pressures"]


def compute_phase_pressures(
    *,
    pressure: CellArray,
    reference_phase: FluidPhase,
    oil_water_capillary_pressure: CellArray | None = None,
    gas_oil_capillary_pressure: CellArray | None = None,
    gas_water_capillary_pressure: CellArray | None = None,
    capillary_effects_enabled: Boolean = True,
) -> tuple[CellArray, CellArray, CellArray]:
    """
    Computes the water, oil and gas phase pressures from the reference pressure.

    With an oil reference phase the water pressure is `pressure - Pcow` and the gas pressure is
    `pressure + Pcgo`. With a water reference phase, which is a model without oil, the water
    pressure is `pressure` and the gas pressure is `pressure + Pcgw`. The oil pressure of a model
    without oil is not used by anything, and is returned equal to the water pressure so that it
    stays finite. A capillary pressure that is not given is zero, so the phase it separates from
    the reference sits at the reference pressure.

    The arrays returned may be `pressure` itself, so they must be treated as read only.

    :param pressure: Shape `(n_cells,)` - the pressure of the reference phase, which is
        `ReservoirState.pressure`.
    :param reference_phase: The phase `pressure` belongs to, `Phases.reference_phase`.
    :param oil_water_capillary_pressure: Shape `(n_cells,)` - `Pcow`, used with an oil reference.
    :param gas_oil_capillary_pressure: Shape `(n_cells,)` - `Pcgo`, used with an oil reference.
    :param gas_water_capillary_pressure: Shape `(n_cells,)` - `Pcgw`, used with a water reference.
    :param capillary_effects_enabled: Whether capillary pressure separates the phase pressures.
        If `False`, all three are equal to `pressure`.
    :returns: The water, oil and gas pressures, each of shape `(n_cells,)`.
    :raises ValueError: If `reference_phase` is gas.
    """
    if reference_phase == FluidPhase.GAS:
        raise ValueError("The reference phase is oil or water, not gas.")
    if not capillary_effects_enabled:
        return pressure, pressure, pressure
    if reference_phase == FluidPhase.OIL:
        water_pressure = (
            pressure
            if oil_water_capillary_pressure is None
            else typing.cast("CellArray", pressure - oil_water_capillary_pressure)
        )
        gas_pressure = (
            pressure
            if gas_oil_capillary_pressure is None
            else typing.cast("CellArray", pressure + gas_oil_capillary_pressure)
        )
        return water_pressure, pressure, gas_pressure

    gas_pressure = (
        pressure
        if gas_water_capillary_pressure is None
        else typing.cast("CellArray", pressure + gas_water_capillary_pressure)
    )
    return pressure, pressure, gas_pressure
