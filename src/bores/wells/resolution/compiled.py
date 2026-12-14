"""
Resolution of many wells in one compiled pass, spread across threads.

`resolve_well_control` resolves one well, in Python, and spends most of its time on Python
around the compiled solvers it calls. `resolve_wells` resolves every well it can take
in a single compiled call that works well by well in parallel, and leaves the rest to
`resolve_well_control`. The two give the same result for a well they both take.
"""

import math
import typing

import numba
import numpy as np

from bores.errors import StopSimulation, ValidationError
from bores.precision import get_dtype
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    PhaseValues,
    UnitSystem,
)
from bores.wells.compile import (
    UNSET_INT,
    CompiledLimits,
    CompiledWellSystem,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
    WellKind,
)
from bores.wells.hydraulics.base import (
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
    get_hydrostatic_divisor,
)
from bores.wells.hydraulics.beggs_and_brill import BeggsAndBrillWellbore
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure as thp_beggs_and_brill,
)
from bores.wells.hydraulics.gray import GrayWellbore
from bores.wells.hydraulics.gray import compute_tubing_head_pressure as thp_gray
from bores.wells.hydraulics.hagedorn_brown import HagedornBrownWellbore
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure as thp_hagedorn_brown,
)
from bores.wells.hydraulics.homogeneous import HomogeneousWellbore
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure as thp_homogeneous,
)
from bores.wells.hydraulics.hydrostatic import get_pressure_per_density_and_depth
from bores.wells.hydraulics.tubing_fluids import get_stb_to_volume_factor
from bores.wells.hydraulics.vfp import VFPTables
from bores.wells.hydraulics.woldesemayat_ghajar import WoldesemayatGhajarWellbore
from bores.wells.hydraulics.woldesemayat_ghajar import (
    compute_tubing_head_pressure as thp_woldesemayat_ghajar,
)
from bores.wells.resolution.fixed_point import (
    bisect_beggs_and_brill,
    bisect_gray,
    bisect_hagedorn_brown,
    bisect_homogeneous,
    bisect_hydrostatic,
    bisect_uniform,
    bisect_woldesemayat_ghajar,
    get_trial_pressure,
    make_bracket,
    narrow_bracket,
    solve_beggs_and_brill,
    solve_gray,
    solve_hagedorn_brown,
    solve_homogeneous,
    solve_hydrostatic,
    solve_uniform,
    solve_woldesemayat_ghajar,
)
from bores.wells.resolution.limits import check_economic_violation, find_bhp_bound
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.tubing import resolve_well_tubing
from bores.wells.resolution.unowned import as_unowned
from bores.wells.workspace import (
    PerforationWorkspace,
    WellsWorkspace,
    sum_connection_rates,
)

__all__ = [
    "CompiledSettings",
    "CompiledSurfaceSamples",
    "CompiledWellInputs",
    "CompiledWellOutputs",
    "CompiledWellbores",
    "order_wells_for_threads",
    "resolve_wells",
]


NOT_ATTEMPTED = 0
"""`resolutions` entry of a well the compiled pass did not take."""

RESOLVED = 1
"""`resolutions` entry of a well the compiled pass resolved."""

FAILED = 2
"""
`resolutions` entry of a well whose solve did not converge. Resolving it
one at a time gives the error.
"""


PRESSURE_HYDROSTATIC = 1
PRESSURE_UNIFORM = 2

HOMOGENEOUS = 0
BEGGS_AND_BRILL = 1
HAGEDORN_BROWN = 2
GRAY = 3
WOLDESEMAYAT_GHAJAR = 4

CORRELATION_TAGS: dict[str, int] = {
    "homogeneous": HOMOGENEOUS,
    "beggs_brill": BEGGS_AND_BRILL,
    "beggs_and_brill": BEGGS_AND_BRILL,
    "hagedorn_brown": HAGEDORN_BROWN,
    "gray": GRAY,
    "woldesemayat_ghajar": WOLDESEMAYAT_GHAJAR,
}
"""The tag of each hydraulics correlation, by the name of its `WellBoreModel`."""

CORRELATION_CLASSES: tuple[type, ...] = (
    HomogeneousWellbore,
    BeggsAndBrillWellbore,
    HagedornBrownWellbore,
    GrayWellbore,
    WoldesemayatGhajarWellbore,
)
"""The options type of each correlation, indexed by its tag."""

PRODUCER_BHP = int(ProducerControlModeTag.BHP)
PRODUCER_RATE_MODES = (
    int(ProducerControlModeTag.OIL_RATE),
    int(ProducerControlModeTag.WATER_RATE),
    int(ProducerControlModeTag.GAS_RATE),
    int(ProducerControlModeTag.LIQUID_RATE),
    int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE),
)
PRODUCER_RESERVOIR_RATE = int(ProducerControlModeTag.RESERVOIR_VOLUME_RATE)
PRODUCER_THP = int(ProducerControlModeTag.THP)
INJECTOR_BHP = int(InjectorControlModeTag.BHP)
INJECTOR_THP = int(InjectorControlModeTag.THP)
INJECTOR_RATE = int(InjectorControlModeTag.RATE)
INJECTOR_RESERVOIR_RATE = int(InjectorControlModeTag.RESERVOIR_VOLUME_RATE)
INJECTOR_KIND = int(WellKind.INJECTOR)
LIMIT_BHP = int(LimitKind.BHP)
LIMIT_RATE = int(LimitKind.RATE)
LIMIT_THP = int(LimitKind.THP)
LIMIT_ECONOMIC = int(LimitKind.ECONOMIC)
RESERVOIR_QUANTITY = 4
"""`RateQuantityTag.RESERVOIR`."""


class CompiledSettings(typing.NamedTuple):
    """Numbers shared by every well in a compiled pass."""

    pressure_kind: int
    """
    How a well with no wellbore model of its own distributes pressure across its connections:
    `PRESSURE_HYDROSTATIC` or `PRESSURE_UNIFORM`.
    """

    radial_flow_constant: Number
    """Multiplies a well index, a mobility and a drawdown to give a reservoir-condition rate."""

    hydrostatic_scale: Number
    """Pressure of a unit column of unit density, for hydrostatic connection pressures."""

    max_iterations: Integer
    """Iteration limit of the connection pressure and rate solve."""

    tolerance: Number
    """Relative tolerance of that solve."""

    max_bisections: Integer
    """Iteration limit of the search for the pressure that meets a rate target."""

    producer_bhp_floor: Number
    """Lowest bottom-hole pressure a producer is searched down to."""

    injector_bracket_multiplier: Number
    """How far above the highest cell pressure an injector is searched."""

    stb_to_volume_factor: Number
    """Volume of one stock-tank barrel in the volume unit of reservoir rates."""


class CompiledSurfaceSamples(typing.NamedTuple):
    """The fluid properties at surface conditions of every well, one array per property."""

    density: NumberArray[OneDimension]
    """Per well, the density of the fluid in the tubing when nothing flows, `NaN` if unknown."""

    viscosity: NumberArray[OneDimension]
    """Per well, the viscosity of that fluid."""

    oil_density: NumberArray[OneDimension]
    """Per well, the oil density at surface conditions."""

    water_density: NumberArray[OneDimension]
    """Per well, the water density at surface conditions."""

    gas_density: NumberArray[OneDimension]
    """Per well, the gas density at surface conditions."""

    oil_viscosity: NumberArray[OneDimension]
    """Per well, the oil viscosity at surface conditions."""

    water_viscosity: NumberArray[OneDimension]
    """Per well, the water viscosity at surface conditions."""

    gas_viscosity: NumberArray[OneDimension]
    """Per well, the gas viscosity at surface conditions."""

    gas_liquid_surface_tension: NumberArray[OneDimension]
    """Per well, the gas-liquid surface tension at surface conditions."""


class CompiledWellbores(typing.NamedTuple):
    """The hydraulics correlation of every well, as arrays a compiled pass can index."""

    tags: IntArray[OneDimension]
    """Per well, the tag of its correlation, or `-1` for a well with none."""

    indices: IntArray[OneDimension]
    """Per well, the position of its options in the array of its own correlation."""

    unit_scales: NumberArray[OneDimension]
    """Per well, the divisor that turns density times gravity times length into a pressure."""

    homogeneous: np.ndarray
    """Options of the wells using the homogeneous correlation, one record each."""

    beggs_and_brill: np.ndarray
    """Options of the wells using Beggs and Brill, one record each."""

    hagedorn_brown: np.ndarray
    """Options of the wells using Hagedorn and Brown, one record each."""

    gray: np.ndarray
    """Options of the wells using Gray, one record each."""

    woldesemayat_ghajar: np.ndarray
    """Options of the wells using Woldesemayat and Ghajar, one record each."""


class CompiledWellInputs(typing.NamedTuple):
    """What a compiled pass reads about every well, as arrays."""

    perforation_offsets: IntArray[OneDimension]
    """Per well, where its connections start in the per-connection arrays. One extra entry."""

    well_indices: NumberArray[OneDimension]
    """Per connection, its well index."""

    representative_depths: NumberArray[OneDimension]
    """Per connection, its true vertical depth."""

    representative_measured_depths: NumberArray[OneDimension]
    """Per connection, its measured depth."""

    inclinations_from_vertical: NumberArray[OneDimension]
    """Per connection, the inclination of the wellbore from vertical there."""

    connection_conductivities: NumberArray[OneDimension]
    """Per connection, the part of its well index that skin and non-Darcy flow do not change."""

    reference_depths: NumberArray[OneDimension]
    """Per well, its bottom-hole pressure datum."""

    reference_measured_depths: NumberArray[OneDimension]
    """Per well, the measured depth of that datum."""

    d_factors: NumberArray[OneDimension]
    """Per well, its non-Darcy factor, `NaN` for none."""

    crossflow_flags: IntArray[OneDimension]
    """Per well, `1` if it allows crossflow."""

    well_kinds: IntArray[OneDimension]
    """Per well, `WellKind`."""

    injected_phases: IntArray[OneDimension]
    """Per well, the phase an injector injects."""

    control_modes: IntArray[OneDimension]
    """Per well, the control mode tag it is resolved under now."""

    target_rates: NumberArray[OneDimension]
    """Per well, the rate target it is resolved under now."""

    target_bhps: NumberArray[OneDimension]
    """Per well, its bottom-hole pressure target."""

    target_thps: NumberArray[OneDimension]
    """Per well, its tubing head pressure target."""

    reports_thp: IntArray[OneDimension]
    """Per well, `1` if it has a wellbore model and surface sample to report its THP with."""

    limit_well_offsets: IntArray[OneDimension]
    """Per well, where its limits start in the per-limit arrays. One extra entry."""

    limit_kinds: IntArray[OneDimension]
    """Per limit, `LimitKind`."""

    limit_quantities: IntArray[OneDimension]
    """Per limit, the quantity it applies to."""

    limit_min_values: NumberArray[OneDimension]
    """Per limit, its lower bound."""

    limit_max_values: NumberArray[OneDimension]
    """Per limit, its upper bound."""

    limit_workover_actions: IntArray[OneDimension]
    """Per limit, what to do when it is breached."""

    limit_end_run_flags: IntArray[OneDimension]
    """Per limit, whether breaching it ends the run."""

    fluid_starts: IntArray[OneDimension]
    """Per well, where its connections start in the stacked connection fluids."""


class CompiledWellOutputs(typing.NamedTuple):
    """What a compiled pass writes, which are the arrays of a `WellsWorkspace`."""

    bhps: NumberArray[OneDimension]
    """Per well, its bottom-hole pressure."""

    oil_rates: NumberArray[OneDimension]
    """Per well, its reservoir-condition oil rate."""

    water_rates: NumberArray[OneDimension]
    """Per well, its reservoir-condition water rate."""

    gas_rates: NumberArray[OneDimension]
    """Per well, its reservoir-condition gas rate."""

    surface_oil_rates: NumberArray[OneDimension]
    """Per well, its surface-condition oil rate."""

    surface_water_rates: NumberArray[OneDimension]
    """Per well, its surface-condition water rate."""

    surface_gas_rates: NumberArray[OneDimension]
    """Per well, its surface-condition gas rate."""

    thps: NumberArray[OneDimension]
    """Per well, its tubing head pressure, left as it was for a well that does not report one."""

    active_limit_rows: IntArray[OneDimension]
    """Per well, the limit row that governs it, or `UNSET_INT`."""

    economic_shutins: IntArray[OneDimension]
    """Per well, `1` if an economic limit shut it in."""

    connection_pressures: NumberArray[OneDimension]
    """Per connection, its flowing pressure."""

    connection_oil_rates: NumberArray[OneDimension]
    """Per connection, its reservoir-condition oil rate."""

    connection_water_rates: NumberArray[OneDimension]
    """Per connection, its reservoir-condition water rate."""

    connection_gas_rates: NumberArray[OneDimension]
    """Per connection, its reservoir-condition gas rate."""

    well_index_scratch: NumberArray[OneDimension]
    """Per connection, room for the well index a solve changes as it iterates."""


@numba.njit(cache=True)
def slice_connection_fluids(
    fluids: ConnectionFluids, start: Integer, stop: Integer
) -> ConnectionFluids:
    """
    Returns the connections `start` up to `stop` of stacked connection fluids, as views.

    :param fluids: Connection fluids of many wells, one after another.
    :param start: First connection.
    :param stop: One past the last connection.
    :returns: The fluids of those connections. Nothing is copied.
    """
    return ConnectionFluids(
        pressures=fluids.pressures[start:stop],  # type: ignore[arg-type]
        gas_liquid_surface_tensions=fluids.gas_liquid_surface_tensions[start:stop],  # type: ignore[arg-type]
        oil_densities=fluids.oil_densities[start:stop],  # type: ignore[arg-type]
        water_densities=fluids.water_densities[start:stop],  # type: ignore[arg-type]
        gas_densities=fluids.gas_densities[start:stop],  # type: ignore[arg-type]
        oil_viscosities=fluids.oil_viscosities[start:stop],  # type: ignore[arg-type]
        water_viscosities=fluids.water_viscosities[start:stop],  # type: ignore[arg-type]
        gas_viscosities=fluids.gas_viscosities[start:stop],  # type: ignore[arg-type]
        oil_saturations=fluids.oil_saturations[start:stop],  # type: ignore[arg-type]
        water_saturations=fluids.water_saturations[start:stop],  # type: ignore[arg-type]
        gas_saturations=fluids.gas_saturations[start:stop],  # type: ignore[arg-type]
        oil_mobilities=fluids.oil_mobilities[start:stop],  # type: ignore[arg-type]
        water_mobilities=fluids.water_mobilities[start:stop],  # type: ignore[arg-type]
        gas_mobilities=fluids.gas_mobilities[start:stop],  # type: ignore[arg-type]
        oil_formation_volume_factors=fluids.oil_formation_volume_factors[start:stop],  # type: ignore[arg-type]
        water_formation_volume_factors=fluids.water_formation_volume_factors[start:stop],  # type: ignore[arg-type]
        gas_formation_volume_factors=fluids.gas_formation_volume_factors[start:stop],  # type: ignore[arg-type]
        solution_gas_oil_ratios=fluids.solution_gas_oil_ratios[start:stop],  # type: ignore[arg-type]
        vaporized_oil_gas_ratios=fluids.vaporized_oil_gas_ratios[start:stop],  # type: ignore[arg-type]
    )


@numba.njit(cache=True)
def solve_at(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    row: Integer,
    workspace: PerforationWorkspace,
    reference_depth: Number,
    reference_pressure: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
):
    """
    Solves a well's connection pressures and rates at a reference pressure, with the solver its
    correlation and the run's connection pressure mode call for.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param row: The well's row.
    :param workspace: The well's perforation workspace.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param reference_pressure: The pressure at that datum.
    :param relevant_oil: Whether oil counts toward the solve's total rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :returns: The `FixedPointResult`.
    """
    tag = wellbores.tags[row]
    if tag >= 0:
        index = wellbores.indices[row]
        scale = wellbores.unit_scales[row]
        if tag == HOMOGENEOUS:
            return solve_homogeneous(
                model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        if tag == BEGGS_AND_BRILL:
            return solve_beggs_and_brill(
                model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        if tag == HAGEDORN_BROWN:
            return solve_hagedorn_brown(
                model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        if tag == GRAY:
            return solve_gray(
                model=wellbores.gray[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                reference_pressure=reference_pressure,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        return solve_woldesemayat_ghajar(
            model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            hydrostatic_divisor=scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
            tubing_fluid_table=None,
        )
    if settings.pressure_kind == PRESSURE_HYDROSTATIC:
        return solve_hydrostatic(
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            pressure_per_density_and_depth=settings.hydrostatic_scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
        )
    return solve_uniform(
        reference_pressure=reference_pressure,
        workspace=workspace,
        relevant_oil=relevant_oil,
        relevant_water=relevant_water,
        relevant_gas=relevant_gas,
        is_injector=is_injector,
        radial_flow_constant=settings.radial_flow_constant,
        max_iterations=settings.max_iterations,
        tolerance=settings.tolerance,
    )


@numba.njit(cache=True)
def bisect_at(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    row: Integer,
    workspace: PerforationWorkspace,
    reference_depth: Number,
    relevant_oil: Boolean,
    relevant_water: Boolean,
    relevant_gas: Boolean,
    is_injector: Boolean,
    target: Number,
    low: Number,
    high: Number,
    reservoir_condition: Boolean,
):
    """
    Finds the reference pressure that gives a well a target rate, with the bisector its
    correlation and the run's connection pressure mode call for.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param row: The well's row.
    :param workspace: The well's perforation workspace.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param relevant_oil: Whether oil counts toward the rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :param target: The target rate.
    :param low: Lowest reference pressure to search.
    :param high: Highest reference pressure to search.
    :param reservoir_condition: Whether the target is a reservoir-condition rate.
    :returns: The `BisectionResult`.
    """
    tag = wellbores.tags[row]
    if tag >= 0:
        index = wellbores.indices[row]
        scale = wellbores.unit_scales[row]
        if tag == HOMOGENEOUS:
            return bisect_homogeneous(
                model=wellbores.homogeneous[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        if tag == BEGGS_AND_BRILL:
            return bisect_beggs_and_brill(
                model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        if tag == HAGEDORN_BROWN:
            return bisect_hagedorn_brown(
                model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        if tag == GRAY:
            return bisect_gray(
                model=wellbores.gray[index],  # type: ignore[arg-type]
                reference_depth=reference_depth,
                workspace=workspace,
                relevant_oil=relevant_oil,
                relevant_water=relevant_water,
                relevant_gas=relevant_gas,
                is_injector=is_injector,
                hydrostatic_divisor=scale,
                radial_flow_constant=settings.radial_flow_constant,
                max_iterations=settings.max_iterations,
                tolerance=settings.tolerance,
                target=target,
                low=low,
                high=high,
                reservoir_condition=reservoir_condition,
                max_bisections=settings.max_bisections,
                rate_tolerance=settings.tolerance,
                tubing_fluid_table=None,
            )
        return bisect_woldesemayat_ghajar(
            model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            hydrostatic_divisor=scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
            target=target,
            low=low,
            high=high,
            reservoir_condition=reservoir_condition,
            max_bisections=settings.max_bisections,
            rate_tolerance=settings.tolerance,
            tubing_fluid_table=None,
        )
    if settings.pressure_kind == PRESSURE_HYDROSTATIC:
        return bisect_hydrostatic(
            reference_depth=reference_depth,
            workspace=workspace,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            pressure_per_density_and_depth=settings.hydrostatic_scale,
            radial_flow_constant=settings.radial_flow_constant,
            max_iterations=settings.max_iterations,
            tolerance=settings.tolerance,
            target=target,
            low=low,
            high=high,
            reservoir_condition=reservoir_condition,
            max_bisections=settings.max_bisections,
            rate_tolerance=settings.tolerance,
        )
    return bisect_uniform(
        workspace=workspace,
        relevant_oil=relevant_oil,
        relevant_water=relevant_water,
        relevant_gas=relevant_gas,
        is_injector=is_injector,
        radial_flow_constant=settings.radial_flow_constant,
        max_iterations=settings.max_iterations,
        tolerance=settings.tolerance,
        target=target,
        low=low,
        high=high,
        reservoir_condition=reservoir_condition,
        max_bisections=settings.max_bisections,
        rate_tolerance=settings.tolerance,
    )


@numba.njit(cache=True)
def get_surface_sample(samples: CompiledSurfaceSamples, row: Integer) -> SurfaceSample:
    """
    Returns the surface sample of one well.

    :param samples: The surface samples of every well.
    :param row: The well's row.
    :returns: Its `SurfaceSample`.
    """
    return SurfaceSample(
        density=samples.density[row],
        viscosity=samples.viscosity[row],
        phase_densities=PhaseValues(
            oil=samples.oil_density[row],
            water=samples.water_density[row],
            gas=samples.gas_density[row],
        ),
        phase_viscosities=PhaseValues(
            oil=samples.oil_viscosity[row],
            water=samples.water_viscosity[row],
            gas=samples.gas_viscosity[row],
        ),
        gas_liquid_surface_tension=samples.gas_liquid_surface_tension[row],
    )


@numba.njit(cache=True)
def thp_at(
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    row: Integer,
    reference_depth: Number,
    reference_pressure: Number,
    rates: PhaseValues,
    is_injector: bool,
) -> Number:
    """
    Returns the tubing head pressure of a well whose bottom-hole pressure is `reference_pressure`,
    using the correlation the well has.

    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param row: The well's row. It must have a wellbore model.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param reference_pressure: The bottom-hole pressure at that datum.
    :param rates: The well's reservoir-condition phase rates.
    :param is_injector: Whether the well is an injector.
    :returns: The tubing head pressure.
    """
    tag = wellbores.tags[row]
    index = wellbores.indices[row]
    sample = get_surface_sample(samples=surface_samples, row=row)
    if tag == HOMOGENEOUS:
        return thp_homogeneous(
            model=wellbores.homogeneous[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    if tag == BEGGS_AND_BRILL:
        return thp_beggs_and_brill(
            model=wellbores.beggs_and_brill[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    if tag == HAGEDORN_BROWN:
        return thp_hagedorn_brown(
            model=wellbores.hagedorn_brown[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    if tag == GRAY:
        return thp_gray(
            model=wellbores.gray[index],  # type: ignore[arg-type]
            reference_depth=reference_depth,
            reference_pressure=reference_pressure,
            rates=rates,
            surface_sample=sample,
            is_injector=is_injector,
        )
    return thp_woldesemayat_ghajar(
        model=wellbores.woldesemayat_ghajar[index],  # type: ignore[arg-type]
        reference_depth=reference_depth,
        reference_pressure=reference_pressure,
        rates=rates,
        surface_sample=sample,
        is_injector=is_injector,
    )


@numba.njit(cache=True)
def bisect_thp(
    settings: CompiledSettings,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    row: Integer,
    workspace: PerforationWorkspace,
    reference_depth: Number,
    relevant_oil: bool,
    relevant_water: bool,
    relevant_gas: bool,
    is_injector: bool,
    target: Number,
    low: Number,
    high: Number,
) -> tuple[bool, Number]:
    """
    Finds the bottom-hole pressure that gives a well a target tubing head pressure. Like its
    counterpart for a single well it stops at the iteration limit with the last pressure it
    tried, but reports a solve that did not converge.

    :param settings: Numbers shared by every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param row: The well's row. It must have a wellbore model.
    :param workspace: The well's perforation workspace.
    :param reference_depth: The well's bottom-hole pressure datum.
    :param relevant_oil: Whether oil counts toward the solves' total rate.
    :param relevant_water: Whether water counts toward it.
    :param relevant_gas: Whether gas counts toward it.
    :param is_injector: Whether the well is an injector.
    :param target: The target tubing head pressure.
    :param low: Lowest bottom-hole pressure to search.
    :param high: Highest bottom-hole pressure to search.
    :returns: Whether every solve converged, and the bottom-hole pressure.
    """
    bracket = make_bracket(low=low, high=high)
    pressure = 0.5 * (low + high)
    for _ in range(settings.max_bisections):
        pressure = get_trial_pressure(bracket=bracket)
        result = solve_at(
            settings=settings,
            wellbores=wellbores,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            reference_pressure=pressure,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
        )
        if not result.converged:
            return False, pressure
        value = thp_at(
            wellbores=wellbores,
            surface_samples=surface_samples,
            row=row,
            reference_depth=reference_depth,
            reference_pressure=pressure,
            rates=PhaseValues(
                oil=float(result.oil_rate),
                water=float(result.water_rate),
                gas=float(result.gas_rate),
            ),
            is_injector=is_injector,
        )
        gap = value - target
        if abs(gap) <= settings.tolerance * max(abs(target), 1.0):
            break
        bracket = narrow_bracket(
            bracket=bracket, trial=pressure, gap=gap, increases_with_pressure=True
        )
    return True, pressure


@numba.njit(cache=True)
def get_quantity_phases(quantity: Integer) -> tuple[bool, bool, bool]:
    """
    Returns which phases a rate quantity or a producer's rate control mode sums over.

    :param quantity: `RateQuantityTag` or `ProducerControlModeTag` rate mode, which share values.
    :returns: Whether oil, water and gas count.
    """
    if quantity == 0:
        return True, False, False
    if quantity == 1:
        return False, True, False
    if quantity == 2:
        return False, False, True
    if quantity == 3:
        return True, True, False
    return True, True, True


@numba.njit(cache=True)
def get_injected_phases(phase: Integer) -> tuple[bool, bool, bool]:
    """
    Returns which phase an injector's rate counts.

    :param phase: `FluidPhaseTag` of the injected phase.
    :returns: Whether oil, water and gas count.
    """
    return phase == 0, phase == 1, phase == 2


@numba.njit(cache=True)
def resolve_well(
    row: Integer,
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    fluids: ConnectionFluids,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
) -> Integer:
    """
    Resolves one well that is fully open and under BHP or rate control, as `resolve_well_control`
    does, and writes the result into `outputs`.

    :param row: The well's row.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param fluids: Stacked reservoir conditions at the connections of every well in the pass.
    :param outputs: Where the result is written.
    :param settings: Numbers shared by every well.
    :returns: `RESOLVED`, or `FAILED` if a solve did not converge.
    """
    start = inputs.perforation_offsets[row]
    stop = inputs.perforation_offsets[row + 1]
    fluid_start = inputs.fluid_starts[row]
    cell = slice_connection_fluids(
        fluids=fluids,
        start=fluid_start,
        stop=fluid_start + (stop - start),
    )
    static_well_indices = inputs.well_indices[start:stop]
    working_well_indices = outputs.well_index_scratch[start:stop]
    working_well_indices[:] = static_well_indices
    connection_gas_rates = outputs.connection_gas_rates[start:stop]
    connection_gas_rates[:] = 0.0
    workspace = PerforationWorkspace(
        well_indices=working_well_indices,  # type: ignore[arg-type]
        static_well_indices=static_well_indices,  # type: ignore[arg-type]
        connection_conductivities=inputs.connection_conductivities[start:stop],  # type: ignore[arg-type]
        d_factor=inputs.d_factors[row],
        allows_crossflow=inputs.crossflow_flags[row] == 1,
        connection_fluids=cell,
        representative_depths=inputs.representative_depths[start:stop],  # type: ignore[arg-type]
        representative_measured_depths=inputs.representative_measured_depths[start:stop],  # type: ignore[arg-type]
        reference_measured_depth=inputs.reference_measured_depths[row],  # type: ignore[arg-type]
        inclinations_from_vertical=inputs.inclinations_from_vertical[start:stop],  # type: ignore[arg-type]
        connection_pressures=outputs.connection_pressures[start:stop],  # type: ignore[arg-type]
        connection_oil_rates=outputs.connection_oil_rates[start:stop],  # type: ignore[arg-type]
        connection_water_rates=outputs.connection_water_rates[start:stop],  # type: ignore[arg-type]
        connection_gas_rates=connection_gas_rates,  # type: ignore[arg-type]
        dissolved_gas_ratios=cell.solution_gas_oil_ratios,
        vaporized_oil_ratios=cell.vaporized_oil_gas_ratios,
        stb_to_volume_factor=settings.stb_to_volume_factor,
    )
    reference_depth = inputs.reference_depths[row]
    is_injector = inputs.well_kinds[row] == INJECTOR_KIND
    mode = inputs.control_modes[row]

    highest_cell_pressure = cell.pressures.max()
    if is_injector:
        min_pressure = cell.pressures.min()
        max_pressure = settings.injector_bracket_multiplier * highest_cell_pressure
        relevant_oil, relevant_water, relevant_gas = get_injected_phases(
            phase=inputs.injected_phases[row],
        )
    else:
        min_pressure = settings.producer_bhp_floor
        max_pressure = highest_cell_pressure
        relevant_oil, relevant_water, relevant_gas = True, True, True

    # The phases the well is solved for once its BHP is known, which are the ones its limits are
    # applied under too.
    if is_injector and mode != INJECTOR_BHP:
        target_oil, target_water, target_gas = relevant_oil, relevant_water, relevant_gas
        reservoir_target = mode == INJECTOR_RESERVOIR_RATE
    elif is_injector:
        target_oil, target_water, target_gas = relevant_oil, relevant_water, relevant_gas
        reservoir_target = False
    else:
        target_oil, target_water, target_gas = get_quantity_phases(
            quantity=mode,
        )
        reservoir_target = mode == PRODUCER_RESERVOIR_RATE

    if (is_injector and mode == INJECTOR_BHP) or (not is_injector and mode == PRODUCER_BHP):
        bhp = inputs.target_bhps[row]
    elif (is_injector and mode == INJECTOR_THP) or (not is_injector and mode == PRODUCER_THP):
        thp_converged, bhp = bisect_thp(
            settings=settings,
            wellbores=wellbores,
            surface_samples=surface_samples,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
            target=inputs.target_thps[row],
            low=min_pressure,
            high=max_pressure,
        )
        if not thp_converged:
            return FAILED
    else:
        bisected = bisect_at(
            settings=settings,
            wellbores=wellbores,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            relevant_oil=target_oil,
            relevant_water=target_water,
            relevant_gas=target_gas,
            is_injector=is_injector,
            target=inputs.target_rates[row],
            low=min_pressure,
            high=max_pressure,
            reservoir_condition=reservoir_target,
        )
        if not bisected.result.converged:
            return FAILED
        bhp = bisected.bhp

    result = solve_at(
        settings=settings,
        wellbores=wellbores,
        row=row,
        workspace=workspace,
        reference_depth=reference_depth,
        reference_pressure=bhp,
        relevant_oil=relevant_oil,
        relevant_water=relevant_water,
        relevant_gas=relevant_gas,
        is_injector=is_injector,
    )
    if not result.converged:
        return FAILED

    rates = PhaseValues(oil=result.oil_rate, water=result.water_rate, gas=result.gas_rate)
    surface_rates = PhaseValues(
        oil=result.surface_oil_rate,
        water=result.surface_water_rate,
        gas=result.surface_gas_rate,
    )

    # Limits, as `apply_limits` applies them.
    limits = CompiledLimits(
        well_offsets=inputs.limit_well_offsets,
        kinds=inputs.limit_kinds,
        quantities=inputs.limit_quantities,
        min_values=inputs.limit_min_values,
        max_values=inputs.limit_max_values,
        workover_actions=inputs.limit_workover_actions,
        end_run_flags=inputs.limit_end_run_flags,
    )
    limits_start = limits.well_offsets[row]
    limits_end = limits.well_offsets[row + 1]
    has_bound = False
    for limit_row in range(limits_start, limits_end):
        if limits.kinds[limit_row] != LIMIT_ECONOMIC:
            has_bound = True
    saved = (stop - start) if has_bound else 0
    nominal_oil = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    nominal_water = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    nominal_gas = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    nominal_pressures = np.empty(saved, dtype=outputs.connection_oil_rates.dtype)
    if has_bound:
        nominal_oil[:] = workspace.connection_oil_rates
        nominal_water[:] = workspace.connection_water_rates
        nominal_gas[:] = workspace.connection_gas_rates
        nominal_pressures[:] = workspace.connection_pressures

    governing_bhp = bhp
    governing_row = UNSET_INT
    found = False
    for limit_row in range(limits_start, limits_end):
        kind = limits.kinds[limit_row]
        if kind == LIMIT_ECONOMIC:
            continue

        bound = bhp
        violated = False
        if kind == LIMIT_BHP:
            violated, bound = find_bhp_bound(
                min_value=limits.min_values[limit_row],
                max_value=limits.max_values[limit_row],
                bhp=bhp,
                is_injector=is_injector,
            )
        elif kind == LIMIT_THP:
            current_thp = thp_at(
                wellbores=wellbores,
                surface_samples=surface_samples,
                row=row,
                reference_depth=reference_depth,
                reference_pressure=bhp,
                rates=PhaseValues(
                    oil=float(rates.oil), water=float(rates.water), gas=float(rates.gas)
                ),
                is_injector=is_injector,
            )
            if is_injector:
                limit_value = limits.max_values[limit_row]
                violated = (not math.isnan(limit_value)) and current_thp > limit_value
            else:
                limit_value = limits.min_values[limit_row]
                violated = (not math.isnan(limit_value)) and current_thp < limit_value
            if violated:
                thp_converged, bound = bisect_thp(
                    settings=settings,
                    wellbores=wellbores,
                    surface_samples=surface_samples,
                    row=row,
                    workspace=workspace,
                    reference_depth=reference_depth,
                    relevant_oil=relevant_oil,
                    relevant_water=relevant_water,
                    relevant_gas=relevant_gas,
                    is_injector=is_injector,
                    target=limit_value,
                    low=min_pressure,
                    high=max_pressure,
                )
                if not thp_converged:
                    return FAILED
        elif kind == LIMIT_RATE:
            quantity = limits.quantities[limit_row]
            limit_oil, limit_water, limit_gas = get_quantity_phases(
                quantity=quantity,
            )
            reservoir_quantity = quantity == RESERVOIR_QUANTITY
            probe = solve_at(
                settings=settings,
                wellbores=wellbores,
                row=row,
                workspace=workspace,
                reference_depth=reference_depth,
                reference_pressure=bhp,
                relevant_oil=limit_oil,
                relevant_water=limit_water,
                relevant_gas=limit_gas,
                is_injector=is_injector,
            )
            if not probe.converged:
                return FAILED

            if reservoir_quantity:
                current_rate = probe.oil_rate + probe.water_rate + probe.gas_rate
            else:
                current_rate = (
                    probe.surface_oil_rate + probe.surface_water_rate + probe.surface_gas_rate
                )

            if current_rate > limits.max_values[limit_row]:
                bisected = bisect_at(
                    settings=settings,
                    wellbores=wellbores,
                    row=row,
                    workspace=workspace,
                    reference_depth=reference_depth,
                    relevant_oil=limit_oil,
                    relevant_water=limit_water,
                    relevant_gas=limit_gas,
                    is_injector=is_injector,
                    target=limits.max_values[limit_row],
                    low=min_pressure,
                    high=max_pressure,
                    reservoir_condition=reservoir_quantity,
                )
                if not bisected.result.converged:
                    return FAILED

                bound, violated = bisected.bhp, True

        if violated:
            if not found:
                governing_bhp, governing_row, found = bound, limit_row, True
            elif is_injector and bound < governing_bhp:
                governing_bhp, governing_row = bound, limit_row
            elif (not is_injector) and bound > governing_bhp:
                governing_bhp, governing_row = bound, limit_row

    if not found:
        if has_bound:
            workspace.connection_oil_rates[:] = nominal_oil
            workspace.connection_water_rates[:] = nominal_water
            workspace.connection_gas_rates[:] = nominal_gas
            workspace.connection_pressures[:] = nominal_pressures
    else:
        bhp = governing_bhp
        result = solve_at(
            settings=settings,
            wellbores=wellbores,
            row=row,
            workspace=workspace,
            reference_depth=reference_depth,
            reference_pressure=bhp,
            relevant_oil=relevant_oil,
            relevant_water=relevant_water,
            relevant_gas=relevant_gas,
            is_injector=is_injector,
        )
        if not result.converged:
            return FAILED

        rates = PhaseValues(oil=result.oil_rate, water=result.water_rate, gas=result.gas_rate)
        surface_rates = PhaseValues(
            oil=result.surface_oil_rate,
            water=result.surface_water_rate,
            gas=result.surface_gas_rate,
        )

    economic_row = check_economic_violation(
        limits=limits,
        limits_start=limits_start,
        limits_end=limits_end,
        rates=surface_rates,
        skip_unenforced=True,
    )
    shut_in = economic_row != UNSET_INT
    if shut_in:
        governing_row = economic_row

    reported_oil, reported_water, reported_gas = rates.oil, rates.water, rates.gas
    reported_surface_oil = surface_rates.oil
    reported_surface_water = surface_rates.water
    reported_surface_gas = surface_rates.gas
    if shut_in:
        reported_oil, reported_water, reported_gas = 0.0, 0.0, 0.0
        reported_surface_oil, reported_surface_water, reported_surface_gas = 0.0, 0.0, 0.0
    elif is_injector and workspace.allows_crossflow:
        if (
            (workspace.connection_oil_rates < 0.0).any()
            or (workspace.connection_water_rates < 0.0).any()
            or (workspace.connection_gas_rates < 0.0).any()
        ):
            summed, summed_surface = sum_connection_rates(
                workspace=workspace,
                is_injector=True,
            )
            reported_oil, reported_water, reported_gas = summed.oil, summed.water, summed.gas
            reported_surface_oil = summed_surface.oil
            reported_surface_water = summed_surface.water
            reported_surface_gas = summed_surface.gas

    if inputs.reports_thp[row] == 1:
        if shut_in:
            thp_oil, thp_water, thp_gas = 0.0, 0.0, 0.0
        else:
            thp_oil, thp_water, thp_gas = rates.oil, rates.water, rates.gas

        no_flow = not (thp_oil + thp_water + thp_gas)
        if no_flow and math.isnan(surface_samples.density[row]):
            outputs.thps[row] = math.nan
        else:
            outputs.thps[row] = thp_at(
                wellbores=wellbores,
                surface_samples=surface_samples,
                row=row,
                reference_depth=reference_depth,
                reference_pressure=bhp,
                rates=PhaseValues(oil=thp_oil, water=thp_water, gas=thp_gas),
                is_injector=is_injector,
            )
    outputs.bhps[row] = bhp
    outputs.oil_rates[row] = reported_oil
    outputs.water_rates[row] = reported_water
    outputs.gas_rates[row] = reported_gas
    outputs.surface_oil_rates[row] = reported_surface_oil
    outputs.surface_water_rates[row] = reported_surface_water
    outputs.surface_gas_rates[row] = reported_surface_gas
    outputs.active_limit_rows[row] = governing_row
    outputs.economic_shutins[row] = 1 if shut_in else 0
    if shut_in:
        workspace.connection_oil_rates[:] = 0.0
        workspace.connection_water_rates[:] = 0.0
        workspace.connection_gas_rates[:] = 0.0
    return RESOLVED


@numba.njit(cache=True)
def unown_inputs(inputs: CompiledWellInputs) -> CompiledWellInputs:
    """
    Returns the arrays a compiled pass reads about every well, each as a view that has no reference count, so that nothing the compiled loop
    does with them changes the count of an array that every thread shares.

    :param inputs: The arrays.
    :returns: The same arrays as views.
    """
    return CompiledWellInputs(
        perforation_offsets=as_unowned(array=inputs.perforation_offsets),
        well_indices=as_unowned(array=inputs.well_indices),
        representative_depths=as_unowned(array=inputs.representative_depths),
        representative_measured_depths=as_unowned(array=inputs.representative_measured_depths),
        inclinations_from_vertical=as_unowned(array=inputs.inclinations_from_vertical),
        connection_conductivities=as_unowned(array=inputs.connection_conductivities),
        reference_depths=as_unowned(array=inputs.reference_depths),
        reference_measured_depths=as_unowned(array=inputs.reference_measured_depths),
        d_factors=as_unowned(array=inputs.d_factors),
        crossflow_flags=as_unowned(array=inputs.crossflow_flags),
        well_kinds=as_unowned(array=inputs.well_kinds),
        injected_phases=as_unowned(array=inputs.injected_phases),
        control_modes=as_unowned(array=inputs.control_modes),
        target_rates=as_unowned(array=inputs.target_rates),
        target_bhps=as_unowned(array=inputs.target_bhps),
        target_thps=as_unowned(array=inputs.target_thps),
        reports_thp=as_unowned(array=inputs.reports_thp),
        limit_well_offsets=as_unowned(array=inputs.limit_well_offsets),
        limit_kinds=as_unowned(array=inputs.limit_kinds),
        limit_quantities=as_unowned(array=inputs.limit_quantities),
        limit_min_values=as_unowned(array=inputs.limit_min_values),
        limit_max_values=as_unowned(array=inputs.limit_max_values),
        limit_workover_actions=as_unowned(array=inputs.limit_workover_actions),
        limit_end_run_flags=as_unowned(array=inputs.limit_end_run_flags),
        fluid_starts=as_unowned(array=inputs.fluid_starts),
    )


@numba.njit(cache=True)
def unown_outputs(outputs: CompiledWellOutputs) -> CompiledWellOutputs:
    """
    Returns the arrays a compiled pass writes, each as a view that has no reference count, so that nothing the compiled loop
    does with them changes the count of an array that every thread shares.

    :param outputs: The arrays.
    :returns: The same arrays as views.
    """
    return CompiledWellOutputs(
        bhps=as_unowned(array=outputs.bhps),
        oil_rates=as_unowned(array=outputs.oil_rates),
        water_rates=as_unowned(array=outputs.water_rates),
        gas_rates=as_unowned(array=outputs.gas_rates),
        surface_oil_rates=as_unowned(array=outputs.surface_oil_rates),
        surface_water_rates=as_unowned(array=outputs.surface_water_rates),
        surface_gas_rates=as_unowned(array=outputs.surface_gas_rates),
        thps=as_unowned(array=outputs.thps),
        active_limit_rows=as_unowned(array=outputs.active_limit_rows),
        economic_shutins=as_unowned(array=outputs.economic_shutins),
        connection_pressures=as_unowned(array=outputs.connection_pressures),
        connection_oil_rates=as_unowned(array=outputs.connection_oil_rates),
        connection_water_rates=as_unowned(array=outputs.connection_water_rates),
        connection_gas_rates=as_unowned(array=outputs.connection_gas_rates),
        well_index_scratch=as_unowned(array=outputs.well_index_scratch),
    )


@numba.njit(cache=True)
def unown_wellbores(wellbores: CompiledWellbores) -> CompiledWellbores:
    """
    Returns the hydraulics correlation arrays of every well, each as a view that has no reference count, so that nothing the compiled loop
    does with them changes the count of an array that every thread shares.

    :param wellbores: The arrays.
    :returns: The same arrays as views.
    """
    return CompiledWellbores(
        tags=as_unowned(array=wellbores.tags),
        indices=as_unowned(array=wellbores.indices),
        unit_scales=as_unowned(array=wellbores.unit_scales),
        homogeneous=as_unowned(array=wellbores.homogeneous),
        beggs_and_brill=as_unowned(array=wellbores.beggs_and_brill),
        hagedorn_brown=as_unowned(array=wellbores.hagedorn_brown),
        gray=as_unowned(array=wellbores.gray),
        woldesemayat_ghajar=as_unowned(array=wellbores.woldesemayat_ghajar),
    )


@numba.njit(cache=True)
def unown_surface_samples(samples: CompiledSurfaceSamples) -> CompiledSurfaceSamples:
    """
    Returns the surface sample arrays of every well, each as a view that has no reference count, so that nothing the compiled loop
    does with them changes the count of an array that every thread shares.

    :param samples: The arrays.
    :returns: The same arrays as views.
    """
    return CompiledSurfaceSamples(
        density=as_unowned(array=samples.density),
        viscosity=as_unowned(array=samples.viscosity),
        oil_density=as_unowned(array=samples.oil_density),
        water_density=as_unowned(array=samples.water_density),
        gas_density=as_unowned(array=samples.gas_density),
        oil_viscosity=as_unowned(array=samples.oil_viscosity),
        water_viscosity=as_unowned(array=samples.water_viscosity),
        gas_viscosity=as_unowned(array=samples.gas_viscosity),
        gas_liquid_surface_tension=as_unowned(array=samples.gas_liquid_surface_tension),
    )


@numba.njit(cache=True)
def unown_fluids(fluids: ConnectionFluids) -> ConnectionFluids:
    """
    Returns the stacked connection fluid arrays, each as a view that has no reference count, so that nothing the compiled loop
    does with them changes the count of an array that every thread shares.

    :param fluids: The arrays.
    :returns: The same arrays as views.
    """
    return ConnectionFluids(
        pressures=as_unowned(array=fluids.pressures),
        gas_liquid_surface_tensions=as_unowned(array=fluids.gas_liquid_surface_tensions),
        oil_densities=as_unowned(array=fluids.oil_densities),
        water_densities=as_unowned(array=fluids.water_densities),
        gas_densities=as_unowned(array=fluids.gas_densities),
        oil_viscosities=as_unowned(array=fluids.oil_viscosities),
        water_viscosities=as_unowned(array=fluids.water_viscosities),
        gas_viscosities=as_unowned(array=fluids.gas_viscosities),
        oil_saturations=as_unowned(array=fluids.oil_saturations),
        water_saturations=as_unowned(array=fluids.water_saturations),
        gas_saturations=as_unowned(array=fluids.gas_saturations),
        oil_mobilities=as_unowned(array=fluids.oil_mobilities),
        water_mobilities=as_unowned(array=fluids.water_mobilities),
        gas_mobilities=as_unowned(array=fluids.gas_mobilities),
        oil_formation_volume_factors=as_unowned(array=fluids.oil_formation_volume_factors),
        water_formation_volume_factors=as_unowned(array=fluids.water_formation_volume_factors),
        gas_formation_volume_factors=as_unowned(array=fluids.gas_formation_volume_factors),
        solution_gas_oil_ratios=as_unowned(array=fluids.solution_gas_oil_ratios),
        vaporized_oil_gas_ratios=as_unowned(array=fluids.vaporized_oil_gas_ratios),
    )


@numba.njit(cache=True, parallel=True, nogil=True)
def resolve_wells_across_threads(
    rows: IntArray[OneDimension],
    resolutions: IntArray[OneDimension],
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    fluids: ConnectionFluids,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
) -> None:
    """
    Resolves the wells in `rows`, in parallel, each as `resolve_well` does.

    :param rows: The rows of the wells to resolve.
    :param resolutions: Per well, receives `RESOLVED` or `FAILED` for each well in `rows`.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param fluids: Stacked reservoir conditions at the connections of those wells.
    :param outputs: Where the results are written.
    :param settings: Numbers shared by every well.
    """
    for index in numba.prange(len(rows)):
        row = rows[index]
        resolutions[row] = resolve_well(
            row=row,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            fluids=fluids,
            outputs=outputs,
            settings=settings,
        )


@numba.njit(cache=True, nogil=True)
def resolve_wells_kernel(
    rows: IntArray[OneDimension],
    resolutions: IntArray[OneDimension],
    inputs: CompiledWellInputs,
    wellbores: CompiledWellbores,
    surface_samples: CompiledSurfaceSamples,
    fluids: ConnectionFluids,
    outputs: CompiledWellOutputs,
    settings: CompiledSettings,
) -> None:
    """
    Resolves the wells in `rows`, in parallel, each as `resolve_well` does.

    Every array is handed to the loop as a view with no reference count. Compiled code changes an
    array's count each time it copies or passes the array on, and a slice shares the count of the
    array it was cut from, so threads that all slice the same arrays would otherwise all update
    the same few counts.

    :param rows: The rows of the wells to resolve.
    :param resolutions: Per well, receives `RESOLVED` or `FAILED` for each well in `rows`.
    :param inputs: What is read about every well.
    :param wellbores: The correlation of every well.
    :param surface_samples: The surface samples of every well.
    :param fluids: Stacked reservoir conditions at the connections of those wells.
    :param outputs: Where the results are written.
    :param settings: Numbers shared by every well.
    """
    resolve_wells_across_threads(
        rows=as_unowned(array=rows),
        resolutions=as_unowned(array=resolutions),
        inputs=unown_inputs(inputs=inputs),
        wellbores=unown_wellbores(wellbores=wellbores),
        surface_samples=unown_surface_samples(samples=surface_samples),
        fluids=unown_fluids(fluids=fluids),
        outputs=unown_outputs(outputs=outputs),
        settings=settings,
    )


def order_wells_for_threads(
    *,
    rows: IntArray[OneDimension],
    relative_costs: NumberArray[OneDimension],
    thread_count: Integer,
    chunk_size: Integer,
) -> IntArray[OneDimension]:
    """
    Orders wells so the threads that resolve them finish at about the same time.

    With dynamic scheduling a thread that finishes takes the next well, so the costliest wells go
    first. With static scheduling each thread gets one block of consecutive wells, so the wells
    are dealt out from costliest to cheapest, one to each block in turn, which gives every block
    the same mix of costs.

    :param rows: The rows of the wells to resolve.
    :param relative_costs: What resolving each of those wells costs, in any one unit.
    :param thread_count: How many threads resolve the wells.
    :param chunk_size: Wells a thread takes at a time, `0` for one block of wells per thread.
    :returns: The same rows, in the order to resolve them.
    """
    costliest_first = rows[np.argsort(-relative_costs, kind="stable")]
    if chunk_size > 0:
        return typing.cast("IntArray[OneDimension]", costliest_first)
    return typing.cast(
        "IntArray[OneDimension]",
        np.concatenate([costliest_first[block::thread_count] for block in range(thread_count)]),
    )


def build_compiled_wellbores(
    *, wellbore_models: typing.Sequence[WellBoreModel | None]
) -> CompiledWellbores:
    """
    Puts the hydraulics correlation of every well into arrays a compiled pass can index.

    :param wellbore_models: Per well, its `WellBoreModel`, or `None` for a well with none.
    :returns: The correlations as arrays.
    """
    n_wells = len(wellbore_models)
    tags = np.full(n_wells, -1, dtype=np.int64)
    indices = np.zeros(n_wells, dtype=np.int64)
    unit_scales = np.ones(n_wells, dtype=np.float64)
    options: list[list[tuple]] = [[] for _ in CORRELATION_CLASSES]
    scale_by_unit_system: dict[UnitSystem, Number] = {}
    for row, model in enumerate(wellbore_models):
        if model is None:
            continue
        tag = CORRELATION_TAGS[model.name]
        tags[row] = tag
        indices[row] = len(options[tag])
        options[tag].append(tuple(model.options))
        unit_system = model.options.unit_system
        if unit_system not in scale_by_unit_system:
            scale_by_unit_system[unit_system] = get_hydrostatic_divisor(unit_system)
        unit_scales[row] = scale_by_unit_system[unit_system]

    records = []
    for tag, correlation in enumerate(CORRELATION_CLASSES):
        annotations = correlation.__annotations__
        dtype = np.dtype([
            (name, np.int64 if annotations[name] in (int, "int") else np.float64)
            for name in correlation._fields  # type: ignore[attr-defined]
        ])
        records.append(np.array(options[tag], dtype=dtype))
    return CompiledWellbores(
        tags=tags,
        indices=indices,
        unit_scales=unit_scales,
        homogeneous=records[HOMOGENEOUS],
        beggs_and_brill=records[BEGGS_AND_BRILL],
        hagedorn_brown=records[HAGEDORN_BROWN],
        gray=records[GRAY],
        woldesemayat_ghajar=records[WOLDESEMAYAT_GHAJAR],
    )


def build_compiled_surface_samples(
    *, samples: typing.Sequence[SurfaceSample | None]
) -> CompiledSurfaceSamples:
    """
    Puts the surface sample of every well into arrays a compiled pass can index.

    :param samples: Per well, its `SurfaceSample`, or `None` for a well with none.
    :returns: The samples as arrays, `NaN` for a well with none.
    """
    n_wells = len(samples)
    columns = np.full((9, n_wells), np.nan, dtype=np.float64)
    for row, sample in enumerate(samples):
        if sample is None:
            continue
        columns[:, row] = (
            sample.density,
            sample.viscosity,
            sample.phase_densities.oil,
            sample.phase_densities.water,
            sample.phase_densities.gas,
            sample.phase_viscosities.oil,
            sample.phase_viscosities.water,
            sample.phase_viscosities.gas,
            sample.gas_liquid_surface_tension,
        )
    return CompiledSurfaceSamples(*columns)  # type: ignore[arg-type]


def stack_connection_fluids(
    *, fluids: typing.Sequence[ConnectionFluids], dtype: np.dtype
) -> ConnectionFluids:
    """
    Joins the connection fluids of several wells into one, one well after another.

    :param fluids: The connection fluids of each well.
    :param dtype: Data type of the result.
    :returns: Connection fluids of every connection of every well.
    """
    return ConnectionFluids(
        *(
            typing.cast(
                "NumberArray[OneDimension]",
                np.concatenate([field[index] for field in fluids]).astype(dtype, copy=False),
            )
            for index in range(len(ConnectionFluids._fields))
        )
    )


def resolve_wells(
    *,
    compiled_system: CompiledWellSystem,
    workspace: WellsWorkspace,
    spec: WellControlSpec,
    get_tubing_performance: typing.Callable[[Integer], WellBoreModel | VFPTables | None],
    get_connection_fluids: typing.Callable[[Integer], ConnectionFluids],
    get_surface_sample: typing.Callable[[Integer], SurfaceSample | None] | None = None,
) -> IntArray[OneDimension]:
    """
    Resolves every well it can take in one compiled pass over all of them, in parallel, and
    reports the rows of the rest.

    A well is taken if it is in effect, fully open with every connection flowing, under BHP, rate
    or THP control, and has no VFP table or tubing fluid table. A well under THP control or with
    a THP limit is taken only if it has a wellbore model and a surface sample. Wells that are
    stopped, or whose solve does not converge, are left for `resolve_well_control`, which also
    raises the error of one that does not converge.

    :param compiled_system: The compiled well system.
    :param workspace: This run's `WellsWorkspace`, updated in place for the wells taken.
    :param spec: Solver tunables.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param get_connection_fluids: Given a well row, its flowing connections' conditions.
    :param get_surface_sample: Given a well row, its surface fluid properties, if any.
    :returns: The rows still to be resolved one at a time. Wells not in effect are not among them.
    :raises StopSimulation: If a well it resolved breached an economic limit flagged to end the
        run.
    """
    n_wells = len(compiled_system.names)
    dtype = np.dtype(get_dtype())
    in_effect = compiled_system.schedule_statuses != 0
    if not spec.use_compiled_resolution or workspace.bhps.dtype != dtype:
        return typing.cast("IntArray[OneDimension]", np.flatnonzero(in_effect))

    controls = compiled_system.controls
    perforations = compiled_system.perforations
    limits = controls.limits
    offsets = perforations.well_offsets
    is_injector = controls.well_kinds == INJECTOR_KIND

    control_modes = controls.control_modes.copy()
    target_rates = controls.target_rates.copy()
    group_modes = workspace.group_control_modes
    group_substituted = (group_modes != UNSET_INT) & (
        control_modes
        == np.where(
            is_injector, int(InjectorControlModeTag.GROUP), int(ProducerControlModeTag.GROUP)
        )
    )
    control_modes[group_substituted] = group_modes[group_substituted]
    target_rates[group_substituted] = workspace.group_target_rates[group_substituted]

    controllable = np.where(
        is_injector,
        np.isin(
            control_modes, (INJECTOR_RATE, INJECTOR_RESERVOIR_RATE, INJECTOR_BHP, INJECTOR_THP)
        ),
        np.isin(control_modes, (*PRODUCER_RATE_MODES, PRODUCER_BHP, PRODUCER_THP)),
    )
    flowing = (perforations.completion_statuses == 1) & (perforations.schedule_statuses == 1)
    flowing_total = np.concatenate(([0], np.cumsum(flowing)))
    flowing_counts = flowing_total[offsets[1:]] - flowing_total[offsets[:-1]]
    all_flowing = (flowing_counts == np.diff(offsets)) & (flowing_counts > 0)
    thp_total = np.concatenate(([0], np.cumsum(limits.kinds == int(LimitKind.THP))))
    has_thp_limit = thp_total[limits.well_offsets[1:]] != thp_total[limits.well_offsets[:-1]]
    thp_mode = (is_injector & (control_modes == INJECTOR_THP)) | (
        ~is_injector & (control_modes == PRODUCER_THP)
    )
    needs_thp = has_thp_limit | thp_mode
    candidates = np.flatnonzero(
        in_effect & (compiled_system.open_statuses == 1) & controllable & all_flowing
    )

    counts = np.diff(offsets)
    taken: list[int] = []
    wellbore_models: list[WellBoreModel | None] = [None] * n_wells
    fluids_by_well: list[ConnectionFluids] = []
    surface_sample_by_well: list[SurfaceSample | None] = [None] * n_wells
    for row in candidates.tolist():
        tubing = resolve_well_tubing(
            tubing_performance=get_tubing_performance(row),
            compiled_system=compiled_system,
            well_row=row,
        )
        wellbore = tubing.wellbore
        if tubing.vfp_table is not None or tubing.uses_tubing_fluid_table:
            continue
        if wellbore is None and spec.connection_pressure_mode == ConnectionPressureMode.HYDRAULIC:
            continue
        if wellbore is not None and wellbore.name not in CORRELATION_TAGS:
            continue
        surface_sample = get_surface_sample(row) if get_surface_sample is not None else None
        if needs_thp[row] and (wellbore is None or surface_sample is None):
            continue
        taken.append(row)
        surface_sample_by_well[row] = surface_sample
        wellbore_models[row] = wellbore
        fluids = get_connection_fluids(row)
        if len(fluids.pressures) != counts[row]:
            raise ValidationError(
                f"`resolve_wells`: `well_row` {row} has {counts[row]} flowing "
                f"connections but was given {len(fluids.pressures)} connections in "
                "`connection_fluids`. These must match 1:1."
            )
        fluids_by_well.append(fluids)
    not_taken = np.setdiff1d(np.flatnonzero(in_effect), taken, assume_unique=True)
    if not taken:
        return typing.cast("IntArray[OneDimension]", not_taken)

    fluid_starts = np.full(n_wells, -1, dtype=np.int64)
    fluid_starts[taken] = np.concatenate(([0], np.cumsum(counts[taken])[:-1]))
    inputs = CompiledWellInputs(
        perforation_offsets=offsets,
        well_indices=typing.cast(
            "NumberArray[OneDimension]", np.asarray(perforations.well_indices, dtype=dtype)
        ),
        representative_depths=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.representative_depths, dtype=dtype),
        ),
        representative_measured_depths=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.representative_measured_depths, dtype=dtype),
        ),
        inclinations_from_vertical=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.inclinations_from_vertical, dtype=dtype),
        ),
        connection_conductivities=typing.cast(
            "NumberArray[OneDimension]",
            np.asarray(perforations.connection_conductivities, dtype=dtype),
        ),
        reference_depths=compiled_system.reference_depths,
        reference_measured_depths=compiled_system.reference_measured_depths,
        d_factors=compiled_system.d_factors,
        crossflow_flags=compiled_system.crossflow_flags,
        well_kinds=controls.well_kinds,
        injected_phases=controls.injected_phases,
        control_modes=control_modes,
        target_rates=target_rates,
        target_bhps=controls.target_bhps,
        target_thps=controls.target_thps,
        reports_thp=typing.cast(
            "IntArray[OneDimension]",
            np.array(
                [
                    int(wellbore is not None and sample is not None)
                    for wellbore, sample in zip(
                        wellbore_models, surface_sample_by_well, strict=True
                    )
                ],
                dtype=np.int64,
            ),
        ),
        limit_well_offsets=limits.well_offsets,
        limit_kinds=limits.kinds,
        limit_quantities=limits.quantities,
        limit_min_values=limits.min_values,
        limit_max_values=limits.max_values,
        limit_workover_actions=limits.workover_actions,
        limit_end_run_flags=limits.end_run_flags,
        fluid_starts=fluid_starts,
    )
    outputs = CompiledWellOutputs(
        bhps=workspace.bhps,
        oil_rates=workspace.oil_rates,
        water_rates=workspace.water_rates,
        gas_rates=workspace.gas_rates,
        surface_oil_rates=workspace.surface_oil_rates,
        surface_water_rates=workspace.surface_water_rates,
        surface_gas_rates=workspace.surface_gas_rates,
        thps=workspace.thps,
        active_limit_rows=workspace.active_limit_rows,
        economic_shutins=workspace.economic_shutins,
        connection_pressures=workspace.connection_pressures,
        connection_oil_rates=workspace.connection_oil_rates,
        connection_water_rates=workspace.connection_water_rates,
        connection_gas_rates=workspace.connection_gas_rates,
        well_index_scratch=workspace.well_index_scratch,
    )
    resolutions = np.zeros(n_wells, dtype=np.int64)
    settings = CompiledSettings(
        pressure_kind=PRESSURE_HYDROSTATIC
        if spec.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC
        else PRESSURE_UNIFORM,
        radial_flow_constant=spec.radial_flow_constant,
        hydrostatic_scale=get_pressure_per_density_and_depth(spec.unit_system),
        max_iterations=spec.max_fixed_point_iterations,
        tolerance=spec.rate_convergence_tolerance,
        max_bisections=spec.max_bisection_iterations,
        producer_bhp_floor=spec.producer_bhp_floor,
        injector_bracket_multiplier=typing.cast(
            Number, np.asarray(spec.injector_bhp_bracket_multiplier, dtype=dtype)[()]
        ),
        stb_to_volume_factor=get_stb_to_volume_factor(compiled_system.unit_system),
    )
    # Wells cost very different amounts: measured per well, one under BHP control takes about
    # a quarter of what one under oil rate control takes, which takes about two thirds of what one
    # under THP control takes.
    bhp_mode = (is_injector & (control_modes == INJECTOR_BHP)) | (
        ~is_injector & (control_modes == PRODUCER_BHP)
    )
    limit_counts = np.diff(limits.well_offsets)
    relative_cost = (
        np.where(thp_mode, 11, np.where(bhp_mode, 2, 7)) + 4 * has_thp_limit + (limit_counts > 0)
    )
    taken_rows = np.asarray(taken, dtype=np.int64)
    kernel_rows = order_wells_for_threads(
        rows=taken_rows,  # type: ignore[arg-type]
        relative_costs=relative_cost[taken_rows],
        thread_count=numba.get_num_threads(),
        chunk_size=spec.parallel_chunk_size,
    )
    wellbores = build_compiled_wellbores(wellbore_models=wellbore_models)
    surface_samples = build_compiled_surface_samples(samples=surface_sample_by_well)
    stacked_fluids = stack_connection_fluids(fluids=fluids_by_well, dtype=dtype)
    previous_chunk_size = numba.set_parallel_chunksize(spec.parallel_chunk_size)
    try:
        resolve_wells_kernel(
            rows=typing.cast("IntArray[OneDimension]", kernel_rows),
            resolutions=resolutions,
            inputs=inputs,
            wellbores=wellbores,
            surface_samples=surface_samples,
            fluids=stacked_fluids,
            outputs=outputs,
            settings=settings,
        )
    finally:
        numba.set_parallel_chunksize(previous_chunk_size)

    unresolved = [row for row in taken if resolutions[row] != RESOLVED]
    for row in taken:
        if resolutions[row] == RESOLVED and outputs.economic_shutins[row]:
            if limits.end_run_flags[outputs.active_limit_rows[row]]:
                raise StopSimulation(
                    f"Well {compiled_system.names[row]!r} breached an economic limit "
                    "flagged to end the run."
                )
    return typing.cast(
        "IntArray[OneDimension]",
        np.union1d(not_taken, np.asarray(unresolved, dtype=np.int64)),
    )
