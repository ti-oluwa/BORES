"""
The arrays a compiled pass reads and writes, and the builders that fill them.
"""

import typing

import numba
import numpy as np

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
from bores.wells.compile import (
    CompiledWellSystem,
)
from bores.wells.hydraulics.base import (
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
    get_hydrostatic_divisor,
)
from bores.wells.hydraulics.tubing_fluids import get_stb_to_volume_factor
from bores.wells.resolution.compiled.common import (
    BEGGS_AND_BRILL,
    CORRELATION_CLASSES,
    CORRELATION_TAGS,
    GRAY,
    HAGEDORN_BROWN,
    HOMOGENEOUS,
    HYDROSTATIC_PRESSURE,
    UNIFORM_PRESSURE,
    WOLDESEMAYAT_GHAJAR,
)
from bores.wells.resolution.spec import ConnectionPressureMode, UnitFactors, WellControlSpec
from bores.wells.workspace import (
    WellsWorkspace,
)


class CompiledSettings(typing.NamedTuple):
    """Numbers shared by every well in a compiled pass."""

    pressure_kind: Integer
    """
    How a well with no wellbore model of its own distributes pressure across its connections:
    `HYDROSTATIC_PRESSURE` or `UNIFORM_PRESSURE`.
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

    enforce_economic_limits: Boolean
    """Whether `WECON` limits are checked. When not, `economic_shutins` is left as it is."""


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

    column_scales: NumberArray[OneDimension]
    """Per well, the pressure of a column of density one and length one in its correlation."""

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

    surface_rate_weights: NumberArray[TwoDimensions]
    """Per well, what a unit of each phase's surface rate counts toward a rate target."""

    perforation_offsets: IntArray[OneDimension]
    """
    Per well, where its connections start in the system's per-connection arrays, which are the
    ones the pass writes. One extra entry.
    """

    flowing_offsets: IntArray[OneDimension]
    """
    Per well, where its flowing connections start in the per-flowing-connection arrays below. One
    extra entry.
    """

    flowing_rows: IntArray[OneDimension]
    """Per flowing connection, its row in the system's per-connection arrays."""

    well_indices: NumberArray[OneDimension]
    """Per flowing connection, its well index."""

    representative_depths: NumberArray[OneDimension]
    """Per flowing connection, its true vertical depth."""

    representative_measured_depths: NumberArray[OneDimension]
    """Per flowing connection, its measured depth."""

    inclinations_from_vertical: NumberArray[OneDimension]
    """Per flowing connection, the inclination of the wellbore from vertical there."""

    connection_conductivities: NumberArray[OneDimension]
    """Per flowing connection, the part of its well index that skin and non-Darcy flow do not change."""

    branch_indices: IntArray[OneDimension]
    """Per flowing connection, the branch it is on, `1` for the main bore."""

    branch_offsets: IntArray[OneDimension]
    """Per well, where its laterals start in the per-lateral arrays. One extra entry."""

    branch_numbers: IntArray[OneDimension]
    """Per lateral, its deck branch number."""

    branch_parents: IntArray[OneDimension]
    """Per lateral, the branch it leaves."""

    junction_measured_depths: NumberArray[OneDimension]
    """Per lateral, the measured depth on its parent at which it leaves."""

    junction_depths: NumberArray[OneDimension]
    """Per lateral, the true vertical depth at which it leaves its parent."""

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
        solution_gas_water_ratios=fluids.solution_gas_water_ratios[start:stop],  # type: ignore[arg-type]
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
    column_scales = np.zeros(n_wells, dtype=np.float64)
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
        column_scales[row] = model.options.gravitational_acceleration / unit_scales[row]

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
        column_scales=column_scales,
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
            sample.densities.oil,
            sample.densities.water,
            sample.densities.gas,
            sample.viscosities.oil,
            sample.viscosities.water,
            sample.viscosities.gas,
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


def build_well_outputs(*, workspace: WellsWorkspace) -> CompiledWellOutputs:
    """
    Points a compiled pass at the arrays of the wells workspace it writes.

    :param workspace: This run's `WellsWorkspace`.
    :returns: The outputs, which share memory with `workspace`.
    """
    return CompiledWellOutputs(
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
    )


def build_settings(
    *, compiled_system: CompiledWellSystem, spec: WellControlSpec, dtype: np.dtype
) -> CompiledSettings:
    """
    Collects the numbers every well of a compiled pass shares.

    :param compiled_system: The compiled well system.
    :param spec: Solver tunables.
    :param dtype: The compute precision.
    :returns: The settings.
    """
    return CompiledSettings(
        pressure_kind=HYDROSTATIC_PRESSURE
        if spec.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC
        else UNIFORM_PRESSURE,
        radial_flow_constant=spec.radial_flow_constant,
        hydrostatic_scale=(spec.unit_factors or UnitFactors()).get_pressure_per_density_and_depth(
            unit_system=spec.unit_system
        ),
        max_iterations=spec.max_fixed_point_iterations,
        tolerance=spec.rate_convergence_tolerance,
        max_bisections=spec.max_bisection_iterations,
        producer_bhp_floor=spec.producer_bhp_floor,
        injector_bracket_multiplier=typing.cast(
            Number, np.asarray(spec.injector_bhp_bracket_multiplier, dtype=dtype)[()]
        ),
        stb_to_volume_factor=get_stb_to_volume_factor(compiled_system.unit_system),
        enforce_economic_limits=spec.enforce_economic_limits,
    )
