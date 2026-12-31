"""
The arrays a compiled pass reads and writes, and the builders that fill them.
"""

import typing

import numba
import numpy as np

from bores.constants import c
from bores.simulation.runspec.options.wells import WellSolveOptions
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
from bores.wells.hydraulics.base import (
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
    get_gravitational_acceleration,
    get_hydrostatic_divisor,
)
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable, get_stb_to_volume_factor
from bores.wells.hydraulics.vfp import VFPGrid, VFPTable
from bores.wells.resolution.controls import (
    BEGGS_AND_BRILL,
    CORRELATION_CLASSES,
    CORRELATION_TAGS,
    GRAY,
    HAGEDORN_BROWN,
    HOMOGENEOUS,
    WOLDESEMAYAT_GHAJAR,
)
from bores.wells.runtime.compile import CompiledWellSystem
from bores.wells.runtime.workspace import WellsWorkspace

WEIGHT_COLUMNS = 3
"""How many phases a well's surface rate weights count: oil, water and gas."""


class CompiledSettings(typing.NamedTuple):
    """Numbers shared by every well in a compiled pass."""

    radial_flow_constant: Number
    """Multiplies a well index, a mobility and a drawdown to give a reservoir-condition rate."""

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

    unit_weights: NumberArray[OneDimension]
    """
    Three ones, the surface rate weights of a stopped producer, whose every component counts. One
    array serves every well.
    """

    rate_warning_tolerance: Number
    """How far, relative to its target, a well's rate may be before a notice is raised."""

    thp_warning_tolerance: Number
    """How far, relative to its target, a well's tubing head pressure may be before a notice is raised."""

    every_thp: Boolean
    """Whether the derivatives of the tubing head pressure are computed for every well that has one."""

    relative_step: Number
    """Relative size of the step finite differences take through the wellbore correlation."""

    warm_rate_trials: Integer
    """The most solves a rate search that starts at the last pressure may make before it gives up."""

    warm_rate_tolerance: Number
    """The widest relative band a rate found from the last pressure may be off its target."""

    bracket_closure_tolerance: Number
    """Relative width of a bracket at which a search for a reference pressure stops."""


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

    available: IntArray[OneDimension]
    """Per well, `1` if the well was given a sample, `0` if it has none."""


class CompiledTubingFluidTables(typing.NamedTuple):
    """
    The tubing fluid tables in use, one after another, and which well uses which. Each array field
    of `TubingFluidTable` is joined across the tables, so that the table `index` is the slice
    `offsets[index]` up to `offsets[index + 1]` of every one of them. The fields are flat, not
    tuples of tuples, because a parallel kernel cannot take those.
    """

    well_indices: IntArray[OneDimension]
    """Per well, the position of its table among them, or `-1` for a well whose tubing has none."""

    pressures_from_table: IntArray[OneDimension]
    """Per well, `1` if its connection pressures are found with the fluids of its table."""

    offsets: IntArray[OneDimension]
    """Per table, where its pressures start in the joined arrays. One extra entry."""

    pressures: NumberArray[OneDimension]
    """The pressures of the tables, joined."""

    oil_formation_volume_factors: NumberArray[OneDimension]
    """The saturated oil formation volume factors of the tables, joined."""

    water_formation_volume_factors: NumberArray[OneDimension]
    """The water formation volume factors of the tables, joined."""

    gas_formation_volume_factors: NumberArray[OneDimension]
    """The gas formation volume factors of the tables, joined."""

    solution_gas_oil_ratios: NumberArray[OneDimension]
    """The saturated solution gas-oil ratios of the tables, joined."""

    oil_densities: NumberArray[OneDimension]
    """The saturated oil densities of the tables, joined."""

    water_densities: NumberArray[OneDimension]
    """The water densities of the tables, joined."""

    gas_densities: NumberArray[OneDimension]
    """The gas densities of the tables, joined."""

    oil_viscosities: NumberArray[OneDimension]
    """The saturated oil viscosities of the tables, joined."""

    water_viscosities: NumberArray[OneDimension]
    """The water viscosities of the tables, joined."""

    gas_viscosities: NumberArray[OneDimension]
    """The gas viscosities of the tables, joined."""

    gas_liquid_surface_tensions: NumberArray[OneDimension]
    """The gas-liquid surface tensions of the tables, joined."""

    vaporized_oil_gas_ratios: NumberArray[OneDimension]
    """The saturated vaporized oil-gas ratios of the tables, joined."""

    solution_gas_water_ratios: NumberArray[OneDimension]
    """The gas solubilities in water of the tables, joined."""

    vaporized_water_gas_ratios: NumberArray[OneDimension]
    """The saturated vaporized water-gas ratios of the tables, joined."""

    oil_density_compressibilities: NumberArray[OneDimension]
    """The oil density compressibilities of the tables, joined."""

    oil_formation_volume_factor_compressibilities: NumberArray[OneDimension]
    """The oil formation volume factor compressibilities of the tables, joined."""

    oil_viscosity_pressure_coefficients: NumberArray[OneDimension]
    """The oil viscosity pressure coefficients of the tables, joined."""

    highest_bubble_point_pressures: NumberArray[OneDimension]
    """Per table, the highest bubble point pressure its saturated oil columns reach."""

    oil_surface_densities: NumberArray[OneDimension]
    """Per table, the density of the oil at surface conditions."""

    gas_surface_densities: NumberArray[OneDimension]
    """Per table, the density of the gas at surface conditions."""

    water_surface_densities: NumberArray[OneDimension]
    """Per table, the density of the water at surface conditions."""

    stb_to_volume_factors: NumberArray[OneDimension]
    """Per table, the volume of one stock-tank barrel in the volume unit of wellbore rates."""

    segment_counts: IntArray[OneDimension]
    """Per table, the number of equal segments the tubing is divided into."""

    unit_system_tags: IntArray[OneDimension]
    """Per table, the tag of its unit system."""


class CompiledVFPTables(typing.NamedTuple):
    """
    The VFP tables in use, one after another, and which well uses which. The axes of every table
    are joined, and so are their bottom-hole pressures, so that table `index` is the slice
    `axis_offsets[index, axis]` up to `axis_offsets[index + 1, axis]` of an axis, and its
    bottom-hole pressures are the slice of `bhps` from `bhp_offsets[index]`, in the shape its axes
    give.
    """

    well_indices: IntArray[OneDimension]
    """Per well, the position of its table among them, or `-1` for a well with none."""

    well_artificial_lift_quantities: NumberArray[OneDimension]
    """Per well, the artificial lift quantity it operates at."""

    flow_rates: NumberArray[OneDimension]
    """The flow rate axes, joined."""

    thps: NumberArray[OneDimension]
    """The tubing head pressure axes, joined."""

    water_fractions: NumberArray[OneDimension]
    """The water fraction axes, joined."""

    gas_fractions: NumberArray[OneDimension]
    """The gas fraction axes, joined."""

    artificial_lift_quantities: NumberArray[OneDimension]
    """The artificial lift quantity axes, joined."""

    axis_offsets: IntArray[TwoDimensions]
    """
    Shape `(tables + 1, 5)`. Where each table's axes start in the joined axes, in the order
    flow rate, tubing head pressure, water fraction, gas fraction and artificial lift quantity.
    """

    bhps: NumberArray[OneDimension]
    """The bottom-hole pressures of the tables, each flattened as `VFPGrid.bhps` is shaped, joined."""

    bhp_offsets: IntArray[OneDimension]
    """Per table, where its bottom-hole pressures start in `bhps`. One extra entry."""

    in_single_precision: IntArray[OneDimension]
    """Per table, `1` if it is in single precision."""

    is_injector: IntArray[OneDimension]
    """Per table, `1` if it is an injector table."""

    flow_type_codes: IntArray[OneDimension]
    """Per table, what its flow axis measures."""

    water_fraction_type_codes: IntArray[OneDimension]
    """Per table, what its water axis measures."""

    gas_fraction_type_codes: IntArray[OneDimension]
    """Per table, what its gas axis measures."""

    datum_depths: NumberArray[OneDimension]
    """Per table, the depth its bottom-hole pressures refer to."""

    gravities: NumberArray[OneDimension]
    """Per table, standard gravity in the table's length and time units."""

    hydrostatic_divisors: NumberArray[OneDimension]
    """Per table, the divisor that turns density times gravity times length into its pressure unit."""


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

    connection_conductivities: NumberArray[OneDimension]
    """Per flowing connection, the part of its well index that skin and non-Darcy flow do not change."""

    d_coefficients: NumberArray[OneDimension]
    """Per flowing connection, its correlation of non-Darcy skin, `NaN` for none."""

    injectivity_pressures: NumberArray[OneDimension]
    """Per flowing connection, the pressure above which its factor grows, `NaN` for none."""

    injectivity_gradients: NumberArray[OneDimension]
    """Per flowing connection, how fast its multiplier grows above that pressure."""

    injectivity_modes: IntArray[OneDimension]
    """Per flowing connection, its `InjectivityModeTag`."""

    injectivity_peaks: NumberArray[OneDimension]
    """Per flowing connection, the largest multiplier it has had."""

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

    open_statuses: IntArray[OneDimension]
    """Per well, its open status: `1` open, `0` shut, `2` stopped."""

    control_modes: IntArray[OneDimension]
    """Per well, the control mode tag it is resolved under now."""

    needs_thp: IntArray[OneDimension]
    """Per well, `1` if its control or one of its limits is a tubing head pressure."""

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

    statuses: IntArray[OneDimension]
    """Per well, what the pass did with it: a code of `bores.wells.resolution.status`."""

    notices: IntArray[OneDimension]
    """Per well, bit flags of what the pass has to tell the user about it."""

    failure_places: IntArray[OneDimension]
    """Per well, the connection or limit row a failure was found at, `-1` for none."""

    failure_details: NumberArray[TwoDimensions]
    """Per well, the numbers that explain a failure."""


class CompiledScratch(typing.NamedTuple):
    """
    The buffers a pass works in, one slice per well, sized by the wells' flowing connections once
    for as long as the layout of the connections stays the same. A well writes only its own slice,
    so the wells share no memory and a pass allocates nothing.
    """

    well_indices: NumberArray[OneDimension]
    """Per flowing connection, the well index the non-Darcy correction works on."""

    connection_pressures: NumberArray[OneDimension]
    """Per flowing connection, the pressure of the solve in progress."""

    connection_oil_rates: NumberArray[OneDimension]
    """Per flowing connection, the oil rate of the solve in progress."""

    connection_water_rates: NumberArray[OneDimension]
    """Per flowing connection, the water rate of the solve in progress."""

    connection_gas_rates: NumberArray[OneDimension]
    """Per flowing connection, the gas rate of the solve in progress."""

    nominal_pressures: NumberArray[OneDimension]
    """Per flowing connection, the pressure of the nominal solve, kept while limits are tried."""

    nominal_oil_rates: NumberArray[OneDimension]
    """Per flowing connection, the oil rate of the nominal solve."""

    nominal_water_rates: NumberArray[OneDimension]
    """Per flowing connection, the water rate of the nominal solve."""

    nominal_gas_rates: NumberArray[OneDimension]
    """Per flowing connection, the gas rate of the nominal solve."""


@numba.njit(cache=True, error_model="numpy")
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
        vaporized_water_gas_ratios=fluids.vaporized_water_gas_ratios[start:stop],  # type: ignore[arg-type]
    )


def build_compiled_fluid_tables(
    *,
    wellbore_models: typing.Sequence[WellBoreModel | None],
    column_fluids: typing.Sequence[TubingFluidTable | None] | None = None,
) -> CompiledTubingFluidTables:
    """
    Joins the tubing fluid tables of wells into the arrays a compiled pass indexes.

    :param wellbore_models: Per well, its `WellBoreModel`, or `None` for a well with none.
    :param column_fluids: Per well, the fluids its hydrostatic column is weighed with, read for a
        well that has no `WellBoreModel`. `None` for no such fluids.
    :returns: The tables, each once, and which well uses which.
    """
    n_wells = len(wellbore_models)
    tables: list[TubingFluidTable] = []
    well_indices = np.full(n_wells, -1, dtype=np.int64)
    pressures_from_table = np.zeros(n_wells, dtype=np.int64)
    position_by_id: dict[int, int] = {}
    for row, model in enumerate(wellbore_models):
        if model is not None:
            table = model.tubing_fluid_table
        else:
            table = None if column_fluids is None else column_fluids[row]
        if table is None:
            continue
        if id(table) not in position_by_id:
            position_by_id[id(table)] = len(tables)
            tables.append(table)
        well_indices[row] = position_by_id[id(table)]
        pressures_from_table[row] = int(model is None or model.use_tubing_fluid_table)

    offsets = np.concatenate(([0], np.cumsum([len(table.pressures) for table in tables]))).astype(
        np.int64
    )

    def join(name: str) -> NumberArray[OneDimension]:
        if not tables:
            return np.empty(0, dtype=np.float64)  # type: ignore[return-value]
        return np.concatenate([
            np.asarray(getattr(table, name), dtype=np.float64) for table in tables
        ])  # type: ignore[return-value]

    def column(name: str, dtype: type) -> NumberArray[OneDimension]:
        return np.array([getattr(table, name) for table in tables], dtype=dtype)  # type: ignore[return-value]

    return CompiledTubingFluidTables(
        well_indices=well_indices,  # type: ignore[arg-type]
        pressures_from_table=pressures_from_table,  # type: ignore[arg-type]
        offsets=offsets,  # type: ignore[arg-type]
        pressures=join("pressures"),
        oil_formation_volume_factors=join("oil_formation_volume_factors"),
        water_formation_volume_factors=join("water_formation_volume_factors"),
        gas_formation_volume_factors=join("gas_formation_volume_factors"),
        solution_gas_oil_ratios=join("solution_gas_oil_ratios"),
        oil_densities=join("oil_densities"),
        water_densities=join("water_densities"),
        gas_densities=join("gas_densities"),
        oil_viscosities=join("oil_viscosities"),
        water_viscosities=join("water_viscosities"),
        gas_viscosities=join("gas_viscosities"),
        gas_liquid_surface_tensions=join("gas_liquid_surface_tensions"),
        vaporized_oil_gas_ratios=join("vaporized_oil_gas_ratios"),
        solution_gas_water_ratios=join("solution_gas_water_ratios"),
        vaporized_water_gas_ratios=join("vaporized_water_gas_ratios"),
        oil_density_compressibilities=join("oil_density_compressibilities"),
        oil_formation_volume_factor_compressibilities=join(
            "oil_formation_volume_factor_compressibilities"
        ),
        oil_viscosity_pressure_coefficients=join("oil_viscosity_pressure_coefficients"),
        highest_bubble_point_pressures=column("highest_bubble_point_pressure", np.float64),
        oil_surface_densities=column("oil_surface_density", np.float64),
        gas_surface_densities=column("gas_surface_density", np.float64),
        water_surface_densities=column("water_surface_density", np.float64),
        stb_to_volume_factors=column("stb_to_volume_factor", np.float64),
        segment_counts=column("segment_count", np.int64),  # type: ignore[arg-type]
        unit_system_tags=column("unit_system_tag", np.int64),  # type: ignore[arg-type]
    )


def build_compiled_vfp_tables(
    *,
    vfp_tables: typing.Sequence[VFPTable | None],
    artificial_lift_quantities: NumberArray[OneDimension],
) -> CompiledVFPTables:
    """
    Joins the VFP tables of wells into the arrays a compiled pass indexes.

    :param vfp_tables: Per well, its `VFPTable`, or `None` for a well with none.
    :param artificial_lift_quantities: Per well, the artificial lift quantity it operates at.
    :returns: The tables, each once, which well uses which, and the lift quantity of each well.
    """
    tables: list[VFPTable] = []
    position_by_id: dict[int, int] = {}
    well_indices = np.full(len(vfp_tables), -1, dtype=np.int64)
    for row, table in enumerate(vfp_tables):
        if table is None:
            continue

        if id(table) not in position_by_id:
            position_by_id[id(table)] = len(tables)
            tables.append(table)
        well_indices[row] = position_by_id[id(table)]

    grids: list[VFPGrid] = [table.grid for table in tables]
    axis_names = (
        "flow_rates",
        "thps",
        "water_fractions",
        "gas_fractions",
        "artificial_lift_quantities",
    )
    axis_lengths = np.array(
        [[len(getattr(grid, name)) for name in axis_names] for grid in grids], dtype=np.int64
    ).reshape(len(grids), 5)
    axis_offsets = np.zeros((len(grids) + 1, 5), dtype=np.int64)
    axis_offsets[1:] = np.cumsum(axis_lengths, axis=0)
    bhp_sizes = [grid.bhps.size for grid in grids]
    bhp_offsets = np.concatenate(([0], np.cumsum(bhp_sizes))).astype(np.int64)

    def join(name: str) -> NumberArray[OneDimension]:
        if not grids:
            return np.empty(0, dtype=np.float64)  # type: ignore[return-value]
        return np.concatenate([np.ravel(getattr(grid, name)) for grid in grids]).astype(  # type: ignore[return-value]
            np.float64, copy=False
        )

    gravity_by_unit_system: dict[UnitSystem, Number] = {}
    divisor_by_unit_system: dict[UnitSystem, Number] = {}
    for table in tables:
        unit_system = table.unit_system
        if unit_system not in gravity_by_unit_system:
            gravity_by_unit_system[unit_system] = get_gravitational_acceleration(unit_system)
            divisor_by_unit_system[unit_system] = get_hydrostatic_divisor(unit_system)
    return CompiledVFPTables(
        well_indices=well_indices,  # type: ignore[arg-type]
        well_artificial_lift_quantities=np.asarray(artificial_lift_quantities, dtype=np.float64),  # type: ignore[arg-type]
        flow_rates=join("flow_rates"),
        thps=join("thps"),
        water_fractions=join("water_fractions"),
        gas_fractions=join("gas_fractions"),
        artificial_lift_quantities=join("artificial_lift_quantities"),
        axis_offsets=axis_offsets,  # type: ignore[arg-type]
        bhps=join("bhps"),
        bhp_offsets=bhp_offsets,  # type: ignore[arg-type]
        in_single_precision=np.array([grid.in_single_precision for grid in grids], dtype=np.int64),  # type: ignore[arg-type]
        is_injector=np.array([grid.is_injector for grid in grids], dtype=np.int64),  # type: ignore[arg-type]
        flow_type_codes=np.array([grid.flow_type_code for grid in grids], dtype=np.int64),  # type: ignore[arg-type]
        water_fraction_type_codes=np.array(
            [grid.water_fraction_type_code for grid in grids], dtype=np.int64
        ),  # type: ignore[arg-type]
        gas_fraction_type_codes=np.array(
            [grid.gas_fraction_type_code for grid in grids], dtype=np.int64
        ),  # type: ignore[arg-type]
        datum_depths=np.array([table.datum_depth for table in tables], dtype=np.float64),  # type: ignore[arg-type]
        gravities=np.array(
            [gravity_by_unit_system[table.unit_system] for table in tables], dtype=np.float64
        ),  # type: ignore[arg-type]
        hydrostatic_divisors=np.array(
            [divisor_by_unit_system[table.unit_system] for table in tables], dtype=np.float64
        ),  # type: ignore[arg-type]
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
            sample.densities.oil,
            sample.densities.water,
            sample.densities.gas,
            sample.viscosities.oil,
            sample.viscosities.water,
            sample.viscosities.gas,
            sample.gas_liquid_surface_tension,
        )
    available = np.array([sample is not None for sample in samples], dtype=np.int64)
    return CompiledSurfaceSamples(*columns, available)  # type: ignore[arg-type]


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


def build_scratch(*, flowing_total: Integer, dtype: np.dtype) -> CompiledScratch:
    """
    Allocates the buffers of a pass, one entry per flowing connection of every well.

    :param flowing_total: How many connections flow, over every well.
    :param dtype: The compute precision.
    :returns: The buffers, `CompiledScratch`.
    """
    return CompiledScratch(
        *(np.zeros(flowing_total, dtype=dtype) for _ in CompiledScratch._fields)
    )  # type: ignore[arg-type]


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
        statuses=workspace.statuses,
        notices=workspace.notices,
        failure_places=workspace.failure_places,
        failure_details=workspace.failure_details,
    )


def build_settings(
    *,
    compiled_system: CompiledWellSystem,
    options: WellSolveOptions,
    dtype: np.dtype,
    relaxed: Boolean = False,
    every_thp: Boolean = False,
) -> CompiledSettings:
    """
    Collects the numbers every well of a compiled pass shares.

    :param compiled_system: The compiled well system.
    :param options: Solver tunables.
    :param dtype: The compute precision.
    :param relaxed: Whether the wells are solved to the relaxed tolerance of `options` instead of the
        strict one.
    :param every_thp: Whether a derivative pass computes the derivatives of the tubing head
        pressure of every well that has one, and not only of one held to it.
    :returns: The settings.
    """
    return CompiledSettings(
        radial_flow_constant=options.radial_flow_constant,
        max_iterations=options.maximum_well_iterations,
        tolerance=(
            options.relaxed_well_convergence_tolerance
            if relaxed
            else options.well_convergence_tolerance
        ),
        max_bisections=options.maximum_well_pressure_iterations,
        producer_bhp_floor=options.producer_bhp_floor,
        injector_bracket_multiplier=typing.cast(
            Number, np.asarray(options.injector_bhp_bracket_multiplier, dtype=dtype)[()]
        ),
        stb_to_volume_factor=get_stb_to_volume_factor(compiled_system.unit_system),
        enforce_economic_limits=options.enforce_economic_limits,
        unit_weights=np.ones(  # type: ignore[arg-type]
            WEIGHT_COLUMNS, dtype=compiled_system.controls.surface_rate_weights.dtype
        ),
        rate_warning_tolerance=c.WELL_RATE_TARGET_WARNING_TOLERANCE,
        thp_warning_tolerance=c.WELL_THP_TARGET_WARNING_TOLERANCE,
        every_thp=every_thp,
        relative_step=c.WELL_DIFFERENCE_RELATIVE_STEP,
        warm_rate_trials=c.WARM_RATE_TRIALS,
        warm_rate_tolerance=c.WARM_RATE_TOLERANCE,
        bracket_closure_tolerance=c.BRACKET_CLOSURE_TOLERANCE,
    )
