"""Simulation run options/configurations, grouped by what they configure."""

import typing
import warnings
from collections.abc import Iterable

import attrs
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.deck.file import DeckFile
from bores.types import (
    Boolean,
    Integer,
    MiscibilityModel,
    Number,
    PreconditionerStr,
    SolverStr,
    UnitSystem,
)
from bores.updates import update
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = [
    "EquilibrationOptions",
    "MessageLimits",
    "ModelDimensions",
    "NewtonOptions",
    "OutputOptions",
    "PhaseOptions",
    "PhysicsOptions",
    "ReportRequest",
    "SaturationOptions",
    "StepLimitOptions",
    "get_scheduled_at_start",
    "load_dissolution_limits",
    "load_equilibration_options",
    "load_minimum_pore_volume",
    "load_model_dimensions",
    "load_output_options",
    "load_saturation_options",
]


@attrs.frozen(kw_only=True, slots=True)
class SaturationOptions:
    """
    The saturation function features of a run, which a deck switches on with `SATOPTS`.

    Held on `RunSpec.saturation_options`.
    """

    hysteresis_enabled: Boolean = False
    """
    Enable saturation hysteresis tracking for residual saturations.

    When True, residual oil and gas saturations are updated each time step
    based on the saturation reversal history of each cell (drainage vs.
    imbibition regime). This is required when using hysteresis-aware
    relative permeability or capillary pressure models (e.g. Killough,
    Land trapping) where the scanning curves depend on the maximum
    historical saturation reached in each cell.

    When False (default), residual saturations are treated as fixed rock
    properties and the hysteresis state is not updated during the
    simulation. This is appropriate for standard black-oil simulations
    without hysteresis models, and avoids the overhead of per-step
    history tracking.

    This flag should only be enabled when the configured relative
    permeability and/or capillary pressure tables implement hysteresis-
    aware scanning curves. Enabling it with non-hysteretic tables has no
    physical effect and incurs unnecessary computation.
    """

    endpoint_scaling_enabled: Boolean | None = None
    """
    Whether the saturation function end points are scaled cell by cell, so the deck's end point
    arrays (`SWL`, `SGCR`, ...) are used (`ENDSCALE`). `None` leaves it to the deck, which turns
    it on by having `ENDSCALE`; `False` or `True` overrides the deck.
    """

    directional_endpoint_scaling: Boolean = False
    """Whether end point scaling depends on the flow direction (`ENDSCALE` with `DIRECT`)."""

    irreversible_endpoint_scaling: Boolean = False
    """
    Whether directional end point scaling is irreversible, so flow in the positive and the
    negative direction of an axis each have their own end-points (`SWLX`, `SWLX-`, ...)
    (`ENDSCALE` with `IRREVERS`). It only applies with `DIRECT`. It has nothing to do with the
    imbibition end-points (`ISWL`, ...), which hysteresis reads in either case.
    """

    scale_critical_saturations: Boolean = False
    """Whether the critical saturations are scaled consistently with the other end points (`SCALECRS YES`)."""

    directional_relative_permeability: Boolean = False
    """Whether relative permeabilities depend on the flow direction (`DIRECT`)."""

    irreversible_directional_relative_permeability: Boolean = False
    """Whether the directional relative permeabilities are irreversible (`IRREVERS`)."""

    surface_tension_dependence: Boolean = False
    """Whether relative permeability and capillary pressure depend on surface tension (`SURFTENS`)."""

    unrecognized: frozenset[str] = frozenset()
    """Any other option the deck listed, upper-cased, since the options accepted depend on the simulator version."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the saturation options for deck keywords that were read but not recognized.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        if self.unrecognized:
            report.warn(
                source=self,
                message=f"These saturation options were not recognized and are ignored: {sorted(self.unrecognized)}.",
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


@attrs.frozen(kw_only=True, slots=True)
class EquilibrationOptions:
    """The optional equilibration features a deck switches on with `EQLOPTS`."""

    threshold_pressures: Boolean = False
    """Whether the deck defines pressure differences that flow between regions must exceed (`THPRES`)."""

    irreversible_threshold_pressures: Boolean = False
    """Whether a threshold pressure applies in one direction only (`IRREVERS`)."""

    quiescent_start: Boolean = False
    """Whether the initial state is adjusted so that nothing flows at the start (`QUIESC`)."""

    mobile_fluid_endpoint_correction: Boolean = False
    """Whether saturation end points are corrected so the initial fluids are mobile (`MOBILE`)."""

    unrecognized: frozenset[str] = frozenset()
    """Any other option the deck listed, upper-cased."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the equilibration options for unrecognized keywords and for options that only matter alongside another.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        if self.unrecognized:
            report.warn(
                source=self,
                message=f"These equilibration options were not recognized and are ignored: {sorted(self.unrecognized)}.",
            )
        if self.irreversible_threshold_pressures and not self.threshold_pressures:
            report.warn(
                source=self,
                message="`irreversible_threshold_pressures` has no effect while `threshold_pressures` is off.",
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


@attrs.frozen(kw_only=True, slots=True)
class ModelDimensions:
    """
    The sizes a deck declares for its own tables, regions, wells and VFP tables.

    Every field is `None` when the deck does not write the keyword it comes from. They are
    capacities reserved rather than anything a calculation needs, which is why they are
    checked against the deck (`bores.deck.dimensions`) and otherwise just carried.
    """

    saturation_tables: Integer | None = None
    """Number of saturation function regions (`TABDIMS`)."""

    pvt_tables: Integer | None = None
    """Number of PVT regions (`TABDIMS`)."""

    saturation_table_nodes: Integer | None = None
    """Most rows in a saturation function table (`TABDIMS`)."""

    pvt_pressure_nodes: Integer | None = None
    """Most pressure rows in a PVT table (`TABDIMS`)."""

    dissolved_gas_ratio_nodes: Integer | None = None
    """Most solution gas-oil ratio rows in a live oil table (`TABDIMS`)."""

    vaporized_oil_ratio_nodes: Integer | None = None
    """Most vaporized oil-gas ratio rows in a wet gas table (`TABDIMS`)."""

    equilibration_regions: Integer | None = None
    """Number of equilibration regions (`EQLDIMS`)."""

    pressure_depth_nodes: Integer | None = None
    """Most depth nodes in an equilibrium pressure table (`EQLDIMS`)."""

    ratio_depth_nodes: Integer | None = None
    """Most depth rows in a table of solution gas-oil or vaporized oil-gas ratio against depth (`EQLDIMS`)."""

    fluid_in_place_regions: Integer | None = None
    """Number of fluid-in-place regions in a region set (`REGDIMS`)."""

    fluid_in_place_region_sets: Integer | None = None
    """Number of fluid-in-place region sets, that is `FIPNUM` and the other `FIP<name>` arrays (`REGDIMS`)."""

    reservoir_regions: Integer | None = None
    """Number of independent reservoir regions (`REGDIMS`)."""

    flux_regions: Integer | None = None
    """Number of flux regions, `FLUXNUM` (`REGDIMS`)."""

    wells: Integer | None = None
    """Most wells in the model (`WELLDIMS`)."""

    connections_per_well: Integer | None = None
    """Most connections in one well (`WELLDIMS`)."""

    groups: Integer | None = None
    """Most well groups in the model (`WELLDIMS`)."""

    wells_per_group: Integer | None = None
    """Most wells or groups directly under one group (`WELLDIMS`)."""

    endpoint_depth_tables: Integer | None = None
    """Number of tables of end points against depth (`ENDSCALE`)."""

    endpoint_depth_nodes: Integer | None = None
    """Most depth nodes in a table of end points against depth (`ENDSCALE`)."""

    fault_segments: Integer | None = None
    """Most fault segments (`FAULTDIM`)."""

    multiplier_tables: Integer | None = None
    """Number of productivity index multiplier tables (`PIMTDIMS`)."""

    multiplier_table_rows: Integer | None = None
    """Most rows in a productivity index multiplier table (`PIMTDIMS`)."""

    vfp_flow_rate_values: Integer | None = None
    """Most flow rate values on a production VFP table's axis (`VFPPDIMS`)."""

    vfp_tubing_head_pressure_values: Integer | None = None
    """Most tubing head pressure values on a production VFP table's axis (`VFPPDIMS`)."""

    vfp_water_fraction_values: Integer | None = None
    """Most water fraction values on a production VFP table's axis (`VFPPDIMS`)."""

    vfp_gas_fraction_values: Integer | None = None
    """Most gas fraction values on a production VFP table's axis (`VFPPDIMS`)."""

    vfp_artificial_lift_values: Integer | None = None
    """Most artificial lift values on a production VFP table's axis (`VFPPDIMS`)."""

    production_vfp_tables: Integer | None = None
    """Number of production VFP tables (`VFPPDIMS`)."""

    injection_vfp_tables: Integer | None = None
    """Number of injection VFP tables (`VFPIDIMS`)."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the table-size hints. They are sizing hints only, so nothing extra is checked.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        return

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


DIMENSION_SOURCES: tuple[tuple[str, str, str], ...] = (
    ("TABDIMS", "num_saturation_tables", "saturation_tables"),
    ("TABDIMS", "num_pvt_tables", "pvt_tables"),
    ("TABDIMS", "max_saturation_table_nodes", "saturation_table_nodes"),
    ("TABDIMS", "max_pvt_pressure_nodes", "pvt_pressure_nodes"),
    ("TABDIMS", "max_dissolved_gas_ratio_nodes", "dissolved_gas_ratio_nodes"),
    ("TABDIMS", "max_vaporized_oil_ratio_nodes", "vaporized_oil_ratio_nodes"),
    ("EQLDIMS", "max_equilibration_regions", "equilibration_regions"),
    ("EQLDIMS", "max_pressure_depth_nodes", "pressure_depth_nodes"),
    ("EQLDIMS", "max_rs_rv_depth_nodes", "ratio_depth_nodes"),
    ("REGDIMS", "max_fluid_in_place_regions", "fluid_in_place_regions"),
    ("REGDIMS", "max_fluid_in_place_region_sets", "fluid_in_place_region_sets"),
    ("REGDIMS", "max_reservoir_regions", "reservoir_regions"),
    ("REGDIMS", "max_flux_regions", "flux_regions"),
    ("WELLDIMS", "max_wells", "wells"),
    ("WELLDIMS", "max_connections_per_well", "connections_per_well"),
    ("WELLDIMS", "max_groups", "groups"),
    ("WELLDIMS", "max_wells_per_group", "wells_per_group"),
    ("ENDSCALE", "num_endpoint_depth_tables", "endpoint_depth_tables"),
    ("ENDSCALE", "num_endpoint_depth_nodes", "endpoint_depth_nodes"),
    ("FAULTDIM", "max_fault_segments", "fault_segments"),
    ("PIMTDIMS", "max_multiplier_tables", "multiplier_tables"),
    ("PIMTDIMS", "max_multiplier_table_rows", "multiplier_table_rows"),
    ("VFPPDIMS", "max_flow_rate_values", "vfp_flow_rate_values"),
    ("VFPPDIMS", "max_tubing_head_pressure_values", "vfp_tubing_head_pressure_values"),
    ("VFPPDIMS", "max_water_fraction_values", "vfp_water_fraction_values"),
    ("VFPPDIMS", "max_gas_fraction_values", "vfp_gas_fraction_values"),
    ("VFPPDIMS", "max_artificial_lift_values", "vfp_artificial_lift_values"),
    ("VFPPDIMS", "max_production_vfp_tables", "production_vfp_tables"),
    ("VFPIDIMS", "max_injection_vfp_tables", "injection_vfp_tables"),
)
"""Where each `ModelDimensions` field comes from: the keyword, the item in its record, and the field."""


def load_saturation_options(deck_file: DeckFile) -> SaturationOptions:
    """
    Reads `SATOPTS`, `ENDSCALE` and `SCALECRS`.

    :param deck_file: The deck to read.
    :returns: The options, all off for whichever of the keywords the deck does not have.
    """
    listed = frozenset(str(option).upper() for option in deck_file.get("SATOPTS") or ())
    endpoint_scaling = deck_file.get_shared("ENDSCALE")
    critical_scaling = deck_file.get_shared("SCALECRS")
    return SaturationOptions(
        endpoint_scaling_enabled=endpoint_scaling is not None,
        directional_endpoint_scaling=bool(endpoint_scaling)
        and endpoint_scaling["directional"] == "DIRECT",
        irreversible_endpoint_scaling=bool(endpoint_scaling)
        and endpoint_scaling["reversibility"] == "IRREVERS",
        scale_critical_saturations=bool(critical_scaling) and bool(critical_scaling["enabled"]),
        hysteresis_enabled="HYSTER" in listed,
        directional_relative_permeability="DIRECT" in listed,
        irreversible_directional_relative_permeability="IRREVERS" in listed,
        surface_tension_dependence="SURFTENS" in listed,
        unrecognized=listed - {"HYSTER", "DIRECT", "IRREVERS", "SURFTENS"},
    )


def load_equilibration_options(deck_file: DeckFile) -> EquilibrationOptions:
    """
    Reads `EQLOPTS`.

    :param deck_file: The deck to read.
    :returns: The options, all off if the deck has no `EQLOPTS`.
    """
    listed = frozenset(str(option).upper() for option in deck_file.get("EQLOPTS") or ())
    return EquilibrationOptions(
        threshold_pressures="THPRES" in listed,
        irreversible_threshold_pressures="IRREVERS" in listed,
        quiescent_start="QUIESC" in listed,
        mobile_fluid_endpoint_correction="MOBILE" in listed,
        unrecognized=listed - {"THPRES", "IRREVERS", "QUIESC", "MOBILE"},
    )


def load_model_dimensions(deck_file: DeckFile) -> ModelDimensions | None:
    """
    Reads the deck's dimension keywords.

    :param deck_file: The deck to read.
    :returns: The dimensions, or `None` if the deck has none of the dimension keywords.
    """
    keywords = {keyword for keyword, _, _ in DIMENSION_SOURCES}
    if not deck_file.has_any(*keywords):
        return None
    records = {keyword: deck_file.get_shared(keyword) for keyword in keywords}
    values: dict[str, typing.Any] = {}
    for keyword, item, field in DIMENSION_SOURCES:
        record = records[keyword]
        if record is not None and record.get(item) is not None:
            values[field] = int(record[item])
    return ModelDimensions(**values)


def load_minimum_pore_volume(deck_file: DeckFile) -> Number | None:
    """
    Reads `MINPV`, the pore volume below which a cell takes no part in the flow.

    The deck gives it in reservoir volume: cubic metres (`METRIC`), reservoir barrels (`FIELD`) or
    cubic centimetres (`LAB`). It is returned in the volume unit pore volumes have here (m³, ft³
    or cm³), so the two can be compared directly.

    :param deck_file: The deck to read.
    :returns: The minimum pore volume, or `None` if the deck has no `MINPV` (the simulator's own
        default then applies).
    """
    record = deck_file.get("MINPV")
    if record is None:
        return None

    minimum = float(record["minpv"])
    if deck_file.unit_system == UnitSystem.FIELD:
        minimum *= c.BARRELS_TO_CUBIC_FEET
    return minimum


@attrs.frozen(kw_only=True, slots=True)
class NewtonOptions:
    """
    Newton-Raphson settings for the implicit solvers.

    Held on `RunSpec.newton_options`.
    """

    maximum_newton_iterations: Integer = attrs.field(
        default=10,
        validator=attrs.validators.and_(
            attrs.validators.ge(1),  # type: ignore[arg-type]
            attrs.validators.le(50),  # type: ignore[arg-type]
        ),
    )
    """Maximum Newton-Raphson non-linear iterations for implicit solvers."""

    minimum_newton_iterations: Integer = attrs.field(
        default=1,
        validator=attrs.validators.and_(
            attrs.validators.ge(0),  # type: ignore[arg-type]
            attrs.validators.le(50),  # type: ignore[arg-type]
        ),
    )
    """Newton updates a step takes before it can count as converged (`NEWTMN`). With 0, a step
    whose starting state already passes the tolerance is accepted unchanged, so the wells and the
    time-dependent terms never move the state. A step that reaches `maximum_newton_iterations`
    without converging is cut either way."""

    newton_tolerance: Number = attrs.field(
        default=1e-5,
        validator=attrs.validators.and_(
            attrs.validators.ge(100.0 * np.finfo(np.float64).eps),  # type: ignore[arg-type]
            attrs.validators.le(1e-2),  # type: ignore[arg-type]
        ),
    )
    """Relative residual tolerance for Newton convergence in implicit solvers (`CNV`)."""

    mass_balance_tolerance: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.gt(0.0)),  # type: ignore[arg-type]
    )
    """Tolerance of the mass balance error `MB`, `None` to use `newton_tolerance`. Reservoir
    simulators hold `MB` far tighter than `CNV` (`1e-7` against `1e-2`)."""

    relaxed_cnv_tolerance: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.gt(0.0)),  # type: ignore[arg-type]
    )
    """A looser `CNV` that is allowed in a small part of the pore volume, `None` for none."""

    relaxed_pore_volume_fraction: Number = attrs.field(
        default=0.03,
        validator=attrs.validators.and_(
            attrs.validators.ge(0.0),  # type: ignore[arg-type]
            attrs.validators.le(1.0),  # type: ignore[arg-type]
        ),
    )
    """The part of the pore volume whose `CNV` may be above `newton_tolerance` while it is within
    `relaxed_cnv_tolerance`."""

    maximum_newton_saturation_change: Number = attrs.field(
        default=0.2,
        validator=attrs.validators.and_(
            attrs.validators.gt(0.0),
            attrs.validators.le(1.0),
        ),
    )
    """
    The largest change of a saturation in a cell in one Newton iteration. A larger update is
    cut back to it, which keeps the upwind directions from flipping back and forth.
    """

    maximum_pressure_change_relative: Number = attrs.field(
        default=1.0,
        validator=attrs.validators.and_(
            attrs.validators.gt(0.0),
            attrs.validators.le(1.0),
        ),
    )
    """Largest pressure change of a cell in one Newton iteration, as a fraction of its pressure."""

    maximum_ratio_change_relative: Number = attrs.field(
        default=1.0,
        validator=attrs.validators.gt(0.0),
    )
    """
    Largest change of a dissolved or vaporized ratio that is an unknown, in one Newton iteration,
    as a fraction of the larger of its value and its saturated value.
    """

    linear_solver: SolverStr | Iterable[SolverStr] = "auto"
    """
    Solver(s) of the linear system of each Newton iteration (several are tried in order).
    `"direct"` is a sparse LU: exact, and the reference iterative solvers are checked against.
    `"auto"` is `"direct"` for a system of up to `direct_solve_row_limit` unknowns and BiCGSTAB
    then GMRES above it, where the cost of the sparse LU grows much faster than the unknowns.
    """

    direct_solve_row_limit: Integer = attrs.field(default=5000, validator=attrs.validators.ge(1))
    """The most unknowns (rows of the Jacobian) that `linear_solver="auto"` solves directly."""

    serial_row_limit: Integer = attrs.field(default=4096, validator=attrs.validators.ge(0))
    """
    The most rows (active cells) for which a step runs its compiled kernels on one thread. On a
    small system the cost of waking the other threads is more than a kernel takes. Zero always
    uses all of them.
    """

    use_compiled_solvers: Boolean = True
    """
    Whether a system of 3x3 blocks runs the compiled form of a solver (`"bicgstab"`, `"gmres"`,
    `"lgmres"` or `"gcrotmk"`) with the block ILU(0), when `linear_preconditioner` is
    `"block_ilu"`. It is 2 to 4 times faster than SciPy's on a small system and about 1.1 times on a
    large one (Norne), where the preconditioner dominates. `linear_solver="auto"` uses it instead
    of the direct solve for a system `direct_solve_row_limit` would solve directly, whatever the
    preconditioner, and `"bicgstab"` then `"gmres"` for a larger one. A solve that does not
    converge in `maximum_linear_iterations` (restart cycles for all but BiCGSTAB), or a system
    with an aquifer coupling or scaling, is solved by SciPy.
    """

    small_system_tolerance: Number = attrs.field(default=1e-6, validator=attrs.validators.gt(0.0))
    """
    The relative residual the compiled solve of a small system (one `linear_solver="auto"` would
    solve directly) reaches. It does not follow the forcing term
    (`linear_tolerance`): a loose solve costs more Newton iterations and rejected steps than it
    saves in the solve itself.
    """

    reuse_factorization: Boolean = False
    """
    Whether the compiled solves of one Newton loop keep the block ILU(0) of an iteration and
    precondition the next iterations' matrices with it, instead of factoring each. The first solve
    of a step always factors, and so does one that follows a solve of more than
    `factorization_refresh_iterations` iterations. A reused factorization that fails to converge is
    replaced by a fresh one before the solve is given up.
    """

    factorization_refresh_iterations: Integer = attrs.field(
        default=6, validator=attrs.validators.ge(0)
    )
    """The most iterations a solve may take for the next one to reuse its factorization."""

    linear_preconditioner: PreconditionerStr | None = "block_ilu"
    """Preconditioner of the iterative linear solvers, ignored by `"direct"`."""

    linear_scaling: (
        typing.Literal["row", "column", "diagonal"]
        | tuple[typing.Literal["row", "column", "diagonal"], ...]
        | None
    ) = None
    """
    Scaling applied to the Jacobian and right-hand side of each Newton iteration before the linear

    solve, in the order given (`"row"`, `"column"`, `"diagonal"`). The solution is unscaled

    afterwards. `None` solves the system as assembled.
    """

    linear_tolerance: Number = attrs.field(default=1e-8, validator=attrs.validators.gt(0.0))
    """Relative residual an iterative linear solve must reach."""

    eisenstat_walker: Boolean = True
    """
    Whether an iterative linear solve is held to a tolerance that follows the Newton iteration
    (Eisenstat and Walker's second choice, `0.9 (r_k / r_{k-1})^2`, kept between
    `linear_tolerance` and `maximum_forcing_term`), not to `linear_tolerance` every time. Far from
    the solution the update need not be exact. A direct solve ignores it.
    """

    maximum_forcing_term: Number = attrs.field(default=0.1, validator=attrs.validators.gt(0.0))
    """The loosest relative residual `eisenstat_walker` lets an iterative solve stop at."""

    maximum_linear_iterations: Integer = attrs.field(default=200, validator=attrs.validators.ge(1))
    """Iteration limit of each iterative linear solver."""

    fallback_to_direct: Boolean = True
    """Whether a Newton iteration whose iterative solvers all fail is solved directly instead."""

    switch_tolerance: Number = attrs.field(
        default=1e-6,
        validator=attrs.validators.gt(0.0),
    )
    """How far a cell must pass the edge of its regime before its primary variable switches."""

    maximum_switches_per_step: Integer = attrs.field(
        default=8,
        validator=attrs.validators.and_(
            attrs.validators.ge(1),  # type: ignore[arg-type]
            attrs.validators.le(100),  # type: ignore[arg-type]
        ),
    )
    """Switches of one cell in one time step, after which its variable is held."""

    newton_stagnation_patience: Integer = attrs.field(
        default=4,
        validator=attrs.validators.ge(1),
    )
    """
    How many Newton iterations in a row may fail to reduce the worst residual by at least
    `newton_stagnation_improvement_threshold` before the step is declared stagnated and failed,
    so it is retried with a smaller time step. Lower values give up sooner, higher values put up
    with slow convergence for longer.
    """

    newton_stagnation_improvement_threshold: Number = attrs.field(
        default=0.005,
        validator=attrs.validators.gt(0),
    )
    """
    The smallest relative reduction of the worst residual between two Newton iterations that
    counts as progress: an iteration with `worst_k > worst_{k-1} * (1 - threshold)` is
    non-improving. The default `0.005` asks for at least 0.5% per iteration. Larger values are
    stricter and declare stagnation sooner.
    """

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Warns about Newton settings that make a nonlinear solve unlikely to converge or to be trusted.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        if self.newton_tolerance >= 1e-2:
            report.warn(
                source=self,
                message=f"`newton_tolerance` ({self.newton_tolerance:g}) is very loose.",
            )
        if self.maximum_newton_saturation_change > 1.0:
            report.warn(
                source=self,
                message="`maximum_newton_saturation_change` is above 1, so it limits nothing.",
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


@attrs.frozen(kw_only=True, slots=True)
class StepLimitOptions:
    """
    How much a time step may change the state before it is rejected or cut.

    Held on `RunSpec.step_limit_options`.
    """

    maximum_pressure_change: Number = attrs.field(default=1000.0, validator=attrs.validators.ge(0))
    """
    The most the pressure of any cell may change in one time step, in the pressure unit of the
    run's unit system (psi in `FIELD`). A converged step that changes more is rejected and the
    step is cut, which also keeps density, viscosity and well control from jumping within a step.
    `0` sets no limit.
    """

    maximum_saturation_change: Number = attrs.field(default=0.0, validator=attrs.validators.ge(0))
    """
    The most the saturation of any phase of any cell may change in one time step (a fraction, so
    `0.2` is twenty saturation points). A converged step that changes more is rejected and the
    step is cut. The timer also sizes the next step to stay within it. `0` sets no limit.
    """

    def convert(self, *, pressure_factor: Number) -> "StepLimitOptions":
        """
        Returns the limits in another unit system.

        :param pressure_factor: What to multiply a pressure by to express it in the new unit system.
        :returns: The limits, with the pressure change converted. The rest are dimensionless.
        """
        return attrs.evolve(
            self, maximum_pressure_change=scale(self.maximum_pressure_change, pressure_factor)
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


@attrs.frozen(kw_only=True, slots=True)
class PhysicsOptions:
    """
    Which physical effects the model includes and how the state is kept physically consistent.

    Held on `RunSpec.physics_options`.
    """

    capillary_effects_enabled: Boolean = True
    """
    Whether capillary pressure separates the phase pressures, in the initial equilibrium and in
    the flow. When `False` all phases share the oil pressure.
    """

    gravity_enabled: Boolean = True
    """Whether gravity acts on the fluids. When `False` the gravity term of the flow is dropped."""

    miscibility: MiscibilityModel = "immiscible"
    """
    The miscibility model of the injected gas. Only `"immiscible"` is supported by the implicit
    solver, which refuses any other.
    """

    freeze_saturation_pressure: Boolean = False
    """
    Whether every cell stays saturated, so gas does not dissolve in or come out of an oil that
    holds a fixed amount of it. When `True` no cell takes an undersaturated regime (the primary
    variable is always the gas saturation), and the solution gas-oil ratio, vaporized oil-gas
    ratio and gas dissolved in water follow their saturated curves with pressure. When `False`
    (default) cells switch between saturated and undersaturated regimes as they cross the bubble
    point or dew point.
    """

    minimum_pore_volume: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),  # type: ignore[arg-type]
    )
    """
    Pore volume below which a cell takes no part in the flow (`MINPV`), in the pore volume unit of
    `unit_system` (m³, ft³ or cm³). `None` when the deck sets none.

    Pore volumes here are the ones at the rock's reference pressure, so the cells this excludes
    are fixed for the whole run and do not change as pressure moves the pore volume.
    """

    maximum_solution_gor_increase_rate: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),  # type: ignore[arg-type]
    )
    """
    The fastest the solution gas-oil ratio of a cell may rise (`DRSDT`), in the unit of the gas-oil
    ratio per time unit of `unit_system`. `None` when the deck sets no limit.

    Oil that is under-saturated with gas does not take up gas from a free gas phase at once. This
    caps how much it can take up per unit of time, so gas moving into contact with oil dissolves
    gradually.
    """

    solution_gor_limit_applies_to_all_cells: Boolean = True
    """
    Whether the solution gas-oil ratio limit holds in every cell (`DRSDT` option `ALL`) or only in
    cells that hold free gas (`FREE`).
    """

    maximum_vaporized_oil_gas_ratio_increase_rate: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),  # type: ignore[arg-type]
    )
    """
    The fastest the vaporized oil-gas ratio of a cell may rise (`DRVDT`), in the unit of that ratio
    per time unit of `unit_system`. `None` when the deck sets no limit.

    The counterpart of `maximum_solution_gor_increase_rate`: how fast gas that is under-saturated
    with oil can take up oil.
    """

    well_index_regime_constant: Number | None = None
    """
    The constant added to `ln(re / rw) + skin` in the well index, which selects the flow regime
    the index assumes: 0 for steady state, -3/4 for pseudo steady state, 1/2 for transient. `None`
    uses the `WELL_INDEX_REGIME_CONSTANT` constant of `constants`. It is handed to the wells API
    that builds the well indices.

    A deck's own well index has no such constant, so a deck loads as 0.
    """

    def convert(
        self,
        *,
        volume_factor: Number,
        gas_oil_ratio_factor: Number = 1.0,
        oil_gas_ratio_factor: Number = 1.0,
        time_factor: Number = 1.0,
    ) -> "PhysicsOptions":
        """
        Returns the settings in another unit system.

        :param volume_factor: What to multiply a volume by to express it in the new unit system.
        :param gas_oil_ratio_factor: The same for a gas-oil ratio (`Rs`).
        :param oil_gas_ratio_factor: The same for an oil-gas ratio (`Rv`).
        :param time_factor: The same for a time. A rate per time is divided by it.
        :returns: The settings, with the minimum pore volume and the limits on the rise of `Rs`
            and `Rv` converted. The rest are dimensionless.
        """
        return attrs.evolve(
            self,
            minimum_pore_volume=scale(self.minimum_pore_volume, volume_factor),
            maximum_solution_gor_increase_rate=scale(
                self.maximum_solution_gor_increase_rate, gas_oil_ratio_factor / time_factor
            ),
            maximum_vaporized_oil_gas_ratio_increase_rate=scale(
                self.maximum_vaporized_oil_gas_ratio_increase_rate,
                oil_gas_ratio_factor / time_factor,
            ),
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


@attrs.frozen(kw_only=True, slots=True)
class PhaseOptions:
    """
    The thresholds that decide whether a phase is present in a cell.

    Held on `RunSpec.phase_options`.
    """

    phase_appearance_tolerance: Number = attrs.field(
        default=1e-6, validator=attrs.validators.ge(0)
    )
    """
    The saturation at or below which a phase counts as absent (free) when the initial state is
    built and checked, so a saturation that is only round-off does not start a phase.
    """

    oil_presence_saturation: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),  # type: ignore[arg-type]
    )
    """
    Oil saturation above which a cell is treated as holding oil when the initial phase state is
    checked for consistency. `None` uses the `OIL_PRESENCE_SATURATION` constant of `constants`.
    """

    gas_presence_saturation: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),  # type: ignore[arg-type]
    )
    """
    Gas saturation above which a cell is treated as holding gas when the initial phase state is
    checked for consistency. `None` uses the `GAS_PRESENCE_SATURATION` constant of `constants`.
    """

    pressure_consistency_tolerance: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(attrs.validators.ge(0)),  # type: ignore[arg-type]
    )
    """
    Fraction of the bubble point or dew point by which a cell's pressure may stray from it before
    the initial phase state is reported as inconsistent. `None` uses the
    `PRESSURE_CONSISTENCY_TOLERANCE` constant of `constants`. The saturation at or below which a
    phase counts as absent in that check is `phase_appearance_tolerance`.
    """

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks the phase-appearance options. Every check they need runs when they are built.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        return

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


@attrs.frozen(kw_only=True, slots=True)
class MessageLimits:
    """How many messages of each kind are printed, and how many of each stop the run (`MESSAGES`)."""

    message_print_limit: Integer = 1_000_000
    """Most ordinary messages printed."""
    comment_print_limit: Integer = 1_000_000
    """Most comments printed."""
    warning_print_limit: Integer = 10_000
    """Most warnings printed."""
    problem_print_limit: Integer = 100
    """Most problems printed."""
    error_print_limit: Integer = 100
    """Most errors printed."""
    bug_print_limit: Integer = 100
    """Most bugs printed."""
    message_stop_limit: Integer = 1_000_000
    """Ordinary messages after which the run stops."""
    comment_stop_limit: Integer = 1_000_000
    """Comments after which the run stops."""
    warning_stop_limit: Integer = 10_000
    """Warnings after which the run stops."""
    problem_stop_limit: Integer = 100
    """Problems after which the run stops."""
    error_stop_limit: Integer = 10
    """Errors after which the run stops."""
    bug_stop_limit: Integer = 1
    """Bugs after which the run stops."""
    group_print_limit: Integer = 10
    """Most messages of one group printed."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that no message limit is negative.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for field in attrs.fields(type(self)):
            value = getattr(self, field.name)
            report.require(
                condition=value >= 0, source=self, message=f"`{field.name}` cannot be negative."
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


@attrs.frozen(kw_only=True, slots=True)
class ReportRequest:
    """One request in the deck for something to be reported, and from when it applies."""

    keyword: str
    """The keyword that made the request (`RPTPROPS`, `RPTSOL`, `RPTRST` or `RPTSCHED`)."""

    time: Number
    """When the request takes effect, in the time unit of the unit system (0 for the start)."""

    mnemonics: tuple[tuple[str, Number | None], ...]
    """The mnemonics asked for with their level, `None` where the mnemonic has no level, in the order written."""

    flags: tuple[str, ...] = ()
    """Bare flags written alongside the mnemonics."""


@attrs.frozen(kw_only=True, slots=True)
class OutputOptions:
    """
    What a run reports while it advances.

    Held on `RunSpec.output_options`.

    The echo, file and format flags, the message limits and the report requests are loaded from
    the deck or kept as settings, and nothing reads them yet, as the API they configure is not
    built.
    """

    output_frequency: Integer = attrs.field(default=1, validator=attrs.validators.ge(1))
    """How many accepted time steps pass between the model states a run yields."""

    output_at_report_times: Boolean = True
    """
    Whether a state is also output at every report time of the case (a `TSTEP` or `DATES`

    boundary of a deck), whatever `output_frequency` says. The timer lands on each of them.
    """

    echo_input: Boolean = True
    """Whether the input is echoed to the log as it is read (`NOECHO` turns it off)."""

    formatted_input: Boolean = False
    """Whether input files are formatted rather than binary (`FMTIN`)."""

    formatted_output: Boolean = False
    """Whether output files are formatted rather than binary (`FMTOUT`)."""

    unified_input: Boolean = False
    """Whether restart input comes from one unified file (`UNIFIN`)."""

    unified_output: Boolean = False
    """Whether restart output goes to one unified file (`UNIFOUT`)."""

    write_initial_file: Boolean = False
    """Whether the initial file of static properties is written (`INIT`)."""

    write_grid_file: Boolean = False
    """Whether the grid geometry file is written (`GRIDFILE` with its first item set)."""

    write_extended_grid_file: Boolean = False
    """Whether the extended grid geometry file is written (`GRIDFILE` with its second item set)."""

    write_run_summary: Boolean = False
    """Whether a run summary is written (`RUNSUM`)."""

    message_limits: MessageLimits | None = None
    """How many of each kind of message are printed and how many stop the run (`MESSAGES`). `None` when the deck sets none."""

    report_requests: tuple[ReportRequest, ...] = ()
    """What the deck asks to have reported and when (`RPTPROPS`, `RPTSOL`, `RPTRST`, `RPTSCHED`), ordered by the time they take effect."""

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the message limits, if any.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        if self.message_limits is not None:
            self.message_limits.validate(report=report)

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


def get_scheduled_at_start(deck_file: DeckFile, keyword: str) -> dict[str, typing.Any] | None:
    """
    Returns the record of a scheduled keyword that applies from the start of the run.

    A scheduled keyword changes its setting from the time it appears at. This is the one in effect
    at time zero. The later ones are warned about, as a setting held for the whole run cannot
    follow them.

    :param deck_file: The deck to read.
    :param keyword: The scheduled keyword, such as `DRSDT`.
    :returns: The record (the last written if several are at time zero), or `None` if there is none
        at time zero.
    """
    occurrences = deck_file.get_shared(keyword) or []
    later = sorted({item["schedule_time"] for item in occurrences if item["schedule_time"] != 0})
    if later:
        warnings.warn(
            f"`{keyword}` appears again at {', '.join(f'{time:g}' for time in later)} "
            f"({deck_file.unit_system.name} time unit); only the one in effect at the start of the "
            "run is used.",
            stacklevel=2,
        )
    at_start = [item for item in occurrences if item["schedule_time"] == 0]
    return at_start[-1] if at_start else None


def load_dissolution_limits(deck_file: DeckFile) -> dict[str, typing.Any]:
    """
    Reads how fast gas may dissolve in oil and oil vaporize in gas, from `DRSDT` and `DRVDT`.

    :param deck_file: The deck to read.
    :returns: Settings for `PhysicsOptions`, holding only what the deck sets.
    """
    settings: dict[str, typing.Any] = {}
    # A FIELD deck gives gas volumes in Mscf, while this codebase works in scf
    in_field_units = deck_file.unit_system == UnitSystem.FIELD
    gor_factor = c.MSCF_TO_SCF if in_field_units else 1.0
    ogr_factor = c.SCF_TO_MSCF if in_field_units else 1.0
    solution = get_scheduled_at_start(deck_file, "DRSDT")
    if solution is not None:
        if solution["max_rate"] is not None:
            settings["maximum_solution_gor_increase_rate"] = (
                float(solution["max_rate"]) * gor_factor
            )
        settings["solution_gor_limit_applies_to_all_cells"] = (
            str(solution["option"]).upper() == "ALL"
        )

    vaporized = get_scheduled_at_start(deck_file, "DRVDT")
    if vaporized is not None and vaporized["max_rate"] is not None:
        settings["maximum_vaporized_oil_gas_ratio_increase_rate"] = (
            float(vaporized["max_rate"]) * ogr_factor
        )
    return settings


def load_output_options(deck_file: DeckFile) -> OutputOptions:
    """
    Reads the keywords that decide what a run writes and reports.

    These are `NOECHO`, `FMTIN`, `FMTOUT`, `UNIFIN`, `UNIFOUT`, `INIT`, `GRIDFILE`, `RUNSUM`,
    `MESSAGES` and the report requests `RPTPROPS`, `RPTSOL`, `RPTRST` and `RPTSCHED`. They are
    carried, and nothing reads them yet. The other output settings have no deck keyword and keep
    their defaults.

    :param deck_file: The deck to read.
    :returns: The output options.
    """
    present = deck_file.has_many(
        "NOECHO", "FMTIN", "FMTOUT", "UNIFIN", "UNIFOUT", "INIT", "RUNSUM"
    )
    settings: dict[str, typing.Any] = {
        "echo_input": not present["NOECHO"],
        "formatted_input": present["FMTIN"],
        "formatted_output": present["FMTOUT"],
        "unified_input": present["UNIFIN"],
        "unified_output": present["UNIFOUT"],
        "write_initial_file": present["INIT"],
        "write_run_summary": present["RUNSUM"],
    }
    grid_file = deck_file.get_shared("GRIDFILE")
    if grid_file is not None:
        settings["write_grid_file"] = bool(grid_file["grid"])
        settings["write_extended_grid_file"] = bool(grid_file["egrid"])

    messages = deck_file.get_shared("MESSAGES")
    if messages is not None:
        settings["message_limits"] = MessageLimits(**{
            name: int(value) for name, value in messages.items()
        })

    requests: list[ReportRequest] = []
    for keyword in ("RPTPROPS", "RPTSOL", "RPTRST", "RPTSCHED"):
        for record in deck_file.get_shared(keyword) or []:
            requests.append(
                ReportRequest(
                    keyword=keyword,
                    time=float(record.get("schedule_time", 0.0)),
                    mnemonics=tuple(
                        (name, None if level is None else float(level))
                        for name, level in record["mnemonics"].items()
                    ),
                    flags=tuple(record["flags"]),
                )
            )
    settings["report_requests"] = tuple(sorted(requests, key=lambda request: request.time))
    return OutputOptions(**settings)
