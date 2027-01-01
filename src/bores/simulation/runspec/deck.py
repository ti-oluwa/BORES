"""Building a `RunSpec` and its groups of options from a deck."""

import typing
import warnings
from pathlib import Path

import attrs
import numpy as np

from bores.constants import c
from bores.deck.file import DeckFile
from bores.deck.phases import declares_phases, read_deck_phases
from bores.errors import ValidationError
from bores.simulation.runspec.base import RunSpec
from bores.simulation.runspec.options.model import (
    EquilibrationOptions,
    ModelDimensions,
    SaturationOptions,
)
from bores.simulation.runspec.options.newton import (
    LINEAR_TOLERANCE_THREE_DIMENSIONS,
    MINIMUM_NEWTON_TOLERANCE,
    NewtonOptions,
    StepLimitOptions,
)
from bores.simulation.runspec.options.output import (
    MessageLimits,
    OutputOptions,
    ReportRequest,
    RFTRequest,
)
from bores.simulation.runspec.options.physics import PhysicsOptions
from bores.timestep.deck import TUNING_DEFAULTS, get_tuning_at_start, load_timer
from bores.types import Number, NumberArray, OneDimension, UnitSystem
from bores.units import get_conversion_factors

__all__ = [
    "get_default_step_limits",
    "get_scheduled_at_start",
    "load_dissolution_limits",
    "load_equilibration_options",
    "load_minimum_pore_volume",
    "load_model_dimensions",
    "load_output_options",
    "load_run_spec",
    "load_saturation_options",
    "read_tuning_settings",
]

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


def load_minimum_pore_volume(
    deck_file: DeckFile,
) -> Number | NumberArray[OneDimension] | None:
    """
    Reads the pore volume below which a cell takes no part in the flow: `MINPVV` for each cell,
    or `MINPORV` or `MINPV` for all of them.

    The deck gives it in reservoir volume: cubic metres (`METRIC`), reservoir barrels (`FIELD`) or
    cubic centimetres (`LAB`). It is returned in the volume unit pore volumes have here (m³, ft³
    or cm³), so the two can be compared directly. `MINPVV` replaces the scalar limit for the cells it
    sets, and the cells it leaves unset keep the scalar limit, or have none if the deck gives no
    scalar.

    :param deck_file: The deck to read.
    :returns: The minimum pore volume of every cell as an array when the deck has `MINPVV`,
        otherwise the one value, or `None` if the deck has neither (the simulator's own default
        then applies).
    :raises ValidationError: If the deck gives both `MINPORV` and `MINPV`.
    """
    factor = c.BARRELS_TO_CUBIC_FEET if deck_file.unit_system == UnitSystem.FIELD else 1.0
    scalars = [
        float(record["minpv"])
        for record in (deck_file.get("MINPORV"), deck_file.get("MINPV"))
        if record is not None
    ]
    if len(scalars) > 1:
        raise ValidationError(
            "The deck gives both `MINPORV` and `MINPV`, which are the same limit. Give one."
        )

    vector = deck_file.get("MINPVV")
    if vector is not None:
        limits = np.asarray(vector, dtype=np.float64) * factor
        if scalars:
            # A cell `MINPVV` leaves unset has the limit of `MINPORV` or `MINPV`
            limits = np.where(limits > 0.0, limits, scalars[0] * factor)
        return limits  # type: ignore[return-value]

    if not scalars:
        return None
    return scalars[0] * factor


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

    These are `NOECHO`, `FMTIN`, `FMTOUT`, `UNIFIN`, `UNIFOUT`, `MULTOUT`, `INIT`, `GRIDFILE`,
    `RUNSUM`, `RPTONLY`, `RPTONLYO`, `MESSAGES`, `WRFT`, `WRFTPLT` and the report requests `RPTPROPS`, `RPTSOL`,
    `RPTRST` and `RPTSCHED`. They are carried, and the outputs API reads them. The other output settings have no deck keyword and keep
    their defaults.

    :param deck_file: The deck to read.
    :returns: The output options.
    """
    present = deck_file.has_many(
        "NOECHO",
        "FMTIN",
        "FMTOUT",
        "UNIFIN",
        "UNIFOUT",
        "MULTOUT",
        "INIT",
        "RUNSUM",
        "RPTONLY",
        "RPTONLYO",
    )
    path = deck_file.path
    settings: dict[str, typing.Any] = {
        "from_deck": True,
        "file_name": Path(path).stem if path is not None else None,
        "echo_input": not present["NOECHO"],
        "formatted_input": present["FMTIN"],
        "formatted_output": present["FMTOUT"],
        "unified_input": present["UNIFIN"],
        "unified_output": present["UNIFOUT"],
        "multiple_restart_files": present["MULTOUT"],
        "summary_at_reports_only": present["RPTONLY"] and not present["RPTONLYO"],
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

    wanted: list[tuple[Number, int, tuple[str, ...], str]] = [
        (record["schedule_time"], record["deck_position"], tuple(record["wells"]), "WRFT")
        for record in deck_file.get("WRFT") or []
    ]
    wanted += [
        (record["schedule_time"], record["deck_position"], (record["well"],), record["rft"])
        for record in deck_file.get("WRFTPLT") or []
    ]
    settings["rft_requests"] = tuple(
        RFTRequest(time=time, wells=wells, mode=mode)
        for time, _, wells, mode in sorted(wanted, key=lambda item: item[:2])
    )
    return OutputOptions(**settings)


def get_default_step_limits(unit_system: UnitSystem) -> StepLimitOptions:
    """
    :param unit_system: The unit system the pressure limit is expressed in.
    :returns: The default step limits, with the pressure change in `unit_system`.
    """
    return StepLimitOptions().convert(
        pressure_factor=get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
    )


def read_tuning_settings(
    tuning: dict[str, dict[str, typing.Any]] | None, *, unit_system: UnitSystem
) -> tuple[dict[str, typing.Any], dict[str, typing.Any]]:
    """
    Turns the solver items of one `TUNING` into settings of `NewtonOptions` and `StepLimitOptions`.

    An item is taken only if the deck sets it to something other than its default, except the
    maximum number of Newton iterations (`NEWTMX`), the target `CNV` (`TRGCNV`) and the pressure
    change limit, which a deck with a `TUNING` has set even when it left them out.

    :param tuning: One `TUNING` occurrence's groups, or `None` for no `TUNING`.
    :param unit_system: The deck's unit system.
    :returns: The `NewtonOptions` settings and the `StepLimitOptions` settings, by field name.
    :raises ValidationError: If `NEWTMX` or `LITMAX` is below 1, `NEWTMN` is below 0 or above
        `NEWTMX`, naming the item and its value.
    """
    newton_settings: dict[str, typing.Any] = {}
    step_limit_settings: dict[str, typing.Any] = {}
    iteration_items = (tuning or {}).get("iteration", {})
    convergence_items = (tuning or {}).get("convergence", {})

    def customised(items: dict[str, typing.Any], name: str) -> float | None:
        """The item's value if the deck sets it to something other than its default."""
        value = items.get(name)
        if value is None or float(value) == TUNING_DEFAULTS[name]:
            return None
        return float(value)

    # `NEWTMX` is taken even at its default (12), like the target `CNV` below: a deck with a
    # `TUNING` keyword has set the limit, to its own default when it left the item out.
    maximum_newton_iterations = iteration_items.get(
        "maximum_newton_iterations",
        TUNING_DEFAULTS["maximum_newton_iterations"] if tuning else None,
    )
    if maximum_newton_iterations is not None:
        if int(maximum_newton_iterations) < 1:
            raise ValidationError(
                f"`TUNING` item `NEWTMX` (maximum_newton_iterations) is {maximum_newton_iterations}"
                ", but it must be at least 1."
            )
        newton_settings["maximum_newton_iterations"] = int(maximum_newton_iterations)

    maximum_linear_iterations = customised(iteration_items, "maximum_linear_iterations")
    if maximum_linear_iterations is not None:
        if int(maximum_linear_iterations) < 1:
            raise ValidationError(
                f"`TUNING` item `LITMAX` (maximum_linear_iterations) is {maximum_linear_iterations}"
                ", but it must be at least 1."
            )
        newton_settings["maximum_linear_iterations"] = int(maximum_linear_iterations)

    minimum_newton_iterations = customised(iteration_items, "minimum_newton_iterations")
    if minimum_newton_iterations is not None:
        if int(minimum_newton_iterations) < 0:
            raise ValidationError(
                f"`TUNING` item `NEWTMN` (minimum_newton_iterations) is {minimum_newton_iterations}"
                ", but it cannot be negative."
            )
        newton_settings["minimum_newton_iterations"] = int(minimum_newton_iterations)
    if (
        maximum_newton_iterations is not None
        and minimum_newton_iterations is not None
        and int(minimum_newton_iterations) > int(maximum_newton_iterations)
    ):
        raise ValidationError(
            f"`TUNING` item `NEWTMN` (minimum_newton_iterations) is {minimum_newton_iterations}, "
            f"above `NEWTMX` (maximum_newton_iterations) of {maximum_newton_iterations}."
        )

    # The target `CNV` is taken even at its default (1e-3), unlike the other items: it is what
    # the deck asks for, and a tolerance tighter than that sits at the noise of the residual.
    target_cnv = convergence_items.get(
        "target_nonlinear_convergence_error",
        TUNING_DEFAULTS["target_nonlinear_convergence_error"] if tuning else None,
    )
    if target_cnv is not None and MINIMUM_NEWTON_TOLERANCE <= float(target_cnv) <= 1e-2:
        newton_settings["newton_tolerance"] = float(target_cnv)
    # The target mass balance error is taken when the deck sets it. At its default (1e-7) it is
    # left to the options, because Norne stalls at 1e-5 and tighter on a step it solves at 1e-3.
    target_mbe = customised(convergence_items, "target_material_balance_error")
    if target_mbe is not None and float(target_mbe) > 0.0:
        newton_settings["mass_balance_tolerance"] = float(target_mbe)

    maximum_cnv = customised(convergence_items, "maximum_nonlinear_convergence_error")
    if maximum_cnv is not None and maximum_cnv > 0.0:
        newton_settings["relaxed_newton_tolerance"] = maximum_cnv

    maximum_pressure_change = customised(iteration_items, "maximum_pressure_change_per_time_step")
    if maximum_pressure_change is None and tuning:
        # A deck that has a `TUNING` keyword has set this limit, to the keyword's own default
        # (1e6, in the deck's pressure units) when it left the item out, not to BORES's
        maximum_pressure_change = float(
            iteration_items.get("maximum_pressure_change_per_time_step")
            or TUNING_DEFAULTS["maximum_pressure_change_per_time_step"]
        )
    if maximum_pressure_change is not None and maximum_pressure_change > 0.0:
        step_limit_settings["maximum_pressure_change"] = maximum_pressure_change

    maximum_saturation_change = customised(
        iteration_items, "maximum_saturation_change_per_time_step"
    )
    if maximum_saturation_change is not None and maximum_saturation_change > 0.0:
        step_limit_settings["maximum_saturation_change"] = maximum_saturation_change
    return newton_settings, step_limit_settings


def load_run_spec(deck_file: DeckFile) -> RunSpec:
    """
    Builds the run configuration a deck describes.

    A deck only speaks to some of what a `RunSpec` holds. These come from it:

    - `unit_system`: the deck's unit keyword (`FIELD`, `METRIC` or `LAB`).
    - `start_date`: `START`, if the deck has one.
    - `phases`: the phases the deck declares (see `read_deck_phases`), or `None` if it declares
      none.
    - `timer`: the schedule length and `TUNING` (see `load_timer`), or `None` if the deck has no
      schedule length to run for.
    - `well_solve`: see `load_well_solve_options`.
    - `saturation_options`, `equilibration_options`: `SATOPTS` (including whether hysteresis is
      on), `ENDSCALE` and `SCALECRS`, and `EQLOPTS`.
    - `dimensions`: `TABDIMS`, `EQLDIMS`, `REGDIMS`, `WELLDIMS`, `FAULTDIM`, `PIMTDIMS`, `VFPPDIMS`
      and `VFPIDIMS`.
    - `data_check_only`: whether the deck has `NOSIM`.
    - `physics_options.minimum_pore_volume`: `MINPORV`, `MINPV` or `MINPVV`, in pore volume units.
    - `physics_options.well_index_regime_constant`: 0, since a deck's well index has none.
    - `physics_options` limits on how fast gas dissolves and oil vaporizes: `DRSDT` and `DRVDT`
      (the ones at the start).
    - `output_options`: `NOECHO`, `FMTIN`, `FMTOUT`, `UNIFIN`, `UNIFOUT`, `INIT`, `GRIDFILE`,
      `RUNSUM`, `MESSAGES` and the `RPT*` report requests.
    - `newton_options`: the `TUNING` items in effect at the start, each only if the deck sets it to
      something other than its default and set to a valid value (see `read_tuning_settings`):
      `maximum_newton_iterations` (`NEWTMX`, taken at its default of 12 too when the deck has a `TUNING`), `minimum_newton_iterations` (`NEWTMN`), `maximum_linear_iterations` (`LITMAX`), `newton_tolerance` (`TRGCNV`), `mass_balance_tolerance` (`TRGMBE`) and
      `relaxed_newton_tolerance` (`XXXCNV`). The two targets are taken at their defaults (1e-3 and
      1e-7) too when the deck has a `TUNING`. `linear_tolerance` is 1e-2 when `DIMENS` has more
      than one cell along every axis.

    Everything else (solvers, tolerances, capillary and gravity switches, ...) has no deck
    equivalent, or none that means the same thing here, and keeps its `RunSpec` default.

    :param deck_file: The deck to read.
    :returns: The run spec, in the deck's unit system.
    :raises ValidationError: If the phases are declared inconsistently, the `TUNING` step sizes
        cannot all hold, or a `TUNING` iteration limit is invalid (see `read_tuning_settings`).
    """
    from bores.wells.deck import load_well_solve_options

    options: dict[str, typing.Any] = {}
    start_date = deck_file.get("START")
    if start_date is not None:
        options["start_date"] = start_date

    newton_settings, step_limit_settings = read_tuning_settings(
        get_tuning_at_start(deck_file), unit_system=deck_file.unit_system
    )
    if step_limit_settings:
        # The default pressure limit is in field units, so it is converted like `RunSpec` does
        options["step_limit_options"] = attrs.evolve(
            get_default_step_limits(deck_file.unit_system), **step_limit_settings
        )

    grid_size = deck_file.get("DIMENS")
    if grid_size is not None and min(grid_size["nx"], grid_size["ny"], grid_size["nz"]) > 1:
        newton_settings["linear_tolerance"] = LINEAR_TOLERANCE_THREE_DIMENSIONS

    physics_settings: dict[str, typing.Any] = load_dissolution_limits(deck_file)
    # A deck's well index has no regime constant, so a deck's index is the steady state one
    physics_settings["well_index_regime_constant"] = 0.0
    minimum_pore_volume = load_minimum_pore_volume(deck_file)
    if minimum_pore_volume is not None:
        physics_settings["minimum_pore_volume"] = minimum_pore_volume

    return RunSpec(
        unit_system=deck_file.unit_system,
        phases=read_deck_phases(deck_file).to_phases() if declares_phases(deck_file) else None,
        timer=load_timer(deck_file),
        well_solve=load_well_solve_options(deck_file),
        saturation_options=load_saturation_options(deck_file),
        equilibration_options=load_equilibration_options(deck_file),
        dimensions=load_model_dimensions(deck_file),
        data_check_only=deck_file.has("NOSIM"),
        newton_options=NewtonOptions(**newton_settings),
        physics_options=PhysicsOptions(**physics_settings),
        output_options=load_output_options(deck_file),
        **options,
    )
