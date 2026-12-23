"""Building a `RunSpec` from a deck."""

import typing

import attrs
import numpy as np

from bores.deck.file import DeckFile
from bores.deck.phases import declares_phases, read_deck_phases
from bores.simulation.options import (
    NewtonOptions,
    PhysicsOptions,
    StepLimitOptions,
    load_dissolution_limits,
    load_equilibration_options,
    load_minimum_pore_volume,
    load_model_dimensions,
    load_output_options,
    load_saturation_options,
)
from bores.simulation.spec import RunSpec
from bores.timestep.deck import TUNING_DEFAULTS, get_tuning_at_start, load_timer
from bores.types import UnitSystem
from bores.units import get_conversion_factors
from bores.wells.deck import load_well_control_spec

__all__ = ["load_run_spec"]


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
    - `well_control`: see `load_well_control_spec`.
    - `saturation_options`, `equilibration_options`: `SATOPTS` (including whether hysteresis is
      on), `ENDSCALE` and `SCALECRS`, and `EQLOPTS`.
    - `dimensions`: `TABDIMS`, `EQLDIMS`, `REGDIMS`, `WELLDIMS`, `FAULTDIM`, `PIMTDIMS`, `VFPPDIMS`
      and `VFPIDIMS`.
    - `data_check_only`: whether the deck has `NOSIM`.
    - `physics_options.minimum_pore_volume`: `MINPV`, in pore volume units.
    - `physics_options.well_index_regime_constant`: 0, since a deck's well index has none.
    - `physics_options` limits on how fast gas dissolves and oil vaporizes: `DRSDT` and `DRVDT`
      (the ones at the start).
    - `output_options`: `NOECHO`, `FMTIN`, `FMTOUT`, `UNIFIN`, `UNIFOUT`, `INIT`, `GRIDFILE`,
      `RUNSUM`, `MESSAGES` and the `RPT*` report requests.
    - `newton_options`: the `TUNING` items in effect at the start, each only if the deck sets it to
      something other than its default and within the range `NewtonOptions` accepts:
      `maximum_newton_iterations` (`NEWTMX`), `minimum_newton_iterations` (`NEWTMN`), `newton_tolerance` (`TRGCNV`), `mass_balance_tolerance` (`TRGMBE`) and
      `relaxed_cnv_tolerance` (`XXXCNV`). The two targets are taken at their defaults (1e-3 and
      1e-7) too when the deck has a `TUNING`.

    Everything else (solvers, tolerances, capillary and gravity switches, ...) has no deck
    equivalent, or none that means the same thing here, and keeps its `RunSpec` default.

    :param deck_file: The deck to read.
    :returns: The run spec, in the deck's unit system.
    :raises ValidationError: If the phases are declared inconsistently or the `TUNING` step sizes
        cannot all hold.
    """
    options: dict[str, typing.Any] = {}
    start_date = deck_file.get("START")
    if start_date is not None:
        options["start_date"] = start_date

    newton_settings: dict[str, typing.Any] = {}
    tuning = get_tuning_at_start(deck_file) or {}
    iteration_items = tuning.get("iteration", {})
    convergence_items = tuning.get("convergence", {})

    def customised(items: dict[str, typing.Any], name: str) -> float | None:
        """The item's value if the deck sets it to something other than its default."""
        value = items.get(name)
        if value is None or float(value) == TUNING_DEFAULTS[name]:
            return None
        return float(value)

    maximum_newton_iterations = customised(iteration_items, "maximum_newton_iterations")
    if maximum_newton_iterations is not None and 1 <= int(maximum_newton_iterations) <= 50:
        newton_settings["maximum_newton_iterations"] = int(maximum_newton_iterations)

    minimum_newton_iterations = customised(iteration_items, "minimum_newton_iterations")
    if minimum_newton_iterations is not None and 0 <= int(minimum_newton_iterations) <= 50:
        newton_settings["minimum_newton_iterations"] = int(minimum_newton_iterations)

    # The target `CNV` is taken even at its default (1e-3), unlike the other items: it is what
    # the deck asks for, and a tolerance tighter than that sits at the noise of the residual.
    target_cnv = convergence_items.get(
        "target_nonlinear_convergence_error",
        TUNING_DEFAULTS["target_nonlinear_convergence_error"] if tuning else None,
    )
    if target_cnv is not None and 100.0 * np.finfo(np.float64).eps <= float(target_cnv) <= 1e-2:
        newton_settings["newton_tolerance"] = float(target_cnv)
    # The target mass balance error is taken at its default too (1e-7): the deck's `TUNING` sets
    # it, and leaving it out would hold the balance to the (looser) `CNV` target instead
    target_mbe = convergence_items.get(
        "target_material_balance_error",
        TUNING_DEFAULTS["target_material_balance_error"] if tuning else None,
    )
    if target_mbe is not None and float(target_mbe) > 0.0:
        newton_settings["mass_balance_tolerance"] = float(target_mbe)

    maximum_cnv = customised(convergence_items, "maximum_nonlinear_convergence_error")
    if maximum_cnv is not None and maximum_cnv > 0.0:
        newton_settings["relaxed_cnv_tolerance"] = maximum_cnv

    step_limit_settings: dict[str, typing.Any] = {}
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
    if step_limit_settings:
        # The default pressure limit is in field units, so it is converted like `RunSpec` does
        step_limit_options = StepLimitOptions().convert(
            pressure_factor=get_conversion_factors(UnitSystem.FIELD, deck_file.unit_system)[
                "pressure"
            ]
        )
        options["step_limit_options"] = attrs.evolve(step_limit_options, **step_limit_settings)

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
        well_control=load_well_control_spec(deck_file),
        saturation_options=load_saturation_options(deck_file),
        equilibration_options=load_equilibration_options(deck_file),
        dimensions=load_model_dimensions(deck_file),
        data_check_only=deck_file.has("NOSIM"),
        newton_options=NewtonOptions(**newton_settings),
        physics_options=PhysicsOptions(**physics_settings),
        output_options=load_output_options(deck_file),
        **options,
    )
