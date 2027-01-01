"""
Checks that every well with a control can be resolved, made once before any solve.

The compiled passes cannot raise from inside a parallel loop, so what a well is missing is found
here, with the exception and the text a one-well solve would give, and the kernels only meet a
well that can be solved.
"""

import typing

import numpy as np

from bores.errors import ValidationError
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.types import BooleanArray, Integer, OneDimension
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.resolution.controls import CORRELATION_TAGS
from bores.wells.resolution.status import TOO_FEW_THPS, format_failure
from bores.wells.resolution.tubing.performance import WellTubing, resolve_well_tubing
from bores.wells.runtime.compile import (
    CompiledWellSystem,
    InjectorControlModeTag,
    LimitKind,
    ProducerControlModeTag,
    WellKind,
)

__all__ = ["validate_well_resolution"]


def get_thp_needs(
    *, compiled_system: CompiledWellSystem
) -> tuple[BooleanArray[OneDimension], BooleanArray[OneDimension]]:
    """
    Finds which wells are controlled to a tubing head pressure and which have a limit on one.

    :param compiled_system: The compiled well system.
    :returns: Per well, whether its control is a tubing head pressure, and whether it has a
        tubing head pressure limit that is filled in.
    """
    controls = compiled_system.controls
    limits = controls.limits
    is_injector = controls.well_kinds == int(WellKind.INJECTOR)
    modes = controls.control_modes
    thp_mode = (is_injector & (modes == int(InjectorControlModeTag.THP))) | (
        ~is_injector & (modes == int(ProducerControlModeTag.THP))
    )
    filled = (limits.kinds == int(LimitKind.THP)) & ~(
        np.isnan(limits.min_values) & np.isnan(limits.max_values)
    )
    total = np.concatenate(([0], np.cumsum(filled)))
    has_limit = total[limits.well_offsets[1:]] != total[limits.well_offsets[:-1]]
    return thp_mode, has_limit  # type: ignore[return-value]


def validate_well_resolution(
    *,
    compiled_system: CompiledWellSystem,
    get_tubing_performance: typing.Callable[[Integer], typing.Any],
    options: WellSolveOptions,
    group_allocated: BooleanArray[OneDimension] | None = None,
) -> None:
    """
    Checks every well that has a control, pending ones included, and raises on the first that
    cannot be resolved.

    :param compiled_system: The compiled well system.
    :param get_tubing_performance: Given a well row, its `WellBoreModel` or `VFPTables`, if any.
    :param options: Solver tunables.
    :param group_allocated: Per well, whether a group has allocated it a target, for a well under
        group control. `None` leaves the check of group control out, which is right before the
        groups have been allocated.
    :raises ValidationError: Naming the well, if it needs a tubing head pressure and has neither a
        wellbore model nor a VFP table, if its VFP table has a single THP point, or its control mode
        is unknown, if it is under group control and has no allocation, if it names a VFP table
        that is not there, or if it needs distributed connection pressures and has no wellbore
        model, an unknown correlation, or tubing of no width.
    """
    controls = compiled_system.controls
    is_injector = controls.well_kinds == int(WellKind.INJECTOR)
    thp_mode, has_thp_limit = get_thp_needs(compiled_system=compiled_system)
    unset = np.where(
        is_injector, int(InjectorControlModeTag.UNSET), int(ProducerControlModeTag.UNSET)
    )
    names = compiled_system.names
    hydraulic = options.connection_pressure_mode == ConnectionPressureMode.HYDRAULIC
    for row in range(len(names)):
        mode = int(controls.control_modes[row])
        if mode == int(unset[row]):
            continue

        name = names[row]
        kind = "injector" if is_injector[row] else "producer"
        tags = InjectorControlModeTag if is_injector[row] else ProducerControlModeTag
        if mode not in {int(tag) for tag in tags}:
            raise ValidationError(f"Well {name!r}: Unknown `{tags.__name__}`: {mode!r}.")

        if mode == int(tags.GROUP) and group_allocated is not None and not group_allocated[row]:
            raise ValidationError(
                f"Well {name!r}: it is under `GRUP` control and no group gives it a target. Its "
                "groups need a rate target of the well's kind and injected phase. The `VREP` and "
                "`REIN` modes of `GCONINJE` are not supported."
            )

        performance = get_tubing_performance(row)
        try:
            tubing = resolve_well_tubing(
                tubing_performance=performance, compiled_system=compiled_system, well_row=row
            )
        except ValidationError as exc:
            raise ValidationError(f"Well {name!r}: {exc}") from exc

        needs_thp = bool(thp_mode[row] or has_thp_limit[row])
        if needs_thp and not tubing.can_evaluate_thp:
            wording = (
                f"A THP-mode {kind} requires a `WellBoreModel` or VFP table, regardless of "
                "`options.connection_pressure_mode`."
                if thp_mode[row]
                else "A THP limit is present but no `WellBoreModel` or VFP table is assigned to "
                "this well. THP limits can't be evaluated without one, regardless of "
                "`options.connection_pressure_mode`."
            )
            raise ValidationError(f"Well {name!r}: {wording}")

        if needs_thp and tubing.vfp_table is not None and len(tubing.vfp_table.grid.thps) < 2:
            row_details = [0.0] * 6
            row_details[5] = float(tubing.vfp_table.table_number)
            raise ValidationError(
                f"Well {name!r}: " + format_failure(code=TOO_FEW_THPS, details=row_details)
            )

        if tubing.wellbore is None:
            if hydraulic and compiled_system.open_statuses[row] != 0:
                raise ValidationError(
                    f"Well {name!r}: it has no `WellBoreModel` assigned, and "
                    "`options.connection_pressure_mode` is `HYDRAULIC`. A VFP table relates BHP to "
                    "THP only and can't distribute pressure across connections. Assign a "
                    "`WellBoreModel` to this well, or set `connection_pressure_mode` to "
                    "`ConnectionPressureMode.HYDROSTATIC` or "
                    "`ConnectionPressureMode.UNIFORM_BHP`, as "
                    "`RunSpec.deck_defaults()` does."
                )
            continue

        check_wellbore(name=name, tubing=tubing)


def check_wellbore(*, name: str, tubing: WellTubing) -> None:
    """
    Checks the wellbore model of one well.

    :param name: The well's name.
    :param tubing: The well's tubing, with a wellbore model.
    :raises ValidationError: If its correlation is unknown, or its tubing has no positive inner
        diameter.
    """
    wellbore = typing.cast("WellBoreModel", tubing.wellbore)
    if wellbore.name not in CORRELATION_TAGS:
        raise ValidationError(
            f"Well {name!r}: Unknown wellbore model {wellbore.name!r}; expected one of "
            f"{sorted(CORRELATION_TAGS)}."
        )

    diameter = getattr(wellbore.options, "tubing_inner_diameter", None)
    if diameter is not None and not diameter > 0.0:
        raise ValidationError(f"Well {name!r}: `tubing_inner_diameter` must be positive")
