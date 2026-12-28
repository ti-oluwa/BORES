"""
Dispatch wellbore pressure calculations to the configured correlation.

References:
    Beggs, H. D. and Brill, J. P. (1973). A study of two-phase flow in inclined pipes. Journal of
        Petroleum Technology 25(5), 607-617.
    Hagedorn, A. R. and Brown, K. E. (1965). Experimental study of pressure gradients occurring
        during continuous two-phase flow in small-diameter vertical conduits. Journal of Petroleum
        Technology 17(4), 475-484.
    Gray, H. E. (1974). Vertical flow correlation in gas wells. In: User Manual for API 14B,
        Subsurface Controlled Safety Valve Sizing Computer Program, Appendix B. American Petroleum
        Institute, Dallas.
    Woldesemayat, M. A. and Ghajar, A. J. (2007). Comparison of void fraction correlations for
        different flow patterns in upward vertical two-phase flow in pipes. International Journal
        of Multiphase Flow 33(4), 347-370 (to verify volume and pages).

Each correlation is cited where it is implemented, in the module of its name under
`bores.wells.hydraulics`; `homogeneous` is the no-slip mixture model.
"""

import math
import typing

import numpy as np

from bores.errors import ValidationError
from bores.types import Boolean, Number, NumberArray, OneDimension
from bores.wells.hydraulics.base import (
    BranchTree,
    ConnectionFluids,
    WellBoreModel,
    make_single_bore_tree,
)
from bores.wells.hydraulics.beggs_and_brill import (
    compute_perforation_pressures as compute_beggs_brill_perforation_pressures,
)
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure as compute_beggs_brill_tubing_head_pressure,
)
from bores.wells.hydraulics.beggs_and_brill import (
    compute_tubing_head_pressure_from_table as compute_beggs_and_brill_tubing_head_pressure_from_table,
)
from bores.wells.hydraulics.beggs_and_brill import (
    walk_perforation_pressures_from_table as walk_beggs_and_brill_from_table,
)
from bores.wells.hydraulics.gray import (
    compute_perforation_pressures as compute_gray_perforation_pressures,
)
from bores.wells.hydraulics.gray import (
    compute_tubing_head_pressure as compute_gray_tubing_head_pressure,
)
from bores.wells.hydraulics.gray import (
    compute_tubing_head_pressure_from_table as compute_gray_tubing_head_pressure_from_table,
)
from bores.wells.hydraulics.gray import (
    walk_perforation_pressures_from_table as walk_gray_from_table,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_perforation_pressures as compute_hagedorn_brown_perforation_pressures,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure as compute_hagedorn_brown_tubing_head_pressure,
)
from bores.wells.hydraulics.hagedorn_brown import (
    compute_tubing_head_pressure_from_table as compute_hagedorn_brown_tubing_head_pressure_from_table,
)
from bores.wells.hydraulics.hagedorn_brown import (
    walk_perforation_pressures_from_table as walk_hagedorn_brown_from_table,
)
from bores.wells.hydraulics.homogeneous import (
    compute_perforation_pressures as compute_homogeneous_perforation_pressures,
)
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure as compute_homogeneous_tubing_head_pressure,
)
from bores.wells.hydraulics.homogeneous import (
    compute_tubing_head_pressure_from_table as compute_homogeneous_tubing_head_pressure_from_table,
)
from bores.wells.hydraulics.homogeneous import (
    walk_perforation_pressures_from_table as walk_homogeneous_from_table,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    compute_perforation_pressures as compute_woldesemayat_ghajar_perforation_pressures,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    compute_tubing_head_pressure as compute_woldesemayat_ghajar_tubing_head_pressure,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    compute_tubing_head_pressure_from_table as compute_woldesemayat_ghajar_tubing_head_pressure_from_table,
)
from bores.wells.hydraulics.woldesemayat_ghajar import (
    walk_perforation_pressures_from_table as walk_woldesemayat_ghajar_from_table,
)

__all__ = [
    "compute_perforation_pressures",
    "compute_perforation_pressures_from_table",
    "compute_tubing_head_pressure",
    "compute_tubing_head_pressure_from_table",
]


class PerforationPressuresSolver(typing.Protocol):
    """A correlation returning one pressure per perforation."""

    def __call__(
        self,
        model: typing.Any,
        *args: typing.Any,
        **kwargs: typing.Any,
    ) -> NumberArray[OneDimension]: ...


class TubingHeadPressureSolver(typing.Protocol):
    """A correlation returning a single tubing head pressure."""

    def __call__(
        self,
        model: typing.Any,
        *args: typing.Any,
        **kwargs: typing.Any,
    ) -> Number: ...


PERFORATION_PRESSURE_SOLVERS: dict[str, PerforationPressuresSolver] = {
    "homogeneous": compute_homogeneous_perforation_pressures,
    "beggs_brill": compute_beggs_brill_perforation_pressures,
    "beggs_and_brill": compute_beggs_brill_perforation_pressures,
    "hagedorn_brown": compute_hagedorn_brown_perforation_pressures,
    "gray": compute_gray_perforation_pressures,
    "woldesemayat_ghajar": compute_woldesemayat_ghajar_perforation_pressures,
}

PERFORATION_PRESSURE_FROM_TABLE_WALKS: dict[str, typing.Callable[..., None]] = {
    "homogeneous": walk_homogeneous_from_table,
    "beggs_brill": walk_beggs_and_brill_from_table,
    "beggs_and_brill": walk_beggs_and_brill_from_table,
    "hagedorn_brown": walk_hagedorn_brown_from_table,
    "gray": walk_gray_from_table,
    "woldesemayat_ghajar": walk_woldesemayat_ghajar_from_table,
}

THP_SOLVERS: dict[str, TubingHeadPressureSolver] = {
    "homogeneous": compute_homogeneous_tubing_head_pressure,
    "beggs_brill": compute_beggs_brill_tubing_head_pressure,
    "beggs_and_brill": compute_beggs_brill_tubing_head_pressure,
    "hagedorn_brown": compute_hagedorn_brown_tubing_head_pressure,
    "gray": compute_gray_tubing_head_pressure,
    "woldesemayat_ghajar": compute_woldesemayat_ghajar_tubing_head_pressure,
}

THP_FROM_TABLE_SOLVERS: dict[str, TubingHeadPressureSolver] = {
    "homogeneous": compute_homogeneous_tubing_head_pressure_from_table,
    "beggs_brill": compute_beggs_and_brill_tubing_head_pressure_from_table,
    "beggs_and_brill": compute_beggs_and_brill_tubing_head_pressure_from_table,
    "hagedorn_brown": compute_hagedorn_brown_tubing_head_pressure_from_table,
    "gray": compute_gray_tubing_head_pressure_from_table,
    "woldesemayat_ghajar": compute_woldesemayat_ghajar_tubing_head_pressure_from_table,
}


def compute_perforation_pressures(
    *, wellbore: WellBoreModel | None, **kwargs: typing.Any
) -> NumberArray[OneDimension]:
    """
    Computes perforation pressures using the correlation named by `wellbore.name`.

    :param wellbore: `WellBoreModel` naming a hydraulics correlation. Required; `None` raises.
    :param kwargs: Forwarded to that correlation's `compute_perforation_pressures`.
    :returns: Pressure at each connection.
    :raises ValidationError: If `wellbore` is `None`, or its name isn't recognized.
    """
    if wellbore is None:
        raise ValidationError(
            "Perforation pressures require a `WellBoreModel`; without one, "
            "choose a connection pressure mode in the well-control solver."
        )

    if wellbore.use_tubing_fluid_table:
        return compute_perforation_pressures_from_table(wellbore=wellbore, **kwargs)

    compute = PERFORATION_PRESSURE_SOLVERS.get(wellbore.name)
    if compute is None:
        raise ValidationError(f"Unknown `WellBoreModel` name: {wellbore.name!r}")
    return typing.cast("NumberArray[OneDimension]", compute(model=wellbore.options, **kwargs))


def compute_perforation_pressures_from_table(
    *,
    wellbore: WellBoreModel,
    reference_depth: Number,
    reference_measured_depth: Number,
    reference_pressure: Number,
    connection_oil_rates: NumberArray[OneDimension],
    connection_water_rates: NumberArray[OneDimension],
    connection_gas_rates: NumberArray[OneDimension],
    representative_depths: NumberArray[OneDimension],
    representative_measured_depths: NumberArray[OneDimension],
    connection_fluids: ConnectionFluids,
    is_injector: Boolean,
    branches: BranchTree | None = None,
    out: NumberArray[OneDimension] | None = None,
) -> NumberArray[OneDimension]:
    """
    Computes the pressure at each connection, with the fluids of every stretch of the wellbore read
    from `wellbore.tubing_fluid_table` at the pressure there, using the correlation named by
    `wellbore.name`.

    :param wellbore: `WellBoreModel` naming a hydraulics correlation, with `tubing_fluid_table`.
    :param reference_depth: The well's BHP/THP reporting datum.
    :param reference_measured_depth: Measured depth along the wellbore of `reference_depth`.
    :param reference_pressure: Pressure at `reference_depth`.
    :param connection_oil_rates: Each connection's own oil rate, at reservoir conditions.
    :param connection_water_rates: Each connection's own water rate, at reservoir conditions.
    :param connection_gas_rates: Each connection's own gas rate, at reservoir conditions.
    :param representative_depths: One vertical depth per connection.
    :param representative_measured_depths: One measured depth along the wellbore per connection.
    :param connection_fluids: Reservoir conditions at each connection.
    :param is_injector: Whether this well is an injector.
    :param branches: How the branches of the wellbore join. A single bore if not given.
    :param out: Optional preallocated output array, one entry per connection.
    :returns: Pressure at each connection.
    :raises ValidationError: If `wellbore` has no `tubing_fluid_table`, or its name isn't
        recognized.
    :raises ValueError: If the per-connection inputs don't all have the same length, or `out`
        is the wrong length.
    """
    if wellbore.tubing_fluid_table is None:
        raise ValidationError("This needs a `WellBoreModel` with `tubing_fluid_table`.")

    walk = PERFORATION_PRESSURE_FROM_TABLE_WALKS.get(wellbore.name)
    if walk is None:
        raise ValidationError(f"Unknown `WellBoreModel` name: {wellbore.name!r}")

    count = len(representative_depths)
    if not (
        len(representative_measured_depths)
        == len(connection_oil_rates)
        == len(connection_water_rates)
        == len(connection_gas_rates)
        == len(connection_fluids.pressures)
        == count
    ):
        raise ValueError("All per-connection inputs must have the same length.")
    if out is not None and len(out) != count:
        raise ValueError("If given, `out` must have one entry per connection.")

    pressures = (
        typing.cast("NumberArray[OneDimension]", out)
        if out is not None
        else typing.cast(
            "NumberArray[OneDimension]",
            np.empty(count, dtype=np.asarray(representative_depths).dtype),
        )
    )
    walk(
        model=wellbore.options,
        reference_depth=reference_depth,
        reference_measured_depth=reference_measured_depth,
        reference_pressure=reference_pressure,
        connection_oil_rates=connection_oil_rates,
        connection_water_rates=connection_water_rates,
        connection_gas_rates=connection_gas_rates,
        representative_depths=representative_depths,
        representative_measured_depths=representative_measured_depths,
        connection_fluids=connection_fluids,
        tubing_fluid_table=wellbore.tubing_fluid_table,
        is_injector=is_injector,
        branches=make_single_bore_tree(dtype=pressures.dtype) if branches is None else branches,
        pressures=pressures,
    )
    return pressures


def check_tubing_head_pressure(value: Number) -> Number:
    """
    :param value: A tubing head pressure a correlation returned.
    :returns: `value`.
    :raises ValueError: If it is `NaN`: the surface sample lacks a density, a viscosity or a
        surface tension the correlation needs, a well with no flow has no density, or the tubing
        diameter is not positive.
    """
    if math.isnan(value):
        raise ValueError(
            "The tubing head pressure is not defined: the surface sample lacks a density, "
            "viscosity or surface tension the correlation needs, a well with no flow has no "
            "`density`, or the tubing inner diameter is not positive."
        )
    return value


def compute_tubing_head_pressure(
    *, wellbore: WellBoreModel | None, **kwargs: typing.Any
) -> Number:
    """
    Computes tubing head pressure using the correlation named by `wellbore.name`.

    :param wellbore: `WellBoreModel` naming a hydraulics correlation. Required; `None` raises.
    :param kwargs: Forwarded to that correlation's `compute_tubing_head_pressure`.
    :returns: Tubing head pressure.
    :raises ValidationError: If `wellbore` is `None`, or its name isn't recognized.
    """
    if wellbore is None:
        raise ValidationError(
            "Tubing head pressure requires a `WellBoreModel` or VFP table "
            "assigned to this well; THP control, a `THPLimit`, and THP "
            "reporting all need one. `ConnectionPressureMode` only covers "
            "connection-to-connection pressure distribution, "
            "not the datum-to-surface relationship."
        )

    compute = THP_SOLVERS.get(wellbore.name)
    if compute is None:
        raise ValidationError(f"Unknown `WellBoreModel` name: {wellbore.name!r}")
    return check_tubing_head_pressure(
        typing.cast(Number, compute(model=wellbore.options, **kwargs))
    )


def compute_tubing_head_pressure_from_table(
    *, wellbore: WellBoreModel | None, **kwargs: typing.Any
) -> Number:
    """
    Computes tubing head pressure by marching up the tubing with the fluids of `wellbore.tubing_fluid_table`,
    using the correlation named by `wellbore.name`.

    :param wellbore: `WellBoreModel` naming a hydraulics correlation, with `tubing_fluid_table`.
    :param kwargs: Forwarded to that correlation's `compute_tubing_head_pressure_from_table`,
        except for `tubing_fluid_table`, which is `wellbore.tubing_fluid_table`.
    :returns: Tubing head pressure.
    :raises ValidationError: If `wellbore` is `None` or has no `tubing_fluid_table`, or its name isn't
        recognized.
    """
    if wellbore is None or wellbore.tubing_fluid_table is None:
        raise ValidationError("This needs a `WellBoreModel` with `tubing_fluid_table`.")

    compute = THP_FROM_TABLE_SOLVERS.get(wellbore.name)
    if compute is None:
        raise ValidationError(f"Unknown `WellBoreModel` name: {wellbore.name!r}")
    return check_tubing_head_pressure(
        typing.cast(
            Number,
            compute(
                model=wellbore.options,
                tubing_fluid_table=wellbore.tubing_fluid_table,
                **kwargs,
            ),
        )
    )
