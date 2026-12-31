"""The physics a run solves for: what counts, the limits on it, and when a phase is there."""

import typing

import attrs
import numpy as np
from typing_extensions import Self

from bores.types import Boolean, MiscibilityModel, Number, NumberArray, OneDimension
from bores.updates import update
from bores.utils import scale
from bores.validation import ValidationReport, validator

__all__ = ["PhaseOptions", "PhysicsOptions"]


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

    minimum_pore_volume: Number | NumberArray[OneDimension] | None = attrs.field(
        default=None, eq=attrs.cmp_using(eq=np.array_equal), hash=False
    )
    """
    Pore volume below which a cell takes no part in the flow (`MINPORV`, `MINPV` or `MINPVV`), in
    the pore volume unit of `unit_system` (m³, ft³ or cm³). One number for every cell, or an array
    with one for each cell. `None` when the deck sets none.

    Pore volumes here are the ones at the rock's reference pressure, so the cells this excludes
    are fixed for the whole run and do not change as pressure moves the pore volume.
    """

    minimum_inactive_fraction: Number | None = attrs.field(
        default=None,
        validator=attrs.validators.optional(
            attrs.validators.and_(attrs.validators.ge(0), attrs.validators.le(1))
        ),  # type: ignore[arg-type]
    )
    """
    Part of the grid that must be inactive before the solver evaluates the PVT for the active cells
    only. A group that holds every cell is evaluated on the whole arrays, which is cheaper than a
    gather and a scatter when little would be saved. `None` uses the `MINIMUM_INACTIVE_FRACTION`
    constant of `constants`.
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

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Checks that the solver can take the settings, and warns about one that has no effect.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        report.require(
            condition=self.miscibility == "immiscible",
            source=self,
            message=f"`miscibility` is {self.miscibility!r}, and the solver only supports "
            "'immiscible'.",
        )
        for name in (
            "minimum_pore_volume",
            "maximum_solution_gor_increase_rate",
            "maximum_vaporized_oil_gas_ratio_increase_rate",
        ):
            value = getattr(self, name)
            report.require(
                condition=value is None or bool(np.all((value >= 0.0) & (value < np.inf))),
                source=self,
                message=f"`{name}` must be finite and not negative, or `None`, not {value}.",
            )

        fraction = self.minimum_inactive_fraction
        report.require(
            condition=fraction is None or 0.0 <= fraction <= 1.0,
            source=self,
            message=f"`minimum_inactive_fraction` must be between 0 and 1, or `None`, not {fraction}.",
        )
        constant = self.well_index_regime_constant
        report.require(
            condition=constant is None or bool(np.isfinite(constant)),
            source=self,
            message=f"`well_index_regime_constant` must be finite or `None`, not {constant}.",
        )
        if (
            not self.solution_gor_limit_applies_to_all_cells
            and self.maximum_solution_gor_increase_rate is None
        ):
            report.warn(
                source=self,
                message="`solution_gor_limit_applies_to_all_cells` has no effect without "
                "`maximum_solution_gor_increase_rate`.",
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
        Checks that the thresholds are fractions a saturation or a pressure can be on either side of.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for name in (
            "phase_appearance_tolerance",
            "oil_presence_saturation",
            "gas_presence_saturation",
            "pressure_consistency_tolerance",
        ):
            value = getattr(self, name)
            report.require(
                condition=value is None or 0.0 <= value < 1.0,
                source=self,
                message=f"`{name}` must be at least 0 and below 1, not {value}.",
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
