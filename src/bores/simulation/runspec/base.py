"""Run-level configuration, passed through `ScheduleContext.runspec`."""

import datetime

import attrs
from typing_extensions import Self

from bores.constants import Constants
from bores.simulation.runspec.options.disable import DisabledComponents
from bores.simulation.runspec.options.memory import MemoryOptions
from bores.simulation.runspec.options.model import (
    EquilibrationOptions,
    ModelDimensions,
    SaturationOptions,
)
from bores.simulation.runspec.options.newton import NewtonOptions, StepLimitOptions
from bores.simulation.runspec.options.output import OutputOptions
from bores.simulation.runspec.options.physics import PhaseOptions, PhysicsOptions
from bores.simulation.runspec.options.wells import WellSolveOptions
from bores.timestep.control import Timer
from bores.types import Boolean, Phases, UnitConversionTable, UnitSystem
from bores.units import get_conversion_factors, resolve_unit_conversion_table
from bores.updates import UNSET, Change, Unset, collect_changes, update
from bores.validation import ValidationReport, validator

__all__ = ["RunSpec"]


@attrs.frozen(kw_only=True, slots=True, frozen=True)
class RunSpec:
    """Run-level configuration for a simulation."""

    unit_system: UnitSystem = UnitSystem.FIELD
    """Unit system for the run."""

    constants: Constants = attrs.field(factory=Constants)
    """Physical and conversion constants for the run."""

    timer: Timer | None = None
    """The run's time step manager, if one has been attached yet."""

    start_date: datetime.datetime | None = None
    """The run's calendar start date, if the run is calendar-anchored."""

    phases: Phases | None = None
    """
    The fluid phases the model has and which of them exchange components. A deck declares them.
    When `None`, a `SimulationCase` infers them from the PVT tables of its model (see
    `PVT.infer_phases`). Phases given are kept, and refused if the tables cannot provide them.
    """

    saturation_options: SaturationOptions = attrs.field(factory=SaturationOptions)
    """The optional saturation function features the deck switched on with `SATOPTS`."""

    equilibration_options: EquilibrationOptions = attrs.field(factory=EquilibrationOptions)
    """The optional equilibration features the deck switched on with `EQLOPTS`."""

    dimensions: ModelDimensions | None = None
    """The sizes the deck declared for its tables, regions, wells and VFP tables. `None` if it declared none."""

    newton_options: NewtonOptions = attrs.field(factory=NewtonOptions)
    """Newton-Raphson settings for the implicit solvers."""

    step_limit_options: StepLimitOptions = attrs.field(
        default=attrs.Factory(
            lambda self: StepLimitOptions().convert(
                pressure_factor=get_conversion_factors(UnitSystem.FIELD, self.unit_system)[
                    "pressure"
                ]
            ),
            takes_self=True,
        )
    )
    """How much a time step may change the state before it is rejected or cut."""

    physics_options: PhysicsOptions = attrs.field(factory=PhysicsOptions)
    """Which physical effects the model includes and how the state is kept physically consistent."""

    phase_options: PhaseOptions = attrs.field(factory=PhaseOptions)
    """The thresholds that decide whether a phase is present in a cell."""

    output_options: OutputOptions = attrs.field(factory=OutputOptions)
    """What a run reports while it advances."""

    well_solve: WellSolveOptions = attrs.field(
        default=attrs.Factory(
            lambda self: WellSolveOptions(unit_system=self.unit_system), takes_self=True
        )
    )
    """
    Numerical tuning for well-control resolution. Defaults to `WellSolveOptions`'s own defaults, in
    the unit system of the run.
    """

    memory_options: MemoryOptions = attrs.field(
        factory=MemoryOptions, metadata={"digest_unless_default": True}
    )
    """How much memory the run may use before it is refused or stopped."""

    disabled: DisabledComponents = attrs.field(
        factory=DisabledComponents, metadata={"digest_unless_default": True}
    )
    """The parts of the case this run leaves out. Nothing, by default."""

    data_check_only: Boolean = False
    """
    Whether the run only loads and checks its input without simulating (`NOSIM`).

    A run in this mode stops after the model, schedule and settings have been built and validated.
    """

    @validator
    def validate(self, report: ValidationReport) -> None:
        """
        Validates the run's timer and every group of its settings, and checks that they agree with
        each other.

        :param report: Report to add findings to. If not given, raises on any error.
        :raises ValidationError: If no report is given and any error is found.
        """
        for options in (
            self.saturation_options,
            self.equilibration_options,
            self.dimensions,
            self.newton_options,
            self.step_limit_options,
            self.physics_options,
            self.phase_options,
            self.output_options,
            self.well_solve,
            self.memory_options,
        ):
            if options is not None:
                options.validate(report=report)

        if self.well_solve.unit_system != self.unit_system:
            report.error(
                source=self,
                message="The well control and the run spec are in different unit systems.",
            )

        if self.timer is not None:
            self.timer.validate(report=report)
            if self.timer.unit_system != self.unit_system:
                report.error(
                    source=self,
                    message="The timer and the run spec are in different unit systems.",
                )

    def update(
        self,
        *,
        constants: Change[Constants] | Unset = UNSET,
        timer: Change[Timer | None] | Unset = UNSET,
        start_date: Change[datetime.datetime | None] | Unset = UNSET,
        phases: Change[Phases | None] | Unset = UNSET,
        saturation_options: Change[SaturationOptions] | Unset = UNSET,
        equilibration_options: Change[EquilibrationOptions] | Unset = UNSET,
        dimensions: Change[ModelDimensions | None] | Unset = UNSET,
        newton_options: Change[NewtonOptions] | Unset = UNSET,
        step_limit_options: Change[StepLimitOptions] | Unset = UNSET,
        physics_options: Change[PhysicsOptions] | Unset = UNSET,
        phase_options: Change[PhaseOptions] | Unset = UNSET,
        output_options: Change[OutputOptions] | Unset = UNSET,
        well_solve: Change[WellSolveOptions] | Unset = UNSET,
        memory_options: Change[MemoryOptions] | Unset = UNSET,
        disabled: Change[DisabledComponents] | Unset = UNSET,
        data_check_only: Change[Boolean] | Unset = UNSET,
    ) -> Self:
        """
        Returns a copy of the run spec with the fields given changed. Each is a new value, or a
        function of the current one (`newton_options=lambda options: options.update(...)`). See
        `bores.update`. To change the unit system, use `convert`.

        A `timer` that is updated is a fresh timer: its configuration is kept and its elapsed time,
        step count and failure memory start over.

        :returns: The new run spec, or this one if nothing changes.
        :raises ValidationError: If a field is not valid.
        """
        return update(self, **collect_changes(locals()))

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Converts the run spec to a different unit system.

        :param target: Target unit system.
        :param table: Optional conversion table. If not provided, a default table will be used.
        :returns: A new `RunSpec` instance with properties converted to the target unit system.
        """
        if self.unit_system == target:
            return self
        table = resolve_unit_conversion_table(table)

        factors = get_conversion_factors(self.unit_system, target, table=table)
        pressure_factor = factors["pressure"]
        return attrs.evolve(
            self,
            well_solve=self.well_solve.convert(target, table=table),
            timer=self.timer.convert(target, table=table) if self.timer is not None else None,
            step_limit_options=self.step_limit_options.convert(pressure_factor=pressure_factor),
            physics_options=self.physics_options.convert(
                volume_factor=factors["volume"],
                gas_oil_ratio_factor=factors["gas_oil_ratio"],
                oil_gas_ratio_factor=factors["oil_gas_ratio"],
                time_factor=factors["time"],
            ),
            unit_system=target,
        )
