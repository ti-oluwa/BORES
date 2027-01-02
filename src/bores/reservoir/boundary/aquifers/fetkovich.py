"""
The Fetkovich aquifer.

References:
    Fetkovich, M. J. (1971). A simplified approach to water influx calculations - finite aquifer
        systems. Journal of Petroleum Technology 23(7), 814-828.
    Ahmed, T. (2010). Reservoir Engineering Handbook, 4th ed. Gulf Professional Publishing,
        Burlington.

The recurrence is Fetkovich (1971) Eqs. 8 to 10 and the initial encroachable water his Eq. 3, as
the class documents. BORES moves the aquifer's pressure to the depth of the faces it keeps when a
face has no solver row (`restrict_to_faces`), which the paper does not have.
"""

import math
import typing

import attrs
import numba
import numpy as np
from typing_extensions import Self

from bores.constants import c
from bores.deck.file import DeckFile
from bores.errors import ValidationError
from bores.reservoir.boundary.base import (
    BoundaryCondition,
    BoundaryConditionType,
    InitialPressureFactory,
    require_finite,
    require_positive,
)
from bores.types import Boolean, Integer, Number, UnitConversionTable, UnitSystem
from bores.units import get_conversion_factors
from bores.utils import scale

__all__ = [
    "FetkovichAquifer",
    "compute_incremental_influx",
    "load_fetkovich_aquifer",
    "load_fetkovich_aquifer_from_record",
]


@numba.njit(cache=True)
def compute_incremental_influx(
    previous_cumulative_influx: Number,
    previous_aquifer_pressure: Number,
    boundary_pressure: Number,
    productivity_index: Number,
    initial_encroachable_water: Number,
    initial_pressure: Number,
    elapsed_time: Number,
) -> tuple[Number, Number, Number]:
    """
    Computes one Fetkovich (1971) recursive step.

    A pure function of its arguments that reads no workspace state and
    writes nothing. Safe to call every Newton/Picard iteration within a
    single not yet accepted timestep (each call with the same arguments
    returns the same result); the caller decides separately whether to
    treat this as a trial value or to write the result into `AquiferWorkspace`
    as the new committed state:

        ΔWe = (We_i/p_i) · (p̄_a - p̄_R) · [1 - exp(-J·p_i·Δt / We_i)]

        We_new = We_previous + ΔWe

        p̄_a,new = p_i · (1 - We_new/We_i)

    where `p̄_a` is the aquifer's own average pressure (declining as it
    depletes) and `p̄_R` is the current reservoir boundary pressure driving
    the influx.

    :param previous_cumulative_influx: `We` as of the last committed
        state (reservoir volume).
    :param previous_aquifer_pressure: The aquifer's own average pressure
        as of the last committed state (pressure).
    :param boundary_pressure: Current reservoir boundary pressure driving
        the influx this step (pressure) - a trial value mid-iteration, or
        the accepted value when committing.
    :param productivity_index: Aquifer productivity index `J` (volume/time/pressure).
    :param initial_encroachable_water: `We_i`, the aquifer's total
        encroachable capacity (reservoir volume).
    :param initial_pressure: `p_i`, the aquifer's initial pressure (pressure).
    :param elapsed_time: Time since the last committed state (time).
    :returns: `(new_cumulative_influx, new_aquifer_pressure, d_influx_d_boundary_pressure)`,
        computed from the last committed state and `boundary_pressure`, not written anywhere.
        The last value is how much the cumulative influx changes per unit of boundary
        pressure, for the Newton Jacobian.
    """
    pressure_drop = previous_aquifer_pressure - boundary_pressure
    exponent = -productivity_index * initial_pressure * elapsed_time / initial_encroachable_water
    capacity_factor = (initial_encroachable_water / initial_pressure) * (1.0 - np.exp(exponent))
    incremental_influx = capacity_factor * pressure_drop
    new_cumulative_influx = previous_cumulative_influx + incremental_influx
    new_aquifer_pressure = initial_pressure * (
        1.0 - new_cumulative_influx / initial_encroachable_water
    )
    return new_cumulative_influx, new_aquifer_pressure, -capacity_factor


@attrs.frozen(slots=True)
class FetkovichAquifer(BoundaryCondition):
    """
    Parameters for a water influx aquifer using the Fetkovich (1971)
    simplified material-balance approximation for a finite aquifer.

    A pure parameter container that resolves its physical or calibrated
    inputs into `J` (productivity index) and `We_i` (initial encroachable
    water) once at construction, and carries no other state. The
    recurrence itself (`compute_incremental_influx`) is a free function
    operating on `AquiferWorkspace` arrays.

    This class never runs on the hot path, only compiles into one row of
    `CompiledAquifers`.

    Models the aquifer as a finite tank with a fixed total encroachable
    water capacity, draining into the reservoir through a productivity
    index in the same way a well drains a reservoir. Unlike Carter-Tracy
    (a transient solution to the diffusivity equation), Fetkovich is a
    pseudo-steady-state approximation. It is simpler, cheaper, and depletes
    exactly once its capacity is exhausted, at the cost of some accuracy
    early in an aquifer's transient response.

    **Fetkovich recurrence** (Fetkovich, 1971, Eqs. 8-10; see also Ahmed,
    Reservoir Engineering Handbook, Fetkovich chapter):

        ΔWe_n = (We_i/p_i) · (p̄_a,n-1 - p̄_R,n) · [1 - exp(-J·p_i·Δt_n / We_i)]
        We_n = We_n-1 + ΔWe_n
        p̄_a,n = p_i · (1 - We_n/We_i)

    where:

    - `We_n` - cumulative influx at step n (reservoir volume).
    - `p̄_a,n` - the aquifer's own average pressure at step n, declining
      linearly with cumulative fractional depletion.
    - `p̄_R,n` - current reservoir boundary pressure.
    - `J` - aquifer productivity index (volume/time/pressure).
    - `We_i` - initial encroachable water (the aquifer's total capacity).
    - `p_i` - initial aquifer pressure.

    The influx rate for a timestep is the incremental influx divided by
    the elapsed time: `q_n = ΔWe_n / Δt_n`.

    **Initial encroachable water** (Fetkovich, 1971, Eq. 3):

        We_i = c_t * W_i * p_i

    where `W_i` is the initial volume of water in the aquifer (reservoir
    volume) and `c_t` is total aquifer compressibility.

    **Aquifer productivity index**, physical-properties mode only
    (pseudo-steady-state radial flow, FIELD units, bbl/day/psi; Ahmed,
    Reservoir Engineering Handbook):

        J = 0.00708 * k * h * f / [μ_w * (ln(r_e/r_w) - 0.75)]

    where `f = θ/360` is the encroachment angle fraction. The `-0.75`
    pseudo-steady-state regime constant matches this codebase's own
    `compute_peaceman_well_index`'s `regime_constant=-3/4` convention for
    a no-flow-outer-boundary drainage volume - physically, a finite
    aquifer draining into the reservoir is the same problem as a well
    draining a bounded reservoir, just with the roles of "well" and
    "reservoir" reversed.

    **Three construction modes**:

    *Physical-properties mode*: supply `aquifer_permeability`,
    `aquifer_porosity`, `aquifer_compressibility`, `water_viscosity`,
    `inner_radius`, `outer_radius`, `aquifer_thickness`. Both `J` and
    `We_i` are derived automatically in FIELD units then stored in
    `unit_system` units.

    *Calibrated mode, direct*: supply `aquifer_productivity_index` and
    `initial_encroachable_water` directly. Useful when both are already
    known from a history match.

    *Calibrated mode, from deck*: supply `aquifer_productivity_index`,
    `aquifer_compressibility`, and `initial_aquifer_water_volume`; `We_i`
    is derived as `c_t * W_i * p_i`. This matches the `AQUFETP`
    record exactly, which gives `J`, `c_t`, and `W_i` directly rather than
    `We_i` or aquifer geometry.

    **Unit system**: all user-supplied dimensional inputs must be in
    `unit_system`. Internally, the FIELD-unit constant (0.00708) is
    applied after converting physical-mode inputs to FIELD; `J` and
    `We_i` are then converted back to `unit_system` for storage.

    **References**:

    - Fetkovich, M.J. (1971). *A Simplified Approach to Water Influx
      Calculations - Finite Aquifer Systems.* JPT, 23(7), 814-828.
    - Ahmed, T. (2010). *Reservoir Engineering Handbook*, 4th ed.
      Gulf Professional Publishing. (Fetkovich chapter.)
    """

    condition_type: typing.ClassVar[BoundaryConditionType] = BoundaryConditionType.FLUX

    initial_pressure: Number
    """Initial aquifer pressure in `unit_system` pressure units."""

    aquifer_permeability: Number | None = attrs.field(default=None)
    """Aquifer permeability. Physical mode only."""

    aquifer_porosity: Number | None = attrs.field(default=None)
    """Aquifer porosity (fraction). Physical mode only."""

    aquifer_compressibility: Number | None = attrs.field(default=None)
    """
    Total aquifer compressibility.

    Required in physical mode (derives `J`) and in calibrated
    mode-from-deck (derives `We_i` alongside `initial_aquifer_water_volume`).
    """

    water_viscosity: Number | None = attrs.field(default=None)
    """Water viscosity at reservoir conditions. Physical mode only."""

    inner_radius: Number | None = attrs.field(default=None)
    """Reservoir-aquifer contact radius. Physical mode only."""

    outer_radius: Number | None = attrs.field(default=None)
    """Outer aquifer extent. Physical mode only."""

    aquifer_thickness: Number | None = attrs.field(default=None)
    """Aquifer thickness. Physical mode only."""

    aquifer_productivity_index: Number | None = attrs.field(default=None)
    """
    Pre-computed or history-matched aquifer productivity index `J`
    (volume/time/pressure in `unit_system`). Either calibrated mode only.
    """

    initial_encroachable_water: Number | None = attrs.field(default=None)
    """
    Pre-computed or history-matched `We_i` (reservoir volume in
    `unit_system`). Calibrated mode, direct, only. When `None` in
    calibrated mode, derived from `aquifer_compressibility` and
    `initial_aquifer_water_volume` instead.
    """

    initial_aquifer_water_volume: Number | None = attrs.field(default=None)
    """
    `W_i`, the aquifer's initial water volume (reservoir volume in
    `unit_system`). Calibrated mode-from-deck only - used with
    `aquifer_compressibility` to derive `We_i = c_t * W_i * p_i`. Ignored
    if `initial_encroachable_water` is given directly.
    """

    angle: Number = attrs.field(default=360.0)
    """Aquifer encroachment angle in degrees. Physical mode only."""

    surface: Boolean = attrs.field(default=False)
    """
    Whether the influx is a surface volume of water, as the reference simulator takes that of a
    deck's aquifer, and not a volume at the conditions of the cell it enters.
    """

    unit_system: UnitSystem = attrs.field(default=UnitSystem.FIELD)
    """Unit system for all dimensional parameters."""

    aquifer_id: Integer | None = attrs.field(default=None)
    """
    Aquifer identification number, when built `from_deck`. The `AQUFETP`
    record's own `aquifer_id`, referenced by `AQUANCON` to attach this
    aquifer to grid connections. Record-keeping only; `None` when built
    directly rather than from a deck.
    """

    pvt_table_number: Integer | None = attrs.field(default=None)
    """
    Water PVT table number, usually when built `from_deck`. The `AQUFETP`
    record's own `pvt_table_number`. Record-keeping only; not read
    anywhere in class or the recurrence itself, since `AQUFETP` gives 
    `aquifer_compressibility` directly rather than through a table lookup.
    """

    datum_depth: Number | None = attrs.field(default=None)
    """
    The depth `initial_pressure` is measured at, positive down, in `unit_system` lengths. `None`
    means it is already the pressure at the aquifer's connections. When given, the pressure is
    moved to the mean depth of the connections along `water_gradient` when the model is compiled.
    """

    water_gradient: Number = attrs.field(default=0.0)
    """
    The water pressure gradient (pressure per unit depth, in `unit_system`) that moves
    `initial_pressure` from `datum_depth` to the aquifer's connections. Not read without a
    `datum_depth`.
    """

    productivity_index: Number = attrs.field(default=0.0, init=False, repr=False)
    """Resolved `J` in `unit_system` units. Set on initialization. Compiles into `CompiledAquifers`."""

    encroachable_water: Number = attrs.field(default=0.0, init=False, repr=False)
    """Resolved `We_i` in `unit_system` units. Set on initialization. Compiles into `CompiledAquifers`."""

    def __attrs_post_init__(self) -> None:
        require_positive("initial_pressure", self.initial_pressure)
        require_finite("water_gradient", self.water_gradient)
        if self.datum_depth is not None:
            require_finite("datum_depth", self.datum_depth)
        if not 0.0 < self.angle <= 360.0:
            raise ValidationError(f"`angle` must be above 0 and at most 360; got {self.angle!r}.")

        has_physical = all(
            v is not None
            for v in (
                self.aquifer_permeability,
                self.aquifer_porosity,
                self.aquifer_compressibility,
                self.water_viscosity,
                self.inner_radius,
                self.outer_radius,
                self.aquifer_thickness,
            )
        )
        has_calibrated_direct = (
            self.aquifer_productivity_index is not None
            and self.initial_encroachable_water is not None
        )
        has_calibrated_from_deck = (
            self.aquifer_productivity_index is not None
            and self.aquifer_compressibility is not None
            and self.initial_aquifer_water_volume is not None
        )
        if not (has_physical or has_calibrated_direct or has_calibrated_from_deck):
            raise ValidationError(
                f"{type(self).__name__!r} requires one of:\n"
                "  Physical-properties mode: aquifer_permeability, aquifer_porosity,\n"
                "    aquifer_compressibility, water_viscosity, inner_radius,\n"
                "    outer_radius, aquifer_thickness.\n"
                "  Calibrated mode, direct: aquifer_productivity_index,\n"
                "    initial_encroachable_water.\n"
                "  Calibrated mode, from deck: aquifer_productivity_index,\n"
                "    aquifer_compressibility, initial_aquifer_water_volume."
            )

        if has_physical:
            assert self.inner_radius is not None
            assert self.outer_radius is not None
            assert self.aquifer_permeability is not None
            assert self.aquifer_porosity is not None
            assert self.aquifer_compressibility is not None
            assert self.water_viscosity is not None
            assert self.aquifer_thickness is not None

            for name, value in (
                ("inner_radius", self.inner_radius),
                ("aquifer_permeability", self.aquifer_permeability),
                ("aquifer_porosity", self.aquifer_porosity),
                ("aquifer_compressibility", self.aquifer_compressibility),
                ("water_viscosity", self.water_viscosity),
                ("aquifer_thickness", self.aquifer_thickness),
            ):
                require_positive(name, value)

            if self.outer_radius <= self.inner_radius * math.exp(0.75):
                raise ValidationError(
                    "`outer_radius` must be more than exp(0.75), about 2.12, times "
                    "`inner_radius`: below that the productivity index "
                    "`1 / (ln(r_e / r_w) - 0.75)` is not positive. Got a ratio of "
                    f"{self.outer_radius / self.inner_radius:.3f}."
                )

            if self.unit_system != UnitSystem.FIELD:
                to_field = get_conversion_factors(self.unit_system, UnitSystem.FIELD)
                r_w_ft = self.inner_radius * to_field["length"]
                r_e_ft = self.outer_radius * to_field["length"]
                height_ft = self.aquifer_thickness * to_field["length"]
                compressibility_psi = self.aquifer_compressibility * to_field["compressibility"]
                permeability_md = self.aquifer_permeability * to_field["permeability"]
                viscosity_cp = self.water_viscosity * to_field["viscosity"]
                initial_pressure_psi = self.initial_pressure * to_field["pressure"]
                from_field = get_conversion_factors(UnitSystem.FIELD, self.unit_system)
            else:
                r_w_ft = self.inner_radius
                r_e_ft = self.outer_radius
                height_ft = self.aquifer_thickness
                compressibility_psi = self.aquifer_compressibility
                permeability_md = self.aquifer_permeability
                viscosity_cp = self.water_viscosity
                initial_pressure_psi = self.initial_pressure
                from_field = None

            angle_fraction = self.angle / 360.0
            bbl_to_ft3 = c.BARRELS_TO_CUBIC_FEET

            # J = 0.00708*k*h*f / [μ*(ln(re/rw) - 0.75)]  [bbl/day/psi, FIELD]
            productivity_index_bbl_per_day_psi = (
                0.00708 * permeability_md * height_ft * angle_fraction
            ) / (viscosity_cp * (np.log(r_e_ft / r_w_ft) - 0.75))

            # W_i = pi*(re^2-rw^2)*h*phi*f / BARRELS_TO_CUBIC_FEET  [bbl, FIELD]
            initial_water_volume_bbl = (
                np.pi
                * (r_e_ft**2 - r_w_ft**2)
                * height_ft
                * self.aquifer_porosity
                * angle_fraction
                / bbl_to_ft3
            )
            # We_i = ct * W_i * p_i  [bbl, FIELD]
            encroachable_water_bbl = (
                compressibility_psi * initial_water_volume_bbl * initial_pressure_psi
            )

            # `FIELD` volumes in this codebase are cubic feet, not barrels.
            productivity_index = productivity_index_bbl_per_day_psi * bbl_to_ft3
            encroachable_water = encroachable_water_bbl * bbl_to_ft3
            if from_field is not None:
                productivity_index *= from_field["volume"] / (
                    from_field["time"] * from_field["pressure"]
                )
                encroachable_water *= from_field["volume"]
            object.__setattr__(self, "productivity_index", productivity_index)
            object.__setattr__(self, "encroachable_water", encroachable_water)

        else:
            assert self.aquifer_productivity_index is not None
            require_positive("aquifer_productivity_index", self.aquifer_productivity_index)
            object.__setattr__(self, "productivity_index", self.aquifer_productivity_index)

            if self.initial_encroachable_water is not None:
                object.__setattr__(self, "encroachable_water", self.initial_encroachable_water)
            else:
                assert self.aquifer_compressibility is not None
                assert self.initial_aquifer_water_volume is not None
                object.__setattr__(
                    self,
                    "encroachable_water",
                    self.aquifer_compressibility
                    * self.initial_aquifer_water_volume
                    * self.initial_pressure,
                )

        if self.encroachable_water <= 0:
            raise ValidationError(
                "Resolved `encroachable_water` (We_i) must be positive; got "
                f"{self.encroachable_water!r}. Check that `aquifer_compressibility`/"
                "`aquifer_porosity`/`initial_pressure` are all positive."
            )

    def convert(
        self,
        target: UnitSystem,
        /,
        *,
        table: UnitConversionTable | None = None,
    ) -> Self:
        """
        Returns a new `FetkovichAquifer` with every dimensional field
        rescaled to *target*.

        :param target: Target `UnitSystem`.
        :returns: New `FetkovichAquifer` in *target* units.
        """
        if target == self.unit_system:
            return self

        factors = get_conversion_factors(self.unit_system, target, table=table)
        rate_factor = factors["reservoir_rate"] / factors["pressure"]
        return attrs.evolve(
            self,
            initial_pressure=scale(self.initial_pressure, factors["pressure"]),
            aquifer_permeability=scale(self.aquifer_permeability, factors["permeability"]),
            aquifer_compressibility=scale(
                self.aquifer_compressibility, factors["compressibility"]
            ),
            water_viscosity=scale(self.water_viscosity, factors["viscosity"]),
            inner_radius=scale(self.inner_radius, factors["length"]),
            outer_radius=scale(self.outer_radius, factors["length"]),
            aquifer_thickness=scale(self.aquifer_thickness, factors["length"]),
            aquifer_productivity_index=scale(self.aquifer_productivity_index, rate_factor),
            initial_encroachable_water=scale(self.initial_encroachable_water, factors["volume"]),
            initial_aquifer_water_volume=scale(
                self.initial_aquifer_water_volume, factors["volume"]
            ),
            datum_depth=scale(self.datum_depth, factors["length"]),
            water_gradient=self.water_gradient * factors["pressure"] / factors["length"],
            unit_system=target,
        )

    @typing.overload
    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        aquifer_id: Integer,
        get_initial_pressure: InitialPressureFactory | None = None,
    ) -> Self: ...
    @typing.overload
    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        aquifer_id: None = None,
        get_initial_pressure: InitialPressureFactory | None = None,
    ) -> dict[int, Self]: ...

    @classmethod
    def from_deck(
        cls,
        deck_file: DeckFile,
        *,
        aquifer_id: Integer | None = None,
        get_initial_pressure: InitialPressureFactory | None = None,
    ) -> Self | dict[int, Self]:
        """
        Constructs one or all `FetkovichAquifer` objects from a parsed `DeckFile`.

        Reads the `AQUFETP` keyword (see `load_fetkovich_aquifer`). When `aquifer_id` is
        given, returns a single `FetkovichAquifer` for that aquifer. When `aquifer_id` is
        `None`, returns every aquifer the keyword defines, keyed by their own `aquifer_id`.

        :param deck_file: Parsed `bores.deck.file.DeckFile`.
        :param aquifer_id: Id of a specific aquifer to extract, or `None` for all.
        :param get_initial_pressure: Called with an `AQUFETP` record whose initial
            pressure was defaulted (`1*`) and returns the pressure to use. Without it,
            a defaulted initial pressure is an error.
        :returns: A single `FetkovichAquifer` if `aquifer_id` is given;
            a `dict[int, FetkovichAquifer]` otherwise.
        :raises ValidationError: If the deck has no `AQUFETP` keyword, or
            `aquifer_id` is given but not found in it.
        """
        return typing.cast(
            "Self | dict[int, Self]",
            load_fetkovich_aquifer(
                deck_file,
                aquifer_id=aquifer_id,
                get_initial_pressure=get_initial_pressure,
            ),
        )


def load_fetkovich_aquifer_from_record(
    record: typing.Mapping[str, typing.Any],
    unit_system: UnitSystem,
    *,
    get_initial_pressure: InitialPressureFactory | None = None,
) -> FetkovichAquifer:
    """
    Builds a `FetkovichAquifer` from one `AQUFETP` record.

    :param record: One parsed `AQUFETP` record.
    :param unit_system: The deck's unit system.
    :param get_initial_pressure: Called with `record` to get the initial pressure
        when the record defaults it (`1*`).
    :returns: Constructed `FetkovichAquifer`, with a `FIELD` deck's barrels converted to cubic
        feet. `salt_concentration` is read
        by the deck parser but not consumed here as this codebase has no
        brine tracking wired into `FetkovichAquifer` yet.
    :raises ValidationError: If the record defaults its initial pressure and
        `get_initial_pressure` is not given.
    """
    aquifer_id = record["aquifer_id"]
    initial_pressure = record["initial_pressure"]
    if initial_pressure is None:
        if get_initial_pressure is None:
            raise ValidationError(
                f"`AQUFETP` aquifer {aquifer_id!r} defaults its initial pressure (`1*`), "
                "which is taken from the initial reservoir pressure. Load it through "
                "`load_boundary_conditions` with `reservoir_pressure`, or give the "
                "pressure in the deck."
            )
        initial_pressure = get_initial_pressure(record)

    # A `FIELD` deck gives the water volume in reservoir barrels and the productivity index in
    # barrels per day per psi, while `FIELD` volumes in this codebase are cubic feet.
    volume_factor = c.BARRELS_TO_CUBIC_FEET if unit_system is UnitSystem.FIELD else 1.0
    return FetkovichAquifer(
        aquifer_id=aquifer_id,
        surface=True,
        initial_pressure=initial_pressure,
        aquifer_productivity_index=record["productivity_index"] * volume_factor,
        aquifer_compressibility=record["total_compressibility"],
        initial_aquifer_water_volume=record["initial_water_volume"] * volume_factor,
        pvt_table_number=record["pvt_table_number"],
        unit_system=unit_system,
    )


@typing.overload
def load_fetkovich_aquifer(
    deck_file: DeckFile,
    *,
    aquifer_id: Integer,
    get_initial_pressure: InitialPressureFactory | None = None,
) -> FetkovichAquifer: ...
@typing.overload
def load_fetkovich_aquifer(
    deck_file: DeckFile,
    *,
    aquifer_id: None = None,
    get_initial_pressure: InitialPressureFactory | None = None,
) -> dict[int, FetkovichAquifer]: ...


def load_fetkovich_aquifer(
    deck_file: DeckFile,
    *,
    aquifer_id: Integer | None = None,
    get_initial_pressure: InitialPressureFactory | None = None,
) -> FetkovichAquifer | dict[int, FetkovichAquifer]:
    """
    Loads one or all `AQUFETP` aquifers of a deck as `FetkovichAquifer`s.

    :param deck_file: Parsed `bores.deck.file.DeckFile`.
    :param aquifer_id: Id of a specific aquifer to load, or `None` for all.
    :param get_initial_pressure: Called with an `AQUFETP` record whose initial pressure
        was defaulted (`1*`) and returns the pressure to use. Without it, a defaulted
        initial pressure is an error.
    :returns: A single `FetkovichAquifer` if `aquifer_id` is given; otherwise a
        `dict[int, FetkovichAquifer]` keyed by aquifer id.
    :raises ValidationError: If the deck has no `AQUFETP` keyword, `aquifer_id` is given
        but not found in it, or an aquifer cannot be built (see
        `load_fetkovich_aquifer_from_record`).
    """
    records = deck_file.get_shared("AQUFETP")
    if not records:
        raise ValidationError("No `AQUFETP` keyword found in the provided deck.")

    if aquifer_id is not None:
        matching = [record for record in records if record["aquifer_id"] == aquifer_id]
        if not matching:
            available = sorted(record["aquifer_id"] for record in records)
            raise ValidationError(
                f"Aquifer {aquifer_id!r} not found in `AQUFETP`. Available: {available}."
            )
        return load_fetkovich_aquifer_from_record(
            matching[0], deck_file.unit_system, get_initial_pressure=get_initial_pressure
        )

    return {
        record["aquifer_id"]: load_fetkovich_aquifer_from_record(
            record, deck_file.unit_system, get_initial_pressure=get_initial_pressure
        )
        for record in records
    }
