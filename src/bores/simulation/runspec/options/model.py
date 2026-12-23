"""What a deck says about the model a run works on: saturation functions, equilibration, sizes."""

import typing

import attrs
from typing_extensions import Self

from bores.types import (
    Boolean,
    Integer,
)
from bores.updates import update
from bores.validation import ValidationReport, validator

__all__ = [
    "EquilibrationOptions",
    "ModelDimensions",
    "SaturationOptions",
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
