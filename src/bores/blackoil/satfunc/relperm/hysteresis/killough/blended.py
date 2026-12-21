"""
Killough (1976) scanning curves with Land (1968) trapping.

- Killough, J.E. (1976). "Reservoir Simulation With History-Dependent Saturation Functions".
  SPE 5106.
"""

import typing

import attrs
import numpy as np

from bores.blackoil.satfunc.relperm.hysteresis.base import (
    BoundingCurves,
    HysteresisRelPermTable,
    ScaledFrame,
    TwoPhaseRelPerms,
    get_imbibition_kwargs,
    query_gas_oil_curves,
    query_oil_water_curves,
    uses_tabular_endpoints,
)
from bores.blackoil.satfunc.relperm.hysteresis.land import (
    rescale_scanning_saturation,
    trap_scanning_saturation,
)
from bores.blackoil.satfunc.relperm.tables import (
    resolve_residual_oil_saturation_gas,
)
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, TableAxisBuffers
from bores.constants import c
from bores.types import (
    Boolean,
    BooleanArray,
    FluidPhase,
    Integer,
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
    RelativePermeabilities,
    RelativePermeabilityDerivatives,
)

__all__ = ["BlendedKilloughRelPermTable"]


@attrs.frozen(slots=True)
class BlendedKilloughRelPermTable(HysteresisRelPermTable):
    """
    Implements the Killough relative permeability hysteresis model/table with Land trapping.

    During primary drainage, the relative permeabilities follow the
    `oil_water_drainage_table` and `gas_oil_drainage_table`.

    When the flow reverses (imbibition) two things happen simultaneously.

    **Land trapping**: a portion of the non-wetting phase becomes
    disconnected. The dynamic residual saturation depends on the saturation
    at the reversal point via Land's formula:

        S_r(S_i) = S_i / (1 + C * S_i),    C = 1 / S_r_max - 1 / S_max

    The dynamic residual is handed to the imbibition table as an endpoint override, so it
    changes the curve of an analytical (parametric) imbibition table. A tabular table has
    fixed endpoints, so its saturation axis is rescaled instead, until the curve ends at the
    trapped saturation (see `tabular_land_trapping`).

    **Killough scanning curves**: between the reversal point and the
    maximum historical saturation, kr follows a scanning curve that
    interpolates between the primary drainage and imbibition bounds.

    Both two-phase (`TwoPhaseRelPermTable`) and full three-phase
    (`RelativePermeabilityTable`) backing tables are supported. Wetting
    and non-wetting phase roles are resolved through the canonical API
    (`get_oil_water_wetting_phase` / `get_gas_oil_wetting_phase`) so the
    model is wettability-agnostic.

    The saturation history is passed as keyword arguments to `evaluate`, `derivatives` and
    `evaluate_with_derivatives`. A sub-system (oil-water or gas-oil) whose history is not
    supplied stays on its primary drainage curves, which is the correct behaviour for the first
    drainage cycle. Imbibition curves are only evaluated for a sub-system that has history and an
    imbibition curve that differs from its drainage curve.

    With end-point scaling (`endpoints` and `imbibition_endpoints`), the drainage curves are
    scaled to the drainage end-points and the imbibition curves to the imbibition ones, and Land
    trapping and the stretch of a tabular imbibition curve take each cell's end-points where they
    take the tables' otherwise: the most trapped is the cell's imbibition critical saturation,
    and the largest saturation that of its drainage curves.
    """

    scales_parametric_imbibition: typing.ClassVar[Boolean] = True

    scanning_interpolation_exponent: Number = 1.0
    """Killough scanning curve interpolation exponent *n* (1 = linear)."""

    def compute(
        self,
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        *,
        with_derivatives: Boolean,
        max_water_saturation: NumberOrArray[NDimension] | None = None,
        max_gas_saturation: NumberOrArray[NDimension] | None = None,
        water_imbibition_flag: bool | BooleanArray[NDimension] | None = None,
        gas_imbibition_flag: bool | BooleanArray[NDimension] | None = None,
        water_reversal_saturation: NumberOrArray[NDimension] | None = None,
        gas_reversal_saturation: NumberOrArray[NDimension] | None = None,
        min_water_saturation: NumberOrArray[NDimension] | None = None,
        min_gas_saturation: NumberOrArray[NDimension] | None = None,
        endpoints: CellEndpoints | None = None,
        imbibition_endpoints: CellEndpoints | None = None,
        axis_buffers: TableAxisBuffers | None = None,
        imbibition_overrides: dict[str, NumberArray[OneDimension]] | None = None,
        **kwargs: typing.Any,
    ) -> tuple[RelativePermeabilities, RelativePermeabilityDerivatives | None]:
        """
        Returns relative permeabilities, and optionally their nine derivatives, in one pass.

        This is the one implementation behind `evaluate`, `derivatives` and
        `evaluate_with_derivatives`. Each bounding curve is queried once, the scanning weights
        are shared between the curves that scan over the same saturation, and the mixing rule
        and its derivatives are applied in the same loop for the built-in rules.

        :param water_saturation: Water saturation (fraction) - scalar or array.
        :param oil_saturation: Oil saturation (fraction) - scalar or array.
        :param gas_saturation: Gas saturation (fraction) - scalar or array.
        :param with_derivatives: Whether to also compute the derivatives.
        :param max_water_saturation: Historical maximum water saturation per cell.
        :param max_gas_saturation: Historical maximum gas saturation per cell.
        :param water_imbibition_flag: Per-cell flag, true while water saturation increases.
        :param gas_imbibition_flag: Per-cell flag, true while gas saturation increases.
        :param water_reversal_saturation: Water saturation at the last reversal. Defaults to
            `max_water_saturation`.
        :param min_gas_saturation: Historical minimum gas saturation per cell. Not used by this
            model.
        :param min_water_saturation: Historical minimum water saturation per cell. Not used by the
            Killough model.
        :param gas_reversal_saturation: Gas saturation at the last reversal. Defaults to
            `max_gas_saturation`.
        :param endpoints: Each cell's drainage end-points, or `None` for the tables' own.
        :param imbibition_endpoints: Each cell's imbibition end-points. Those of the imbibition
            table when not given and `endpoints` is.
        :param axis_buffers: Scaling buffers, at least as large as the number of cells.
        :param imbibition_overrides: Each cell's imbibition end-points as the keywords a
            parametric imbibition curve takes, and Land's relation uses.
        :param kwargs: Extra arguments forwarded to the backing tables, such as residual
            saturation overrides for analytical models.
        :return: The relative permeabilities and, when requested, their derivatives
            (otherwise `None`).
        """
        inputs, history = self.prepare_scan_inputs(
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            max_water_saturation=max_water_saturation,
            max_gas_saturation=max_gas_saturation,
            water_imbibition_flag=water_imbibition_flag,
            gas_imbibition_flag=gas_imbibition_flag,
            water_reversal_saturation=water_reversal_saturation,
            gas_reversal_saturation=gas_reversal_saturation,
        )
        size = inputs.size
        sw, so, sg = inputs.sw, inputs.so, inputs.sg
        water_reversal, gas_reversal = inputs.water_reversal, inputs.gas_reversal
        use_water_hysteresis = inputs.use_water_hysteresis
        use_gas_hysteresis = inputs.use_gas_hysteresis
        gas_is_non_wetting = inputs.gas_is_non_wetting
        frame = self.resolve_frame(
            size=size,
            endpoints=endpoints,
            imbibition_endpoints=imbibition_endpoints,
            axis_buffers=axis_buffers,
        )
        drainage_scaling = (
            {}
            if frame is None
            else {"endpoints": frame.drainage, "axis_buffers": frame.axis_buffers}
        )

        # Bounding curves
        drainage_water_system = self.oil_water_drainage_table
        drainage_gas_system = self.gas_oil_drainage_table
        curve_arguments = dict(
            water_saturation=sw,
            oil_saturation=so,
            gas_saturation=sg,
            with_derivatives=with_derivatives,
        )
        gas_oil_arguments = {
            **curve_arguments,
            "connate_water_saturation": self.get_connate_water_saturation(),
        }

        krw_d, kro_water_d, dkrw_d, dkro_water_d = query_oil_water_curves(
            table=drainage_water_system, **curve_arguments, **drainage_scaling, **kwargs
        )
        kro_gas_d, krg_d, dkro_gas_d, dkrg_d = query_gas_oil_curves(
            table=drainage_gas_system, **gas_oil_arguments, **drainage_scaling, **kwargs
        )

        krw_i, kro_water_i, dkrw_i, dkro_water_i = krw_d, kro_water_d, dkrw_d, dkro_water_d
        if use_water_hysteresis and frame is not None:
            krw_i, kro_water_i, dkrw_i, dkro_water_i = self.scan_scaled_oil_water(
                frame=frame,
                size=size,
                curve_arguments=curve_arguments,
                gas_saturation=sg,
                water_reversal=typing.cast("NumberArray[OneDimension]", water_reversal),
                with_derivatives=with_derivatives,
                kwargs=kwargs,
            )
        elif use_water_hysteresis:
            imbibition_table = self.oil_water_imbibition_table
            water_table = imbibition_table or drainage_water_system
            land_kwargs = self.get_land_override_kwargs_water(
                size=size,
                gas_saturation=sg,
                water_reversal=typing.cast("NumberArray[OneDimension]", water_reversal),
                table=water_table,
                kwargs=get_imbibition_kwargs(
                    table=imbibition_table,
                    drainage_table=drainage_water_system,
                    kwargs=kwargs,
                    imbibition_overrides=imbibition_overrides,
                ),
                imbibition_overrides=imbibition_overrides,
                drainage_kwargs=kwargs,
            )
            water_arguments = curve_arguments
            water_scale = None
            if (
                self.tabular_land_trapping
                and uses_tabular_endpoints(water_table)
                and self.get_oil_water_wetting_phase() == FluidPhase.WATER
            ):
                water_residual = self.get_land_residual_oil_water(
                    size=size,
                    gas_saturation=sg,
                    water_reversal=typing.cast("NumberArray[OneDimension]", water_reversal),
                )
                if water_residual is not None:
                    rescaled_water = np.empty_like(sw)
                    water_scale = np.empty_like(sw)
                    rescale_scanning_saturation(
                        size=size,
                        saturation=sw,
                        reversal_saturation=typing.cast(
                            "NumberArray[OneDimension]", water_reversal
                        ),
                        trapped_saturation=water_residual,
                        on_wetting_axis=True,
                        table_start=water_table.get_connate_water_saturation(),
                        table_end=1.0 - water_table.get_residual_oil_saturation_water(),
                        saturation_epsilon=1e-12,
                        out_saturation=rescaled_water,
                        out_scale=water_scale,
                    )
                    water_arguments = {
                        **curve_arguments,
                        "water_saturation": rescaled_water,
                        "oil_saturation": np.maximum(1.0 - rescaled_water - sg, 0.0),
                    }

            if imbibition_table is not None and imbibition_table is not drainage_water_system:
                krw_i, kro_water_i, dkrw_i, dkro_water_i = query_oil_water_curves(
                    table=imbibition_table, **water_arguments, **land_kwargs
                )
            elif land_kwargs is not kwargs or water_scale is not None:
                krw_i, kro_water_i, dkrw_i, dkro_water_i = query_oil_water_curves(
                    table=drainage_water_system, **water_arguments, **land_kwargs
                )

            if water_scale is not None and with_derivatives:
                assert dkrw_i is not None
                assert dkro_water_i is not None
                dkrw_i = typing.cast("NumberOrArray[OneDimension]", dkrw_i * water_scale)
                dkro_water_i = typing.cast(
                    "NumberOrArray[OneDimension]", dkro_water_i * water_scale
                )

        kro_gas_i, krg_i, dkro_gas_i, dkrg_i = kro_gas_d, krg_d, dkro_gas_d, dkrg_d
        if use_gas_hysteresis and frame is not None:
            (kro_gas_i, krg_i, dkro_gas_i, dkrg_i), trapped_gas = self.scan_scaled_gas_oil(
                frame=frame,
                size=size,
                gas_oil_arguments=gas_oil_arguments,
                water_saturation=sw,
                gas_reversal=typing.cast("NumberArray[OneDimension]", gas_reversal),
                with_derivatives=with_derivatives,
                kwargs=kwargs,
            )
            if gas_is_non_wetting:
                history = history._replace(gas_trapped_saturation=trapped_gas)
        elif use_gas_hysteresis:
            imbibition_table = self.gas_oil_imbibition_table
            gas_table = imbibition_table or drainage_gas_system
            land_kwargs = self.get_land_override_kwargs_gas(
                size=size,
                water_saturation=sw,
                gas_reversal=typing.cast("NumberArray[OneDimension]", gas_reversal),
                table=gas_table,
                kwargs=get_imbibition_kwargs(
                    table=imbibition_table,
                    drainage_table=drainage_gas_system,
                    kwargs=kwargs,
                    imbibition_overrides=imbibition_overrides,
                ),
                imbibition_overrides=imbibition_overrides,
                drainage_kwargs=kwargs,
            )
            gas_residual = None
            if not uses_tabular_endpoints(gas_table) or self.tabular_land_trapping:
                gas_residual = self.get_land_residual_gas(
                    size=size,
                    water_saturation=sw,
                    gas_reversal=typing.cast("NumberArray[OneDimension]", gas_reversal),
                )

            gas_arguments = gas_oil_arguments
            gas_scale = None
            if gas_residual is not None and uses_tabular_endpoints(gas_table):
                rescaled_gas = np.empty_like(sg)
                gas_scale = np.empty_like(sg)
                connate_water = self.get_connate_water_saturation()
                rescale_scanning_saturation(
                    size=size,
                    saturation=sg,
                    reversal_saturation=typing.cast("NumberArray[OneDimension]", gas_reversal),
                    trapped_saturation=gas_residual,
                    on_wetting_axis=False,
                    table_start=gas_table.get_residual_gas_saturation(),
                    table_end=1.0
                    - connate_water
                    - resolve_residual_oil_saturation_gas(
                        gas_oil_table=gas_table, connate_water_saturation=connate_water
                    ),
                    saturation_epsilon=1e-12,
                    out_saturation=rescaled_gas,
                    out_scale=gas_scale,
                )
                gas_arguments = {
                    **gas_oil_arguments,
                    "gas_saturation": rescaled_gas,
                    "oil_saturation": np.maximum(1.0 - sw - rescaled_gas, 0.0),
                }

            if gas_is_non_wetting:
                if gas_residual is not None:
                    trapped_gas = gas_residual
                else:
                    trapped_gas = np.full(
                        1, gas_table.get_residual_gas_saturation(), dtype=sw.dtype
                    )
                history = history._replace(
                    gas_trapped_saturation=typing.cast("NumberArray[OneDimension]", trapped_gas)
                )

            if imbibition_table is not None and imbibition_table is not drainage_gas_system:
                kro_gas_i, krg_i, dkro_gas_i, dkrg_i = query_gas_oil_curves(
                    table=imbibition_table, **gas_arguments, **land_kwargs
                )
            elif land_kwargs is not kwargs or gas_scale is not None:
                kro_gas_i, krg_i, dkro_gas_i, dkrg_i = query_gas_oil_curves(
                    table=drainage_gas_system, **gas_arguments, **land_kwargs
                )

            if gas_scale is not None and with_derivatives:
                assert dkro_gas_i is not None
                assert dkrg_i is not None
                dkro_gas_i = typing.cast("NumberOrArray[OneDimension]", dkro_gas_i * gas_scale)
                dkrg_i = typing.cast("NumberOrArray[OneDimension]", dkrg_i * gas_scale)

        curves = BoundingCurves(
            krw_d=typing.cast("NumberOrArray[OneDimension]", krw_d),
            krw_i=typing.cast("NumberOrArray[OneDimension]", krw_i),
            kro_water_d=typing.cast("NumberOrArray[OneDimension]", kro_water_d),
            kro_water_i=typing.cast("NumberOrArray[OneDimension]", kro_water_i),
            kro_gas_d=typing.cast("NumberOrArray[OneDimension]", kro_gas_d),
            kro_gas_i=typing.cast("NumberOrArray[OneDimension]", kro_gas_i),
            krg_d=typing.cast("NumberOrArray[OneDimension]", krg_d),
            krg_i=typing.cast("NumberOrArray[OneDimension]", krg_i),
            dkrw_d=typing.cast("NumberOrArray[OneDimension] | None", dkrw_d),
            dkrw_i=typing.cast("NumberOrArray[OneDimension] | None", dkrw_i),
            dkro_water_d=typing.cast("NumberOrArray[OneDimension] | None", dkro_water_d),
            dkro_water_i=typing.cast("NumberOrArray[OneDimension] | None", dkro_water_i),
            dkro_gas_d=typing.cast("NumberOrArray[OneDimension] | None", dkro_gas_d),
            dkro_gas_i=typing.cast("NumberOrArray[OneDimension] | None", dkro_gas_i),
            dkrg_d=typing.cast("NumberOrArray[OneDimension] | None", dkrg_d),
            dkrg_i=typing.cast("NumberOrArray[OneDimension] | None", dkrg_i),
        )
        return self.scan_bounding_curves(
            inputs=inputs,
            history=history,
            curves=curves,
            scanning_exponent=self.scanning_interpolation_exponent,
            gas_translated_scanning=False,
            with_derivatives=with_derivatives,
            frame=frame,
        )

    def scan_scaled_oil_water(
        self,
        *,
        frame: ScaledFrame,
        size: Integer,
        curve_arguments: dict[str, typing.Any],
        gas_saturation: NumberArray[OneDimension],
        water_reversal: NumberArray[OneDimension],
        with_derivatives: Boolean,
        kwargs: dict[str, typing.Any],
    ) -> TwoPhaseRelPerms:
        """
        Returns the oil-water imbibition curves of cells with their own end-points: the imbibition
        table scaled to the imbibition end-points, read where Land trapping with the cells'
        end-points stretches the water saturation to, with slopes with respect to water.

        :param frame: The cells' end-points.
        :param size: Number of cells.
        :param curve_arguments: The saturations the drainage curves were read at.
        :param gas_saturation: Gas saturation of every cell.
        :param water_reversal: Water saturation at each cell's last reversal.
        :param with_derivatives: Whether to read the slopes.
        :param kwargs: Extra arguments forwarded to the backing tables.
        :returns: Water and oil on the imbibition curve, and their slopes.
        """
        imbibition_table = self.oil_water_imbibition_table
        water_table = imbibition_table or self.oil_water_drainage_table
        imbibition = frame.imbibition if imbibition_table is not None else frame.drainage
        arguments = curve_arguments
        scale = None
        if (
            self.tabular_land_trapping
            and self.maximum_residual_oil_saturation_water is not None
            and self.get_oil_water_wetting_phase() == FluidPhase.WATER
        ):
            sw = typing.cast("NumberArray[OneDimension]", curve_arguments["water_saturation"])
            # Oil is largest at the drainage curves' connate water, and its imbibition curve
            # ends where the imbibition curves leave the critical oil.
            largest_oil, curve_end = self.remember(
                key="oil_water_land",
                frame=frame,
                build=lambda: (
                    1.0 - frame.drainage.connate_water,
                    1.0 - imbibition.critical_oil_water,
                ),
            )
            rescaled = np.empty_like(sw)
            scale = np.empty_like(sw)
            trap_scanning_saturation(
                size=size,
                saturation=sw,
                reversal_saturation=water_reversal,
                other_saturation=gas_saturation,
                from_remaining_oil=True,
                on_wetting_axis=True,
                maximum_trapped_saturation=imbibition.critical_oil_water,
                maximum_saturation=largest_oil,
                curve_start=imbibition.connate_water,
                curve_end=curve_end,
                land_epsilon=c.LAND_EPSILON,
                span_epsilon=1e-12,
                out_trapped_saturation=np.empty_like(sw),
                out_saturation=rescaled,
                out_scale=scale,
            )
            arguments = {
                **curve_arguments,
                "water_saturation": rescaled,
                "oil_saturation": np.maximum(1.0 - rescaled - gas_saturation, 0.0),
            }
        krw, kro, dkrw, dkro = query_oil_water_curves(
            table=water_table,
            **arguments,
            endpoints=imbibition,
            axis_buffers=frame.axis_buffers,
            **get_imbibition_kwargs(
                table=imbibition_table,
                drainage_table=self.oil_water_drainage_table,
                kwargs=kwargs,
            ),
        )
        if scale is not None and with_derivatives:
            assert dkrw is not None and dkro is not None
            dkrw = typing.cast("NumberOrArray[OneDimension]", dkrw * scale)
            dkro = typing.cast("NumberOrArray[OneDimension]", dkro * scale)
        return TwoPhaseRelPerms(
            wetting_relperm=krw,
            non_wetting_relperm=kro,
            wetting_relperm_slope=dkrw,
            non_wetting_relperm_slope=dkro,
        )

    def scan_scaled_gas_oil(
        self,
        *,
        frame: ScaledFrame,
        size: Integer,
        gas_oil_arguments: dict[str, typing.Any],
        water_saturation: NumberArray[OneDimension],
        gas_reversal: NumberArray[OneDimension],
        with_derivatives: Boolean,
        kwargs: dict[str, typing.Any],
    ) -> tuple[TwoPhaseRelPerms, NumberArray[OneDimension]]:
        """
        Returns the gas-oil imbibition curves of cells with their own end-points, as
        `scan_scaled_oil_water` does for the oil-water ones, and each cell's trapped gas.

        :param frame: The cells' end-points.
        :param size: Number of cells.
        :param gas_oil_arguments: The saturations the drainage curves were read at, and the
            connate water that places the system in the table.
        :param water_saturation: Water saturation of every cell.
        :param gas_reversal: Gas saturation at each cell's last reversal.
        :param with_derivatives: Whether to read the slopes.
        :param kwargs: Extra arguments forwarded to the backing tables.
        :returns: Oil and gas on the imbibition curve with their slopes with respect to gas, and
            the gas each cell traps, where its gas imbibition ends.
        """
        imbibition_table = self.gas_oil_imbibition_table
        gas_table = imbibition_table or self.gas_oil_drainage_table
        imbibition = frame.imbibition if imbibition_table is not None else frame.drainage
        drainage = frame.drainage
        sg = typing.cast("NumberArray[OneDimension]", gas_oil_arguments["gas_saturation"])
        arguments = gas_oil_arguments
        scale = None
        trapped = typing.cast("NumberArray[OneDimension]", imbibition.critical_gas)
        if self.tabular_land_trapping and self.maximum_residual_gas_saturation is not None:
            # Gas is largest where the drainage curves leave the critical oil, and its imbibition
            # curve ends where the imbibition curves do.
            largest_gas, curve_end = self.remember(
                key="gas_oil_land",
                frame=frame,
                build=lambda: (
                    1.0 - drainage.connate_water - drainage.critical_oil_gas,
                    1.0 - drainage.connate_water - imbibition.critical_oil_gas,
                ),
            )
            rescaled = np.empty_like(sg)
            scale = np.empty_like(sg)
            trapped = typing.cast("NumberArray[OneDimension]", np.empty_like(sg))
            trap_scanning_saturation(
                size=size,
                saturation=sg,
                reversal_saturation=gas_reversal,
                other_saturation=water_saturation,
                from_remaining_oil=False,
                on_wetting_axis=False,
                maximum_trapped_saturation=imbibition.critical_gas,
                maximum_saturation=largest_gas,
                curve_start=imbibition.critical_gas,
                curve_end=curve_end,
                land_epsilon=c.LAND_EPSILON,
                span_epsilon=1e-12,
                out_trapped_saturation=trapped,
                out_saturation=rescaled,
                out_scale=scale,
            )
            arguments = {
                **gas_oil_arguments,
                "gas_saturation": rescaled,
                "oil_saturation": np.maximum(1.0 - water_saturation - rescaled, 0.0),
            }
        kro, krg, dkro, dkrg = query_gas_oil_curves(
            table=gas_table,
            **arguments,
            endpoints=imbibition,
            axis_buffers=frame.axis_buffers,
            **get_imbibition_kwargs(
                table=imbibition_table,
                drainage_table=self.gas_oil_drainage_table,
                kwargs=kwargs,
            ),
        )
        if scale is not None and with_derivatives:
            assert dkro is not None and dkrg is not None
            dkro = typing.cast("NumberOrArray[OneDimension]", dkro * scale)
            dkrg = typing.cast("NumberOrArray[OneDimension]", dkrg * scale)
        return TwoPhaseRelPerms(
            wetting_relperm=kro,
            non_wetting_relperm=krg,
            wetting_relperm_slope=dkro,
            non_wetting_relperm_slope=dkrg,
        ), trapped
