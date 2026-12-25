import types
import typing

import attrs
import numpy as np

from bores.constants import c
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.precision import get_compute_dtype
from bores.simulation.runspec.options.wells import (
    ConnectionPressureMode,
    UnitFactors,
    WellSolveOptions,
)
from bores.types import (
    Boolean,
    FloatArray,
    Number,
    OneDimension,
    Orientation,
    PhaseValues,
    TwoDimensions,
)
from bores.wells.base import FluidPhase, WellType
from bores.wells.controls import BHPLimit
from bores.wells.factories import make_injector, make_producer, make_well_controls, make_wells
from bores.wells.hydraulics.base import (
    ConnectionFluids,
    SurfaceSample,
    WellBoreModel,
    compile_connection_derivatives,
    compile_connection_fluids,
)
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.hydraulics.gray import gray_wellbore
from bores.wells.hydraulics.hagedorn_brown import hagedorn_brown_wellbore
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.hydraulics.vfp import (
    VFPData,
    VFPFlowType,
    VFPGasFractionType,
    VFPTable,
    VFPTables,
    VFPWaterFractionType,
)
from bores.wells.hydraulics.woldesemayat_ghajar import woldesemayat_ghajar_wellbore
from bores.wells.resolution.system import resolve_wells
from bores.wells.resolution.tubing.heads import build_compiled_heads, compute_heads_kernel
from bores.wells.runtime.compile import (
    CompiledWellSystem,
    InjectorControlModeTag,
    ProducerControlModeTag,
    compile_well_system,
)
from bores.wells.runtime.workspace import WellsWorkspace, build_wells_workspace
from bores.wells.state import ConnectionSample, ConnectionSampleDerivatives
from tests.wells.golden import load_golden

F64 = np.float64


STB = c.STB_TO_CUBIC_FEET


HELD_HEADS = ConnectionPressureMode.HELD_HEADS


SURFACE = SurfaceSample(
    density=40.0,
    viscosity=1.0,
    densities=PhaseValues(50.0, 62.4, 0.06),
    viscosities=PhaseValues(1.0, 0.5, 0.02),
    gas_liquid_surface_tension=20.0,
)


NORMAL = ([3000.0, 3010.0, 3020.0], [0.2, 0.25, 0.3], [0.1, 0.05, 0.12])


CROSSFLOW = ([1500.0, 2500.0, 3500.0], [0.2, 0.25, 0.3], [0.1, 0.05, 0.12])


def get_properties(
    pressure: Number,
    water_saturation: Number,
    gas_saturation: Number,
    *,
    water_vapor: Boolean = False,
) -> tuple[dict[str, PhaseValues | Number], ConnectionSampleDerivatives]:
    """
    Every fluid property of one cell as an explicit function of its unknowns, with exact
    derivatives. Each property depends on pressure and on saturation, so a dependence the well
    derivatives leave out shows up as a mismatch.

    :param pressure: Pressure of the cell.
    :param water_saturation: Water saturation of the cell.
    :param gas_saturation: Gas saturation of the cell.
    :param water_vapor: Whether the gas carries water, a ratio that depends on all three unknowns.
    """
    p, sw, sg = pressure - 3000.0, water_saturation, gas_saturation
    so = 1.0 - sw - sg
    mu_o = (1.0 + 1e-4 * p) * (1.0 + 0.5 * sg)
    mu_w = 0.5 * (1.0 + 2e-5 * p) * (1.0 + 0.1 * sw)
    mu_g = 0.02 * (1.0 + 2e-4 * p)
    d_mu_o = (1e-4 * (1.0 + 0.5 * sg), 0.0, 0.5 * (1.0 + 1e-4 * p))
    d_mu_w = (0.5 * 2e-5 * (1.0 + 0.1 * sw), 0.5 * (1.0 + 2e-5 * p) * 0.1, 0.0)
    d_mu_g = (0.02 * 2e-4, 0.0, 0.0)
    d_so = (0.0, -1.0, -1.0)
    d_sw = (0.0, 1.0, 0.0)
    d_sg = (0.0, 0.0, 1.0)

    def quotient(
        numerator: Number,
        d_numerator: tuple[Number, Number, Number],
        denominator: Number,
        d_denominator: tuple[Number, Number, Number],
    ) -> tuple[Number, Number, Number]:
        return tuple(
            dn / denominator - numerator * dd / denominator**2
            for dn, dd in zip(d_numerator, d_denominator, strict=True)
        )

    d_lo = quotient(so**2, tuple(2.0 * so * d for d in d_so), mu_o, d_mu_o)
    d_lw = quotient(sw**2, tuple(2.0 * sw * d for d in d_sw), mu_w, d_mu_w)
    d_lg = quotient(sg**2, tuple(2.0 * sg * d for d in d_sg), mu_g, d_mu_g)
    values = {
        "mobilities": PhaseValues(so**2 / mu_o, sw**2 / mu_w, sg**2 / mu_g),
        "viscosities": PhaseValues(mu_o, mu_w, mu_g),
        "densities": PhaseValues(
            50.0 + 0.004 * p + 3.0 * sg,
            62.4 + 0.0005 * p + 1.0 * sw,
            5.0 * (pressure / 3000.0) * (1.0 + 0.1 * sw),
        ),
        "sigma": 20.0 + 0.001 * p + 2.0 * sw,
        "fvfs": PhaseValues(
            1.2 - 1e-5 * p + 0.01 * sw + 0.02 * sg,
            1.0 - 1e-6 * p,
            0.01 * 3000.0 / pressure,
        ),
        "rs": 300.0 + 0.05 * p + 100.0 * sg,
        "rv": 1e-7 + 1e-10 * p + 1e-8 * sg,
        "rsw": 15.0 + 0.01 * p + 5.0 * sw,
        "rvw": (2e-5 + 3e-9 * p + 4e-6 * sg + 1e-6 * sw) if water_vapor else 0.0,
    }
    derivatives = ConnectionSampleDerivatives(
        dʎo_dp=d_lo[0], dʎo_dsw=d_lo[1], dʎo_dsg=d_lo[2],
        dʎw_dp=d_lw[0], dʎw_dsw=d_lw[1], dʎw_dsg=d_lw[2],
        dʎg_dp=d_lg[0], dʎg_dsw=d_lg[1], dʎg_dsg=d_lg[2],
        dbo_dp=-1e-5, dbo_dsw=0.01, dbo_dsg=0.02,
        dbw_dp=-1e-6, dbw_dsw=0.0, dbw_dsg=0.0,
        dbg_dp=-0.01 * 3000.0 / pressure**2, dbg_dsw=0.0, dbg_dsg=0.0,
        drs_dp=0.05, drs_dsw=0.0, drs_dsg=100.0,
        drv_dp=1e-10, drv_dsw=0.0, drv_dsg=1e-8,
        drsw_dp=0.01, drsw_dsw=5.0, drsw_dsg=0.0,
        drvw_dp=3e-9 if water_vapor else 0.0,
        drvw_dsw=1e-6 if water_vapor else 0.0,
        drvw_dsg=4e-6 if water_vapor else 0.0,
        dρo_dp=0.004, dρo_dsw=0.0, dρo_dsg=3.0,
        dρw_dp=0.0005, dρw_dsw=1.0, dρw_dsg=0.0,
        dρg_dp=5.0 / 3000.0 * (1.0 + 0.1 * sw), dρg_dsw=5.0 * (pressure / 3000.0) * 0.1,
        dρg_dsg=0.0,
        dμo_dp=d_mu_o[0], dμo_dsw=d_mu_o[1], dμo_dsg=d_mu_o[2],
        dμw_dp=d_mu_w[0], dμw_dsw=d_mu_w[1], dμw_dsg=d_mu_w[2],
        dμg_dp=d_mu_g[0], dμg_dsw=d_mu_g[1], dμg_dsg=d_mu_g[2],
        dσ_dp=0.001, dσ_dsw=2.0, dσ_dsg=0.0,
    )  # fmt: skip
    return values, derivatives


def make_samples(
    pressures: FloatArray[OneDimension] | list[Number],
    water_saturations: FloatArray[OneDimension] | list[Number],
    gas_saturations: FloatArray[OneDimension] | list[Number],
    *,
    water_vapor: Boolean = False,
) -> list[ConnectionSample]:
    samples = []
    for index, state in enumerate(zip(pressures, water_saturations, gas_saturations, strict=True)):
        values, derivatives = get_properties(*state, water_vapor=water_vapor)
        samples.append(
            ConnectionSample(
                cell_index=index,
                pressure=state[0],
                temperature=200.0,
                saturations=PhaseValues(1.0 - state[1] - state[2], state[1], state[2]),
                mobilities=values["mobilities"],
                densities=values["densities"],
                viscosities=values["viscosities"],
                gas_liquid_surface_tension=values["sigma"],
                formation_volume_factors=values["fvfs"],
                solution_gas_oil_ratio=values["rs"],
                vaporized_oil_gas_ratio=values["rv"],
                solution_gas_water_ratio=values["rsw"],
                vaporized_water_gas_ratio=values["rvw"],
                derivatives=derivatives,
            )
        )
    return samples


class Well:
    """One compiled well that can be resolved at chosen cell conditions."""

    def __init__(
        self,
        *,
        kind: str = "producer",
        n: int = 3,
        bhp: Number = 1000.0,
        mode: ConnectionPressureMode = ConnectionPressureMode.UNIFORM_BHP,
        tubing: WellBoreModel | None = None,
        surface_sample: SurfaceSample | None = None,
        allows_crossflow: bool = True,
        d_factor: Number | None = None,
        limits: typing.Any = None,
        injected: FluidPhase = FluidPhase.WATER,
        dtype: np.dtype | type[np.floating] = F64,
        reference_depth: Number | None = None,
        water_vapor: Boolean = False,
    ) -> None:
        self.dtype = dtype
        self.water_vapor = water_vapor
        grid = make_cartesian_grid(nx=1, ny=1, nz=n, dx=50.0, dy=50.0, dz=50.0)
        options = dict(
            surface_location=(25.0, 25.0),
            perforation_depths=(0.0, 50.0 * n),
            reference_depth=25.0 * n if reference_depth is None else reference_depth,
            target_bhp=bhp,
            allows_crossflow=allows_crossflow,
            limits=limits,
        )
        if kind == "producer":
            well, control = make_producer("W", **options)
        else:
            well, control = make_injector("W", injected_phase=injected, **options)
        self.system = compile_well_system(
            make_wells(well),
            make_well_controls(W=control),
            grid,
            permeabilities={orientation: np.full(n, 100.0) for orientation in Orientation},
        )
        if d_factor is not None:
            self.system.d_factors[0] = d_factor
        self.n = n
        self.tubing = tubing
        self.surface_sample = surface_sample
        self.frozen_heads: FloatArray[OneDimension] | None = None
        self.options = WellSolveOptions(connection_pressure_mode=mode)
        self.workspace = build_wells_workspace(
            n_wells=1,
            n_connections=n,
            well_offsets=self.system.perforations.well_offsets,
            dtype=dtype,
        )

    def weigh_column(self, *, fluids: ConnectionFluids) -> FloatArray[OneDimension] | None:
        """
        Weighs the column between the datum and the connections the way the solver does before
        a step: with the rates at rest and the cells' mean pressure for a well with none yet.

        :param fluids: The connection conditions.
        :returns: The head of each connection, `None` if the well has no column to weigh.
        """
        hydrostatic = self.options.connection_pressure_mode == ConnectionPressureMode.HYDROSTATIC
        if self.tubing is None and not hydrostatic:
            return None

        count = len(fluids.pressures)
        rows = self.system.get_flowing_connection_rows(well_row=0)
        inputs = build_compiled_heads(
            compiled_system=self.system, flowing_rows=rows, wellbore_models=[self.tubing]
        )
        heads = np.zeros(count)
        rates = np.zeros(self.system.perforations.well_offsets[-1])
        compute_heads_kernel(
            heads_inputs=inputs,
            flowing_offsets=np.array([0, count], dtype=np.int64),
            flowing_rows=rows,
            fluids=fluids,
            bhps=np.array([np.nan]),
            oil_rates=rates,
            water_rates=rates,
            gas_rates=rates,
            hydrostatic=hydrostatic,
            pressure_per_density_and_depth=float(
                UnitFactors().get_pressure_per_density_and_depth(
                    unit_system=self.options.unit_system
                )
            ),
            heads=heads,
        )
        return heads

    def resolve(
        self,
        pressures: FloatArray[OneDimension] | list[Number],
        water_saturations: FloatArray[OneDimension] | list[Number],
        gas_saturations: FloatArray[OneDimension] | list[Number],
        *,
        bhp: Number | None = None,
        derivatives: bool = False,
        only_binding_thp: bool = False,
        freeze_heads: bool = False,
    ) -> None:
        """
        Resolves the well at the given cell conditions with the compiled pass, with the heads of
        its column out of the connection pressures and added back to the ones it reports.

        :param bhp: Sets the well's bottom-hole pressure target.
        :param derivatives: Whether to compute the derivatives too.
        :param only_binding_thp: Whether a tubing head pressure's derivatives are computed only
            for a well held to it.
        :param freeze_heads: Whether to keep the heads this call weighs for the calls after it, as
            a step holds them, until `frozen_heads` is cleared. The derivatives of a well are
            those with its heads held, so a difference of the rates has to hold them too.
        """
        if bhp is not None:
            self.system.controls.target_bhps[0] = bhp
        samples = make_samples(
            pressures, water_saturations, gas_saturations, water_vapor=self.water_vapor
        )
        fluids = compile_connection_fluids(connection_samples=samples, dtype=self.dtype)
        heads = (
            self.frozen_heads
            if self.frozen_heads is not None
            else self.weigh_column(fluids=fluids)
        )
        if freeze_heads:
            self.frozen_heads = heads
        options = self.options
        if heads is not None:
            fluids.pressures[:] -= heads
            options = attrs.evolve(
                options, connection_pressure_mode=ConnectionPressureMode.HELD_HEADS
            )
        connection_derivatives = (
            compile_connection_derivatives(connection_samples=samples, dtype=self.dtype)
            if derivatives
            else None
        )
        resolve_wells(
            compiled_system=self.system,
            workspace=self.workspace,
            options=options,
            get_tubing_performance=lambda row: self.tubing,
            get_connection_fluids=lambda row: fluids,
            get_surface_sample=(lambda row: self.surface_sample) if self.surface_sample else None,
            get_connection_derivatives=(lambda row: connection_derivatives)
            if derivatives
            else None,
            only_binding_thp=only_binding_thp,
        )
        if heads is not None:
            self.workspace.connection_pressures[:] += heads

    def get_rates(
        self,
        state: list[FloatArray[OneDimension]] | tuple[list[Number], list[Number], list[Number]],
    ) -> tuple[FloatArray[TwoDimensions], FloatArray[TwoDimensions]]:
        """Connection reservoir rates and surface component rates, from the last resolve."""
        workspace = self.workspace
        rates = np.stack(
            [
                workspace.connection_oil_rates,
                workspace.connection_water_rates,
                workspace.connection_gas_rates,
            ],
            axis=1,
        ).astype(F64)
        is_injector = bool(self.system.controls.well_kinds[0] == 1)
        surface = np.zeros_like(rates)
        for index in range(self.n):
            values, _ = get_properties(
                state[0][index], state[1][index], state[2][index], water_vapor=self.water_vapor
            )
            oil_volume, water_volume, gas_volume = values["fvfs"]
            carries = not is_injector
            oil, water, gas = rates[index]
            surface[index] = [
                oil / (oil_volume * STB) + carries * values["rv"] * gas / gas_volume,
                water / (water_volume * STB) + carries * values["rvw"] * gas / gas_volume,
                gas / gas_volume
                + carries * values["rs"] * oil / (oil_volume * STB)
                + carries * values["rsw"] * water / (water_volume * STB),
            ]
        return rates, surface


def assert_derivatives_match(
    well: Well,
    state: tuple[list[Number], list[Number], list[Number]],
    bhp: Number,
    *,
    tolerance: Number = 2e-4,
) -> None:
    """Compares every derivative of `well` at `state` with a central finite difference."""
    _pressures, _water_saturations, _gas_saturations = state
    well.frozen_heads = None
    well.resolve(*state, bhp=bhp, derivatives=True, freeze_heads=True)
    derivatives = get_well_derivatives(
        compiled_system=well.system, workspace=well.workspace, well_row=0
    )
    steps = (0.5, 1e-4, 1e-4)
    for cell in range(well.n):
        for unknown in range(3):

            def solve(
                shift: Number, cell: int = cell, unknown: int = unknown
            ) -> tuple[FloatArray[TwoDimensions], FloatArray[TwoDimensions]]:
                shifted = [np.array(values, dtype=F64) for values in state]
                shifted[unknown][cell] += shift
                well.resolve(*shifted, bhp=bhp)
                return well.get_rates(shifted)

            rates_up, surface_up = solve(steps[unknown])
            rates_down, surface_down = solve(-steps[unknown])
            difference = (rates_up - rates_down) / (2.0 * steps[unknown])
            surface_difference = (surface_up - surface_down) / (2.0 * steps[unknown])
            for connection in range(well.n):
                for phase in range(3):
                    row = 3 * connection + phase
                    column = 3 * cell + unknown
                    np.testing.assert_allclose(
                        derivatives.dq_dx[row, column],
                        difference[connection, phase],
                        rtol=tolerance,
                        atol=1e-5 * np.abs(difference).max(),
                    )
                    np.testing.assert_allclose(
                        derivatives.dqs_dx[row, column],
                        surface_difference[connection, phase],
                        rtol=tolerance,
                        atol=1e-5 * np.abs(surface_difference).max(),
                    )

    step = 1e-5 * bhp
    well.resolve(*state, bhp=bhp + step)
    rates_up, surface_up = well.get_rates(state)
    well.resolve(*state, bhp=bhp - step)
    rates_down, surface_down = well.get_rates(state)
    difference = (rates_up - rates_down) / (2.0 * step)
    surface_difference = (surface_up - surface_down) / (2.0 * step)
    np.testing.assert_allclose(
        derivatives.dq_dbhp, difference, rtol=tolerance, atol=1e-5 * np.abs(difference).max()
    )
    np.testing.assert_allclose(
        derivatives.dqs_dbhp,
        surface_difference,
        rtol=tolerance,
        atol=1e-5 * np.abs(surface_difference).max(),
    )
    np.testing.assert_allclose(
        derivatives.dq_dbhp_well, difference.sum(axis=0), rtol=tolerance, atol=1e-6
    )
    np.testing.assert_allclose(
        derivatives.dqs_dbhp_well,
        surface_difference.sum(axis=0),
        rtol=tolerance,
        atol=1e-6,
    )
    well.frozen_heads = None


WELLBORES = {
    "homogeneous": homogeneous_wellbore,
    "beggs_brill": beggs_and_brill_wellbore,
    "hagedorn_brown": hagedorn_brown_wellbore,
    "gray": gray_wellbore,
    "woldesemayat_ghajar": woldesemayat_ghajar_wellbore,
}


def set_control(
    well: Well,
    mode: InjectorControlModeTag | ProducerControlModeTag,
    *,
    target_rate: Number | None = None,
) -> None:
    well.system.controls.control_modes[0] = mode
    if target_rate is not None:
        well.system.controls.target_rates[0] = target_rate


class DeepWell(Well):
    """A three-connection producer whose perforations are about 7900 ft below the surface."""

    def __init__(
        self,
        *,
        tubing: WellBoreModel,
        surface_sample: SurfaceSample,
        n: int = 3,
        bhp: Number = 3000.0,
    ) -> None:
        top = 7900.0
        grid = make_cartesian_grid(
            nx=1, ny=1, nz=n, dx=50.0, dy=50.0, dz=50.0, origin=(0.0, 0.0, top)
        )
        well, control = make_producer(
            "W",
            surface_location=(25.0, 25.0),
            perforation_depths=(top, top + 50.0 * n),
            reference_depth=top + 25.0 * n,
            target_bhp=bhp,
            allows_crossflow=True,
            limits=None,
        )
        self.dtype = F64
        self.water_vapor = False
        self.system = compile_well_system(
            make_wells(well),
            make_well_controls(W=control),
            grid,
            permeabilities={o: np.full(n, 100.0) for o in Orientation},
        )
        self.n = n
        self.tubing = tubing
        self.surface_sample = surface_sample
        self.frozen_heads = None
        self.options = WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS)
        self.workspace = build_wells_workspace(
            n_wells=1,
            n_connections=n,
            well_offsets=self.system.perforations.well_offsets,
            dtype=F64,
        )


CORRELATIONS = {
    "homogeneous": homogeneous_wellbore,
    "beggs_and_brill": beggs_and_brill_wellbore,
    "hagedorn_brown": hagedorn_brown_wellbore,
    "gray": gray_wellbore,
    "woldesemayat_ghajar": woldesemayat_ghajar_wellbore,
}


FIELDS = (
    "bhps",
    "oil_rates",
    "water_rates",
    "gas_rates",
    "surface_oil_rates",
    "surface_water_rates",
    "surface_gas_rates",
    "thps",
    "active_limit_rows",
    "economic_shutins",
    "connection_pressures",
    "connection_oil_rates",
    "connection_water_rates",
    "connection_gas_rates",
)
"""The `WellsWorkspace` arrays a well pass writes."""


def make_connection_fluids(*, count: int = 3, dtype: np.dtype | None = None) -> ConnectionFluids:
    """The first `count` of the `NORMAL` connection conditions, in the compute precision."""
    dtype = np.dtype(get_compute_dtype()) if dtype is None else dtype
    pressures, water, gas = (values[:count] for values in NORMAL)
    return compile_connection_fluids(
        connection_samples=make_samples(pressures, water, gas), dtype=dtype
    )


def make_crossflow_fluids(*, dtype: np.dtype | None = None) -> ConnectionFluids:
    """The `CROSSFLOW` connection conditions, whose deepest connection is at a higher pressure."""
    dtype = np.dtype(get_compute_dtype()) if dtype is None else dtype
    return compile_connection_fluids(connection_samples=make_samples(*CROSSFLOW), dtype=dtype)


def make_mixed_wells(
    *, n_wells: int = 12, n_connections: int = 3
) -> tuple[CompiledWellSystem, WellsWorkspace]:
    """
    Wells under BHP control, then oil rate control, then THP control, the last third each held
    by a BHP limit that binds, with one well that has a shut connection.
    """
    grid = make_cartesian_grid(nx=n_wells, ny=1, nz=n_connections, dx=50.0, dy=50.0, dz=50.0)
    wells, controls = [], {}
    for index in range(n_wells):
        name = f"W{index}"
        limits = [BHPLimit(min_value=1500.0)] if index >= 2 * n_wells // 3 else None
        well, control = make_producer(
            name,
            surface_location=(50.0 * index + 25.0, 25.0),
            perforation_depths=(0.0, 50.0 * n_connections),
            reference_depth=25.0 * n_connections,
            target_bhp=1000.0,
            limits=limits,
        )
        wells.append(well)
        controls[name] = control
    system = compile_well_system(
        make_wells(*wells),
        make_well_controls(**controls),
        grid,
        permeabilities={
            orientation: np.full(n_wells * n_connections, 100.0) for orientation in Orientation
        },
    )
    workspace = build_wells_workspace(
        n_wells=n_wells,
        n_connections=len(system.perforations.well_indices),
        well_offsets=system.perforations.well_offsets,
    )
    return system, workspace


def resolve_well_workspace(
    well: Well, *, fluids: ConnectionFluids | None = None
) -> WellsWorkspace:
    """
    Resolves a `Well` once with the compiled pass.

    :param well: The well.
    :param fluids: The connection conditions, the first connections of `NORMAL` if not given.
    :returns: The workspace the well was resolved into.
    """
    fluids = make_connection_fluids(count=well.n) if fluids is None else fluids
    sample = well.surface_sample
    resolve_wells(
        compiled_system=well.system,
        workspace=well.workspace,
        options=well.options,
        get_tubing_performance=lambda row: well.tubing,
        get_connection_fluids=lambda row: fluids,
        get_surface_sample=(lambda row: sample) if sample else None,
    )
    return well.workspace


def get_workspace_fields(workspace: WellsWorkspace) -> dict[str, typing.Any]:
    """:returns: The arrays of `FIELDS` of a workspace, by name."""
    return {field: getattr(workspace, field) for field in FIELDS}


def get_golden_workspace(*, source: str = "resolve") -> types.SimpleNamespace:
    """
    The workspace the reference implementation resolved to, held on disk, for the test running
    and the comparison it asks for next.

    :param source: The golden file to read.
    :returns: The arrays of `FIELDS` as attributes.
    """
    return types.SimpleNamespace(**load_golden(source=source))


class WellDerivatives(typing.NamedTuple):
    """One well's derivatives, as views of its place in a `WellsWorkspace`."""

    dq_dx: FloatArray[TwoDimensions]
    """Shape `(3 * n, 3 * n)`. Reservoir-condition connection rates against every cell's unknowns."""

    dqs_dx: FloatArray[TwoDimensions]
    """Shape `(3 * n, 3 * n)`. Surface-condition component rates against every cell's unknowns."""

    dq_dbhp: FloatArray[TwoDimensions]
    """Shape `(n, 3)`. Reservoir-condition connection rates against the bottom-hole pressure."""

    dqs_dbhp: FloatArray[TwoDimensions]
    """Shape `(n, 3)`. Surface-condition component rates against the bottom-hole pressure."""

    dq_dx_well: FloatArray[TwoDimensions]
    """Shape `(n, 3, 3)`. The well's total reservoir rates against each cell's unknowns."""

    dqs_dx_well: FloatArray[TwoDimensions]
    """Shape `(n, 3, 3)`. The well's total surface rates against each cell's unknowns."""

    dq_dbhp_well: FloatArray[OneDimension]
    """Shape `(3,)`. The well's total reservoir rates against its bottom-hole pressure."""

    dqs_dbhp_well: FloatArray[OneDimension]
    """Shape `(3,)`. The well's total surface rates against its bottom-hole pressure."""

    dthp_dbhp: Number
    """The well's tubing head pressure against its bottom-hole pressure, `NaN` if it has none."""

    dthp_dx: FloatArray[TwoDimensions]
    """Shape `(n, 3)`. The well's tubing head pressure against each cell's unknowns."""


def get_well_derivatives(
    *, compiled_system: CompiledWellSystem, workspace: WellsWorkspace, well_row: int
) -> WellDerivatives:
    """
    Reads one well's derivatives from a workspace the compiled pass wrote them into.

    :param compiled_system: The compiled well system `workspace` was resolved against.
    :param workspace: A workspace whose derivatives have been computed.
    :param well_row: The well's row.
    :returns: Views of the well's derivatives.
    """
    offsets = compiled_system.perforations.well_offsets
    start, end = offsets[well_row], offsets[well_row + 1]
    size = 3 * (end - start)
    block = slice(
        workspace.derivative_offsets[well_row], workspace.derivative_offsets[well_row + 1]
    )
    return WellDerivatives(
        dq_dx=workspace.dq_dx_connection[block].reshape(size, size),
        dqs_dx=workspace.dqs_dx_connection[block].reshape(size, size),
        dq_dbhp=workspace.dq_dbhp_connection[start:end],
        dqs_dbhp=workspace.dqs_dbhp_connection[start:end],
        dq_dx_well=workspace.dq_dx_well[start:end],
        dqs_dx_well=workspace.dqs_dx_well[start:end],
        dq_dbhp_well=workspace.dq_dbhp_well[well_row],
        dqs_dbhp_well=workspace.dqs_dbhp_well[well_row],
        dthp_dbhp=workspace.dthp_dbhp[well_row],
        dthp_dx=workspace.dthp_dx[start:end],
    )


def make_vfp_table(
    *,
    well_type: WellType = WellType.PRODUCER,
    number: int = 3,
    datum_depth: Number = 75.0,
    artificial_lift_quantities: tuple[Number, ...] = (0.0,),
    warn_on_extrapolation: bool = False,
    bhp_falls_with_thp: bool = False,
) -> VFPTable:
    """
    A VFP table whose bottom-hole pressure rises with the tubing head pressure (falls, if
    `bhp_falls_with_thp`, so that no tubing head pressure can be found from a bottom-hole
    pressure), the flow rate and the water and gas fractions, and falls with artificial lift. A
    producer table is in liquid rate, an injector table in water rate.
    """
    flows = np.array([0.0, 500.0, 2000.0, 10000.0, 50000.0])
    thps = np.array([100.0, 500.0, 1000.0, 2000.0])
    lifts = np.array(artificial_lift_quantities)
    if well_type == WellType.INJECTOR:
        water_fractions, gas_fractions = np.array([0.0]), np.array([0.0])
    else:
        water_fractions, gas_fractions = np.array([0.0, 0.5, 1.0]), np.array([0.0, 1.0, 5.0])
    base = 2500.0 if well_type == WellType.INJECTOR else 600.0
    slope = 0.05 if well_type == WellType.INJECTOR else 0.02
    flow_grid, thp_grid, water_grid, gas_grid, lift_grid = np.meshgrid(
        flows, thps, water_fractions, gas_fractions, lifts, indexing="ij"
    )
    bhps = (
        (-thp_grid if bhp_falls_with_thp else thp_grid)
        + base
        + slope * flow_grid
        + 100.0 * water_grid
        + 30.0 * gas_grid
        - 5.0 * lift_grid
    )
    return VFPTable(
        VFPData(
            table_number=number,
            well_type=well_type,
            datum_depth=datum_depth,
            flow_type=VFPFlowType.WATER if well_type == WellType.INJECTOR else VFPFlowType.LIQUID,
            water_fraction_type=VFPWaterFractionType.WATER_CUT,
            gas_fraction_type=VFPGasFractionType.GAS_OIL_RATIO,
            flow_rates=flows,
            thps=thps,
            water_fractions=water_fractions,
            gas_fractions=gas_fractions,
            artificial_lift_quantities=lifts,
            bhps=bhps,
        ),
        warn_on_extrapolation=warn_on_extrapolation,
    )


def make_vfp_tables(
    *, datum_depth: Number = 75.0, artificial_lift_quantities: tuple[Number, ...] = (0.0,)
) -> VFPTables:
    """A producer table numbered 3 and an injector table numbered 4, at one datum depth."""
    return VFPTables(
        producers={
            3: make_vfp_table(
                number=3,
                datum_depth=datum_depth,
                artificial_lift_quantities=artificial_lift_quantities,
            )
        },
        injectors={
            4: make_vfp_table(well_type=WellType.INJECTOR, number=4, datum_depth=datum_depth)
        },
    )
