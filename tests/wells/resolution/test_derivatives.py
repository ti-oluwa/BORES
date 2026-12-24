"""Tests for `bores.wells.resolution.derivatives`."""

import typing

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.precision import with_precision
from bores.types import FloatArray, Number, OneDimension, Orientation, PhaseValues
from bores.wells.base import FluidPhase
from bores.wells.compile import (
    STOPPED_WELL_TAG,
    InjectorControlModeTag,
    ProducerControlModeTag,
    compile_well_system,
)
from bores.wells.controls import (
    BHPLimit,
    EconomicLimit,
    EconomicQuantity,
    RateLimit,
    RateQuantity,
    WorkoverAction,
)
from bores.wells.factories import (
    make_injector,
    make_perforation,
    make_producer,
    make_well_controls,
    make_wells,
)
from bores.wells.hydraulics.base import (
    SurfaceSample,
    compile_connection_derivatives,
    compile_connection_fluids,
)
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.resolution.derivatives import (
    compute_well_derivatives,
    get_control_derivatives,
    get_well_derivatives,
)
from bores.wells.resolution.spec import ConnectionPressureMode
from bores.wells.trajectory import TrajectoryStation, WellLateral, WellTrajectory
from bores.wells.workspace import build_wells_workspace
from tests.wells.factories import (
    CROSSFLOW,
    F64,
    HYDRAULIC,
    NORMAL,
    SURFACE,
    WELLBORES,
    Well,
    assert_derivatives_match,
    make_samples,
    set_control,
)

pytestmark = [pytest.mark.usefixtures("double_precision"), pytest.mark.slow]


class TestWellDerivatives:
    """Derivatives of well rates."""

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    def test_producer_derivatives_include_the_wellbore_coupling_of_every_correlation(
        self, name: str
    ) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        well = Well(kind="producer", bhp=1500.0, mode=HYDRAULIC, tubing=wellbore)
        assert_derivatives_match(well, NORMAL, 1500.0, tolerance=5e-4)

    @pytest.mark.parametrize(
        "scenario",
        [
            dict(kind="producer", bhp=1000.0),
            dict(kind="producer", bhp=1500.0, mode=ConnectionPressureMode.HYDROSTATIC),
            dict(kind="injector", bhp=4000.0),
            dict(kind="injector", bhp=4000.0, injected=FluidPhase.GAS),
            dict(kind="producer", bhp=1500.0, d_factor=2e-6),
        ],
        ids=["producer", "hydrostatic", "water_injector", "gas_injector", "non_darcy"],
    )
    def test_derivatives_match_finite_differences(
        self,
        scenario: dict[str, ConnectionPressureMode | Number | str]
        | dict[str, FluidPhase | Number | str]
        | dict[str, Number | str],
    ) -> None:
        well = Well(**scenario)
        assert_derivatives_match(well, NORMAL, scenario["bhp"])

    @pytest.mark.parametrize("kind,bhp", [("producer", 2000.0), ("injector", 3000.0)])
    @pytest.mark.parametrize("hydraulic", [False, True])
    def test_crossflowing_connections_have_derivatives(
        self, kind: str, bhp: Number, hydraulic: bool
    ) -> None:
        options = dict(kind=kind, bhp=bhp)
        if hydraulic:
            options.update(mode=HYDRAULIC, tubing=homogeneous_wellbore(tubing_inner_diameter=0.25))
        assert_derivatives_match(Well(**options), CROSSFLOW, bhp)

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    @pytest.mark.parametrize("bhp", [1800.0, 2300.0])
    def test_a_crossflowing_producer_has_derivatives_with_every_correlation(
        self, name: str, bhp: Number
    ) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        well = Well(kind="producer", bhp=bhp, mode=HYDRAULIC, tubing=wellbore)
        assert_derivatives_match(well, CROSSFLOW, bhp, tolerance=5e-4)

    @pytest.mark.parametrize(
        "scenario",
        [
            dict(mode=ConnectionPressureMode.HYDROSTATIC),
            dict(mode=ConnectionPressureMode.UNIFORM_BHP, d_factor=2e-6),
            dict(mode=ConnectionPressureMode.HYDROSTATIC, d_factor=2e-6),
        ],
        ids=["hydrostatic", "uniform_non_darcy", "hydrostatic_non_darcy"],
    )
    def test_a_crossflowing_producer_has_derivatives_without_a_wellbore_model(
        self, scenario: dict[str, typing.Any]
    ) -> None:
        assert_derivatives_match(Well(kind="producer", bhp=2000.0, **scenario), CROSSFLOW, 2000.0)

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    def test_a_crossflowing_producer_with_held_heads_has_derivatives(self, name: str) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        well = Well(
            kind="producer", bhp=2000.0, mode=ConnectionPressureMode.HELD_HEADS, tubing=wellbore
        )
        assert_derivatives_match(well, CROSSFLOW, 2000.0)

    @pytest.mark.parametrize("producing", [(0,), (1, 2), (0, 2)])
    def test_a_crossflowing_producer_with_rates_of_one_or_two_connections_has_derivatives(
        self, producing: tuple[int, ...]
    ) -> None:
        pressures = [1500.0, 2500.0, 3500.0]
        for index in range(3):
            pressures[index] = 3500.0 if index in producing else 1500.0
        state = (pressures, CROSSFLOW[1], CROSSFLOW[2])
        assert_derivatives_match(Well(kind="producer", bhp=2500.0), state, 2500.0)

    def test_a_crossflowing_producer_with_a_stream_that_cannot_be_split_has_derivatives(
        self,
    ) -> None:
        # Where the stream has no volume at a cell the split falls back to the forward rates'
        # proportions, and the derivatives hold them
        well = Well(kind="producer", bhp=2000.0)
        well.resolve(*CROSSFLOW, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert np.isfinite(derivatives.dq_dx).all()

    def test_producer_without_crossflow_has_no_derivative_on_a_reversed_connection(self) -> None:
        well = Well(kind="producer", bhp=2000.0, allows_crossflow=False)
        assert_derivatives_match(well, CROSSFLOW, 2000.0)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert not derivatives.dq_dx[0:3].any()

    @pytest.mark.parametrize(
        "kind,bhp,density", [("producer", 1500.0, 40.0), ("injector", 4000.0, 62.4)]
    )
    def test_tubing_head_pressure_derivatives_match_finite_differences(
        self, kind: str, bhp: Number, density: Number
    ) -> None:
        sample = SurfaceSample(
            density=density,
            viscosity=1.0,
            densities=PhaseValues(50.0, 62.4, 0.06),
            viscosities=PhaseValues(1.0, 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
        )
        well = Well(
            kind=kind,
            bhp=bhp,
            mode=HYDRAULIC,
            tubing=homogeneous_wellbore(tubing_inner_diameter=0.25),
            surface_sample=sample,
        )
        well.resolve(*NORMAL, bhp=bhp, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )

        def get_thp(
            state: list[FloatArray[OneDimension]]
            | tuple[list[Number], list[Number], list[Number]] = NORMAL,
            bhp: Number = bhp,
        ) -> Number:
            well.resolve(*state, bhp=bhp)
            return float(well.workspace.thps[0])

        step = 1e-5 * bhp
        np.testing.assert_allclose(
            derivatives.dthp_dbhp,
            (get_thp(bhp=bhp + step) - get_thp(bhp=bhp - step)) / (2 * step),
            rtol=1e-4,
        )
        steps = (0.5, 1e-4, 1e-4)
        for cell in range(3):
            for unknown in range(3):

                def at(shift: Number, cell: int = cell, unknown: int = unknown) -> Number:
                    shifted = [np.array(values, dtype=F64) for values in NORMAL]
                    shifted[unknown][cell] += shift
                    return get_thp(shifted)

                expected = (at(steps[unknown]) - at(-steps[unknown])) / (2 * steps[unknown])
                np.testing.assert_allclose(
                    derivatives.dthp_dx[cell, unknown], expected, rtol=1e-3, atol=1e-6
                )

    def test_well_totals_are_the_sum_of_its_connections(self) -> None:
        well = Well(kind="producer", bhp=1500.0)
        well.resolve(*NORMAL, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        expected = derivatives.dq_dx.reshape(3, 3, 3, 3).sum(axis=0)
        np.testing.assert_allclose(derivatives.dq_dx_well, expected.transpose(1, 0, 2))
        np.testing.assert_allclose(
            derivatives.dqs_dx_well,
            derivatives.dqs_dx.reshape(3, 3, 3, 3).sum(axis=0).transpose(1, 0, 2),
        )

    def test_a_well_shut_in_by_an_economic_limit_has_zero_derivatives(self) -> None:
        limit = EconomicLimit(
            quantity=EconomicQuantity.WATER_CUT,
            max_value=1e-4,
            workover_action=WorkoverAction.WELL,
        )
        well = Well(kind="producer", bhp=1000.0, limits=[limit])
        well.resolve(*NORMAL, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert well.workspace.economic_shutins[0] == 1
        assert not derivatives.dq_dx.any()
        assert not derivatives.dqs_dbhp.any()

    def test_a_workspace_without_room_for_derivatives_is_rejected(self) -> None:
        well = Well(kind="producer")
        well.workspace = build_wells_workspace(n_wells=1, n_connections=3, dtype=F64)
        with pytest.raises(ValidationError, match="no room"):
            well.resolve(*NORMAL, derivatives=True)

    def test_derivatives_for_the_wrong_number_of_connections_are_rejected(self) -> None:
        well = Well(kind="producer")
        well.resolve(*NORMAL)
        samples = make_samples(*NORMAL)
        with pytest.raises(ValidationError, match="must match"):
            compute_well_derivatives(
                compiled_system=well.system,
                well_row=0,
                tubing_performance=None,
                connection_fluids=compile_connection_fluids(connection_samples=samples, dtype=F64),
                connection_derivatives=compile_connection_derivatives(
                    connection_samples=samples[:2], dtype=F64
                ),
                workspace=well.workspace,
                spec=well.spec,
            )

    def test_samples_without_derivatives_give_nan_derivatives(self) -> None:
        well = Well(kind="producer")
        samples = [sample._replace(derivatives=None) for sample in make_samples(*NORMAL)]
        well.resolve(*NORMAL)
        compute_well_derivatives(
            compiled_system=well.system,
            well_row=0,
            tubing_performance=None,
            connection_fluids=compile_connection_fluids(connection_samples=samples, dtype=F64),
            connection_derivatives=compile_connection_derivatives(
                connection_samples=samples, dtype=F64
            ),
            workspace=well.workspace,
            spec=well.spec,
        )
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert np.isnan(derivatives.dq_dx).all()

    def test_injector_crossflow_reports_the_formation_fluid_it_produces(self) -> None:
        well = Well(kind="injector", bhp=3000.0)
        well.resolve(*CROSSFLOW)
        workspace = well.workspace
        assert workspace.connection_oil_rates[2] < 0.0
        np.testing.assert_allclose(workspace.oil_rates[0], workspace.connection_oil_rates.sum())
        np.testing.assert_allclose(workspace.gas_rates[0], workspace.connection_gas_rates.sum())
        _, surface = well.get_rates(CROSSFLOW)
        np.testing.assert_allclose(
            [
                workspace.surface_oil_rates[0],
                workspace.surface_water_rates[0],
                workspace.surface_gas_rates[0],
            ],
            surface.sum(axis=0),
            rtol=1e-9,
        )

    @pytest.mark.parametrize("action", [WorkoverAction.NONE, WorkoverAction.WELL])
    def test_a_well_economic_limit_with_no_workover_action_does_not_shut_the_well(
        self, action: WorkoverAction
    ) -> None:
        limit = EconomicLimit(
            quantity=EconomicQuantity.WATER_CUT, max_value=0.2, workover_action=action
        )
        well = Well(kind="producer", bhp=1000.0, limits=[limit])
        well.resolve(*NORMAL)
        shut_in = action == WorkoverAction.WELL
        assert bool(well.workspace.economic_shutins[0]) is shut_in
        assert bool(well.workspace.surface_oil_rates[0] == 0.0) is shut_in

    def test_derivatives_in_a_single_precision_workspace_agree_with_double_precision(self) -> None:
        wellbore = homogeneous_wellbore(tubing_inner_diameter=0.25)
        reference = Well(kind="producer", bhp=1500.0, mode=HYDRAULIC, tubing=wellbore)
        reference.resolve(*NORMAL, derivatives=True)
        expected = get_well_derivatives(
            compiled_system=reference.system, workspace=reference.workspace, well_row=0
        )
        with with_precision(np.float32):
            single = Well(
                kind="producer",
                bhp=1500.0,
                mode=HYDRAULIC,
                tubing=homogeneous_wellbore(tubing_inner_diameter=0.25),
                dtype=np.float32,
            )
            single.resolve(*NORMAL, derivatives=True)
            derivatives = get_well_derivatives(
                compiled_system=single.system, workspace=single.workspace, well_row=0
            )
        assert derivatives.dq_dx.dtype == np.float32
        np.testing.assert_allclose(
            derivatives.dq_dx, expected.dq_dx, rtol=1e-3, atol=1e-4 * np.abs(expected.dq_dx).max()
        )
        np.testing.assert_allclose(
            derivatives.dqs_dbhp,
            expected.dqs_dbhp,
            rtol=1e-3,
            atol=1e-4 * np.abs(expected.dqs_dbhp).max(),
        )

    @pytest.mark.parametrize(
        "mode,phases,reservoir",
        [
            (ProducerControlModeTag.OIL_RATE, [0], False),
            (ProducerControlModeTag.WATER_RATE, [1], False),
            (ProducerControlModeTag.GAS_RATE, [2], False),
            (ProducerControlModeTag.LIQUID_RATE, [0, 1], False),
            (ProducerControlModeTag.RESERVOIR_VOLUME_RATE, [0, 1, 2], True),
        ],
    )
    def test_a_producers_rate_control_row_sums_the_phases_it_counts(
        self, mode: ProducerControlModeTag, phases: list[int], reservoir: bool
    ) -> None:
        well = Well(kind="producer", bhp=1500.0)
        set_control(well, mode, target_rate=1e9)
        well.resolve(*NORMAL, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        totals_x = derivatives.dq_dx_well if reservoir else derivatives.dqs_dx_well
        totals_bhp = derivatives.dq_dbhp_well if reservoir else derivatives.dqs_dbhp_well
        assert row.quantity == ("reservoir_rate" if reservoir else "surface_rate")
        np.testing.assert_allclose(row.dr_dx, totals_x[:, phases, :].sum(axis=1))
        np.testing.assert_allclose(row.dr_dbhp, totals_bhp[phases].sum())

    def test_a_bottom_hole_pressure_control_row_depends_only_on_the_pressure(self) -> None:
        well = Well(kind="producer", bhp=1500.0)
        well.resolve(*NORMAL, derivatives=True)
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "bhp"
        assert row.dr_dbhp == 1.0
        assert not row.dr_dx.any()

    def test_a_tubing_head_pressure_control_row_is_the_tubing_head_pressure_derivatives(
        self,
    ) -> None:
        well = Well(
            kind="producer",
            bhp=1500.0,
            mode=HYDRAULIC,
            tubing=homogeneous_wellbore(tubing_inner_diameter=0.25),
            surface_sample=SURFACE,
        )
        set_control(well, ProducerControlModeTag.THP)
        well.resolve(*NORMAL, derivatives=True)
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "thp"
        np.testing.assert_allclose(row.dr_dx, well.workspace.dthp_dx)
        assert row.dr_dbhp == pytest.approx(float(well.workspace.dthp_dbhp[0]))

    def test_an_injectors_rate_control_row_counts_only_the_injected_phase(self) -> None:
        well = Well(kind="injector", bhp=4000.0, injected=FluidPhase.WATER)
        set_control(well, InjectorControlModeTag.RATE, target_rate=1e9)
        well.resolve(*NORMAL, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        np.testing.assert_allclose(row.dr_dx, derivatives.dqs_dx_well[:, 1, :])
        np.testing.assert_allclose(row.dr_dbhp, derivatives.dqs_dbhp_well[1])

    def test_a_binding_limit_replaces_the_control_in_the_control_row(self) -> None:
        well = Well(
            kind="producer",
            bhp=1000.0,
            limits=[RateLimit(quantity=RateQuantity.OIL, max_value=3000.0)],
        )
        well.resolve(*NORMAL, derivatives=True)
        assert well.workspace.active_limit_rows[0] != -1
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "surface_rate"
        np.testing.assert_allclose(row.dr_dx, derivatives.dqs_dx_well[:, 0, :])

        bhp_limited = Well(kind="producer", bhp=1000.0, limits=[BHPLimit(min_value=2000.0)])
        bhp_limited.resolve(*NORMAL, derivatives=True)
        row = get_control_derivatives(
            compiled_system=bhp_limited.system, workspace=bhp_limited.workspace, well_row=0
        )
        assert row.quantity == "bhp"

    def test_a_well_shut_in_by_an_economic_limit_has_an_empty_control_row(self) -> None:
        limit = EconomicLimit(
            quantity=EconomicQuantity.WATER_CUT,
            max_value=1e-4,
            workover_action=WorkoverAction.WELL,
        )
        well = Well(kind="producer", bhp=1000.0, limits=[limit])
        well.resolve(*NORMAL, derivatives=True)
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "none"
        assert not row.dr_dx.any()
        assert row.dr_dbhp == 0.0

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    @pytest.mark.parametrize(
        "kind,bhp,state,reference_depth",
        [
            ("producer", 1500.0, NORMAL, None),
            ("producer", 1500.0, NORMAL, 0.0),
            ("producer", 1500.0, NORMAL, 1000.0),
            ("producer", 2000.0, CROSSFLOW, None),
            ("injector", 4000.0, NORMAL, None),
            ("injector", 3000.0, CROSSFLOW, 0.0),
        ],
        ids=[
            "producer",
            "reference_at_top",
            "reference_at_bottom",
            "producer_crossflow",
            "injector",
            "injector_crossflow",
        ],
    )
    def test_differencing_by_segment_matches_differencing_every_connection(
        self,
        name: str,
        kind: str,
        bhp: Number,
        state: tuple[list[Number], list[Number], list[Number]],
        reference_depth: Number | None,
    ) -> None:
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25)
        results = []
        for exhaustive in (False, True):
            well = Well(
                kind=kind,
                bhp=bhp,
                mode=HYDRAULIC,
                tubing=wellbore,
                reference_depth=reference_depth,
            )
            well.resolve(*state, bhp=bhp, derivatives=True, exhaustive=exhaustive)
            derivatives = get_well_derivatives(
                compiled_system=well.system, workspace=well.workspace, well_row=0
            )
            results.append((
                derivatives.dq_dx.copy(),
                derivatives.dq_dbhp.copy(),
                derivatives.dqs_dx.copy(),
            ))
        for fast, slow in zip(results[0], results[1], strict=True):
            np.testing.assert_allclose(fast, slow, rtol=1e-6, atol=1e-8 * np.abs(slow).max())

    def test_the_hydrostatic_and_uniform_walks_have_no_segment_wise_path_but_still_agree(
        self,
    ) -> None:
        for mode in (ConnectionPressureMode.HYDROSTATIC, ConnectionPressureMode.UNIFORM_BHP):
            results = []
            for exhaustive in (False, True):
                well = Well(kind="producer", bhp=1500.0, mode=mode)
                well.resolve(*NORMAL, bhp=1500.0, derivatives=True, exhaustive=exhaustive)
                results.append(
                    get_well_derivatives(
                        compiled_system=well.system, workspace=well.workspace, well_row=0
                    ).dq_dx.copy()
                )
            np.testing.assert_allclose(results[0], results[1], rtol=1e-9, atol=1e-12)


class TestDifferencingByBranch:
    """Differencing a well with laterals by segment agrees with differencing every connection."""

    @staticmethod
    def make_lateral_well(*, kind: str, bhp: Number, tubing: typing.Any) -> Well:
        grid = make_cartesian_grid(nx=5, ny=5, nz=1, dx=100.0, dy=100.0, dz=20.0)

        def path(*points: tuple[float, float, float, float]) -> WellTrajectory:
            return WellTrajectory(
                stations=[
                    TrajectoryStation(measured_depth=md, x=x, y=y, z=z) for md, x, y, z in points
                ]
            )

        options = dict(
            surface_location=(50.0, 50.0),
            trajectory=path(
                (0.0, 50.0, 50.0, 0.0), (10.0, 50.0, 50.0, 10.0), (460.0, 500.0, 50.0, 10.0)
            ),
            perforations=[make_perforation(top_md=60.0, bottom_md=250.0)],
            target_bhp=bhp,
            reference_depth=10.0,
        )
        if kind == "producer":
            well, control = make_producer("Y1", **options)
        else:
            well, control = make_injector("Y1", injected_phase=FluidPhase.WATER, **options)
        lateral = WellLateral(
            branch=2,
            parent_branch=1,
            junction_measured_depth=255.0,
            trajectory=path((255.0, 295.0, 50.0, 10.0), (455.0, 295.0, 250.0, 10.0)),
        )
        well = attrs.evolve(
            well,
            perforations=(
                *well.perforations,
                make_perforation(top_md=300.0, bottom_md=440.0, branch=2),
            ),
            laterals=(lateral,),
        )
        built = Well(kind=kind, bhp=bhp, tubing=tubing, mode=HYDRAULIC)
        built.system = compile_well_system(
            make_wells(well),
            make_well_controls(Y1=control),
            grid,
            permeabilities={orientation: np.full(25, 100.0) for orientation in Orientation},
        )
        built.n = int(built.system.perforations.well_offsets[-1])
        built.workspace = build_wells_workspace(
            n_wells=1,
            n_connections=built.n,
            well_offsets=built.system.perforations.well_offsets,
            dtype=built.dtype,
        )
        return built

    @pytest.mark.parametrize("name", sorted(WELLBORES))
    @pytest.mark.parametrize("kind,bhp", [("producer", 1500.0), ("injector", 4000.0)])
    def test_matches_differencing_every_connection(
        self, name: str, kind: str, bhp: Number
    ) -> None:
        tubing = WELLBORES[name](tubing_inner_diameter=0.25)
        probe = self.make_lateral_well(kind=kind, bhp=bhp, tubing=tubing)
        count = probe.n
        assert probe.system.branch_numbers.shape[0] == 1
        rng = np.random.default_rng(7)
        state = (
            list(2000.0 + 300.0 * rng.random(count)),
            list(0.2 + 0.1 * rng.random(count)),
            list(0.1 * rng.random(count)),
        )
        results = []
        for exhaustive in (False, True):
            well = self.make_lateral_well(kind=kind, bhp=bhp, tubing=tubing)
            well.resolve(*state, bhp=bhp, derivatives=True, exhaustive=exhaustive)
            derivatives = get_well_derivatives(
                compiled_system=well.system, workspace=well.workspace, well_row=0
            )
            results.append((
                derivatives.dq_dx.copy(),
                derivatives.dq_dbhp.copy(),
                derivatives.dqs_dx.copy(),
            ))
        for fast, slow in zip(results[0], results[1], strict=True):
            np.testing.assert_allclose(fast, slow, rtol=1e-6, atol=1e-8 * np.abs(slow).max())


class TestOnlyBindingThp:
    """The tubing head pressure derivatives are read only for a well held to its tubing head pressure."""

    @staticmethod
    def make_well(*, held_to_thp: bool) -> Well:
        well = Well(
            kind="producer",
            bhp=1500.0,
            mode=HYDRAULIC,
            tubing=homogeneous_wellbore(tubing_inner_diameter=0.25),
            surface_sample=SURFACE,
        )
        if held_to_thp:
            set_control(well, ProducerControlModeTag.THP)
        return well

    @staticmethod
    def read(well: Well, *, only_binding_thp: bool) -> dict[str, FloatArray[OneDimension]]:
        well.resolve(*NORMAL, derivatives=True, only_binding_thp=only_binding_thp)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        return {
            name: np.array(getattr(derivatives, name))
            for name in (
                "dq_dx",
                "dqs_dx",
                "dq_dbhp",
                "dqs_dbhp",
                "dq_dx_well",
                "dqs_dx_well",
                "dq_dbhp_well",
                "dqs_dbhp_well",
                "dthp_dbhp",
                "dthp_dx",
            )
        }

    def test_a_well_not_held_to_its_thp_skips_them_and_changes_nothing_else(self) -> None:
        full = self.read(self.make_well(held_to_thp=False), only_binding_thp=False)
        gated = self.read(self.make_well(held_to_thp=False), only_binding_thp=True)
        assert np.isfinite(full["dthp_dx"]).all(), "the ungated well reports them"
        assert np.isnan(gated["dthp_dx"]).all() and np.isnan(gated["dthp_dbhp"])
        for name in full:
            if not name.startswith("dthp"):
                np.testing.assert_array_equal(gated[name], full[name], err_msg=name)

    def test_a_well_held_to_its_thp_has_them_either_way(self) -> None:
        full = self.read(self.make_well(held_to_thp=True), only_binding_thp=False)
        gated = self.read(self.make_well(held_to_thp=True), only_binding_thp=True)
        for name in full:
            np.testing.assert_array_equal(gated[name], full[name], err_msg=name)


class TestVfpTubingHeadPressureDerivatives:
    """The derivatives of a tubing head pressure that a VFP table gives."""

    SURFACE_RATES = (100.0, 20.0, 4000.0)

    @staticmethod
    def make_tubing(*, datum_depth: Number, with_fluid: bool) -> typing.Any:
        from bores.wells.base import WellType
        from bores.wells.hydraulics.vfp import VFPData, VFPTable
        from bores.wells.resolution.tubing import FlowingFluid, WellTubing

        data = VFPData(
            table_number=1,
            well_type=WellType.PRODUCER,
            datum_depth=datum_depth,
            flow_rates=np.array([10.0, 1000.0]),
            thps=np.array([100.0, 500.0]),
            bhps=np.array([[400.0, 900.0], [600.0, 1200.0]]).reshape(2, 2, 1, 1, 1),
        )
        fluid = (
            FlowingFluid(
                oil_densities=np.full(2, 50.0),
                water_densities=np.full(2, 62.0),
                gas_densities=np.full(2, 5.0),
                zero_flow_density=40.0,
            )
            if with_fluid
            else None
        )
        return WellTubing(None, VFPTable(data), 0.0, fluid)

    def differentiate(
        self, monkeypatch: pytest.MonkeyPatch, *, datum_depth: Number, reference_depth: Number
    ) -> tuple[tuple, int]:
        from bores.wells.resolution import derivatives
        from bores.wells.workspace import ConnectionRates

        calls = []
        original = derivatives.compute_tubing_head_pressure

        def counted(**kwargs: typing.Any) -> Number:
            calls.append(kwargs["reference_pressure"])
            return original(**kwargs)

        monkeypatch.setattr(derivatives, "compute_tubing_head_pressure", counted)
        result = derivatives.differentiate_tubing_head_pressure(
            tubing=self.make_tubing(datum_depth=datum_depth, with_fluid=True),
            reference_depth=reference_depth,
            reference_pressure=900.0,
            relevant_phases=PhaseValues(1.0, 1.0, 1.0),
            is_injector=False,
            surface_sample=None,
            rates=self.SURFACE_RATES,
            surface_rates=self.SURFACE_RATES,
            connection_rates=ConnectionRates(
                oil=np.array([60.0, 40.0]),
                water=np.array([10.0, 10.0]),
                gas=np.array([2000.0, 2000.0]),
            ),
        )
        return result, len(calls)

    def test_the_derivatives_with_reservoir_rates_and_connection_rates_are_zero_when_the_depths_match(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (dthp_dbhp, dthp_dq, dthp_dqs, dthp_dq_connection), evaluations = self.differentiate(
            monkeypatch, datum_depth=2000.0, reference_depth=2000.0
        )
        assert dthp_dq == [0.0, 0.0, 0.0]
        assert dthp_dq_connection == [0.0] * 6
        assert dthp_dbhp > 0.0
        assert any(value != 0.0 for value in dthp_dqs)
        assert evaluations == 8

    def test_the_derivatives_with_connection_rates_are_found_when_the_depths_differ(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (_, dthp_dq, _, dthp_dq_connection), evaluations = self.differentiate(
            monkeypatch, datum_depth=2100.0, reference_depth=2000.0
        )
        assert dthp_dq == [0.0, 0.0, 0.0]
        assert len(dthp_dq_connection) == 6
        assert any(value != 0.0 for value in dthp_dq_connection)
        assert evaluations > 8


class TestControlOfAStoppedWell:
    """A stopped well, and a producer held to a zero rate, are held to no flow in total."""

    @staticmethod
    def make_zero_flow_well(*, how: str) -> Well:
        well = Well(kind="producer", bhp=1500.0)
        if how == "stopped":
            well.system.open_statuses[0] = STOPPED_WELL_TAG
        else:
            set_control(well, ProducerControlModeTag[how], target_rate=0.0)
        return well

    @pytest.mark.parametrize("how", ["stopped", "OIL_RATE", "GAS_RATE", "RESERVOIR_VOLUME_RATE"])
    def test_the_control_row_sums_the_reservoir_rate_of_every_phase(self, how: str) -> None:
        well = self.make_zero_flow_well(how=how)
        well.resolve(*CROSSFLOW, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "reservoir_rate"
        np.testing.assert_allclose(row.dr_dx, derivatives.dq_dx_well.sum(axis=1))
        np.testing.assert_allclose(row.dr_dbhp, derivatives.dq_dbhp_well.sum())

    def test_the_control_row_of_a_stopped_injector_counts_only_the_injected_phase(self) -> None:
        well = Well(kind="injector", bhp=4000.0, injected=FluidPhase.WATER)
        well.system.open_statuses[0] = STOPPED_WELL_TAG
        well.resolve(*CROSSFLOW, derivatives=True)
        derivatives = get_well_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "reservoir_rate"
        np.testing.assert_allclose(row.dr_dx, derivatives.dq_dx_well[:, 1, :])

    @pytest.mark.parametrize("how", ["stopped", "OIL_RATE"])
    def test_the_bottom_hole_pressure_follows_the_cells_as_the_control_row_says(
        self, how: str
    ) -> None:
        well = self.make_zero_flow_well(how=how)
        pressures, water, gas = CROSSFLOW
        well.resolve(*CROSSFLOW, derivatives=True)
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        response = -np.asarray(row.dr_dx)[:, 0] / row.dr_dbhp
        assert np.abs(response).max() > 0.1
        for cell in range(well.n):
            solved = []
            for shift in (-0.5, 0.5):
                shifted = list(pressures)
                shifted[cell] += shift
                well.resolve(shifted, water, gas)
                solved.append(float(well.workspace.bhps[0]))
            assert (solved[1] - solved[0]) == pytest.approx(response[cell], rel=2e-3, abs=1e-3)
