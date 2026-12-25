"""Tests for `bores.wells.resolution.compiled.derivatives`."""

import typing

import attrs
import numpy as np
import pytest

from bores.errors import WellConvergenceError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.types import FloatArray, IntArray, OneDimension, Orientation, TwoDimensions
from bores.wells.base import FluidPhase
from bores.wells.compile import (
    CompiledWellSystem,
    InjectorControlModeTag,
    ProducerControlModeTag,
    compile_well_system,
)
from bores.wells.factories import (
    make_injector,
    make_perforation,
    make_producer,
    make_well_controls,
    make_wells,
)
from bores.wells.hydraulics.base import (
    ConnectionDerivatives,
    ConnectionFluids,
    compile_connection_derivatives,
    compile_connection_fluids,
)
from bores.wells.resolution.compiled.inputs import stack_connection_fluids
from bores.wells.resolution.derivatives import compute_well_derivatives, get_control_derivatives
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells
from bores.wells.trajectory import TrajectoryStation, WellLateral, WellTrajectory
from bores.wells.workspace import WellsWorkspace, build_wells_workspace
from tests.wells.factories import (
    CROSSFLOW,
    NORMAL,
    SURFACE,
    WELLBORES,
    get_workspace_fields,
    make_samples,
    make_vfp_tables,
    resolve_wells_by_reference,
)
from tests.wells.golden import record_golden

pytestmark = [pytest.mark.usefixtures("double_precision"), pytest.mark.slow]

DERIVATIVE_FIELDS = (
    "dq_dx_connection",
    "dqs_dx_connection",
    "dq_dbhp_connection",
    "dqs_dbhp_connection",
    "dq_dx_well",
    "dqs_dx_well",
    "dq_dbhp_well",
    "dqs_dbhp_well",
    "dthp_dbhp",
    "dthp_dx",
)

CORRELATIONS = [*sorted(WELLBORES), "uniform"]


@pytest.fixture(scope="module")
def tubing_fluids() -> typing.Any:
    from bores.deck import DeckFile
    from bores.simulation.case.deck import load_case
    from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

    case = load_case(
        DeckFile.from_file("data/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    return build_tubing_fluid_table(
        pvt_tables=case.model.fluid.pvt.regions[1].tables,
        temperature=200.0,
        gas_liquid_surface_tension=20.0,
    )


class Scenario(typing.NamedTuple):
    """Wells to resolve, and the fluids at their connections."""

    system: CompiledWellSystem
    spec: WellControlSpec
    tubing: dict[int, typing.Any]
    states: dict[int, tuple[list[float], list[float], list[float]]]


def make_straight_well(
    *, name: str, kind: str, index: int, bhp: float
) -> tuple[typing.Any, typing.Any]:
    """A vertical well of three connections in its own column of cells."""
    options = dict(
        surface_location=(50.0 * index + 25.0, 25.0),
        perforation_depths=(0.0, 150.0),
        reference_depth=75.0,
        target_bhp=bhp,
    )
    if kind == "producer":
        return make_producer(name, **options)
    return make_injector(name, injected_phase=FluidPhase.WATER, **options)


def make_scenario(
    *,
    correlation: str,
    kinds: tuple[str, ...] = ("producer", "injector"),
    modes: tuple[typing.Any, ...] | None = None,
    state: tuple[list[float], list[float], list[float]] = NORMAL,
) -> Scenario:
    """Wells of the given kinds, each in a column of three cells, all with one correlation."""
    n_wells = len(kinds)
    grid = make_cartesian_grid(nx=n_wells, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
    wells, controls = [], {}
    for index, kind in enumerate(kinds):
        name = f"W{index}"
        well, control = make_straight_well(
            name=name, kind=kind, index=index, bhp=1500.0 if kind == "producer" else 4000.0
        )
        wells.append(well)
        controls[name] = control
    system = compile_well_system(
        make_wells(*wells),
        make_well_controls(**controls),
        grid,
        permeabilities={orientation: np.full(n_wells * 3, 100.0) for orientation in Orientation},
    )
    for row, mode in enumerate(modes or ()):
        system.controls.control_modes[row] = mode
        system.controls.target_rates[row] = 800.0
    mode = (
        ConnectionPressureMode.UNIFORM_BHP
        if correlation == "uniform"
        else ConnectionPressureMode.HELD_HEADS
    )
    tubing = (
        {}
        if correlation in ("held", "uniform")
        else {row: WELLBORES[correlation](tubing_inner_diameter=0.25) for row in range(n_wells)}
    )
    return Scenario(
        system=system,
        spec=WellControlSpec(connection_pressure_mode=mode),
        tubing=tubing,
        states={row: state for row in range(n_wells)},
    )


def make_lateral_scenario(*, correlation: str) -> Scenario:
    """A producer with a main bore of one perforation and a lateral of another."""
    grid = make_cartesian_grid(nx=5, ny=5, nz=1, dx=100.0, dy=100.0, dz=20.0)

    def path(*points: tuple[float, float, float, float]) -> WellTrajectory:
        return WellTrajectory(
            stations=[
                TrajectoryStation(measured_depth=md, x=x, y=y, z=z) for md, x, y, z in points
            ]
        )

    well, control = make_producer(
        "Y1",
        surface_location=(50.0, 50.0),
        trajectory=path(
            (0.0, 50.0, 50.0, 0.0), (10.0, 50.0, 50.0, 10.0), (460.0, 500.0, 50.0, 10.0)
        ),
        perforations=[make_perforation(top_md=60.0, bottom_md=250.0)],
        target_bhp=1500.0,
        reference_depth=10.0,
    )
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
    system = compile_well_system(
        make_wells(well),
        make_well_controls(Y1=control),
        grid,
        permeabilities={orientation: np.full(25, 100.0) for orientation in Orientation},
    )
    count = int(system.perforations.well_offsets[-1])
    rng = np.random.default_rng(7)
    return Scenario(
        system=system,
        spec=WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS),
        tubing={0: WELLBORES[correlation](tubing_inner_diameter=0.25)},
        states={
            0: (
                list(2000.0 + 300.0 * rng.random(count)),
                list(0.2 + 0.1 * rng.random(count)),
                list(0.1 * rng.random(count)),
            )
        },
    )


def stack_derivatives(*, parts: list[ConnectionDerivatives]) -> ConnectionDerivatives:
    """Joins the derivatives of several wells, one after another."""
    return ConnectionDerivatives(
        *(np.concatenate([part[index] for part in parts]) for index in range(len(parts[0])))
    )


def run(
    scenario: Scenario, *, stacked: bool, plan_cache: dict[str, typing.Any] | None = None
) -> tuple[WellsWorkspace, FloatArray[TwoDimensions], IntArray[OneDimension]]:
    """
    Resolves the wells with their derivatives, a well at a time or the compiled pass over all of
    them, and reads the response of their bottom-hole pressures from what each did.

    :returns: The workspace, the response, and the wells the response was not computed for.
    """
    system = scenario.system
    perforations = system.perforations
    n_wells = len(system.names)
    workspace = build_wells_workspace(
        n_wells=n_wells,
        n_connections=len(perforations.well_indices),
        well_offsets=perforations.well_offsets,
        dtype=np.float64,
    )
    fluids: list[ConnectionFluids] = []
    derivatives: list[ConnectionDerivatives] = []
    for row in range(n_wells):
        samples = make_samples(*scenario.states[row])
        flowing = system.get_flowing_connection_rows(well_row=row)
        samples = [samples[index] for index in range(len(flowing))]
        fluids.append(compile_connection_fluids(connection_samples=samples, dtype=np.float64))
        derivatives.append(
            compile_connection_derivatives(connection_samples=samples, dtype=np.float64)
        )
    counts = np.array([len(f.pressures) for f in fluids])
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    response = np.zeros((len(perforations.well_indices), 3))
    response_done = np.zeros(n_wells, dtype=bool)
    if not stacked:
        resolve_wells_by_reference(
            compiled_system=system,
            workspace=workspace,
            spec=scenario.spec,
            get_tubing_performance=lambda row: scenario.tubing.get(row),
            get_connection_fluids=lambda row: fluids[row],
            get_surface_sample=lambda row: SURFACE,
        )
        for row in range(n_wells):
            compute_well_derivatives(
                compiled_system=system,
                well_row=row,
                tubing_performance=scenario.tubing.get(row),
                connection_fluids=fluids[row],
                connection_derivatives=derivatives[row],
                workspace=workspace,
                spec=scenario.spec,
                surface_sample=SURFACE,
                only_binding_thp=True,
            )
        return workspace, response, np.arange(n_wells)
    resolve_wells(
        compiled_system=system,
        workspace=workspace,
        spec=scenario.spec,
        get_tubing_performance=lambda row: scenario.tubing.get(row),
        get_connection_fluids=lambda row: fluids[row],
        get_surface_sample=lambda row: SURFACE,
        get_connection_derivatives=lambda row: derivatives[row],
        only_binding_thp=True,
        stacked_fluids=(
            stack_connection_fluids(fluids=fluids, dtype=np.dtype(np.float64)),
            starts,
        ),
        stacked_derivatives=stack_derivatives(parts=derivatives),
        bhp_response=response,
        response_done=response_done,
        plan_cache=plan_cache,
    )
    return workspace, response, np.flatnonzero(~response_done)


def run_with_a_non_finite_derivative(scenario: Scenario) -> None:
    """Resolves the wells with the compiled pass, with a derivative of the first well not finite."""
    system = scenario.system
    perforations = system.perforations
    n_wells = len(system.names)
    workspace = build_wells_workspace(
        n_wells=n_wells,
        n_connections=len(perforations.well_indices),
        well_offsets=perforations.well_offsets,
        dtype=np.float64,
    )
    fluids, derivatives = [], []
    for row in range(n_wells):
        samples = make_samples(*scenario.states[row])
        fluids.append(compile_connection_fluids(connection_samples=samples, dtype=np.float64))
        derivative = compile_connection_derivatives(connection_samples=samples, dtype=np.float64)
        if row == 0:
            derivative.dʎ_dx[:] = np.nan
        derivatives.append(derivative)
    counts = np.array([len(f.pressures) for f in fluids])
    starts = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    resolve_wells(
        compiled_system=system,
        workspace=workspace,
        spec=scenario.spec,
        get_tubing_performance=lambda row: scenario.tubing.get(row),
        get_connection_fluids=lambda row: fluids[row],
        get_surface_sample=lambda row: SURFACE,
        get_connection_derivatives=lambda row: derivatives[row],
        only_binding_thp=True,
        stacked_fluids=(
            stack_connection_fluids(fluids=fluids, dtype=np.dtype(np.float64)),
            starts,
        ),
        stacked_derivatives=stack_derivatives(parts=derivatives),
        bhp_response=np.zeros((len(perforations.well_indices), 3)),
        response_done=np.zeros(n_wells, dtype=bool),
    )


def read_response(
    *, system: CompiledWellSystem, workspace: WellsWorkspace, rows: IntArray[OneDimension]
) -> FloatArray[TwoDimensions]:
    """The response of each well's bottom-hole pressure, one well at a time, as the solver reads it."""
    offsets = system.perforations.well_offsets
    response = np.zeros((offsets[-1], 3))
    for row in rows:
        control = get_control_derivatives(
            compiled_system=system, workspace=workspace, well_row=row
        )
        if control.quantity in ("none", "bhp") or not control.dr_dbhp:
            continue
        values = -np.asarray(control.dr_dx, dtype=np.float64) / control.dr_dbhp
        response[offsets[row] : offsets[row + 1]] = np.where(np.isfinite(values), values, 0.0)
    return response


def assert_same_as_one_at_a_time(
    scenario: Scenario, *, taken: int, tolerance: float | None = None
) -> None:
    """
    The compiled pass gives the derivatives of each well a well at a time gives, bit for bit
    (to `tolerance` if given, for derivatives of a tubing head pressure, which sums in another
    order), and takes `taken` of the wells.
    """
    reference, _, _ = run(scenario, stacked=False)
    workspace, response, left = run(scenario, stacked=True)
    expected_response = read_response(
        system=scenario.system, workspace=reference, rows=np.arange(len(scenario.system.names))
    )
    record_golden(
        source="derivatives",
        fields={
            **get_workspace_fields(reference),
            **{field: getattr(reference, field) for field in DERIVATIVE_FIELDS},
            "response": expected_response,
        },
    )
    assert len(scenario.system.names) - len(left) == taken
    for field in DERIVATIVE_FIELDS:
        if tolerance is not None and field.startswith("dthp"):
            np.testing.assert_allclose(
                getattr(workspace, field),
                getattr(reference, field),
                rtol=tolerance,
                atol=tolerance,
                equal_nan=True,
                err_msg=field,
            )
        else:
            np.testing.assert_array_equal(
                getattr(workspace, field), getattr(reference, field), err_msg=field
            )
    expected = expected_response
    left_over = read_response(system=scenario.system, workspace=workspace, rows=left)
    if tolerance is None:
        np.testing.assert_array_equal(response + left_over, expected)
    else:
        np.testing.assert_allclose(response + left_over, expected, rtol=tolerance, atol=tolerance)


class TestCompiledDerivatives:
    """The compiled pass over the wells gives what the wells one at a time give."""

    @pytest.mark.parametrize("correlation", CORRELATIONS)
    def test_a_producer_and_an_injector_under_bhp_control_match(self, correlation: str) -> None:
        assert_same_as_one_at_a_time(make_scenario(correlation=correlation), taken=2)

    @pytest.mark.parametrize("correlation", CORRELATIONS)
    def test_wells_under_rate_control_match_and_move_their_bottom_hole_pressure(
        self, correlation: str
    ) -> None:
        scenario = make_scenario(
            correlation=correlation,
            modes=(ProducerControlModeTag.OIL_RATE, InjectorControlModeTag.RATE),
        )
        assert_same_as_one_at_a_time(scenario, taken=2)
        _, response, _ = run(scenario, stacked=True)
        assert response.any()

    @pytest.mark.parametrize(
        "mode",
        [
            ProducerControlModeTag.WATER_RATE,
            ProducerControlModeTag.GAS_RATE,
            ProducerControlModeTag.LIQUID_RATE,
            ProducerControlModeTag.RESERVOIR_VOLUME_RATE,
        ],
    )
    def test_every_rate_quantity_of_a_producer_matches(self, mode: ProducerControlModeTag) -> None:
        scenario = make_scenario(
            correlation="beggs_brill", kinds=("producer", "producer"), modes=(mode, mode)
        )
        assert_same_as_one_at_a_time(scenario, taken=2)

    @pytest.mark.parametrize("correlation", ["held", "uniform", "beggs_brill"])
    def test_a_producer_held_to_a_zero_rate_is_a_stopped_well_whose_derivatives_match(
        self, correlation: str
    ) -> None:
        scenario = make_scenario(
            correlation=correlation,
            kinds=("producer", "producer"),
            modes=(ProducerControlModeTag.OIL_RATE, ProducerControlModeTag.OIL_RATE),
            state=CROSSFLOW,
        )
        scenario.system.controls.target_rates[0] = 0.0
        assert_same_as_one_at_a_time(scenario, taken=2, tolerance=1e-8)

    @pytest.mark.parametrize("correlation", [*CORRELATIONS, "held"])
    def test_connections_that_cross_flow_match(self, correlation: str) -> None:
        assert_same_as_one_at_a_time(
            make_scenario(correlation=correlation, state=CROSSFLOW), taken=2
        )

    def test_a_well_whose_derivatives_are_not_finite_is_raised_naming_it(
        self,
    ) -> None:
        scenario = make_scenario(correlation="uniform", kinds=("producer", "producer"))
        stacked_failure = None
        try:
            run_with_a_non_finite_derivative(scenario)
        except WellConvergenceError as error:
            stacked_failure = str(error)
        assert stacked_failure is not None
        assert "'W0'" in stacked_failure

    @pytest.mark.parametrize("correlation", ["homogeneous", "gray"])
    def test_a_well_with_a_lateral_matches(self, correlation: str) -> None:
        assert_same_as_one_at_a_time(make_lateral_scenario(correlation=correlation), taken=1)

    @pytest.mark.parametrize("shut_connection", [0, 1, 2])
    def test_a_well_with_a_shut_connection_matches_with_zero_rows_at_the_shut_one(
        self, shut_connection: int
    ) -> None:
        scenario = make_scenario(correlation="beggs_brill", kinds=("producer", "producer"))
        perforations = scenario.system.perforations
        perforations.completion_statuses[perforations.well_offsets[0] + shut_connection] = 0
        assert_same_as_one_at_a_time(scenario, taken=2)

    @pytest.mark.parametrize("correlation", ["homogeneous", "beggs_brill", "gray"])
    def test_a_well_held_to_its_tubing_head_pressure_matches_and_moves_its_bhp(
        self, correlation: str
    ) -> None:
        scenario = make_scenario(
            correlation=correlation,
            kinds=("producer", "producer", "injector"),
            modes=(
                ProducerControlModeTag.THP,
                ProducerControlModeTag.BHP,
                InjectorControlModeTag.THP,
            ),
        )
        scenario.system.controls.target_thps[0] = 800.0
        scenario.system.controls.target_thps[2] = 3500.0
        assert_same_as_one_at_a_time(scenario, taken=3, tolerance=1e-8)
        _, response, _ = run(scenario, stacked=True)
        assert response[: scenario.system.perforations.well_offsets[1]].any()


def make_vfp_scenario(
    *, datum_depth: float, modes: tuple[typing.Any, ...] | None = None
) -> Scenario:
    """A producer and an injector whose tubing is a VFP table."""
    scenario = make_scenario(correlation="held", modes=modes)
    tables = make_vfp_tables(datum_depth=datum_depth)
    scenario.system.controls.vfp_table_numbers[:] = [3, 4]
    return scenario._replace(tubing=dict.fromkeys(range(2), tables))


class TestCompiledDerivativesOfWellsWithTubingTables:
    """Wells with a VFP table or a tubing fluid table are taken by the compiled pass."""

    @pytest.mark.parametrize("datum_depth", [75.0, 2000.0])
    def test_wells_with_a_vfp_table_under_bhp_and_rate_control_match(
        self, datum_depth: float
    ) -> None:
        assert_same_as_one_at_a_time(make_vfp_scenario(datum_depth=datum_depth), taken=2)
        rates = make_vfp_scenario(
            datum_depth=datum_depth,
            modes=(ProducerControlModeTag.OIL_RATE, InjectorControlModeTag.RATE),
        )
        assert_same_as_one_at_a_time(rates, taken=2)

    @pytest.mark.parametrize("datum_depth", [75.0, 2000.0])
    def test_wells_with_a_vfp_table_held_to_their_tubing_head_pressure_match(
        self, datum_depth: float
    ) -> None:
        scenario = make_vfp_scenario(
            datum_depth=datum_depth,
            modes=(ProducerControlModeTag.THP, InjectorControlModeTag.THP),
        )
        reference, _, _ = run(make_vfp_scenario(datum_depth=datum_depth), stacked=False)
        scenario.system.controls.target_thps[:] = reference.thps
        assert_same_as_one_at_a_time(scenario, taken=2, tolerance=1e-8)
        workspace, response, _ = run(scenario, stacked=True)
        assert np.isfinite(workspace.dthp_dbhp).all()
        assert response.any()

    @pytest.mark.parametrize("use_tubing_fluid_table", [False, True])
    @pytest.mark.parametrize("correlation", ["gray", "beggs_brill"])
    def test_wells_whose_correlation_has_a_tubing_fluid_table_match(
        self, correlation: str, use_tubing_fluid_table: bool, tubing_fluids: typing.Any
    ) -> None:
        scenario = make_scenario(
            correlation=correlation,
            modes=(ProducerControlModeTag.OIL_RATE, InjectorControlModeTag.RATE),
        )
        tubing = {
            row: WELLBORES[correlation](
                tubing_inner_diameter=0.25,
                tubing_fluid_table=tubing_fluids,
                use_tubing_fluid_table=use_tubing_fluid_table,
            )
            for row in range(2)
        }
        assert_same_as_one_at_a_time(scenario._replace(tubing=tubing), taken=2)

    def test_wells_whose_correlation_has_a_tubing_fluid_table_held_to_their_thp_match(
        self, tubing_fluids: typing.Any
    ) -> None:
        scenario = make_scenario(
            correlation="gray",
            kinds=("producer", "producer"),
            modes=(ProducerControlModeTag.THP, ProducerControlModeTag.BHP),
        )
        scenario.system.controls.target_thps[0] = 800.0
        tubing = {
            row: WELLBORES["gray"](
                tubing_inner_diameter=0.25,
                tubing_fluid_table=tubing_fluids,
                use_tubing_fluid_table=True,
            )
            for row in range(2)
        }
        assert_same_as_one_at_a_time(scenario._replace(tubing=tubing), taken=2, tolerance=1e-8)


class TestThreadScratch:
    """The derivative pass works in buffers made once, and reads none of them before writing it."""

    @staticmethod
    def run_with(cache: dict, *, poison: float | None) -> tuple:
        scenario = make_scenario(
            correlation="held",
            modes=(ProducerControlModeTag.OIL_RATE, InjectorControlModeTag.RATE),
        )
        if poison is not None:
            for block in cache["plan"].derivative_blocks.values():
                for buffer in block:
                    buffer[...] = poison
        workspace, response, _ = run(scenario, stacked=True, plan_cache=cache)
        return workspace, response

    @pytest.mark.parametrize("poison", [np.nan, 1e300])
    def test_a_buffer_filled_with_anything_gives_the_same_bits(self, poison: float) -> None:
        cache: dict = {}
        expected, expected_response = self.run_with(cache, poison=None)
        actual, response = self.run_with(cache, poison=poison)
        for field in DERIVATIVE_FIELDS:
            np.testing.assert_array_equal(
                getattr(actual, field), getattr(expected, field), err_msg=field
            )
        np.testing.assert_array_equal(response, expected_response)

    def test_the_buffers_are_the_same_arrays_over_repeated_calls(self) -> None:
        cache: dict = {}
        self.run_with(cache, poison=None)
        first = [buffer for block in cache["plan"].derivative_blocks.values() for buffer in block]
        self.run_with(cache, poison=None)
        second = [buffer for block in cache["plan"].derivative_blocks.values() for buffer in block]
        assert len(first) == len(second) > 0
        assert all(a is b for a, b in zip(first, second, strict=True))
