"""Tests for `bores.wells.resolution.compiled.derivatives`."""

import typing

import attrs
import numpy as np
import pytest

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
from bores.wells.resolution.derivatives import get_control_derivatives
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.resolution.system import resolve_wells
from bores.wells.trajectory import TrajectoryStation, WellLateral, WellTrajectory
from bores.wells.workspace import WellsWorkspace, build_wells_workspace
from tests.wells.factories import CROSSFLOW, NORMAL, SURFACE, WELLBORES, make_samples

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

CORRELATIONS = [*sorted(WELLBORES), "hydrostatic", "uniform"]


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
    mode = {
        "hydrostatic": ConnectionPressureMode.HYDROSTATIC,
        "uniform": ConnectionPressureMode.UNIFORM_BHP,
    }.get(correlation, ConnectionPressureMode.HYDRAULIC)
    tubing = (
        {}
        if correlation in ("hydrostatic", "uniform")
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
        spec=WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HYDRAULIC),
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
    scenario: Scenario, *, stacked: bool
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
    extra: dict[str, typing.Any] = {}
    if stacked:
        extra = dict(
            stacked_fluids=(
                stack_connection_fluids(fluids=fluids, dtype=np.dtype(np.float64)),
                starts,
            ),
            stacked_derivatives=stack_derivatives(parts=derivatives),
            bhp_response=response,
            response_done=response_done,
        )
    resolve_wells(
        compiled_system=system,
        workspace=workspace,
        spec=scenario.spec,
        get_tubing_performance=lambda row: scenario.tubing.get(row),
        get_connection_fluids=lambda row: fluids[row],
        get_surface_sample=lambda row: SURFACE,
        get_connection_derivatives=lambda row: derivatives[row],
        only_binding_thp=True,
        **extra,
    )
    return workspace, response, np.flatnonzero(~response_done)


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


def assert_same_as_one_at_a_time(scenario: Scenario, *, taken: int) -> None:
    """
    The compiled pass gives the derivatives of each well a well at a time gives, bit for bit,
    and takes `taken` of the wells.
    """
    reference, _, _ = run(scenario, stacked=False)
    workspace, response, left = run(scenario, stacked=True)
    assert len(scenario.system.names) - len(left) == taken
    for field in DERIVATIVE_FIELDS:
        np.testing.assert_array_equal(
            getattr(workspace, field), getattr(reference, field), err_msg=field
        )
    expected = read_response(
        system=scenario.system, workspace=reference, rows=np.arange(len(scenario.system.names))
    )
    left_over = read_response(system=scenario.system, workspace=workspace, rows=left)
    np.testing.assert_array_equal(response + left_over, expected)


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

    def test_connections_that_cross_flow_match(self) -> None:
        assert_same_as_one_at_a_time(
            make_scenario(correlation="hagedorn_brown", state=CROSSFLOW), taken=2
        )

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

    def test_a_well_held_to_its_tubing_head_pressure_is_left_to_the_well_at_a_time_path(
        self,
    ) -> None:
        scenario = make_scenario(
            correlation="beggs_brill",
            kinds=("producer", "producer"),
            modes=(ProducerControlModeTag.THP, ProducerControlModeTag.BHP),
        )
        scenario.system.controls.target_thps[0] = 800.0
        assert_same_as_one_at_a_time(scenario, taken=1)
