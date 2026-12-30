"""Tests for `bores.wells.resolution.sweep.plan`."""

import typing
from collections.abc import Callable, Iterator

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.precision import with_precision
from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
from bores.wells.hydraulics.base import ConnectionFluids
from bores.wells.hydraulics.beggs_and_brill import beggs_and_brill_wellbore
from bores.wells.resolution.sweep.plan import (
    WellSelection,
    get_flowing_layout,
    get_settings,
    order_wells_for_threads,
    select_wells,
)
from bores.wells.resolution.system import resolve_wells
from bores.wells.runtime.compile import CompiledWellSystem, ProducerControlModeTag
from bores.wells.runtime.workspace import WellsWorkspace
from tests.wells.factories import (
    FIELDS,
    SURFACE,
    make_connection_fluids,
    make_mixed_wells,
    make_vfp_table,
    make_vfp_tables,
)


def precision(request: pytest.FixtureRequest) -> Iterator[type[np.floating]]:
    with with_precision(request.param):
        yield request.param


class TestOrderWellsForThreads:
    COSTS = np.array([2] * 6 + [7] * 6 + [11] * 6)

    @pytest.mark.parametrize("chunk_size", [0, 1, 4])
    @pytest.mark.parametrize("thread_count", [1, 3, 4, 8])
    def test_every_well_appears_once(self, chunk_size: int, thread_count: int) -> None:
        rows = np.arange(18)
        ordered = order_wells_for_threads(
            rows=rows,
            relative_costs=self.COSTS,
            thread_count=thread_count,
            chunk_size=chunk_size,
        )
        assert sorted(ordered.tolist()) == rows.tolist()

    def test_dynamic_scheduling_takes_the_costliest_wells_first(self) -> None:
        ordered = order_wells_for_threads(
            rows=np.arange(18), relative_costs=self.COSTS, thread_count=4, chunk_size=1
        )
        assert self.COSTS[ordered].tolist() == sorted(self.COSTS.tolist(), reverse=True)

    def test_static_scheduling_gives_every_block_a_similar_cost(self) -> None:
        rows = np.arange(18)
        ordered = order_wells_for_threads(
            rows=rows, relative_costs=self.COSTS, thread_count=4, chunk_size=0
        )
        dealt = [int(block.sum()) for block in np.array_split(self.COSTS[ordered], 4)]
        natural = [int(block.sum()) for block in np.array_split(self.COSTS, 4)]
        assert max(dealt) - min(dealt) < max(natural) - min(natural)
        assert max(dealt) <= 33

    def test_the_rows_keep_their_own_costs(self) -> None:
        rows = np.array([40, 10, 30, 20])
        ordered = order_wells_for_threads(
            rows=rows,
            relative_costs=np.array([1, 4, 2, 3]),
            thread_count=2,
            chunk_size=1,
        )
        assert ordered.tolist() == [10, 20, 30, 40]

    def test_one_thread_keeps_the_costliest_first_order(self) -> None:
        ordered = order_wells_for_threads(
            rows=np.arange(6),
            relative_costs=np.array([1, 5, 3, 5, 2, 4]),
            thread_count=1,
            chunk_size=0,
        )
        assert ordered.tolist() == [1, 3, 5, 2, 4, 0]


class TestFlowingLayout:
    """Which connections flow, and where each well's begin among them."""

    def test_only_connections_in_effect_and_open_are_listed_with_each_wells_start(self) -> None:
        system, _ = make_mixed_wells(n_wells=3, n_connections=3)
        system.perforations.completion_statuses[1] = 0
        system.perforations.schedule_statuses[7] = 0
        rows, offsets = get_flowing_layout(compiled_system=system)
        assert rows.tolist() == [0, 2, 3, 4, 5, 6, 8]
        assert offsets.tolist() == [0, 2, 5, 7]


class TestWellPlan:
    """The plan of the wells is kept while what it was made from stays equal, and only then."""

    @staticmethod
    def select(
        cache: dict[str, typing.Any],
        system: CompiledWellSystem,
        workspace: WellsWorkspace,
        *,
        tubing: typing.Any,
        options: WellSolveOptions | None = None,
    ) -> WellSelection:
        selection = select_wells(
            compiled_system=system,
            workspace=workspace,
            options=options
            or WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS),
            get_tubing_performance=lambda row: tubing,
            get_surface_sample=lambda row: SURFACE,
            plan_cache=cache,
        )
        assert selection is not None
        return selection

    def test_an_unchanged_system_keeps_its_plan(self) -> None:
        system, workspace = make_mixed_wells()
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        first = self.select(cache, system, workspace, tubing=tubing)
        kept = cache["plan"]
        second = self.select(cache, system, workspace, tubing=tubing)
        assert cache["plan"] is kept
        assert second.taken == first.taken

    @pytest.mark.parametrize(
        "change",
        [
            lambda system, workspace: system.schedule_statuses.__setitem__(0, 0),
            lambda system, workspace: system.open_statuses.__setitem__(0, 0),
            lambda system, workspace: system.perforations.completion_statuses.__setitem__(0, 0),
            lambda system, workspace: system.perforations.schedule_statuses.__setitem__(0, 0),
            lambda system, workspace: system.perforations.row_statuses.__setitem__(0, 0),
            lambda system, workspace: system.crossflow_flags.__setitem__(0, 0),
            lambda system, workspace: system.controls.control_modes.__setitem__(
                0, ProducerControlModeTag.OIL_RATE
            ),
            lambda system, workspace: system.controls.vfp_table_numbers.__setitem__(0, 3),
            lambda system, workspace: workspace.group_control_modes.__setitem__(
                0, ProducerControlModeTag.OIL_RATE
            ),
            lambda system, workspace: system.controls.limits.min_values.__setitem__(
                slice(None), 123.0
            ),
        ],
        ids=[
            "schedule_status",
            "open_status",
            "completion_status",
            "connection_schedule_status",
            "connection_row_status",
            "crossflow_flag",
            "control_mode",
            "vfp_table_number",
            "group_control_mode",
            "limit_value",
        ],
    )
    def test_a_change_in_place_of_what_it_was_made_from_makes_a_new_plan(
        self, change: Callable[[CompiledWellSystem, WellsWorkspace], typing.Any]
    ) -> None:
        system, workspace = make_mixed_wells()
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        self.select(cache, system, workspace, tubing=tubing)
        kept = cache["plan"]
        change(system, workspace)
        self.select(cache, system, workspace, tubing=tubing)
        assert cache["plan"] is not kept

    def test_a_well_with_none_flowing_is_taken_to_be_recorded_shut(self) -> None:
        system, workspace = make_mixed_wells()
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        offsets = system.perforations.well_offsets
        system.perforations.completion_statuses[offsets[1] + 2] = 0
        system.perforations.completion_statuses[offsets[2] : offsets[3]] = 0
        taken = self.select({}, system, workspace, tubing=tubing).taken
        assert 1 in taken
        assert 2 in taken

    def test_the_plan_carries_the_flowing_layout_of_the_system_it_was_made_from(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3, n_connections=3)
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        self.select(cache, system, workspace, tubing=tubing)
        system.perforations.schedule_statuses[7] = 0
        plan = self.select(cache, system, workspace, tubing=tubing).plan
        rows, offsets = get_flowing_layout(compiled_system=system)
        assert plan.flowing_rows.tolist() == rows.tolist()
        assert plan.flowing_offsets.tolist() == offsets.tolist()

    def test_limits_that_are_not_a_number_do_not_make_a_new_plan_on_each_call(self) -> None:
        system, workspace = make_mixed_wells()
        system.controls.limits.min_values[:] = np.nan
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        self.select(cache, system, workspace, tubing=tubing)
        kept = cache["plan"]
        self.select(cache, system, workspace, tubing=tubing)
        assert cache["plan"] is kept

    def test_another_tubing_object_makes_a_new_plan(self) -> None:
        system, workspace = make_mixed_wells()
        cache: dict[str, typing.Any] = {}
        self.select(
            cache, system, workspace, tubing=beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        )
        kept = cache["plan"]
        self.select(
            cache, system, workspace, tubing=beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        )
        assert cache["plan"] is not kept

    def test_other_tunables_make_a_new_plan(self) -> None:
        system, workspace = make_mixed_wells()
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        self.select(cache, system, workspace, tubing=tubing)
        kept = cache["plan"]
        self.select(
            cache,
            system,
            workspace,
            tubing=tubing,
            options=WellSolveOptions(
                connection_pressure_mode=ConnectionPressureMode.HELD_HEADS,
                maximum_well_iterations=7,
            ),
        )
        assert cache["plan"] is not kept

    def test_a_group_allocation_changes_the_targets_without_a_new_plan(self) -> None:
        system, workspace = make_mixed_wells()
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        before = self.select(cache, system, workspace, tubing=tubing)
        kept = cache["plan"]
        system.controls.target_rates[:] = 55.0
        after = self.select(cache, system, workspace, tubing=tubing)
        assert cache["plan"] is kept
        assert not np.array_equal(before.target_rates, after.target_rates)
        assert (after.target_rates == 55.0).all()

    def test_resolving_with_a_kept_plan_gives_the_same_bits_as_a_new_plan_each_time(self) -> None:
        results = []
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        for keep in (False, True):
            system, workspace = make_mixed_wells()
            options = WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS)
            cache: dict[str, typing.Any] = {}
            for target in (900.0, 800.0, 700.0):
                system.controls.target_bhps[:] = target
                resolve_wells(
                    compiled_system=system,
                    workspace=workspace,
                    options=options,
                    get_tubing_performance=lambda row: tubing,
                    get_connection_fluids=lambda row: make_connection_fluids(count=3),
                    get_surface_sample=lambda row: SURFACE,
                    plan_cache=cache if keep else None,
                )
            results.append(np.concatenate([getattr(workspace, field) for field in FIELDS]))
        np.testing.assert_array_equal(results[0], results[1])


class TestPlanSettings:
    """The settings of a pass are kept for equal options and built again when one value moves."""

    def test_settings_follow_the_options_they_were_built_for(self) -> None:
        system, workspace = make_mixed_wells()
        tubing = beggs_and_brill_wellbore(tubing_inner_diameter=0.25)
        cache: dict[str, typing.Any] = {}
        options = WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS)
        selection = TestWellPlan.select(cache, system, workspace, tubing=tubing, options=options)
        dtype = np.dtype(workspace.bhps.dtype)
        plan = selection.plan
        first = get_settings(compiled_system=system, plan=plan, options=options, dtype=dtype)
        again = get_settings(compiled_system=system, plan=plan, options=options, dtype=dtype)
        assert again[0] is first[0]

        looser = WellSolveOptions(
            connection_pressure_mode=ConnectionPressureMode.HELD_HEADS,
            maximum_well_iterations=options.maximum_well_iterations + 7,
        )
        changed = get_settings(compiled_system=system, plan=plan, options=looser, dtype=dtype)
        assert changed[0].max_iterations == options.maximum_well_iterations + 7


class TestSelectionByTubing:
    """A VFP table or a tubing fluid table does not keep a well out of the compiled pass."""

    @staticmethod
    def select(
        system: CompiledWellSystem,
        workspace: WellsWorkspace,
        *,
        tubing: typing.Any,
        surface_sample: bool = True,
        mode: ConnectionPressureMode = ConnectionPressureMode.HELD_HEADS,
    ) -> WellSelection:
        selection = select_wells(
            compiled_system=system,
            workspace=workspace,
            options=WellSolveOptions(connection_pressure_mode=mode),
            get_tubing_performance=lambda row: tubing,
            get_surface_sample=(lambda row: SURFACE) if surface_sample else None,
        )
        assert selection is not None
        return selection

    def test_wells_with_a_vfp_table_are_taken_and_carry_their_table(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.vfp_table_numbers[:] = 3
        tables = make_vfp_tables()
        selection = self.select(system, workspace, tubing=tables, surface_sample=False)
        assert selection.taken == [0, 1, 2]
        assert all(table is tables.producers[3] for table in selection.vfp_tables)

    def test_a_well_held_to_thp_with_a_vfp_table_needs_no_surface_sample(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.vfp_table_numbers[:] = 3
        system.controls.control_modes[1] = ProducerControlModeTag.THP
        system.controls.target_thps[1] = 500.0
        selection = self.select(system, workspace, tubing=make_vfp_tables(), surface_sample=False)
        assert selection.taken == [0, 1, 2]

    def test_a_well_held_to_thp_with_only_a_wellbore_and_no_surface_sample_is_taken_and_fails_in_the_pass(
        self,
    ) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.control_modes[1] = ProducerControlModeTag.THP
        system.controls.target_thps[1] = 500.0
        selection = self.select(
            system,
            workspace,
            tubing=beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
            surface_sample=False,
        )
        assert selection.taken == [0, 1, 2]
        assert selection.surface_sample_by_well[1] is None

    def test_a_surface_sample_is_asked_for_only_a_well_with_a_correlation(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.vfp_table_numbers[:] = 3
        asked: list[int] = []
        selection = select_wells(
            compiled_system=system,
            workspace=workspace,
            options=WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS),
            get_tubing_performance=lambda row: make_vfp_tables(),
            get_surface_sample=lambda row: asked.append(row) or SURFACE,
        )
        assert selection is not None
        assert selection.taken == [0, 1, 2]
        assert asked == []
        assert selection.surface_sample_by_well == [None, None, None]

    def test_a_vfp_table_that_warns_on_extrapolation_is_taken_and_listed_for_its_warning(
        self,
    ) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.vfp_table_numbers[:] = 3
        tables = type(make_vfp_tables())(producers={3: make_vfp_table(warn_on_extrapolation=True)})
        selection = self.select(system, workspace, tubing=tables)
        assert selection.taken == [0, 1, 2]
        assert {id(table) for _, table in selection.plan.warning_tables} == {
            id(tables.producers[3])
        }

    def test_a_well_with_no_wellbore_under_hydraulic_pressures_is_refused_naming_it(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.vfp_table_numbers[:] = 3
        with pytest.raises(ValidationError, match="Well 'W0'"):
            self.select(
                system, workspace, tubing=make_vfp_tables(), mode=ConnectionPressureMode.HYDRAULIC
            )


class TestSelectionByTarget:
    """A producer held to a zero rate is a stopped well, which the compiled pass takes."""

    @staticmethod
    def select(system: CompiledWellSystem, workspace: WellsWorkspace) -> WellSelection:
        selection = select_wells(
            compiled_system=system,
            workspace=workspace,
            options=WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.UNIFORM_BHP),
            get_tubing_performance=lambda row: None,
            get_surface_sample=None,
        )
        assert selection is not None
        return selection

    @pytest.mark.parametrize(
        "mode",
        [
            ProducerControlModeTag.OIL_RATE,
            ProducerControlModeTag.WATER_RATE,
            ProducerControlModeTag.GAS_RATE,
            ProducerControlModeTag.LIQUID_RATE,
            ProducerControlModeTag.RESERVOIR_VOLUME_RATE,
            ProducerControlModeTag.HISTORY_RESERVOIR_VOLUME_RATE,
        ],
    )
    def test_a_producer_with_a_zero_rate_target_is_taken(
        self, mode: ProducerControlModeTag
    ) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.control_modes[1] = mode
        system.controls.target_rates[1] = 0.0
        assert self.select(system, workspace).taken == [0, 1, 2]

    def test_a_producer_with_a_rate_target_is_taken(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.control_modes[1] = ProducerControlModeTag.OIL_RATE
        system.controls.target_rates[1] = 100.0
        assert self.select(system, workspace).taken == [0, 1, 2]

    def test_a_bottom_hole_pressure_control_with_a_zero_rate_is_taken(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.target_rates[1] = 0.0
        assert self.select(system, workspace).taken == [0, 1, 2]

    def test_a_target_that_changes_to_zero_and_back_keeps_the_well_taken(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.control_modes[1] = ProducerControlModeTag.OIL_RATE
        system.controls.target_rates[1] = 100.0
        for rate in (100.0, 0.0, 100.0):
            system.controls.target_rates[1] = rate
            assert self.select(system, workspace).taken == [0, 1, 2]

    def test_a_group_allocation_of_zero_to_a_member_keeps_it_taken(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3)
        system.controls.control_modes[1] = ProducerControlModeTag.GROUP
        workspace.group_control_modes[1] = ProducerControlModeTag.OIL_RATE
        workspace.group_target_rates[1] = 0.0
        assert self.select(system, workspace).taken == [0, 1, 2]
        workspace.group_target_rates[1] = 50.0
        assert self.select(system, workspace).taken == [0, 1, 2]


class TestStackedLayout:
    """The fluids a pass is given are the fluids of the connections that flow now."""

    @staticmethod
    def resolve(system: CompiledWellSystem, workspace: WellsWorkspace) -> None:
        count = 3
        fluids = make_connection_fluids(count=count)
        n_wells = len(system.names)
        stacked = ConnectionFluids(
            *(np.tile(values, n_wells) for values in fluids)  # type: ignore[arg-type]
        )
        resolve_wells(
            compiled_system=system,
            workspace=workspace,
            options=WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.UNIFORM_BHP),
            get_tubing_performance=lambda row: None,
            get_connection_fluids=lambda row: fluids,
            stacked_fluids=(stacked, count * np.arange(n_wells, dtype=np.int64)),
        )

    def test_fluids_gathered_for_the_connections_that_flow_are_taken(self) -> None:
        system, workspace = make_mixed_wells(n_wells=3, n_connections=3)
        self.resolve(system, workspace)
        assert np.isfinite(workspace.bhps).all()

    def test_a_connection_shut_after_the_fluids_were_gathered_is_refused_naming_the_well(
        self,
    ) -> None:
        system, workspace = make_mixed_wells(n_wells=3, n_connections=3)
        offsets = system.perforations.well_offsets
        system.perforations.completion_statuses[offsets[1] + 1] = 0
        with pytest.raises(ValidationError, match="Well 'W1'"):
            self.resolve(system, workspace)


class TestColumnsAreNotWeighedByThePass:
    """The connection pressures have to be given less the heads of the columns."""

    @pytest.mark.parametrize(
        ("mode", "tubing"),
        [
            (ConnectionPressureMode.HYDROSTATIC, None),
            (
                ConnectionPressureMode.HYDROSTATIC,
                beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
            ),
            (
                ConnectionPressureMode.UNIFORM_BHP,
                beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
            ),
        ],
        ids=["hydrostatic_no_model", "hydrostatic_model", "uniform_model"],
    )
    def test_a_call_that_leaves_a_column_to_the_pass_is_refused_naming_the_well(
        self, mode: ConnectionPressureMode, tubing: typing.Any
    ) -> None:
        system, workspace = make_mixed_wells(n_wells=2)
        with pytest.raises(ValidationError, match=r"Well 'W0'.*HELD_HEADS"):
            select_wells(
                compiled_system=system,
                workspace=workspace,
                options=WellSolveOptions(connection_pressure_mode=mode),
                get_tubing_performance=lambda row: tubing,
                get_surface_sample=lambda row: SURFACE,
            )

    @pytest.mark.parametrize(
        ("mode", "tubing"),
        [
            (
                ConnectionPressureMode.HELD_HEADS,
                beggs_and_brill_wellbore(tubing_inner_diameter=0.25),
            ),
            (ConnectionPressureMode.UNIFORM_BHP, None),
        ],
        ids=["held_model", "uniform_no_model"],
    )
    def test_heads_given_or_no_column_passes(
        self, mode: ConnectionPressureMode, tubing: typing.Any
    ) -> None:
        system, workspace = make_mixed_wells(n_wells=2)
        selection = select_wells(
            compiled_system=system,
            workspace=workspace,
            options=WellSolveOptions(connection_pressure_mode=mode),
            get_tubing_performance=lambda row: tubing,
            get_surface_sample=lambda row: SURFACE,
        )
        assert selection is not None
