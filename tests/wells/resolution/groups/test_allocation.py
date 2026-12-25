"""Tests for `bores.wells.resolution.groups.allocation`."""

import typing
from collections.abc import Callable

import numpy as np
import pytest

from bores.simulation.runspec.options.wells import WellSolveOptions
from bores.types import Number
from bores.wells.base import Wells
from bores.wells.controls import EconomicLimit
from bores.wells.hydraulics.base import ConnectionFluids, WellBoreModel, compile_connection_fluids
from bores.wells.runtime.compile import CompiledWellSystem
from bores.wells.runtime.workspace import WellsWorkspace


def build_group_system(
    *,
    wells_per_group: int = 4,
    groups: int = 2,
    connections: int = 4,
    weak_well: int | None = None,
    gas_heavy_well: int | None = None,
    group_limits: tuple[EconomicLimit] = (),
    return_system: bool = False,
) -> (
    tuple[
        WellsWorkspace
        | Number
        | int
        | tuple[
            CompiledWellSystem | ConnectionFluids | WellBoreModel | WellSolveOptions | Wells, ...
        ],
        ...,
    ]
    | tuple[WellsWorkspace, Number, int, int]
):
    """
    Resolves producers in group control, in several groups, each with an oil rate target, on a real
    compiled system. A `weak_well` is given too little productivity to reach its share, and a `gas_heavy_well` a
    gas mobility fifty times the others'. `group_limits` are every group's economic limits.
    """
    import attrs

    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.simulation.runspec.options.wells import ConnectionPressureMode, WellSolveOptions
    from bores.types import Orientation, PhaseValues
    from bores.wells.controls import ProducerControlMode
    from bores.wells.factories import (
        make_group_control,
        make_producer,
        make_well_controls,
        make_wells,
    )
    from bores.wells.groups import GroupControls, WellGroup, WellGroups
    from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
    from bores.wells.resolution.system import resolve_wells
    from bores.wells.runtime.compile import compile_well_system
    from bores.wells.runtime.workspace import build_wells_workspace
    from bores.wells.state import ConnectionSample

    count = wells_per_group * groups
    grid = make_cartesian_grid(nx=count, ny=1, nz=connections, dx=50.0, dy=50.0, dz=10.0)
    wells, controls = [], {}
    for i in range(count):
        well, control = make_producer(
            f"W{i}",
            surface_location=(25.0 + 50.0 * i, 25.0),
            perforation_depths=(0.0, 10.0 * connections),
            target_bhp=1000.0,
            reference_depth=5.0,
            group=f"G{i % groups}",
        )
        wells.append(well)
        controls[f"W{i}"] = attrs.evolve(
            control, mode=ProducerControlMode.GROUP, guide_rate=1.0 + (i % 3) * 0.5
        )
    group_target = wells_per_group * 400.0
    rich_wells = make_wells(*wells)
    compiled = compile_well_system(
        rich_wells,
        make_well_controls(**controls),
        grid,
        permeabilities={
            orientation: np.full(count * connections, 100.0) for orientation in Orientation
        },
        group_controls=GroupControls({
            f"G{g}": make_group_control(target_rate=group_target, limits=group_limits)
            for g in range(groups)
        }),
        groups=WellGroups({
            f"G{g}": WellGroup(name=f"G{g}", parent="FIELD") for g in range(groups)
        }),
    )
    if weak_well is not None:
        offsets = compiled.perforations.well_offsets
        compiled.perforations.well_indices[offsets[weak_well] : offsets[weak_well + 1]] *= 1e-4

    samples = [
        ConnectionSample(
            cell_index=k,
            pressure=3000.0 + 2.0 * k,
            temperature=200.0,
            saturations=PhaseValues(0.6, 0.3, 0.1),
            mobilities=PhaseValues(0.2, 0.1, 0.5),
            densities=PhaseValues(50.0, 62.4, 5.0),
            viscosities=PhaseValues(1.0, 0.5, 0.02),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.2, 1.0, 0.01),
        )
        for k in range(connections)
    ]
    fluids = compile_connection_fluids(connection_samples=samples)
    heavy_fluids = compile_connection_fluids(
        connection_samples=[
            sample._replace(mobilities=PhaseValues(0.2, 0.1, 25.0)) for sample in samples
        ]
    )

    def get_fluids(row: int | np.integer) -> ConnectionFluids:
        return heavy_fluids if row == gas_heavy_well else fluids

    tubing = homogeneous_wellbore(tubing_inner_diameter=0.25)
    workspace = build_wells_workspace(
        n_wells=count, n_connections=int(compiled.perforations.well_indices.shape[0])
    )
    options = WellSolveOptions(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS)
    resolve_wells(
        compiled_system=compiled,
        workspace=workspace,
        options=options,
        get_tubing_performance=lambda row: tubing,
        get_connection_fluids=get_fluids,
    )
    if return_system:
        return (
            workspace,
            group_target,
            groups,
            count,
            (compiled, options, fluids, tubing, rich_wells),
        )
    return workspace, group_target, groups, count


def resolve_group_system_again(
    system: tuple[
        CompiledWellSystem | ConnectionFluids | WellBoreModel | WellSolveOptions | Wells, ...
    ],
) -> Callable[..., typing.Any]:
    from bores.wells.resolution.system import resolve_wells

    compiled, options, fluids, tubing, _ = system
    return lambda workspace: resolve_wells(
        compiled_system=compiled,
        workspace=workspace,
        options=options,
        get_tubing_performance=lambda row: tubing,
        get_connection_fluids=lambda row: fluids,
    )


class TestGroupAllocation:
    """Group targets are allocated across member wells."""

    def test_group_oil_rate_targets_are_met_across_the_wells_of_each_group(self) -> None:
        workspace, group_target, groups, count = build_group_system()
        for group in range(groups):
            total = float(workspace.surface_oil_rates[group:count:groups].sum())
            assert total == pytest.approx(group_target, rel=1e-3)
        assert np.all(workspace.surface_oil_rates > 0.0)

    def test_a_well_that_cannot_reach_its_share_has_the_shortfall_taken_up_by_its_group(
        self,
    ) -> None:
        even, group_target, groups, count = build_group_system()
        workspace, _, _, _ = build_group_system(weak_well=0)
        # The weak well falls short of what it produced with the others, and its group still makes
        # its target, so the other wells in the group are producing more.
        assert workspace.surface_oil_rates[0] < 0.5 * even.surface_oil_rates[0]
        total = float(workspace.surface_oil_rates[0:count:groups].sum())
        assert total == pytest.approx(group_target, rel=1e-3)
        others = workspace.surface_oil_rates[groups:count:groups]
        assert np.all(others > even.surface_oil_rates[groups:count:groups])

    def test_group_control_stays_configured_after_wells_are_resolved(self) -> None:
        from bores.wells.runtime.compile import ProducerControlModeTag

        workspace, _, _, count, system = build_group_system(return_system=True)
        compiled = system[0]
        assert (compiled.controls.control_modes == ProducerControlModeTag.GROUP).all()
        assert (workspace.group_control_modes != -1).all()
        assert not np.isnan(workspace.group_target_rates).any()
        assert workspace.group_control_modes.shape[0] == count

    def test_a_changed_group_target_is_allocated_again_on_the_next_resolve(self) -> None:
        workspace, target, groups, count, system = build_group_system(return_system=True)
        compiled = system[0]
        compiled.group_controls.target_rates[:] = 1.5 * target
        resolve_group_system_again(system)(workspace)
        for group in range(groups):
            delivered = workspace.surface_oil_rates[group:count:groups].sum()
            assert delivered == pytest.approx(1.5 * target, rel=1e-3)

    def test_a_member_that_was_short_of_its_share_recovers_when_it_can_deliver_again(self) -> None:
        workspace, target, groups, count, system = build_group_system(
            weak_well=0, return_system=True
        )
        compiled = system[0]
        shortfall = workspace.surface_oil_rates[0]
        offsets = compiled.perforations.well_offsets
        compiled.perforations.well_indices[offsets[0] : offsets[1]] *= 1e4
        resolve_group_system_again(system)(workspace)
        assert workspace.surface_oil_rates[0] > shortfall
        assert workspace.surface_oil_rates[0:count:groups].sum() == pytest.approx(target, rel=1e-3)

    def test_a_group_member_is_reported_with_the_control_its_group_gave_it(self) -> None:
        from bores.wells.runtime.compile import ProducerControlModeTag
        from bores.wells.runtime.states import load_wells_states

        workspace, _, _, _, system = build_group_system(return_system=True)
        compiled = system[0]
        states = load_wells_states(wells=system[4], compiled_system=compiled, workspace=workspace)
        assert (workspace.group_control_modes == ProducerControlModeTag.OIL_RATE).all()
        assert all(
            state.active_control.mode.value == "oil_rate" for state in states.states.values()
        )
        assert all(state.active_control.target_rate > 0.0 for state in states.states.values())

    def test_a_group_reallocates_a_shut_in_members_share_to_the_wells_still_open(self) -> None:
        from bores.wells.controls import EconomicLimit, EconomicQuantity, WorkoverAction

        limit = EconomicLimit(
            quantity=EconomicQuantity.GOR, max_value=2000.0, workover_action=WorkoverAction.WELL
        )
        workspace, target, groups, count, system = build_group_system(
            wells_per_group=4, gas_heavy_well=0, group_limits=(limit,), return_system=True
        )
        compiled = system[0]
        members = list(range(0, count, groups))
        assert workspace.economic_shutins[0] == 1
        assert workspace.surface_oil_rates[0] == 0.0
        assert not workspace.economic_shutins[members[1:]].any()
        assert workspace.surface_oil_rates[members].sum() == pytest.approx(target, rel=1e-3)
        assert (compiled.controls.control_modes == compiled.controls.control_modes[0]).all()


def resolve_deck(deck: typing.Any, *, plan_cache: dict | None = None) -> dict:
    """Resolves a group deck through the compiled groups."""
    from bores.wells.resolution.system import resolve_wells

    return resolve_wells(
        compiled_system=deck.compiled,
        workspace=deck.workspace,
        options=deck.options,
        get_tubing_performance=deck.get_tubing,
        get_connection_fluids=deck.get_fluids,
        plan_cache=plan_cache,
    )


class TestGroupInvariants:
    """Whatever the members do, a group delivers no more than its target and nothing is lost."""

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"nested": True},
            {"weak_wells": (0,)},
            {"weak_wells": (0, 2)},
            {"weak_wells": (0, 1, 2, 3, 4, 5, 6, 7), "target_per_well": 4000.0},
            {"guide_rates": (None,)},
            {"guide_rates": (None, 2.0, 0.5)},
            {"nested": True, "weak_wells": (0, 3), "groups": 3, "wells_per_group": 3},
        ],
        ids=[
            "flat",
            "nested",
            "one_member_short",
            "some_members_short",
            "every_member_short",
            "no_guide_rates",
            "mixed_guide_rates",
            "nested_with_short_members",
        ],
    )
    def test_a_group_delivers_no_more_than_its_target(self, options: dict) -> None:
        from tests.wells.resolution.groups.factories import check_group_invariants, make_group_deck

        check_group_invariants(make_group_deck(**options), groups=options.get("groups", 2))


class TestNestedGroups:
    """A group nested in another keeps to its own target, whatever the group above falls short of."""

    def test_the_shortfall_of_a_nested_group_goes_to_its_own_members_and_not_to_its_siblings(
        self,
    ) -> None:
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck(
            nested=True, groups=3, wells_per_group=3, weak_wells=(0, 3), target_per_well=400.0
        )
        resolve_deck(deck)
        oil = deck.workspace.surface_oil_rates
        short, *siblings = (float(oil[group::3].sum()) for group in range(3))
        assert siblings == [pytest.approx(deck.group_target, rel=1e-3)] * 2
        # The group made short by its weak members is made up by its third, and by it alone
        assert short > float(oil[0] + oil[3] + 400.0)
        assert float(oil[6]) > 400.0
        assert float(oil.sum()) <= 3 * deck.group_target * (1.0 + 1e-3)


class TestRedistributionRetiresShortMembers:
    """With the option on, a member that fell short is not given a share again."""

    def test_the_rounds_do_not_grow_and_the_group_delivers_the_same(self) -> None:
        import attrs

        from bores.wells.resolution.groups.rounds import STATE_ROUNDS
        from tests.wells.resolution.groups.factories import make_group_deck

        results = {}
        for retire in (False, True):
            deck = make_group_deck(weak_wells=(0, 2), target_per_well=3000.0)
            deck.options = attrs.evolve(deck.options, retire_short_group_members=retire)
            cache: dict = {}
            resolve_deck(deck, plan_cache=cache)
            rounds = int(cache["group_scratch"][1].state[STATE_ROUNDS])
            results[retire] = (rounds, deck.workspace.surface_oil_rates.copy())
        assert results[True][0] <= results[False][0]
        np.testing.assert_allclose(results[True][1], results[False][1], rtol=1e-3)


class TestGuideRates:
    """A group's target is shared by weights that can be shared by."""

    @pytest.mark.parametrize("guide_rates", [(-1.0, 2.0), (0.0,), (float("inf"),)])
    def test_a_system_with_unusable_guide_rates_is_refused_naming_the_group(
        self, guide_rates: tuple
    ) -> None:
        from bores.errors import ValidationError
        from tests.wells.resolution.groups.factories import make_group_deck

        with pytest.raises(ValidationError, match="Group 'G0'"):
            make_group_deck(guide_rates=guide_rates)

    def test_weights_that_became_unusable_after_the_build_stop_the_solve_naming_the_group(
        self,
    ) -> None:
        from bores.errors import ValidationError
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck()
        deck.compiled.controls.guide_rates[:] = 0.0
        with pytest.raises(ValidationError, match=r"Group 'G0'.*guide rate"):
            resolve_deck(deck)


class TestRedistributionFailure:
    """A member that fails when it is solved again is named with its group."""

    def test_the_failed_member_is_named_and_the_others_of_its_round_are_written(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from bores.errors import BORESError
        from bores.wells.resolution import system
        from bores.wells.resolution.solve import wells as solve_wells
        from bores.wells.resolution.status import RESOLVED
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck(weak_wells=(0,))
        solve_first = solve_wells.resolve_wells

        def poison_after_first_pass(**kwargs: typing.Any) -> typing.Any:
            wells_pass = solve_first(**kwargs)
            start = int(wells_pass.inputs.fluid_starts[2])
            wells_pass.fluids.pressures[start : start + 4] = np.nan
            return wells_pass

        monkeypatch.setattr(system.solve_wells, "resolve_wells", poison_after_first_pass)
        with pytest.raises(BORESError, match=r"Group 'G0', Well 'W2'"):
            resolve_deck(deck)
        assert deck.workspace.statuses[4] == RESOLVED
        assert deck.workspace.statuses[2] != RESOLVED


class TestGroupBuffers:
    """The group loops reuse their buffers and give the same bits on any number of threads."""

    def test_the_buffers_are_the_same_arrays_over_repeated_calls(self) -> None:
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck(weak_wells=(0,))
        cache: dict = {}
        resolve_deck(deck, plan_cache=cache)
        scratch = cache["group_scratch"][1]
        identities = [id(array) for array in scratch]
        for _ in range(5):
            resolve_deck(deck, plan_cache=cache)
        assert [id(array) for array in cache["group_scratch"][1]] == identities

    def test_one_thread_and_all_of_them_give_identical_results(self) -> None:
        import numba

        from tests.wells.resolution.groups.factories import make_group_deck

        results = []
        previous = numba.get_num_threads()
        try:
            for threads in (1, previous):
                numba.set_num_threads(threads)
                deck = make_group_deck(weak_wells=(0, 2), nested=True)
                resolve_deck(deck)
                results.append(deck.workspace.surface_oil_rates.copy())
        finally:
            numba.set_num_threads(previous)
        np.testing.assert_array_equal(results[0], results[1])


class TestOrderRowsForThreads:
    """The wells of a round are ordered costliest first, dealt out to blocks when asked."""

    @pytest.mark.parametrize(
        ("chunk_size", "expected"),
        [(1, [2, 0, 3, 1]), (0, [2, 3, 0, 1])],
        ids=["chunks", "blocks"],
    )
    def test_the_order(self, chunk_size: int, expected: list[int]) -> None:
        from bores.wells.resolution.groups.rounds import order_rows_for_threads

        rows = np.array([0, 1, 2, 3], dtype=np.int64)
        ordered = np.zeros(4, dtype=np.int64)
        order_rows_for_threads(
            rows=rows,
            count=4,
            relative_costs=np.array([3, 1, 5, 2], dtype=np.int64),
            thread_count=2,
            chunk_size=chunk_size,
            sorted_rows=np.zeros(4, dtype=np.int64),
            ordered_rows=ordered,
        )
        assert ordered.tolist() == expected


class TestGroupWithoutAnAllocatableMode:
    """A group whose own mode has no target is skipped, and its members under it are refused."""

    def test_a_member_left_without_an_allocation_is_refused_naming_it(self) -> None:
        from bores.errors import ValidationError
        from bores.wells.runtime.compile import GroupProducerControlModeTag
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck()
        deck.compiled.group_controls.control_modes[:] = int(GroupProducerControlModeTag.NONE)
        with pytest.raises(ValidationError, match=r"Well 'W0'.*GRUP"):
            resolve_deck(deck)


class TestFinalSolveIsReportedOnce:
    """Only the last solve of a well is a result, so each well is warned about once per call."""

    def test_a_well_is_warned_about_at_most_once_however_many_rounds_it_was_solved_in(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        from tests.wells.resolution.groups.factories import make_group_deck

        deck = make_group_deck(weak_wells=(0, 2), target_per_well=2000.0)
        with caplog.at_level("WARNING"):
            resolve_deck(deck)
        names = [f"W{row}" for row in range(len(deck.compiled.names))]
        for name in names:
            mentions = [record for record in caplog.records if f"'{name}'" in record.getMessage()]
            assert len(mentions) <= 1, name


class TestInjectorGroups:
    """A group of injectors is allocated its target of the phase it injects."""

    def make_deck(self, **options: typing.Any) -> typing.Any:
        from bores.types import FluidPhase
        from tests.wells.resolution.groups.factories import make_group_deck

        return make_group_deck(injected_phase=FluidPhase.WATER, target_per_well=200.0, **options)

    def test_the_injection_of_each_group_meets_its_target_and_the_target_is_kept(self) -> None:
        deck = self.make_deck()
        before = deck.compiled.group_controls.target_rates.copy()
        resolve_deck(deck)
        count = len(deck.compiled.names)
        rates = np.abs(deck.workspace.surface_water_rates)
        for group in range(2):
            assert rates[group:count:2].sum() == pytest.approx(deck.group_target, rel=1e-3)
        assert (deck.compiled.group_controls.target_rates == before).all()

    def test_an_injector_held_by_its_own_limit_has_its_share_taken_up_by_the_others(self) -> None:
        from bores.wells.controls import BHPLimit

        deck = self.make_deck(well_limits={0: (BHPLimit(max_value=3001.0),)})
        resolve_deck(deck)
        count = len(deck.compiled.names)
        rates = np.abs(deck.workspace.surface_water_rates)
        assert rates[0] < 0.5 * rates[2]
        assert rates[0:count:2].sum() == pytest.approx(deck.group_target, rel=1e-3)


class TestMemberShutByItsOwnLimit:
    """A member that an economic limit shuts while its group is redistributed leaves its share."""

    def test_the_share_moves_to_the_remaining_members_and_nothing_raises(self) -> None:
        from bores.wells.controls import EconomicLimit, EconomicQuantity, WorkoverAction
        from tests.wells.resolution.groups.factories import make_group_deck

        limit = EconomicLimit(
            quantity=EconomicQuantity.OIL_RATE,
            min_value=300.0,
            workover_action=WorkoverAction.WELL,
        )
        deck = make_group_deck(
            weak_wells=(0,), well_limits={0: (limit,)}, enforce_economic_limits=True
        )
        resolve_deck(deck)
        count = len(deck.compiled.names)
        workspace = deck.workspace
        assert workspace.economic_shutins[0] == 1
        assert workspace.surface_oil_rates[0] == 0.0
        assert np.isfinite(workspace.surface_oil_rates).all()
        assert workspace.surface_oil_rates[0:count:2].sum() == pytest.approx(
            deck.group_target, rel=1e-3
        )
