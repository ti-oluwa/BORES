"""Tests for `bores.wells.resolution.system.resolve_wells`: economic limits can be switched off."""

import attrs
import numpy as np
import pytest

from bores.errors import WellConvergenceError
from bores.wells.controls import EconomicLimit, EconomicQuantity, WorkoverAction
from bores.wells.resolution.spec import ConnectionPressureMode
from bores.wells.resolution.system import resolve_wells
from tests.wells.factories import NORMAL, Well, resolve_well_workspace
from tests.wells.resolution.groups.test_allocation import build_group_system
from tests.wells.resolution.test_limits import make_well

IMPOSSIBLE_MINIMUM_RATE = 1e15


def resolve_again(system: tuple, workspace: object, *, enforce: bool) -> None:
    compiled, spec, fluids, tubing, _ = system
    resolve_wells(
        compiled_system=compiled,
        workspace=workspace,  # type: ignore[arg-type]
        spec=spec,
        get_tubing_performance=lambda row: tubing,
        get_connection_fluids=lambda row: fluids,
        enforce_economic_limits=enforce,
    )


class TestEconomicLimitsSwitch:
    """With enforcement off, economic limits neither shut a well nor cut a group's target."""

    @staticmethod
    def build(action: WorkoverAction) -> tuple:
        limit = EconomicLimit(
            quantity=EconomicQuantity.OIL_RATE,
            min_value=IMPOSSIBLE_MINIMUM_RATE,
            workover_action=action,
        )
        return build_group_system(
            wells_per_group=2, groups=1, group_limits=(limit,), return_system=True
        )

    def test_a_violated_group_limit_shuts_a_member_when_enforced(self) -> None:
        workspace, _, _, _, _ = self.build(WorkoverAction.WELL)
        assert workspace.economic_shutins.any()

    def test_a_violated_group_limit_leaves_every_well_open_when_not_enforced(self) -> None:
        workspace, _, _, _, system = self.build(WorkoverAction.WELL)
        workspace.economic_shutins[:] = 0
        resolve_again(system, workspace, enforce=False)
        assert not workspace.economic_shutins.any()

    def test_the_group_target_is_not_cut_again_by_repeated_unenforced_calls(self) -> None:
        workspace, _, _, _, system = self.build(WorkoverAction.RATE)
        group_controls = system[0].group_controls
        target = group_controls.target_rates.copy()
        for _ in range(5):
            resolve_again(system, workspace, enforce=False)
        np.testing.assert_array_equal(group_controls.target_rates, target)

    def test_the_spec_given_is_not_changed(self) -> None:
        _, _, _, _, system = self.build(WorkoverAction.WELL)
        spec = system[1]
        assert spec.enforce_economic_limits is True
        assert attrs.evolve(spec, enforce_economic_limits=False) is not spec


class TestWellEconomicLimitSwitch:
    """A well breaching its `WECON` limit shuts only while limits are enforced."""

    @staticmethod
    def make_violating_well() -> Well:
        return make_well(
            limits=[
                EconomicLimit(
                    quantity=EconomicQuantity.OIL_RATE,
                    min_value=IMPOSSIBLE_MINIMUM_RATE,
                    workover_action=WorkoverAction.WELL,
                )
            ]
        )

    def test_the_well_shuts_when_enforced(self) -> None:
        well = self.make_violating_well()
        well.resolve(*NORMAL)
        assert well.workspace.economic_shutins[0] == 1

    def test_the_well_stays_open_when_not_enforced(self) -> None:
        well = self.make_violating_well()
        well.spec = attrs.evolve(well.spec, enforce_economic_limits=False)
        well.resolve(*NORMAL)
        assert well.workspace.economic_shutins[0] == 0
        assert (well.workspace.connection_oil_rates > 0.0).all()

    def test_a_flag_already_set_is_left_as_it_is_when_not_enforced(self) -> None:
        well = self.make_violating_well()
        well.workspace.economic_shutins[0] = 1
        well.spec = attrs.evolve(well.spec, enforce_economic_limits=False)
        well.resolve(*NORMAL)
        assert well.workspace.economic_shutins[0] == 1

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled_pass"])
    @pytest.mark.parametrize("enforce", [True, False])
    def test_both_resolution_paths_follow_the_switch(self, compiled: bool, enforce: bool) -> None:
        well = self.make_violating_well()
        well.spec = attrs.evolve(well.spec, enforce_economic_limits=enforce)
        resolve_well_workspace(well, compiled=compiled)
        assert well.workspace.economic_shutins[0] == (1 if enforce else 0)


class TestRelaxedRetry:
    """A well that does not settle at the strict tolerance is solved again at the relaxed one."""

    @staticmethod
    def make_hard_well(*, relaxed_tolerance: float) -> Well:
        well = Well(kind="producer", mode=ConnectionPressureMode.HYDROSTATIC, bhp=1000.0)
        well.spec = attrs.evolve(
            well.spec,
            maximum_well_iterations=2,
            well_convergence_tolerance=1e-14,
            relaxed_well_convergence_tolerance=relaxed_tolerance,
        )
        return well

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    def test_a_well_that_fails_the_strict_tolerance_and_meets_the_relaxed_one_resolves(
        self, compiled: bool
    ) -> None:
        well = self.make_hard_well(relaxed_tolerance=1e-3)
        workspace = resolve_well_workspace(well, compiled=compiled)
        assert np.isfinite(workspace.bhps[0])
        assert workspace.surface_oil_rates[0] > 0.0

    @pytest.mark.parametrize("compiled", [False, True], ids=["one_at_a_time", "compiled"])
    def test_a_well_that_fails_both_tolerances_is_named_in_the_error(self, compiled: bool) -> None:
        well = self.make_hard_well(relaxed_tolerance=1e-14)
        with pytest.raises(WellConvergenceError, match=r"Well 'W', under BHP control at 1000.0"):
            resolve_well_workspace(well, compiled=compiled)
