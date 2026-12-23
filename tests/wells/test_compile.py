"""Tests for `bores.wells.compile`."""

import types

import attrs
import numpy as np
import pytest

from bores.wells.base import CompletionStatus, WellType
from bores.wells.compile import CompiledWellControls, CompiledWellSystem


def build_compiled_controls() -> CompiledWellControls:
    from bores.types import FluidPhase
    from bores.wells.compile import compile_well_controls
    from bores.wells.controls import (
        InjectorControl,
        InjectorControlMode,
        ProducerControl,
        ProducerControlMode,
    )

    wells = {
        name: types.SimpleNamespace(well_type=well_type)
        for name, well_type in (
            ("P1", WellType.PRODUCER),
            ("I1", WellType.INJECTOR),
            ("P2", WellType.PRODUCER),
        )
    }
    controls = {
        "P1": ProducerControl(
            mode=ProducerControlMode.BHP,
            target_bhp=1000.0,
            vfp_table=3,
            artificial_lift_quantity=250.0,
        ),
        "I1": InjectorControl(
            injected_phase=FluidPhase.WATER,
            mode=InjectorControlMode.BHP,
            target_bhp=4000.0,
            vfp_table=4,
        ),
    }
    return compile_well_controls(names=["P1", "I1", "P2"], controls=controls, wells=wells)


class TestVfpControls:
    """Compiled controls carry VFP table numbers and ALQ."""

    def test_compiled_controls_carry_vfp_table_numbers_and_alq(self) -> None:
        from bores.wells.compile import UNSET_INT

        compiled = build_compiled_controls()
        assert compiled.vfp_table_numbers.tolist() == [3, 4, UNSET_INT]
        assert np.allclose(compiled.artificial_lift_quantities, [250.0, 0.0, 0.0])
        assert compiled.get_vfp_table_number(well_row=0) == 3
        assert compiled.get_vfp_table_number(well_row=2) is None
        compiled.set_vfp_table_number(well_row=np.array([0, 2]), value=np.array([7, 8]))
        compiled.set_artificial_lift_quantity(well_row=0, value=400.0)
        assert compiled.get_vfp_table_number(well_row=np.array([0, 2])).tolist() == [7, 8]
        assert compiled.get_artificial_lift_quantity(well_row=0) == pytest.approx(400.0)


class TestLateralCompilation:
    """A lateral's connections and junction are compiled with the branch they belong to."""

    @staticmethod
    def compile_well(*, junction: float = 255.0) -> CompiledWellSystem:
        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.types import Orientation
        from bores.wells.compile import compile_well_system
        from bores.wells.factories import (
            make_perforation,
            make_producer,
            make_well_controls,
            make_wells,
        )
        from bores.wells.trajectory import TrajectoryStation, WellLateral, WellTrajectory

        def path(*points: tuple[float, float, float, float]) -> WellTrajectory:
            return WellTrajectory(
                stations=[
                    TrajectoryStation(measured_depth=md, x=x, y=y, z=z) for md, x, y, z in points
                ]
            )

        grid = make_cartesian_grid(nx=5, ny=5, nz=1, dx=100.0, dy=100.0, dz=20.0)
        well, control = make_producer(
            "Y1",
            surface_location=(50.0, 50.0),
            trajectory=path(
                (0.0, 50.0, 50.0, 0.0), (10.0, 50.0, 50.0, 10.0), (460.0, 500.0, 50.0, 10.0)
            ),
            perforations=[make_perforation(top_md=60.0, bottom_md=250.0)],
            target_bhp=1000.0,
            reference_depth=10.0,
        )
        lateral = WellLateral(
            branch=2,
            parent_branch=1,
            junction_measured_depth=junction,
            trajectory=path((junction, 295.0, 50.0, 10.0), (455.0, 295.0, 250.0, 10.0)),
        )
        well = attrs.evolve(
            well,
            perforations=(
                *well.perforations,
                make_perforation(top_md=300.0, bottom_md=440.0, branch=2),
            ),
            laterals=(lateral,),
        )
        return compile_well_system(
            make_wells(well),
            make_well_controls(Y1=control),
            grid,
            permeabilities={orientation: np.full(25, 100.0) for orientation in Orientation},
        )

    def test_a_lateral_that_leaves_above_the_reference_depth_is_refused(self) -> None:
        from bores.errors import NotSupportedError

        # The reference depth is at measured depth 10, and this lateral leaves the main bore at 5.
        with pytest.raises(NotSupportedError, match="above the well's reference depth"):
            self.compile_well(junction=5.0)

    def test_each_connection_keeps_the_branch_of_its_perforation(self) -> None:
        compiled = self.compile_well()
        branches = compiled.perforations.branch_indices
        cells = compiled.perforations.cell_indices
        assert set(branches.tolist()) == {1, 2}
        # The main bore runs along the first row of cells and the lateral up the third column.
        assert {int(cell) // 5 for cell in cells[branches == 1]} == {0}
        assert {int(cell) % 5 for cell in cells[branches == 2]} == {2}
        assert len({int(cell) // 5 for cell in cells[branches == 2]}) > 1

    def test_a_connection_on_a_lateral_has_a_measured_depth_along_that_lateral(self) -> None:
        compiled = self.compile_well().perforations
        lateral_depths = compiled.representative_measured_depths[compiled.branch_indices == 2]
        assert lateral_depths.min() >= 300.0 and lateral_depths.max() <= 440.0

    def test_the_junction_is_stored_with_its_measured_and_true_vertical_depth(self) -> None:
        compiled = self.compile_well()
        assert compiled.branch_offsets.tolist() == [0, 1]
        assert compiled.branch_numbers.tolist() == [2]
        assert compiled.branch_parents.tolist() == [1]
        assert compiled.junction_measured_depths.tolist() == [255.0]
        assert compiled.junction_depths.tolist() == [10.0]


class TestLateralWorkspace:
    """A well's workspace carries the tree of its branches, for the flowing connections."""

    def test_the_workspace_has_the_laterals_and_each_connections_branch(self) -> None:
        from bores.wells.hydraulics.base import compile_connection_fluids
        from bores.wells.resolution.engine import build_well_perforation_workspace
        from tests.wells.hydraulics.test_hydrostatic import hydrostatic_samples

        compiled = TestLateralCompilation.compile_well()
        rows = compiled.get_flowing_connection_rows(well_row=0)
        workspace = build_well_perforation_workspace(
            compiled_system=compiled,
            well_row=0,
            active_open=rows,
            connection_fluids=compile_connection_fluids(
                connection_samples=[hydrostatic_samples()[1]] * len(rows), dtype=np.float64
            ),
        )
        assert workspace.branches.branch_numbers.tolist() == [2]
        assert workspace.branches.branch_parents.tolist() == [1]
        assert workspace.branches.junction_measured_depths.tolist() == [255.0]
        assert (
            workspace.branches.branch_indices.tolist()
            == compiled.perforations.branch_indices[rows].tolist()
        )
        assert set(workspace.branches.branch_indices.tolist()) == {1, 2}

    def test_a_well_with_no_laterals_has_an_empty_tree(self) -> None:
        from bores.wells.hydraulics.base import compile_connection_fluids
        from bores.wells.workspace import build_perforation_workspace
        from tests.wells.hydraulics.test_hydrostatic import hydrostatic_samples

        workspace = build_perforation_workspace(
            well_indices=np.ones(2),
            representative_depths=np.array([100.0, 200.0]),
            representative_measured_depths=np.array([100.0, 200.0]),
            inclinations_from_vertical=np.zeros(2),
            connection_fluids=compile_connection_fluids(
                connection_samples=hydrostatic_samples()[:2], dtype=np.float64
            ),
            reference_measured_depth=100.0,
        )
        assert workspace.branches.branch_numbers.shape == (0,)


def build_grouped_system() -> CompiledWellSystem:
    """A two-well compiled system with limits and a group control."""
    from bores.grids.factories.cartesian import make_cartesian_grid
    from bores.types import FluidPhase, Orientation
    from bores.wells.compile import compile_well_system
    from bores.wells.controls import BHPLimit, EconomicLimit, EconomicQuantity
    from bores.wells.factories import (
        make_group_control,
        make_injector,
        make_producer,
        make_well_controls,
        make_wells,
    )
    from bores.wells.groups import GroupControls, WellGroup, WellGroups

    grid = make_cartesian_grid(nx=2, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
    producer, producer_control = make_producer(
        "P1",
        surface_location=(25.0, 25.0),
        perforation_depths=(0.0, 150.0),
        target_rate=500.0,
        limits=[
            BHPLimit(min_value=500.0),
            EconomicLimit(quantity=EconomicQuantity.WATER_CUT, max_value=0.9),
        ],
        group="G1",
    )
    injector, injector_control = make_injector(
        "I1",
        injected_phase=FluidPhase.WATER,
        surface_location=(75.0, 25.0),
        perforation_depths=(0.0, 150.0),
        target_rate=800.0,
        group="G1",
    )
    wells = make_wells(producer, injector)
    group_controls = GroupControls(
        controls={
            "G1": attrs.evolve(
                make_group_control(target_rate=1000.0),
                limits=(EconomicLimit(quantity=EconomicQuantity.OIL_RATE, min_value=50.0),),
            )
        },
        unit_system=wells.unit_system,
    )
    return compile_well_system(
        wells,
        make_well_controls(P1=producer_control, I1=injector_control),
        grid,
        permeabilities={orientation: np.full(6, 100.0) for orientation in Orientation},
        group_controls=group_controls,
        groups=WellGroups({"G1": WellGroup(name="G1", parent="FIELD")}),
    )


def arrays_of(value: object, path: str = "wells") -> dict[str, np.ndarray]:
    """Every array under a compiled system by its path."""
    if isinstance(value, np.ndarray):
        return {path: value}
    found: dict[str, np.ndarray] = {}
    if isinstance(value, tuple) and hasattr(value, "_fields"):
        for name in value._fields:
            found.update(arrays_of(getattr(value, name), f"{path}.{name}"))
    return found


class TestCopyMutable:
    def test_the_arrays_a_run_writes_are_copies_and_the_geometry_is_shared(self) -> None:
        system = build_grouped_system()
        copy = system.copy_mutable()
        mine, theirs = arrays_of(system), arrays_of(copy)
        shared = {key for key in mine if np.shares_memory(mine[key], theirs[key])}
        written = {
            "wells.schedule_statuses",
            "wells.open_statuses",
            "wells.d_factors",
            "wells.crossflow_flags",
            "wells.perforations.well_indices",
            "wells.perforations.wellbore_radii",
            "wells.perforations.skins",
            "wells.perforations.completion_statuses",
            "wells.perforations.schedule_statuses",
            "wells.controls.control_modes",
            "wells.controls.target_rates",
            "wells.controls.target_bhps",
            "wells.controls.target_thps",
            "wells.controls.efficiency_factors",
            "wells.controls.guide_rates",
            "wells.controls.observed_rates",
            "wells.controls.surface_rate_weights",
            "wells.controls.limits.min_values",
            "wells.controls.limits.max_values",
            "wells.controls.limits.end_run_flags",
            "wells.group_controls.target_rates",
            "wells.group_controls.control_modes",
            "wells.group_controls.limits.min_values",
        }
        assert written <= set(mine)
        assert shared & written == set()
        assert {
            "wells.perforations.cell_indices",
            "wells.perforations.well_offsets",
            "wells.reference_depths",
            "wells.group_controls.member_well_indices",
        } <= shared

    def test_writing_the_copy_leaves_the_original_as_it_was(self) -> None:
        system = build_grouped_system()
        before = {key: value.copy() for key, value in arrays_of(system).items()}
        copy = system.copy_mutable()
        copy.controls.set_target_rate(well_row=0, value=1.0)
        copy.set_open_status(well_row=0, status=CompletionStatus.SHUT)
        copy.perforations.multiply_well_index(row=np.array([0, 1]), factor=0.5)
        copy.group_controls.target_rates[0] *= 0.5
        copy.controls.limits.min_values[0] = -1.0
        after = arrays_of(system)
        assert [
            key for key in before if not np.array_equal(before[key], after[key], equal_nan=True)
        ] == []

    def test_a_system_without_group_controls_copies(self) -> None:
        system = build_grouped_system()._replace(group_controls=None)
        assert system.copy_mutable().group_controls is None
