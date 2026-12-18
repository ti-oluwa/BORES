"""Tests for `bores.wells.compile`."""

import types

import attrs
import numpy as np
import pytest

from bores.wells.base import WellType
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
