"""Tests for `bores.datastructures`."""

import contextvars

import numpy as np
import pytest

from bores.datastructures import (
    ContextFlag,
    DepthDirection,
    GridDimensions,
    GridOrientation,
    Handedness,
    IndexDirection,
    MapAxes,
)
from bores.types import IntArray, TwoDimensions, UnitSystem


class TestGridDimensions:
    """`GridDimensions` maps between `(i, j, k)` and the flat cell index, `i` varying fastest."""

    @pytest.fixture
    def dimensions(self) -> GridDimensions:
        return GridDimensions(nx=4, ny=3, nz=2)

    def test_n_cells_is_the_product_of_the_extents(self, dimensions: GridDimensions) -> None:
        assert dimensions.n_cells == 24

    @pytest.mark.parametrize(
        ("ijk", "flat"), [((0, 0, 0), 0), ((3, 0, 0), 3), ((0, 1, 0), 4), ((0, 0, 1), 12)]
    )
    def test_flat_index_orders_i_fastest_then_j_then_k(
        self, dimensions: GridDimensions, ijk: tuple[int, int, int], flat: int
    ) -> None:
        assert dimensions.flat_index(*ijk) == flat

    def test_the_last_cell_is_the_last_flat_index(self, dimensions: GridDimensions) -> None:
        assert dimensions.flat_index(3, 2, 1) == dimensions.n_cells - 1

    def test_ijk_index_inverts_flat_index_for_every_cell(self, dimensions: GridDimensions) -> None:
        for flat in range(dimensions.n_cells):
            assert dimensions.flat_index(*dimensions.ijk_index(flat)) == flat

    def test_flat_index_accepts_arrays_and_keeps_their_shape(
        self, dimensions: GridDimensions
    ) -> None:
        i = np.array([[0, 1], [2, 3]])
        flat = dimensions.flat_index(i, 1, 1)
        np.testing.assert_array_equal(flat, i + 4 + 12)
        assert flat.shape == i.shape

    def test_ijk_indices_inverts_flat_index_for_arrays(self, dimensions: GridDimensions) -> None:
        flat: IntArray[TwoDimensions] = np.arange(dimensions.n_cells).reshape(6, 4)
        i, j, k = dimensions.ijk_indices(flat)
        np.testing.assert_array_equal(dimensions.flat_index(i, j, k), flat)
        assert i.shape == j.shape == k.shape == flat.shape

    def test_it_unpacks_like_a_tuple(self, dimensions: GridDimensions) -> None:
        assert tuple(dimensions) == (4, 3, 2)


class TestMapAxes:
    """`MapAxes` holds the map origin and axis points, and the rotation they imply."""

    def test_axes_aligned_with_the_grid_give_the_identity_rotation(self) -> None:
        axes = MapAxes(
            origin=np.array([0.0, 0.0]),
            map_x_axis_point=np.array([1.0, 0.0]),
            map_y_axis_point=np.array([0.0, 1.0]),
        )
        np.testing.assert_allclose(axes.rotation_matrix, np.eye(2))

    def test_axes_turned_by_ninety_degrees_rotate_the_grid(self) -> None:
        axes = MapAxes(
            origin=np.array([10.0, 20.0]),
            map_x_axis_point=np.array([10.0, 21.0]),
            map_y_axis_point=np.array([9.0, 20.0]),
        )
        np.testing.assert_allclose(axes.rotation_matrix, [[0.0, -1.0], [1.0, 0.0]], atol=1e-12)

    def test_the_rotation_ignores_how_far_the_axis_points_are(self) -> None:
        near = MapAxes(
            origin=np.array([0.0, 0.0]),
            map_x_axis_point=np.array([1.0, 1.0]),
            map_y_axis_point=np.array([-1.0, 1.0]),
        )
        far = MapAxes(
            origin=np.array([0.0, 0.0]),
            map_x_axis_point=np.array([50.0, 50.0]),
            map_y_axis_point=np.array([-30.0, 30.0]),
        )
        np.testing.assert_allclose(near.rotation_matrix, far.rotation_matrix)

    def test_a_zero_length_axis_warns_and_skips_the_rotation(self) -> None:
        with pytest.warns(UserWarning, match="degenerate"):
            axes = MapAxes(
                origin=np.array([5.0, 5.0]),
                map_x_axis_point=np.array([5.0, 5.0]),
                map_y_axis_point=np.array([5.0, 6.0]),
            )
        np.testing.assert_allclose(axes.rotation_matrix, np.eye(2))

    def test_convert_scales_every_coordinate_by_the_length_factor(self) -> None:
        axes = MapAxes(
            origin=np.array([100.0, 200.0]),
            map_x_axis_point=np.array([101.0, 200.0]),
            map_y_axis_point=np.array([100.0, 201.0]),
            unit_system=UnitSystem.FIELD,
        )
        metric = axes.convert(UnitSystem.METRIC)
        assert metric.unit_system is UnitSystem.METRIC
        np.testing.assert_allclose(metric.origin, [30.48, 60.96])
        np.testing.assert_allclose(metric.map_x_axis_point, [30.7848, 60.96])

    def test_convert_to_the_same_system_returns_the_same_object(self) -> None:
        axes = MapAxes(
            origin=np.array([0.0, 0.0]),
            map_x_axis_point=np.array([1.0, 0.0]),
            map_y_axis_point=np.array([0.0, 1.0]),
        )
        assert axes.convert(UnitSystem.FIELD) is axes


class TestDirectionEnums:
    """The orientation enums read their value case-insensitively and print as the value."""

    @pytest.mark.parametrize(
        ("enum_type", "text", "member"),
        [
            (IndexDirection, "INCREASING", IndexDirection.INCREASING),
            (IndexDirection, "Decreasing", IndexDirection.DECREASING),
            (DepthDirection, "Down", DepthDirection.DOWN),
            (DepthDirection, "UP", DepthDirection.UP),
            (Handedness, "Right", Handedness.RIGHT),
            (Handedness, "LEFT", Handedness.LEFT),
        ],
    )
    def test_lookup_ignores_case(
        self,
        enum_type: type[IndexDirection] | type[DepthDirection] | type[Handedness],
        text: str,
        member: IndexDirection | DepthDirection | Handedness,
    ) -> None:
        assert enum_type(text) is member

    @pytest.mark.parametrize("enum_type", [IndexDirection, DepthDirection, Handedness])
    def test_an_unknown_value_is_rejected(
        self, enum_type: type[IndexDirection] | type[DepthDirection] | type[Handedness]
    ) -> None:
        with pytest.raises(ValueError):
            enum_type("sideways")

    def test_str_is_the_value(self) -> None:
        assert str(IndexDirection.DECREASING) == "decreasing"
        assert str(DepthDirection.UP) == "up"
        assert str(Handedness.LEFT) == "left"


class TestGridOrientation:
    """`GridOrientation` records a `GDORIENT` declaration and what differs from the default."""

    def test_the_default_orientation_is_flagged_as_default(self) -> None:
        orientation = GridOrientation()
        assert orientation.is_default
        assert orientation.non_default_items == {}

    def test_only_the_changed_items_are_reported(self) -> None:
        orientation = GridOrientation(
            k_direction=IndexDirection.DECREASING, depth_direction=DepthDirection.UP
        )
        assert not orientation.is_default
        assert orientation.non_default_items == {
            "k_direction": "decreasing",
            "depth_direction": "up",
        }

    def test_setting_an_item_back_to_its_default_is_still_default(self) -> None:
        assert GridOrientation(handedness=Handedness.RIGHT).is_default

    def test_is_immutable(self) -> None:
        with pytest.raises(AttributeError):
            GridOrientation().handedness = Handedness.LEFT  # type: ignore[misc]


class TestContextFlag:
    """A `ContextFlag` holds a value that each context sets and resets on its own."""

    def test_starts_at_its_initial_value(self) -> None:
        assert ContextFlag("test.flag.initial", initial=False).get() is False

    def test_set_and_reset(self) -> None:
        flag = ContextFlag("test.flag.reset", initial=1)
        flag.set(2)
        assert flag.get() == 2
        flag.reset()
        assert flag.get() == 1

    def test_reset_without_a_set_does_nothing(self) -> None:
        flag = ContextFlag("test.flag.noop", initial="a")
        flag.reset()
        assert flag.get() == "a"

    def test_a_value_set_in_a_copied_context_does_not_leak_out(self) -> None:
        flag = ContextFlag("test.flag.isolated", initial=0)
        contextvars.copy_context().run(flag.set, 5)
        assert flag.get() == 0
