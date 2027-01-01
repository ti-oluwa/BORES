"""Tests for `bores.wells.factories.get_vertical_placement`."""

import pytest

from bores.errors import ValidationError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.wells.factories import get_vertical_placement


def make_layered_grid():
    return make_cartesian_grid(
        nx=3, ny=2, nz=3, dx=100.0, dy=200.0, dz=[20.0, 30.0, 50.0], origin=(0.0, 0.0, 1000.0)
    )


class TestVerticalPlacement:
    """Where a vertical well stands, from the cells it is completed in."""

    @pytest.mark.parametrize(
        "k,depths,reference",
        [(0, (1000.0, 1020.0), 1010.0), ((1, 2), (1020.0, 1100.0), 1035.0)],
    )
    def test_the_completion_spans_the_layers(
        self, k: object, depths: tuple, reference: float
    ) -> None:
        placement = get_vertical_placement(make_layered_grid(), i=2, j=1, k=k)  # type: ignore[arg-type]
        assert placement["surface_location"] == pytest.approx((250.0, 300.0))
        assert placement["perforation_depths"] == pytest.approx(depths)
        assert placement["reference_depth"] == pytest.approx(reference)

    def test_layers_given_upside_down_are_refused(self) -> None:
        with pytest.raises(ValidationError, match="below"):
            get_vertical_placement(make_layered_grid(), i=0, j=0, k=(2, 0))
