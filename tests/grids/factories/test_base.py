"""Tests for `bores.grids.factories.base`."""

import numpy as np


class TestFaceDeduplication:
    """Faces are numbered by first listing; a third cell is rejected."""

    def test_face_deduplication_numbers_faces_by_first_listing_and_rejects_a_third_cell(
        self,
    ) -> None:
        import pytest

        from bores.errors import InvalidFaceConnectivityError
        from bores.grids.factories.base import build_csr_face_arrays

        vertices = np.zeros((6, 3))
        _, face_vertices, offsets, cells = build_csr_face_arrays(
            vertices, [[[0, 1, 2], [3, 4, 5]], [[2, 1, 0]], []]
        )
        assert face_vertices.tolist() == [0, 1, 2, 3, 4, 5]  # the owner's winding is kept
        assert offsets.tolist() == [0, 3, 6]
        assert cells.tolist() == [[0, 1], [0, -1]]

        with pytest.raises(
            InvalidFaceConnectivityError, match="owner 0 and neighbour 1; tried to add cell 2"
        ):
            build_csr_face_arrays(vertices, [[[0, 1, 2]], [[2, 1, 0]], [[1, 0, 2]]])
