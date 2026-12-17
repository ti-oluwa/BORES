"""Tests for `bores.wells.workspace`."""

import numpy as np


class TestPerWellVectors:
    """Per-well vectors and cumulative volumes."""

    def test_cumulative_well_volumes_are_double_precision(self) -> None:
        from bores.wells.workspace import build_wells_workspace

        workspace = build_wells_workspace(n_wells=1, n_connections=1)
        assert workspace.cumulative_gas_volumes.dtype == np.float64
