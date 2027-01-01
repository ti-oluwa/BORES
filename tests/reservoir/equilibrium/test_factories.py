"""Tests for `bores.reservoir.equilibrium.factories`."""

import numpy as np

from bores.reservoir.equilibrium.factories import build_equilibrium


class TestOneRegionEquilibrium:
    """An equilibrium of one region from its datum and dissolved gas."""

    def test_one_ratio_holds_at_every_depth(self) -> None:
        equilibrium = build_equilibrium(
            datum_depth=8400.0, datum_pressure=4800.0, solution_gor=1270.0
        )
        assert equilibrium.rsvd_tables is not None
        values = equilibrium.rsvd_tables[1].at_depth(np.array([0.0, 20_000.0]))
        np.testing.assert_array_equal(values, 1270.0)

    def test_a_ratio_by_depth_is_read_as_given(self) -> None:
        equilibrium = build_equilibrium(
            datum_depth=100.0,
            datum_pressure=50.0,
            vaporized_oil_gas_ratio=([0.0, 100.0], [0.0, 1.0]),
        )
        assert equilibrium.rvvd_tables is not None
        assert equilibrium.rvvd_tables[1].at_depth(50.0) == 0.5
        assert equilibrium.regions[1].rvvd_table == 1
        assert equilibrium.regions[1].rsvd_table == 0
