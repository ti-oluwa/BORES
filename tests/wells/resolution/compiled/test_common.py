"""Tests for `bores.wells.resolution.compiled.common`."""

import numpy as np
import pytest

from bores.wells.resolution.compiled.common import (
    INJECTOR_BHP,
    INJECTOR_CONTROLLABLE,
    INJECTOR_RATE,
    INJECTOR_RESERVOIR_RATE,
    INJECTOR_THP,
    PRODUCER_BHP,
    PRODUCER_CONTROLLABLE,
    PRODUCER_RATE_MODES,
    PRODUCER_THP,
    is_mode_in,
)


class TestControlModeLookup:
    """`is_mode_in` answers as `np.isin` does for the modes the compiled resolution takes."""

    @pytest.mark.parametrize(
        "table, members",
        [
            (
                INJECTOR_CONTROLLABLE,
                (
                    INJECTOR_RATE,
                    INJECTOR_RESERVOIR_RATE,
                    INJECTOR_BHP,
                    INJECTOR_THP,
                ),
            ),
            (
                PRODUCER_CONTROLLABLE,
                (
                    *PRODUCER_RATE_MODES,
                    PRODUCER_BHP,
                    PRODUCER_THP,
                ),
            ),
        ],
        ids=["injector", "producer"],
    )
    def test_it_is_numpy_isin_for_every_tag_and_for_unset_and_out_of_range_values(
        self, table: np.ndarray, members: tuple[int, ...]
    ) -> None:
        modes = np.arange(-3, 40, dtype=np.int64)
        np.testing.assert_array_equal(is_mode_in(table, modes), np.isin(modes, members))
        assert np.isin(modes, members).any() and not np.isin(modes, members).all()
