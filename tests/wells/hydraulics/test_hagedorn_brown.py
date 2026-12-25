"""Tests for `bores.wells.hydraulics.hagedorn_brown`."""

import typing
from collections.abc import Callable, Iterator

import numpy as np
import pytest

from bores.errors import WellConvergenceError
from bores.precision import with_precision
from bores.types import Number
from bores.wells.hydraulics.hagedorn_brown import (
    compute_secondary_correlation_factor,
    hagedorn_brown_wellbore,
)
from bores.wells.runtime.compile import ProducerControlModeTag
from tests.wells import factories as wells
from tests.wells.factories import DeepWell


@pytest.fixture(autouse=True)
def double_precision() -> Iterator[None]:
    with with_precision(np.float64):
        yield


def factor(secondary_group: Number) -> Number:
    return compute_secondary_correlation_factor(secondary_group)


class TestHagedornBrownFactor:
    """The Hagedorn and Brown correction factor."""

    def test_the_secondary_correlation_factor_has_no_steps(self) -> None:
        groups = np.linspace(0.001, 0.2, 20001)
        values = np.array([factor(x) for x in groups])
        assert (np.abs(np.diff(values)) / values[:-1]).max() < 1e-3

    @pytest.mark.parametrize(
        ("group", "published"),
        [
            (0.01, lambda x: 27170.0 * x**3 - 317.52 * x**2 + 0.5472 * x + 0.9999),
            (0.04, lambda x: -533.33 * x**2 + 58.524 * x + 0.1171),
            (0.1, lambda x: 2.5714 * x + 1.5962),
        ],
    )
    def test_the_factor_is_the_published_fit_away_from_the_joins(
        self, group: Number, published: Callable[..., typing.Any]
    ) -> None:
        assert factor(group) == pytest.approx(published(group), rel=1e-12)

    def test_a_thp_controlled_gas_dominated_well_reaches_every_reachable_target(self) -> None:
        well = DeepWell(
            tubing=hagedorn_brown_wellbore(tubing_inner_diameter=0.25),
            surface_sample=wells.SURFACE,
        )
        well.system.perforations.well_indices[:] *= 0.4
        well.system.controls.control_modes[0] = ProducerControlModeTag.THP
        pressures = np.array([4500.0, 4505.0, 4510.0])
        for target in np.linspace(200.0, 2400.0, 441):
            well.system.controls.target_thps[0] = target
            try:
                well.resolve(pressures, wells.NORMAL[1], [0.35, 0.30, 0.40])
            except WellConvergenceError:
                pytest.fail(f"The THP-controlled solve did not converge at a target of {target}.")
            assert float(well.workspace.thps[0]) == pytest.approx(target, rel=1e-4)
