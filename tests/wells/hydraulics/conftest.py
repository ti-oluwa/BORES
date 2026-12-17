"""Fixtures for the hydraulics tests."""

import numpy as np
import pytest

from bores.precision import with_precision
from tests.wells.hydraulics.sampling import Sampled


@pytest.fixture(scope="module")
def sampled_cache() -> dict:
    return {}


@pytest.fixture
def sampled(
    request: pytest.FixtureRequest, sampled_cache: dict[tuple[str, str], Sampled]
) -> Sampled:
    name, kind = request.param
    if (name, kind) not in sampled_cache:
        with with_precision(np.float64):
            sampled_cache[name, kind] = Sampled(name, kind)
    return sampled_cache[name, kind]
