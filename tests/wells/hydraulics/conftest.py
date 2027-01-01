"""Fixtures for the hydraulics tests."""

import pytest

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
        sampled_cache[name, kind] = Sampled(name, kind)
    return sampled_cache[name, kind]
