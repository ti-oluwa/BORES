"""Fixtures shared by the wells tests."""

from collections.abc import Iterator

import numpy as np
import pytest

from bores.precision import with_precision


@pytest.fixture
def double_precision() -> Iterator[None]:
    """Run the test with float64 as the default precision."""
    with with_precision(np.float64):
        yield
