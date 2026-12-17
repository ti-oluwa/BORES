"""Fixtures shared by the wells tests."""

import numpy as np
import pytest

from bores.precision import with_precision


@pytest.fixture
def double_precision():
    """Run the test with float64 as the default precision."""
    with with_precision(np.float64):
        yield
