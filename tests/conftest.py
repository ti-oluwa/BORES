"""Root configuration: the `src` path, directory-based markers, and the opt-in `slow` and `network` markers."""

import os
import pathlib
import sys

import pytest

TESTS_DIR = pathlib.Path(__file__).parent
sys.path.insert(0, str(TESTS_DIR.parent / "src"))

PACKAGE_MARKERS = frozenset({
    "grids",
    "reservoir",
    "blackoil",
    "wells",
    "deck",
    "simulation",
    "schedule",
    "timestep",
    "serde",
    "correlations",
    "solvers",
    "outputs",
    "numerics",
    "integration",
})
"""
Test directory names that carry a marker of the same name. Most mirror a `bores` package and
mark every test collected beneath them. `integration` collects the tests that span packages.
"""

CORE_MARKER = "core"
"""Marks the tests directly under `tests/`, which mirror `bores`' own top-level modules."""


@pytest.fixture(params=["pandas", "polars"])
def backend(request: pytest.FixtureRequest) -> str:
    """Each data frame library in turn, skipping a library that is not installed."""
    pytest.importorskip(request.param)
    return request.param


def pytest_addoption(parser: pytest.Parser) -> None:
    """Registers `--run-slow`, which runs the tests marked `slow`."""
    parser.addoption(
        "--run-slow",
        action="store_true",
        default=False,
        help="Also run tests marked 'slow' (several seconds each, or minutes for a whole module).",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """
    Marks each test with its package and as `unit` unless it is an `integration` test, and
    skips `slow` tests unless `--run-slow` was passed.
    """
    skip_slow = pytest.mark.skip(reason="use --run-slow to run slow tests")
    skip_network = pytest.mark.skip(
        reason="set BORES_NETWORK_DIRECTORIES to run tests on network file systems"
    )
    has_network = bool(os.environ.get("BORES_NETWORK_DIRECTORIES"))
    run_slow = config.getoption("--run-slow")
    for item in items:
        parts = item.path.relative_to(TESTS_DIR).parent.parts
        if not parts:
            item.add_marker(getattr(pytest.mark, CORE_MARKER))
        for part in parts:
            if part in PACKAGE_MARKERS:
                item.add_marker(getattr(pytest.mark, part))
        if item.get_closest_marker("integration") is None:
            item.add_marker(pytest.mark.unit)
        if not run_slow and item.get_closest_marker("slow") is not None:
            item.add_marker(skip_slow)
        if not has_network and item.get_closest_marker("network") is not None:
            item.add_marker(skip_network)
