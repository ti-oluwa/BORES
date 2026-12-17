"""Root configuration: the `src` path, directory-based markers, and the opt-in `slow` marker."""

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
})
"""Test directory names that mirror a `bores` package. Each marks every test collected beneath it."""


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
    run_slow = config.getoption("--run-slow")
    for item in items:
        for part in item.path.relative_to(TESTS_DIR).parent.parts:
            if part in PACKAGE_MARKERS:
                item.add_marker(getattr(pytest.mark, part))
        if item.get_closest_marker("integration") is None:
            item.add_marker(pytest.mark.unit)
        if not run_slow and item.get_closest_marker("slow") is not None:
            item.add_marker(skip_slow)
