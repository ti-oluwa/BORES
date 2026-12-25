"""
Writes the golden values of the well resolution from the reference implementation.

Run once, on a tree that still has the reference, with the tests that record:

    python -m pytest -p tests.wells.resolution.data.generate <test ids> -p no:cacheprovider

A source file is merged with what it holds, so a run of some tests refreshes only theirs.
"""

import numpy as np
import pytest

from tests.wells import golden


@pytest.hookimpl(trylast=True)
def pytest_configure(config: pytest.Config) -> None:
    golden.RECORDED = {}


def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:
    recorded = golden.RECORDED or {}
    for source, values in recorded.items():
        path = golden.GOLDEN_DIRECTORY / f"{source}.npz"
        merged: dict[str, np.ndarray] = {}
        if path.exists():
            with np.load(path) as file:
                merged = {key: file[key] for key in file.files}
        tests = {key.rsplit(golden.KEY_SEPARATOR, maxsplit=2)[0] for key in values}
        merged = {
            key: value
            for key, value in merged.items()
            if key.rsplit(golden.KEY_SEPARATOR, maxsplit=2)[0] not in tests
        }
        merged.update(values)
        np.savez_compressed(path, **dict(sorted(merged.items())))
