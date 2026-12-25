"""
Golden values of the well resolution: the arrays a resolution wrote, held on disk in
`tests/wells/resolution/data/<source>.npz`, and the loader that gives them back to a test.

A value is stored under the test that asked for it and the order of the request within that test:
`<Class>::<test>[<id>]|<number>|<field>`. The file is named by `source`, not by the test module,
so a test can move between modules and keep its values.
"""

import os
import typing
from pathlib import Path

import numpy as np

from bores.types import FloatArray

GOLDEN_DIRECTORY = Path(__file__).parent / "resolution" / "data"
"""Where the golden files are."""

KEY_SEPARATOR = "|"
"""Separates the test, the request number and the field in a key."""

RECORDED: dict[str, dict[str, FloatArray]] | None = None
"""
The values recorded in this session by source, set only by the generator
(`tests/wells/resolution/data/generate.py`). `None` while tests run.
"""

_requests: dict[str, int] = {}
_loaded: dict[str, dict[str, FloatArray]] = {}


def get_current_test() -> str:
    """:returns: The running test as `<Class>::<test>[<id>]`, without its module path."""
    current = os.environ["PYTEST_CURRENT_TEST"].rsplit(" (", maxsplit=1)[0]
    return current.split("::", maxsplit=1)[1]


def _next_number(*, test: str, source: str) -> int:
    key = f"{source}{KEY_SEPARATOR}{test}"
    number = _requests.get(key, 0)
    _requests[key] = number + 1
    return number


def record_golden(*, source: str, fields: typing.Mapping[str, typing.Any]) -> None:
    """
    Records what the reference resolution wrote, for the generator. A test calls it where it
    compares the compiled pass with the reference, in the order of the comparisons.

    :param source: The golden file the values belong to.
    :param fields: The arrays by name.
    :raises RuntimeError: If the generator did not start the session.
    """
    if RECORDED is None:
        raise RuntimeError(
            "Golden values are written only by tests/wells/resolution/data/generate.py"
        )
    test = get_current_test()
    number = _next_number(test=test, source=source)
    values = RECORDED.setdefault(source, {})
    for name, array in fields.items():
        values[f"{test}{KEY_SEPARATOR}{number}{KEY_SEPARATOR}{name}"] = np.array(
            array, dtype=np.float64, copy=True
        )


def load_golden(*, source: str) -> dict[str, FloatArray]:
    """
    The values the running test recorded next, in the order it asks for them.

    :param source: The golden file the values belong to.
    :returns: The arrays by name, in double precision.
    :raises KeyError: If the file holds nothing for this request, naming the test and the number.
    """
    if source not in _loaded:
        with np.load(GOLDEN_DIRECTORY / f"{source}.npz") as file:
            _loaded[source] = {key: file[key] for key in file.files}
    test = get_current_test()
    number = _next_number(test=test, source=source)
    prefix = f"{test}{KEY_SEPARATOR}{number}{KEY_SEPARATOR}"
    fields = {
        key[len(prefix) :]: value
        for key, value in _loaded[source].items()
        if key.startswith(prefix)
    }
    if not fields:
        raise KeyError(f"No golden value in '{source}.npz' for request {number} of '{test}'")
    return fields
