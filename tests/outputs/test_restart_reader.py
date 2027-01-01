"""Tests for `bores.outputs.restart`: reading one report step back."""

import datetime
import types
from pathlib import Path

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.outputs.restart import RestartPoint, RestartWriter, build_restart_layout, read_restart
from bores.types import UnitSystem
from tests.outputs.factories import make_phases
from tests.outputs.test_restart_records import make_state

STEPS = (0, 1, 2)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    """Three groups of two cells, whose pressure says which step it is."""
    layout = build_restart_layout(
        dimensions=(2, 1, 1),
        active_cells=np.array([0, 1]),
        unit_system=UnitSystem.FIELD,
        start_date=datetime.datetime(2020, 1, 1),
        phases=make_phases(),
        wells=None,
    )
    path = tmp_path / "CASE.UNRST"
    writer = RestartWriter(layout=layout, path=path)
    for step in STEPS:
        state = make_state(history=True)
        state.pressure = np.full(2, 3000.0 + step)
        writer.add_group(sequence=step, time=31.0 * step, time_steps=step, reservoir=state)

    writer.close()
    return path


def read(point: object, **changes: object) -> object:
    arguments = {
        "unit_system": UnitSystem.FIELD,
        "dimensions": (2, 1, 1),
        "active_cells": 2,
        "phases": make_phases(),
    }
    return read_restart(point, **{**arguments, **changes})  # type: ignore[arg-type]


class TestReadRestart:
    def test_last_step_is_read_unless_one_is_named(self, path: Path) -> None:
        assert read(path).point.step == STEPS[-1]
        assert read(str(path)).arrays["PRESSURE"].tolist() == [3002.0, 3002.0]

    def test_named_step_gives_its_own_values_and_date(self, path: Path) -> None:
        step = read(RestartPoint(path, 1))

        assert step.arrays["PRESSURE"].tolist() == [3001.0, 3001.0]
        assert (step.date.month, step.date.day) == (2, 1)
        np.testing.assert_allclose(step.arrays["SWMAX"], [0.4, 0.5], rtol=1e-6)

    def test_missing_step_names_the_steps_of_the_file(self, path: Path) -> None:
        with pytest.raises(ValidationError, match=r"no report step 9.*0, 1, 2"):
            read(RestartPoint(path, 9))

    @pytest.mark.parametrize(
        ("changes", "message"),
        [
            ({"unit_system": UnitSystem.METRIC}, "units"),
            ({"dimensions": (1, 2, 1)}, "grid"),
            ({"active_cells": 3}, "active cells"),
            ({"phases": types.SimpleNamespace(oil=True, water=False, gas=True)}, "phases"),
        ],
    )
    def test_file_of_another_model_is_refused(
        self, path: Path, changes: dict, message: str
    ) -> None:
        with pytest.raises(ValidationError, match=message):
            read(path, **changes)
