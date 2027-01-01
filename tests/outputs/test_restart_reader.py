"""Tests for `bores.outputs.restart`: reading one report step back."""

import datetime
import types
from pathlib import Path

import numpy as np
import pytest

from bores.errors import OutputFormatError, ValidationError
from bores.outputs.records import RecordFile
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


def remove_records(path: Path, name: str) -> None:
    """Takes every record of a name out of a file."""
    with RecordFile(path) as file:
        ends = [int(end) for end in file.entries.ends]
        dropped = {int(position) for position in file.entries.positions(name)}

    data = path.read_bytes()
    path.write_bytes(
        b"".join(
            data[(ends[at - 1] if at else 0) : end]
            for at, end in enumerate(ends)
            if at not in dropped
        )
    )


def make_layout() -> object:
    return build_restart_layout(
        dimensions=(2, 1, 1),
        active_cells=np.array([0, 1]),
        unit_system=UnitSystem.FIELD,
        start_date=datetime.datetime(2020, 1, 1),
        phases=make_phases(),
        wells=None,
    )


class TestDamagedFiles:
    def test_file_cut_inside_its_last_step_gives_the_step_before_and_says_so(
        self, path: Path
    ) -> None:
        path.write_bytes(path.read_bytes()[:-40])

        with pytest.warns(UserWarning, match="cut off"):
            step = read(path)

        assert step.point.step == STEPS[-2]

    def test_step_that_was_cut_off_is_not_found(self, path: Path) -> None:
        path.write_bytes(path.read_bytes()[:-40])

        with pytest.raises(ValidationError, match="no report step 2"):
            read(RestartPoint(path, STEPS[-1]))

    def test_interrupted_write_is_cut_off_when_the_file_is_continued(self, path: Path) -> None:
        path.write_bytes(path.read_bytes()[:-40])
        writer = RestartWriter(layout=make_layout(), path=path, append=True)
        writer.add_group(sequence=2, time=62.0, time_steps=2, reservoir=make_state())
        writer.close()

        assert read(path).point.step == STEPS[-1]

    @pytest.mark.parametrize("keyword", ["INTEHEAD", "PRESSURE", "SWAT"])
    def test_step_without_a_record_it_needs_is_refused(self, path: Path, keyword: str) -> None:
        remove_records(path, keyword)

        with pytest.raises((OutputFormatError, ValidationError), match=keyword):
            read(path)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [("pressure", np.nan, "finite"), ("water_saturation", 2.0, "not saturations")],
    )
    def test_impossible_value_is_refused(
        self, tmp_path: Path, field: str, value: float, message: str
    ) -> None:
        state = make_state()
        setattr(state, field, np.array([value, 0.1]))
        path = tmp_path / "BAD.UNRST"
        writer = RestartWriter(layout=make_layout(), path=path)
        writer.add_group(sequence=0, time=0.0, time_steps=0, reservoir=state)
        writer.close()

        with pytest.raises(OutputFormatError, match=message):
            read(path)

    @pytest.mark.parametrize("content", [b"", b"not a restart file at all" * 10])
    def test_file_that_is_not_a_restart_file_is_refused(
        self, tmp_path: Path, content: bytes
    ) -> None:
        path = tmp_path / "OTHER.UNRST"
        path.write_bytes(content)

        with pytest.raises((OutputFormatError, ValidationError)):
            read(path)

    @pytest.mark.skipif(not Path("/proc/self/fd").exists(), reason="needs /proc")
    def test_refused_reads_leave_no_file_open(self, path: Path) -> None:
        open_before = len(list(Path("/proc/self/fd").iterdir()))
        for _ in range(20):
            with pytest.raises(ValidationError):
                read(path, active_cells=7)

            with pytest.raises(ValidationError):
                read(RestartPoint(path, 9))

            read(path)

        assert len(list(Path("/proc/self/fd").iterdir())) == open_before
