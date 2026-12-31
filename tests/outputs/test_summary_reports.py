"""Tests for the report step numbers of the rows of a summary."""

import datetime
from pathlib import Path

import numpy as np

from bores.outputs.records import RecordFile
from bores.outputs.summary import SummaryWriter, build_layout
from bores.types import UnitSystem

DIMENSIONS = (9, 9, 4)
"""The grid of the files."""

START = datetime.datetime(2015, 1, 1)
"""The date the files start at."""


class TestReportStepsOfTheRows:
    def test_a_row_of_a_report_step_the_last_row_had_gets_no_header_of_its_own(
        self, tmp_path: Path
    ) -> None:
        layout = build_layout(
            keys=["FOPR"], unit_system=UnitSystem.FIELD, dimensions=DIMENSIONS, start_date=START
        )
        path = tmp_path / "CASE.UNSMRY"
        with SummaryWriter(layout=layout, model_unit_system=UnitSystem.FIELD, path=path) as writer:
            for time, report in ((0.0, 1), (1.0, 1), (2.5, 2), (3.0, 2), (6.0, 3)):
                writer.add_step(time=time, values=np.array([1.0]), report=report)
        with RecordFile(path) as file:
            names = [entry.name for entry in file.entries]
            numbers = [int(file.read(e)[0]) for e in file.entries if e.name == "SEQHDR"]
        assert names.count("MINISTEP") == 5
        assert numbers == [1, 2, 3]

    def test_a_step_without_a_report_step_is_one_of_its_own(self, tmp_path: Path) -> None:
        layout = build_layout(
            keys=["FOPR"], unit_system=UnitSystem.FIELD, dimensions=DIMENSIONS, start_date=START
        )
        path = tmp_path / "CASE.UNSMRY"
        with SummaryWriter(layout=layout, model_unit_system=UnitSystem.FIELD, path=path) as writer:
            for time in (1.0, 2.0, 3.0):
                writer.add_step(time=time, values=np.array([1.0]))
        with RecordFile(path) as file:
            numbers = [int(file.read(e)[0]) for e in file.entries if e.name == "SEQHDR"]
        assert numbers == [1, 2, 3]
