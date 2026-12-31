"""Tests for `bores.outputs.evaluation`: the values of a row are the values of each vector's call."""

from pathlib import Path

import numpy as np
import pytest

from bores.outputs.run import OutputPlan
from bores.outputs.summary import SummaryFile
from bores.schedule.base import Schedule
from bores.schedule.summary import Summary, build_summary_items
from bores.simulation.run import run
from bores.wells import summary as well_summary
from bores.wells.summary import WellVector
from tests.simulation.factories import build_case

pytestmark = pytest.mark.integration

REPORT_TIMES = [4.0, 8.0]
"""The days the case records its summary at."""


def well_vectors() -> list[Summary]:
    """Every well vector of the library for each of the case's wells, producer and injector."""
    members = dict.fromkeys(getattr(well_summary, name) for name in well_summary.__all__)
    classes = [
        member
        for member in members
        if isinstance(member, type) and issubclass(member, WellVector) and member.mnemonic
    ]
    return [cls(well_name=well) for well in ("PROD", "INJ") for cls in classes]


class TestWellVectorsOfARow:
    @pytest.fixture(scope="class")
    def recorded(self, tmp_path_factory: pytest.TempPathFactory):
        directory: Path = tmp_path_factory.mktemp("evaluation")
        case = build_case(days=8.0)
        quantities = well_vectors()
        items = build_summary_items(quantities, report_times=REPORT_TIMES)
        case = case.update(schedule=Schedule(items=(*case.schedule.items, *items)))
        list(run(case, outputs=OutputPlan(directory=directory)))
        file = SummaryFile(directory / "CASE.UNSMRY")
        return quantities, case, file.to_report(unit_system=case.model.unit_system)

    def test_every_well_vector_holds_what_its_own_call_recorded(self, recorded) -> None:
        quantities, case, report = recorded
        for quantity in quantities:
            file_times, file_values = report.series(quantity.key)
            recorded_times, recorded_values = case.summary.series(quantity.key)
            assert len(recorded_times) == len(REPORT_TIMES)
            for time, value in zip(recorded_times, recorded_values, strict=True):
                row = int(np.argmin(np.abs(file_times - time)))
                expected = 0.0 if np.isnan(value) else value  # A file holds 0 for NaN
                assert file_values[row] == pytest.approx(expected, rel=1e-6, abs=1e-9), (
                    quantity.key
                )

    def test_a_producer_vector_of_an_injector_reads_zero(self, recorded) -> None:
        _, _, report = recorded
        assert not np.any(report.series("WOPR:INJ")[1])
        assert np.any(report.series("WOPR:PROD")[1])
