"""Tests for `bores.outputs.summary`: a report written to files and read back."""

import datetime
import logging
from pathlib import Path

import numpy as np
import pytest

from bores.constants import Constants, ConstantsContext
from bores.errors import ValidationError
from bores.outputs.keywords import parse_key
from bores.outputs.naming import CaseFiles, OutputFile, SeparateFile
from bores.outputs.records import RecordFile, write_records
from bores.outputs.summary import (
    SummaryFile,
    SummaryWriter,
    build_layout,
    collect_columns,
    layout_records,
    write_column_records,
    write_summary_files,
)
from bores.schedule.summary import SummaryReport
from bores.types import Integer, UnitSystem

DIMENSIONS = (9, 9, 4)
"""The grid of the reports below."""

START = datetime.datetime(2015, 1, 1)
"""The start date of the reports below."""


def make_report(*, times: list[float] | None = None) -> SummaryReport:
    """Records a `FIELD` report: oil in barrels per day, gas in standard cubic feet per day, pressures, a cell and a region."""
    report = SummaryReport()
    for step, time in enumerate(times or [1.0, 4.0, 13.0, 40.0]):
        report.record_all(
            keys=[
                "FOPR",
                "FGPR",
                "FWCT",
                "WBHP:PROD",
                "WOPT:PROD",
                "BPR:7,7,4",
                "ROIP:2",
                "BRS:1,1,1",
            ],
            values=[
                1000.0 + step,
                2000.0 + step,
                0.25,
                np.nan if step == 1 else 3000.0 - 10.0 * step,
                5.0 * (step + 1),
                2500.0 - step,
                1.0e6,
                400.0,
            ],
            time=time,
            date=START + datetime.timedelta(days=time),
        )
    return report


def write(*, directory: Path, report: SummaryReport, **options: object) -> Path:
    """Writes a report as the case `CASE` and gives the path of its SMSPEC."""
    options.setdefault("unit_system", UnitSystem.FIELD)
    written = write_summary_files(
        report=report,
        directory=directory,
        name="CASE",
        dimensions=DIMENSIONS,
        start_date=START,
        **options,  # type: ignore[arg-type]
    )
    return written[0]


class TestFileContent:
    """The values in the files are in the units of the files, and the vectors are named as files name them."""

    def test_a_field_report_is_written_in_stock_tank_barrels_and_thousands_of_scf(
        self, tmp_path: Path
    ) -> None:
        write(directory=tmp_path, report=make_report())
        with SummaryFile(tmp_path / "CASE") as summary:
            times, oil = summary.read("FOPR")
            _, gas = summary.read("FGPR")
            _, pressure = summary.read("WBHP:PROD")
            _, cut = summary.read("FWCT")
            assert summary.units["FOPR"] == "STB/DAY"
            assert summary.units["FGPR"] == "MSCF/DAY"
        assert times.tolist() == [1.0, 4.0, 13.0, 40.0]
        assert oil == pytest.approx([1000.0, 1001.0, 1002.0, 1003.0], rel=1e-5)
        assert gas == pytest.approx([2.0, 2.001, 2.002, 2.003], rel=1e-6)
        assert pressure[1] == 0.0
        assert cut.tolist() == [0.25] * 4

    def test_the_specification_names_wells_cells_and_regions_as_files_do(
        self, tmp_path: Path
    ) -> None:
        path = write(directory=tmp_path, report=make_report())
        with RecordFile(path) as spec:
            keywords = spec["KEYWORDS"].read()
            names = spec["WGNAMES"].read()
            numbers = spec["NUMS"].read()
            assert spec["INTEHEAD"].read().tolist() == [2, 100]
            assert spec["DIMENS"].read().tolist() == [10, 9, 9, 4, 0, 0]
            assert spec["STARTDAT"].read().tolist() == [1, 1, 2015, 0, 0, 0]
        assert keywords[:3] == ["TIME", "YEARS", "FOPR"]
        assert names[2] == ":+:+:+:+"
        assert names[keywords.index("WBHP")] == "PROD"
        # Cell 7,7,4 of a 9x9x4 grid is 304, region 2 is 2
        assert numbers[keywords.index("BPR")] == 304
        assert numbers[keywords.index("ROIP")] == 2

    def test_a_well_name_over_eight_characters_is_cut_in_the_specification_only(
        self, tmp_path: Path
    ) -> None:
        report = SummaryReport()
        for key in ("WBHP:PRODUCER-WELL-1", "WBHP:INJECTOR_2"):
            report.record(key=key, time=1.0, value=3000.0)
        path = write(directory=tmp_path, report=report, column_summary=True)
        with RecordFile(path) as spec:
            assert spec["WGNAMES"].entry.element_size == 8
            assert spec["WGNAMES"].read()[2:] == ["PRODUCER", "INJECTOR"]
        with SummaryFile(tmp_path / "CASE.ESMRY") as summary:
            assert summary.keys == ("WBHP:PRODUCER-WELL-1", "WBHP:INJECTOR_2")

    def test_a_column_summary_written_a_vector_at_a_time_is_the_same_file(
        self, tmp_path: Path
    ) -> None:
        report = SummaryReport()
        for time in (1.0, 2.0, 3.0):
            report.record_all(
                keys=["FOPR", "FWPR", "FPR"], values=[time, 2.0 * time, 3.0 * time], time=time
            )
        path = write(directory=tmp_path, report=report, column_summary=True)
        with SummaryFile(path) as summary:
            layout = summary.layout
        table = collect_columns(report=report, keys=list(layout.keys[2:]))

        written = []
        for batch_bytes in (1, 1024):
            target = tmp_path / f"BATCH{batch_bytes}.ESMRY"
            write_column_records(
                layout=layout,
                times=table.times,
                read_columns=lambda start, stop: table.values[:, start:stop].copy(),
                path=target,
                batch_bytes=batch_bytes,
            )
            written.append(target.read_bytes())
        assert written[0] == written[1]

    def test_a_vector_with_no_known_unit_is_left_out_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        report = SummaryReport()
        report.record_all(keys=["FOPR", "FXXX"], values=[1.0, 2.0], time=1.0)
        with caplog.at_level(logging.WARNING):
            path = write(directory=tmp_path, report=report)
        with SummaryFile(path) as summary:
            assert summary.keys == ("FOPR",)
        assert "FXXX" in caplog.text

    def test_files_that_are_there_are_not_replaced_unless_asked(self, tmp_path: Path) -> None:
        report = make_report()
        write(directory=tmp_path, report=report)
        with pytest.raises(FileExistsError):
            write(directory=tmp_path, report=report)
        write(directory=tmp_path, report=report, overwrite=True)

    def test_a_key_that_is_not_in_the_report_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="no vector"):
            write(directory=tmp_path, report=make_report(), keys=["FOPR", "WOPR:NOPE"])


class TestAquiferVectors:
    """The numerical aquifer vectors are written, in the units a file gives them."""

    @pytest.mark.parametrize(
        ("unit_system", "units", "factors"),
        [
            (
                UnitSystem.FIELD,
                ("STB", "STB/DAY", "PSIA"),
                (1 / 5.614583333333333, 1 / 5.614583333333333, 1.0),
            ),
            (UnitSystem.METRIC, ("SM3", "SM3/DAY", "BARSA"), (1.0, 1.0, 1.0)),
        ],
    )
    def test_the_influx_its_rate_and_the_pressure_are_in_the_units_of_the_file(
        self,
        tmp_path: Path,
        unit_system: UnitSystem,
        units: tuple[str, str, str],
        factors: tuple[float, float, float],
    ) -> None:
        report = SummaryReport()
        report.record_all(
            keys=["ANQT:1", "ANQR:1", "ANQP:1"],
            values=[1000.0, 50.0, 3000.0],
            time=1.0,
            date=START + datetime.timedelta(days=1.0),
        )
        write(directory=tmp_path, report=report, unit_system=unit_system)
        with SummaryFile(tmp_path / "CASE") as summary:
            assert [summary.units[key] for key in ("ANQT:1", "ANQR:1", "ANQP:1")] == list(units)
            read = [summary.read(key)[1][0] for key in ("ANQT:1", "ANQR:1", "ANQP:1")]
        assert read == pytest.approx(
            [1000.0 * factors[0], 50.0 * factors[1], 3000.0 * factors[2]], rel=1e-6
        )


class TestRoundTrip:
    """A report written and read back is the same to the precision of a 32-bit float."""

    @pytest.mark.parametrize("formatted", [False, True])
    @pytest.mark.parametrize("column_summary", [False, True])
    def test_the_report_comes_back_equal_to_float_precision(
        self, tmp_path: Path, formatted: bool, column_summary: bool
    ) -> None:
        report = make_report()
        write(
            directory=tmp_path, report=report, formatted=formatted, column_summary=column_summary
        )
        name = "CASE.ESMRY" if column_summary else "CASE"
        with SummaryFile(tmp_path / name) as summary:
            back = summary.to_report(unit_system=UnitSystem.FIELD)
        assert set(back.key_names) == set(report.key_names)
        for key in report.key_names:
            times, values = report.series(key)
            back_times, back_values = back.series(key)
            assert back_times == pytest.approx(times, rel=1e-6)
            expected = np.nan_to_num(values, nan=0.0)
            assert back_values == pytest.approx(expected, rel=2e-6, abs=1e-9)
        assert back.moment_dates[1] == START + datetime.timedelta(days=4.0)

    def test_a_metric_report_read_as_field_is_in_barrels(self, tmp_path: Path) -> None:
        report = SummaryReport()
        report.record_all(keys=["FOPR", "BPR:1,1,1"], values=[159.0, 200.0], time=1.0)
        path = write(directory=tmp_path, report=report, unit_system=UnitSystem.METRIC)
        with SummaryFile(path) as summary:
            assert summary.unit_system is UnitSystem.METRIC
            field = summary.to_report(unit_system=UnitSystem.FIELD)
        assert field.series("FOPR")[1][0] == pytest.approx(159.0 / 0.158987294928, rel=1e-6)
        assert field.series("BPR:1,1,1")[1][0] == pytest.approx(200.0 * 14.5037738, rel=1e-6)

    def test_steps_that_float_precision_puts_at_one_time_keep_the_last(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        report = make_report(times=[1000.0, 1000.00001, 2000.0])
        write(directory=tmp_path, report=report)
        with caplog.at_level(logging.WARNING), SummaryFile(tmp_path / "CASE") as summary:
            back = summary.to_report(unit_system=UnitSystem.FIELD)
        assert len(back.series("FOPR")[0]) == 2
        assert back.series("FOPR")[1][0] == pytest.approx(report.series("FOPR")[1][1], rel=1e-6)
        assert "left out" in caplog.text


class TestRegionFlowVectors:
    """The flow from one region to another is numbered by its pair of regions and keeps its sign."""

    KEYS = ("ROFR:1-2", "ROFR:2-1", "ROFT:2-3", "RGFR:1-2", "RGFT:2-3", "RWFT:1-3")

    def write_flows(self, tmp_path: Path) -> Path:
        report = SummaryReport()
        report.record_all(
            keys=list(self.KEYS),
            values=[500.0, -500.0, 2000.0, 7000.0, 9000.0, 30.0],
            time=1.0,
            date=START + datetime.timedelta(days=1.0),
        )
        return write(directory=tmp_path, report=report)

    def test_a_pair_is_numbered_from_its_first_region_and_its_second_shifted_by_ten(
        self, tmp_path: Path
    ) -> None:
        with RecordFile(self.write_flows(tmp_path)) as spec:
            keywords = spec["KEYWORDS"].read()
            numbers = spec["NUMS"].read()
        assert numbers[keywords.index("ROFR")] == 1 + 32768 * 12
        assert numbers[keywords.index("ROFR") + 1] == 2 + 32768 * 11

    def test_the_keys_and_the_values_come_back_in_the_units_of_the_file(
        self, tmp_path: Path
    ) -> None:
        with SummaryFile(self.write_flows(tmp_path)) as summary:
            assert set(self.KEYS) <= set(summary.keys)
            assert summary.units["ROFR:1-2"] == "STB/DAY"
            assert summary.units["RGFT:2-3"] == "MSCF"
            assert summary.read("ROFR:2-1")[1][0] == pytest.approx(-500.0, rel=1e-6)
            assert summary.read("RGFR:1-2")[1][0] == pytest.approx(7.0, rel=1e-6)

    @pytest.mark.parametrize("key", ["ROFR:1", "ROFR:1-", "ROFR:a-b", "ROFR:0-1", "ROFR"])
    def test_a_flow_key_that_does_not_name_two_regions_is_refused(self, key: str) -> None:
        with pytest.raises(ValidationError):
            parse_key(key=key, dimensions=DIMENSIONS)


class TestSeparateFiles:
    """The files of the report steps are read as one summary."""

    def test_a_summary_in_one_file_for_each_report_step_reads_in_order(
        self, tmp_path: Path
    ) -> None:
        layout = build_layout(
            keys=["FOPR"], unit_system=UnitSystem.FIELD, dimensions=DIMENSIONS, start_date=START
        )
        files = CaseFiles(directory=tmp_path, name="CASE")
        write_records(path=files.path(OutputFile.SMSPEC), records=layout_records(layout))
        for step in (1, 2):
            with SummaryWriter(
                layout=layout,
                model_unit_system=UnitSystem.FIELD,
                path=files.step_path(SeparateFile.SUMMARY, step=step),
                first_step=step,
            ) as writer:
                writer.add_step(time=float(step), values=np.array([100.0 * step]))
        with SummaryFile(tmp_path / "CASE") as summary:
            times, oil = summary.read("FOPR")
        assert times.tolist() == [1.0, 2.0]
        assert oil == pytest.approx([100.0, 200.0])


class TestBatches:
    """Steps are handed to the system in batches."""

    def test_the_size_of_a_batch_does_not_change_the_file(self, tmp_path: Path) -> None:
        for batch_steps in (1, 256):
            (tmp_path / str(batch_steps)).mkdir()
            write(
                directory=tmp_path / str(batch_steps),
                report=make_report(),
                batch_steps=batch_steps,
            )

        assert (tmp_path / "1" / "CASE.UNSMRY").read_bytes() == (
            tmp_path / "256" / "CASE.UNSMRY"
        ).read_bytes()

    def test_a_batch_of_no_steps_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="at least 1"):
            write(directory=tmp_path, report=make_report(), batch_steps=0)


class TestAppend:
    """A run appends step by step, and a step that was cut off is dropped."""

    def test_appending_after_a_cut_off_step_continues_the_file(self, tmp_path: Path) -> None:
        layout = build_layout(
            keys=["FOPR"], unit_system=UnitSystem.FIELD, dimensions=DIMENSIONS, start_date=START
        )
        path = tmp_path / "CASE.UNSMRY"
        with SummaryWriter(layout=layout, model_unit_system=UnitSystem.FIELD, path=path) as writer:
            for time in (1.0, 2.0, 3.0):
                writer.add_step(time=time, values=np.array([1.0]))
        whole = path.read_bytes()
        path.write_bytes(whole[:-20])
        with SummaryWriter(
            layout=layout, model_unit_system=UnitSystem.FIELD, path=path, append=True, first_step=2
        ) as writer:
            writer.add_step(time=3.0, values=np.array([2.0]))
        write_records(path=tmp_path / "CASE.SMSPEC", records=layout_records(layout))
        with SummaryFile(tmp_path / "CASE") as summary:
            times, oil = summary.read("FOPR")
        assert times.tolist() == [1.0, 2.0, 3.0]
        assert oil == pytest.approx([1.0, 1.0, 2.0])


class TestConstantsInForce:
    """The conversion factors are those of the constants in force when a file is written or read."""

    def test_a_changed_context_changes_the_value_written(self, tmp_path: Path) -> None:
        report = SummaryReport()
        report.record_all(keys=["FOIP", "FOPR"], values=[5.614583333333333e3, 100.0], time=1.0)
        first = write(directory=tmp_path / "a", report=report)
        with ConstantsContext(Constants({"BARRELS_TO_CUBIC_METER": 0.2})):
            second = write(directory=tmp_path / "b", report=report)
        with SummaryFile(first) as summary:
            default_in_place = summary.read("FOIP")[1][0]
            default_rate = summary.read("FOPR")[1][0]
        with SummaryFile(second) as summary:
            changed_in_place = summary.read("FOIP")[1][0]
            changed_rate = summary.read("FOPR")[1][0]
        # A barrel of 0.2 cubic metres makes a cubic foot hold fewer of them
        assert default_in_place == pytest.approx(1000.0, rel=1e-6)
        assert changed_in_place == pytest.approx(
            5.614583333333333e3 * 0.028316846592 / 0.2, rel=1e-6
        )
        # A model's barrels are the file's, whatever a barrel is
        assert default_rate == changed_rate == pytest.approx(100.0)

    def test_a_round_trip_under_one_context_returns_the_values(self, tmp_path: Path) -> None:
        report = make_report()
        with ConstantsContext(Constants({"FEET_TO_METERS": 0.31, "BARRELS_TO_CUBIC_METER": 0.17})):
            path = write(directory=tmp_path, report=report)
            with SummaryFile(path) as summary:
                back = summary.to_report(unit_system=UnitSystem.FIELD)
        for key in report.key_names:
            expected = np.nan_to_num(report.series(key)[1], nan=0.0)
            assert back.series(key)[1] == pytest.approx(expected, rel=2e-6, abs=1e-9)


REFERENCE_DIRECTORY = Path("/home/tioluwa/Projects/opm-tests/spe3")
"""Where the owner keeps result files of other simulators. Tests that need them skip without it."""


@pytest.mark.skipif(not REFERENCE_DIRECTORY.exists(), reason="needs the owner's result files")
class TestReferenceFiles:
    """The summary files that other simulators wrote are read into reports."""

    @pytest.mark.parametrize(
        ("folder", "steps"), [("opm-simulation-reference/flow", 179), ("eclipse-simulation", 180)]
    )
    def test_a_summary_of_another_simulator_reads_with_its_vectors_and_steps(
        self, folder: str, steps: Integer
    ) -> None:
        with SummaryFile(REFERENCE_DIRECTORY / folder / "SPE3CASE1") as summary:
            report = summary.to_report(unit_system=UnitSystem.FIELD)
        assert len(report.key_names) == 23
        assert len(report.series("FOPR")[0]) == steps
        assert report.series("FOPR")[1][-1] > 0.0

    def test_an_esmry_of_another_simulator_reads(self) -> None:
        path = Path("/home/tioluwa/Projects/opm-data/spe10model1/SPE10_MODEL1.ESMRY")
        if not path.exists():
            pytest.skip("the file is not there")
        with SummaryFile(path) as summary:
            report = summary.to_report(unit_system=UnitSystem.FIELD)
        assert "FGPR" in report.key_names
        assert len(report.series("FGPR")[0]) > 100
