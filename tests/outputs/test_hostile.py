"""Result files that are not what they say are refused, not read as something else."""

import sys
import typing
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.errors import OutputFormatError, UnsafeDataError, ValidationError
from bores.outputs.records import ElementType, Record, RecordFile, write_records
from bores.outputs.records.formatted import decode_values
from bores.outputs.reports.sinks import MAXIMUM_LINE_CHARACTERS, CappedFileSink
from bores.outputs.restart import RestartFile
from bores.outputs.resume import find_summary_cut
from bores.outputs.run import MAXIMUM_FAILURES, OutputPlan, RunOutputs
from bores.outputs.summary import MAXIMUM_OPEN_FILES, SummaryFile
from bores.serde.limits import load_limits
from tests.outputs.test_summary import make_report, write


def test_a_number_wider_than_its_field_is_refused() -> None:
    # 20 `REAL` fields of 17 characters: nineteen short numbers and one over everything else
    text = (b"1 " * 19 + b"1" * 340)[:340]
    with pytest.raises(OutputFormatError, match="wider than its field"):
        decode_values(
            text=text, element_type=ElementType.REAL, element_size=4, count=20, name="PARAMS"
        )


def test_the_array_limit_holds_for_records_of_strings(tmp_path: Path) -> None:
    path = tmp_path / "CASE.SMSPEC"
    record = Record(name="KEYWORDS", element_type=ElementType.CHARACTER, values=["WOPR"] * 1000)
    write_records(path=path, records=[record])
    with RecordFile(path) as file, load_limits(array_bytes=1024):
        with pytest.raises(UnsafeDataError):
            file.read(file.entries[0])


def rewrite_values(path: Path, element_type: ElementType) -> None:
    """Writes the `PARAMS` records of a values file again as another type."""
    with RecordFile(path) as file:
        records = [
            Record(
                name=entry.name,
                element_type=element_type if entry.name == "PARAMS" else entry.element_type,
                values=None
                if entry.element_type is ElementType.MESSAGE
                else np.asarray(file.read(entry)).astype(np.int32)
                if entry.name == "PARAMS" and element_type is ElementType.INTEGER
                else file.read(entry),
            )
            for entry in (file.entries[at] for at in range(len(file.entries)))
        ]
    write_records(path=path, records=records)


@pytest.mark.parametrize("element_type", [ElementType.DOUBLE, ElementType.INTEGER])
def test_values_that_are_not_real_are_refused(tmp_path: Path, element_type: ElementType) -> None:
    write(directory=tmp_path, report=make_report())
    rewrite_values(tmp_path / "CASE.UNSMRY", element_type)
    with pytest.raises(OutputFormatError, match="not `REAL`"):
        with SummaryFile(tmp_path / "CASE") as summary:
            summary.read("FOPR")


def test_a_wrong_block_marker_in_the_values_is_refused(tmp_path: Path) -> None:
    write(directory=tmp_path, report=make_report())
    path = tmp_path / "CASE.UNSMRY"
    data = bytearray(path.read_bytes())
    data[-4:] = (1).to_bytes(4, "big")  # the closing marker of the last `PARAMS`
    path.write_bytes(bytes(data))
    with pytest.raises(OutputFormatError):
        with SummaryFile(tmp_path / "CASE") as summary:
            summary.read("FOPR")


def replace_record(path: Path, name: str, record: Record | None, *, occurrence: int = 0) -> None:
    """Writes a file again with one record replaced, or left out for `None`."""
    records: list[Record] = []
    seen = 0
    with RecordFile(path) as file:
        for at in range(len(file.entries)):
            entry = file.entries[at]
            if entry.name == name:
                seen += 1
                if seen - 1 == occurrence:
                    records.extend([] if record is None else [record])
                    continue
            message = entry.element_type is ElementType.MESSAGE
            records.append(
                Record(
                    name=entry.name,
                    element_type=entry.element_type,
                    values=None if message else file.read(entry),
                    element_size=entry.element_size
                    if entry.element_type is ElementType.STRING
                    else 0,
                )
            )
    write_records(path=path, records=records)


def write_restart(path: Path, *, without: tuple[str, int] | None = None) -> None:
    """Writes three groups of a restart file, less one record."""
    records = []
    for group in range(3):
        head = np.zeros(229)
        head[0] = 10.0 * (group + 1)
        for name, element_type, values in (
            ("SEQNUM", ElementType.INTEGER, [group]),
            ("DOUBHEAD", ElementType.DOUBLE, head),
            ("ENDSOL", ElementType.MESSAGE, None),
        ):
            if without != (name, group):
                records.append(Record(name=name, element_type=element_type, values=values))
    write_records(path=path, records=records)


class TestRestartGroups:
    @pytest.mark.parametrize("name", ["DOUBHEAD", "ENDSOL"])
    def test_a_group_in_the_middle_that_lacks_a_record_is_refused(
        self, tmp_path: Path, name: str
    ) -> None:
        write_restart(tmp_path / "CASE.UNRST", without=(name, 1))
        with pytest.raises(OutputFormatError):
            RestartFile(tmp_path / "CASE.UNRST")

    def test_a_last_group_that_was_cut_off_is_left_out(self, tmp_path: Path) -> None:
        write_restart(tmp_path / "CASE.UNRST", without=("ENDSOL", 2))
        with RestartFile(tmp_path / "CASE.UNRST") as restart:
            assert restart.times.tolist() == [10.0, 20.0]
            assert restart.sequences.tolist() == [0, 1]

    @pytest.mark.parametrize(
        "record",
        [
            Record(name="SEQNUM", element_type=ElementType.INTEGER, values=np.empty(0, np.int32)),
            Record(name="SEQNUM", element_type=ElementType.CHARACTER, values=["x"]),
        ],
        ids=["empty", "strings"],
    )
    def test_a_number_of_a_report_step_that_is_none_is_refused(
        self, tmp_path: Path, record: Record
    ) -> None:
        write_restart(tmp_path / "CASE.UNRST")
        replace_record(tmp_path / "CASE.UNRST", "SEQNUM", record)
        with pytest.raises(OutputFormatError):
            RestartFile(tmp_path / "CASE.UNRST")


def words(name: str, *values: str) -> Record:
    return Record(name=name, element_type=ElementType.CHARACTER, values=list(values))


@pytest.mark.parametrize(
    ("suffix", "name", "record"),
    [
        ("ESMRY", "V0", None),
        ("ESMRY", "V1", Record(name="V1", element_type=ElementType.REAL, values=[1.0])),
        ("ESMRY", "V1", words("V1", "x")),
        ("ESMRY", "START", words("START", *"abcdefg")),
        (
            "ESMRY",
            "START",
            Record(name="START", element_type=ElementType.INTEGER, values=[2**31 - 1] * 7),
        ),
        ("SMSPEC", "DIMENS", words("DIMENS", "a", "b", "c", "d")),
        ("SMSPEC", "NUMS", words("NUMS", "a")),
        ("SMSPEC", "STARTDAT", words("STARTDAT", "a", "b", "c")),
        (
            "SMSPEC",
            "NUMS",
            Record(name="NUMS", element_type=ElementType.REAL, values=[np.nan] * 8),
        ),
        (
            "UNSMRY",
            "PARAMS",
            Record(name="PARAMS", element_type=ElementType.REAL, values=[np.nan] * 8),
        ),
    ],
)
def test_a_summary_with_a_damaged_record_is_refused(
    tmp_path: Path, suffix: str, name: str, record: Record | None
) -> None:
    write(directory=tmp_path, report=make_report(), column_summary=True)
    if record is not None and record.name == "PARAMS":
        with RecordFile(tmp_path / "CASE.UNSMRY") as file:
            record = attrs.evolve(record, values=[np.nan] * file.find("PARAMS").entry.count)
    replace_record(tmp_path / f"CASE.{suffix}", name, record)
    path = tmp_path / ("CASE.ESMRY" if suffix == "ESMRY" else "CASE.SMSPEC")
    with pytest.raises(OutputFormatError):
        with SummaryFile(path) as summary:
            summary.to_report()


@pytest.mark.parametrize("times", [[2.0, 1.0], [1.0, np.nan]], ids=["falling", "no number"])
def test_a_values_file_whose_times_do_not_rise_is_not_cut(
    tmp_path: Path, times: list[float]
) -> None:
    records = [Record(name="PARAMS", element_type=ElementType.REAL, values=[at]) for at in times]
    write_records(path=tmp_path / "CASE.UNSMRY", records=records)
    with pytest.raises(OutputFormatError, match="do not rise"):
        find_summary_cut(path=tmp_path / "CASE.UNSMRY", time=5.0)


def test_random_damage_raises_only_the_errors_of_the_reader(tmp_path: Path) -> None:
    write(directory=tmp_path, report=make_report(), column_summary=True)
    write_restart(tmp_path / "CASE.UNRST")
    generator = np.random.default_rng(seed=7)
    whole = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    for _ in range(600):
        name = str(generator.choice(sorted(whole)))
        data = bytearray(whole[name])
        for _ in range(int(generator.integers(1, 5))):
            data[int(generator.integers(len(data)))] = int(generator.integers(256))
        (tmp_path / name).write_bytes(bytes(data))
        try:
            if name.endswith("UNRST"):
                RestartFile(tmp_path / name).close()
            else:
                target = "CASE.ESMRY" if name.endswith("ESMRY") else "CASE.SMSPEC"
                with SummaryFile(tmp_path / target) as summary:
                    summary.to_report()
        except (OutputFormatError, UnsafeDataError, FileNotFoundError):
            pass
        for other, content in whole.items():
            (tmp_path / other).write_bytes(content)


@pytest.mark.skipif(sys.platform == "win32", reason="Links need a right to make them there.")
class TestLinksInTheOutputDirectory:
    def test_a_file_written_whole_replaces_a_link_and_leaves_what_it_points_at(
        self, tmp_path: Path
    ) -> None:
        precious = tmp_path / "precious.txt"
        precious.write_text("mine")
        path = tmp_path / "CASE.EGRID"
        path.symlink_to(precious)
        record = Record(name="SEQNUM", element_type=ElementType.INTEGER, values=[1])
        write_records(path=path, records=[record])
        assert precious.read_text() == "mine"
        assert not path.is_symlink()

    @pytest.mark.parametrize("suffix", ["EGRID", "SMSPEC", "PRT"])
    def test_a_link_that_points_nowhere_is_a_file_that_is_there(
        self, tmp_path: Path, suffix: str
    ) -> None:
        (tmp_path / f"CASE.{suffix}").symlink_to(tmp_path / "nowhere")
        with pytest.raises(FileExistsError):
            RunOutputs(plan=OutputPlan(directory=tmp_path, name="CASE"))
        assert not (tmp_path / "nowhere").exists()


class TestGrowthOverALongRun:
    def test_failures_that_differ_every_step_are_kept_up_to_a_number(self, tmp_path: Path) -> None:
        outputs = RunOutputs(plan=OutputPlan(directory=tmp_path))
        for step in range(1000):
            outputs.fail(target="file", error=OSError(f"at {step}"), step=step, time=0.0)
        assert len(outputs.errors) == MAXIMUM_FAILURES + 1
        assert outputs.errors[-1].count == 1000 - MAXIMUM_FAILURES
        outputs.release()

    def test_a_line_longer_than_the_limit_of_lines_is_cut(self, tmp_path: Path) -> None:
        sink = CappedFileSink(tmp_path / "CASE.PRT", maximum_bytes=1000)
        sink.write_line("x" * 5_000_000)
        sink.write_last("y" * 5_000_000)
        sink.close()
        assert (tmp_path / "CASE.PRT").stat().st_size < 3 * MAXIMUM_LINE_CHARACTERS


class TestPlanValues:
    @pytest.mark.parametrize(
        "changes",
        [
            {"formats": ("x",)},
            {"reports": ("x",)},
            {"restart": ("x",)},
            {"rotated_reports": ("x",)},
            {"flush_interval": True},
            {"flush_interval": "3"},
            {"name": "C" * 240},
        ],
    )
    def test_a_value_that_would_fail_later_is_refused_at_once(
        self, tmp_path: Path, changes: dict[str, typing.Any]
    ) -> None:
        with pytest.raises(ValidationError):
            OutputPlan(directory=tmp_path, **changes)

    def test_overwrite_removes_what_a_killed_write_left(self, tmp_path: Path) -> None:
        left = tmp_path / ".CASE.EGRID.0123abcd.tmp"
        other = tmp_path / ".CASE.X.EGRID.0123abcd.tmp"
        left.write_bytes(b"")
        other.write_bytes(b"")
        outputs = RunOutputs(plan=OutputPlan(directory=tmp_path, name="CASE", overwrite=True))
        outputs.release()
        assert not left.exists()
        assert other.exists()


def test_a_case_of_many_step_files_keeps_only_some_of_them_open(tmp_path: Path) -> None:
    write(directory=tmp_path, report=make_report())
    values = (tmp_path / "CASE.UNSMRY").read_bytes()
    (tmp_path / "CASE.UNSMRY").unlink()
    count = MAXIMUM_OPEN_FILES + 20
    for step in range(1, count + 1):
        (tmp_path / f"CASE.S{step:04d}").write_bytes(values)

    with SummaryFile(tmp_path / "CASE") as summary:
        open_now = [handle for handle, _ in summary.params if handle.source.descriptor is not None]
        assert len(open_now) == MAXIMUM_OPEN_FILES
        times, _ = summary.read("FOPR")
        assert times.shape[0] == count * 4
        assert summary.read_report_numbers(last_ends_report=True).shape[0] == count * 4
        open_now = [handle for handle, _ in summary.params if handle.source.descriptor is not None]
        assert len(open_now) == MAXIMUM_OPEN_FILES


def test_a_summary_too_large_for_the_limit_is_refused_as_a_whole(tmp_path: Path) -> None:
    write(directory=tmp_path, report=make_report())
    with SummaryFile(tmp_path / "CASE") as summary:
        with load_limits(array_bytes=200), pytest.raises(UnsafeDataError, match="over the limit"):
            summary.to_report()
