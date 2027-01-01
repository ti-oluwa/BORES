"""Result files that are not what they say are refused, not read as something else."""

from pathlib import Path

import numpy as np
import pytest

from bores.errors import OutputFormatError, UnsafeDataError
from bores.outputs.records import ElementType, Record, RecordFile, write_records
from bores.outputs.records.formatted import decode_values
from bores.outputs.summary import SummaryFile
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
