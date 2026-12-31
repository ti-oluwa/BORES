"""Cross-check of `bores.outputs.records` against `resfo`, an independent reader and writer."""

from pathlib import Path

import numpy as np
import pytest

from bores.outputs.records import ElementType, Record, RecordFile, write_records

resfo = pytest.importorskip("resfo")


class TestAgainstResfo:
    """What one side writes, the other reads with the same values."""

    def test_resfo_reads_the_records_we_write(self, tmp_path: Path) -> None:
        path = tmp_path / "ours.UNRST"
        pressure = np.arange(2592, dtype=np.float32)
        write_records(
            path=path,
            records=[
                Record(name="SEQNUM", element_type=ElementType.INTEGER, values=[3]),
                Record(name="PRESSURE", element_type=ElementType.REAL, values=pressure),
                Record(name="TOTALS", element_type=ElementType.DOUBLE, values=np.arange(1500.0)),
                Record(name="FLAGS", element_type=ElementType.LOGICAL, values=[True, False]),
                Record(
                    name="KEYS",
                    element_type=ElementType.CHARACTER,
                    values=[f"K{index}" for index in range(211)],
                ),
            ],
        )
        read = {key.strip(): value for key, value in resfo.read(str(path))}
        assert read["SEQNUM"].tolist() == [3]
        assert np.array_equal(read["PRESSURE"], pressure)
        assert np.array_equal(read["TOTALS"], np.arange(1500.0))
        assert read["FLAGS"].tolist() == [True, False]
        assert [text.decode().strip() for text in read["KEYS"]][-1] == "K210"

    def test_we_read_the_records_resfo_writes(self, tmp_path: Path) -> None:
        path = tmp_path / "theirs.UNRST"
        resfo.write(
            str(path),
            [
                ("A       ", np.arange(1234, dtype=np.float32)),
                ("B       ", ["X" * 8] * 300),
                ("C       ", np.array([True, False])),
            ],
        )
        with RecordFile(path) as file:
            assert file["A"][1233] == 1233.0
            assert file["B"].read() == ["X" * 8] * 300
            assert file["C"].read().tolist() == [True, False]
