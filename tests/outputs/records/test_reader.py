"""Tests for `bores.outputs.records.reader`: files read as they are, damaged or not."""

import logging
import os
import random
import struct
import sys
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from bores.errors import OutputFormatError, UnsafeDataError, ValidationError
from bores.outputs.records import ElementType, Record, RecordFile, write_records
from bores.outputs.records.index import scan_records
from bores.outputs.records.source import PositionalFile
from bores.types import Integer

REFERENCE_DIRECTORY = Path("/home/tioluwa/Projects/opm-tests/spe3")
"""Where the owner keeps result files of other simulators. Tests that need them skip without it."""


def hand_built(*, order: str) -> bytes:
    """
    Builds a file by hand from the layout of the format: a header of 16 bytes between its markers,
    then blocks, each between its length.
    """
    header = struct.pack(f"{order}i8si4si", 16, b"INTEHEAD", 3, b"INTE", 16)
    data = struct.pack(f"{order}iiiii", 12, 7, -8, 9, 12)
    message = struct.pack(f"{order}i8si4si", 16, b"STARTSOL", 0, b"MESS", 16)
    text = struct.pack(f"{order}i8si4si", 16, b"KEYWORDS", 2, b"CHAR", 16)
    text += struct.pack(f"{order}i", 16) + b"FOPR    WBHP    " + struct.pack(f"{order}i", 16)
    return header + data + message + text


class TestHandBuiltFiles:
    """A file built from the layout, not by our writer, reads as it says."""

    @pytest.mark.parametrize("order", [">", "<"])
    def test_a_file_in_either_byte_order_reads_the_same(self, tmp_path: Path, order: str) -> None:
        path = tmp_path / "hand.SMSPEC"
        path.write_bytes(hand_built(order=order))
        with RecordFile(path) as file:
            assert [entry.name for entry in file.entries] == ["INTEHEAD", "STARTSOL", "KEYWORDS"]
            assert file["INTEHEAD"].read().tolist() == [7, -8, 9]
            assert file["KEYWORDS"].read() == ["FOPR", "WBHP"]
            assert file.byte_order == order

    def test_a_record_cut_into_blocks_of_other_sizes_is_still_read(self, tmp_path: Path) -> None:
        header = struct.pack(">i8si4si", 16, b"ODD     ", 5, b"INTE", 16)
        blocks = struct.pack(">iii", 8, 1, 2) + struct.pack(">i", 8)
        blocks += struct.pack(">iiiii", 12, 3, 4, 5, 12)
        tail = struct.pack(">i8si4si", 16, b"NEXT    ", 1, b"INTE", 16) + struct.pack(
            ">iii", 4, 9, 4
        )
        path = tmp_path / "odd.UNRST"
        path.write_bytes(header + blocks + tail)
        with RecordFile(path) as file:
            assert not file["ODD"].entry.regular
            assert file["ODD"][1:4].tolist() == [2, 3, 4]
            assert file["NEXT"].read().tolist() == [9]


class TestSlices:
    """A part of a record is read from its own blocks only."""

    @pytest.fixture
    def path(self, tmp_path: Path) -> Path:
        path = tmp_path / "slices.UNRST"
        write_records(
            path=path,
            records=[
                Record(name="HEAD", element_type=ElementType.INTEGER, values=[1, 2, 3]),
                Record(
                    name="BIG",
                    element_type=ElementType.REAL,
                    values=np.arange(2592, dtype=np.float32),
                ),
            ],
        )
        return path

    @pytest.mark.parametrize(
        ("start", "stop"),
        [
            (0, 1),
            (998, 1002),
            (999, 1000),
            (1000, 1001),
            (1000, 2000),
            (1999, 2001),
            (2000, 2592),
            (2591, 2592),
            (5, 2592),
            (0, 2592),
            (500, 500),
            (1500, 1500),
        ],
    )
    def test_a_slice_equals_the_same_part_of_the_whole_record(
        self, path: Path, start: Integer, stop: Integer
    ) -> None:
        with RecordFile(path) as file:
            whole = file["BIG"].read()
            assert np.array_equal(file["BIG"][start:stop], whole[start:stop])

    def test_one_element_at_the_end_of_a_record_costs_one_read_after_the_index(
        self, path: Path
    ) -> None:
        with RecordFile(path) as file:
            reads: list[tuple[int, int]] = []
            original = file.source.read_into

            def counting(*, offset: Integer, buffer: object) -> Integer:
                reads.append((offset, len(memoryview(buffer))))
                return original(offset=offset, buffer=buffer)

            file.source.read_into = counting  # type: ignore[method-assign]
            assert file["BIG"][2591] == 2591.0
        assert len(reads) == 1
        assert reads[0][1] == 4 * 592 + 8

    def test_a_range_outside_the_record_raises(self, path: Path) -> None:
        with RecordFile(path) as file:
            with pytest.raises(ValidationError):
                file.read(file["BIG"].entry, start=2000, stop=3000)
            with pytest.raises(ValidationError, match="out"):
                file["HEAD"].read(out=np.empty(3, dtype=np.float32))


class TestCutOffFiles:
    """A file cut anywhere opens, serves its whole records, and says it is not complete."""

    def test_a_file_cut_at_every_byte_opens_and_serves_only_whole_records(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        whole = hand_built(order=">")
        path = tmp_path / "cut.UNSMRY"
        path.write_bytes(whole)
        with RecordFile(path) as file:
            ends = file.entries.ends.tolist()

        with caplog.at_level(logging.WARNING):
            for length in range(len(whole) + 1):
                path.write_bytes(whole[:length])
                with RecordFile(path) as file:
                    assert len(file.entries) == sum(1 for end in ends if end <= length)
                    assert file.is_complete == (length in (0, *ends))
        assert caplog.text.count("cut off") == len(whole) + 1 - 1 - len(ends)


class TestDamagedFiles:
    """A file that is not as it says raises `OutputFormatError`, and never allocates what it claims."""

    def open_bytes(self, tmp_path: Path, content: bytes) -> RecordFile:
        path = tmp_path / "damaged.UNRST"
        path.write_bytes(content)
        return RecordFile(path)

    @pytest.mark.parametrize(
        "header",
        [
            struct.pack(">i8si4si", 16, b"A", -3, b"INTE", 16),
            struct.pack(">i8si4si", 16, b"A", 1, b"WHAT", 16),
            struct.pack(">i8si4si", 16, b"A", 1, b"C000", 16),
            struct.pack(">i8si4si", 16, b"A", 1, b"C0x1", 16),
            struct.pack(">i8si4si", 20, b"A", 1, b"INTE", 16),
            struct.pack(">i8si4si", 16, b"A", 1, b"INTE", 12),
            struct.pack(">i8si4si", 16, b"A", -1, b"X231", 16)
            + struct.pack(">i8si4si", 16, b"B", 5, b"INTE", 16),
        ],
    )
    def test_a_bad_header_raises(self, tmp_path: Path, header: bytes) -> None:
        with pytest.raises(OutputFormatError):
            self.open_bytes(tmp_path, header + b"\x00" * 64)

    def test_a_block_that_does_not_end_with_its_length_raises_on_the_next_record(
        self, tmp_path: Path
    ) -> None:
        header = struct.pack(">i8si4si", 16, b"A", 2, b"INTE", 16)
        content = header + struct.pack(">iiii", 8, 1, 2, 99)
        content += struct.pack(">i8si4si", 16, b"B", 1, b"INTE", 16)
        with pytest.raises(OutputFormatError):
            self.open_bytes(tmp_path, content + struct.pack(">iii", 4, 1, 4))

    def test_a_count_of_two_billion_in_a_tiny_file_allocates_nothing(self, tmp_path: Path) -> None:
        header = struct.pack(">i8si4si", 16, b"HUGE", 2**31 - 1, b"DOUB", 16)
        tracemalloc.start()
        try:
            with self.open_bytes(tmp_path, header + b"\x00" * 100) as file:
                assert len(file.entries) == 0
                assert not file.is_complete
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 1024 * 1024

    def test_a_hundred_thousand_empty_records_are_indexed_in_bounded_memory(
        self, tmp_path: Path
    ) -> None:
        one = struct.pack(">i8si4si", 16, b"STARTSOL", 0, b"MESS", 16)
        tracemalloc.start()
        try:
            with self.open_bytes(tmp_path, one * 100_000) as file:
                assert len(file.entries) == 100_000
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 20 * 1024 * 1024

    def test_more_records_than_the_maximum_raise(self, tmp_path: Path) -> None:
        one = struct.pack(">i8si4si", 16, b"STARTSOL", 0, b"MESS", 16)
        path = tmp_path / "many.UNRST"
        path.write_bytes(one * 20)
        with PositionalFile(path) as source:
            with pytest.raises(OutputFormatError, match="more than 10"):
                scan_records(
                    source=source,
                    start=0,
                    size=path.stat().st_size,
                    formatted=False,
                    byte_order=">",
                    maximum_records=10,
                )

    @pytest.mark.parametrize("seed", range(40))
    def test_a_file_with_a_flipped_byte_opens_or_raises_but_never_misbehaves(
        self, tmp_path: Path, seed: Integer
    ) -> None:
        whole = bytearray(hand_built(order=">"))
        generator = random.Random(seed)
        whole[generator.randrange(len(whole))] ^= 1 << generator.randrange(8)
        try:
            with self.open_bytes(tmp_path, bytes(whole)) as file:
                for entry in file.entries:
                    file.read(entry)
        except (OutputFormatError, UnsafeDataError, ValidationError):
            pass

    def test_a_file_that_is_not_a_record_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(OutputFormatError, match="not a record file"):
            self.open_bytes(tmp_path, b"hello world, this is text")

    @pytest.mark.skipif(sys.platform == "win32", reason="needs a named pipe")
    def test_a_pipe_is_refused_and_not_waited_for(self, tmp_path: Path) -> None:
        path = tmp_path / "pipe.UNRST"
        os.mkfifo(path)
        with pytest.raises(UnsafeDataError, match="regular file"):
            RecordFile(path)


@pytest.mark.skipif(not REFERENCE_DIRECTORY.exists(), reason="needs the owner's result files")
class TestReferenceFiles:
    """Files that other simulators wrote are read, and written again to the same bytes."""

    @pytest.mark.parametrize(
        "name", ["SPE3CASE1.SMSPEC", "SPE3CASE1.UNSMRY", "SPE3CASE1.UNRST", "SPE3CASE1.EGRID"]
    )
    @pytest.mark.parametrize("folder", ["eclipse-simulation", "opm-simulation-reference/flow"])
    def test_reading_a_file_and_writing_its_records_again_gives_the_same_bytes(
        self, tmp_path: Path, folder: str, name: str
    ) -> None:
        source = REFERENCE_DIRECTORY / folder / name
        if not source.exists():
            pytest.skip("the file is not there")
        with RecordFile(source) as file:
            records = [
                Record(
                    name=entry.name,
                    element_type=entry.element_type,
                    element_size=entry.element_size
                    if entry.element_type is ElementType.STRING
                    else 0,
                    values=None if entry.element_type is ElementType.MESSAGE else file.read(entry),
                )
                for entry in file.entries
            ]
        copy = tmp_path / name
        write_records(path=copy, records=records)
        assert copy.read_bytes() == source.read_bytes()
