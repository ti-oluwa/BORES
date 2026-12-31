"""Tests for `bores.outputs.records.writer`: what is written, read back by a reader of our own."""

import json
import struct
import subprocess
import sys
import textwrap
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from bores.errors import OutputFormatError, ValidationError
from bores.outputs.records import ElementType, Record, RecordFile, RecordWriter, write_records
from bores.types import FloatArray, Integer, OneDimension

NUMERIC_COUNTS = [0, 1, 999, 1000, 1001, 2000, 2592]
"""Counts at and around the edges of a block of 1000 numbers."""

STRING_COUNTS = [0, 1, 104, 105, 106, 210]
"""Counts at and around the edges of a block of 105 strings."""


def special_floats(*, count: Integer, dtype: type) -> FloatArray[OneDimension]:
    """Builds floats that are hard to round-trip: signed zero, NaN, infinities, denormals."""
    values = np.linspace(-3.5, 1.0e5, max(count, 1), dtype=dtype)[:count]
    special = np.array(
        [-0.0, np.nan, np.inf, -np.inf, np.finfo(dtype).smallest_subnormal, np.finfo(dtype).max],
        dtype=dtype,
    )
    values[: min(count, special.size)] = special[: min(count, special.size)]
    return values


class TestBinaryRoundTrip:
    """Every type of record reads back exactly, whatever its count."""

    @pytest.mark.parametrize("count", NUMERIC_COUNTS)
    @pytest.mark.parametrize(
        ("element_type", "dtype"),
        [(ElementType.REAL, np.float32), (ElementType.DOUBLE, np.float64)],
    )
    def test_floats_read_back_with_the_same_bits(
        self, tmp_path: Path, count: Integer, element_type: ElementType, dtype: type
    ) -> None:
        values = special_floats(count=count, dtype=dtype)
        path = tmp_path / "floats.UNRST"
        write_records(
            path=path, records=[Record(name="DATA", element_type=element_type, values=values)]
        )
        with RecordFile(path) as file:
            back = file["DATA"].read()
        assert back.dtype == dtype
        assert back.tobytes() == values.tobytes()

    @pytest.mark.parametrize("count", NUMERIC_COUNTS)
    def test_integers_and_logicals_read_back_exactly(self, tmp_path: Path, count: Integer) -> None:
        integers = np.arange(count, dtype=np.int64) - 7
        flags = np.arange(count) % 3 == 0
        path = tmp_path / "ints.INIT"
        write_records(
            path=path,
            records=[
                Record(name="INTE", element_type=ElementType.INTEGER, values=integers),
                Record(name="FLAGS", element_type=ElementType.LOGICAL, values=flags),
            ],
        )
        with RecordFile(path) as file:
            assert np.array_equal(file["INTE"].read(), integers)
            assert np.array_equal(file["FLAGS"].read(), flags)

    @pytest.mark.parametrize("count", STRING_COUNTS)
    def test_strings_of_every_width_read_back_without_their_padding(
        self, tmp_path: Path, count: Integer
    ) -> None:
        names = [f"W{index}" for index in range(count)]
        long = [f"CELL{index}" for index in range(count)]
        path = tmp_path / "strings.SMSPEC"
        write_records(
            path=path,
            records=[
                Record(name="WGNAMES", element_type=ElementType.CHARACTER, values=names),
                Record(
                    name="KEYCHECK",
                    element_type=ElementType.STRING,
                    values=long,
                    element_size=11,
                ),
                Record(name="STARTSOL", element_type=ElementType.MESSAGE),
            ],
        )
        with RecordFile(path) as file:
            assert file["WGNAMES"].read() == names
            assert file["KEYCHECK"].read() == long
            assert len(file["STARTSOL"]) == 0


class TestFileLayout:
    """The bytes follow the format: big-endian, a 24 byte header, blocks framed by their length."""

    def test_a_2592_element_real_record_has_blocks_of_4000_4000_and_2368_bytes(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "layout.UNRST"
        write_records(
            path=path,
            records=[
                Record(
                    name="PRESSURE",
                    element_type=ElementType.REAL,
                    values=np.arange(2592, dtype=np.float32),
                )
            ],
        )
        raw = path.read_bytes()
        assert raw[:24] == struct.pack(">i8si4si", 16, b"PRESSURE", 2592, b"REAL", 16)
        position = 24
        sizes = []
        for _ in range(3):
            (size,) = struct.unpack_from(">i", raw, position)
            assert struct.unpack_from(">i", raw, position + 4 + size)[0] == size
            sizes.append(size)
            position += 8 + size
        assert sizes == [4000, 4000, 2368]
        assert position == len(raw)
        assert struct.unpack_from(">f", raw, 28)[0] == 0.0
        assert struct.unpack_from(">f", raw, 32)[0] == 1.0

    def test_a_logical_true_is_minus_one_and_a_string_block_holds_105_elements(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "layout.INIT"
        write_records(
            path=path,
            records=[
                Record(name="LOGI", element_type=ElementType.LOGICAL, values=[True, False]),
                Record(name="CHARS", element_type=ElementType.CHARACTER, values=["A"] * 106),
            ],
        )
        raw = path.read_bytes()
        assert raw[24:40] == struct.pack(">iiii", 8, -1, 0, 8)
        chars = 24 + 16 + 24
        assert struct.unpack_from(">i", raw, chars)[0] == 105 * 8
        assert struct.unpack_from(">i", raw, chars + 8 + 105 * 8)[0] == 8


class TestFormattedRoundTrip:
    """The text twin holds the same records, to the digits its fields have."""

    def test_every_type_reads_back_from_text(self, tmp_path: Path) -> None:
        reals = special_floats(count=2592, dtype=np.float32)[6:]
        doubles = np.array([1.5, -2.25e-100, 3.0e200, 0.0, -0.0, 123456.789012345])
        path = tmp_path / "case.FUNRST"
        write_records(
            path=path,
            records=[
                Record(name="REAL", element_type=ElementType.REAL, values=reals),
                Record(name="DOUB", element_type=ElementType.DOUBLE, values=doubles),
                Record(name="INTE", element_type=ElementType.INTEGER, values=[-5, 0, 2**31 - 1]),
                Record(name="LOGI", element_type=ElementType.LOGICAL, values=[True, False]),
                Record(
                    name="CHAR",
                    element_type=ElementType.CHARACTER,
                    values=[f"N{index}" for index in range(106)],
                ),
                Record(name="STARTSOL", element_type=ElementType.MESSAGE),
            ],
            formatted=True,
        )
        with RecordFile(path) as file:
            assert file.formatted
            assert np.allclose(file["REAL"].read(), reals, rtol=1e-7, atol=0.0)
            assert np.allclose(file["DOUB"].read(), doubles, rtol=1e-13, atol=0.0)
            assert file["INTE"].read().tolist() == [-5, 0, 2**31 - 1]
            assert file["LOGI"].read().tolist() == [True, False]
            assert file["CHAR"][100:106] == [f"N{index}" for index in range(100, 106)]
            assert len(file["STARTSOL"]) == 0

    def test_a_real_is_written_with_a_mantissa_that_starts_with_zero(self, tmp_path: Path) -> None:
        path = tmp_path / "case.FUNRST"
        write_records(
            path=path,
            records=[Record(name="X", element_type=ElementType.REAL, values=[1.0])],
            formatted=True,
        )
        assert path.read_text().splitlines() == [
            " 'X       '           1 'REAL'",
            "   0.10000000E+01",
        ]


class TestRefusals:
    """A value that the file cannot hold is refused, never written wrongly."""

    @pytest.mark.parametrize(
        ("element_type", "values"),
        [
            (ElementType.REAL, [1.0e39]),
            (ElementType.INTEGER, [2**31]),
            (ElementType.INTEGER, [1.5]),
            (ElementType.CHARACTER, ["TOOLONGNAME"]),
            (ElementType.CHARACTER, ["é"]),
        ],
    )
    def test_a_value_that_does_not_fit_raises_before_the_file_is_changed(
        self, tmp_path: Path, element_type: ElementType, values: list
    ) -> None:
        path = tmp_path / "bad.UNRST"
        with pytest.raises(ValidationError):
            write_records(
                path=path, records=[Record(name="A", element_type=element_type, values=values)]
            )
        assert not path.exists()

    def test_an_existing_file_is_not_replaced_unless_asked(self, tmp_path: Path) -> None:
        path = tmp_path / "case.UNSMRY"
        path.write_bytes(b"other")
        with pytest.raises(FileExistsError):
            RecordWriter(path)
        with RecordWriter(path, overwrite=True) as writer:
            writer.add(name="A", values=[1], element_type=ElementType.INTEGER)
            writer.commit()
        with RecordFile(path) as file:
            assert file["A"].read().tolist() == [1]


class TestAppend:
    """A file is appended to in groups, and a group that was cut off is dropped."""

    def write_groups(self, path: Path, *, groups: Integer) -> None:
        """Writes `groups` groups of a `MINISTEP` and a `PARAMS`."""
        with RecordWriter(path, append=True, group_end="PARAMS") as writer:
            for group in range(groups):
                writer.add(name="MINISTEP", values=[group], element_type=ElementType.INTEGER)
                writer.add(
                    name="PARAMS",
                    values=np.full(3, group, dtype=np.float32),
                    element_type=ElementType.REAL,
                )
                writer.commit()

    def test_appending_continues_a_file_and_cuts_a_group_that_was_cut_off(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "case.UNSMRY"
        self.write_groups(path, groups=3)
        whole = path.read_bytes()
        # The last group lost its PARAMS, as a killed run would leave it
        path.write_bytes(whole[: -(24 + 8 + 12)] + b"\x00\x00")

        self.write_groups(path, groups=1)

        with RecordFile(path) as file:
            assert file.is_complete
            steps = [file.find("MINISTEP", occurrence=n).read()[0] for n in range(3)]
        assert steps == [0, 1, 0]

    def test_keep_until_drops_the_groups_after_a_record_boundary(self, tmp_path: Path) -> None:
        path = tmp_path / "case.UNSMRY"
        self.write_groups(path, groups=3)
        with RecordFile(path) as file:
            boundary = int(file.entries[3].end)
        with RecordWriter(path, append=True, keep_until=boundary):
            pass
        with RecordFile(path) as file:
            assert len(file.entries) == 4

    def test_keep_until_inside_a_record_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "case.UNSMRY"
        self.write_groups(path, groups=2)
        with pytest.raises(ValidationError, match="no record ends"):
            RecordWriter(path, append=True, keep_until=30)

    def test_a_failed_group_leaves_the_file_at_its_last_whole_group(self, tmp_path: Path) -> None:
        path = tmp_path / "case.UNSMRY"
        self.write_groups(path, groups=1)
        size = path.stat().st_size
        with RecordWriter(path, append=True) as writer:
            writer.add(name="OK", values=[1], element_type=ElementType.INTEGER)
            writer.add(name="BAD", values=[1.0e39], element_type=ElementType.REAL)
            with pytest.raises(ValidationError):
                writer.commit()
        assert path.stat().st_size == size

    def test_a_text_file_cannot_be_appended_as_binary(self, tmp_path: Path) -> None:
        path = tmp_path / "case.FUNSMRY"
        write_records(
            path=path,
            records=[Record(name="A", element_type=ElementType.INTEGER, values=[1])],
            formatted=True,
        )
        with pytest.raises(OutputFormatError, match="text"):
            RecordWriter(path, append=True)


SIZE_LIMIT_SCRIPT = textwrap.dedent(
    """
    import json, os, resource, signal, sys
    import numpy as np
    from bores.outputs.records import ElementType, RecordFile, RecordWriter

    signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    path, count, room = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    writer = RecordWriter(path, overwrite=True)

    def commit(number):
        writer.add(name="SEQHDR", values=[number], element_type=ElementType.INTEGER)
        writer.add(
            name="PARAMS", values=np.full(count, float(number)), element_type=ElementType.REAL
        )
        try:
            writer.commit()
        except OSError:
            return False
        return True

    outcome = {"first": commit(0)}
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (writer.committed_end + room, hard))
    outcome["failed"] = [commit(1), commit(2)]
    outcome["size_after_failure"] = os.path.getsize(path)
    outcome["committed_after_failure"] = writer.committed_end
    resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    outcome["later"] = commit(3)
    writer.close()
    with RecordFile(path) as file:
        outcome["numbers"] = [int(file.read(entry)[0]) for entry in file.entries if entry.name == "SEQHDR"]
    print(json.dumps(outcome))
    """
)
"""A run of the writer under a limit on the size of a file, to be run in a process of its own."""


class TestWriteThatFails:
    """A commit the disk refuses leaves nothing of its group, buffered or not."""

    @pytest.mark.parametrize("count", [10, 300000])
    def test_a_failed_group_is_not_written_when_the_disk_has_room_again(
        self, tmp_path: Path, count: Integer
    ) -> None:
        path = tmp_path / "limited.UNSMRY"
        done = subprocess.run(
            [sys.executable, "-c", SIZE_LIMIT_SCRIPT, str(path), str(count), "40"],
            capture_output=True,
            text=True,
            check=True,
        )
        outcome = json.loads(done.stdout.splitlines()[-1])
        assert outcome["failed"] == [False, False]
        assert outcome["size_after_failure"] == outcome["committed_after_failure"]
        assert outcome["later"] is True
        assert outcome["numbers"] == [0, 3]


class TestMemory:
    """A long record is written and read in a buffer of about a megabyte."""

    def test_a_forty_megabyte_record_needs_under_eight_megabytes_beyond_its_arrays(
        self, tmp_path: Path
    ) -> None:
        values = np.linspace(0.0, 1.0, 5_000_000)
        out = np.empty(5_000_000, dtype=np.float32)
        path = tmp_path / "big.UNRST"
        tracemalloc.start()
        try:
            write_records(
                path=path,
                records=[Record(name="BIG", element_type=ElementType.REAL, values=values)],
            )
            with RecordFile(path) as file:
                file["BIG"].read(out=out)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 8 * 1024 * 1024
        assert np.array_equal(out, values.astype(np.float32))
