"""Tests for `bores.serde.utils`."""

import json
import typing
from collections.abc import Iterator

import numpy as np
import orjson
import pytest

from bores.errors import UnsafeDataError, ValidationError
from bores.serde.limits import (
    MAXIMUM_ARRAY_BYTES,
    entry_budget,
    get_array_limit,
    load_limits,
)
from bores.serde.utils import (
    AnyArray,
    close_iterator,
    deserialize_ndarray,
    dump_ndarray,
    native_ndarrays,
    safe_json_dumps,
    safe_json_loads,
    serialize_ndarray,
)
from bores.types import (
    AnyDimension,
    FloatArray,
    NumberArray,
    OneDimension,
    ThreeDimensions,
    TwoDimensions,
)
from tests.serde.factories import LARGE_GRID, Sample, make_sample


def layered_array() -> FloatArray[ThreeDimensions]:
    """A 3D array whose value depends only on the layer, which compresses to one value per layer."""
    return np.arange(4.0)[None, None, :] * np.ones((3, 2, 4))


def sparse_array() -> FloatArray[TwoDimensions]:
    """A 2D array that is mostly one value, with no uniform row or column."""
    values = np.full((40, 25), 7.0)
    values[[3, 20, 39], [1, 12, 24]] = [1.0, 2.0, 3.0]
    return values


def dense_array() -> FloatArray[TwoDimensions]:
    return np.random.default_rng(0).random((5, 6))


class TestSerializeNdarray:
    """`serialize_ndarray` picks the cheapest exact encoding for the array it is given."""

    @pytest.mark.parametrize(
        ("values", "encoding"),
        [
            (np.empty((0, 3)), "empty"),
            (np.full((4, 4), 2.5), "scalar"),
            (layered_array(), "layered"),
            (sparse_array(), "sparse"),
            (dense_array(), "dense"),
        ],
        ids=["empty", "scalar", "layered", "sparse", "dense"],
    )
    def test_chooses_the_encoding_by_the_structure_of_the_array(
        self, values: AnyArray, encoding: str
    ) -> None:
        assert serialize_ndarray(values)["encoding"] == encoding

    @pytest.mark.parametrize(
        "values",
        [
            np.empty((0, 3)),
            np.full((4, 4), 2.5),
            layered_array(),
            sparse_array(),
            dense_array(),
            np.arange(12, dtype=np.int32).reshape(3, 4),
            np.array([True, False, True, True]),
            np.full((2, 2, 2), 1.5, dtype=np.float32),
        ],
        ids=["empty", "scalar", "layered", "sparse", "dense", "int", "bool", "float32"],
    )
    def test_every_encoding_round_trips_exactly(self, values: AnyArray) -> None:
        restored = deserialize_ndarray(serialize_ndarray(values))
        assert restored.dtype == values.dtype
        assert restored.shape == values.shape
        if values.size:
            np.testing.assert_array_equal(restored, values)

    def test_the_wire_format_survives_json(self) -> None:
        values = sparse_array()
        wire = json.loads(json.dumps(serialize_ndarray(values)))
        np.testing.assert_array_equal(deserialize_ndarray(wire), values)

    def test_a_compressed_encoding_is_smaller_than_the_dense_one(self) -> None:
        values = sparse_array()
        assert len(json.dumps(serialize_ndarray(values))) < len(
            json.dumps(serialize_ndarray(values, sparse_density_threshold=0.0))
        )

    def test_nan_is_kept(self) -> None:
        values = np.array([np.nan, 1.0, np.nan, 2.0])
        np.testing.assert_array_equal(deserialize_ndarray(serialize_ndarray(values)), values)


class TestDeserializeNdarray:
    """`deserialize_ndarray` also accepts plain lists and arrays, and rejects anything else."""

    def test_an_array_passes_through_and_can_be_cast(self) -> None:
        values = np.arange(3.0)
        assert deserialize_ndarray(values) is values
        assert deserialize_ndarray(values, dtype=np.float32).dtype == np.float32

    def test_a_list_becomes_an_array_of_the_requested_dtype(self) -> None:
        restored = deserialize_ndarray([1, 2, 3], dtype=np.float64)
        assert restored.dtype == np.float64
        np.testing.assert_array_equal(restored, [1.0, 2.0, 3.0])

    def test_a_dict_without_the_sentinel_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="__ndarray__"):
            deserialize_ndarray({"dtype": "<f8", "shape": [1]})

    def test_an_unsupported_type_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="Expected dict, list, or ndarray"):
            deserialize_ndarray("text")  # type: ignore[arg-type]


def through_json(*, values: AnyArray) -> AnyArray:
    """The array after a trip through the wire format and a JSON encoder that has no NaN or inf."""
    return deserialize_ndarray(orjson.loads(orjson.dumps(serialize_ndarray(values))))


def layered_along(*, axis: int, shape: ThreeDimensions) -> FloatArray[ThreeDimensions]:
    layer_values = np.random.default_rng(axis).random(shape[axis]) + 1.0
    broadcast_shape = tuple(shape[axis] if dim == axis else 1 for dim in range(3))
    return np.broadcast_to(layer_values.reshape(broadcast_shape), shape).copy()


def mostly_one_value(
    *, shape: tuple[int, ...], fill: float, other_cells: int
) -> FloatArray[OneDimension]:
    values = np.full(shape, fill)
    flat = values.reshape(-1)
    rng = np.random.default_rng(other_cells)
    flat[rng.choice(flat.size, size=other_cells, replace=False)] = rng.random(other_cells)
    return values


def assert_same_bits(*, actual: AnyArray, expected: AnyArray) -> None:
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert np.ascontiguousarray(actual).tobytes() == np.ascontiguousarray(expected).tobytes()


EXACT_CASES: dict[str, AnyArray] = {
    "dense_3d": np.random.default_rng(1).random((12, 9, 5)),
    "dense_float32": np.random.default_rng(2).random((7, 6, 5)).astype(np.float32),
    "dense_float16": np.random.default_rng(3).random((7, 6, 5)).astype(np.float16),
    "dense_int64": np.random.default_rng(4).integers(-1000, 1000, size=(8, 8, 3)),
    "dense_uint8": np.random.default_rng(5).integers(0, 255, size=(30, 30), dtype=np.uint8),
    "dense_bool": np.random.default_rng(6).random((10, 10, 4)) > 0.5,
    "dense_big_endian": np.random.default_rng(7).random((6, 6)).astype(">f8"),
    "dense_complex": np.random.default_rng(8).random((5, 5)) * (1 + 1j),
    "uniform_float": np.full((6, 5, 4), 3.25),
    "uniform_int": np.full((4, 4), 7, dtype=np.int32),
    "uniform_bool": np.ones((5, 5), dtype=bool),
    "uniform_largest_uint64": np.full((3, 3), 2**64 - 1, dtype=np.uint64),
    "uniform_inf": np.full((4, 4, 4), np.inf),
    "uniform_negative_inf": np.full((4, 4), -np.inf),
    "uniform_nan": np.full((4, 4, 4), np.nan),
    "uniform_negative_zero": np.full((5, 5), -0.0),
    "uniform_complex": np.full((4, 4), 1 + 2j),
    "zero_dimensional": np.array(2.5),
    "one_element": np.array([4.0]),
    "empty": np.empty((0, 3)),
    "layered_axis_0": layered_along(axis=0, shape=(9, 6, 5)),
    "layered_axis_1": layered_along(axis=1, shape=(6, 9, 5)),
    "layered_axis_2": layered_along(axis=2, shape=(6, 5, 9)),
    "sparse_zero": mostly_one_value(shape=(20, 20, 5), fill=0.0, other_cells=50),
    "sparse_nan": mostly_one_value(shape=(20, 20, 5), fill=np.nan, other_cells=50),
    "sparse_inf": mostly_one_value(shape=(20, 20, 5), fill=np.inf, other_cells=50),
    "sparse_one_dimensional": mostly_one_value(shape=(4000,), fill=0.0, other_cells=30),
}


class TestExactness:
    """Every encoding returns the bits it was given, also through a JSON encoder."""

    @pytest.mark.parametrize("name", list(EXACT_CASES))
    def test_the_array_comes_back_bit_for_bit(self, name: str) -> None:
        values = EXACT_CASES[name]
        assert_same_bits(actual=deserialize_ndarray(serialize_ndarray(values)), expected=values)
        assert_same_bits(actual=through_json(values=values), expected=values)

    def test_signed_zeros_survive(self) -> None:
        mixed_zeros = np.zeros(2000)
        mixed_zeros[::7] = -0.0
        mixed_zeros[3] = 1.5
        assert_same_bits(actual=through_json(values=mixed_zeros), expected=mixed_zeros)

        sparse_negative_zero = np.full((50, 50), -0.0)
        sparse_negative_zero[2, 3] = 9.0
        assert serialize_ndarray(sparse_negative_zero)["encoding"] == "sparse"
        assert_same_bits(
            actual=through_json(values=sparse_negative_zero), expected=sparse_negative_zero
        )

    def test_a_uniform_infinity_is_not_written_as_a_json_number(self) -> None:
        # JSON has no infinity: orjson wrote `null`, which loaded back as NaN.
        payload = serialize_ndarray(np.full((3, 3), np.inf))
        assert "value" not in payload
        assert "value_b64" in payload

    def test_a_nan_masked_grid_is_compressed(self) -> None:
        grid = np.full((40, 40, 10), np.nan)
        active = np.random.default_rng(0).random(grid.shape) < 0.02
        grid[active] = 1.5
        assert serialize_ndarray(grid)["encoding"] == "sparse"
        assert_same_bits(actual=through_json(values=grid), expected=grid)


class TestEncodingSelection:
    """The encoding follows the structure of the array."""

    @pytest.mark.parametrize(
        ("name", "encoding"),
        [
            ("dense_3d", "dense"),
            ("dense_complex", "dense"),
            ("uniform_float", "scalar"),
            ("uniform_nan", "scalar"),
            ("uniform_inf", "scalar"),
            ("uniform_complex", "dense"),
            ("zero_dimensional", "scalar"),
            ("empty", "empty"),
            ("layered_axis_0", "layered"),
            ("layered_axis_1", "layered"),
            ("layered_axis_2", "layered"),
            ("sparse_zero", "sparse"),
            ("sparse_nan", "sparse"),
            ("sparse_inf", "sparse"),
            ("sparse_one_dimensional", "sparse"),
        ],
    )
    def test_each_structure_gets_its_encoding(self, name: str, encoding: str) -> None:
        assert serialize_ndarray(EXACT_CASES[name])["encoding"] == encoding

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_a_layered_array_records_the_axis_it_varies_along(self, axis: int) -> None:
        shape = tuple(9 if dim == axis else 5 for dim in range(3))
        payload = serialize_ndarray(layered_along(axis=axis, shape=shape))  # type: ignore[arg-type]
        assert (payload["encoding"], payload["axis"]) == ("layered", axis)

    @pytest.mark.parametrize("size", [64, 5000])
    def test_a_one_dimensional_array_is_never_layered(self, size: int) -> None:
        # Every element of a 1D array is its own layer, which only mimics dense and used to cost
        # a Python loop over all of them.
        assert serialize_ndarray(np.random.default_rng(size).random(size))["encoding"] == "dense"

    def test_the_sparse_threshold_is_five_percent_of_the_cells(self) -> None:
        cells = 1000
        at_limit = mostly_one_value(shape=(cells,), fill=0.0, other_cells=50)
        over_limit = mostly_one_value(shape=(cells,), fill=0.0, other_cells=51)
        assert serialize_ndarray(at_limit)["encoding"] == "sparse"
        assert serialize_ndarray(over_limit)["encoding"] == "dense"

    def test_the_input_is_not_modified(self) -> None:
        values = mostly_one_value(shape=(30, 30), fill=0.0, other_cells=10)
        snapshot = values.copy()
        serialize_ndarray(values)
        assert_same_bits(actual=values, expected=snapshot)

    def test_object_and_structured_dtypes_are_rejected(self) -> None:
        with pytest.raises(TypeError, match="not supported"):
            serialize_ndarray(np.array([1, "a", None], dtype=object))
        with pytest.raises(TypeError, match="not supported"):
            serialize_ndarray(np.zeros(3, dtype=[("a", "f8"), ("b", "i4")]))


class TestNonContiguousInputs:
    """Views are encoded by their elements, whatever their memory layout."""

    @pytest.mark.parametrize(
        "make_view",
        [
            lambda values: values.T,
            lambda values: values[::2, ::2, :],
            lambda values: np.asfortranarray(values),
            lambda values: values[:, 1:, ::-1],
        ],
        ids=["transposed", "strided", "fortran", "reversed"],
    )
    def test_the_view_round_trips(
        self, make_view: typing.Callable[[FloatArray[ThreeDimensions]], AnyArray]
    ) -> None:
        view = make_view(np.random.default_rng(0).random((8, 8, 6)))
        restored = through_json(values=view)
        assert restored.shape == view.shape
        np.testing.assert_array_equal(restored, view)


class TestRestoredArrays:
    """What `deserialize_ndarray` returns can be used and changed freely."""

    @pytest.mark.parametrize(
        "name", ["dense_3d", "uniform_float", "layered_axis_2", "sparse_zero"]
    )
    def test_it_is_writable_and_independent_of_the_original(self, name: str) -> None:
        original = EXACT_CASES[name]
        before = original.reshape(-1)[0]
        restored = deserialize_ndarray(serialize_ndarray(original))
        restored.reshape(-1)[0] = 99.0
        assert original.reshape(-1)[0] == before


class TestOlderPayloads:
    """Payloads written before the encoder was rewritten still load."""

    def test_a_scalar_stored_as_a_plain_number(self) -> None:
        payload = {
            "__ndarray__": True,
            "dtype": "<f8",
            "shape": [2, 2],
            "encoding": "scalar",
            "value": 3.0,
        }
        np.testing.assert_array_equal(deserialize_ndarray(payload), np.full((2, 2), 3.0))

    def test_a_sparse_array_whose_fill_is_a_plain_number(self) -> None:
        payload = serialize_ndarray(mostly_one_value(shape=(20, 20), fill=0.0, other_cells=5))
        payload.pop("fill_b64", None)
        payload["fill"] = 0.0
        assert deserialize_ndarray(payload).shape == (20, 20)

    def test_a_payload_with_no_encoding_is_dense(self) -> None:
        payload = serialize_ndarray(np.random.default_rng(0).random((3, 3)))
        del payload["encoding"]
        assert deserialize_ndarray(payload).shape == (3, 3)


class TestCorruptPayloads:
    """A payload that does not add up is rejected instead of producing a wrong array."""

    def test_data_of_the_wrong_length(self) -> None:
        payload = serialize_ndarray(np.random.default_rng(0).random((4, 4)))
        with pytest.raises(ValueError, match="mismatch"):
            deserialize_ndarray({**payload, "shape": [5, 5]})

    def test_sparse_indices_outside_the_array(self) -> None:
        payload = serialize_ndarray(mostly_one_value(shape=(20, 20), fill=0.0, other_cells=5))
        with pytest.raises(ValueError, match="outside"):
            deserialize_ndarray({**payload, "shape": [2, 2]})

    def test_an_unknown_encoding(self) -> None:
        payload = serialize_ndarray(np.random.default_rng(0).random((4, 4)))
        with pytest.raises(ValueError, match="Unknown encoding"):
            deserialize_ndarray({**payload, "encoding": "mystery"})


class TestBlocks:
    """Arrays larger than one block are examined block by block."""

    CELLS = (1 << 20) + 37

    def test_a_uniform_array_across_blocks(self) -> None:
        assert serialize_ndarray(np.full(self.CELLS, 2.0))["encoding"] == "scalar"

    def test_a_difference_only_in_the_last_block_is_found(self) -> None:
        values = np.full(self.CELLS, 2.0)
        values[-1] = 5.0
        payload = serialize_ndarray(values)
        assert payload["encoding"] == "sparse"
        assert_same_bits(actual=deserialize_ndarray(payload), expected=values)

    def test_layers_across_blocks(self) -> None:
        values = np.broadcast_to(
            np.random.default_rng(0).random(3).reshape(3, 1), (3, self.CELLS // 3 + 1)
        ).copy()
        payload = serialize_ndarray(values)
        assert payload["encoding"] == "layered"
        assert_same_bits(actual=deserialize_ndarray(payload), expected=values)


class TestNativeArrays:
    """Inside `native_ndarrays`, array stores get large dense arrays as they are."""

    def test_outside_the_context_arrays_use_the_wire_format(self) -> None:
        dumped = dump_ndarray(np.random.default_rng(0).random(5000))
        assert isinstance(dumped, dict) and dumped["encoding"] == "dense"

    def test_a_large_dense_array_is_handed_over_unchanged(self) -> None:
        values = np.random.default_rng(0).random(5000)
        with native_ndarrays(min_size=4096):
            assert dump_ndarray(values) is values

    @pytest.mark.parametrize(
        ("values", "encoding"),
        [
            (np.random.default_rng(0).random(100), "dense"),  # below the minimum size
            (np.full(5000, 1.0), "scalar"),  # compact encodings are smaller than any dataset
            (mostly_one_value(shape=(5000,), fill=0.0, other_cells=20), "sparse"),
            (np.random.default_rng(0).random(5000) * (1 + 1j), "dense"),  # dtype with no dataset
        ],
        ids=["small", "uniform", "sparse", "complex"],
    )
    def test_everything_else_keeps_the_wire_format(self, values: AnyArray, encoding: str) -> None:
        with native_ndarrays(min_size=4096):
            dumped = dump_ndarray(values)
        assert isinstance(dumped, dict) and dumped["encoding"] == encoding

    def test_the_context_ends_with_the_block(self) -> None:
        with native_ndarrays(min_size=1):
            pass
        assert isinstance(dump_ndarray(np.random.default_rng(0).random(5000)), dict)


class TestSafeJson:
    """Arrays survive a JSON round trip: small ones as lists, large ones as base64."""

    @pytest.mark.parametrize(
        "values",
        [
            np.arange(6, dtype=np.float64).reshape(2, 3),
            np.arange(10, dtype=np.int32),
            np.linspace(0.0, 1.0, 500, dtype=np.float32),
            np.arange(2000, dtype=np.float64).reshape(20, 100),
            np.arange(60, dtype=np.float64).reshape(3, 4, 5),
        ],
        ids=["small-2d", "small-int", "large-1d", "large-2d", "3d"],
    )
    def test_an_array_round_trips_with_its_dtype_and_shape(
        self, values: NumberArray[AnyDimension]
    ) -> None:
        restored = safe_json_loads(safe_json_dumps({"values": values}))["values"]
        assert restored.dtype == values.dtype
        assert restored.shape == values.shape
        np.testing.assert_array_equal(restored, values)

    def test_arrays_inside_lists_and_nested_dicts_are_decoded(self) -> None:
        data = {"a": [{"b": np.arange(3.0)}], "n": 1, "s": "text"}
        restored = safe_json_loads(safe_json_dumps(data))
        np.testing.assert_array_equal(restored["a"][0]["b"], np.arange(3.0))
        assert restored["n"] == 1 and restored["s"] == "text"

    def test_an_unsupported_object_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="not JSON serializable"):
            safe_json_dumps({"x": object()})


class TestCloseIterator:
    """`close_iterator` closes what it can and never raises."""

    def test_it_closes_a_generator(self) -> None:
        def numbers() -> Iterator[int]:
            yield 1
            yield 2

        generator = numbers()
        next(generator)
        close_iterator(generator)
        with pytest.raises(StopIteration):
            next(generator)

    def test_it_ignores_an_object_without_close(self) -> None:
        close_iterator(iter([1, 2]))

    def test_it_logs_and_swallows_a_failing_close(self, caplog: pytest.LogCaptureFixture) -> None:
        class Broken:
            def close(self) -> None:
                raise RuntimeError("cannot close")

        with caplog.at_level("WARNING"):
            close_iterator(Broken())
        assert "cannot close" in caplog.text


class TestDeclaredSizes:
    """What a payload declares is checked before anything is allocated."""

    @pytest.mark.parametrize("encoding", ["scalar", "layered", "sparse", "dense"])
    def test_a_shape_over_the_limit_is_refused_unread(self, encoding: str) -> None:
        payloads = {
            "scalar": serialize_ndarray(np.full((4, 4), 2.0)),
            "layered": serialize_ndarray(layered_array()),
            "sparse": serialize_ndarray(sparse_array()),
            "dense": serialize_ndarray(dense_array()),
        }
        assert payloads[encoding]["encoding"] == encoding
        with load_limits(array_bytes=1_000):
            with pytest.raises(UnsafeDataError, match="load_limits"):
                deserialize_ndarray({**payloads[encoding], "shape": [100, 100, 100]})

    @pytest.mark.parametrize(
        "shape", [[-1, 4], [1.5, 4], ["4", 4], [True, 4], [2**62, 2**62, 2**62], [1] * 33, 4]
    )
    def test_a_shape_that_is_not_lengths_is_refused(self, shape: typing.Any) -> None:
        payload = serialize_ndarray(np.full((4, 4), 2.0))
        with pytest.raises(UnsafeDataError):
            deserialize_ndarray({**payload, "shape": shape})

    @pytest.mark.parametrize("dtype", ["|O", "V16", "O", [["a", "<f8"]], "<f8,<i4", "(2,)<f8"])
    def test_a_dtype_that_is_not_numbers_text_or_times_is_refused(self, dtype: typing.Any) -> None:
        payload = serialize_ndarray(np.full((4, 4), 2.0))
        with pytest.raises(UnsafeDataError, match="dtype"):
            deserialize_ndarray({**payload, "dtype": dtype})

    def test_arrays_that_are_each_allowed_and_together_too_large_are_refused(self) -> None:
        payload = serialize_ndarray(dense_array())
        with load_limits(entry_bytes=int(dense_array().nbytes * 1.5)), entry_budget():
            deserialize_ndarray(payload)
            with pytest.raises(UnsafeDataError, match="load_limits"):
                deserialize_ndarray(payload)

    def test_the_limits_apply_inside_the_block_only(self) -> None:
        payload = serialize_ndarray(dense_array())
        with load_limits(array_bytes=10):
            assert get_array_limit() == 10
            with pytest.raises(UnsafeDataError):
                deserialize_ndarray(payload)
        assert get_array_limit() == MAXIMUM_ARRAY_BYTES
        assert deserialize_ndarray(payload).shape == dense_array().shape

    @pytest.mark.parametrize("value", [0, -5, 1.5, True])
    def test_a_limit_that_is_not_a_positive_integer_is_refused(self, value: typing.Any) -> None:
        with pytest.raises(ValidationError):
            with load_limits(array_bytes=value):
                pass

    def test_the_refusal_is_not_taken_for_a_damaged_object(self) -> None:
        dumped = make_sample(step=0, shape=LARGE_GRID).dump()
        dumped["pressure"] = {**dumped["pressure"], "shape": [2**40, 1, 1]}
        with pytest.raises(UnsafeDataError):
            Sample.load(dumped)

    def test_an_entry_loaded_through_its_fields_is_counted_once(self) -> None:
        dumped = make_sample(step=0, shape=LARGE_GRID).dump()
        own_bytes = 2 * int(np.prod(LARGE_GRID)) * 8
        with load_limits(entry_bytes=own_bytes * 4):
            assert Sample.load(dumped).step == 0
        with load_limits(entry_bytes=own_bytes // 2):
            with pytest.raises(UnsafeDataError):
                Sample.load(dumped)


class TestEmptyEncoding:
    """An `empty` payload is for arrays with no cells, and never hands out uninitialised memory."""

    def test_an_empty_array_with_cells_is_refused(self) -> None:
        payload = serialize_ndarray(np.empty((0, 3)))
        assert payload["encoding"] == "empty"
        with pytest.raises(ValueError, match="no cells"):
            deserialize_ndarray({**payload, "shape": [1000]})

    def test_an_array_with_no_cells_round_trips(self) -> None:
        restored = deserialize_ndarray(serialize_ndarray(np.empty((0, 3))))
        assert restored.shape == (0, 3)
