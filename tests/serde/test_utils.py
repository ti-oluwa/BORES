"""Tests for `bores.serde.utils`."""

import json

import numpy as np
import pytest

from bores.serde.utils import deserialize_ndarray, serialize_ndarray
from bores.types import (
    AnyDimension,
    BooleanArray,
    FloatArray,
    IntArray,
    ThreeDimensions,
    TwoDimensions,
)

AnyArray = FloatArray[AnyDimension] | IntArray[AnyDimension] | BooleanArray[AnyDimension]
"""Any array the wire format has to carry."""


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
