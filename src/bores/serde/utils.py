import base64
import binascii
import contextvars
import functools
import logging
import math
import typing
from contextlib import contextmanager

import numpy as np
import numpy.typing as npt
import orjson

from bores.serde.limits import check_array_size, check_dtype, spend_on_active_entry
from bores.types import AnyDimension, BooleanArray, FloatArray, IntArray, Integer, OneDimension

AnyArray = FloatArray[AnyDimension] | IntArray[AnyDimension] | BooleanArray[AnyDimension]
"""Any array the wire format has to carry."""

BitArray = IntArray[AnyDimension]
"""An array viewed as unsigned integers, so that elements compare by bit pattern."""

SPARSE_DENSITY_THRESHOLD = 0.05  # < 5% non-fill cells means array is sparse
MIN_SPARSE_CELLS = 10  # Do not bother with sparse on tiny arrays

NDARRAY_SENTINEL = "__ndarray__"
"""Key that marks a mapping as the wire format of a serialized numpy array."""

_BLOCK_ELEMENTS = 1 << 17
"""Largest number of elements examined per pass. Bounds temporary memory (one boolean per element)."""

_FIRST_BLOCK_ELEMENTS = 1 << 10
"""Number of elements in the first pass. The next ones grow, so an array that is not uniform or layered, which the first cells nearly always show, costs next to nothing to check."""

_BLOCK_GROWTH = 8
"""How many times larger each pass is than the one before it."""

_SPARSE_PROBE_COUNT = 4096
"""Number of randomly picked elements used to guess the fill value of a sparse array."""

_SPARSE_MIN_PROBE_FILL_FRACTION = 0.9
"""Minimum share of the probes the guessed fill value must cover before a full pass is spent verifying it."""

_MAX_SPARSE_CELLS = int(np.iinfo(np.int32).max)
"""Sparse indices are stored as int32, so larger arrays are never encoded as sparse."""

_UNSIGNED_BY_ITEMSIZE: dict[int, type[np.unsignedinteger]] = {
    1: np.uint8,
    2: np.uint16,
    4: np.uint32,
    8: np.uint64,
}

logger = logging.getLogger(__name__)


def _b64_encode(array: AnyArray) -> str:
    """Encodes the raw bytes of `array` (C order) as base64 without copying the array."""
    contiguous = np.ascontiguousarray(array).reshape(-1)
    return base64.b64encode(contiguous.view(np.uint8)).decode("ascii")  # type: ignore[arg-type]


def _b64_decode_flat(text: str, dtype: npt.DTypeLike) -> AnyArray:
    """
    Decodes base64 into a flat, read-only array of `dtype`. No copy is made beyond the decode itself.
    """
    stored_dtype = np.dtype(dtype)
    raw = binascii.a2b_base64(text)
    if len(raw) % stored_dtype.itemsize:
        raise ValueError(
            f"Byte-length {len(raw)} is not a multiple of the item size {stored_dtype.itemsize}"
        )
    return np.frombuffer(raw, dtype=stored_dtype)  # type: ignore[return-value]


def _b64_decode(text: str, dtype: npt.DTypeLike, shape: tuple[int, ...]) -> AnyArray:
    """Decodes base64 into a new, writable array of the given `dtype` and `shape`."""
    stored_dtype = np.dtype(dtype)
    flat = _b64_decode_flat(text=text, dtype=stored_dtype)
    expected = int(np.prod(shape, dtype=np.int64)) if shape else 1
    if flat.size != expected:
        raise ValueError(
            f"Byte-length mismatch. Expected {stored_dtype.itemsize * expected}, got {flat.nbytes}"
        )
    return flat.reshape(shape).copy()


def _as_bits(array: AnyArray) -> BitArray | None:
    """
    Views a C-contiguous array as unsigned integers of the same width.

    Comparing bit patterns is exact: `-0.0` differs from `0.0`, NaN equals NaN with the same
    payload, and no floating point comparison rules get in the way. Returns `None` for item
    sizes that have no unsigned integer counterpart (e.g. 16 byte complex numbers).
    """
    unsigned = _UNSIGNED_BY_ITEMSIZE.get(array.dtype.itemsize)
    if unsigned is None:
        return None
    return array.view(unsigned)


def _split_blocks(count: int, *, item_size: int = 1) -> typing.Iterator[slice]:
    """
    Splits `count` items into consecutive blocks that start small and grow up to the largest size.

    :param count: Number of items, such as cells or rows.
    :param item_size: Number of elements in one item.
    :returns: The blocks, as slices of the items.
    """
    start, elements = 0, _FIRST_BLOCK_ELEMENTS
    while start < count:
        stop = min(start + max(1, elements // item_size), count)
        yield slice(start, stop)
        start = stop
        elements = min(elements * _BLOCK_GROWTH, _BLOCK_ELEMENTS)


def _is_uniform(flat_bits: BitArray, value: Integer) -> bool:
    """Returns True if every element of `flat_bits` equals `value`. Stops at the first mismatch."""
    # The inactive cells of a grid are often its first, so look elsewhere before scanning them
    if flat_bits[-1] != value or flat_bits[flat_bits.size // 2] != value:
        return False
    return all((flat_bits[block] == value).all() for block in _split_blocks(flat_bits.size))


def _matches_reference(bits: BitArray, reference: BitArray, *, axis: int) -> bool:
    """
    Returns True if `bits` equals `reference` broadcast along every axis but `axis`.

    Walks `bits` in blocks of leading rows so the temporary comparison stays small and the
    walk ends at the first block that disagrees.
    """
    rows = bits.shape[0]
    for block in _split_blocks(rows, item_size=bits.size // rows):
        block_reference = reference[block] if axis == 0 else reference
        if not (bits[block] == block_reference).all():
            return False
    return True


def _sniff_layered(array: AnyArray, bits: BitArray) -> tuple[int, AnyArray] | None:
    """
    Returns `(axis, layer_values)` if the array only varies along a single axis, i.e. every
    slice perpendicular to `axis` holds one repeated value. Otherwise returns None.

    At most one axis can qualify for a non-constant array. Constant arrays are handled earlier.
    An axis only qualifies if the layers are at most half of the cells, otherwise the encoding
    would not save anything over dense.
    """
    if array.ndim < 2:
        return None

    for axis in range(array.ndim):
        layer_count = array.shape[axis]
        if layer_count < 2 or layer_count * 2 > array.size:
            continue

        first_of_each_layer = tuple(slice(None) if dim == axis else 0 for dim in range(array.ndim))
        broadcast_shape = tuple(layer_count if dim == axis else 1 for dim in range(array.ndim))
        reference = bits[first_of_each_layer].reshape(broadcast_shape)
        if _matches_reference(bits=bits, reference=reference, axis=axis):
            return axis, np.ascontiguousarray(array[first_of_each_layer])  # type: ignore[return-value]
    return None


@functools.lru_cache(maxsize=8)
def _get_probe_positions(size: int) -> IntArray[OneDimension]:
    """
    Picks the cells that tell whether an array of `size` cells may be sparse.

    They are random, because evenly spaced ones could follow the layout of the grid, but the same
    for each array of a size, which keeps the output reproducible and saves drawing them again for
    every array of a state.
    """
    positions = np.random.default_rng(0).integers(low=0, high=size, size=_SPARSE_PROBE_COUNT)
    positions.flags.writeable = False
    return typing.cast(IntArray[OneDimension], positions)


def _sniff_sparse(
    array: AnyArray,
    bits: BitArray,
    *,
    min_sparse_cells: int = MIN_SPARSE_CELLS,
    sparse_density_threshold: float = SPARSE_DENSITY_THRESHOLD,
) -> tuple[np.generic, IntArray[OneDimension], AnyArray] | None:
    """
    Returns `(fill_value, flat_indices_int32, values)` if the array is sparse, else None.

    The fill value is the most common bit pattern, so the encoding is exact. A few thousand
    random probes guess the fill value and reject dense arrays immediately. A single blocked
    pass then verifies the guess and collects the non-fill indices, giving up as soon as more
    than `sparse_density_threshold` of the cells are not the fill value.
    """
    size = array.size
    if size < min_sparse_cells or size > _MAX_SPARSE_CELLS:
        return None

    flat_bits = bits.reshape(-1)
    probes = flat_bits if size <= _SPARSE_PROBE_COUNT else flat_bits[_get_probe_positions(size)]

    # A value that more than half of the probes have is their median, which takes no full sort
    middle = probes.size // 2
    fill_bits = np.partition(probes, middle)[middle]
    if np.count_nonzero(probes == fill_bits) < _SPARSE_MIN_PROBE_FILL_FRACTION * probes.size:
        return None

    max_non_fill = int(size * sparse_density_threshold)
    index_blocks: list[IntArray[OneDimension]] = []
    non_fill_count = 0
    for start in range(0, size, _BLOCK_ELEMENTS):
        local = np.flatnonzero(flat_bits[start : start + _BLOCK_ELEMENTS] != fill_bits)
        if local.size == 0:
            continue
        non_fill_count += local.size
        if non_fill_count > max_non_fill:
            return None
        index_blocks.append((local + start).astype(np.int32))  # type: ignore[arg-type]

    indices = np.concatenate(index_blocks)
    values = array.reshape(-1)[indices]
    fill_value = fill_bits.reshape(1).view(array.dtype)[0]
    return fill_value, indices, values  # type: ignore[return-value]


def _put_scalar(payload: dict[str, typing.Any], key: str, value: np.generic) -> None:
    """
    Writes a scalar into `payload` under `key`.

    Booleans, integers and finite floats up to 64 bit are stored as plain JSON compatible
    numbers. Everything else (NaN, infinities, complex numbers, long doubles) is stored as
    base64 under `<key>_b64`, because JSON has no faithful representation of them.
    """
    dtype = value.dtype
    if dtype.kind in "biu" or (dtype.kind == "f" and dtype.itemsize <= 8 and np.isfinite(value)):
        payload[key] = value.item()
    else:
        payload[f"{key}_b64"] = _b64_encode(np.asarray(value).reshape(1))  # type: ignore[arg-type]


def _get_scalar(data: typing.Mapping[str, typing.Any], key: str, dtype: np.dtype) -> np.generic:
    """Reads a scalar written by `_put_scalar`. Payloads without `<key>_b64` are the older format."""
    encoded = data.get(f"{key}_b64")
    if encoded is not None:
        return _b64_decode(text=encoded, dtype=dtype, shape=(1,))[0]
    return dtype.type(data[key])


def _compact_payload(
    a: AnyArray,
    *,
    min_sparse_cells: int,
    sparse_density_threshold: float,
) -> dict[str, typing.Any] | None:
    """
    Encodes `a` as `empty`, `scalar`, `layered` or `sparse` if one of them applies, else None.

    `a` must be C-contiguous and free of object/structured dtypes.
    """
    payload: dict[str, typing.Any] = {
        NDARRAY_SENTINEL: True,
        "dtype": a.dtype.str,
        "shape": list(a.shape),
    }

    # Handle empty arrays before any access to elements
    if a.size == 0:
        return {**payload, "encoding": "empty"}

    bits = _as_bits(a)
    if bits is None:
        return None

    flat_bits = bits.reshape(-1)
    if _is_uniform(flat_bits=flat_bits, value=flat_bits[0]):
        payload["encoding"] = "scalar"
        _put_scalar(payload=payload, key="value", value=a.reshape(-1)[0])
        return payload

    layered = _sniff_layered(array=a, bits=bits)
    if layered is not None:
        axis, layer_values = layered
        return {
            **payload,
            "encoding": "layered",
            "axis": axis,
            "data": _b64_encode(layer_values),
        }

    sparse = _sniff_sparse(
        array=a,
        bits=bits,
        min_sparse_cells=min_sparse_cells,
        sparse_density_threshold=sparse_density_threshold,
    )
    if sparse is not None:
        fill_value, indices, values = sparse
        payload["encoding"] = "sparse"
        _put_scalar(payload=payload, key="fill", value=fill_value)
        payload["indices"] = _b64_encode(indices)  # int32 flat indices
        payload["values"] = _b64_encode(values)
        return payload

    return None


def _checked_contiguous(array: npt.ArrayLike) -> AnyArray:
    a = np.asarray(array)
    dtype = a.dtype
    if dtype.hasobject or dtype.names is not None:
        raise TypeError(
            f"Cannot serialize an array of dtype {dtype}. "
            "Object and structured dtypes are not supported."
        )
    return a if a.flags.c_contiguous else np.ascontiguousarray(a)


def serialize_ndarray(
    array: npt.ArrayLike,
    *,
    min_sparse_cells: int = MIN_SPARSE_CELLS,
    sparse_density_threshold: float = SPARSE_DENSITY_THRESHOLD,
) -> dict[str, typing.Any]:
    """
    Serializes a numpy array.

    Tries encodings in order: `scalar` -> `layered` -> `sparse` -> `dense`.
    Falls back to `dense` (base64 raw bytes) when no compression applies.
    All encodings are bit-exact: signed zeros, NaN and infinities survive a round trip.

    Wire format is a dict with `'__ndarray__': True` and an `encoding` key
    so `deserialize_ndarray` can dispatch correctly.

    :param array: The array to serialize.
    :param min_sparse_cells: Arrays with fewer cells are never encoded as sparse.
    :param sparse_density_threshold: Largest share of non-fill cells for an array to be sparse.
    :raises TypeError: For object and structured dtypes, which have no byte representation.
    """
    a = _checked_contiguous(array)
    compact = _compact_payload(
        a,
        min_sparse_cells=min_sparse_cells,
        sparse_density_threshold=sparse_density_threshold,
    )
    if compact is not None:
        return compact

    # Dense fallback
    return {
        NDARRAY_SENTINEL: True,
        "dtype": a.dtype.str,
        "shape": list(a.shape),
        "encoding": "dense",
        "data": _b64_encode(a),
    }


_native_array_min_size: contextvars.ContextVar[Integer | None] = contextvars.ContextVar(
    "bores_serde_native_array_min_size", default=None
)

_NATIVE_DTYPE_KINDS = "biuf"
"""Kinds of dtypes that array-backed stores can hold natively: bool, signed/unsigned int, float."""


@contextmanager
def native_ndarrays(*, min_size: Integer) -> typing.Generator[None, None, None]:
    """
    Within this context `dump_ndarray` hands large dense arrays over as numpy arrays.

    Stores that can keep arrays natively (HDF5, Zarr) dump items inside it. They get the
    array itself, with no base64 text and no copy, so it can be written chunked and
    compressed and read back lazily. Everything else keeps the wire format: arrays smaller
    than `min_size` cells, dtypes the stores cannot hold natively, and arrays that have a
    compact encoding (`empty`, `scalar`, `layered`, `sparse`), which is smaller than any
    chunked dataset.

    The setting is per thread and per async task, so a background I/O thread is not affected
    by what another thread dumps.

    :param min_size: Smallest number of cells for an array to be handed over natively.
    """
    token = _native_array_min_size.set(min_size)
    try:
        yield
    finally:
        _native_array_min_size.reset(token)


def dump_ndarray(
    array: npt.ArrayLike,
    *,
    min_sparse_cells: int = MIN_SPARSE_CELLS,
    sparse_density_threshold: float = SPARSE_DENSITY_THRESHOLD,
) -> dict[str, typing.Any] | AnyArray:
    """
    Dumps a numpy array the way the running `Serializable.dump()` wants it.

    Returns the wire dict of `serialize_ndarray` normally. Inside `native_ndarrays` it
    returns the array itself when that is the better representation (see there).
    """
    min_size = _native_array_min_size.get()
    if min_size is not None:
        a = np.asarray(array)
        if a.size >= min_size and a.dtype.kind in _NATIVE_DTYPE_KINDS and a.dtype.itemsize <= 8:
            compact = _compact_payload(
                _checked_contiguous(a),
                min_sparse_cells=min_sparse_cells,
                sparse_density_threshold=sparse_density_threshold,
            )
            return a if compact is None else compact
    return serialize_ndarray(
        array,
        min_sparse_cells=min_sparse_cells,
        sparse_density_threshold=sparse_density_threshold,
    )


def deserialize_ndarray(
    data: typing.Mapping[str, typing.Any] | typing.Sequence[typing.Any] | AnyArray,
    *,
    dtype: npt.DTypeLike = None,
) -> AnyArray:
    """
    Reconstructs a numpy array from a wire dict produced by `serialize_ndarray`.

    Arrays and plain sequences are accepted as well, so values that a store already holds
    as native arrays pass straight through.
    """
    if isinstance(data, np.ndarray):
        return data.astype(dtype, copy=False) if dtype is not None else data  # type: ignore[return-value]

    if isinstance(data, np.generic):
        return np.asarray(data, dtype=dtype)

    if isinstance(data, (list, tuple)):
        return np.asarray(data, dtype=dtype)

    if not isinstance(data, typing.Mapping):
        raise TypeError(f"Expected dict, list, or ndarray; got {type(data).__name__!r}")

    if not data.get(NDARRAY_SENTINEL, None):  # type: ignore
        raise ValueError("Missing '__ndarray__' sentinel.")

    stored_dtype = check_dtype(data["dtype"], name="ndarray")  # type: ignore
    declared_bytes = check_array_size(
        shape=data["shape"],  # type: ignore
        itemsize=stored_dtype.itemsize,
        name="ndarray",
    )
    shape = tuple(int(length) for length in data["shape"])  # type: ignore
    spend_on_active_entry(declared_bytes, name="ndarray")
    size = math.prod(shape)
    encoding = data.get("encoding", "dense")  # type: ignore # legacy dicts have no encoding key

    if encoding == "empty":
        if size:
            raise ValueError(f"An empty array has no cells; this one declares the shape {shape}")
        array = np.empty(shape, dtype=stored_dtype)

    elif encoding == "scalar":
        fill_value = _get_scalar(data=data, key="value", dtype=stored_dtype)
        array = np.full(shape, fill_value=fill_value, dtype=stored_dtype)

    elif encoding == "layered":
        axis = int(data["axis"])  # type: ignore
        if not 0 <= axis < len(shape):
            raise ValueError(f"Layered payload has the axis {axis} for the shape {shape}")
        layer_count = shape[axis]
        layer_values = _b64_decode(
            text=data["data"],  # type: ignore
            dtype=stored_dtype,
            shape=(layer_count,),
        )
        broadcast_shape = tuple(layer_count if dim == axis else 1 for dim in range(len(shape)))
        array = np.empty(shape, dtype=stored_dtype)
        array[...] = layer_values.reshape(broadcast_shape)

    elif encoding == "sparse":
        fill_value = _get_scalar(data=data, key="fill", dtype=stored_dtype)
        indices = _b64_decode_flat(text=data["indices"], dtype=np.int32)  # type: ignore
        values = _b64_decode_flat(text=data["values"], dtype=stored_dtype)  # type: ignore
        if indices.size != values.size:
            raise ValueError(f"Sparse payload has {indices.size} indices but {values.size} values")
        if indices.size and (indices.min() < 0 or indices.max() >= size):
            raise ValueError("Sparse payload has indices outside of the array")
        array = np.full(shape, fill_value=fill_value, dtype=stored_dtype)
        array.reshape(-1)[indices] = values  # type: ignore[call-arg]

    elif encoding == "dense":
        array = _b64_decode(text=data["data"], dtype=stored_dtype, shape=shape)  # type: ignore

    else:
        raise ValueError(f"Unknown encoding {encoding!r}")

    return array.astype(dtype, copy=False) if dtype is not None else array


def _numpy_default(obj: typing.Any) -> typing.Mapping[str, typing.Any]:
    if isinstance(obj, np.ndarray):
        # Small arrays are stored as JSON list
        if obj.ndim <= 2 and obj.size < 50:
            return {
                "__ndarray__": True,
                "encoding": "list",
                "dtype": str(obj.dtype),
                "shape": obj.shape,
                "data": obj.tolist(),
            }

        # Large arrays are stored as base64
        return {
            "__ndarray__": True,
            "encoding": "base64",
            "dtype": str(obj.dtype),
            "shape": obj.shape,
            "data": base64.b64encode(obj.tobytes()).decode(),
        }

    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _decode_ndarray(obj: typing.Mapping[str, typing.Any]) -> npt.NDArray:
    dtype = check_dtype(obj["dtype"], name="ndarray")
    spend_on_active_entry(
        check_array_size(shape=obj["shape"], itemsize=dtype.itemsize, name="ndarray"),
        name="ndarray",
    )
    shape = tuple(obj["shape"])

    if obj["encoding"] == "list":
        return np.array(obj["data"], dtype=dtype).reshape(shape)

    if obj["encoding"] == "base64":
        raw = base64.b64decode(obj["data"])
        return np.frombuffer(raw, dtype=dtype).reshape(shape)

    raise TypeError(
        "Data for type `np.ndarray` is not deserializable. Data may have been corrupted"
    )


def _walk(obj: typing.Any) -> typing.Any:
    if isinstance(obj, dict):
        if "__ndarray__" in obj:
            return _decode_ndarray(obj)
        return {k: _walk(v) for k, v in obj.items()}

    if isinstance(obj, list):
        return [_walk(v) for v in obj]

    return obj


def safe_json_dumps(data: typing.Any) -> bytes:
    return orjson.dumps(data, default=_numpy_default, option=orjson.OPT_INDENT_2)


def safe_json_loads(data: typing.Any) -> typing.Any:
    return _walk(orjson.loads(data))


def close_iterator(iter: typing.Any) -> None:
    """Closes an iterator if it has a close method."""
    close_method = getattr(iter, "close", None)
    if callable(close_method):
        try:
            close_method()
        except Exception as exc:
            logger.warning(f"Error closing iterator: {exc}", exc_info=True)
