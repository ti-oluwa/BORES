"""
Array views for compiled code that runs on several threads.

A slice of an array shares the reference count of the array it was cut from, and compiled code
changes that count atomically every time it copies the slice or passes it on. When every thread
slices the same few large arrays, all the threads fight over the same few cache lines and a
parallel loop stops getting faster as threads are added. A view made here has no reference
count, so it costs nothing to copy.
"""

import typing

import numba
from numba.core import cgutils, types
from numba.core.errors import TypingError
from numba.extending import intrinsic

from bores.types import ArrayT, Integer

__all__ = ["UnownedSlice", "as_unowned", "unowned_slice", "unowned_slice_intrinsic"]


@intrinsic
def unowned_slice_intrinsic(typingctx, array, start, stop):
    """
    Compiles `unowned_slice`. Returns the elements `start` up to `stop` of a one-dimensional
    array as a view that has no reference count, so using it never touches the array's own count.

    The view does not keep the array alive. Use it only while the array it was cut from is.

    :param array: A one-dimensional array.
    :param start: Index of the first element.
    :param stop: One past the index of the last element.
    :returns: The view, of the same type as `array`. Nothing is copied.
    """
    if not isinstance(array, types.Array) or array.ndim != 1:
        raise TypingError("`unowned_slice` takes a one-dimensional array.")
    signature = array(array, types.intp, types.intp)

    def codegen(context, builder, signature, args):
        array_value, start_value, stop_value = args
        source = context.make_array(array)(context, builder, value=array_value)
        view = context.make_array(array)(context, builder)
        itemsize = context.get_abi_sizeof(context.get_data_type(array.dtype))
        intp = context.get_value_type(types.intp)
        context.populate_array(
            view,
            data=builder.gep(source.data, [start_value], inbounds=True),
            shape=cgutils.pack_array(builder, [builder.sub(stop_value, start_value)], intp),
            strides=cgutils.pack_array(builder, [intp(itemsize)], intp),
            itemsize=intp(itemsize),
            meminfo=None,
        )
        return view._getvalue()

    return signature, codegen


class UnownedSlice(typing.Protocol):
    """The call signature of `unowned_slice`, for type checkers."""

    def __call__(self, array: ArrayT, start: Integer, stop: Integer) -> ArrayT:
        """
        Returns the elements `start` up to `stop` of a one-dimensional array as a view that has
        no reference count, so using it never touches the array's own count.

        The view does not keep the array alive. Use it only while the array it was cut from is.

        :param array: A one-dimensional array.
        :param start: Index of the first element.
        :param stop: One past the index of the last element.
        :returns: The view, of the same type as `array`. Nothing is copied.
        """
        ...


unowned_slice = typing.cast(UnownedSlice, unowned_slice_intrinsic)


@numba.njit(cache=True)
def as_unowned(array: ArrayT) -> ArrayT:
    """
    Returns a view of the whole of a one-dimensional array that has no reference count. Any slice
    of that view has none either, so compiled code that only ever sees the view never changes the
    array's count.

    The view does not keep the array alive. Use it only while the array is.

    :param array: A one-dimensional array.
    :returns: The view, of the same type as `array`. Nothing is copied.
    """
    return unowned_slice(array=array, start=0, stop=len(array))
