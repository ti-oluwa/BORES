"""
Atomic reads and writes of `int64` array entries for compiled code, which numba does not offer: what
threads that depend on each other's results use to wait for them.

An entry that several threads use is kept `STRIDE` entries from the next one, so that two of them
never share a cache line.
"""

import platform
import typing

from llvmlite import ir
from numba import types
from numba.extending import intrinsic
from numba.np.arrayobj import make_array

__all__ = ["STRIDE", "fetch_add", "load_acquire", "pause", "store_release"]

STRIDE = 8
"""The entries of an `int64` array that make up one cache line."""

PAUSE_INTRINSIC = (
    "llvm.x86.sse2.pause"
    if platform.machine().lower() in ("x86_64", "amd64", "x86", "i386", "i686")
    else None
)
"""The instruction that tells a processor it is in a wait loop, where there is one to name."""


def get_pointer(
    context: typing.Any,
    builder: typing.Any,
    array_type: typing.Any,
    array: typing.Any,
    index: typing.Any,
) -> typing.Any:
    """The address of an entry of a one-dimensional array, in the code being generated."""
    return builder.gep(make_array(array_type)(context, builder, array).data, [index])


@intrinsic
def fetch_add(typing_context, array, index, value):  # type: ignore[no-untyped-def]
    """Adds `value` to `array[index]` in one step and returns what the entry held before."""

    def generate(context, builder, signature, arguments):  # type: ignore[no-untyped-def]
        pointer = get_pointer(context, builder, signature.args[0], arguments[0], arguments[1])
        return builder.atomic_rmw("add", pointer, arguments[2], "seq_cst")

    return types.int64(array, types.int64, types.int64), generate


@intrinsic
def load_acquire(typing_context, array, index):  # type: ignore[no-untyped-def]
    """
    Reads `array[index]`. What the thread that stored the value wrote before storing it is seen
    after this.
    """

    def generate(context, builder, signature, arguments):  # type: ignore[no-untyped-def]
        pointer = get_pointer(context, builder, signature.args[0], arguments[0], arguments[1])
        return builder.load_atomic(pointer, "acquire", 8)

    return types.int64(array, types.int64), generate


@intrinsic
def store_release(typing_context, array, index, value):  # type: ignore[no-untyped-def]
    """Writes `array[index]`, after everything this thread wrote before it."""

    def generate(context, builder, signature, arguments):  # type: ignore[no-untyped-def]
        pointer = get_pointer(context, builder, signature.args[0], arguments[0], arguments[1])
        builder.store_atomic(arguments[2], pointer, "release", 8)
        return context.get_dummy_value()

    return types.void(array, types.int64, types.int64), generate


@intrinsic
def pause(typing_context):  # type: ignore[no-untyped-def]
    """Waits a few cycles, inside a loop that waits for another thread."""

    def generate(context, builder, signature, arguments):  # type: ignore[no-untyped-def]
        if PAUSE_INTRINSIC is not None:
            function_type = ir.FunctionType(ir.VoidType(), [])
            function = builder.module.declare_intrinsic(PAUSE_INTRINSIC, (), function_type)
            builder.call(function, [])
        return context.get_dummy_value()

    return types.void(), generate
