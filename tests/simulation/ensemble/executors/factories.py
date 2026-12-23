"""What the tests of the worker processes share."""

import sys

import pytest

PLENTY = 2**40
"""Bytes no machine of ours has too few of."""

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX signals")

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="needs Windows")
