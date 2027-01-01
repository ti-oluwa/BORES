"""Tests for `bores.exports`."""

import importlib
import subprocess
import sys

import pytest

from bores.exports import read_exports

PACKAGES = [
    "bores",
    "bores.blackoil",
    "bores.deck",
    "bores.grids",
    "bores.logs",
    "bores.outputs",
    "bores.reservoir",
    "bores.schedule",
    "bores.serde",
    "bores.serde.stores",
    "bores.simulation",
    "bores.timestep",
    "bores.wells",
]


class TestLazyExports:
    """Every name a package offers is there when asked for."""

    @pytest.mark.parametrize("package", PACKAGES)
    def test_every_name_listed_is_found(self, package: str) -> None:
        module = importlib.import_module(package)
        missing = [name for name in module.__all__ if getattr(module, name, None) is None]
        assert missing == []
        assert set(module.__all__) <= set(dir(module))

    def test_a_name_that_is_not_offered_raises_an_attribute_error(self) -> None:
        module = importlib.import_module("bores.wells")
        with pytest.raises(AttributeError, match="no_such_name"):
            _ = module.no_such_name

    def test_importing_the_package_loads_no_optional_heavy_module(self) -> None:
        program = (
            "import sys\n"
            "import bores\n"
            "print([m for m in ('pyvista', 'gmsh', 'meshio', 'zarr', 'h5py', 'pandas') "
            "if m in sys.modules])"
        )
        printed = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=True
        ).stdout
        assert printed.strip() == "[]"

    def test_importing_everything_loads_no_optional_heavy_module(self) -> None:
        program = (
            "import sys\n"
            "from bores import *\n"
            "print([m for m in ('pyvista', 'gmsh', 'meshio') if m in sys.modules])"
        )
        printed = subprocess.run(
            [sys.executable, "-c", program], capture_output=True, text=True, check=True
        ).stdout
        assert printed.strip() == "[]"


class TestReadExports:
    """The names are read from a package's own import lines."""

    def test_names_under_type_checking_are_the_lazy_ones(self) -> None:
        source = (
            "import typing\n"
            "from a.b import now as now\n"
            "if typing.TYPE_CHECKING:\n"
            "    from c import thing as other\n"
        )
        assert read_exports(source) == (["now"], {"other": ("c", "thing")})
