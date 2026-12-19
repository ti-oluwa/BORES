"""Tests for `bores.serde.stores.yaml`."""

from pathlib import Path

import pytest
import yaml

from bores.errors import StorageError
from bores.serde.stores.yaml import YAMLStore
from tests.serde.factories import Sample


class TestLoading:
    """A YAML file is data, so tags that would run code are refused."""

    def test_python_tags_are_rejected(self, tmp_path: Path) -> None:
        path = tmp_path / "data.yaml"
        path.write_text("- !!python/object/apply:os.getcwd []\n")
        with pytest.raises(StorageError):
            list(YAMLStore(path).load(Sample))

    def test_the_store_leaves_the_global_yaml_loaders_alone(self, tmp_path: Path) -> None:
        YAMLStore(tmp_path / "data.yaml")
        assert "!ndarray" not in yaml.Loader.yaml_constructors
        assert "!ndarray" not in yaml.FullLoader.yaml_constructors
