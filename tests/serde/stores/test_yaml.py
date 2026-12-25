"""Tests for `bores.serde.stores.yaml`."""

from pathlib import Path

import pytest
import yaml

from bores.errors import StorageError, UnsafeDataError
from bores.serde.stores.yaml import YAMLStore
from tests.serde.factories import Sample, make_sample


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


class TestDeclaredContent:
    """A short file cannot declare a document or an array that no memory holds."""

    def test_a_file_with_aliases_is_refused(self, tmp_path: Path) -> None:
        path = tmp_path / "data.yaml"
        path.write_text("- &a [1, 2, 3]\n- [*a, *a, *a]\n")
        with pytest.raises(UnsafeDataError, match="alias"):
            list(YAMLStore(path).load(Sample))

    def test_a_file_that_a_store_wrote_has_no_alias(self, tmp_path: Path) -> None:
        store = YAMLStore(tmp_path / "data.yaml")
        sample = make_sample(step=0)
        store.dump([sample, sample])
        assert "*" not in (tmp_path / "data.yaml").read_text().replace("**", "")
        assert [item.step for item in store.load(Sample)] == [0, 0]

    @pytest.mark.parametrize(
        ("dtype", "shape"),
        [("<f8", "[100000, 100000, 100000]"), ("|O", "[2]"), ("<f8", "[-1]")],
    )
    def test_an_array_that_declares_too_much_or_is_not_data_is_refused(
        self, tmp_path: Path, dtype: str, shape: str
    ) -> None:
        path = tmp_path / "data.yaml"
        path.write_text(
            f"- !ndarray\n  dtype: '{dtype}'\n  shape: {shape}\n  data: AAAAAAAAAAA=\n"
        )
        with pytest.raises(UnsafeDataError):
            list(YAMLStore(path).load(Sample))
