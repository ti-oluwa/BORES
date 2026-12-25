"""Tests for the JSON, TOML and YAML formats of `bores.simulation.ensemble.results`."""

import builtins
import enum
import sys
import typing
from pathlib import Path

import numpy as np
import pytest

from bores.errors import UnsafeDataError, ValidationError
from bores.simulation.case.results import RunSummary
from bores.simulation.ensemble.base import Ensemble
from bores.simulation.ensemble.members import DeckMember, Member
from bores.simulation.ensemble.results.base import MemberResult
from bores.simulation.ensemble.results.directory import ResultsDirectory
from bores.simulation.ensemble.results.files import (
    EnsembleOutput,
    ResultFiles,
    dump_data,
    dump_report,
    read_data,
)
from bores.simulation.ensemble.results.formats import (
    MAXIMUM_NESTING_DEPTH,
    drop_none,
    get_format,
    load_data,
)
from bores.simulation.ensemble.scheduler import MemberState

FORMATS = {
    "json": "manifest.json",
    "yaml": "manifest.yaml",
    "yml": "manifest.yml",
    "toml": "manifest.toml",
}
"""A file name of each format, by the id of its test."""


def require_toml_reader() -> None:
    """Skips the test if no package reads TOML."""
    pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")


def require(name: str) -> None:
    """Skips the test if the package a format needs is not installed."""
    pytest.importorskip("yaml" if name in ("yaml", "yml") else "tomli_w")
    if name == "toml":
        pytest.importorskip("tomllib" if sys.version_info >= (3, 11) else "tomli")


class Colour(enum.Enum):
    RED = "red"


DOCUMENT: dict[str, typing.Any] = {
    "format": 2,
    "name": "study",
    "members": ["a", "b"],
    "files": {"result": "summary.json", "report": "report.json"},
    "wall_time": 1.5e-7,
    "ratio": 3.0,
    "flag": True,
    "text": "multi\nline: with 'quotes' and 1e5",
    "numeric text": "123",
    "empty": [],
}


class TestGetFormat:
    """The extension of a file name is the only thing that chooses its format."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("a.json", "json"),
            ("a.JSON", "json"),
            ("a.toml", "toml"),
            ("a.yaml", "yaml"),
            ("a.yml", "yaml"),
        ],
    )
    def test_the_extension_gives_the_format(self, name: str, expected: str) -> None:
        assert get_format(name=name, setting="x") == expected

    @pytest.mark.parametrize("name", ["a", "a.txt", "a.xml", "a.json.bak", "toml"])
    def test_another_extension_is_refused_with_the_setting_named(self, name: str) -> None:
        with pytest.raises(ValidationError, match="`manifest_file` must end in"):
            get_format(name=name, setting="manifest_file")


class TestDumpAndLoad:
    """The same data comes back from each format."""

    @pytest.mark.parametrize("fmt", list(FORMATS))
    def test_a_document_comes_back_equal(self, fmt: str) -> None:
        require(fmt)
        content = dump_data(value=DOCUMENT, name=FORMATS[fmt])
        assert load_data(content=content, name=FORMATS[fmt]) == DOCUMENT

    @pytest.mark.parametrize("fmt", ["yaml", "toml"])
    def test_it_equals_what_json_gives(self, fmt: str) -> None:
        require(fmt)
        as_json = load_data(content=dump_data(value=DOCUMENT, name="a.json"), name="a.json")
        other = load_data(content=dump_data(value=DOCUMENT, name=FORMATS[fmt]), name=FORMATS[fmt])
        assert other == as_json

    @pytest.mark.parametrize("fmt", list(FORMATS))
    def test_numpy_values_paths_enums_and_tuples_are_written_as_plain_ones(
        self, fmt: str, tmp_path: Path
    ) -> None:
        require(fmt)
        value = {
            "count": np.int64(3),
            "ratio": np.float64(0.25),
            "values": np.array([1.0, 2.0]),
            "path": tmp_path,
            "colour": Colour.RED,
            "pair": (1, 2),
            1: "integer key",
        }
        content = dump_data(value=value, name=FORMATS[fmt])
        assert load_data(content=content, name=FORMATS[fmt]) == {
            "count": 3,
            "ratio": 0.25,
            "values": [1.0, 2.0],
            "path": str(tmp_path),
            "colour": "red",
            "pair": [1, 2],
            "1": "integer key",
        }

    @pytest.mark.parametrize("fmt", ["json", "yaml", "toml"])
    def test_a_report_is_written_in_the_format_of_its_name(self, fmt: str) -> None:
        require(fmt)
        name = f"report.{fmt}"
        content = dump_report(value=DOCUMENT, name=name)
        assert load_data(content=content, name=name) == DOCUMENT


class TestNoneInToml:
    """TOML has no null, so a key that holds `None` is left out and is missing when read."""

    def test_keys_with_none_are_dropped_at_any_depth(self) -> None:
        value = {"a": None, "b": {"c": None, "d": 1}, "e": [{"f": None, "g": 2}]}
        assert drop_none(value) == {"b": {"d": 1}, "e": [{"g": 2}]}

    def test_a_list_with_none_is_refused_since_the_rest_would_move(self) -> None:
        with pytest.raises(ValueError, match=r"value\['a'\] is a list with a null"):
            drop_none({"a": [1, None]})

    def test_a_document_with_none_is_written_and_read_back_without_the_key(self) -> None:
        pytest.importorskip("tomli_w")
        content = dump_data(value={"reason": None, "kept": 1, "inner": {"x": None}}, name="a.toml")
        assert b"None" not in content
        assert load_data(content=content, name="a.toml") == {"kept": 1, "inner": {}}

    @pytest.mark.parametrize("fmt", ["json", "yaml"])
    def test_json_and_yaml_keep_none(self, fmt: str) -> None:
        require(fmt)
        content = dump_data(value={"reason": None}, name=FORMATS[fmt])
        assert load_data(content=content, name=FORMATS[fmt]) == {"reason": None}


class TestMissingPackage:
    """A format whose package is missing is refused when the output is made, naming the extra."""

    @pytest.mark.parametrize(
        ("fmt", "module", "extra"),
        [("yaml", "yaml", "yaml"), ("toml", "tomli_w", "toml")],
    )
    def test_the_output_is_refused_naming_the_extra(
        self, monkeypatch: pytest.MonkeyPatch, fmt: str, module: str, extra: str
    ) -> None:
        monkeypatch.setitem(sys.modules, module, None)
        with pytest.raises(ValidationError, match=rf"`manifest_file`.*{module}.*\[{extra}\]"):
            EnsembleOutput(manifest_file=FORMATS[fmt])

    def test_the_toml_reader_is_needed_as_well(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pytest.importorskip("tomli_w")
        real_import = builtins.__import__
        monkeypatch.setitem(sys.modules, "tomllib", None)
        monkeypatch.setitem(sys.modules, "tomli", None)
        with pytest.raises(ValidationError, match=r"\[toml\]"):
            ResultFiles(result="summary.toml")
        assert builtins.__import__ is real_import

    @pytest.mark.parametrize("setting", ["manifest_file", "result_file", "report_file"])
    def test_every_structured_file_is_checked(
        self, monkeypatch: pytest.MonkeyPatch, setting: str
    ) -> None:
        monkeypatch.setitem(sys.modules, "yaml", None)
        names = {"manifest_file": "m.json", "result_file": "r.json", "report_file": "p.json"}
        with pytest.raises(ValidationError, match=setting):
            EnsembleOutput(**{**names, setting: "x.yaml"})

    def test_json_needs_nothing(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(sys.modules, "yaml", None)
        monkeypatch.setitem(sys.modules, "tomli_w", None)
        EnsembleOutput()

    def test_the_history_stays_json_lines_whatever_its_name(self) -> None:
        assert EnsembleOutput(history_file="steps.jsonl").history_file == "steps.jsonl"

    def test_another_extension_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="must end in"):
            EnsembleOutput(manifest_file="manifest.xml")


class TestHostileFiles:
    """A TOML or YAML file of a results directory may be written by someone else."""

    @pytest.mark.parametrize(
        "text",
        [
            "a: !!python/object/apply:os.getcwd []\n",
            "a: !!python/name:os.system\n",
            "a: !!binary aGVsbG8=\n",
            "a: !!set {x}\n",
            "a: 2020-01-01\n",
            "1: a\n",
        ],
        ids=["object", "name", "bytes", "set", "date", "integer key"],
    )
    def test_yaml_that_is_not_plain_data_is_refused(self, text: str) -> None:
        pytest.importorskip("yaml")
        with pytest.raises(ValueError):
            load_data(content=text.encode(), name="a.yaml")

    def test_an_alias_bomb_is_refused_unread(self) -> None:
        pytest.importorskip("yaml")
        lines = ["a: &a0 [x, x, x, x, x, x, x, x, x]"]
        lines += [f"b{i}: &a{i + 1} [{', '.join([f'*a{i}'] * 9)}]" for i in range(30)]
        with pytest.raises(UnsafeDataError, match="alias"):
            load_data(content="\n".join(lines).encode(), name="a.yaml")

    def test_a_plain_alias_is_refused(self) -> None:
        pytest.importorskip("yaml")
        with pytest.raises(UnsafeDataError, match="alias"):
            load_data(content=b"a: &x 1\nb: *x\n", name="a.yml")

    def test_yaml_nested_too_deeply_is_refused_without_recursing(self) -> None:
        pytest.importorskip("yaml")
        depth = MAXIMUM_NESTING_DEPTH + 1
        with pytest.raises(UnsafeDataError, match="nested more than"):
            load_data(content=("[" * depth + "]" * depth).encode(), name="a.yaml")

    def test_yaml_that_is_not_yaml_is_refused(self) -> None:
        pytest.importorskip("yaml")
        with pytest.raises(ValueError, match="not YAML"):
            load_data(content=b"a: [1, 2\nb: }", name="a.yaml")

    def test_yaml_with_two_documents_is_refused(self) -> None:
        pytest.importorskip("yaml")
        with pytest.raises(ValueError):
            load_data(content=b"a: 1\n---\nb: 2\n", name="a.yaml")

    def test_toml_with_a_date_is_refused(self) -> None:
        require_toml_reader()
        with pytest.raises(ValueError, match="holds a date"):
            load_data(content=b"a = 2020-01-01\n", name="a.toml")

    def test_toml_that_is_not_toml_is_refused(self) -> None:
        require_toml_reader()
        with pytest.raises(ValueError):
            load_data(content=b"a = = 1", name="a.toml")

    def test_toml_nested_too_deeply_is_refused(self) -> None:
        require_toml_reader()
        depth = 20_000
        with pytest.raises(ValueError, match="nested"):
            load_data(content=("a = " + "[" * depth + "]" * depth).encode(), name="a.toml")

    @pytest.mark.parametrize("name", ["a.yaml", "a.toml"])
    def test_a_file_over_the_size_limit_is_refused_before_it_is_parsed(
        self, name: str, tmp_path: Path
    ) -> None:
        path = tmp_path / name
        path.write_text("a: " + "x" * 200 + "\n")
        with pytest.raises(ValueError, match="over the"):
            read_data(path=path, maximum_bytes=100)

    def test_a_link_is_refused(self, tmp_path: Path) -> None:
        (tmp_path / "real.yaml").write_text("a: 1\n")
        (tmp_path / "link.yaml").symlink_to(tmp_path / "real.yaml")
        with pytest.raises(ValueError, match="symbolic link"):
            read_data(path=tmp_path / "link.yaml", maximum_bytes=100)

    @pytest.mark.parametrize("fmt", ["yaml", "toml"])
    def test_a_file_is_read_by_its_extension(self, fmt: str, tmp_path: Path) -> None:
        require(fmt)
        path = tmp_path / FORMATS[fmt]
        path.write_bytes(dump_data(value=DOCUMENT, name=path.name))
        assert read_data(path=path, maximum_bytes=10**6) == DOCUMENT


def make_directory(
    path: Path, *, output: dict[str, typing.Any]
) -> tuple[ResultsDirectory, Member]:
    ensemble = Ensemble(
        [DeckMember(deck="x.DATA", changes={"title": "a"})],
        name="study",
        output=EnsembleOutput(directory=path, **output),
    )
    return ResultsDirectory(output=ensemble.output, ensemble=ensemble), ensemble.members[0]


class TestResultsDirectoryFormats:
    """The manifest and the result of a member are written, and resumed, in the format named."""

    @pytest.mark.parametrize("fmt", list(FORMATS))
    def test_the_files_are_written_in_the_format_and_a_resume_reads_them(
        self, fmt: str, tmp_path: Path
    ) -> None:
        require(fmt)
        names = {
            "manifest_file": FORMATS[fmt],
            "result_file": FORMATS[fmt].replace("manifest", "summary"),
            "report_file": FORMATS[fmt].replace("manifest", "report"),
        }
        storage, _ = make_directory(tmp_path, output=names)
        storage.write_manifest()
        storage.write_result(
            result=MemberResult(
                id="0",
                status=MemberState.FINISHED,
                summary=RunSummary(steps=3, time=2.5),
                directory=storage.get_member_directory("0"),
                warnings=("careful",),
            )
        )
        storage.release()

        manifest = read_data(path=tmp_path / names["manifest_file"], maximum_bytes=10**6)
        assert manifest["name"] == "study"
        assert manifest["files"]["result"] == names["result_file"]
        assert (tmp_path / "members" / "0" / names["result_file"]).exists()

        # The result names only the manifest. The rest is in it.
        storage, member = make_directory(
            tmp_path, output={"manifest_file": names["manifest_file"], "resume": True}
        )
        try:
            result = storage.read_finished(member=member, metrics=())
        finally:
            storage.release()
        assert result is not None and result.resumed
        assert result.summary == RunSummary(steps=3, time=2.5)
        assert result.warnings == ("careful",)
        assert result.reason is None
        assert result.files.result == names["result_file"]

    @pytest.mark.parametrize("fmt", ["yaml", "toml"])
    def test_the_manifest_and_result_hold_what_the_json_ones_do(
        self, fmt: str, tmp_path: Path
    ) -> None:
        require(fmt)
        contents = {}
        for kind in ("json", fmt):
            directory = tmp_path / kind
            names = {
                "manifest_file": f"manifest.{kind}",
                "result_file": f"summary.{kind}",
                "report_file": f"report.{kind}",
            }
            storage, _ = make_directory(directory, output=names)
            storage.write_manifest()
            storage.write_result(
                result=MemberResult(
                    id="0",
                    status=MemberState.FINISHED,
                    summary=RunSummary(steps=3),
                    directory=storage.get_member_directory("0"),
                )
            )
            storage.release()
            contents[kind] = (
                read_data(path=directory / names["manifest_file"], maximum_bytes=10**6),
                read_data(
                    path=directory / "members" / "0" / names["result_file"], maximum_bytes=10**6
                ),
            )

        # The names of the files differ by their extension, so they are left out
        (json_manifest, json_result), (manifest, result) = contents["json"], contents[fmt]
        json_manifest.pop("files"), manifest.pop("files")
        keep = drop_none if fmt == "toml" else (lambda value: value)
        assert manifest == keep(json_manifest)
        assert result == keep(json_result)

    def test_a_manifest_of_another_format_marks_the_directory_as_used(
        self, tmp_path: Path
    ) -> None:
        require("yaml")
        storage, _ = make_directory(tmp_path, output={"manifest_file": "manifest.yaml"})
        storage.write_manifest()
        storage.release()
        with pytest.raises(ValidationError, match="resume=True"):
            make_directory(tmp_path, output={"manifest_file": "manifest.json"})

    @pytest.mark.parametrize("fmt", ["yaml", "toml"])
    def test_a_hostile_result_file_is_not_resumed(self, fmt: str, tmp_path: Path) -> None:
        require(fmt)
        names = {"manifest_file": FORMATS[fmt], "result_file": f"summary.{fmt}"}
        storage, member = make_directory(tmp_path, output=names)
        storage.write_manifest()
        storage.release()
        member_directory = tmp_path / "members" / "0"
        member_directory.mkdir(parents=True)
        (member_directory / f"summary.{fmt}").write_text(
            "format: &a 1\nstatus: *a\n" if fmt == "yaml" else "status = 2020-01-01\n"
        )
        storage, member = make_directory(tmp_path, output={**names, "resume": True})
        try:
            if fmt == "yaml":
                with pytest.raises(UnsafeDataError, match="alias"):
                    storage.read_finished(member=member, metrics=())
            else:
                assert storage.read_finished(member=member, metrics=()) is None
        finally:
            storage.release()
