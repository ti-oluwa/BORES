"""The formats of the structured files of a results directory: JSON, TOML and YAML."""

import json
import typing
from importlib import import_module
from pathlib import Path

from bores.errors import ValidationError
from bores.types import Integer

__all__ = [
    "FORMAT_EXTENSIONS",
    "MAXIMUM_NESTING_DEPTH",
    "check_format",
    "drop_none",
    "get_format",
    "load_data",
]

FORMAT_EXTENSIONS: dict[str, str] = {
    ".json": "json",
    ".toml": "toml",
    ".yaml": "yaml",
    ".yml": "yaml",
}
"""The format of a file by its extension, in lower case. It is the only thing that chooses one."""

MAXIMUM_NESTING_DEPTH: Integer = 100
"""Most levels of tables or lists inside each other in a TOML or YAML file that are read. The files
of a results directory are a few levels deep. JSON is bounded by the interpreter's recursion limit."""

_EXTRAS: dict[str, tuple[str, ...]] = {"yaml": ("yaml",), "toml": ("tomli_w",)}
"""The modules a format needs besides the standard library, by format. Reading TOML needs `tomli`
too before Python 3.11, which has `tomllib`."""

_PLAIN_TYPES = (str, int, float, bool, type(None))
"""What a TOML or YAML file may hold apart from tables and lists. Dates and times, sets and bytes,
which these formats have and JSON has not, are refused."""


def get_format(*, name: str, setting: str) -> str:
    """
    :param name: A file name.
    :param setting: The setting that holds it, for the message.
    :returns: Its format, `"json"`, `"toml"` or `"yaml"`, by its extension.
    :raises ValidationError: If the extension is none of `FORMAT_EXTENSIONS`.
    """
    try:
        return FORMAT_EXTENSIONS[Path(name).suffix.lower()]
    except KeyError:
        raise ValidationError(
            f"`{setting}` must end in one of {sorted(FORMAT_EXTENSIONS)}, which chooses the "
            f"format of the file, but is {name!r}."
        ) from None


def _import_toml_reader() -> typing.Any:
    """:returns: The module that reads TOML: `tomllib`, or `tomli` before Python 3.11."""
    try:
        return import_module("tomllib")
    except ImportError:
        return import_module("tomli")


def check_format(*, name: str, setting: str) -> str:
    """
    Checks that what a file name asks for can be done, so that a missing package is known before
    the first member runs and not when the first file is written.

    :param name: A file name.
    :param setting: The setting that holds it, for the message.
    :returns: Its format.
    :raises ValidationError: If the extension is none of `FORMAT_EXTENSIONS`, or the format needs a
        package that is not installed: PyYAML for YAML, `tomli-w` for TOML, and `tomli` besides
        before Python 3.11. The message names the extra that installs them.
    """
    kind = get_format(name=name, setting=setting)
    try:
        for module in _EXTRAS.get(kind, ()):
            import_module(module)
        if kind == "toml":
            _import_toml_reader()
    except ImportError as error:
        raise ValidationError(
            f"`{setting}` is {name!r}, a {kind.upper()} file, which needs {error.name!r}: "
            f"install it with `pip install bores-framework[{kind}]`."
        ) from error
    return kind


def drop_none(value: typing.Any, *, name: str = "value") -> typing.Any:
    """
    Removes what a format without null cannot hold: the keys whose value is `None`, at any depth. A
    reader takes a key that is missing as `None`.

    :param value: Tables (dicts), lists and plain values.
    :param name: What it is called, for the message.
    :returns: A copy without them.
    :raises ValueError: If a list holds `None`, which cannot be left out without moving the rest.
    """
    if isinstance(value, dict):
        return {
            key: drop_none(item, name=f"{name}[{key!r}]")
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, (list, tuple)):
        if any(item is None for item in value):
            raise ValueError(f"{name} is a list with a null, which TOML cannot hold")
        return [drop_none(item, name=f"{name}[{position}]") for position, item in enumerate(value)]
    return value


def _check_plain(value: typing.Any, *, name: str) -> None:
    """
    Checks that a loaded TOML or YAML document holds only tables with text keys, lists and plain
    values, and is not nested too deeply. Nothing recurses, so the check cannot overflow the stack.

    :raises ValueError: If it holds anything else, or is nested over `MAXIMUM_NESTING_DEPTH`.
    """
    pending: list[tuple[typing.Any, int]] = [(value, 1)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, dict):
            children: typing.Iterable[typing.Any] = item.values()
            if not all(isinstance(key, str) for key in item):
                raise ValueError(f"{name} has a key that is not text")
        elif isinstance(item, list):
            children = item
        elif isinstance(item, _PLAIN_TYPES):
            continue
        else:
            raise ValueError(f"{name} holds a {type(item).__name__}, which a result file does not")
        if depth > MAXIMUM_NESTING_DEPTH:
            raise ValueError(f"{name} is nested more than {MAXIMUM_NESTING_DEPTH} levels deep")
        pending.extend((child, depth + 1) for child in children)


def load_data(*, content: bytes, name: str) -> typing.Any:
    """
    Reads data written in the format of a file name, which may be damaged or written by someone
    else.

    :param content: The bytes of the file.
    :param name: The name of the file, whose extension chooses the format, and which the messages
        name.
    :returns: What it holds. A key that a TOML file leaves out for its `None` is missing.
    :raises ValueError: If it is not of the format, holds a value a result file does not, or is
        nested too deeply to be read.
    :raises UnsafeDataError: If a YAML file has an alias or is nested over
        `MAXIMUM_NESTING_DEPTH` levels. A YAML tag that runs code is not understood, and is a
        `ValueError`.
    """
    kind = get_format(name=name, setting="file name")
    try:
        if kind == "json":
            return json.loads(content)
        if kind == "yaml":
            import yaml

            from bores.serde.stores.yaml import refuse_aliases

            loader: typing.Any = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
            try:
                refuse_aliases(content, name=name, maximum_depth=MAXIMUM_NESTING_DEPTH)
                value = yaml.load(content, Loader=loader)
            except yaml.YAMLError as error:
                raise ValueError(f"{name} is not YAML it can read: {error}") from error
        else:
            value = _import_toml_reader().loads(content.decode("utf-8"))
    except RecursionError as error:
        raise ValueError(f"{name} is nested too deeply to be read") from error
    if kind != "json":
        _check_plain(value, name=name)
    return value
