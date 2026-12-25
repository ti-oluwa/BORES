"""A source scan of the kernels: no array held in a tuple is written inside a `prange` body."""

import ast
from pathlib import Path

import pytest

SOURCE_ROOT = Path(__file__).resolve().parent.parent / "src" / "bores"

ALLOWED: frozenset[str] = frozenset()
"""`path:line` of writes that were checked by hand to be safe, as `relative/path.py:line`."""


def is_prange_loop(node: ast.AST) -> bool:
    """Whether `node` is a `for` loop over a call to `prange`."""
    if not isinstance(node, ast.For) or not isinstance(node.iter, ast.Call):
        return False
    function = node.iter.func
    name = function.id if isinstance(function, ast.Name) else getattr(function, "attr", "")
    return name == "prange"


def written_attribute_elements(loop: ast.For) -> list[int]:
    """
    The lines inside `loop` that assign to an element of an attribute, `owner.field[i] = ...`.
    `array.flat[i]` is a view of a local array, not a field, and is not counted.
    """
    lines: list[int] = []
    for node in ast.walk(loop):
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        else:
            continue
        lines.extend(
            node.lineno
            for target in targets
            if isinstance(target, ast.Subscript)
            and isinstance(target.value, ast.Attribute)
            and target.value.attr != "flat"
        )
    return lines


def find_writes() -> list[str]:
    found: list[str] = []
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        relative = path.relative_to(SOURCE_ROOT.parent.parent)
        for loop in (node for node in ast.walk(tree) if is_prange_loop(node)):
            found.extend(
                f"{relative.as_posix()}:{line}"
                for line in written_attribute_elements(loop)  # type: ignore[arg-type]
            )
    return found


class TestParallelLoopsWriteNoAttributeArrays:
    """
    An array that is a field of a `NamedTuple` is not written back from a `prange` body: bind it
    to a local before the loop. (A well pass lost its results this way.)
    """

    def test_no_prange_body_writes_into_an_attribute(self) -> None:
        unexpected = [site for site in find_writes() if site not in ALLOWED]
        assert not unexpected, "write the array to a local first: " + ", ".join(unexpected)

    @pytest.mark.parametrize(
        "source, expected",
        [
            ("for i in prange(n):\n    s.out[i] = 1.0\n", 1),
            ("for i in prange(n):\n    s.out[i] += 1.0\n", 1),
            ("out = s.out\nfor i in prange(n):\n    out[i] = 1.0\n", 0),
            ("for i in prange(n):\n    a.flat[i] = 1.0\n", 0),
            ("for i in range(n):\n    s.out[i] = 1.0\n", 0),
        ],
    )
    def test_the_scan_sees_what_it_should(self, source: str, expected: int) -> None:
        loops = [node for node in ast.walk(ast.parse(source)) if is_prange_loop(node)]
        found = sum(len(written_attribute_elements(loop)) for loop in loops)  # type: ignore[arg-type]
        assert found == expected
