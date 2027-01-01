"""
Names a package offers, most of them imported only when first asked for.

A package declares each name once, as an import in its `__init__.py`. Names it always has are
imported at the top, and names imported on first use go under `if typing.TYPE_CHECKING:`, which
is what editors and type checkers read:

```python
from bores.thing import always as always

if typing.TYPE_CHECKING:
    from bores.other import later as later
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
```

`export_lazily` reads the same lines and gives the package the `__getattr__`, `__dir__` and
`__all__` that make them work when the program runs. Nothing under `TYPE_CHECKING` is imported
until it is used, so offering more names costs next to nothing at import, and packages that offer
each other's names make no cycle.
"""

import ast
import importlib
import sys
import typing

__all__ = ["export_lazily", "read_exports"]


def read_exports(source: str) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """
    Reads the names a package's `__init__.py` imports.

    :param source: The text of the `__init__.py`.
    :returns: The names imported at the top, and for each name imported under
        `typing.TYPE_CHECKING` the module it comes from and its name there.
    """
    eager: list[str] = []
    lazy: dict[str, tuple[str, str]] = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.ImportFrom):
            if node.module not in (__name__, "exports"):
                eager += [alias.asname or alias.name for alias in node.names]
        elif isinstance(node, ast.If) and getattr(node.test, "attr", None) == "TYPE_CHECKING":
            for statement in node.body:
                if isinstance(statement, ast.ImportFrom) and statement.module:
                    for alias in statement.names:
                        lazy[alias.asname or alias.name] = (statement.module, alias.name)
    return eager, lazy


def export_lazily(
    package: str, private: typing.Collection[str] = ()
) -> tuple[typing.Callable[[str], typing.Any], typing.Callable[[], list[str]], list[str]]:
    """
    Makes the `__getattr__`, `__dir__` and `__all__` of a package that imports names on first use.

    :param package: The package's `__name__`.
    :param private: Imported names the package does not offer, left out of `__all__`.
    :returns: The `__getattr__`, `__dir__` and `__all__` to set on the package.
    :raises ImportError: If the package's source cannot be read.
    """
    spec = sys.modules[package].__spec__
    source = spec.loader.get_source(package)  # type: ignore[union-attr]
    if source is None:
        raise ImportError(f"Cannot read the source of {package!r} for the names it offers.")

    eager, lazy = read_exports(source)
    every = sorted({*eager, *lazy}.difference(private))

    def __getattr__(name: str) -> typing.Any:
        target = lazy.get(name)
        if target is None:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        module, original = target
        value = getattr(importlib.import_module(module), original)
        # Kept on the package, so the next lookup does not come through here
        setattr(sys.modules[package], name, value)
        return value

    def __dir__() -> list[str]:
        return sorted({*vars(sys.modules[package]), *every})

    return __getattr__, __dir__, every
