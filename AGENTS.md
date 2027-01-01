# Working on BORES

BORES is a black-oil reservoir simulation framework (Python 3.10+, numba kernels, attrs).
It is mid-rewrite, so check the README's "Work in progress" section before assuming a feature exists.

## Start here

`.agents/codemap/` is a map of `src/bores`, one file per package (`wells.md` for `src/bores/wells/`,
and so on). Read `.agents/codemap/README.md` first, then the file for the package you are
changing, instead of exploring the source from scratch. When you change a package's public shape,
update its map file in the same change.

`.agents/guides/` holds how-to guides for recurring work. `guides/readme.md` says how the README is
written and updated: read it before touching the README.
`guides/references.md` says how sources are cited (correlations, methods, tables) and where: read it
before adding an algorithm, a correlation or a table.

## Commands

```bash
uv sync                     # set up the environment
make test                   # everything except the slow tests
make test-<package>         # one slice: wells, grids, deck, timestep, core, integration, ...
make test-all               # slow tests included
make test-wells ARGS="-x -k summary"
make check                  # ruff lint and format check
make format                 # ruff fix and format
```

## Code style

- Ruff decides formatting and lint (line length 99). Run `make format` before committing.
- Call functions with keyword arguments unless there is one obvious argument.
- Type every signature. Use the aliases in `bores.types` with their dimension
  (`FloatArray[ThreeDimensions]`), `Number` for quantities that may be int or float, and the
  domain types (`UnitConversionFactors`, `TimerState`, ...). Use `typing.Any` only where a value
  really can be anything, not because the precise type is tedious.
- A method that returns its own instance, or builds one from `cls`, returns
  `typing_extensions.Self`, not the class's name.
- Docstrings use `:param x:` and `:returns:` style.
- Paths: public entry points take `PathOrStr` (a `str` or any path-like), or `TextOrPath` where a
  `str` or `bytes` may also be deck or mesh text. Cast once at the boundary with
  `bores.files.names.to_path`; everything behind it, attributes included, takes `pathlib.Path`.

## Performance

Resilience, fault tolerance, performance and memory efficiency come first. Use arrays and flat
structs where a loop runs every iteration, and dict or list where a name is looked up or the path
runs once. Allocate once and reuse buffers on hot paths. Measure before replacing anything.

## Tests

`tests/` mirrors `src/bores`. Read `tests/README.md` before writing one: layout, naming, what to
test and not to test, and the markers. In short, one `class Test<Unit>` per behaviour under test,
tests named for the behaviour, parametrize instead of copying, and no tests of signatures,
imports or `isinstance` of a class's own type.

## Commits

Commits are authored by the maintainer alone. Do not add `Co-Authored-By` or "generated with"
lines. Commit only when asked.
