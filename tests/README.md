# Writing tests for BORES

## Layout

`tests/` mirrors `src/bores/`. The tests for `src/bores/wells/resolution/tubing.py` live in
`tests/wells/resolution/test_tubing.py`. A test module tests the one source module it is named
after. Before adding a file, look for the module's test file and add to it.

- `tests/integration/` holds scenarios that cross modules (a deck loaded into a case, a gas-water
  model). They are marked `integration`. Everything else is a unit test and is marked `unit`.
- `tests/factories.py` holds shared builders and constants (`DATA_DIR`, `SPE1_DECK`, `make_grid`,
  `make_phases`, ...). A package may add its own `factories.py` (`tests/wells/factories.py`).
- `conftest.py` files hold fixtures that several modules use. Tests never import from another
  test module.

## Conventions

- One-line module docstring: ``"""Tests for `bores.wells.state`."""``
- One `class Test<Unit>:` per function, class or behaviour under test, with a short docstring.
- Test names state the behaviour: `test_a_water_reference_adds_pcgw_to_gas_only`.
  Never `test_foo_works`.
- Every test, fixture and helper has type hints, including `-> None`. Use the aliases in
  `bores.types` (`FloatArray`, `IntArray`, `ThreeDimensions`, ...). Do not use `Any`.
- Call functions with keyword arguments. Positional is fine for a single obvious argument.
- Use `@pytest.mark.parametrize` for the same behaviour over several inputs. Do not copy tests.
- Use `tmp_path`, `monkeypatch` and fixtures, never module-level state.

## What to test

Test behaviour: results, errors, warnings, conversions, invariants (conservation, symmetry,
agreement with a finite difference or a closed form). Do not test:

- function signatures, defaults or `__all__` (`inspect.signature`, `hasattr`)
- that a name can be imported
- that a value is an instance of its own class
- the implementation (private attributes, call counts) unless that is the contract

## Markers

Registered in `pyproject.toml` (`--strict-markers`). Package markers (`grids`, `wells`, `deck`,
...) and `unit` are added automatically from the directory. Add by hand:

- `integration` for scenarios (or `pytestmark = pytest.mark.integration` in the module)
- `slow` for tests over a few seconds. They are skipped unless `--run-slow` is given.

```
make test                      # everything except slow
make test-slow                 # including slow
make test-unit | test-integration | test-wells | ...
uv run pytest tests/wells -m "unit and not slow"
```
