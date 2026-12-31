# Writing tests for BORES

## Layout

`tests/` mirrors `src/bores/`. The tests for `src/bores/wells/resolution/tubing/performance.py` live in
`tests/wells/resolution/tubing/test_performance.py`. A test module tests the one source module it is named
after. Before adding a file, look for the module's test file and add to it.

- `tests/integration/` holds scenarios that cross modules (a deck loaded into a case, a gas-water
  model). They are marked `integration`. Everything else is a unit test and is marked `unit`.
- `tests/validation/` holds runs of whole cases against a known answer (Buckley-Leverett so far). They are marked `integration`.
- `tests/factories.py` holds shared builders and constants (`DATA_DIR`, `SPE1_DECK`, `make_grid`,
  `make_phases`, ...). A package may add its own `factories.py` (`tests/wells/factories.py`).
- `conftest.py` files hold fixtures that several modules use. Tests never import from another
  test module.

## Conventions

- One-line module docstring: ``"""Tests for `bores.wells.state`."""``
- One `class Test<Unit>:` per function, class or behaviour under test, with a short docstring.
- Test names state the behaviour: `test_a_water_reference_adds_pcgw_to_gas_only`.
  Never `test_foo_works`.
- Every test, fixture and helper has type hints, including `-> None`. Prefer the specific types:
  the aliases in `bores.types` with their dimension (`FloatArray[ThreeDimensions]`), `Number`
  for a quantity that may be an int or a float, and the domain types (`UnitConversionFactors`,
  `TimerState`, ...). Use `typing.Any` (not `object`) only where the value really can be
  anything, such as a pass-through `**kwargs` or a deliberately wrong argument. Do not reach for
  it just because the precise type is tedious to write.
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

Registered in `pyproject.toml` (`--strict-markers`). `tests/conftest.py` adds these from where a
test lives, so a new test file needs no marker:

| Marker | Applied to |
| --- | --- |
| `grids`, `reservoir`, `blackoil`, `wells`, `deck`, `simulation`, `schedule`, `timestep`, `serde`, `correlations`, `solvers`, `outputs` | every test under the directory of that name |
| `core` | tests directly under `tests/` (constants, units, utils, types, initialization, ...) |
| `integration` | every test under `tests/integration/` |
| `unit` | every test that is not `integration` |

Add by hand:

- `integration` for a test that builds a whole `SimulationCase` from a deck or otherwise spans
  packages, outside `tests/integration/`. Put it on the test or class, or use
  `pytestmark = pytest.mark.integration` for a module.
- `slow` for a test that takes more than a few seconds. It is skipped unless `--run-slow` is given.
- `network` for a test that needs real NFS or SMB mounts and a second machine (`tests/filesystem/test_network.py`).
  It is skipped unless `BORES_NETWORK_DIRECTORIES` is set. Everything that can be faked (a list of mounts, a
  `platform="win32"` argument, a `PermissionError` that is raised twice) is a plain unit test instead.

Run a slice with the Makefile, passing pytest arguments with `ARGS`:

```
make test                          # everything except slow
make test-all                      # slow included
make test-only-slow                # just the slow ones
make test-unit | test-integration
make test-core | test-grids | test-reservoir | test-blackoil | test-wells | test-deck \
     | test-simulation | test-schedule | test-timestep | test-serde | test-correlations | test-solvers | test-outputs
make test-wells ARGS="-x -k summary"
make check                         # ruff check and format --check
```

or combine markers directly: `uv run pytest tests -m "wells and integration"`.

## Network file systems and Windows

`bores.filesystem.mounts`, the retries on Windows and the checks of Windows paths are tested in
`tests/filesystem` and `tests/serde/stores` with made-up mounts and `platform="win32"` arguments, and
run everywhere. What only a real file system shows is in `tests/filesystem/test_network.py`, marked `network`.
`scripts/docker/network/run.sh` starts a server and two privileged clients in Docker, mounts NFS 4, NFS 3,
NFS 3 with `nolock`, SMB and SMB with `nobrl`, and runs `pytest -m network` on the first client, which
starts the processes of "the other machine" on the second over ssh. It loads the `nfsd` and `cifs`
kernel modules on the host (it does not unload them), needs several GB of disk for the image, and removes
its containers, volumes and image when it ends. `BORES_NETWORK_DIRECTORIES` is a comma separated list of
`<directory>:<shared|local>`, and `BORES_NETWORK_PEER` is the command that runs another command on the
second machine. Tests that need Windows use `pytest.mark.skipif(sys.platform != "win32")`.
