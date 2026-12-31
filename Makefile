# Extra pytest arguments for any target, e.g. `make test-wells ARGS="-x -k summary"`.
ARGS ?=

PYTEST = uv run pytest tests $(ARGS)

.PHONY: help test test-all test-slow test-only-slow test-unit test-integration \
	test-core test-grids test-reservoir test-blackoil test-wells test-deck test-simulation \
	test-schedule test-timestep test-serde test-correlations test-solvers test-outputs test-elementwise lint format check typecheck ci \
	sync lock build docs docs-serve clean clean-numba clean-build clean-caches distclean

help:
	@echo "Everything but the slow tests:  make test"
	@echo "Everything, slow included:      make test-all"
	@echo "Only the slow tests:            make test-only-slow"
	@echo "By kind:                        test-unit  test-integration"
	@echo "By package:                     test-core  test-grids  test-reservoir  test-blackoil"
	@echo "                                test-wells  test-deck  test-simulation  test-schedule"
	@echo "                                test-timestep  test-serde  test-correlations  test-solvers  test-outputs  test-elementwise"
	@echo "Code quality:                   lint  format  check  typecheck  ci"
	@echo "Environment:                    sync  lock"
	@echo "Packaging and docs:             build  docs  docs-serve"
	@echo "Cleaning:                       clean  clean-numba  clean-build  clean-caches  distclean"
	@echo "Pass pytest arguments with ARGS=\"...\"."

# Running
test:
	$(PYTEST)

test-all test-slow:
	$(PYTEST) --run-slow

test-only-slow:
	$(PYTEST) --run-slow -m slow

# By kind
test-unit:
	$(PYTEST) -m unit

test-integration:
	$(PYTEST) -m integration

# By package, mirroring `src/bores`. `core` is the top-level modules (constants, units, utils, ...).
test-core:
	$(PYTEST) -m core

test-grids:
	$(PYTEST) -m grids

test-reservoir:
	$(PYTEST) -m reservoir

test-blackoil:
	$(PYTEST) -m blackoil

test-wells:
	$(PYTEST) -m wells

test-deck:
	$(PYTEST) -m deck

test-simulation:
	$(PYTEST) -m simulation

test-schedule:
	$(PYTEST) -m schedule

test-timestep:
	$(PYTEST) -m timestep

test-serde:
	$(PYTEST) -m serde

test-correlations:
	$(PYTEST) -m correlations

test-solvers:
	$(PYTEST) -m solvers

test-outputs:
	$(PYTEST) -m outputs

test-elementwise:
	uv run pytest tests/test_elementwise.py $(ARGS)

# Code quality
lint:
	uv run ruff check src tests

format:
	uv run ruff check src tests --fix
	uv run ruff format src tests

check:
	uv run ruff check src tests
	uv run ruff format --check src tests

typecheck:
	uv run ty check src

# What the CI runs, so a green `make ci` means a green pull request
ci: check test

# Environment
sync:
	uv sync

lock:
	uv lock

# Packaging and documentation
build:
	uv build

docs:
	uv run --group docs zensical build --clean

docs-serve:
	uv run --group docs zensical serve

# Cleaning. `clean` removes what a run or a build leaves behind; it keeps the virtual
# environment. Compiled numba kernels are cleaned apart (`clean-numba`) because they are slow to
# rebuild and only need deleting after a kernel's inlined helpers change; numba keeps them in
# `__pycache__`, so `clean-caches` removes the bytecode files and leaves them alone.
clean: clean-caches clean-build

clean-caches:
	find . -type d \( -name .pytest_cache -o -name .ruff_cache -o -name .mypy_cache \
		-o -name .ipynb_checkpoints \) -not -path "./.venv/*" -prune -exec rm -rf {} +
	find . -type f -name "*.py[co]" -not -path "./.venv/*" -delete
	find . -type d -name __pycache__ -empty -not -path "./.venv/*" -delete
	rm -f .coverage coverage.xml
	rm -rf htmlcov

clean-build:
	rm -rf build dist site wheels
	find . -type d -name "*.egg-info" -not -path "./.venv/*" -prune -exec rm -rf {} +

clean-numba:
	find src -type f \( -name "*.nbi" -o -name "*.nbc" \) -delete

# Everything `clean` removes, the compiled kernels, and the virtual environment
distclean: clean clean-numba
	rm -rf .venv
