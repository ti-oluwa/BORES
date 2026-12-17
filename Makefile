# Extra pytest arguments for any target, e.g. `make test-wells ARGS="-x -k summary"`.
ARGS ?=

PYTEST = uv run pytest tests $(ARGS)

.PHONY: help test test-all test-slow test-only-slow test-unit test-integration \
	test-core test-grids test-reservoir test-blackoil test-wells test-deck test-simulation \
	test-schedule test-timestep test-serde test-correlations lint format check

help:
	@echo "Everything but the slow tests:  make test"
	@echo "Everything, slow included:      make test-all"
	@echo "Only the slow tests:            make test-only-slow"
	@echo "By kind:                        test-unit  test-integration"
	@echo "By package:                     test-core  test-grids  test-reservoir  test-blackoil"
	@echo "                                test-wells  test-deck  test-simulation  test-schedule"
	@echo "                                test-timestep  test-serde  test-correlations"
	@echo "Code quality:                   lint  format  check"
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

# Code quality
lint:
	uv run ruff check src tests

format:
	uv run ruff check src tests --fix
	uv run ruff format src tests

check:
	uv run ruff check src tests
	uv run ruff format --check src tests
