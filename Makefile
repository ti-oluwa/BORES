.PHONY: test test-slow test-unit test-integration test-wells test-grids test-deck test-blackoil

test:
	uv run pytest tests

test-slow:
	uv run pytest tests --run-slow

test-unit:
	uv run pytest tests -m unit

test-integration:
	uv run pytest tests -m integration

test-wells:
	uv run pytest tests -m wells

test-grids:
	uv run pytest tests -m grids

test-deck:
	uv run pytest tests -m deck

test-blackoil:
	uv run pytest tests -m blackoil
