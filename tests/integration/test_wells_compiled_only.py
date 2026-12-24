"""A run resolves its wells in the compiled pass alone."""

import warnings
from pathlib import Path

import pytest

import bores.simulation.case.run as run_module
from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.simulation.monitoring.history import HistoryObserver
from bores.wells.resolution import engine
from tests.factories import build_many_producers_text

PRODUCERS = 35
"""With the injector, the wells of the deck."""


@pytest.fixture
def many_producers_case(tmp_path: Path) -> SimulationCase:
    path = tmp_path / "many_producers.DATA"
    path.write_text(build_many_producers_text(producers=PRODUCERS), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)


class TestCompiledOnlyRun:
    def test_a_run_of_many_wells_never_resolves_a_well_one_at_a_time(
        self, many_producers_case: SimulationCase, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def refuse(**kwargs: object) -> None:
            raise AssertionError("A run resolved a well one at a time.")

        monkeypatch.setattr(engine, "resolve_well_control", refuse)
        history = HistoryObserver()
        list(many_producers_case.run(observers=[history], display="none"))
        assert history.steps[-1].time == pytest.approx(15.0)


class TestStoppedProducerThroughTwoLayers:
    def test_a_producer_held_to_a_zero_rate_through_two_layers_flows_nothing_in_total(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / "stopped.DATA"
        path.write_text(
            build_many_producers_text(producers=1, oil_rate=0, layers=2, days=15), encoding="utf-8"
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            case = SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)
        row = 0
        totals: list[float] = []
        original = run_module.solve_timestep

        def record(**kwargs: object) -> object:
            result = original(**kwargs)
            if result.converged:
                wells = kwargs["workspace"].wells.workspace
                totals.append(
                    abs(float(wells.surface_oil_rates[row]))
                    + abs(float(wells.surface_water_rates[row]))
                    + abs(float(wells.surface_gas_rates[row]))
                )
            return result

        monkeypatch.setattr(run_module, "solve_timestep", record)
        list(case.run(display="none"))
        assert totals
        assert max(totals) < 1e-6
