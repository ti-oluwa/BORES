"""The same case run in every unit system gives the same physical answer."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.types import UnitSystem
from bores.units import get_conversion_factors
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore

STEPS = 4


def run_steps(unit_system: UnitSystem) -> list[tuple[float, int, np.ndarray, np.ndarray]]:
    deck = DeckFile("data/spe3/SPE3CASE1.DATA", encoding="utf-8", unit_system=UnitSystem.FIELD)
    tubing = homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=deck.unit_system)
    case = SimulationCase.from_deck(
        deck, tubing_performance=tubing, temperature=200.0, unit_system=unit_system
    )
    steps = []
    for index, step in enumerate(case.run(display="none", yield_states=True)):
        state, result = step.state, step.summary
        steps.append((
            float(result.time),
            int(result.newton_iterations),
            np.array(state.reservoir.pressure, copy=True),
            np.array(state.reservoir.water_saturation, copy=True),
        ))
        if index >= STEPS:
            break
    return steps


@pytest.mark.slow
@pytest.mark.integration
class TestSameCaseInEveryUnitSystem:
    @pytest.mark.parametrize("unit_system", [UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI])
    def test_the_steps_the_iterations_and_the_state_match_the_field_run(
        self, unit_system: UnitSystem
    ) -> None:
        factors = get_conversion_factors(UnitSystem.FIELD, unit_system)
        field = run_steps(UnitSystem.FIELD)
        other = run_steps(unit_system)
        assert len(other) == len(field)
        for (field_time, field_iterations, field_pressure, field_water), (
            time,
            iterations,
            pressure,
            water,
        ) in zip(field, other, strict=True):
            assert time == pytest.approx(field_time * factors["time"], rel=1e-9)
            assert iterations == field_iterations
            np.testing.assert_allclose(pressure / factors["pressure"], field_pressure, rtol=1e-5)
            np.testing.assert_allclose(water, field_water, atol=1e-7)
