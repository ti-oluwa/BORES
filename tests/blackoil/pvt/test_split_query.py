"""Tests for the fused read of a live phase across its saturated and undersaturated regimes."""

import numpy as np
import pytest

from tests.blackoil.pvt.test_state_derivatives import load_tables
from tests.factories import SPE1_DECK, SPE3_DECK


@pytest.mark.integration
class TestFusedSplitQuery:
    @pytest.fixture(scope="class", params=["oil", "gas"])
    def phase_tables(self, request):
        deck = SPE1_DECK if request.param == "oil" else SPE3_DECK
        return request.param, load_tables(deck, phase=request.param)

    @pytest.mark.parametrize("name", ["formation_volume_factor", "viscosity"])
    @pytest.mark.parametrize("derivative", [False, True])
    @pytest.mark.parametrize("imposed", [False, True])
    @pytest.mark.parametrize("count", [97, 5000])
    def test_it_gives_what_the_masked_read_gives(
        self, phase_tables, name: str, derivative: bool, imposed: bool, count: int
    ) -> None:
        phase, table = phase_tables
        random = np.random.default_rng(5)
        pressures = np.asarray(table._data.pressures)
        temperature = np.full(count, float(np.asarray(table._data.temperatures)[0]))
        pressure = random.uniform(pressures[0], pressures[-1], count)
        axis = np.asarray(
            table._data.solution_gas_to_oil_ratios
            if phase == "oil"
            else table._data.vaporized_oil_ratios
        )
        state = random.uniform(axis[0], axis[-1], count)
        saturation_pressure = random.uniform(pressures[0], pressures[-1], count)
        regime = random.random(count) < 0.5 if imposed else None

        def read():
            return table.saturation_split_query(
                name,
                pressure,
                temperature,
                state,
                saturation_pressure,
                derivative=derivative,
                saturated=regime,
            )

        assert table._get_split_tables(name) is not None  # the fused read is what runs
        fused = read()
        table._split_tables[name] = None  # the masked read, which the table falls back to
        try:
            masked = read()
        finally:
            del table._split_tables[name]

        assert fused is not None
        np.testing.assert_array_equal(fused, masked)
        # Both regimes took part, or the comparison says nothing about the split
        assert 0 < np.count_nonzero(pressure <= saturation_pressure) < count or imposed
