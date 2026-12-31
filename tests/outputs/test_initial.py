"""Tests for `bores.outputs.initial`: the static properties of a case in the units of a file."""

import datetime

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.outputs.connections import sort_connections
from bores.outputs.initial import build_initial_records
from bores.outputs.records import Record
from bores.outputs.restart import build_restart_layout
from bores.reservoir.transmissibility.connections import compute_connection_transmissibilities
from bores.simulation.case.base import SimulationCase
from bores.solvers.assembly.topology import build_active_cell_map, build_connections
from bores.types import UnitSystem
from bores.units import get_darcy_flow_constant
from tests.factories import SPE1_DECK
from tests.outputs.factories import make_phases

DIMENSIONS = (10, 10, 3)
"""The cells of the SPE1 grid along `i`, `j` and `k`."""


def build_records(*, case: SimulationCase, unit_system: UnitSystem) -> dict[str, Record]:
    """Builds the records of the static file of the case converted to a unit system."""
    reservoir = case.model.reservoir
    if unit_system is not reservoir.unit_system:
        reservoir = reservoir.convert(unit_system)
    transmissibilities = compute_connection_transmissibilities(
        grid=reservoir.grid,
        rock=reservoir.rock,
        regions=reservoir.regions,
        unit_system=unit_system,
    )
    active = build_active_cell_map(active_mask=np.ones(reservoir.grid.n_cells, dtype=bool))
    connections = build_connections(
        grid=reservoir.grid,
        transmissibilities=transmissibilities,
        active=active,
        darcy_constant=get_darcy_flow_constant(unit_system),
        gravity_constant=1.0,
    )
    layout = build_restart_layout(
        dimensions=DIMENSIONS,
        active_cells=active.row_to_cell,
        unit_system=unit_system,
        start_date=datetime.datetime(2015, 1, 1),
        phases=make_phases(),
        wells=None,
    )
    sorted_connections = sort_connections(
        rows=connections.rows,
        transmissibility=connections.transmissibility,
        row_to_cell=active.row_to_cell,
        dimensions=DIMENSIONS,
    )
    return {
        record.name: record
        for record in build_initial_records(
            reservoir=reservoir,
            layout=layout,
            pore_volumes=reservoir.pore_volumes,
            connections=sorted_connections,
        )
    }


class TestPermeabilityAndTransmissibility:
    @pytest.fixture(scope="class")
    def case(self) -> SimulationCase:
        return SimulationCase.from_deck(DeckFile(SPE1_DECK, encoding="latin-1"), temperature=200.0)

    @pytest.mark.parametrize(
        "unit_system", [UnitSystem.FIELD, UnitSystem.METRIC, UnitSystem.LAB, UnitSystem.SI]
    )
    def test_the_permeability_is_in_millidarcies_whatever_the_unit_system_of_the_model(
        self, case: SimulationCase, unit_system: UnitSystem
    ) -> None:
        records = build_records(case=case, unit_system=unit_system)
        assert np.asarray(records["PERMX"].values)[0] == pytest.approx(500.0, rel=1e-5)

    @pytest.mark.parametrize("name", ["TRANX", "TRANY", "TRANZ"])
    def test_a_model_in_si_gives_the_transmissibility_of_a_model_in_metric(
        self, case: SimulationCase, name: str
    ) -> None:
        metric = build_records(case=case, unit_system=UnitSystem.METRIC)
        si = build_records(case=case, unit_system=UnitSystem.SI)
        np.testing.assert_allclose(si[name].values, metric[name].values, rtol=1e-5)
