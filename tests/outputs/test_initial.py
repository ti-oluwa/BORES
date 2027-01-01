"""Tests for `bores.outputs.initial`: the static properties of a case in the units of a file."""

import datetime
from pathlib import Path

import attrs
import numpy as np
import pytest

from bores.deck import DeckFile
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.outputs.connections import sort_connections
from bores.outputs.initial import build_initial_records, get_multipliers
from bores.outputs.records import Record
from bores.outputs.restart import build_restart_layout
from bores.reservoir.transmissibility.connections import compute_connection_transmissibilities
from bores.simulation.case.base import SimulationCase
from bores.solvers.assembly.topology import build_active_cell_map, build_connections
from bores.types import UnitSystem
from bores.units import get_darcy_flow_constant
from tests.factories import DATA_DIR, SPE1_DECK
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


REFERENCE_DIRECTORY = DATA_DIR / "spe1"
"""Where the files the reference simulator wrote for SPE1 are kept, which a checkout may not have."""

REFERENCE_STATIC_ARRAYS = (
    "PORV",
    "DEPTH",
    "DX",
    "DY",
    "DZ",
    "PORO",
    "PERMX",
    "PERMY",
    "PERMZ",
    "NTG",
    "TRANX",
    "TRANY",
    "TRANZ",
    "MULTX",
    "MULTY",
    "MULTZ",
    "EQLNUM",
)
"""The arrays of the static file that both files hold. The tables, whose layout follows the other
simulator's own, are left out, as are the headers, which carry its settings."""


def read_reference_arrays(*, path: Path) -> dict[str, np.ndarray]:
    """Reads every array of a reference file by its keyword."""
    resfo = pytest.importorskip("resfo")
    if not path.exists():
        pytest.skip(f"{path.name} is not in this checkout")
    return {name.strip(): np.asarray(values) for name, values in resfo.read(path)}


class TestAgainstTheReferenceFiles:
    @pytest.fixture(scope="class")
    def records(self) -> dict[str, Record]:
        case = SimulationCase.from_deck(DeckFile(SPE1_DECK, encoding="latin-1"), temperature=200.0)
        return build_records(case=case, unit_system=UnitSystem.FIELD)

    @pytest.mark.parametrize("name", REFERENCE_STATIC_ARRAYS)
    def test_each_array_of_the_static_file_is_the_reference_array_within_single_precision(
        self, records: dict[str, Record], name: str
    ) -> None:
        reference = read_reference_arrays(path=REFERENCE_DIRECTORY / "SPE1CASE1.INIT")
        np.testing.assert_allclose(
            np.asarray(records[name].values, dtype=np.float64),
            reference[name].astype(np.float64),
            rtol=1e-4,
            atol=1e-6,
        )


class TestGetMultipliers:
    def test_a_fault_multiplier_is_on_the_cell_before_the_face(self) -> None:
        box = make_cartesian_grid(nx=3, ny=1, nz=1, unit_system=UnitSystem.METRIC)
        interior = int(np.flatnonzero((np.asarray(box.face_cell_indices) >= 0).all(axis=1))[0])
        grid = attrs.evolve(
            box,
            fault_face_indices={"F": np.array([interior])},
            fault_transmissibility_multipliers={"F": 0.5},
            positive_x_transmissibility_multipliers=np.array([2.0, 1.0, 1.0]),
        )
        first = int(np.asarray(grid.face_cell_indices)[interior].min())

        multiplied_x, multiplied_y, multiplied_z = get_multipliers(grid, dimensions=(3, 1, 1))

        expected = np.array([2.0, 1.0, 1.0])
        expected[first] *= 0.5
        np.testing.assert_allclose(multiplied_x, expected)
        np.testing.assert_allclose(multiplied_y, 1.0)
        np.testing.assert_allclose(multiplied_z, 1.0)
