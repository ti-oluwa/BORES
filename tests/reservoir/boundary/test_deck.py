"""Tests for `bores.reservoir.boundary.deck`."""

import types
from types import SimpleNamespace

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.grids.factories.corner_point import make_corner_point_grid
from bores.initialization import compute_water_phase_pressure
from bores.reservoir.boundary.aquifers.carter_tracy import (
    CarterTracyAquifer,
    load_carter_tracy_aquifer_from_record,
)
from bores.reservoir.boundary.deck import compute_default_aquifer_pressure
from bores.simulation.case.base import SimulationCase
from bores.types import Number, UnitSystem
from bores.units import get_hydrostatic_gradient_factor
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from tests.factories import DATA_DIR

AQUCT_RECORD = "1 9035 {pressure} 100 0.25 3.0E-6 5000 100 360 1 1 /"


def build_grid(nx: int = 3, ny: int = 2, nz: int = 2) -> Grid:
    coord = np.zeros((ny + 1, nx + 1, 6))
    for j in range(ny + 1):
        for i in range(nx + 1):
            coord[j, i] = [i * 100.0, j * 100.0, 0.0, i * 100.0, j * 100.0, 5000.0]
    zcorn = np.zeros((2 * nz, 2 * ny, 2 * nx))
    for k in range(nz):
        zcorn[2 * k] = 8000.0 + 50.0 * k
        zcorn[2 * k + 1] = 8050.0 + 50.0 * k
    return make_corner_point_grid(coord=coord, zcorn=zcorn, unit_system=UnitSystem.FIELD)


def deck_with_aquct(pressure: str) -> DeckFile:
    text = f"AQUCT\n{AQUCT_RECORD.format(pressure=pressure)}\n/\n"
    return DeckFile(text, unit_system=UnitSystem.FIELD)


def fake_pvt(viscosity: Number = 0.5) -> SimpleNamespace:
    static = types.SimpleNamespace(water_reference_viscosity=viscosity)
    return types.SimpleNamespace(region=lambda number: types.SimpleNamespace(static=static))


def load_spe1_with_aquifer(pressure: str) -> SimulationCase:
    text = (DATA_DIR / "spe1" / "SPE1CASE1.DATA").read_text()
    aquifer = (
        f"\nAQUCT\n{AQUCT_RECORD.format(pressure=pressure)}\n/\n\n"
        "AQUANCON\n 1 10 10 1 10 1 3 I+ 1* 1.0 NO /\n/\n\n"
    )
    assert "\nSUMMARY" in text
    deck = DeckFile(
        text.replace("\nSUMMARY", aquifer + "\nSUMMARY", 1), unit_system=UnitSystem.FIELD
    )
    return SimulationCase.from_deck(
        deck,
        tubing_performance=homogeneous_wellbore(
            tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD
        ),
        temperature=200.0,
    )


class TestAquctDefaultPressure:
    """An `AQUCT` record may leave its initial pressure to be computed from the equilibrium state."""

    def test_aquct_parses_a_defaulted_initial_pressure(self) -> None:
        record = deck_with_aquct("1*").get("AQUCT")[0]
        assert record["initial_pressure"] is None
        assert record["datum_depth"] == pytest.approx(9035.0)

    def test_aquct_still_parses_an_explicit_initial_pressure(self) -> None:
        record = deck_with_aquct("4800").get("AQUCT")[0]
        assert record["initial_pressure"] == pytest.approx(4800.0)

    def test_defaulted_pressure_without_a_source_is_reported(self) -> None:
        deck = deck_with_aquct("1*")
        with pytest.raises(ValidationError, match="defaults its initial pressure"):
            CarterTracyAquifer.from_deck(deck, pvt=fake_pvt())

    def test_defaulted_pressure_comes_from_the_callable(self) -> None:
        deck = deck_with_aquct("1*")
        aquifers = CarterTracyAquifer.from_deck(
            deck, pvt=fake_pvt(), get_initial_pressure=lambda record: 5123.0
        )
        assert aquifers[1].initial_pressure == pytest.approx(5123.0)

    def test_explicit_pressure_is_not_replaced_by_the_callable(self) -> None:
        deck = deck_with_aquct("4800")
        record = deck.get("AQUCT")[0]
        aquifer = load_carter_tracy_aquifer_from_record(
            record,
            UnitSystem.FIELD,
            pvt=fake_pvt(),
            get_initial_pressure=lambda record: 1.0,
        )
        assert aquifer.initial_pressure == pytest.approx(4800.0)

    def test_default_pressure_moves_each_cell_to_the_datum_along_the_water_gradient(self) -> None:
        grid = build_grid()
        pressure = np.full(grid.n_cells, 4000.0)
        positions = np.arange(grid.n_boundary_faces)
        gradient = 0.433

        result = compute_default_aquifer_pressure(
            grid,
            face_positions=positions,
            interior_owners=np.array([], dtype=np.int64),
            reservoir_pressure=pressure,
            datum_depth=9000.0,
            water_gradient=gradient,
        )

        boundary_cells = grid.get_boundary_cell_indices()
        expected = np.mean(4000.0 + gradient * (9000.0 - grid.cell_center_depths[boundary_cells]))
        assert result == pytest.approx(expected)

    def test_default_pressure_equals_cell_pressure_at_the_cells_own_depth(self) -> None:
        grid = build_grid()
        boundary_cells = grid.get_boundary_cell_indices()
        cell = int(boundary_cells[0])
        pressure = np.full(grid.n_cells, 4000.0)
        face_position = int(
            np.flatnonzero(grid.face_cell_indices[grid.boundary_face_indices, 0] == cell)[0]
        )
        result = compute_default_aquifer_pressure(
            grid,
            face_positions=np.array([face_position]),
            interior_owners=np.array([], dtype=np.int64),
            reservoir_pressure=pressure,
            datum_depth=float(grid.cell_center_depths[cell]),
            water_gradient=0.433,
        )
        assert result == pytest.approx(4000.0)

    def test_default_pressure_with_no_attached_cell_is_rejected(self) -> None:
        grid = build_grid()
        with pytest.raises(ValidationError, match="not attached"):
            compute_default_aquifer_pressure(
                grid,
                face_positions=np.array([], dtype=np.int32),
                interior_owners=np.array([], dtype=np.int64),
                reservoir_pressure=np.zeros(grid.n_cells),
                datum_depth=9000.0,
                water_gradient=0.433,
            )

    @pytest.mark.integration
    def test_case_moves_an_explicit_aquifer_pressure_from_its_datum_to_its_connections(
        self,
    ) -> None:
        case = load_spe1_with_aquifer("4800")
        model = case.model
        static = model.fluid.pvt.region(1).static
        water_density = static.stock_tank_water_density / static.water_reference_fvf
        gradient = water_density * get_hydrostatic_gradient_factor(UnitSystem.FIELD)
        aquifers = model.boundary_conditions.aquifers
        connection_depth = np.average(
            model.reservoir.grid.cell_center_depths[np.asarray(aquifers.owner_cells)],
            weights=aquifers.face_weights,
        )
        assert aquifers.initial_pressures[0] == pytest.approx(
            4800.0 + gradient * (connection_depth - 9035.0), rel=1e-9
        )

    @pytest.mark.integration
    def test_case_loads_with_a_defaulted_aquifer_pressure(self) -> None:
        case = load_spe1_with_aquifer("1*")
        model = case.model

        aquifers = model.boundary_conditions.aquifers
        cells = np.asarray(aquifers.owner_cells)
        water_pressure = compute_water_phase_pressure(
            model.reservoir, case.initial_state, model.fluid.satfunc
        )
        # Moved to the datum and back to the connections, the average is that of the cells.
        expected = np.average(water_pressure[cells], weights=aquifers.face_weights)

        initial_pressures = aquifers.initial_pressures
        assert initial_pressures[0] == pytest.approx(expected, rel=1e-5)
        assert 4000.0 < initial_pressures[0] < 5500.0


class TestAquanconNextToAnInactiveCell:
    """An aquifer connected to the face between an active and an inactive cell takes that face."""

    def test_the_face_towards_an_inactive_cell_carries_the_aquifers_influx(self) -> None:
        import attrs

        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.reservoir.boundary.deck import resolve_aquancon_connections

        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=100.0, dy=100.0, dz=50.0)
        grid = attrs.evolve(grid, cell_statuses=np.array([1, 0, 1], dtype=np.int8))
        deck = DeckFile(
            "AQUANCON\n 1 1 1 1 1 1 1 I+ 1* 1.0 NO /\n 1 3 3 1 1 1 1 I+ 1* 1.0 NO /\n/\n",
            unit_system=UnitSystem.FIELD,
        )
        connections = resolve_aquancon_connections(deck, grid, 1)
        assert connections is not None
        faces = grid.boundary_face_indices[connections.face_positions]
        owners = grid.face_cell_indices[faces].max(axis=1)
        assert sorted(owners.tolist()) == [0, 2]
        assert (connections.influx_coefficients > 0.0).all()


class TestAquanconNextToAnActiveCell:
    """A record attaches to the face towards an active cell only when it says `YES`."""

    @staticmethod
    def resolve(connect_adjoining_active_cell: str):
        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.reservoir.boundary.deck import resolve_aquancon_connections

        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=100.0, dy=100.0, dz=50.0)
        deck = DeckFile(
            f"AQUANCON\n 1 1 2 1 1 1 1 I+ 1* 1.0 {connect_adjoining_active_cell} /\n/\n",
            unit_system=UnitSystem.FIELD,
        )
        return grid, resolve_aquancon_connections(deck, grid, 1)

    def test_yes_attaches_the_face_on_the_side_of_the_cell_of_the_box(self) -> None:
        grid, connections = self.resolve("YES")
        assert connections is not None
        assert sorted(connections.interior_owners.tolist()) == [0, 1]
        faces = grid.face_cell_indices[connections.interior_faces]
        assert [set(pair) for pair in faces.tolist()] == [{0, 1}, {1, 2}]
        assert len(connections.influx_coefficients) == len(connections.face_positions) + 2
        assert (connections.influx_coefficients > 0.0).all()

    @pytest.mark.parametrize("answer", ["NO", "1*"])
    def test_no_leaves_the_face_out(self, answer: str) -> None:
        _, connections = self.resolve(answer)
        assert connections is None or len(connections.interior_faces) == 0


class TestAquanconOnAFaceWithNoArea:
    def test_a_face_with_no_area_is_refused_with_the_aquifer_named(self) -> None:
        from bores.errors import ValidationError
        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.reservoir.boundary.deck import resolve_aquancon_connections

        grid = make_cartesian_grid(nx=3, ny=1, nz=1, dx=100.0, dy=100.0, dz=50.0)
        grid.face_areas[grid.boundary_face_indices] = 0.0
        deck = DeckFile(
            "AQUANCON\n 7 1 1 1 1 1 1 I- 1* 1.0 NO /\n/\n", unit_system=UnitSystem.FIELD
        )
        with pytest.raises(ValidationError, match="aquifer 7"):
            resolve_aquancon_connections(deck, grid, 7)
