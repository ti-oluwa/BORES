"""Tests for `bores.reservoir.boundary.aquifers.numerical`."""

import attrs
import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.grids.base import CellStatus, Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.boundary.aquifers.numerical import (
    AquiferConnection,
    NumericalAquifer,
    NumericalAquiferCell,
    NumericalAquifers,
    compute_chain_transmissibilities,
    compute_connection_transmissibility,
    compute_reservoir_face_halves,
    compute_side_geometry,
)
from bores.reservoir.regions import Regions
from bores.reservoir.rock import Permeability, Rock
from bores.reservoir.transmissibility import compute_connection_transmissibilities
from bores.types import Boolean, Integer, Number, UnitSystem
from bores.units import get_darcy_flow_constant
from tests.factories import make_reservoir_state

DX, DY, DZ = 10.0, 20.0, 5.0
N = 4
"""Cells of the test grid, in a row along x. Cell 0 is the aquifer's."""

DARCY = get_darcy_flow_constant(UnitSystem.FIELD)


def make_rock(*, permeability: Number = 100.0, ntg: Number = 1.0) -> Rock:
    ones = np.ones(N)
    return Rock(
        porosity=ones * 0.2,  # type: ignore[arg-type]
        absolute_permeability=Permeability(
            x=ones * permeability,  # type: ignore[arg-type]
            y=ones * permeability * 2,  # type: ignore[arg-type]
            z=ones * permeability * 3,  # type: ignore[arg-type]
        ),
        net_to_gross=ones * ntg,  # type: ignore[arg-type]
        connate_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        irreducible_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_water=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_gas=ones * 0.1,  # type: ignore[arg-type]
        residual_gas_saturation=ones * 0.05,  # type: ignore[arg-type]
    )


def make_row_grid(*, aquifer_active: bool = False, **kwargs: object) -> Grid:
    grid = make_cartesian_grid(nx=N, ny=1, nz=1, dx=DX, dy=DY, dz=DZ, **kwargs)  # type: ignore[arg-type]
    statuses = np.full(N, int(CellStatus.ACTIVE))
    statuses[0] = int(CellStatus.ACTIVE if aquifer_active else CellStatus.INACTIVE)
    return attrs.evolve(grid, cell_statuses=statuses)


def make_regions() -> Regions:
    return Regions(
        pvt_region=np.array([0, 1, 1, 1]),  # type: ignore[arg-type]
        saturation_region=np.array([0, 1, 1, 1]),  # type: ignore[arg-type]
    )


def make_aquifer(
    *,
    connection_face: str = "I-",
    option: Boolean = False,
    multiplier: Number = 1.0,
    **cell: object,
) -> NumericalAquifers:
    fields = {"area": 500.0, "length": 40.0, "permeability": 50.0, "porosity": 0.25} | cell
    return NumericalAquifers(
        aquifers=(
            NumericalAquifer(
                aquifer_id=1,
                cells=(NumericalAquiferCell(aquifer_id=1, cell=0, **fields),),  # type: ignore[arg-type]
                connections=(
                    AquiferConnection(
                        aquifer_id=1,
                        lower=(1, 0, 0),
                        upper=(1, 0, 0),
                        face=connection_face,
                        multiplier=multiplier,
                        uses_face_area=option,
                    ),
                ),
            ),
        )
    )


class TestChainTransmissibilities:
    def test_two_cells_join_as_their_halves_in_series(self) -> None:
        # halves 2 k A / L: 2*400*1e6/1e4 = 8e4 and 2*600*1.5e6/2e4 = 9e4
        (link,) = compute_chain_transmissibilities(
            areas=np.array([1.0e6, 1.5e6]),
            lengths=np.array([1.0e4, 2.0e4]),
            permeabilities=np.array([400.0, 600.0]),
            darcy_constant=DARCY,
        )
        assert link == pytest.approx(DARCY * 8.0e4 * 9.0e4 / 1.7e5)

    def test_a_chain_of_n_cells_has_n_minus_one_links_that_do_not_depend_on_the_direction(
        self,
    ) -> None:
        areas, lengths, permeabilities = (
            np.array([3.0, 5.0, 7.0]),
            np.array([2.0, 4.0, 8.0]),
            np.array([10.0, 20.0, 30.0]),
        )
        forward = compute_chain_transmissibilities(
            areas=areas, lengths=lengths, permeabilities=permeabilities, darcy_constant=1.0
        )
        backward = compute_chain_transmissibilities(
            areas=areas[::-1],
            lengths=lengths[::-1],
            permeabilities=permeabilities[::-1],
            darcy_constant=1.0,
        )
        assert forward.shape == (2,)
        np.testing.assert_allclose(forward, backward[::-1])


class TestConnectionTransmissibility:
    @pytest.mark.parametrize("multiplier", [0.5, 1.0, 3.0])
    def test_the_halves_are_in_series_and_the_multiplier_scales_the_result(
        self, multiplier: Number
    ) -> None:
        value = compute_connection_transmissibility(
            aquifer_half=1250.0, reservoir_half=2000.0, multiplier=multiplier, darcy_constant=DARCY
        )
        assert value == pytest.approx(DARCY * multiplier * 1250.0 * 2000.0 / 3250.0)


class TestSideGeometry:
    def test_a_box_side_is_its_area_over_half_the_cell_size(self) -> None:
        factors, areas = compute_side_geometry(grid=make_row_grid())
        # X+, X-, Y+, Y-, Z+, Z- of cell 1
        np.testing.assert_allclose(areas[:, 1], [DY * DZ] * 2 + [DX * DZ] * 2 + [DX * DY] * 2)
        np.testing.assert_allclose(
            factors[:, 1],
            [2 * DY * DZ / DX] * 2 + [2 * DX * DZ / DY] * 2 + [2 * DX * DY / DZ] * 2,
        )

    def test_a_sheared_cell_takes_the_area_of_its_face_and_not_its_volume_over_its_size(
        self,
    ) -> None:
        box = make_row_grid()
        coordinates = np.array(box.vertex_coordinates, copy=True)
        coordinates[:, 0] += coordinates[:, 1]  # unit shear of x with y
        grid = attrs.evolve(box, vertex_coordinates=coordinates)
        _, areas = compute_side_geometry(grid=grid)
        # the I faces are slanted: a width of DY along y moves DY along x
        assert areas[0, 1] == pytest.approx(np.sqrt(2.0) * DY * DZ)
        assert grid.cell_volumes[1] / grid.cell_length_x[1] != pytest.approx(areas[0, 1])  # type: ignore[index]


class TestReservoirFaceHalves:
    def call(
        self, *, allow_internal: Boolean = False, multipliers: Boolean = True, step: Integer = -1
    ):
        active = np.array([False, True, True, False])
        return compute_reservoir_face_halves(
            i_first=0,
            i_last=3,
            j_first=0,
            j_last=0,
            k_first=0,
            k_last=0,
            nx=N,
            ny=1,
            nz=1,
            direction=0,
            step=step,
            side_geometry=np.full(N, 2 * DY * DZ / DX),
            side_areas=np.full(N, DY * DZ),
            permeability=np.full(N, 100.0),
            net_to_gross=np.full(N, 0.5),
            multipliers=np.array([1.0, 2.0, 4.0, 1.0]) if multipliers else np.empty(0),
            has_multipliers=multipliers,
            reservoir_active=active,
            allow_internal=allow_internal,
        )

    def test_a_face_with_an_active_neighbour_is_left_out_unless_allowed(self) -> None:
        # I-: cell 1's neighbour 0 is inactive (kept); cell 2's neighbour 1 is active (left out)
        cells, _, _ = self.call()
        assert cells.tolist() == [1]
        cells, _, _ = self.call(allow_internal=True)
        assert cells.tolist() == [1, 2]

    def test_the_half_is_twice_the_permeability_times_the_area_over_the_length(self) -> None:
        _, halves, areas = self.call(allow_internal=True)
        assert areas.tolist() == [DY * DZ, DY * DZ]
        # 2 * mult * (k ntg) * A / d, with mult 2 and 4 for cells 1 and 2
        np.testing.assert_allclose(halves, [2 * 2 * 50 * 100 / DX, 2 * 4 * 50 * 100 / DX])

    def test_without_multipliers_the_half_has_none(self) -> None:
        _, halves, _ = self.call(allow_internal=True, multipliers=False)
        np.testing.assert_allclose(halves, [2 * 50 * 100 / DX] * 2)

    def test_a_face_on_the_edge_of_the_grid_has_no_neighbour(self) -> None:
        cells, _, _ = self.call(step=1, allow_internal=False)
        # I+: cell 1's neighbour 2 is active (left out); cell 2's neighbour 3 is inactive (kept)
        assert cells.tolist() == [2]

    def test_the_net_to_gross_does_not_scale_the_vertical_face(self) -> None:
        _, halves, _ = compute_reservoir_face_halves(
            i_first=1, i_last=1, j_first=0, j_last=0, k_first=0, k_last=0, nx=N, ny=1, nz=1,
            direction=2, step=1, side_geometry=np.full(N, 2 * DX * DY / DZ),
            side_areas=np.full(N, DX * DY),
            permeability=np.full(N, 300.0), net_to_gross=np.full(N, 0.5), multipliers=np.empty(0),
            has_multipliers=False, reservoir_active=np.ones(N, dtype=bool), allow_internal=False,
        )  # fmt: skip
        assert halves[0] == pytest.approx(2 * 300 * DX * DY / DZ)


class TestNumericalAquifersFromDeck:
    DECK = (
        "AQUNUM\n 1 1 1 1 1.0e6 1.0e4 0.25 400 2585 285 2 3 /\n 1 3 1 1 1.5e6 2.0e4 /\n/\n"
        "AQUCON\n 1 2 4 1 1 1 1 'I-' 0.5 1 YES /\n/\n"
    )

    def load(self, text: str | None = None) -> NumericalAquifers | None:
        deck = DeckFile(text or self.DECK, unit_system=UnitSystem.METRIC)
        return NumericalAquifers.from_deck(deck, dimensions=make_row_grid().dimensions)  # type: ignore[arg-type]

    def test_the_records_become_cells_in_record_order_with_defaults_left_open(self) -> None:
        aquifers = self.load()
        assert aquifers is not None
        (aquifer,) = aquifers.aquifers
        first, second = aquifer.cells
        assert (first.cell, second.cell) == (0, 2)
        assert (first.porosity, first.permeability, first.depth) == (0.25, 400.0, 2585.0)
        assert (first.initial_pressure, first.pvt_region, first.saturation_region) == (285.0, 2, 3)
        assert (second.porosity, second.depth, second.initial_pressure) == (None, None, None)

    def test_a_connection_keeps_its_box_zero_based_and_its_options(self) -> None:
        aquifers = self.load()
        assert aquifers is not None
        (connection,) = aquifers.aquifers[0].connections
        assert (connection.lower, connection.upper) == ((1, 0, 0), (3, 0, 0))
        assert connection.face == "I-"
        assert (connection.multiplier, connection.uses_face_area) == (0.5, True)
        assert connection.allow_internal_cells is True

    def test_a_deck_without_aqunum_has_none(self) -> None:
        assert self.load("AQUCON\n 1 1 1 1 1 1 1 'I-' /\n/\n") is None

    @pytest.mark.parametrize(
        "text",
        [
            "AQUNUM\n 1 1 1 1 1.0e6 1.0e4 /\n 1 1 1 1 1.0e6 1.0e4 /\n/\n",
            "AQUNUM\n 1 9 1 1 1.0e6 1.0e4 /\n/\n",
            "AQUNUM\n 1 1 1 1 0.0 1.0e4 /\n/\n",
            "AQUNUM\n 1 1 1 1 1.0e6 1.0e4 /\n/\nAQUCON\n 2 1 1 1 1 1 1 'I-' /\n/\n",
            "AQUNUM\n 1 1 1 1 1.0e6 1.0e4 /\n/\nAQUCON\n 1 3 1 1 1 1 1 'I-' /\n/\n",
        ],
        ids=[
            "a cell twice",
            "a cell outside the grid",
            "no area",
            "an undefined aquifer",
            "an empty box",
        ],
    )
    def test_a_record_that_cannot_be_applied_is_refused(self, text: str) -> None:
        with pytest.raises(ValidationError):
            self.load(text)


class TestApply:
    def apply(self, aquifers: NumericalAquifers, *, grid: Grid | None = None):
        return aquifers.apply(
            grid=grid or make_row_grid(), rock=make_rock(), regions=make_regions()
        )

    def test_the_aquifer_cell_gets_the_volume_depth_rock_and_regions_of_its_record(self) -> None:
        aquifers = make_aquifer(depth=2585.0, pvt_region=2, saturation_region=3)
        grid, rock, regions = self.apply(aquifers)
        assert grid.cell_statuses[0] == int(CellStatus.ACTIVE)  # type: ignore[index]
        assert grid.cell_volumes[0] == pytest.approx(500.0 * 40.0)  # type: ignore[index]
        assert grid.cell_center_depths[0] == pytest.approx(2585.0)
        assert rock.porosity[0] == pytest.approx(0.25)
        assert rock.net_to_gross[0] == 1.0
        for component in (
            rock.absolute_permeability.x,
            rock.absolute_permeability.y,
            rock.absolute_permeability.z,
        ):
            assert component[0] == pytest.approx(50.0)
        assert (regions.pvt_region[0], regions.saturation_region[0]) == (2, 3)  # type: ignore[index]

    def test_the_pore_volume_is_area_times_length_times_porosity(self) -> None:
        grid, rock, _ = self.apply(make_aquifer())
        volume = grid.cell_volumes[0] * rock.porosity[0] * rock.net_to_gross[0]  # type: ignore[index]
        assert volume == pytest.approx(500.0 * 40.0 * 0.25)

    def test_a_defaulted_field_is_the_grid_cells_own_and_a_defaulted_region_is_one(self) -> None:
        aquifers = make_aquifer(porosity=None, permeability=None)
        grid, rock, regions = self.apply(aquifers)
        assert rock.porosity[0] == pytest.approx(0.2)
        assert rock.absolute_permeability.x[0] == pytest.approx(100.0)
        assert grid.cell_center_depths[0] == pytest.approx(DZ / 2)
        assert (regions.pvt_region[0], regions.saturation_region[0]) == (1, 1)  # type: ignore[index]

    def test_the_connection_is_the_two_halves_in_series_through_the_first_cell(self) -> None:
        grid, _, _ = self.apply(make_aquifer())
        assert grid.nnc_cell_indices.tolist() == [[0, 1]]  # type: ignore[union-attr]
        reservoir_half = 2 * 100.0 * (DY * DZ) / DX
        aquifer_half = 2 * 50.0 * 500.0 / 40.0
        assert grid.nnc_transmissibilities[0] == pytest.approx(  # type: ignore[index]
            DARCY * aquifer_half * reservoir_half / (aquifer_half + reservoir_half)
        )

    def test_the_two_transmissibility_options_use_the_aquifer_cross_section_or_the_face(
        self,
    ) -> None:
        cross_section = self.apply(make_aquifer(option=False))[0].nnc_transmissibilities[0]  # type: ignore[index]
        face = self.apply(make_aquifer(option=True))[0].nnc_transmissibilities[0]  # type: ignore[index]
        assert face != pytest.approx(cross_section)
        reservoir_half = 2 * 100.0 * (DY * DZ) / DX
        aquifer_half = 2 * 50.0 * (DY * DZ) / 40.0
        assert face == pytest.approx(
            DARCY * aquifer_half * reservoir_half / (aquifer_half + reservoir_half)
        )

    def test_the_connection_multiplier_scales_it(self) -> None:
        base = self.apply(make_aquifer())[0].nnc_transmissibilities[0]  # type: ignore[index]
        scaled = self.apply(make_aquifer(multiplier=0.25))[0].nnc_transmissibilities[0]  # type: ignore[index]
        assert scaled == pytest.approx(0.25 * base)

    def test_no_face_joins_the_aquifer_cell_to_its_neighbours(self) -> None:
        grid, rock, _ = self.apply(make_aquifer(), grid=make_row_grid(aquifer_active=True))
        faces = compute_connection_transmissibilities(grid, rock).interior
        cells = grid.face_cell_indices[grid.interior_face_indices]
        touching = (cells == 0).any(axis=1)
        assert touching.any()
        assert (faces[touching] == 0.0).all()
        assert (faces[~touching] > 0.0).all()

    def test_connections_the_grid_already_has_are_kept_before_the_aquifers(self) -> None:
        grid = make_row_grid(
            nnc_cell_indices=np.array([[1, 3]]), nnc_transmissibilities=np.array([7.0])
        )
        new, _, _ = self.apply(make_aquifer(), grid=grid)
        assert new.nnc_cell_indices.tolist() == [[1, 3], [0, 1]]  # type: ignore[union-attr]
        assert new.nnc_transmissibilities[0] == 7.0  # type: ignore[index]

    def test_the_inputs_are_not_changed(self) -> None:
        grid, rock, regions = make_row_grid(), make_rock(), make_regions()
        before = (grid.cell_volumes.copy(), rock.porosity.copy(), regions.pvt_region.copy())  # type: ignore[union-attr]
        make_aquifer().apply(grid=grid, rock=rock, regions=regions)
        np.testing.assert_array_equal(grid.cell_volumes, before[0])
        np.testing.assert_array_equal(rock.porosity, before[1])
        np.testing.assert_array_equal(regions.pvt_region, before[2])

    @pytest.mark.parametrize("field", ["porosity", "permeability"])
    def test_a_cell_without_a_positive_porosity_or_permeability_is_refused(
        self, field: str
    ) -> None:
        with pytest.raises(ValidationError, match="positive porosity and permeability"):
            self.apply(make_aquifer(**{field: 0.0}))


class TestAquiferInitialState:
    def test_the_aquifer_cells_hold_only_water_at_their_pressure_and_the_rest_is_untouched(
        self,
    ) -> None:
        state = make_reservoir_state()
        aquifers = NumericalAquifers(
            aquifers=(
                NumericalAquifer(
                    aquifer_id=1,
                    cells=(
                        NumericalAquiferCell(
                            aquifer_id=1, cell=0, area=1.0, length=1.0, initial_pressure=999.0
                        ),
                        NumericalAquiferCell(aquifer_id=1, cell=2, area=1.0, length=1.0),
                    ),
                ),
            )
        )
        new = aquifers.apply_initial_state(state)
        for cell in (0, 2):
            assert (
                new.water_saturation[cell],
                new.oil_saturation[cell],
                new.gas_saturation[cell],
            ) == (1.0, 0.0, 0.0)
        assert new.pressure[0] == 999.0
        assert new.pressure[2] == state.pressure[2]
        others = np.setdiff1d(np.arange(state.pressure.shape[0]), [0, 2])
        for name in ("pressure", "water_saturation", "oil_saturation", "gas_saturation"):
            np.testing.assert_array_equal(getattr(new, name)[others], getattr(state, name)[others])
