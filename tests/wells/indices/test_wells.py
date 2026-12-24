"""Tests for `bores.wells.indices.wells`: locating cells and well index conventions."""

import math
import warnings

import numpy as np
import pytest

from bores.constants import Constants, ConstantsContext, c
from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.grids.base import Grid
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.grids.factories.corner_point import make_corner_point_grid
from bores.grids.io.grdecl import load_grdecl
from bores.simulation.runspec.deck import load_run_spec
from bores.simulation.runspec.options.physics import PhysicsOptions
from bores.simulation.runspec.spec import RunSpec
from bores.types import FloatArray, IntArray, Number, OneDimension, Orientation, UnitSystem
from bores.wells.base import Perforation
from bores.wells.factories import make_producer
from bores.wells.indices import perforations
from bores.wells.indices.wells import (
    build_well_index,
    compute_2D_effective_drainage_radius,
    compute_3D_effective_drainage_radius,
    compute_equivalent_radius_well_index,
    compute_peaceman_well_index,
    resolve_connection_terms,
)
from tests.factories import DATA_DIR


def load(name: str) -> Grid:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_grdecl(DATA_DIR / f"{name}.grdecl", unit_system=UnitSystem.FIELD)


@pytest.fixture(scope="module", params=["dome", "Johansen", "cartesian"])
def grid(request: pytest.FixtureRequest) -> Grid:
    return load(request.param)


def search_radius(
    grid: Grid, point: FloatArray[OneDimension] | tuple[Number, Number, Number]
) -> Number:
    nearest = grid.find_nearest_cell(*point)
    return 0.5 * math.sqrt(grid.cell_length_x[nearest] ** 2 + grid.cell_length_y[nearest] ** 2)


GRIDS = ["dome", "cp", "40X48X13_faults", "Simple10x10x3_FlatCross_Fault"]


@pytest.fixture(scope="module", params=GRIDS)
def grid_locate_cell_candidates(request: pytest.FixtureRequest) -> Grid:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return load_grdecl(DATA_DIR / f"{request.param}.grdecl", unit_system=UnitSystem.FIELD)


def points_near_cell_faces(
    grid_locate_cell_candidates: Grid, count: int, seed: int = 0
) -> list[tuple[tuple, int]]:
    """Points just inside cells that do contain them, with the cell that holds each one."""
    rng = np.random.default_rng(seed)
    with_faces = np.flatnonzero(
        (grid_locate_cell_candidates.cell_statuses != 0)
        & (np.diff(grid_locate_cell_candidates.cell_face_offsets) > 0)
    )
    found = []
    for cell in rng.choice(with_faces, count * 2):
        face = int(rng.choice(grid_locate_cell_candidates.get_cell_face_indices(int(cell))))
        point = tuple(
            grid_locate_cell_candidates.cell_centroids[cell]
            + 0.95
            * (
                grid_locate_cell_candidates.face_centroids[face]
                - grid_locate_cell_candidates.cell_centroids[cell]
            )
        )
        if perforations.check_cell_contains_point(grid_locate_cell_candidates, int(cell), point):
            found.append((point, int(cell)))
    return found[:count]


def search_radius_locate(
    grid_locate_cell_candidates: Grid, point: tuple[Number, Number, Number]
) -> Number:
    nearest = grid_locate_cell_candidates.find_nearest_cell(*point)
    return 0.5 * math.sqrt(
        grid_locate_cell_candidates.cell_length_x[nearest] ** 2
        + grid_locate_cell_candidates.cell_length_y[nearest] ** 2
    )


def one_at_a_time(
    grid_locate_cell_candidates: Grid,
    candidates: IntArray[OneDimension],
    point: tuple[Number, Number, Number],
) -> np.integer:
    for candidate in candidates:
        if perforations.check_cell_contains_point(grid_locate_cell_candidates, candidate, point):
            return candidate
    return None


DARCY_FT3_PER_DAY = 6.3283e-3  # mD*ft/cP*psi to ft3/day, no 2*pi

DECK = (
    "FIELD\nSPECGRID\n 3 3 2 1 F /\nDX\n 18*100 /\nDY\n 18*100 /\nDZ\n 18*20 /\n"
    "TOPS\n 9*8000 /\nPERMX\n 18*100 /\nPERMY\n 18*100 /\nPERMZ\n 18*10 /\nPORO\n 18*0.2 /\n"
)

PERMEABILITY, LENGTH, RADIUS, SKIN, EQUIVALENT_RADIUS = 100.0, 20.0, 0.25, 0.5, 15.0


def terms(**kwargs: Number) -> tuple[Number, Number]:
    perforation = Perforation(
        top_depth=8000.0,
        bottom_depth=8020.0,
        wellbore_radius=RADIUS,
        skin=SKIN,
        pressure_equivalent_radius=EQUIVALENT_RADIUS,
    )
    return resolve_connection_terms(
        perforation=perforation,
        grid=Grid.from_deck(DeckFile(DECK)),
        cell_index=4,
        partial_penetration_fraction=1.0,
        wellbore_radius=RADIUS,
        kx=PERMEABILITY,
        ky=PERMEABILITY,
        kz=10.0,
        **kwargs,
    )


def make_dipping_cell(*, dip: Number) -> Grid:
    """One 100 x 100 x 5 cell whose top and bottom fall by `dip` from its west side to its east."""
    coord = np.zeros((2, 2, 6))
    for j in range(2):
        for i in range(2):
            coord[j, i] = [100.0 * i, 100.0 * j, 0.0, 100.0 * i, 100.0 * j, 2000.0]
    zcorn = np.zeros((2, 2, 2))
    zcorn[0, :, 0] = 1000.0
    zcorn[0, :, 1] = 1000.0 + dip
    zcorn[1] = zcorn[0] + 5.0
    return make_corner_point_grid(
        coord=coord, zcorn=zcorn, metadata={"dimensions": (1, 1, 1)}, unit_system=UnitSystem.FIELD
    )


class TestVerticalCompletionLength:
    """A vertical perforation is as long as the cell is thick, however the cell dips."""

    @pytest.mark.parametrize("dip", [3.5, 10.0])
    def test_a_dipping_cell_gives_the_connection_factor_of_a_flat_cell_of_the_same_thickness(
        self, dip: Number
    ) -> None:
        def connection_factor(grid: Grid) -> Number:
            perforation = Perforation(
                top_depth=1000.0,
                bottom_depth=1010.0,
                wellbore_radius=RADIUS,
                direction=Orientation.Z,
            )
            return resolve_connection_terms(
                perforation=perforation,
                grid=grid,
                cell_index=0,
                partial_penetration_fraction=1.0,
                wellbore_radius=RADIUS,
                kx=PERMEABILITY,
                ky=PERMEABILITY,
                kz=10.0,
            )[0]

        flat = connection_factor(make_dipping_cell(dip=0.0))
        assert connection_factor(make_dipping_cell(dip=dip)) == pytest.approx(flat, rel=1e-6)


class TestHorizontalDrainageRadius:
    """A horizontal well's drainage radius follows the cell thickness, not its bounding box."""

    def test_a_slightly_dipping_cell_gives_the_connection_factor_of_a_flat_one(self) -> None:
        def connection_factor(grid: Grid) -> Number:
            perforation = Perforation(
                top_depth=1000.0,
                bottom_depth=1010.0,
                wellbore_radius=RADIUS,
                direction=Orientation.X,
            )
            return resolve_connection_terms(
                perforation=perforation,
                grid=grid,
                cell_index=0,
                partial_penetration_fraction=1.0,
                wellbore_radius=RADIUS,
                kx=PERMEABILITY,
                ky=PERMEABILITY,
                kz=10.0,
            )[0]

        flat = connection_factor(make_dipping_cell(dip=0.0))
        assert connection_factor(make_dipping_cell(dip=0.2)) == pytest.approx(flat, rel=1e-9)


class TestCellsWithoutFaces:
    """Wells in cells that have no faces."""

    def test_a_cell_without_faces_contains_no_point(self, grid: Grid) -> None:
        cells = np.flatnonzero(np.diff(grid.cell_face_offsets) == 0)
        assert len(cells) > 0
        for cell in cells[:25]:
            centre = tuple(grid.cell_centroids[cell])
            assert not perforations.check_cell_contains_point(grid, int(cell), centre)
            assert not perforations.check_cell_contains_point(grid, int(cell), (0.0, 0.0, -1e9))

    def test_locate_cell_never_returns_a_cell_without_faces(self, grid: Grid) -> None:
        rng = np.random.default_rng(5)
        without_faces = np.flatnonzero(np.diff(grid.cell_face_offsets) == 0)
        with_faces = np.flatnonzero(np.diff(grid.cell_face_offsets) > 0)
        points = [tuple(grid.cell_centroids[c]) for c in rng.choice(without_faces, 40)]
        for cell in rng.choice(with_faces, 60):
            face = int(rng.choice(grid.get_cell_face_indices(int(cell))))
            points.append(
                tuple(
                    grid.cell_centroids[cell]
                    + 0.9 * (grid.face_centroids[face] - grid.cell_centroids[cell])
                )
            )
        for point in points:
            found = perforations.locate_cell(grid, point, search_radius(grid, point))
            assert found is None or len(grid.get_cell_face_indices(int(found))) > 0
            if found is not None:
                assert perforations.check_cell_contains_point(grid, int(found), point)

    def test_a_point_inside_an_active_cell_is_not_claimed_by_a_neighbouring_cell_without_faces(
        self, grid: Grid
    ) -> None:
        # Whichever cells the fallback search lists first, the active cell holding the point wins.
        # A few distorted cells next to pinch-outs fail the containment test for their own
        # centroid, so no search could place a point in them; those are left out.
        rng = np.random.default_rng(11)
        with_faces = np.flatnonzero(np.diff(grid.cell_face_offsets) > 0)
        checked = 0
        for cell in rng.choice(with_faces, 300):
            point = tuple(grid.cell_centroids[cell])
            if not perforations.check_cell_contains_point(grid, int(cell), point):
                continue
            checked += 1
            assert perforations.locate_cell(grid, point, search_radius(grid, point)) == cell
        assert checked > 250

    def test_a_leg_inside_an_inactive_cell_gets_no_connections(self) -> None:
        grid = load("Johansen")
        cell = int(np.flatnonzero(grid.cell_statuses == 0)[10000])
        x, y, z = grid.cell_centroids[cell]
        legs = perforations.walk_segment_through_grid(
            grid=grid, start=(x, y, z), end=(x, y, z + 0.5), start_md=0.0, end_md=0.5
        )
        assert legs == []

    def test_legs_never_contain_a_cell_without_faces(self, grid: Grid) -> None:
        rng = np.random.default_rng(2)
        with_faces = np.flatnonzero(np.diff(grid.cell_face_offsets) > 0)
        for cell in rng.choice(with_faces, 120):
            face = int(rng.choice(grid.get_cell_face_indices(int(cell))))
            start = grid.cell_centroids[cell] + 0.8 * (
                grid.face_centroids[face] - grid.cell_centroids[cell]
            )
            direction = rng.normal(size=3)
            end = start + direction / np.linalg.norm(direction) * 4.0 * float(
                np.cbrt(grid.cell_volumes[cell])
            )
            legs = perforations.walk_segment_through_grid(
                grid=grid, start=tuple(start), end=tuple(end), start_md=0.0, end_md=100.0
            )
            previous_exit = 0.0
            for leg_cell, entry_md, exit_md in legs:
                assert len(grid.get_cell_face_indices(int(leg_cell))) > 0
                assert previous_exit <= entry_md < exit_md <= 100.0
                previous_exit = exit_md


class TestLocateCellCandidates:
    """Locating the cell a well position falls in."""

    def test_first_containing_cell_matches_testing_one_at_a_time(
        self, grid_locate_cell_candidates: Grid
    ) -> None:
        for point, _ in points_near_cell_faces(grid_locate_cell_candidates, 60):
            radius = search_radius_locate(grid_locate_cell_candidates, point)
            for scale in (1.0, 4.0, 16.0):
                candidates = grid_locate_cell_candidates.find_cells_in_radius(
                    *point, radius * scale
                )
                assert perforations.find_first_containing_cell(
                    grid_locate_cell_candidates, candidates, point
                ) == one_at_a_time(grid_locate_cell_candidates, candidates, point)

    def test_the_cell_holding_a_point_is_among_the_candidates_it_is_found_in(
        self, grid_locate_cell_candidates: Grid
    ) -> None:
        for point, _cell in points_near_cell_faces(grid_locate_cell_candidates, 60, seed=1):
            candidates = grid_locate_cell_candidates.find_cells_in_radius(
                *point, 4.0 * search_radius_locate(grid_locate_cell_candidates, point)
            )
            found = perforations.find_first_containing_cell(
                grid_locate_cell_candidates, candidates, point
            )
            assert found is not None
            assert perforations.check_cell_contains_point(
                grid_locate_cell_candidates, int(found), point
            )

    def test_a_point_in_none_of_the_candidates_gives_none(
        self, grid_locate_cell_candidates: Grid
    ) -> None:
        centre = grid_locate_cell_candidates.cell_centroids[0]
        candidates = grid_locate_cell_candidates.find_cells_in_radius(*centre, 1e4)
        far = (centre[0], centre[1], centre[2] - 1e6)
        assert (
            perforations.find_first_containing_cell(grid_locate_cell_candidates, candidates, far)
            is None
        )
        assert (
            perforations.find_first_containing_cell(
                grid_locate_cell_candidates, candidates[:0], tuple(centre)
            )
            is None
        )

    def test_a_cell_without_faces_is_never_returned(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            grid_locate_cell_candidates = load_grdecl(
                DATA_DIR / "dome.grdecl", unit_system=UnitSystem.FIELD
            )
        without_faces = np.flatnonzero(np.diff(grid_locate_cell_candidates.cell_face_offsets) == 0)
        with_faces = np.flatnonzero(np.diff(grid_locate_cell_candidates.cell_face_offsets) > 0)[
            :40
        ]
        candidates = np.concatenate([without_faces[:1], with_faces]).astype(np.int32)
        assert (
            perforations.find_first_containing_cell(
                grid_locate_cell_candidates, candidates, (0.0, 0.0, -1e9)
            )
            is None
        )

    def test_candidate_order_decides_between_two_containing_cells(
        self, grid_locate_cell_candidates: Grid
    ) -> None:
        # A point on a shared face lies in both neighbours; the first listed one wins either way.
        interior = np.flatnonzero((grid_locate_cell_candidates.face_cell_indices >= 0).all(axis=1))
        face = int(interior[len(interior) // 2])
        first, second = (int(cell) for cell in grid_locate_cell_candidates.face_cell_indices[face])
        point = tuple(grid_locate_cell_candidates.face_centroids[face])
        for order in ([first, second], [second, first]):
            candidates = np.array(order, dtype=np.int32)
            found = perforations.find_first_containing_cell(
                grid_locate_cell_candidates, candidates, point
            )
            assert found in order
            if perforations.check_cell_contains_point(
                grid_locate_cell_candidates, order[0], point
            ):
                assert found == order[0]

    def test_locate_cell_finds_a_cell_that_really_contains_the_point(
        self, grid_locate_cell_candidates: Grid
    ) -> None:
        for point, _ in points_near_cell_faces(grid_locate_cell_candidates, 80, seed=3):
            found = perforations.locate_cell(
                grid_locate_cell_candidates,
                point,
                search_radius_locate(grid_locate_cell_candidates, point),
            )
            assert found is not None
            assert perforations.check_cell_contains_point(
                grid_locate_cell_candidates, int(found), point
            )


class TestWellIndexConventions:
    """Well index conventions."""

    class TestOneConvention:
        def test_the_two_branches_agree_when_given_the_same_radius_and_no_regime_constant(
            self,
        ) -> None:
            peaceman = compute_peaceman_well_index(
                permeability=PERMEABILITY,
                interval_thickness=LENGTH,
                wellbore_radius=RADIUS,
                effective_drainage_radius=EQUIVALENT_RADIUS,
                skin_factor=SKIN,
                net_to_gross=1.0,
                regime_constant=0.0,
            )
            equivalent = compute_equivalent_radius_well_index(
                permeability=PERMEABILITY,
                cell_volume=1.0,
                completion_length=LENGTH,
                wellbore_radius=RADIUS,
                skin=SKIN,
                equivalent_radius=EQUIVALENT_RADIUS,
            )
            assert equivalent == pytest.approx(peaceman)

        def test_the_radial_flow_constant_turns_either_index_into_the_textbook_rate(self) -> None:
            textbook = (
                2
                * np.pi
                * DARCY_FT3_PER_DAY
                * PERMEABILITY
                * LENGTH
                / (np.log(EQUIVALENT_RADIUS / RADIUS) + SKIN)
            )
            equivalent = compute_equivalent_radius_well_index(
                permeability=PERMEABILITY,
                cell_volume=1.0,
                completion_length=LENGTH,
                wellbore_radius=RADIUS,
                skin=SKIN,
                equivalent_radius=EQUIVALENT_RADIUS,
            )
            peaceman = compute_peaceman_well_index(
                permeability=PERMEABILITY,
                interval_thickness=LENGTH,
                wellbore_radius=RADIUS,
                effective_drainage_radius=EQUIVALENT_RADIUS,
                skin_factor=SKIN,
                net_to_gross=1.0,
                regime_constant=0.0,
            )
            assert c.RADIAL_FLOW_CONSTANT_FIELD * equivalent == pytest.approx(textbook, rel=1e-3)
            assert c.RADIAL_FLOW_CONSTANT_FIELD * peaceman == pytest.approx(textbook, rel=1e-3)

        def test_the_index_is_the_conductivity_over_the_resistance_plus_skin(self) -> None:
            equivalent = compute_equivalent_radius_well_index(
                permeability=PERMEABILITY,
                cell_volume=1.0,
                completion_length=LENGTH,
                wellbore_radius=RADIUS,
                skin=SKIN,
                equivalent_radius=EQUIVALENT_RADIUS,
            )
            assert equivalent * (np.log(EQUIVALENT_RADIUS / RADIUS) + SKIN) == pytest.approx(
                PERMEABILITY * LENGTH
            )

    class TestRegimeConstant:
        def test_the_constant_is_steady_state_because_peacemans_radius_already_is(self) -> None:
            assert c.WELL_INDEX_REGIME_CONSTANT == 0.0

        def test_none_uses_the_constant_and_matches_an_explicit_value(self) -> None:
            default, _ = terms()
            explicit, _ = terms(regime_constant=0.0)
            assert default == explicit

        def test_a_given_value_changes_the_index_by_the_formula(self) -> None:
            zero, conductivity = terms(regime_constant=0.0)
            assert zero == pytest.approx(
                conductivity / (np.log(EQUIVALENT_RADIUS / RADIUS) + SKIN)
            )
            transient, _ = terms(regime_constant=0.5)
            assert transient < zero == terms()[0] < terms(regime_constant=-0.75)[0]

        def test_the_default_follows_the_runtime_constants(self) -> None:
            with ConstantsContext(Constants({"WELL_INDEX_REGIME_CONSTANT": 0.0})):
                overridden, _ = terms()
            assert overridden == pytest.approx(terms(regime_constant=0.0)[0])

        def test_the_run_spec_defaults_to_the_constant_and_a_deck_loads_zero(self) -> None:
            assert RunSpec().physics_options.well_index_regime_constant is None
            spec = load_run_spec(DeckFile(DECK + "TSTEP\n 5 /\n"))
            assert spec.physics_options.well_index_regime_constant == 0.0

        def test_a_user_can_set_it_on_the_run_spec_options(self) -> None:
            spec = RunSpec(
                unit_system=UnitSystem.FIELD,
                physics_options=PhysicsOptions(well_index_regime_constant=0.5),
            )
            assert spec.physics_options.well_index_regime_constant == 0.5

    class TestNetToGross:
        def test_the_equivalent_radius_function_scales_a_worked_out_thickness_only(self) -> None:
            base = dict(
                permeability=PERMEABILITY,
                cell_volume=1.0,
                completion_length=LENGTH,
                wellbore_radius=RADIUS,
                skin=SKIN,
                equivalent_radius=EQUIVALENT_RADIUS,
            )
            full = compute_equivalent_radius_well_index(**base)
            assert compute_equivalent_radius_well_index(**base, net_to_gross=0.5) == pytest.approx(
                0.5 * full
            )
            given = compute_equivalent_radius_well_index(**base, permeability_thickness=1500.0)
            assert compute_equivalent_radius_well_index(
                **base, permeability_thickness=1500.0, net_to_gross=0.5
            ) == pytest.approx(given)

        @pytest.fixture
        def non_cartesian(self, monkeypatch: pytest.MonkeyPatch) -> None:
            monkeypatch.setattr(
                "bores.wells.indices.wells.is_locally_cartesian", lambda grid, cell_index: False
            )

        def test_both_branches_apply_it_to_the_index_and_the_conductivity(
            self, monkeypatch: pytest.MonkeyPatch
        ) -> None:
    @pytest.mark.parametrize(
        ("radius_ratio", "skin"),
        [
            pytest.param(1.0, 0.0, id="as wide as the cell's radius"),
            pytest.param(1.0, -0.1, id="as wide, stimulated"),
            pytest.param(math.e, -1.0, id="skin that takes up the whole pressure drop"),
        ],
    )
    @pytest.mark.parametrize(
        "interval",
        [
            pytest.param({"top_depth": 0.0, "bottom_depth": 25.0}, id="depth"),
            pytest.param({"top_md": 0.0, "bottom_md": 25.0}, id="path"),
        ],
    )
    def test_no_pressure_drop_left_is_rejected(
        self, interval: dict[str, Number], radius_ratio: Number, skin: Number
    ) -> None:
        with pytest.raises(ValidationError, match="too wide"):
            self.resolve(interval=interval, radius_ratio=radius_ratio, skin=skin)

    @pytest.mark.parametrize(("radius_ratio", "skin"), [(1.001, 0.0), (1.0, 0.001)])
    def test_the_least_pressure_drop_still_gives_an_index(
        self, radius_ratio: Number, skin: Number
    ) -> None:
        index, _ = self.resolve(
            interval={"top_depth": 0.0, "bottom_depth": 25.0},
            radius_ratio=radius_ratio,
            skin=skin,
        )
        assert index == pytest.approx(25.0 / (math.log(radius_ratio) + skin))

    @staticmethod
    def resolve(
        *, interval: dict[str, Number], radius_ratio: Number, skin: Number
    ) -> tuple[Number, Number | None]:
        return resolve_connection_terms(
            perforation=Perforation(
                **interval,
                wellbore_radius=0.5,
                skin=skin,
                pressure_equivalent_radius=0.5 * radius_ratio,
            ),
            grid=make_cartesian_grid(nx=1, ny=1, nz=1, dx=100.0, dy=100.0, dz=25.0),
            cell_index=0,
            partial_penetration_fraction=1.0,
            wellbore_radius=0.5,
            kx=1.0,
            ky=1.0,
            kz=1.0,
        )

            cartesian_full, cartesian_conductivity = terms()
            cartesian_half, half_conductivity = terms(net_to_gross=0.5)
            assert cartesian_half == pytest.approx(0.5 * cartesian_full)
            assert half_conductivity == pytest.approx(0.5 * cartesian_conductivity)

            monkeypatch.setattr(
                "bores.wells.indices.wells.is_locally_cartesian", lambda grid, cell_index: False
            )
            full, conductivity = terms()
            half, scaled_conductivity = terms(net_to_gross=0.5)
            assert half == pytest.approx(0.5 * full)
            assert scaled_conductivity == pytest.approx(0.5 * conductivity)
            # The index is still the conductivity over the resistance plus skin
            assert half == pytest.approx(
                scaled_conductivity / (np.log(EQUIVALENT_RADIUS / RADIUS) + SKIN)
            )

        def test_a_given_kh_is_not_scaled_by_it(self, non_cartesian: None) -> None:
            perforation = Perforation(
                top_depth=8000.0,
                bottom_depth=8020.0,
                wellbore_radius=RADIUS,
                skin=SKIN,
                permeability_thickness=1500.0,
            )

            def with_ntg(net_to_gross: Number) -> tuple[Number, Number]:
                return resolve_connection_terms(
                    perforation=perforation,
                    grid=Grid.from_deck(DeckFile(DECK)),
                    cell_index=4,
                    partial_penetration_fraction=1.0,
                    wellbore_radius=RADIUS,
                    kx=PERMEABILITY,
                    ky=PERMEABILITY,
                    kz=10.0,
                    net_to_gross=net_to_gross,
                )

            assert with_ntg(0.5) == with_ntg(1.0)

        def test_the_compiled_path_applies_a_scalar_or_a_per_cell_net_to_gross(self) -> None:
            from bores.types import Orientation
            from bores.wells.compile import compile_perforations
            from bores.wells.factories import make_producer, make_wells

            grid = Grid.from_deck(DeckFile(DECK))
            well, _ = make_producer(
                name="P",
                perforation_depths=(8000.0, 8020.0),
                surface_location=(150.0, 150.0),
                target_bhp=1000.0,
            )
            permeabilities = {
                Orientation.X: np.full(grid.n_cells, 100.0),
                Orientation.Y: np.full(grid.n_cells, 100.0),
                Orientation.Z: np.full(grid.n_cells, 10.0),
            }

            def first_index(**kwargs: FloatArray[OneDimension] | Number) -> Number:
                compiled = compile_perforations(
                    names=["P"],
                    wells=make_wells(well),
                    grid=grid,
                    permeabilities=permeabilities,
                    **kwargs,
                )
                return float(compiled.well_indices[0])

            full = first_index()
            assert first_index(net_to_gross=0.5) == pytest.approx(0.5 * full)
            assert first_index(net_to_gross=np.full(grid.n_cells, 0.5)) == pytest.approx(
                0.5 * full
            )


class TestPeacemanRadiusOrientation:
    """The Peaceman radius of a cell is a property of the cell, not of how it is labelled."""

    CELL = (100.0, 10.0, 50.0)
    PERMEABILITY = (1.0, 100.0, 7.0)

    def test_it_reduces_to_the_isotropic_value_in_a_square_cell(self) -> None:
        radius = compute_3D_effective_drainage_radius(
            interval_thickness=(40.0, 40.0, 40.0),
            permeability=(5.0, 5.0, 5.0),
            well_orientation=Orientation.Z,
        )
        assert radius == pytest.approx(0.14 * math.sqrt(2.0) * 40.0)

    @pytest.mark.parametrize(
        ("orientation", "axes"),
        [(Orientation.X, (1, 2)), (Orientation.Y, (0, 2)), (Orientation.Z, (0, 1))],
    )
    def test_it_matches_the_two_dimensional_radius_of_the_plane_normal_to_the_well(
        self, orientation: Orientation, axes: tuple[int, int]
    ) -> None:
        first, second = axes
        radius = compute_3D_effective_drainage_radius(
            interval_thickness=self.CELL,
            permeability=self.PERMEABILITY,
            well_orientation=orientation,
        )
        expected = compute_2D_effective_drainage_radius(
            interval_thickness=(self.CELL[first], self.CELL[second]),
            permeability=(self.PERMEABILITY[first], self.PERMEABILITY[second]),
        )
        assert radius == pytest.approx(expected)


class TestPerforationLengthInCell:
    """A connection's well index is proportional to the length of perforation inside its cell."""

    def well_index_per_cell(self, depths: tuple[float, float]) -> FloatArray[OneDimension]:
        grid = make_cartesian_grid(nx=1, ny=1, nz=3, dx=50.0, dy=50.0, dz=50.0)
        well, _ = make_producer(
            "W",
            surface_location=(25.0, 25.0),
            perforation_depths=depths,
            reference_depth=75.0,
            target_bhp=1000.0,
        )
        index = build_well_index(
            grid,
            well,
            permeabilities={axis: np.full(3, 100.0) for axis in Orientation},
        )
        return np.array([perforation.well_index for perforation in index.perforations])

    def test_a_perforation_across_three_cells_equals_one_perforation_per_cell(self) -> None:
        across = self.well_index_per_cell((0.0, 150.0))
        assert across == pytest.approx(self.well_index_per_cell((0.0, 50.0))[0])
        assert across[0] == pytest.approx(across[1])

    def test_the_index_scales_with_the_length_perforated_in_a_cell(self) -> None:
        full = self.well_index_per_cell((0.0, 50.0))[0]
        assert self.well_index_per_cell((10.0, 35.0))[0] == pytest.approx(0.5 * full)


class TestEquivalentRadiusAgreesWithPeaceman:
    """Where a cell is square the equivalent radius is Peaceman's, so both routes give one index."""

    def test_a_square_cell_gives_the_same_well_index_by_either_route(self) -> None:
        dx = dz = 40.0
        peaceman = compute_peaceman_well_index(
            permeability=100.0,
            interval_thickness=dz,
            wellbore_radius=0.25,
            effective_drainage_radius=compute_3D_effective_drainage_radius(
                interval_thickness=(dx, dx, dz),
                permeability=(100.0, 100.0, 100.0),
                well_orientation=Orientation.Z,
            ),
            regime_constant=0.0,
        )
        equivalent = compute_equivalent_radius_well_index(
            permeability=100.0,
            cell_volume=dx * dx * dz,
            completion_length=dz,
            wellbore_radius=0.25,
            skin=0.0,
        )
        assert equivalent == pytest.approx(peaceman)


class TestWellboreAsWideAsItsCell:
    """A wellbore no narrower than the radius the cell's pressure stands for has no index."""

    @pytest.mark.parametrize(
        "perforation",
        [
            pytest.param(
                Perforation(
                    top_depth=0.0,
                    bottom_depth=25.0,
                    wellbore_radius=0.5,
                    direction=Orientation.Z,
                ),
                id="depth",
            ),
            pytest.param(Perforation(top_md=0.0, bottom_md=200.0, wellbore_radius=0.5), id="path"),
        ],
    )
    def test_it_is_rejected_rather_than_given_a_negative_index(
        self, perforation: Perforation
    ) -> None:
        with pytest.raises(ValidationError, match="too wide"):
            resolve_connection_terms(
                perforation=perforation,
                grid=make_cartesian_grid(nx=1, ny=1, nz=1, dx=1.0, dy=1.0, dz=25.0),
                cell_index=0,
                partial_penetration_fraction=1.0,
                wellbore_radius=perforation.wellbore_radius,
                kx=1.0,
                ky=1.0,
                kz=1.0,
            )

    def test_a_cell_that_nothing_flows_through_has_no_index(self) -> None:
        well_index, conductivity = resolve_connection_terms(
            perforation=Perforation(top_depth=0.0, bottom_depth=25.0, wellbore_radius=0.5),
            grid=make_cartesian_grid(nx=1, ny=1, nz=1, dx=100.0, dy=100.0, dz=25.0),
            cell_index=0,
            partial_penetration_fraction=1.0,
            wellbore_radius=0.5,
            kx=0.0,
            ky=0.0,
            kz=0.0,
        )
        assert (well_index, conductivity) == (0.0, 0.0)
