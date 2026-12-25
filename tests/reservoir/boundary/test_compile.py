"""Tests for `bores.reservoir.boundary.compile`."""

import types

import numpy as np
import pytest

from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.boundary.aquifers.carter_tracy import CarterTracyAquifer
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.reservoir.boundary.base import BoundaryCondition, FluxBasis
from bores.reservoir.boundary.compile import (
    CompiledBoundaryConditions,
    compile_boundary_conditions,
    restrict_to_faces,
)
from bores.reservoir.boundary.conditions import BoundaryRegion
from bores.reservoir.boundary.factories import make_boundary_conditions
from bores.reservoir.boundary.types import ConstantFluxBoundary
from bores.types import Number, UnitSystem

AQUIFER_PRESSURE = 4000.0
WATER_GRADIENT = 0.45
DEPTH_OFFSET = 100.0


def make_aquifer(kind: str, **datum: Number) -> BoundaryCondition:
    if kind == "fetkovich":
        return FetkovichAquifer(
            initial_pressure=AQUIFER_PRESSURE,
            aquifer_productivity_index=50.0,
            initial_aquifer_water_volume=1e9,
            aquifer_compressibility=3e-6,
            **datum,
        )
    return CarterTracyAquifer(
        initial_pressure=AQUIFER_PRESSURE,
        aquifer_constant=300.0,
        dimensionless_time_scale=0.05,
        **datum,
    )


def compile_bottom(condition: BoundaryCondition, *, nx: int = 2) -> tuple:
    grid = make_cartesian_grid(nx=nx, ny=1, nz=2, dx=10.0, dy=10.0, dz=5.0)
    reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
    conditions = make_boundary_conditions(
        grid, sides={"bottom": condition}, unit_system=UnitSystem.FIELD
    )
    compiled = compile_boundary_conditions(conditions, reservoir, dtype=np.float64)  # type: ignore[arg-type]
    return compiled, grid


class TestAquiferDatum:
    """An aquifer's pressure is given at its datum depth and is used at its connections."""

    @pytest.mark.parametrize("kind", ["carter_tracy", "fetkovich"])
    @pytest.mark.parametrize("offset", [-DEPTH_OFFSET, 0.0, DEPTH_OFFSET])
    def test_the_pressure_is_moved_from_the_datum_to_the_depth_of_the_connections(
        self, kind: str, offset: Number
    ) -> None:
        probe, grid = compile_bottom(make_aquifer(kind))
        connection_depth = float(np.mean(grid.cell_center_depths[probe.aquifers.owner_cells]))
        compiled, _ = compile_bottom(
            make_aquifer(
                kind, datum_depth=connection_depth + offset, water_gradient=WATER_GRADIENT
            )
        )
        assert compiled.aquifers.initial_pressures[0] == pytest.approx(
            AQUIFER_PRESSURE - WATER_GRADIENT * offset, rel=1e-12
        )

    @pytest.mark.parametrize("kind", ["carter_tracy", "fetkovich"])
    def test_an_aquifer_without_a_datum_keeps_its_pressure(self, kind: str) -> None:
        compiled, _ = compile_bottom(make_aquifer(kind))
        assert compiled.aquifers.initial_pressures[0] == AQUIFER_PRESSURE

    def test_a_fetkovich_aquifer_keeps_its_compressibility_and_water_volume(self) -> None:
        probe, grid = compile_bottom(make_aquifer("fetkovich"))
        connection_depth = float(np.mean(grid.cell_center_depths[probe.aquifers.owner_cells]))
        compiled, _ = compile_bottom(
            make_aquifer(
                "fetkovich",
                datum_depth=connection_depth + DEPTH_OFFSET,
                water_gradient=WATER_GRADIENT,
            )
        )
        before = probe.aquifers.encroachable_waters[0] / probe.aquifers.initial_pressures[0]
        after = compiled.aquifers.encroachable_waters[0] / compiled.aquifers.initial_pressures[0]
        assert after == pytest.approx(before, rel=1e-12)

    @pytest.mark.parametrize("kind", ["carter_tracy", "fetkovich"])
    def test_the_datum_survives_a_conversion_there_and_back(self, kind: str) -> None:
        aquifer = make_aquifer(kind, datum_depth=8400.0, water_gradient=WATER_GRADIENT)
        back = aquifer.convert(UnitSystem.METRIC).convert(UnitSystem.FIELD)
        assert back.datum_depth == pytest.approx(8400.0, rel=1e-9)  # type: ignore[attr-defined]
        assert back.water_gradient == pytest.approx(WATER_GRADIENT, rel=1e-9)  # type: ignore[attr-defined]


def compile_flux(flux: Number) -> CompiledBoundaryConditions:
    compiled, _ = compile_bottom(ConstantFluxBoundary(flux=flux), nx=4)
    return compiled


class TestRestrictToFaces:
    """Faces that have no solver row hand their share of an influx to the faces that do."""

    def test_an_aquifers_weights_add_up_to_one_over_the_faces_kept(self) -> None:
        compiled, _ = compile_bottom(make_aquifer("fetkovich"), nx=4)
        positions = compiled.aquifers.face_positions
        usable = np.zeros(compiled.n_boundary_faces, dtype=np.bool_)
        usable[positions[:3]] = True
        restricted = restrict_to_faces(compiled, usable=usable)
        assert restricted.aquifers.face_positions.tolist() == positions[:3].tolist()
        assert restricted.aquifers.region_offsets.tolist() == [0, 3]
        assert restricted.aquifers.face_weights.sum() == pytest.approx(1.0, rel=1e-12)
        ratio = restricted.aquifers.face_weights / compiled.aquifers.face_weights[:3]
        assert np.allclose(ratio, ratio[0])

    def test_a_total_flux_is_still_the_total_over_the_faces_kept(self) -> None:
        compiled = compile_flux(1000.0)
        positions = np.flatnonzero(compiled.static_flux_values != 0.0)
        usable = np.zeros(compiled.n_boundary_faces, dtype=np.bool_)
        usable[positions[:2]] = True
        restricted = restrict_to_faces(compiled, usable=usable)
        assert restricted.static_flux_values[positions[:2]].sum() == pytest.approx(1000.0)
        assert np.all(restricted.static_flux_values[positions[2:]] == 0.0)

    def test_an_aquifer_left_with_no_face_delivers_nothing(self) -> None:
        compiled, _ = compile_bottom(make_aquifer("carter_tracy"), nx=2)
        usable = np.zeros(compiled.n_boundary_faces, dtype=np.bool_)
        with pytest.warns(UserWarning, match="no cell"):
            restricted = restrict_to_faces(compiled, usable=usable)
        assert restricted.aquifers.aquifer_constants[0] == 0.0


class TestTotalFlux:
    """A total flux is the total however many sides it is given for and whoever takes its faces."""

    def test_one_total_flux_given_for_two_sides_is_the_total(self) -> None:
        grid = make_cartesian_grid(nx=3, ny=2, nz=1, dx=10.0, dy=10.0, dz=5.0)
        reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
        flux = ConstantFluxBoundary(flux=1000.0)
        conditions = make_boundary_conditions(
            grid, sides={"west": flux, "east": flux}, unit_system=UnitSystem.FIELD
        )
        compiled = compile_boundary_conditions(conditions, reservoir, dtype=np.float64)  # type: ignore[arg-type]
        assert compiled.static_flux_values.sum() == pytest.approx(1000.0)

    def test_the_faces_a_later_region_leaves_share_the_total(self) -> None:
        compiled = compile_flux(1000.0)
        positions = np.flatnonzero(compiled.static_flux_values != 0.0)
        grid = make_cartesian_grid(nx=4, ny=1, nz=2, dx=10.0, dy=10.0, dz=5.0)
        reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
        conditions = make_boundary_conditions(
            grid, sides={"bottom": ConstantFluxBoundary(flux=1000.0)}, unit_system=UnitSystem.FIELD
        )
        taken = BoundaryRegion(
            name="taken",
            face_positions=positions[:1],
            condition=ConstantFluxBoundary(flux=7.0, basis=FluxBasis.PER_FACE),
        )
        compiled = compile_boundary_conditions(
            conditions.add_region(taken),
            reservoir,
            dtype=np.float64,  # type: ignore[arg-type]
        )
        others = np.setdiff1d(positions, positions[:1])
        assert compiled.static_flux_values[others].sum() == pytest.approx(1000.0)
