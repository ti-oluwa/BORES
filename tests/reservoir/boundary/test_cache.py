"""Tests for `bores.reservoir.boundary.cache`: sign, phase pressures and phase tags."""

import types

import numpy as np
import pytest

from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.boundary.aquifers.carter_tracy import CarterTracyAquifer
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer
from bores.reservoir.boundary.cache import (
    commit_boundary_conditions,
    compute_boundary_cache,
    evaluate_aquifer_step,
)
from bores.reservoir.boundary.compile import (
    NO_PHASE_TAG,
    PHASE_TAGS,
    compile_boundary_conditions,
)
from bores.reservoir.boundary.factories import make_boundary_conditions
from bores.reservoir.boundary.types import (
    ConstantFluxBoundary,
    ConstantPressureBoundary,
    ProductivityIndexBoundary,
)
from bores.reservoir.boundary.workspace import build_aquifer_workspace
from bores.types import FluidPhase, UnitSystem
from bores.wells.runtime.compile import FluidPhaseTag

PRODUCTIVITY_INDEX = 2.0
BOUNDARY_PRESSURE = 3000.0


def compile_side(condition: object, *, default: object | None = None):
    grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
    reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
    conditions = make_boundary_conditions(
        grid,
        sides={"west": condition},  # type: ignore[arg-type]
        default=default,  # type: ignore[arg-type]
        unit_system=UnitSystem.FIELD,
    )
    return compile_boundary_conditions(conditions, reservoir, dtype=np.float64)  # type: ignore[arg-type]


class TestFluxSign:
    """Flux is positive into the reservoir, and its derivative is that with the owner pressure."""

    def test_a_productivity_index_face_above_cell_pressure_flows_in(self) -> None:
        compiled = compile_side(
            ProductivityIndexBoundary(
                pressure_boundary=BOUNDARY_PRESSURE, productivity_index=PRODUCTIVITY_INDEX
            )
        )
        pressure = np.array([2500.0, 2500.0])
        cache = compute_boundary_cache(
            compiled=compiled,
            aquifer_workspace=build_aquifer_workspace(compiled.aquifers, dtype=np.float64),
            pressure=pressure,
            time=1.0,
            dtype=np.float64,
        )
        face = compiled.productivity_indices.face_positions[0]
        assert cache.flux_values[face] == PRODUCTIVITY_INDEX * (BOUNDARY_PRESSURE - 2500.0)
        assert cache.flux_values[face] > 0.0
        assert cache.flux_derivatives[face] == -PRODUCTIVITY_INDEX

    def test_a_fetkovich_aquifer_above_cell_pressure_flows_in(self) -> None:
        compiled = compile_side(
            FetkovichAquifer(
                initial_pressure=BOUNDARY_PRESSURE,
                aquifer_productivity_index=50.0,
                initial_aquifer_water_volume=1e9,
                aquifer_compressibility=3e-6,
            )
        )
        workspace = build_aquifer_workspace(compiled.aquifers, dtype=np.float64)
        cache = compute_boundary_cache(
            compiled=compiled,
            aquifer_workspace=workspace,
            pressure=np.array([2000.0, 2000.0]),
            time=1.0,
            dtype=np.float64,
        )
        face = compiled.aquifers.face_positions[0]
        assert cache.flux_values[face] > 0.0
        assert cache.flux_derivatives[face] < 0.0


class TestPhasePressures:
    """A face compares its boundary pressure with the pressure of the phase it carries."""

    @pytest.mark.parametrize(
        ("phase", "column"), [(FluidPhase.OIL, 0), (FluidPhase.WATER, 1), (FluidPhase.GAS, 2)]
    )
    def test_a_productivity_index_face_reads_its_own_phase(
        self, phase: FluidPhase, column: int
    ) -> None:
        compiled = compile_side(
            ProductivityIndexBoundary(
                pressure_boundary=BOUNDARY_PRESSURE,
                productivity_index=PRODUCTIVITY_INDEX,
                phase=phase,
            )
        )
        phase_pressures = np.array([[2500.0, 2400.0, 2300.0], [2500.0, 2400.0, 2300.0]])
        cache = compute_boundary_cache(
            compiled=compiled,
            aquifer_workspace=build_aquifer_workspace(compiled.aquifers, dtype=np.float64),
            pressure=phase_pressures[:, 0],
            time=1.0,
            dtype=np.float64,
            phase_pressures=phase_pressures,
        )
        face = compiled.productivity_indices.face_positions[0]
        assert cache.flux_values[face] == PRODUCTIVITY_INDEX * (
            BOUNDARY_PRESSURE - phase_pressures[0, column]
        )

    def test_without_phase_pressures_the_cell_pressure_is_read(self) -> None:
        compiled = compile_side(
            ProductivityIndexBoundary(
                pressure_boundary=BOUNDARY_PRESSURE,
                productivity_index=PRODUCTIVITY_INDEX,
                phase=FluidPhase.GAS,
            )
        )
        cache = compute_boundary_cache(
            compiled=compiled,
            aquifer_workspace=build_aquifer_workspace(compiled.aquifers, dtype=np.float64),
            pressure=np.array([2500.0, 2500.0]),
            time=1.0,
            dtype=np.float64,
        )
        face = compiled.productivity_indices.face_positions[0]
        assert cache.flux_values[face] == PRODUCTIVITY_INDEX * (BOUNDARY_PRESSURE - 2500.0)


class TestCompiledPhaseTags:
    """Each face keeps the phase of its condition, `-1` where it carries none."""

    def test_the_tags_are_those_of_the_well_phase_tags(self) -> None:
        assert PHASE_TAGS == {
            FluidPhase.OIL: FluidPhaseTag.OIL,
            FluidPhase.WATER: FluidPhaseTag.WATER,
            FluidPhase.GAS: FluidPhaseTag.GAS,
        }

    def test_a_flux_face_has_its_phase_and_no_inflow_phase(self) -> None:
        compiled = compile_side(ConstantFluxBoundary(flux=10.0, phase=FluidPhase.GAS))
        flux_faces = compiled.static_flux_values != 0.0
        assert np.all(compiled.static_flux_phases[flux_faces] == PHASE_TAGS[FluidPhase.GAS])
        assert np.all(compiled.static_inflow_phases == NO_PHASE_TAG)

    def test_a_pressure_face_has_its_inflow_phase_and_no_flux_phase(self) -> None:
        compiled = compile_side(
            ConstantPressureBoundary(pressure=BOUNDARY_PRESSURE, inflow_phase=FluidPhase.GAS)
        )
        assert np.all(
            compiled.static_inflow_phases[compiled.static_is_dirichlet]
            == PHASE_TAGS[FluidPhase.GAS]
        )
        assert np.all(compiled.static_flux_phases == NO_PHASE_TAG)

    def test_the_default_phase_is_water(self) -> None:
        compiled = compile_side(ConstantFluxBoundary(flux=10.0))
        assert compiled.static_flux_phases.max() == PHASE_TAGS[FluidPhase.WATER]


class TestAquiferPhasePressure:
    """An aquifer carries water, so it reads the water pressure of the cells it touches."""

    def test_a_higher_water_pressure_means_less_influx(self) -> None:
        compiled = compile_side(
            FetkovichAquifer(
                initial_pressure=BOUNDARY_PRESSURE,
                aquifer_productivity_index=50.0,
                initial_aquifer_water_volume=1e9,
                aquifer_compressibility=3e-6,
            )
        )
        workspace = build_aquifer_workspace(compiled.aquifers, dtype=np.float64)
        oil_pressure = np.full(2, 2000.0)
        phase_pressures = np.column_stack([oil_pressure, oil_pressure + 150.0, oil_pressure])
        face = compiled.aquifers.face_positions[0]

        def influx(*, pressures: np.ndarray | None) -> float:
            cache = compute_boundary_cache(
                compiled=compiled,
                aquifer_workspace=workspace,
                pressure=oil_pressure,
                time=1.0,
                dtype=np.float64,
                phase_pressures=pressures,
            )
            return float(cache.flux_values[face])

        assert influx(pressures=phase_pressures) < influx(pressures=None)


class TestPhasePressuresDefault:
    """Leaving `phase_pressures` out is the same as giving every phase the cell pressure."""

    def test_the_default_is_bitwise_the_pressure_of_every_phase(self) -> None:
        compiled = compile_side(
            ProductivityIndexBoundary(
                pressure_boundary=BOUNDARY_PRESSURE, productivity_index=PRODUCTIVITY_INDEX
            )
        )
        pressure = np.array([2437.5, 2611.25])
        workspace = build_aquifer_workspace(compiled.aquifers, dtype=np.float64)

        def flux(*, phase_pressures: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
            cache = compute_boundary_cache(
                compiled=compiled,
                aquifer_workspace=workspace,
                pressure=pressure,
                time=1.0,
                dtype=np.float64,
                phase_pressures=phase_pressures,
            )
            return cache.flux_values, cache.flux_derivatives

        default = flux(phase_pressures=None)
        every_phase = flux(phase_pressures=np.column_stack([pressure, pressure, pressure]))
        np.testing.assert_array_equal(default[0], every_phase[0])
        np.testing.assert_array_equal(default[1], every_phase[1])


class TestCommit:
    """An accepted step moves every aquifer's committed state to the step's end."""

    FETKOVICH = FetkovichAquifer(
        initial_pressure=BOUNDARY_PRESSURE,
        aquifer_productivity_index=50.0,
        initial_aquifer_water_volume=1e9,
        aquifer_compressibility=3e-6,
    )
    CARTER_TRACY = CarterTracyAquifer(
        initial_pressure=BOUNDARY_PRESSURE, aquifer_constant=300.0, dimensionless_time_scale=0.05
    )
    PRESSURE = np.array([2800.0, 2700.0])

    def compile_aquifers(self):
        grid = make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0)
        reservoir = types.SimpleNamespace(grid=grid, unit_system=UnitSystem.FIELD)
        conditions = make_boundary_conditions(
            grid,
            sides={"west": self.FETKOVICH, "east": self.CARTER_TRACY},  # type: ignore[dict-item]
            unit_system=UnitSystem.FIELD,
        )
        compiled = compile_boundary_conditions(conditions, reservoir, dtype=np.float64)  # type: ignore[arg-type]
        assert compiled.aquifers.kinds.shape[0] == 2
        return compiled

    def test_every_aquifer_row_takes_what_the_step_evaluates(self) -> None:
        compiled = self.compile_aquifers()
        workspace = build_aquifer_workspace(compiled.aquifers, dtype=np.float64)
        expected = []
        for row in range(2):
            boundary_pressure = self.PRESSURE[compiled.aquifers.owner_cells[row]]
            expected.append(
                evaluate_aquifer_step(
                    compiled.aquifers, workspace, row, boundary_pressure, 4.0
                )
            )
        commit_boundary_conditions(
            compiled=compiled, aquifer_workspace=workspace, pressure=self.PRESSURE, time=4.0
        )
        for row, (influx, aquifer_pressure, dimensionless_time, _) in enumerate(expected):
            assert influx > 0.0
            assert workspace.previous_time[row] == 4.0
            assert workspace.previous_cumulative_influx[row] == influx
            assert workspace.previous_aquifer_pressure[row] == aquifer_pressure
            assert workspace.previous_dimensionless_time[row] == dimensionless_time

    def test_a_fetkovich_aquifer_at_a_steady_pressure_gives_the_same_in_three_steps_as_in_one(
        self,
    ) -> None:
        compiled = self.compile_aquifers()
        stepped = build_aquifer_workspace(compiled.aquifers, dtype=np.float64)
        for time in (1.0, 2.0, 3.0):
            commit_boundary_conditions(
                compiled=compiled, aquifer_workspace=stepped, pressure=self.PRESSURE, time=time
            )
        whole = build_aquifer_workspace(compiled.aquifers, dtype=np.float64)
        commit_boundary_conditions(
            compiled=compiled, aquifer_workspace=whole, pressure=self.PRESSURE, time=3.0
        )
        fetkovich = int(np.flatnonzero(compiled.aquifers.kinds == 1)[0])
        assert stepped.previous_time[fetkovich] == 3.0
        np.testing.assert_allclose(
            stepped.previous_cumulative_influx[fetkovich],
            whole.previous_cumulative_influx[fetkovich],
            rtol=1e-12,
        )
