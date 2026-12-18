"""Tests for `bores.blackoil.caches.transmissibility`."""

import typing
from types import SimpleNamespace

import numpy as np
import pytest

from bores.blackoil.caches import mobility as mobility_module
from bores.blackoil.caches import pvt as pvt_module
from bores.blackoil.caches.mobility import MobilityCache
from bores.blackoil.caches.pvt import PVTCache
from bores.blackoil.caches.transmissibility import (
    TransmissibilityCache,
    compute_transmissibility_cache,
)
from bores.reservoir.model import Reservoir
from bores.types import FloatArray, FluidPhase, Number, OneDimension, UnitSystem

DTYPE = np.float64
DEPTHS = np.array([0.0, 10.0, 20.0])

# The hydrostatic gradient of a density, in the pressure unit of each system, per unit of depth:
# `density * g / unit of pressure`, worked out here from the standard acceleration and the
# conversion of each system rather than read from `bores.constants`.
GRADIENT_OF_ONE_DENSITY_UNIT = {
    UnitSystem.FIELD: 1.0 / 144.0,  # psi per (lbm/ft³ · ft)
    UnitSystem.METRIC: 9.80665 / 1.0e5,  # bar per (kg/m³ · m)
    UnitSystem.SI: 9.80665,  # Pa per (kg/m³ · m)
}
DENSITY = {
    UnitSystem.FIELD: (62.4, 40.0, 5.0),
    UnitSystem.METRIC: (1000.0, 800.0, 80.0),
    UnitSystem.SI: (1000.0, 800.0, 80.0),
}


def make_reservoir(
    *,
    depths: FloatArray[OneDimension] = DEPTHS,  # type: ignore[arg-type]
    geometric: Number = 2.0,
    unit_system: UnitSystem,  # type: ignore[arg-type]
) -> Reservoir:
    """A column of cells, one connection between each pair, standing in for a `Reservoir`."""
    n_cells = len(depths)
    connections = np.column_stack([np.arange(n_cells - 1), np.arange(1, n_cells)])
    grid = SimpleNamespace(
        interior_face_indices=np.arange(n_cells - 1),
        face_cell_indices=connections,
        cell_centroids=np.column_stack([np.zeros(n_cells), np.zeros(n_cells), depths]),
    )
    return typing.cast(
        "Reservoir",
        SimpleNamespace(
            grid=grid,
            unit_system=unit_system,
            transmissibilities=SimpleNamespace(interior=np.full(n_cells - 1, geometric)),
        ),
    )


def make_caches(
    *,
    water_density: Number,
    oil_density: Number,
    gas_density: Number,
    n_cells: int = 3,
) -> tuple[PVTCache, MobilityCache]:
    pvt = pvt_module.make_new_cache(n_cells, dtype=DTYPE)
    pvt.water_density[:] = water_density
    pvt.oil_density[:] = oil_density
    pvt.gas_density[:] = gas_density
    pvt.water_viscosity[:] = 1.0
    pvt.oil_viscosity[:] = 2.0
    pvt.gas_viscosity[:] = 0.02
    mobility = mobility_module.make_new_cache(n_cells, dtype=DTYPE)
    mobility.water_mobility[:] = 1.0 * np.arange(1, n_cells + 1)
    mobility.oil_mobility[:] = 10.0 * np.arange(1, n_cells + 1)
    mobility.gas_mobility[:] = 100.0 * np.arange(1, n_cells + 1)
    return pvt, mobility


def compute(
    *,
    pressure: FloatArray[OneDimension],
    unit_system: UnitSystem = UnitSystem.FIELD,
    densities: tuple[Number, Number, Number] | None = None,
    **options: bool | FloatArray[OneDimension],
) -> TransmissibilityCache:
    water, oil, gas = densities if densities is not None else DENSITY[unit_system]
    pvt, mobility = make_caches(water_density=water, oil_density=oil, gas_density=gas)
    zero = np.zeros(len(pressure))
    return compute_transmissibility_cache(
        reservoir=make_reservoir(unit_system=unit_system),
        pvt_cache=pvt,
        mobility_cache=mobility,
        pressure=pressure,
        reference_phase=FluidPhase.OIL,
        oil_water_capillary_pressure=zero,
        gas_oil_capillary_pressure=zero,
        gas_water_capillary_pressure=zero,
        dtype=DTYPE,
        **options,  # type: ignore[arg-type]
    )


def hydrostatic_pressure(
    density: Number, *, unit_system: UnitSystem, datum: Number = 3000.0
) -> FloatArray[OneDimension]:
    return datum + density * GRADIENT_OF_ONE_DENSITY_UNIT[unit_system] * DEPTHS  # type: ignore[return-value]


class TestGravityTerm:
    """The potential difference holds the weight of the fluid in the unit system's pressure unit."""

    @pytest.mark.parametrize("unit_system", [UnitSystem.FIELD, UnitSystem.METRIC, UnitSystem.SI])
    @pytest.mark.parametrize("phase", ["water", "oil", "gas"])
    def test_a_phase_in_hydrostatic_equilibrium_has_no_potential_difference(
        self, unit_system: UnitSystem, phase: str
    ) -> None:
        density = DENSITY[unit_system][("water", "oil", "gas").index(phase)]
        cache = compute(
            pressure=hydrostatic_pressure(density, unit_system=unit_system),
            unit_system=unit_system,
        )
        difference = getattr(cache, f"{phase}_potential_difference")
        assert difference == pytest.approx(0.0, abs=1e-9 * 3000.0)

    def test_the_weight_of_a_foot_of_water_is_the_known_gradient(self) -> None:
        """Water of 62.4 lbm/ft³ weighs 0.4333 psi per foot."""
        cache = compute(pressure=np.full(3, 3000.0), densities=(62.4, 62.4, 62.4))
        # Pressure is the same in every cell, so the potential difference is the weight alone
        assert cache.water_potential_difference == pytest.approx([0.4333333 * 10.0] * 2, rel=1e-5)

    def test_the_weight_of_a_metre_of_water_is_the_known_gradient(self) -> None:
        """Water of 1000 kg/m³ weighs about 0.0981 bar per metre."""
        cache = compute(
            pressure=np.full(3, 300.0),
            unit_system=UnitSystem.METRIC,
            densities=(1000.0, 1000.0, 1000.0),
        )
        assert cache.water_potential_difference == pytest.approx([0.980665] * 2, rel=1e-6)

    def test_the_gravity_term_is_in_the_scale_of_the_pressures(self) -> None:
        """A potential that is not in the pressure unit is many orders of magnitude off."""
        cache = compute(pressure=hydrostatic_pressure(62.4, unit_system=UnitSystem.FIELD))
        assert np.abs(cache.oil_potential_difference).max() < 1e3

    def test_without_gravity_the_potential_difference_is_the_pressure_difference(self) -> None:
        pressure = np.array([3000.0, 2990.0, 2995.0])
        cache = compute(pressure=pressure, gravity_enabled=False)  # type: ignore[arg-type]
        expected = pressure[:-1] - pressure[1:]
        for phase in ("water", "oil", "gas"):
            assert getattr(cache, f"{phase}_potential_difference") == pytest.approx(expected)

    def test_at_the_same_pressure_a_phase_flows_down_out_of_the_shallower_cell(self) -> None:
        cache = compute(pressure=np.full(3, 3000.0))
        assert list(cache.water_upstream_cell) == [0, 1]
        assert (cache.water_potential_difference > 0.0).all()


class TestUpwinding:
    """A connection takes the mobility of the cell the phase flows out of."""

    def test_a_phase_flowing_from_the_owner_takes_the_owners_mobility(self) -> None:
        cache = compute(pressure=np.array([3100.0, 3000.0, 2900.0]), gravity_enabled=False)  # type: ignore[arg-type]
        assert list(cache.oil_upstream_cell) == [0, 1]
        assert cache.oil_transmissibility == pytest.approx([2.0 * 10.0, 2.0 * 20.0])

    def test_a_phase_flowing_from_the_neighbour_takes_the_neighbours_mobility(self) -> None:
        cache = compute(pressure=np.array([2900.0, 3000.0, 3100.0]), gravity_enabled=False)  # type: ignore[arg-type]
        assert list(cache.oil_upstream_cell) == [1, 2]
        assert cache.oil_transmissibility == pytest.approx([2.0 * 20.0, 2.0 * 30.0])

    def test_the_phases_can_flow_in_opposite_directions(self) -> None:
        """In a column at the oil's hydrostatic pressure the water sinks and the gas rises."""
        cache = compute(pressure=hydrostatic_pressure(40.0, unit_system=UnitSystem.FIELD))
        assert list(cache.water_upstream_cell) == [0, 1]
        assert list(cache.gas_upstream_cell) == [1, 2]

    def test_a_tie_is_upwind_of_the_owner(self) -> None:
        cache = compute(pressure=np.full(3, 3000.0), gravity_enabled=False)
        assert list(cache.water_upstream_cell) == [0, 1]

    def test_the_face_properties_are_those_of_the_upstream_cell(self) -> None:
        pvt, mobility = make_caches(water_density=60.0, oil_density=40.0, gas_density=5.0)
        pvt.water_viscosity[:] = [1.0, 1.1, 1.2]
        pvt.water_density[:] = [60.0, 61.0, 62.0]
        pressure = np.array([2900.0, 3000.0, 3100.0])
        zero = np.zeros(3)
        cache = compute_transmissibility_cache(
            reservoir=make_reservoir(unit_system=UnitSystem.FIELD),
            pvt_cache=pvt,
            mobility_cache=mobility,
            pressure=pressure,  # type: ignore[arg-type]
            reference_phase=FluidPhase.OIL,
            oil_water_capillary_pressure=zero,
            gas_oil_capillary_pressure=zero,
            gas_water_capillary_pressure=zero,
            gravity_enabled=False,
            dtype=DTYPE,
        )
        assert list(cache.water_upstream_cell) == [1, 2]
        assert cache.water_face_viscosity == pytest.approx([1.1, 1.2])
        assert cache.water_face_density == pytest.approx([61.0, 62.0])

    def test_the_total_is_the_sum_of_the_phases(self) -> None:
        cache = compute(pressure=np.array([3100.0, 3000.0, 2900.0]), gravity_enabled=False)  # type: ignore[arg-type]
        assert cache.total_transmissibility == pytest.approx(
            cache.water_transmissibility + cache.oil_transmissibility + cache.gas_transmissibility
        )

    def test_the_geometric_transmissibility_scales_every_phase(self) -> None:
        pvt, mobility = make_caches(water_density=60.0, oil_density=40.0, gas_density=5.0)
        zero = np.zeros(3)
        reservoir = make_reservoir(unit_system=UnitSystem.FIELD, geometric=5.0)
        cache = compute_transmissibility_cache(
            reservoir=reservoir,
            pvt_cache=pvt,
            mobility_cache=mobility,
            pressure=np.array([3100.0, 3000.0, 2900.0]),  # type: ignore[arg-type]
            reference_phase=FluidPhase.OIL,
            oil_water_capillary_pressure=zero,
            gas_oil_capillary_pressure=zero,
            gas_water_capillary_pressure=zero,
            gravity_enabled=False,
            dtype=DTYPE,
        )
        assert cache.water_transmissibility == pytest.approx([5.0 * 1.0, 5.0 * 2.0])


class TestCapillaryPressure:
    """The phase pressures that set the potentials include the capillary pressures."""

    def test_the_water_potential_follows_the_water_pressure(self) -> None:
        pressure = np.full(3, 3000.0)
        pcow = np.array([0.0, 10.0, 0.0])
        zero = np.zeros(3)
        pvt, mobility = make_caches(water_density=0.0, oil_density=0.0, gas_density=0.0)
        cache = compute_transmissibility_cache(
            reservoir=make_reservoir(unit_system=UnitSystem.FIELD),
            pvt_cache=pvt,
            mobility_cache=mobility,
            pressure=pressure,
            reference_phase=FluidPhase.OIL,
            oil_water_capillary_pressure=pcow,  # type: ignore[arg-type]
            gas_oil_capillary_pressure=zero,
            gas_water_capillary_pressure=zero,
            dtype=DTYPE,
        )
        # Pw = Po - Pcow: the middle cell's water is at 2990
        assert cache.water_potential_difference == pytest.approx([10.0, -10.0])
        assert cache.oil_potential_difference == pytest.approx([0.0, 0.0])

    def test_capillary_pressure_can_be_left_out(self) -> None:
        pcow = np.array([0.0, 10.0, 0.0])
        zero = np.zeros(3)
        pvt, mobility = make_caches(water_density=0.0, oil_density=0.0, gas_density=0.0)
        cache = compute_transmissibility_cache(
            reservoir=make_reservoir(unit_system=UnitSystem.FIELD),
            pvt_cache=pvt,
            mobility_cache=mobility,
            pressure=np.full(3, 3000.0),
            reference_phase=FluidPhase.OIL,
            oil_water_capillary_pressure=pcow,  # type: ignore[arg-type]
            gas_oil_capillary_pressure=zero,
            gas_water_capillary_pressure=zero,
            capillary_effects_enabled=False,
            dtype=DTYPE,
        )
        assert cache.water_potential_difference == pytest.approx([0.0, 0.0])


class TestReuse:
    """A cache passed back in is refilled and returned."""

    def test_the_cache_given_is_refilled_in_place(self) -> None:
        first = compute(pressure=np.array([3100.0, 3000.0, 2900.0]), gravity_enabled=False)  # type: ignore[arg-type]
        pvt, mobility = make_caches(water_density=0.0, oil_density=0.0, gas_density=0.0)
        zero = np.zeros(3)
        again = compute_transmissibility_cache(
            reservoir=make_reservoir(unit_system=UnitSystem.FIELD),
            pvt_cache=pvt,
            mobility_cache=mobility,
            pressure=np.array([2900.0, 3000.0, 3100.0]),  # type: ignore[arg-type]
            reference_phase=FluidPhase.OIL,
            oil_water_capillary_pressure=zero,
            gas_oil_capillary_pressure=zero,
            gas_water_capillary_pressure=zero,
            gravity_enabled=False,
            out=first,
            dtype=DTYPE,
        )
        assert again is first
        assert list(first.oil_upstream_cell) == [1, 2]

    def test_a_cache_of_another_size_is_rejected(self) -> None:
        pvt, mobility = make_caches(water_density=0.0, oil_density=0.0, gas_density=0.0, n_cells=5)
        wrong = compute(pressure=np.full(3, 3000.0))
        zero = np.zeros(5)
        reservoir = make_reservoir(depths=np.arange(5.0), unit_system=UnitSystem.FIELD)
        with pytest.raises(ValueError, match="interior connections"):
            compute_transmissibility_cache(
                reservoir=reservoir,
                pvt_cache=pvt,
                mobility_cache=mobility,
                pressure=np.full(5, 3000.0),
                reference_phase=FluidPhase.OIL,
                oil_water_capillary_pressure=zero,
                gas_oil_capillary_pressure=zero,
                gas_water_capillary_pressure=zero,
                out=wrong,
                dtype=DTYPE,
            )
