"""Tests for `bores.wells.hydraulics.base`."""

import typing

import pytest

from bores.types import UnitSystem

WELLBORE_FACTORIES = [
    ("homogeneous", "homogeneous_wellbore"),
    ("beggs_and_brill", "beggs_and_brill_wellbore"),
    ("hagedorn_brown", "hagedorn_brown_wellbore"),
    ("gray", "gray_wellbore"),
    ("woldesemayat_ghajar", "woldesemayat_ghajar_wellbore"),
]


class TestWellboreOptions:
    """Wellbore options hold only numbers."""

    @pytest.mark.parametrize("module, factory", WELLBORE_FACTORIES)
    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_wellbore_unit_system_survives_the_numeric_tag_and_conversion(
        self, module: str, factory: str, unit_system: UnitSystem
    ) -> None:
        import importlib

        make = getattr(importlib.import_module(f"bores.wells.hydraulics.{module}"), factory)
        model = make(tubing_inner_diameter=0.25, unit_system=unit_system)
        assert model.options.unit_system == unit_system
        converted = model.convert(UnitSystem.METRIC)
        assert converted.options.unit_system == UnitSystem.METRIC


class TestAccelerationDrop:
    """Gas speeding up as the pressure falls adds `Ek / (1 - Ek)` of the drop already there."""

    SCALE = 1.0 / (32.174 * 144.0)

    def kinetic_ratio(
        self, density: float, velocity: float, gas_velocity: float, pressure: float
    ) -> float:
        return density * velocity * gas_velocity * self.SCALE / pressure

    def test_it_is_the_drop_times_ek_over_one_minus_ek(self) -> None:
        from bores.wells.hydraulics.base import compute_acceleration_drop

        ratio = self.kinetic_ratio(20.0, 30.0, 25.0, 800.0)
        drop = compute_acceleration_drop(
            friction_and_hydrostatic_drop=40.0,
            density=20.0,
            mixture_velocity=30.0,
            superficial_gas_velocity=25.0,
            hydrostatic_scale=self.SCALE,
            local_pressure=800.0,
        )
        assert drop == pytest.approx(40.0 * ratio / (1.0 - ratio))

    def test_it_is_left_out_without_a_pressure_or_without_gas(self) -> None:
        from bores.wells.hydraulics.base import compute_acceleration_drop

        common = dict(
            friction_and_hydrostatic_drop=40.0,
            density=20.0,
            mixture_velocity=30.0,
            hydrostatic_scale=self.SCALE,
        )
        assert compute_acceleration_drop(
            **common, superficial_gas_velocity=25.0, local_pressure=float("nan")
        ) == pytest.approx(0.0)
        assert compute_acceleration_drop(
            **common, superficial_gas_velocity=0.0, local_pressure=800.0
        ) == pytest.approx(0.0)

    def test_it_stays_finite_where_the_flow_would_choke(self) -> None:
        from bores.wells.hydraulics.base import compute_acceleration_drop

        drop = compute_acceleration_drop(
            friction_and_hydrostatic_drop=10.0,
            density=50.0,
            mixture_velocity=200.0,
            superficial_gas_velocity=200.0,
            hydrostatic_scale=self.SCALE,
            local_pressure=5.0,
        )
        assert drop == pytest.approx(10.0 * 0.95 / 0.05)

    def test_a_gas_producers_walk_loses_more_pressure_than_with_the_correction_left_out(
        self,
    ) -> None:
        from bores.wells.hydraulics.homogeneous import compute_segment_drop, homogeneous_wellbore

        model = homogeneous_wellbore(tubing_inner_diameter=0.25).options
        common = dict(
            model=model,
            length=500.0,
            inclination_from_vertical=0.0,
            mixture_density=8.0,
            mixture_viscosity=0.05,
            mixture_velocity=40.0,
            superficial_gas_velocity=36.0,
        )
        without = compute_segment_drop(**common, local_pressure=float("nan"))
        with_it = compute_segment_drop(**common, local_pressure=600.0)
        assert without.acceleration == 0.0
        ratio = self.kinetic_ratio(8.0, 40.0, 36.0, 600.0)
        assert with_it.acceleration == pytest.approx(
            (without.hydrostatic + without.friction) * ratio / (1.0 - ratio), rel=1e-3
        )
        assert with_it.hydrostatic == without.hydrostatic and with_it.friction == without.friction


class TestAccelerationInEveryCorrelation:
    """Each two-phase correlation adds `Ek / (1 - Ek)` of the drop for a producer, and nothing without a pressure."""

    SCALE = 1.0 / (32.174 * 144.0)
    FLUID: typing.ClassVar[dict[str, float]] = dict(
        superficial_liquid_velocity=2.0,
        superficial_gas_velocity=30.0,
        liquid_density=50.0,
        gas_density=3.0,
        liquid_viscosity=1.0,
        gas_viscosity=0.015,
    )

    def test_gray_adds_the_correction_at_its_in_situ_density(self) -> None:
        from bores.wells.hydraulics.gray import compute_segment_drop, gray_wellbore

        model = gray_wellbore(tubing_inner_diameter=0.25).options
        common = dict(
            model=model,
            length=500.0,
            inclination_from_vertical=0.0,
            gas_liquid_surface_tension=20.0,
            **self.FLUID,
        )
        without = compute_segment_drop(**common, local_pressure=float("nan"))
        with_it = compute_segment_drop(**common, local_pressure=600.0)
        assert without.acceleration == 0.0
        base = without.hydrostatic + without.friction
        assert with_it.acceleration > 0.0
        assert with_it.acceleration < base
        assert with_it.hydrostatic == without.hydrostatic
        assert with_it.friction == without.friction

    def test_woldesemayat_ghajar_adds_it_for_a_producer_and_not_otherwise(self) -> None:
        from bores.wells.hydraulics.woldesemayat_ghajar import (
            compute_segment_drop,
            woldesemayat_ghajar_wellbore,
        )

        model = woldesemayat_ghajar_wellbore(tubing_inner_diameter=0.25).options
        common = dict(
            model=model,
            length=500.0,
            inclination_from_vertical=0.0,
            gas_liquid_surface_tension=20.0,
            pressure=600.0,
            **self.FLUID,
        )
        producer = compute_segment_drop(**common, apply_acceleration=True)
        other = compute_segment_drop(**common, apply_acceleration=False)
        assert other.acceleration == 0.0
        assert producer.acceleration > 0.0
        assert producer.hydrostatic == other.hydrostatic

    def test_a_lower_pressure_means_a_larger_correction(self) -> None:
        from bores.wells.hydraulics.gray import compute_segment_drop, gray_wellbore

        model = gray_wellbore(tubing_inner_diameter=0.25).options
        drops = [
            compute_segment_drop(
                model=model,
                length=500.0,
                inclination_from_vertical=0.0,
                gas_liquid_surface_tension=20.0,
                local_pressure=pressure,
                **self.FLUID,
            ).acceleration
            for pressure in (300.0, 600.0, 1200.0)
        ]
        assert drops[0] > drops[1] > drops[2] > 0.0

    def test_hagedorn_brown_adds_it_to_a_finished_drop(self) -> None:
        from bores.wells.hydraulics.base import PressureDrop
        from bores.wells.hydraulics.hagedorn_brown import (
            add_acceleration_drop,
            hagedorn_brown_wellbore,
        )

        model = hagedorn_brown_wellbore(tubing_inner_diameter=0.25).options
        drop = PressureDrop(hydrostatic=30.0, friction=10.0, acceleration=0.0)
        updated = add_acceleration_drop(
            model=model,
            drop=drop,
            length=500.0,
            inclination_from_vertical=0.0,
            local_pressure=600.0,
            **{key: value for key, value in self.FLUID.items() if "viscosity" not in key},
        )
        density = 30.0 / (model.gravitational_acceleration * 500.0 * model.hydrostatic_scale)
        ratio = density * 32.0 * 30.0 * model.hydrostatic_scale / 600.0
        assert updated.acceleration == pytest.approx(40.0 * ratio / (1.0 - ratio))
        assert (updated.hydrostatic, updated.friction) == (30.0, 10.0)
