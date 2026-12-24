"""Tests for `bores.wells.hydraulics.base`."""

import typing

import numpy as np
import pytest

from bores.types import Number, NumberArray, OneDimension, UnitSystem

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


class TestFrictionDirectionAlongTheWalk:
    """Friction raises the pressure away from the reference, whatever way the bore slopes."""

    LENGTH = 200.0
    REFERENCE_MEASURED_DEPTH = 1000.0

    MODULES: typing.ClassVar[dict[str, str]] = {
        "homogeneous": "homogeneous",
        "beggs_and_brill": "beggs_and_brill",
        "hagedorn_brown": "hagedorn_brown",
        "gray": "gray",
        "woldesemayat_ghajar": "woldesemayat_ghajar",
    }

    def far_pressure(self, *, name: str, depth: Number, is_injector: bool) -> Number:
        import importlib

        from bores.wells.hydraulics.base import compile_connection_fluids

        module = importlib.import_module(f"bores.wells.hydraulics.{self.MODULES[name]}")
        from tests.wells.hydraulics.test_hydrostatic import connection_rates, hydrostatic_samples

        rate = 3000.0 * (-1.0 if is_injector else 1.0)
        rates = connection_rates(oil=(rate,), water=(0.0,), gas=(0.0,))
        pressures = module.compute_perforation_pressures(
            model=getattr(module, f"{name}_wellbore")(tubing_inner_diameter=0.25).options,
            reference_depth=1000.0,
            reference_measured_depth=self.REFERENCE_MEASURED_DEPTH,
            reference_pressure=2000.0,
            connection_oil_rates=rates.oil,
            connection_water_rates=rates.water,
            connection_gas_rates=rates.gas,
            representative_depths=np.array([depth]),
            representative_measured_depths=np.array([self.REFERENCE_MEASURED_DEPTH + self.LENGTH]),
            connection_fluids=compile_connection_fluids(
                connection_samples=hydrostatic_samples()[:1], dtype=np.float64
            ),
            is_injector=is_injector,
        )
        return float(pressures[0])

    @pytest.mark.parametrize("name", list(MODULES))
    def test_a_producer_loses_pressure_to_friction_towards_the_reference(self, name: str) -> None:
        flat = self.far_pressure(name=name, depth=1000.0, is_injector=False)
        assert flat > 2000.0

    @pytest.mark.parametrize("is_injector", [False, True])
    @pytest.mark.parametrize("name", list(MODULES))
    def test_friction_is_the_same_whether_the_bore_runs_down_or_up_from_the_reference(
        self, name: str, is_injector: bool
    ) -> None:
        flat = self.far_pressure(name=name, depth=1000.0, is_injector=is_injector)
        down = self.far_pressure(name=name, depth=1100.0, is_injector=is_injector)
        up = self.far_pressure(name=name, depth=900.0, is_injector=is_injector)
        assert down > up
        assert 0.5 * (down + up) == pytest.approx(flat)


class TestTreeWalkPlan:
    """The walk through a well with laterals carries the rates beyond each segment."""

    @staticmethod
    def plan(
        *,
        depths: list[float],
        measured: list[float],
        branches: list[int],
        rates: list[float],
        laterals: list[tuple[int, int, float, float]] = (),
        reference: tuple[float, float] = (100.0, 100.0),
    ):
        from bores.wells.hydraulics.base import BranchTree, plan_tree_walk

        return plan_tree_walk(
            reference_depth=reference[0],
            reference_measured_depth=reference[1],
            representative_depths=np.array(depths),
            representative_measured_depths=np.array(measured),
            connection_oil_rates=np.array(rates),
            connection_water_rates=np.zeros(len(rates)),
            connection_gas_rates=np.zeros(len(rates)),
            branches=BranchTree(
                branch_indices=np.array(branches, dtype=np.int64),
                branch_numbers=np.array([lateral[0] for lateral in laterals], dtype=np.int64),
                branch_parents=np.array([lateral[1] for lateral in laterals], dtype=np.int64),
                junction_measured_depths=np.array([lateral[2] for lateral in laterals]),
                junction_depths=np.array([lateral[3] for lateral in laterals]),
            ),
        )

    def y_well(self, **overrides: object):
        # Connections 0 and 1 are on the main bore, 2 and 3 on a lateral that leaves it between
        # them at 150 ft, and the lateral runs flat. The junction is node 4.
        arguments = dict(
            depths=[100.0, 200.0, 150.0, 150.0],
            measured=[100.0, 200.0, 250.0, 350.0],
            branches=[1, 1, 2, 2],
            rates=[1.0, 2.0, 4.0, 8.0],
            laterals=[(2, 1, 150.0, 150.0)],
        )
        return self.plan(**(arguments | overrides))

    def test_each_segment_carries_everything_beyond_its_far_end(self) -> None:
        walk = self.y_well()
        assert walk.end_nodes.tolist() == [0, 4, 1, 2, 3]
        assert walk.previous_indices.tolist() == [-1, 0, 4, 4, 2]
        assert walk.carried_oil_rates.tolist() == [15.0, 14.0, 2.0, 12.0, 8.0]
        assert walk.node_count == 5

    def test_a_split_segment_uses_the_fluids_of_the_connection_at_its_far_end(self) -> None:
        assert self.y_well().connection_indices.tolist() == [0, 1, 1, 2, 3]

    def test_lengths_and_vertical_extents_follow_each_branchs_own_measured_depth(self) -> None:
        walk = self.y_well()
        assert walk.segment_lengths.tolist() == [0.0, 50.0, 50.0, 100.0, 100.0]
        assert walk.vertical_distances.tolist() == [0.0, 50.0, 50.0, 0.0, 0.0]
        assert walk.walk_signs.tolist() == [1.0] * 5

    def test_rate_is_conserved_at_the_junction(self) -> None:
        walk = self.y_well()
        carried = dict(zip(walk.end_nodes.tolist(), walk.carried_oil_rates.tolist(), strict=True))
        assert carried[4] == carried[1] + carried[2]

    def test_a_connection_above_the_reference_carries_all_of_the_flow_below_it(self) -> None:
        walk = self.y_well(
            depths=[100.0, 200.0, 150.0, 150.0, 50.0],
            measured=[100.0, 200.0, 250.0, 350.0, 50.0],
            branches=[1, 1, 2, 2, 1],
            rates=[1.0, 2.0, 4.0, 8.0, 16.0],
        )
        assert walk.end_nodes.tolist()[-1] == 4
        assert walk.carried_oil_rates.tolist()[-1] == 15.0
        assert walk.walk_signs.tolist()[-1] == -1.0
        assert walk.geometric_signs.tolist()[-1] == -1.0
        assert walk.previous_indices.tolist()[-1] == -1
        assert walk.branch_split == 5

    def test_a_lateral_that_leaves_another_lateral_is_walked_through_its_junction(self) -> None:
        walk = self.plan(
            depths=[100.0, 200.0, 150.0, 150.0, 200.0],
            measured=[100.0, 200.0, 250.0, 350.0, 400.0],
            branches=[1, 1, 2, 2, 3],
            rates=[1.0, 2.0, 4.0, 8.0, 16.0],
            laterals=[(2, 1, 150.0, 150.0), (3, 2, 300.0, 150.0)],
        )
        carried = dict(zip(walk.end_nodes.tolist(), walk.carried_oil_rates.tolist(), strict=True))
        assert carried[0] == 31.0
        assert carried[5] == 30.0  # the first junction: the main bore beyond it, and the lateral
        assert carried[6] == 24.0  # the second junction: the rest of its lateral, and the new one
        assert carried[6] == carried[3] + carried[4]
        assert carried[5] == carried[1] + carried[2]

    def test_a_lateral_that_flows_the_other_way_turns_only_its_own_segments(self) -> None:
        walk = self.y_well(rates=[1.0, 2.0, -40.0, -8.0])
        directions = dict(zip(walk.end_nodes.tolist(), walk.flow_directions.tolist(), strict=True))
        assert directions[2] == directions[3] == -1.0
        assert directions[1] == 1.0

    def test_a_well_with_no_laterals_gets_the_plan_of_a_single_bore(self) -> None:
        from bores.wells.hydraulics.base import plan_connection_walk

        arguments = dict(
            reference_depth=100.0,
            reference_measured_depth=1000.0,
            representative_depths=np.array([100.0, 300.0, 250.0, 50.0]),
            representative_measured_depths=np.array([1000.0, 1500.0, 1300.0, 800.0]),
            connection_oil_rates=np.array([1.0, 2.0, 3.0, 4.0]),
            connection_water_rates=np.zeros(4),
            connection_gas_rates=np.zeros(4),
        )
        walk = self.plan(
            depths=list(arguments["representative_depths"]),
            measured=list(arguments["representative_measured_depths"]),
            branches=[1] * 4,
            rates=[1.0, 2.0, 3.0, 4.0],
            reference=(100.0, 1000.0),
        )
        single = plan_connection_walk(**arguments)
        for name in walk._fields:
            assert np.array_equal(getattr(walk, name), getattr(single, name)), name


class TestHeadAcrossABend:
    """
    The weight of the fluid acts over the change in true vertical depth of a stretch of bore, and
    friction over its measured length, however the bore bends in between.
    """

    MODULES: typing.ClassVar[list[str]] = [
        "homogeneous",
        "beggs_and_brill",
        "hagedorn_brown",
        "gray",
        "woldesemayat_ghajar",
    ]

    def pressure_changes(
        self,
        *,
        name: str,
        depths: tuple[Number, ...],
        measured_depths: tuple[Number, ...],
        rate: Number,
        is_injector: bool = False,
    ) -> NumberArray[OneDimension]:
        import importlib

        from bores.wells.hydraulics.base import compile_connection_fluids
        from tests.wells.hydraulics.test_hydrostatic import hydrostatic_samples

        module = importlib.import_module(f"bores.wells.hydraulics.{name}")
        count = len(depths)
        rates = np.zeros(count)
        rates[-1] = rate
        pressures = module.compute_perforation_pressures(
            model=getattr(module, f"{name}_wellbore")(tubing_inner_diameter=0.25).options,
            reference_depth=1000.0,
            reference_measured_depth=1000.0,
            reference_pressure=2000.0,
            connection_oil_rates=rates,
            connection_water_rates=np.zeros(count),
            connection_gas_rates=np.zeros(count),
            representative_depths=np.array(depths),
            representative_measured_depths=np.array(measured_depths),
            connection_fluids=compile_connection_fluids(
                # Static and flowing fluid both weigh 40 lb/ft3
                connection_samples=hydrostatic_samples(oil_densities=(40.0, 40.0)[:count]),
                dtype=np.float64,
            ),
            is_injector=is_injector,
        )
        return pressures - 2000.0

    @pytest.mark.parametrize("rate", [0.0, 1e-6])
    @pytest.mark.parametrize(
        ("depths", "measured_depths"),
        [
            pytest.param((1500.0,), (2000.0,), id="500 ft down, 500 ft along"),
            pytest.param((1300.0, 1300.0), (1400.0, 1900.0), id="deviated, then horizontal"),
            pytest.param((900.0,), (1200.0,), id="climbing"),
            pytest.param((1500.0,), (1500.0,), id="vertical"),
        ],
    )
    @pytest.mark.parametrize("name", MODULES)
    def test_the_head_is_that_of_the_change_in_vertical_depth(
        self,
        name: str,
        depths: tuple[Number, ...],
        measured_depths: tuple[Number, ...],
        rate: Number,
    ) -> None:
        changes = self.pressure_changes(
            name=name, depths=depths, measured_depths=measured_depths, rate=rate
        )
        heads = [40.0 * (depth - 1000.0) / 144.0 for depth in depths]
        assert changes == pytest.approx(heads, abs=1e-5)

    @pytest.mark.parametrize("name", MODULES)
    def test_friction_acts_over_the_whole_measured_length(self, name: str) -> None:
        flat, bent = (
            self.pressure_changes(
                name=name, depths=(depth,), measured_depths=(2000.0,), rate=3000.0
            )[0]
            for depth in (1000.0, 1500.0)
        )
        assert flat > 0.0
        assert bent - flat == pytest.approx(40.0 * 500.0 / 144.0)


class TestPressuresWithLaterals:
    """Every correlation walks a lateral from its junction, through the segments it shares."""

    MODULES: typing.ClassVar[list[str]] = [
        "homogeneous",
        "beggs_and_brill",
        "hagedorn_brown",
        "gray",
        "woldesemayat_ghajar",
    ]

    def pressures(
        self, *, name: str, lateral_rates: tuple[Number, Number], with_lateral: bool = True
    ) -> NumberArray[OneDimension]:
        import importlib

        from bores.wells.hydraulics.base import BranchTree, compile_connection_fluids
        from tests.wells.hydraulics.test_hydrostatic import hydrostatic_samples

        # A flat well along x. The main bore has connections at measured depths 1100 and 1300 and
        # the reference at 1000; a lateral leaves it at 1200 and has connections at 1250 and 1350.
        module = importlib.import_module(f"bores.wells.hydraulics.{name}")
        count = 4 if with_lateral else 2
        branches = (
            BranchTree(
                branch_indices=np.array([1, 1, 2, 2], dtype=np.int64),
                branch_numbers=np.array([2], dtype=np.int64),
                branch_parents=np.array([1], dtype=np.int64),
                junction_measured_depths=np.array([1200.0]),
                junction_depths=np.array([1000.0]),
            )
            if with_lateral
            else None
        )
        return module.compute_perforation_pressures(
            model=getattr(module, f"{name}_wellbore")(tubing_inner_diameter=0.25).options,
            reference_depth=1000.0,
            reference_measured_depth=1000.0,
            reference_pressure=2000.0,
            connection_oil_rates=np.array([1500.0, 1500.0, *lateral_rates][:count]),
            connection_water_rates=np.zeros(count),
            connection_gas_rates=np.zeros(count),
            representative_depths=np.full(count, 1000.0),
            representative_measured_depths=np.array([1100.0, 1300.0, 1250.0, 1350.0][:count]),
            connection_fluids=compile_connection_fluids(
                connection_samples=[hydrostatic_samples()[1]] * count, dtype=np.float64
            ),
            is_injector=False,
            branches=branches,
        )

    @pytest.mark.parametrize("name", MODULES)
    def test_a_lateral_with_no_flow_leaves_the_main_bore_pressures_unchanged(
        self, name: str
    ) -> None:
        with_lateral = self.pressures(name=name, lateral_rates=(0.0, 0.0))
        main_only = self.pressures(name=name, lateral_rates=(0.0, 0.0), with_lateral=False)
        assert with_lateral[:2] == pytest.approx(main_only, rel=1e-9)
        assert with_lateral[2] == pytest.approx(with_lateral[3])
        assert with_lateral[0] < with_lateral[2] < with_lateral[1]

    @pytest.mark.parametrize("name", MODULES)
    def test_flow_from_a_lateral_adds_friction_to_the_segments_it_shares_with_the_main_bore(
        self, name: str
    ) -> None:
        without = self.pressures(name=name, lateral_rates=(0.0, 0.0))
        flowing = self.pressures(name=name, lateral_rates=(1000.0, 1000.0))
        assert flowing[0] > without[0]
        assert flowing[3] > flowing[2]


class TestSurfaceMixtureOfAbsentPhase:
    """A gas-water system has no oil density or rate, and its mixture is of the two phases."""

    NAN = float("nan")

    def test_a_phase_without_a_density_and_without_flow_adds_nothing(self) -> None:
        from bores.types import PhaseValues
        from bores.wells.hydraulics.base import (
            compute_surface_mixture_density,
            compute_surface_mixture_viscosity,
        )

        rates = PhaseValues(oil=0.0, water=10.0, gas=30.0)
        density = compute_surface_mixture_density(
            self.NAN, PhaseValues(oil=self.NAN, water=62.0, gas=0.1), rates
        )
        viscosity = compute_surface_mixture_viscosity(
            self.NAN, PhaseValues(oil=self.NAN, water=0.5, gas=0.02), rates
        )
        assert density == pytest.approx((10.0 * 62.0 + 30.0 * 0.1) / 40.0)
        assert viscosity == pytest.approx((10.0 * 0.5 + 30.0 * 0.02) / 40.0)

    def test_a_flowing_phase_without_a_density_still_raises(self) -> None:
        from bores.types import PhaseValues
        from bores.wells.hydraulics.base import compute_surface_mixture_density

        with pytest.raises(ValueError, match="needs"):
            compute_surface_mixture_density(
                self.NAN,
                PhaseValues(oil=self.NAN, water=62.0, gas=0.1),
                PhaseValues(oil=5.0, water=10.0, gas=30.0),
            )
