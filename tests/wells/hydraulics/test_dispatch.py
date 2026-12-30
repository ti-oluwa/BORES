"""Tests for `bores.wells.hydraulics.dispatch`: correlations agree with the VFP route."""

import itertools
import logging

import numpy as np
import pytest

from bores.precision import with_precision
from bores.types import Number
from bores.wells.base import WellType
from bores.wells.hydraulics.base import WellBoreModel
from bores.wells.hydraulics.tubing_fluids import TubingFluidTable
from bores.wells.hydraulics.vfp import (
    VFPTable,
    as_vfp_table,
    bisect_bhp_for_thp,
    compute_surface_rates,
)
from tests.wells.hydraulics.sampling import (
    CASES,
    DEPTH,
    MAX_BHP,
    MIN_BHP,
    SMOOTH_PRODUCERS,
    WELLBORES,
    Sampled,
    grid_points,
    measured,
    random_points,
)

pytestmark = pytest.mark.usefixtures("double_precision")


class TestVfpMatchesCorrelation:
    """A VFP table sampled from a correlation reproduces it."""

    @pytest.mark.parametrize("sampled", CASES, indirect=True, ids=lambda case: "-".join(case))
    def test_table_reproduces_the_correlation_at_its_grid_points(self, sampled: Sampled) -> None:
        for flow, thp, water_fraction, gas_fraction in grid_points(sampled):
            expected = sampled.correlation_bhp(flow, thp, water_fraction, gas_fraction)
            actual = sampled.table_bhp(flow, thp, water_fraction, gas_fraction)
            assert actual == pytest.approx(expected, rel=1e-6)

    @pytest.mark.parametrize("sampled", CASES, indirect=True, ids=lambda case: "-".join(case))
    def test_table_bhp_gives_the_correlation_back_its_thp_at_grid_points(
        self, sampled: Sampled
    ) -> None:
        for flow, thp, water_fraction, gas_fraction in grid_points(sampled):
            bhp = sampled.table_bhp(flow, thp, water_fraction, gas_fraction)
            recovered = sampled.correlation_thp(bhp, flow, water_fraction, gas_fraction)
            assert recovered == pytest.approx(thp, rel=1e-5)

    @pytest.mark.parametrize("sampled", CASES, indirect=True, ids=lambda case: "-".join(case))
    def test_table_tracks_the_correlation_between_grid_points(self, sampled: Sampled) -> None:
        errors = np.array([
            abs(sampled.table_bhp(*point) - (truth := sampled.correlation_bhp(*point))) / truth
            for point in random_points(sampled)
        ])
        name = sampled.wellbore.name
        if sampled.is_injector or name in SMOOTH_PRODUCERS:
            assert errors.max() < 5e-3
        else:
            assert np.median(errors) < 1e-2
            assert np.quantile(errors, 0.9) < 5e-2
            assert errors.max() < 0.25

    @pytest.mark.parametrize("name", list(WELLBORES))
    def test_table_built_with_tubing_fluids_reproduces_the_correlation_at_its_grid_points(
        self, name: str
    ) -> None:
        """The tubing is marched up with fluids read from a PVT-derived table, not one surface sample."""
        from bores.deck import DeckFile
        from bores.simulation.case.deck import load_case
        from bores.wells.hydraulics.dispatch import compute_tubing_head_pressure_from_table
        from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

        case = load_case(
            DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
        )
        tubing_fluids = build_tubing_fluid_table(
            pvt_tables=case.model.fluid.pvt.regions[1].tables,
            temperature=200.0,
            gas_liquid_surface_tension=20.0,
        )
        wellbore = WELLBORES[name](tubing_inner_diameter=0.25, tubing_fluid_table=tubing_fluids)
        flows = np.linspace(200, 4000, 8)
        thps = np.linspace(300, 1500, 5)
        water_fractions = np.array([0.0, 0.4])
        gas_fractions = np.array([300.0, 900.0])
        table = as_vfp_table(
            wellbore,
            table_number=1,
            well_type=WellType.PRODUCER,
            reference_depth=DEPTH,
            flow_rates=flows,
            thps=thps,
            water_fractions=water_fractions,
            gas_fractions=gas_fractions,
            min_bhp=MIN_BHP,
            max_bhp=MAX_BHP,
            max_bisection_iterations=200,
            bhp_convergence_tolerance=1e-10,
        )
        for flow, thp, water_fraction, gas_fraction in itertools.product(
            flows[::2], thps[::2], water_fractions, gas_fractions
        ):
            surface = compute_surface_rates(
                flow_type=table.flow_type,
                water_fraction_type=table.water_fraction_type,
                gas_fraction_type=table.gas_fraction_type,
                flow_rate=flow,
                water_fraction=water_fraction,
                gas_fraction=gas_fraction,
            )
            expected = bisect_bhp_for_thp(
                wellbore=wellbore,
                reference_depth=DEPTH,
                rates=surface,
                surface_rates=surface,
                surface_sample=None,
                is_injector=False,
                target_thp=thp,
                min_bhp=MIN_BHP,
                max_bhp=MAX_BHP,
                max_iterations=200,
                convergence_tolerance=1e-12,
            )
            lookup = table.get_lookup_variables(
                oil_rate=surface.oil, water_rate=surface.water, gas_rate=surface.gas
            )
            actual = table.query(
                flow_rate=lookup.flow_rate,
                thp=thp,
                water_fraction=lookup.water_fraction,
                gas_fraction=lookup.gas_fraction,
            )
            assert actual == pytest.approx(expected, rel=1e-6)
            recovered = compute_tubing_head_pressure_from_table(
                wellbore=wellbore,
                reference_depth=DEPTH,
                reference_pressure=actual,
                surface_rates=surface,
                is_injector=False,
                static_density=float("nan"),
            )
            assert recovered == pytest.approx(thp, rel=1e-5)

    def test_error_estimate_separates_the_axes_and_ranks_correlations(
        self, sampled_cache: dict[tuple[str, str], Sampled]
    ) -> None:
        with with_precision(np.float64):
            smooth = sampled_cache.setdefault(
                ("homogeneous", "producer"), Sampled("homogeneous", "producer")
            )
            two_phase = sampled_cache.setdefault(
                ("beggs_and_brill", "producer"), Sampled("beggs_and_brill", "producer")
            )
            injector = sampled_cache.setdefault(
                ("homogeneous", "injector"), Sampled("homogeneous", "injector")
            )
            smooth_error, two_phase_error, injector_error = (
                measured(smooth),
                measured(two_phase),
                measured(injector),
            )

        assert smooth_error.combined.maximum < 5e-3
        assert two_phase_error.combined.p90 > 10 * smooth_error.combined.p90
        assert two_phase_error.by_axis["thp"].maximum < 1e-6
        assert two_phase_error.worst_axis in {"flow_rate", "water_fraction", "gas_fraction"}
        assert set(injector_error.by_axis) == {"flow_rate", "thp"}
        assert "gas_fraction" in two_phase_error.summary()

    @pytest.mark.parametrize(
        ("name", "options", "warns"),
        [
            ("beggs_and_brill", {"check_accuracy": True, "accuracy_tolerance": 0.01}, True),
            ("beggs_and_brill", {"check_accuracy": True, "accuracy_tolerance": 0.5}, False),
            ("beggs_and_brill", {"accuracy_tolerance": 0.01}, False),
            ("homogeneous", {"check_accuracy": True, "accuracy_tolerance": 0.01}, False),
        ],
    )
    def test_building_a_table_warns_only_when_asked_and_when_it_departs_from_the_correlation(
        self,
        caplog: pytest.LogCaptureFixture,
        name: str,
        options: dict[str, bool | Number] | dict[str, Number],
        warns: bool,
    ) -> None:
        with (
            with_precision(np.float64),
            caplog.at_level(logging.WARNING, logger="bores.wells.hydraulics.vfp"),
        ):
            Sampled(name, "producer", **options)
        assert ("departs from it between grid points" in caplog.text) is warns
        if warns:
            assert "gas_fraction" in caplog.text


Tables = dict[tuple[str, str], tuple[WellBoreModel, VFPTable]]

DISSOLVED = dict(
    flows=np.linspace(200.0, 4000.0, 8),
    thps=np.linspace(300.0, 1500.0, 5),
    water_fractions=np.array([0.0, 0.4]),
    gas_fractions=np.array([300.0, 900.0]),
)
"""Gas-oil ratios the SPE1 oil keeps dissolved down the tubing, so the flow is nearly single-phase."""

FREE_GAS = dict(
    flows=np.linspace(500.0, 4000.0, 6),
    thps=np.linspace(200.0, 800.0, 4),
    water_fractions=np.array([0.0, 0.5]),
    gas_fractions=np.array([1500.0, 2500.0, 4000.0]),
)
"""Gas-oil ratios at low tubing head pressure that leave free gas through the tubing."""


@pytest.fixture(scope="module")
def tubing_fluids() -> TubingFluidTable:
    from bores.deck import DeckFile
    from bores.simulation.case.deck import load_case
    from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

    case = load_case(
        DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
    )
    return build_tubing_fluid_table(
        pvt_tables=case.model.fluid.pvt.regions[1].tables,
        temperature=200.0,
        gas_liquid_surface_tension=20.0,
    )


@pytest.fixture(scope="module")
def tables(tubing_fluids: TubingFluidTable) -> Tables:
    """VFP tables of every correlation, sampled from the same tubing fluids, for both regimes."""
    built: Tables = {}
    with with_precision(np.float64):
        for name, make in WELLBORES.items():
            wellbore = make(tubing_inner_diameter=0.25, tubing_fluid_table=tubing_fluids)
            for regime, axes in (("dissolved", DISSOLVED), ("free_gas", FREE_GAS)):
                built[name, regime] = (
                    wellbore,
                    as_vfp_table(
                        wellbore,
                        table_number=1,
                        well_type=WellType.PRODUCER,
                        reference_depth=DEPTH,
                        flow_rates=axes["flows"],
                        thps=axes["thps"],
                        water_fractions=axes["water_fractions"],
                        gas_fractions=axes["gas_fractions"],
                        min_bhp=MIN_BHP,
                        max_bhp=MAX_BHP,
                        max_bisection_iterations=200,
                        bhp_convergence_tolerance=1e-10,
                    ),
                )
    return built


class TestVfpMultiphaseWithTubingFluids:
    """Two-phase VFP tables built from tubing fluids respond to rate, pressure and composition."""

    @staticmethod
    def bhp(
        table: VFPTable, flow: Number, thp: Number, water_fraction: Number, gas_fraction: Number
    ) -> Number:
        return float(
            table.query(
                flow_rate=flow, thp=thp, water_fraction=water_fraction, gas_fraction=gas_fraction
            )
        )

    @pytest.mark.parametrize("name", list(WELLBORES))
    def test_bottom_hole_pressure_follows_rate_pressure_and_composition_while_gas_is_dissolved(
        self, name: str, tables: Tables
    ) -> None:
        _, table = tables[name, "dissolved"]

        def at(
            flow: Number = 2000.0, thp: Number = 800.0, wc: Number = 0.0, gor: Number = 300.0
        ) -> Number:
            return self.bhp(table, flow, thp, wc, gor)

        rates = [at(flow=flow) for flow in (200.0, 1000.0, 2000.0, 4000.0)]
        # At low rate the slip of the gas holds the liquid back, so the curve may dip a little
        # before friction takes over and raises it.
        assert rates[1:] == sorted(rates[1:]), "friction should raise it with rate"
        assert rates[0] == pytest.approx(rates[1], rel=0.01)
        assert at(thp=1500.0) > at(thp=300.0) + 1000.0, "it should carry the head pressure"
        assert at(wc=0.4) > at() + 200.0, "water makes the column heavier"
        assert at(gor=900.0) < at() - 300.0, "gas makes the column lighter"

    @pytest.mark.parametrize("name", list(WELLBORES))
    def test_free_gas_flow_gives_a_finite_pressure_above_the_head_and_rising_with_it(
        self, name: str, tables: Tables
    ) -> None:
        _, table = tables[name, "free_gas"]
        low = self.bhp(table, 2000.0, 300.0, 0.0, 2500.0)
        high = self.bhp(table, 2000.0, 700.0, 0.0, 2500.0)
        assert np.isfinite([low, high]).all()
        assert 300.0 < low < high

    @pytest.mark.parametrize("name", [name for name in WELLBORES if name != "homogeneous"])
    def test_a_slip_correlation_carries_more_liquid_than_the_no_slip_one(
        self, name: str, tables: Tables
    ) -> None:
        """Slip raises the holdup above the no-slip value, so the column weighs more."""
        _, homogeneous = tables["homogeneous", "free_gas"]
        _, table = tables[name, "free_gas"]
        for flow, gor in itertools.product((1000.0, 3000.0), (1500.0, 2500.0, 4000.0)):
            assert self.bhp(table, flow, 400.0, 0.0, gor) > self.bhp(
                homogeneous, flow, 400.0, 0.0, gor
            )

    @pytest.mark.parametrize("name", list(WELLBORES))
    def test_the_table_inverts_to_its_own_tubing_head_pressure_in_free_gas_flow(
        self, name: str, tables: Tables
    ) -> None:
        from bores.wells.hydraulics.dispatch import compute_tubing_head_pressure_from_table

        wellbore, table = tables[name, "free_gas"]
        with with_precision(np.float64):
            for flow, thp, water_fraction, gas_fraction in itertools.product(
                FREE_GAS["flows"][[1, 3]],
                FREE_GAS["thps"][[1, 2]],
                FREE_GAS["water_fractions"],
                FREE_GAS["gas_fractions"][[0, 2]],
            ):
                surface = compute_surface_rates(
                    flow_type=table.flow_type,
                    water_fraction_type=table.water_fraction_type,
                    gas_fraction_type=table.gas_fraction_type,
                    flow_rate=flow,
                    water_fraction=water_fraction,
                    gas_fraction=gas_fraction,
                )
                bhp = self.bhp(table, flow, thp, water_fraction, gas_fraction)
                recovered = compute_tubing_head_pressure_from_table(
                    wellbore=wellbore,
                    reference_depth=DEPTH,
                    reference_pressure=bhp,
                    surface_rates=surface,
                    is_injector=False,
                    static_density=float("nan"),
                )
                assert recovered == pytest.approx(thp, rel=1e-4)

    def test_a_smooth_correlation_is_tracked_between_nodes_with_tubing_fluids(
        self, tables: Tables
    ) -> None:
        wellbore, table = tables["homogeneous", "dissolved"]
        generator = np.random.default_rng(3)
        errors = []
        with with_precision(np.float64):
            for _ in range(20):
                flow = generator.uniform(200.0, 4000.0)
                thp = generator.uniform(300.0, 1500.0)
                water_fraction = generator.uniform(0.0, 0.4)
                gas_fraction = generator.uniform(300.0, 900.0)
                surface = compute_surface_rates(
                    flow_type=table.flow_type,
                    water_fraction_type=table.water_fraction_type,
                    gas_fraction_type=table.gas_fraction_type,
                    flow_rate=flow,
                    water_fraction=water_fraction,
                    gas_fraction=gas_fraction,
                )
                truth = bisect_bhp_for_thp(
                    wellbore=wellbore,
                    reference_depth=DEPTH,
                    rates=surface,
                    surface_rates=surface,
                    surface_sample=None,
                    is_injector=False,
                    target_thp=thp,
                    min_bhp=MIN_BHP,
                    max_bhp=MAX_BHP,
                    max_iterations=200,
                    convergence_tolerance=1e-12,
                )
                errors.append(
                    abs(self.bhp(table, flow, thp, water_fraction, gas_fraction) - truth) / truth
                )
        # The grid is coarse on purpose: two gas-oil ratio nodes span a very nonlinear range.
        assert np.median(errors) < 2.5e-2
        assert max(errors) < 8e-2


class TestHeadAcrossABendWithTubingFluids:
    """The walk that reads its fluids from the tubing table weighs each stretch by its depth."""

    @pytest.mark.parametrize(
        "name", ["homogeneous", "beggs_and_brill", "hagedorn_brown", "gray", "woldesemayat_ghajar"]
    )
    def test_a_bend_leaves_the_head_that_of_a_vertical_bore_of_the_same_depth(
        self, name: str, tubing_fluids: TubingFluidTable
    ) -> None:
        import importlib

        from bores.wells.hydraulics.base import compile_connection_fluids, make_single_bore_tree
        from tests.wells.hydraulics.test_hydrostatic import hydrostatic_samples

        module = importlib.import_module(f"bores.wells.hydraulics.{name}")
        changes = []
        for measured_depth in (1500.0, 2000.0):
            pressures = np.zeros(1)
            module.walk_perforation_pressures_from_table(
                model=getattr(module, f"{name}_wellbore")(tubing_inner_diameter=0.25).options,
                reference_depth=1000.0,
                reference_measured_depth=1000.0,
                reference_pressure=2000.0,
                connection_oil_rates=np.array([1e-6]),
                connection_water_rates=np.zeros(1),
                connection_gas_rates=np.zeros(1),
                representative_depths=np.array([1500.0]),
                representative_measured_depths=np.array([measured_depth]),
                connection_fluids=compile_connection_fluids(
                    connection_samples=hydrostatic_samples()[:1], dtype=np.float64
                ),
                tubing_fluid_table=tubing_fluids,
                is_injector=False,
                branches=make_single_bore_tree(),
                pressures=pressures,
            )
            changes.append(pressures[0] - 2000.0)
        vertical, bent = changes
        assert vertical > 100.0
        assert bent == pytest.approx(vertical, rel=1e-6)


class TestPerforationPressuresFromTable:
    """A wellbore model with a tubing fluid table walks its connections with the fluids of the table."""

    @staticmethod
    def make_model(*, use_table: bool) -> tuple[WellBoreModel, TubingFluidTable]:
        from bores.deck import DeckFile
        from bores.simulation.case.deck import load_case
        from bores.types import UnitSystem
        from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
        from bores.wells.hydraulics.tubing_fluids import build_tubing_fluid_table

        case = load_case(
            DeckFile.from_file("data/spe1/SPE1CASE1.DATA", encoding="utf-8"), temperature=200.0
        )
        table = build_tubing_fluid_table(
            pvt_tables=case.model.fluid.pvt.regions[1].tables,
            temperature=200.0,
            gas_liquid_surface_tension=20.0,
        )
        model = homogeneous_wellbore(
            tubing_inner_diameter=2.5,
            unit_system=UnitSystem.FIELD,
            tubing_fluid_table=table,
            use_tubing_fluid_table=use_table,
        )
        return model, table

    @staticmethod
    def make_arguments() -> dict[str, object]:
        from tests.wells.factories import make_connection_fluids

        return dict(
            reference_depth=8300.0,
            reference_measured_depth=8300.0,
            reference_pressure=3500.0,
            representative_depths=np.array([8300.0, 8330.0, 8360.0]),
            representative_measured_depths=np.array([8300.0, 8330.0, 8360.0]),
            connection_fluids=make_connection_fluids(count=3),
            connection_oil_rates=np.array([100.0, 150.0, 50.0]),
            connection_water_rates=np.array([10.0, 0.0, 5.0]),
            connection_gas_rates=np.array([20.0, 30.0, 10.0]),
            is_injector=False,
        )

    def test_the_walk_is_the_one_that_reads_the_table(self) -> None:
        from bores.wells.hydraulics.base import make_single_bore_tree
        from bores.wells.hydraulics.dispatch import compute_perforation_pressures
        from bores.wells.hydraulics.homogeneous import walk_perforation_pressures_from_table

        model, table = self.make_model(use_table=True)
        arguments = self.make_arguments()
        actual = compute_perforation_pressures(wellbore=model, **arguments)
        expected = np.empty(3)
        walk_perforation_pressures_from_table(
            model=model.options,
            tubing_fluid_table=table,
            branches=make_single_bore_tree(dtype=np.float64),
            pressures=expected,
            **arguments,
        )
        np.testing.assert_array_equal(actual, expected)

    def test_the_walk_is_written_into_the_array_it_is_given(self) -> None:
        from bores.wells.hydraulics.dispatch import compute_perforation_pressures

        model, _ = self.make_model(use_table=True)
        out = np.full(3, np.nan)
        returned = compute_perforation_pressures(wellbore=model, out=out, **self.make_arguments())
        assert returned is out
        assert np.isfinite(out).all()

    def test_a_model_that_does_not_use_its_table_walks_with_the_fluids_of_the_cells(self) -> None:
        from bores.wells.hydraulics.dispatch import compute_perforation_pressures

        with_table, _ = self.make_model(use_table=True)
        without_table, _ = self.make_model(use_table=False)
        arguments = self.make_arguments()
        assert not np.array_equal(
            compute_perforation_pressures(wellbore=with_table, **arguments),
            compute_perforation_pressures(wellbore=without_table, **arguments),
        )
