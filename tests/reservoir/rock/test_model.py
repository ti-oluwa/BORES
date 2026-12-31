"""Tests for `bores.reservoir.rock.model`."""

import warnings

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.reservoir.rock.model import ENDPOINT_SCALING_KEYWORDS, Rock
from bores.simulation.runspec.deck import load_saturation_options

BASE = "METRIC\nSPECGRID\n 2 1 1 1 F /\nPORO\n 0.2 0.2 /\nPERMX\n 100 100 /\n"

ARRAYS = "SWL\n 0.04 0.16 /\nSWCR\n 0.12 0.24 /\nSGCR\n 0.03 0.05 /\n"


class Grid:
    n_cells = 2


def rock(body: str, **options: bool) -> Rock:
    return Rock.from_deck(DeckFile(BASE + body), grid=Grid(), **options)  # type: ignore[arg-type]


HEADER = "METRIC\nSPECGRID\n 2 1 1 1 F /\nENDSCALE\n /\nPORO\n 0.2 0.2 /\nPERMX\n 100 100 /\n"


def rock_from(extra: str) -> Rock:
    return Rock.from_deck(DeckFile(HEADER + extra), grid=Grid())  # type: ignore[arg-type]


class TestGate:
    def test_arrays_without_endscale_are_ignored_with_a_warning(self) -> None:
        with pytest.warns(
            UserWarning, match="`SWL`, `SWCR`, `SGCR` are in the deck but end point"
        ):
            result = rock(ARRAYS)
        np.testing.assert_allclose(result.connate_water_saturation, 0.0)
        np.testing.assert_allclose(result.residual_gas_saturation, 0.0)

    def test_the_warning_names_only_what_is_present(self) -> None:
        with pytest.warns(UserWarning, match="`SWL` is in the deck"):
            rock("SWL\n 0.04 0.16 /\n")

    def test_arrays_with_endscale_are_used_and_nothing_warns(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = rock("ENDSCALE\n /\n" + ARRAYS)
        np.testing.assert_allclose(result.connate_water_saturation, [0.04, 0.16])
        np.testing.assert_allclose(result.residual_gas_saturation, [0.03, 0.05])

    def test_a_deck_with_no_arrays_and_no_endscale_is_silent(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            rock("")

    def test_the_argument_overrides_the_deck_both_ways(self) -> None:
        with pytest.warns(UserWarning):
            off = rock("ENDSCALE\n /\n" + ARRAYS, endpoint_scaling=False)
        np.testing.assert_allclose(off.connate_water_saturation, 0.0)
        on = rock(ARRAYS, endpoint_scaling=True)
        np.testing.assert_allclose(on.connate_water_saturation, [0.04, 0.16])

    def test_every_gated_keyword_is_one_the_rock_reads(self) -> None:
        assert {
            "SWL",
            "SWCR",
            "SGCR",
            "SOWCR",
            "SOGCR",
            "SGL",
            "SGU",
            "SWU",
            "SWLPC",
            "SGLPC",
        } <= set(ENDPOINT_SCALING_KEYWORDS)

    def test_the_run_spec_flag_follows_the_deck_unless_set(self) -> None:
        assert (
            load_saturation_options(DeckFile(BASE + "ENDSCALE\n /\n")).endpoint_scaling_enabled
            is True
        )
        assert load_saturation_options(DeckFile(BASE)).endpoint_scaling_enabled is False
        from bores.simulation.runspec.options.model import SaturationOptions

        assert SaturationOptions().endpoint_scaling_enabled is None


class TestNewEndpoints:
    def test_they_are_none_when_the_deck_gives_none(self) -> None:
        result = rock("ENDSCALE\n /\n" + ARRAYS)
        assert result.connate_gas_saturation is None and result.maximum_gas_saturation is None
        assert result.maximum_water_saturation is None
        assert result.capillary_connate_water_saturation is None
        assert result.capillary_connate_gas_saturation is None

    def test_they_are_read(self) -> None:
        result = rock(
            "ENDSCALE\n /\nSWL\n 0.1 0.2 /\nSGL\n 0.01 0.02 /\nSGU\n 0.8 0.7 /\nSWU\n 0.95 0.9 /\n"
            "SWLPC\n 0.11 0.21 /\nSGLPC\n 0.012 0.022 /\n"
        )
        np.testing.assert_allclose(result.connate_gas_saturation, [0.01, 0.02])
        np.testing.assert_allclose(result.maximum_gas_saturation, [0.8, 0.7])
        np.testing.assert_allclose(result.maximum_water_saturation, [0.95, 0.9])
        np.testing.assert_allclose(result.capillary_connate_water_saturation, [0.11, 0.21])
        np.testing.assert_allclose(result.capillary_connate_gas_saturation, [0.012, 0.022])

    def test_a_cell_the_deck_does_not_set_takes_the_value_the_functions_would_give(self) -> None:
        body = (
            "ENDSCALE\n /\nSWL\n 0.1 0.2 /\n"
            "EQUALS\n SGL 0.01 1 1 1 1 1 1 /\n SGU 0.8 1 1 1 1 1 1 /\n SWU 0.9 1 1 1 1 1 1 /\n"
            " SWLPC 0.15 1 1 1 1 1 1 /\n SGLPC 0.02 1 1 1 1 1 1 /\n/\n"
        )
        result = rock(body)
        np.testing.assert_allclose(result.connate_gas_saturation, [0.01, 0.0])
        np.testing.assert_allclose(result.maximum_gas_saturation, [0.8, 1.0 - 0.2])
        np.testing.assert_allclose(result.maximum_water_saturation, [0.9, 1.0])
        np.testing.assert_allclose(result.capillary_connate_water_saturation, [0.15, 0.2])
        np.testing.assert_allclose(result.capillary_connate_gas_saturation, [0.02, 0.0])

    def test_a_saturation_outside_zero_to_one_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="maximum_water_saturation"):
            rock("ENDSCALE\n /\nSWU\n 1.5 1 /\n")

    def test_they_survive_unit_conversion_unchanged(self) -> None:
        from bores.types import UnitSystem

        result = rock("ENDSCALE\n /\nSGL\n 0.01 0.02 /\n")
        converted = result.convert(UnitSystem.FIELD)
        np.testing.assert_allclose(converted.connate_gas_saturation, [0.01, 0.02])


class TestEndpointsFromDeck:
    """`Rock.from_deck` reads saturation endpoints under their Eclipse names or BORES aliases."""

    def test_eclipse_names_are_read(self) -> None:
        rock = rock_from("SWL\n 0.04 0.16 /\nSWCR\n 0.12 0.24 /\n")
        np.testing.assert_allclose(rock.connate_water_saturation, [0.04, 0.16])
        np.testing.assert_allclose(rock.irreducible_water_saturation, [0.12, 0.24])

    def test_bores_aliases_are_read_when_the_eclipse_name_is_absent(self) -> None:
        rock = rock_from("SWCON\n 0.05 0.06 /\nSWCRIT\n 0.1 0.11 /\n")
        np.testing.assert_allclose(rock.connate_water_saturation, [0.05, 0.06])
        np.testing.assert_allclose(rock.irreducible_water_saturation, [0.1, 0.11])

    def test_eclipse_name_wins_over_its_alias(self) -> None:
        rock = rock_from(
            "SWL\n 0.04 0.16 /\nSWCON\n 0.5 0.5 /\nSWCR\n 0.12 0.24 /\nSWCRIT\n 0.9 0.9 /\n"
        )
        np.testing.assert_allclose(rock.connate_water_saturation, [0.04, 0.16])
        np.testing.assert_allclose(rock.irreducible_water_saturation, [0.12, 0.24])

    @pytest.mark.parametrize("name", ["SWL", "SWCON"])
    def test_absent_critical_saturation_defaults_to_connate_under_either_name(
        self, name: str
    ) -> None:
        rock = rock_from(f"{name}\n 0.04 0.16 /\n")
        np.testing.assert_allclose(rock.irreducible_water_saturation, [0.04, 0.16])

    def test_other_endpoints_keep_their_eclipse_names(self) -> None:
        rock = rock_from("SOWCR\n 0.13 0.13 /\nSOGCR\n 0.07 0.07 /\nSGCR\n 0.03 0.03 /\n")
        np.testing.assert_allclose(rock.residual_oil_saturation_water, 0.13)
        np.testing.assert_allclose(rock.residual_oil_saturation_gas, 0.07)
        np.testing.assert_allclose(rock.residual_gas_saturation, 0.03)

    def test_cells_no_record_assigns_fall_back_to_zero_without_satfunc(self) -> None:
        rock = rock_from("EQUALS\n SWL 0.04 1 1 1 1 1 1 /\n SWCR 0.12 1 1 1 1 1 1 /\n/\n")
        np.testing.assert_allclose(rock.connate_water_saturation, [0.04, 0.0])
        np.testing.assert_allclose(rock.irreducible_water_saturation, [0.12, 0.0])


class TestSaturationEndpointDefaults:
    """An endpoint the deck leaves out is the saturation function's own."""

    @staticmethod
    def satfunc_with_table() -> object:
        from types import SimpleNamespace

        from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable

        # Connate water 0.2, krw zero up to Swcr = 0.3, and the axis ends at Sw = 0.95.
        sw = np.linspace(0.2, 0.95, 16)
        table = TwoPhaseRelPermTable(
            wetting_phase="water",
            non_wetting_phase="oil",
            reference_saturation=sw,
            wetting_phase_relative_permeability=0.8 * np.clip((sw - 0.3) / 0.45, 0.0, 1.0) ** 2,
            non_wetting_phase_relative_permeability=np.clip((0.75 - sw) / 0.55, 0.0, 1.0) ** 2,
            reference_phase="wetting",
        )
        return SimpleNamespace(region=lambda number: SimpleNamespace(relative_permeability=table))

    def test_critical_and_maximum_water_come_from_the_table_not_from_connate_water(self) -> None:
        endpoints = Rock.get_saturation_endpoints(
            satfunc=self.satfunc_with_table(),  # type: ignore[arg-type]
            saturation_region=np.array([1, 1]),
            n_cells=2,
            dtype=np.float64,
        )
        np.testing.assert_allclose(endpoints["connate_water_saturation"], 0.2)
        np.testing.assert_allclose(endpoints["irreducible_water_saturation"], 0.3)
        np.testing.assert_allclose(endpoints["maximum_water_saturation"], 0.95)


class TestDrainageEndpoints:
    """`KR*` and `PC*` arrays load with `ENDSCALE` and keep unset cells as `NaN` for the table."""

    def test_relative_permeability_and_capillary_pressure_values_load(self) -> None:
        loaded = rock_from("KRW\n 0.6 0.7 /\nKRORG\n 0.9 0.8 /\nPCW\n 10 20 /\n")
        assert loaded.drainage_endpoints is not None
        np.testing.assert_allclose(
            loaded.drainage_endpoints.maximum_water_relative_permeability, [0.6, 0.7]
        )
        np.testing.assert_allclose(
            loaded.drainage_endpoints.oil_relative_permeability_at_critical_gas, [0.9, 0.8]
        )
        assert loaded.drainage_endpoints.maximum_gas_relative_permeability is None
        assert loaded.endpoint_scaling is True

    def test_imbibition_end_points_load_with_them(self) -> None:
        loaded = rock_from("ISGCR\n 0.1 0.1 /\nIKRG\n 0.4 0.4 /\n")
        assert loaded.imbibition_endpoints is not None
        np.testing.assert_allclose(loaded.imbibition_endpoints.critical_gas_saturation, 0.1)

    def test_only_the_capillary_pressures_change_with_the_unit_system(self) -> None:
        from bores.types import UnitSystem

        converted = rock_from("KRW\n 0.6 0.7 /\nPCW\n 10 20 /\n").convert(UnitSystem.FIELD)
        assert converted.drainage_endpoints is not None
        np.testing.assert_allclose(
            converted.drainage_endpoints.maximum_water_relative_permeability, [0.6, 0.7]
        )
        assert converted.drainage_endpoints.maximum_oil_water_capillary_pressure[0] > 10.0 * 14.0

    def test_a_relative_permeability_above_one_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="KRW"):
            rock_from("KRW\n 1.5 0.7 /\n")

    def test_the_arrays_are_ignored_without_endscale(self) -> None:
        with pytest.warns(UserWarning, match="`KRW`"):
            loaded = rock("KRW\n 0.6 0.7 /\n")
        assert loaded.drainage_endpoints is None
        assert loaded.endpoint_scaling is False


class TestSwatinitLoads:
    def test_it_is_read_without_endscale(self) -> None:
        result = rock("SWATINIT\n 0.3 0.4 /\n" + ARRAYS)
        np.testing.assert_allclose(result.initial_water_saturation, [0.3, 0.4])

    def test_it_is_none_when_the_deck_gives_none(self) -> None:
        assert rock(ARRAYS).initial_water_saturation is None

    def test_a_cell_the_deck_does_not_set_is_nan(self) -> None:
        result = rock("EQUALS\n SWATINIT 0.3 1 1 1 1 1 1 /\n/\n" + ARRAYS)
        assert result.initial_water_saturation[0] == pytest.approx(0.3)
        assert np.isnan(result.initial_water_saturation[1])

    def test_a_saturation_outside_zero_to_one_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="initial_water_saturation"):
            rock("SWATINIT\n 1.5 0.4 /\n" + ARRAYS)


def messages(rock_: Rock) -> list[str]:
    from bores.validation import ValidationReport

    report = ValidationReport()
    rock_.validate(report=report)
    return [str(issue) for issue in report.issues]


class TestEndpointValidation:
    """`Rock.validate` reaches the scaling models it holds."""

    def test_a_consistent_rock_has_no_finding_about_its_end_points(self) -> None:
        assert not [m for m in messages(rock_from(ARRAYS)) if "end point" in m or "above" in m]

    def test_a_critical_saturation_above_the_maximum_is_warned_about(self) -> None:
        found = messages(rock_from("SWCR\n 0.5 0.1 /\nSWU\n 0.4 0.9 /\n"))
        assert any(
            "`irreducible_water_saturation` is above `maximum_water_saturation` in 1 cell" in m
            for m in found
        )

    def test_a_relative_permeability_above_its_maximum_is_warned_about_with_its_source(
        self,
    ) -> None:
        found = messages(rock_from("KRO\n 0.5 0.9 /\nKRORW\n 0.8 0.6 /\n"))
        assert any(
            m.startswith(
                "[warning] drainage end points > DrainageEndpoints: `oil_relative_permeability_at_critical_water` is above"
            )
            and "1 cell" in m
            for m in found
        )

    def test_a_jfunction_exponent_that_is_negative_is_an_error(self) -> None:
        from bores.errors import ValidationError

        deck = rock_from("JFUNC\n WATER 30 1* -0.5 /\n")
        with pytest.raises(ValidationError, match="exponent `alpha`"):
            deck.validate()

    def test_a_surface_tension_the_curves_never_use_is_warned_about(self) -> None:
        found = messages(rock_from("JFUNC\n WATER 30 20 /\n"))
        assert any(
            "gas-oil surface tension, but its `water` curves never use it" in m for m in found
        )

    def test_a_swatinit_that_gives_no_value_is_warned_about(self) -> None:
        import attrs

        empty = attrs.evolve(rock_from(ARRAYS), initial_water_saturation=np.full(2, np.nan))
        assert any("`SWATINIT` gives no value in any cell" in m for m in messages(empty))

    def test_a_swatinit_that_gives_values_is_not(self) -> None:
        assert not any("SWATINIT" in m for m in messages(rock_from("SWATINIT\n 0.3 0.4 /\n")))


class TestPoreVolumeByPvtRegion:
    """With `ROCK` records for several PVT regions, each cell compacts by its own region's record."""

    DECK = (
        "FIELD\nSPECGRID\n 2 1 1 1 F /\nPROPS\nPVTNUM\n 1 2 /\nROCK\n 4000 3e-6 /\n 4000 3e-5 /\n"
    )

    def test_two_pvt_regions_with_different_compressibility_give_different_multipliers(
        self,
    ) -> None:
        from bores.reservoir.regions import Regions
        from bores.reservoir.rock.compressibility import RockCompressibilityTables

        deck_file = DeckFile(self.DECK)
        regions = Regions.from_deck(deck_file, n_cells=2, use_default=False)
        tables = RockCompressibilityTables.from_deck(deck_file)
        pressure = np.array([3000.0, 3000.0])
        multipliers = tables.evaluate(
            quantity="pore_volume_multiplier", pressure=pressure, rock_region=regions.rock_region
        )
        assert multipliers[0] == pytest.approx(1.0 - 3e-6 * 1000.0, rel=1e-3)
        assert multipliers[1] == pytest.approx(1.0 - 3e-5 * 1000.0, rel=1e-3)


class TestPressureDependentMultipliers:
    """Pore volume and transmissibility multipliers come with their pressure derivatives."""

    ROCKTAB = "PROPS\nROCKTAB\n 100 0.90 0.80\n 200 1.00 1.00\n 300 1.20 1.50\n 400 1.30 1.60 /\n"
    FLAT_TRANSMISSIBILITY = (
        "PROPS\nROCKTAB\n 100 0.90 1.0\n 200 1.00 1.0\n 300 1.20 1.0\n 400 1.30 1.0 /\n"
    )
    PRESSURES = np.array([130.0, 270.0])

    @pytest.mark.parametrize(
        ("multiplier", "derivative"),
        [
            ("get_pore_volume_multiplier", "get_pore_volume_multiplier_derivative"),
            ("get_transmissibility_multiplier", "get_transmissibility_multiplier_derivative"),
        ],
    )
    def test_the_derivative_matches_a_finite_difference_of_the_multiplier(
        self, multiplier: str, derivative: str
    ) -> None:
        compacting = rock(self.ROCKTAB)
        # Inside one linear segment of the table, and wide enough for the table's float32
        step = 5.0
        numerical = (
            getattr(compacting, multiplier)(pressure=self.PRESSURES + step)
            - getattr(compacting, multiplier)(pressure=self.PRESSURES - step)
        ) / (2.0 * step)
        np.testing.assert_allclose(
            getattr(compacting, derivative)(pressure=self.PRESSURES), numerical, rtol=1e-4
        )

    def test_a_rock_without_compressibility_data_has_zero_derivative(self) -> None:
        incompressible = rock("")
        np.testing.assert_array_equal(
            incompressible.get_transmissibility_multiplier_derivative(pressure=self.PRESSURES), 0.0
        )

    @pytest.mark.parametrize("body", ["", ROCKTAB], ids=["no_data", "rocktab"])
    @pytest.mark.parametrize(
        "method",
        ["get_transmissibility_multiplier", "get_transmissibility_multiplier_derivative"],
    )
    def test_writing_into_a_buffer_gives_the_same_values_and_returns_it(
        self, body: str, method: str
    ) -> None:
        compacting = rock(body)
        buffer = np.full(self.PRESSURES.shape, -7.0)
        result = getattr(compacting, method)(pressure=self.PRESSURES, dtype=np.float64, out=buffer)
        assert result is buffer
        np.testing.assert_allclose(
            buffer, getattr(compacting, method)(pressure=self.PRESSURES, dtype=np.float64)
        )

    @pytest.mark.parametrize(
        ("body", "expected"),
        [("", False), (FLAT_TRANSMISSIBILITY, False), (ROCKTAB, True)],
        ids=["no_data", "pore_volume_only", "transmissibility_column"],
    )
    def test_it_reports_whether_transmissibility_depends_on_pressure(
        self, body: str, expected: bool
    ) -> None:
        assert rock(body).has_pressure_dependent_transmissibility is expected


class TestPoreVolumeAndDerivativeBuffers:
    """`Reservoir.compute_pore_volumes_and_derivative` fills the caller's buffers in place."""

    def test_buffers_hold_the_compacted_volume_and_its_slope_and_are_returned(self) -> None:
        from types import SimpleNamespace

        from bores.reservoir.model import Reservoir

        compacting = rock(TestPressureDependentMultipliers.ROCKTAB)
        reservoir = SimpleNamespace(rock=compacting, regions=None)
        reference = np.array([1000.0, 2000.0], dtype=np.float32)
        pressure = np.array([130.0, 270.0], dtype=np.float32)
        out = np.empty(2, dtype=np.float32)
        out_derivative = np.empty(2, dtype=np.float32)

        volumes, slopes = Reservoir.compute_pore_volumes_and_derivative(
            reservoir,  # type: ignore[arg-type]
            pressure=pressure,
            reference_pore_volumes=reference,
            out=out,
            out_derivative=out_derivative,
        )

        assert volumes is out and slopes is out_derivative
        multiplier = compacting.get_pore_volume_multiplier(pressure=pressure)
        slope = compacting.get_pore_volume_multiplier_derivative(pressure=pressure)
        np.testing.assert_allclose(out, reference * multiplier, rtol=1e-6)
        np.testing.assert_allclose(out_derivative, reference * slope, rtol=1e-6)


class TestRockCompressibilityTableQuery:
    """A pressure that is NaN has no multiplier, and does not read past the table."""

    @pytest.mark.parametrize("method", ["linear", "cubic"])
    @pytest.mark.parametrize("name", ["pore_volume_multiplier", "pore_volume_multiplier_dp"])
    def test_a_nan_pressure_gives_nan_and_the_others_are_unchanged(
        self, method: str, name: str
    ) -> None:
        from bores.reservoir.rock.compressibility import RockCompressibilityTable

        pressures = np.array([1000.0, 2000.0, 3000.0, 4000.0])
        table = RockCompressibilityTable(
            pressures=pressures,
            pore_volume_multipliers=np.array([0.9, 0.95, 1.0, 1.02]),
            transmissibility_multipliers=np.ones(4),
            reference_pressure=3000.0,
            interpolation_method=method,  # type: ignore[arg-type]
        )
        query = np.array([np.nan, 2500.0, np.nan, 5000.0, 500.0])

        result = getattr(table, name)(query)
        expected = getattr(table, name)(query[[1, 3, 4]])

        assert np.isnan(result[[0, 2]]).all()
        np.testing.assert_allclose(result[[1, 3, 4]], expected)


class TestPoreVolumeMultipliers:
    """`MULTPV` scales the pore volume of a cell and nothing else."""

    def test_the_pore_volume_is_scaled_and_the_porosity_is_not(self) -> None:
        from types import SimpleNamespace

        from bores.reservoir.model import Reservoir

        scaled = rock("MULTPV\n 3 0.5 /\n")
        reservoir = SimpleNamespace(
            rock=scaled, grid=SimpleNamespace(cell_volumes=np.array([100.0, 100.0]))
        )
        volumes = Reservoir.pore_volumes.fget(reservoir)  # type: ignore[attr-defined, arg-type]
        np.testing.assert_allclose(volumes, [60.0, 10.0])
        np.testing.assert_array_equal(scaled.porosity, [0.2, 0.2])

    def test_a_deck_without_the_keyword_has_no_multipliers(self) -> None:
        assert rock("").pore_volume_multipliers is None

    def test_a_negative_multiplier_is_an_error(self) -> None:
        with pytest.raises(ValidationError, match="pore_volume_multipliers"):
            rock("MULTPV\n -1 1 /\n").validate()
