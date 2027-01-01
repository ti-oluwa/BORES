"""Tests for `bores.simulation.runspec.options.wells`."""

import math
import typing

import pytest

from bores.errors import ValidationError
from bores.simulation.runspec.options.wells import (
    ConnectionPressureMode,
    UnitFactors,
    WellSolveOptions,
)
from bores.types import UnitSystem
from bores.validation import ValidationReport


class TestUnitFactors:
    """The unit-system constants of one resolution pass."""

    @pytest.mark.parametrize(
        ("getter", "source", "name"),
        [
            ("get_hydrostatic_divisor", "bores.wells.hydraulics.base", "get_hydrostatic_divisor"),
            (
                "get_pressure_per_density_and_depth",
                "bores.wells.hydraulics.hydrostatic",
                "get_pressure_per_density_and_depth",
            ),
        ],
    )
    def test_each_constant_is_worked_out_once_per_unit_system(
        self, monkeypatch: pytest.MonkeyPatch, getter: str, source: str, name: str
    ) -> None:
        calls: list[UnitSystem] = []

        def read(unit_system: UnitSystem) -> float:
            calls.append(unit_system)
            return 2.5 if unit_system == UnitSystem.FIELD else 4.0

        monkeypatch.setattr(f"{source}.{name}", read)
        factors = UnitFactors()
        values = [
            getattr(factors, getter)(unit_system=unit_system)
            for unit_system in (UnitSystem.FIELD, UnitSystem.FIELD, UnitSystem.SI)
        ]
        assert values == [2.5, 2.5, 4.0]
        assert calls == [UnitSystem.FIELD, UnitSystem.SI]

    def test_a_new_pass_reads_the_constants_again(self, monkeypatch: pytest.MonkeyPatch) -> None:
        calls: list[UnitSystem] = []
        monkeypatch.setattr(
            "bores.wells.hydraulics.base.get_hydrostatic_divisor",
            lambda unit_system: calls.append(unit_system) or 1.0,
        )
        for _ in range(2):
            UnitFactors().get_hydrostatic_divisor(unit_system=UnitSystem.FIELD)
        assert len(calls) == 2


class TestValidation:
    """The checks on a whole options, for values its constructor lets through."""

    @pytest.mark.parametrize("unit_system", [UnitSystem.FIELD, UnitSystem.METRIC])
    def test_the_defaults_have_no_findings(self, unit_system: UnitSystem) -> None:
        assert not WellSolveOptions(unit_system=unit_system).validate().issues

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("maximum_well_iterations", 2.5),
            ("maximum_well_iterations", math.nan),
            ("maximum_well_iterations", math.inf),
            ("maximum_well_pressure_iterations", 2.5),
            ("maximum_well_pressure_iterations", math.nan),
            ("maximum_well_pressure_iterations", math.inf),
            ("parallel_chunk_size", -1),
            ("parallel_chunk_size", 2.5),
            ("parallel_chunk_size", math.nan),
            ("parallel_chunk_size", math.inf),
            ("well_convergence_tolerance", 1.0),
            ("well_convergence_tolerance", math.nan),
            ("well_convergence_tolerance", math.inf),
            ("producer_bhp_floor", math.nan),
            ("producer_bhp_floor", math.inf),
            ("injector_bhp_bracket_multiplier", math.nan),
            ("injector_bhp_bracket_multiplier", math.inf),
            ("enforce_economic_limits", "no"),
        ],
    )
    def test_a_value_the_run_cannot_use_is_named_with_its_field(
        self, field: str, value: typing.Any
    ) -> None:
        options = WellSolveOptions(**{field: value})
        with pytest.raises(ValidationError, match=f"`{field}` must be .*{value}"):
            options.validate()

    def test_findings_go_to_the_report_that_is_given(self) -> None:
        report = ValidationReport()
        WellSolveOptions(parallel_chunk_size=-1, producer_bhp_floor=math.inf).validate(report)
        assert len(report.errors) == 2


class TestWellConvergenceTolerances:
    """The strict and the relaxed tolerance of a well solve."""

    def test_the_relaxed_default_is_looser_than_the_strict_default(self) -> None:
        options = WellSolveOptions()
        assert options.relaxed_well_convergence_tolerance > options.well_convergence_tolerance

    def test_a_strict_tolerance_above_the_relaxed_default_brings_the_default_with_it(self) -> None:
        options = WellSolveOptions(well_convergence_tolerance=5e-2)
        assert options.relaxed_well_convergence_tolerance == 5e-2

    def test_a_relaxed_tolerance_below_the_strict_one_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="relaxed_well_convergence_tolerance"):
            WellSolveOptions(
                well_convergence_tolerance=1e-4, relaxed_well_convergence_tolerance=1e-5
            )

    @pytest.mark.parametrize("value", [1.0, math.nan, math.inf])
    def test_a_relaxed_tolerance_the_run_cannot_use_is_named(self, value: float) -> None:
        options = WellSolveOptions(relaxed_well_convergence_tolerance=value)
        with pytest.raises(ValidationError, match=r"`relaxed_well_convergence_tolerance` must be"):
            options.validate()


class TestSavedSpecs:
    """A options saved before a field was removed is still read."""

    def test_a_saved_spec_with_a_field_that_no_longer_exists_loads_without_it(self) -> None:
        from bores.serde.base import converter

        options = WellSolveOptions()
        saved = {**converter.unstructure(options), "use_compiled_resolution": True}
        assert converter.structure(saved, WellSolveOptions) == options


class TestConnectionPressureMode:
    """The mode is taken as itself or by its name."""

    def test_a_name_is_read_as_the_mode(self) -> None:
        options = WellSolveOptions(connection_pressure_mode="hydrostatic")
        assert options.connection_pressure_mode is ConnectionPressureMode.HYDROSTATIC

    def test_an_unknown_name_is_refused_with_the_names_there_are(self) -> None:
        with pytest.raises(ValidationError, match="'uniform_bhp'"):
            WellSolveOptions(connection_pressure_mode="static")
