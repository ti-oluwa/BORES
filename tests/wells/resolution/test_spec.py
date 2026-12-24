"""Tests for `bores.wells.resolution.spec`."""

import math
import typing

import pytest

from bores.errors import ValidationError
from bores.types import UnitSystem
from bores.validation import ValidationReport
from bores.wells.resolution import spec as spec_module
from bores.wells.resolution.spec import UnitFactors, WellControlSpec


class TestUnitFactors:
    """The unit-system constants of one resolution pass."""

    @pytest.mark.parametrize(
        ("getter", "source"),
        [
            ("get_hydrostatic_divisor", "get_hydrostatic_divisor"),
            ("get_pressure_per_density_and_depth", "get_pressure_per_density_and_depth"),
        ],
    )
    def test_each_constant_is_worked_out_once_per_unit_system(
        self, monkeypatch: pytest.MonkeyPatch, getter: str, source: str
    ) -> None:
        calls: list[UnitSystem] = []

        def read(unit_system: UnitSystem) -> float:
            calls.append(unit_system)
            return 2.5 if unit_system == UnitSystem.FIELD else 4.0

        monkeypatch.setattr(spec_module, source, read)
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
            spec_module,
            "get_hydrostatic_divisor",
            lambda unit_system: calls.append(unit_system) or 1.0,
        )
        for _ in range(2):
            UnitFactors().get_hydrostatic_divisor(unit_system=UnitSystem.FIELD)
        assert len(calls) == 2


class TestValidation:
    """The checks on a whole spec, for values its constructor lets through."""

    @pytest.mark.parametrize("unit_system", [UnitSystem.FIELD, UnitSystem.METRIC])
    def test_the_defaults_have_no_findings(self, unit_system: UnitSystem) -> None:
        assert not WellControlSpec(unit_system=unit_system).validate().issues

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("max_fixed_point_iterations", 2.5),
            ("max_fixed_point_iterations", math.nan),
            ("max_fixed_point_iterations", math.inf),
            ("max_bisection_iterations", 2.5),
            ("max_bisection_iterations", math.nan),
            ("max_bisection_iterations", math.inf),
            ("parallel_chunk_size", -1),
            ("parallel_chunk_size", 2.5),
            ("parallel_chunk_size", math.nan),
            ("parallel_chunk_size", math.inf),
            ("rate_convergence_tolerance", 1.0),
            ("rate_convergence_tolerance", math.nan),
            ("rate_convergence_tolerance", math.inf),
            ("producer_bhp_floor", math.nan),
            ("producer_bhp_floor", math.inf),
            ("injector_bhp_bracket_multiplier", math.nan),
            ("injector_bhp_bracket_multiplier", math.inf),
            ("connection_pressure_mode", "hydraulic"),
            ("enforce_economic_limits", "no"),
            ("use_compiled_resolution", "no"),
        ],
    )
    def test_a_value_the_run_cannot_use_is_named_with_its_field(
        self, field: str, value: typing.Any
    ) -> None:
        spec = WellControlSpec(**{field: value})
        with pytest.raises(ValidationError, match=f"`{field}` must be .*{value}"):
            spec.validate()

    def test_findings_go_to_the_report_that_is_given(self) -> None:
        report = ValidationReport()
        WellControlSpec(parallel_chunk_size=-1, producer_bhp_floor=math.inf).validate(report)
        assert len(report.errors) == 2
