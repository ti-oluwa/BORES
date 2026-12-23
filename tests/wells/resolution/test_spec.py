"""Tests for `bores.wells.resolution.spec`."""

import pytest

from bores.types import UnitSystem
from bores.wells.resolution import spec as spec_module
from bores.wells.resolution.spec import UnitFactors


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
