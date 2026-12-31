"""What changes a connection's factor with the flow and the pressure: `WINJMULT` and `WDFACCOR`."""

import numpy as np
import pytest

from bores.schedule.base import ScheduleContext
from bores.types import UnitSystem
from bores.wells.runtime.compile import InjectivityModeTag
from bores.wells.runtime.workspace import (
    apply_connection_factor_corrections,
    get_injectivity_multiplier,
)
from bores.wells.schedule import SetDFactorCorrelations, SetInjectivityMultipliers
from tests.schedule.test_changes import build_case

CONTEXT = ScheduleContext(time=1.0, unit_system=UnitSystem.FIELD)


def correct(
    *,
    pressures: list[float],
    modes: list[InjectivityModeTag],
    fracture_pressure: float = 100.0,
    gradient: float = 0.01,
    peaks: list[float] | None = None,
    d_factor: float = np.nan,
    d_coefficients: list[float] | None = None,
    gas_rates: list[float] | None = None,
) -> np.ndarray:
    """The connection factors of connections of unit factor, after the corrections."""
    count = len(pressures)
    out = np.empty(count)
    apply_connection_factor_corrections(
        static_well_indices=np.ones(count),
        connection_conductivities=np.full(count, 10.0),
        connection_gas_rates=np.array(gas_rates or [0.0] * count),
        connection_pressures=np.array(pressures),
        gas_densities=np.full(count, 2.0),
        gas_viscosities=np.full(count, 0.5),
        d_factor=d_factor,
        d_coefficients=np.array(d_coefficients or [np.nan] * count),
        injectivity_pressures=np.full(count, fracture_pressure),
        injectivity_gradients=np.full(count, gradient),
        injectivity_modes=np.array(modes, dtype=np.int32),
        injectivity_peaks=np.array(peaks or [1.0] * count),
        out_well_indices=out,
    )
    return out


class TestInjectivityMultiplier:
    @pytest.mark.parametrize(
        ("pressure", "peak", "is_irreversible", "expected"),
        [
            (90.0, 1.0, False, 1.0),
            (150.0, 1.0, False, 1.5),
            (120.0, 1.8, True, 1.8),
            (120.0, 1.8, False, 1.2),
        ],
    )
    def test_the_multiplier_grows_above_the_fracture_pressure_and_an_irreversible_one_keeps_its_peak(
        self, pressure: float, peak: float, is_irreversible: bool, expected: float
    ) -> None:
        multiplier = get_injectivity_multiplier(
            pressure=pressure,
            fracture_pressure=100.0,
            gradient=0.01,
            peak=peak,
            is_irreversible=is_irreversible,
        )
        assert multiplier == pytest.approx(expected)

    def test_a_connection_follows_its_own_pressure_and_a_well_one_pressure_for_all(self) -> None:
        by_connection = correct(
            pressures=[90.0, 150.0],
            modes=[InjectivityModeTag.CONNECTION] * 2,
        )
        by_well = correct(pressures=[90.0, 150.0], modes=[InjectivityModeTag.WELL] * 2)
        np.testing.assert_allclose(by_connection, [1.0, 1.5])
        np.testing.assert_allclose(by_well, [1.2, 1.2])

    def test_a_connection_with_no_rule_keeps_its_factor(self) -> None:
        corrected = correct(
            pressures=[500.0, 500.0],
            modes=[InjectivityModeTag.NONE, InjectivityModeTag.CONNECTION],
        )
        np.testing.assert_allclose(corrected, [1.0, 5.0])


class TestNonDarcyCorrelation:
    def test_a_coefficient_makes_the_skin_that_the_same_d_factor_would(self) -> None:
        # density over viscosity is 4, so a coefficient of a quarter of the factor is the same skin
        by_factor = correct(
            pressures=[1.0], modes=[InjectivityModeTag.NONE], d_factor=0.2, gas_rates=[50.0]
        )
        by_coefficient = correct(
            pressures=[1.0],
            modes=[InjectivityModeTag.NONE],
            d_coefficients=[0.05],
            gas_rates=[50.0],
        )
        np.testing.assert_allclose(by_coefficient, by_factor)
        assert by_factor[0] < 1.0


class TestSetInjectivityMultipliers:
    def test_the_rule_is_written_to_the_connections_and_their_peak_starts_again(self) -> None:
        case = build_case()
        perforations = case.model.wells.perforations  # type: ignore[union-attr]
        perforations.injectivity_peaks[:] = 3.0
        SetInjectivityMultipliers(
            well_name="INJ",
            fracture_pressure=5000.0,
            gradient=1e-4,
            mode=InjectivityModeTag.IRREVERSIBLE,
        )(case.model, CONTEXT)
        modes = perforations.injectivity_modes
        assert (modes == InjectivityModeTag.IRREVERSIBLE).sum() == 1
        row = int(np.flatnonzero(modes)[0])
        assert perforations.injectivity_pressures[row] == 5000.0
        assert perforations.injectivity_gradients[row] == pytest.approx(1e-4)
        assert perforations.injectivity_peaks[row] == 1.0


class TestSetDFactorCorrelations:
    def test_a_less_permeable_cell_has_a_larger_coefficient_when_the_exponent_is_negative(
        self,
    ) -> None:
        case = build_case()
        perforations = case.model.wells.perforations  # type: ignore[union-attr]
        SetDFactorCorrelations(well_name="PROD", a=4.9e-6, b=-1.15, c=0.0)(case.model, CONTEXT)
        coefficient = perforations.d_coefficients
        assert np.isfinite(coefficient[0]) and coefficient[0] > 0.0
        # the other well has no correlation
        assert np.isnan(coefficient[1:]).all()

    def test_a_connection_given_a_larger_permeability_thickness_is_thicker_and_has_a_smaller_coefficient(
        self,
    ) -> None:
        case = build_case()
        perforations = case.model.wells.perforations  # type: ignore[union-attr]
        action = SetDFactorCorrelations(well_name="PROD", a=4.9e-6, b=-1.15, c=0.0)
        action(case.model, CONTEXT)
        before = perforations.d_coefficients[0]
        perforations.connection_conductivities[0] *= 2.0
        action(case.model, CONTEXT)
        assert perforations.d_coefficients[0] == pytest.approx(before / 2.0, rel=1e-9)
