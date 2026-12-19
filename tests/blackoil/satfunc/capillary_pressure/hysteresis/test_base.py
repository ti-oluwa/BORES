"""Tests for `bores.blackoil.satfunc.capillary_pressure.hysteresis.base`: scans in each cell's frame.

A hysteresis table given end-points reads its drainage curves through the cell's drainage
end-points and its imbibition curves through the cell's imbibition ones, and scans between them.
"""

import numpy as np
import pytest

from bores.blackoil.satfunc.capillary_pressure.hysteresis import (
    CurvatureCapillaryPressureTable,
    HysteresisCapillaryPressureTable,
    KilloughCapillaryPressureTable,
)
from bores.blackoil.satfunc.capillary_pressure.tables import TwoPhaseCapillaryPressureTable
from bores.blackoil.satfunc.scaling.endpoints import CellEndpoints, make_table_axis_buffers
from bores.types import BooleanArray, FloatArray, OneDimension
from tests.blackoil.satfunc.capillary_pressure.test_scaled import (
    OIL_WATER_PRESSURE,
    WATER,
    make_endpoints,
    make_gas_oil,
    make_oil_water,
)

TABLE_MAXIMUM = float(OIL_WATER_PRESSURE.max())
SATURATION = np.linspace(0.32, 0.68, 9)
History = dict[str, BooleanArray[OneDimension] | FloatArray[OneDimension]]


def half_oil_water() -> TwoPhaseCapillaryPressureTable:
    """The drainage oil-water curve at half its pressure, as an imbibition curve."""
    return TwoPhaseCapillaryPressureTable(
        wetting_phase="water",
        non_wetting_phase="oil",
        reference_saturation=WATER,
        capillary_pressure=0.5 * OIL_WATER_PRESSURE,
        reference_phase="wetting",
        dtype=np.float64,
    )


def make_table(
    kind: str, imbibition: TwoPhaseCapillaryPressureTable
) -> HysteresisCapillaryPressureTable:
    drainage = make_oil_water("water")
    if kind == "killough":
        return KilloughCapillaryPressureTable(
            oil_water_drainage_table=drainage,
            gas_oil_drainage_table=make_gas_oil("gas"),
            oil_water_imbibition_table=imbibition,
        )
    return CurvatureCapillaryPressureTable(
        oil_water_drainage_table=drainage,
        gas_oil_drainage_table=make_gas_oil("gas"),
        oil_water_imbibition_table=imbibition,
        scanning_curvature=0.1,
    )


def history() -> History:
    size = SATURATION.size
    return dict(
        max_water_saturation=np.full(size, 0.7),
        min_water_saturation=np.full(size, 0.3),
        water_imbibition_flag=np.ones(size, dtype=bool),
        water_reversal_saturation=np.full(size, 0.3),
    )


def oil_water(
    table: HysteresisCapillaryPressureTable,
    drainage: CellEndpoints | None = None,
    imbibition: CellEndpoints | None = None,
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension]]:
    scaling = {}
    if drainage is not None:
        scaling = dict(
            endpoints=drainage,
            imbibition_endpoints=imbibition,
            axis_buffers=make_table_axis_buffers(size=SATURATION.size, dtype=np.float64),
        )
    gas = np.zeros(SATURATION.size)
    values, slopes = table.evaluate_with_derivatives(
        water_saturation=SATURATION,
        oil_saturation=1.0 - SATURATION,
        gas_saturation=gas,
        **history(),
        **scaling,
    )
    assert slopes is not None
    return np.asarray(values["oil_water"]), np.asarray(slopes["dpcow_dsw"])


KINDS = ["killough", "curvature"]


class TestScaledCapillaryPressureHysteresis:
    """The scan runs between the drainage and imbibition curves, each scaled to its end-points."""

    @pytest.mark.parametrize("kind", KINDS)
    def test_the_tables_own_end_points_leave_the_scan_unchanged(self, kind: str) -> None:
        table = make_table(kind, half_oil_water())
        plain = oil_water(table)
        scaled = oil_water(table, drainage=make_endpoints(), imbibition=make_endpoints())
        np.testing.assert_allclose(scaled[0], plain[0], atol=1e-9)
        np.testing.assert_allclose(scaled[1], plain[1], atol=1e-9)

    @pytest.mark.parametrize("kind", KINDS)
    def test_twice_the_largest_pressure_on_both_curves_doubles_the_scan(self, kind: str) -> None:
        table = make_table(kind, half_oil_water())
        plain = oil_water(table)
        scaled = oil_water(
            table,
            drainage=make_endpoints(maximum_oil_water_capillary_pressure=2.0 * TABLE_MAXIMUM),
            # The imbibition table tops out at half the drainage one.
            imbibition=make_endpoints(maximum_oil_water_capillary_pressure=TABLE_MAXIMUM),
        )
        np.testing.assert_allclose(scaled[0], 2.0 * plain[0], rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(scaled[1], 2.0 * plain[1], rtol=1e-9, atol=1e-9)

    @pytest.mark.parametrize("kind", KINDS)
    def test_one_table_scaled_to_other_imbibition_end_points_scans(self, kind: str) -> None:
        drainage = make_oil_water("water")
        table = make_table(kind, drainage)
        own = make_endpoints()
        lower = make_endpoints(maximum_oil_water_capillary_pressure=0.5 * TABLE_MAXIMUM)
        on_drainage = oil_water(table, drainage=own, imbibition=own)[0]
        # The same table with the same end-points is no hysteresis at all.
        np.testing.assert_allclose(on_drainage, oil_water(table)[0], atol=1e-12)
        scanned = oil_water(table, drainage=own, imbibition=lower)[0]
        # Scaled to half its pressure, the one table is the half-pressure imbibition curve.
        expected = oil_water(make_table(kind, half_oil_water()))[0]
        np.testing.assert_allclose(scanned, expected, atol=1e-9)
        assert not np.allclose(scanned, on_drainage)
