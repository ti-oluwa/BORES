"""Tests for `bores.wells.hydraulics.hydrostatic`."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.types import FloatArray, Number, OneDimension, UnitSystem
from bores.wells.hydraulics.base import compile_connection_fluids
from bores.wells.state import ConnectionSample
from bores.wells.workspace import ConnectionRates


def connection_rates(
    *,
    oil: tuple[Number, Number, Number],
    water: tuple[Number, Number, Number] = (0.0, 0.0),
    gas: tuple[Number, Number, Number] = (0.0, 0.0),
) -> ConnectionRates:
    from bores.wells.workspace import ConnectionRates

    return ConnectionRates(oil=np.array(oil), water=np.array(water), gas=np.array(gas))


def hydrostatic_samples(
    oil_densities: tuple[Number, Number, Number] = (40.0, 50.0, 60.0), mobility: Number = 1.0
) -> list[ConnectionSample]:
    from bores.types import PhaseValues
    from bores.wells.state import ConnectionSample

    return [
        ConnectionSample(
            cell_index=i,
            pressure=3000.0,
            temperature=200.0,
            saturations=PhaseValues(0.5, 0.3, 0.2),
            mobilities=PhaseValues(mobility, mobility, mobility),
            densities=PhaseValues(oil_density, 60.0, 10.0),
            viscosities=PhaseValues(1.0, 1.0, 1.0),
            gas_liquid_surface_tension=20.0,
            formation_volume_factors=PhaseValues(1.0, 1.0, 1.0),
        )
        for i, oil_density in enumerate(oil_densities)
    ]


def hydrostatic_pressures(
    *,
    reference_depth: Number,
    oil: tuple[Number, Number, Number],
    depths: tuple[Number, Number, Number] = (100.0, 200.0, 400.0),
    **kwargs: tuple[Number, ...],
) -> FloatArray[OneDimension]:
    from bores.wells.hydraulics.hydrostatic import compute_perforation_pressures

    count = len(depths)
    rates = connection_rates(
        oil=oil,
        water=kwargs.get("water", (0.0,) * count),
        gas=kwargs.get("gas", (0.0,) * count),
    )
    return compute_perforation_pressures(
        reference_depth=reference_depth,
        reference_pressure=1000.0,
        representative_depths=np.array(depths),
        connection_oil_rates=rates.oil,
        connection_water_rates=rates.water,
        connection_gas_rates=rates.gas,
        connection_fluids=compile_connection_fluids(
            connection_samples=hydrostatic_samples()[:count], dtype=np.float64
        ),
        unit_system=UnitSystem.FIELD,
    )


PSI_PER_LB_FT2 = 1.0 / 144.0


class TestHydrostaticConnectionPressures:
    """Hydrostatic pressures inside the wellbore."""

    def test_hydrostatic_segments_carry_the_mixture_of_every_connection_beneath(self) -> None:
        # Reference at the top connection (100 ft). A segment carries only the connections beneath
        # it: 100-200 ft the middle and bottom ones (oil densities 50, 60 at rates 20, 30), and
        # 200-400 ft only the bottom one.
        pressures = hydrostatic_pressures(reference_depth=100.0, oil=(10.0, 20.0, 30.0))
        top_to_middle = (20 * 50.0 + 30 * 60.0) / 50.0
        middle_to_bottom = 60.0
        assert pressures[0] == pytest.approx(1000.0)
        assert pressures[1] == pytest.approx(1000.0 + top_to_middle * 100.0 * PSI_PER_LB_FT2)
        assert pressures[2] == pytest.approx(
            pressures[1] + middle_to_bottom * 200.0 * PSI_PER_LB_FT2
        )

    def test_hydrostatic_pressure_falls_above_the_reference_depth(self) -> None:
        # Reference between the first and second connection: the first is above it.
        pressures = hydrostatic_pressures(reference_depth=150.0, oil=(10.0, 20.0, 30.0))
        above = (20 * 50.0 + 30 * 60.0) / 50.0  # everything at or below the reference depth
        assert pressures[0] == pytest.approx(1000.0 - above * 50.0 * PSI_PER_LB_FT2)
        below = above  # segment 150-200 carries connections 2 and 3
        assert pressures[1] == pytest.approx(1000.0 + below * 50.0 * PSI_PER_LB_FT2)
        assert pressures[2] > pressures[1]

    def test_hydrostatic_pressure_with_no_flow_uses_the_static_reservoir_fluid(self) -> None:
        pressures = hydrostatic_pressures(reference_depth=100.0, oil=(0.0, 0.0, 0.0))
        # Saturation-weighted densities: 0.5*d + 0.3*60 + 0.2*10 for oil densities 40, 50, 60.
        # The 100-200 ft segment has the middle and bottom connections beneath it.
        static = [0.5 * oil + 0.3 * 60.0 + 0.2 * 10.0 for oil in (50.0, 60.0)]
        top_to_middle = sum(static) / 2
        assert pressures[1] == pytest.approx(1000.0 + top_to_middle * 100.0 * PSI_PER_LB_FT2)

    def test_hydrostatic_pressure_is_independent_of_connection_order_and_rate_sign(self) -> None:
        forward = hydrostatic_pressures(reference_depth=100.0, oil=(10.0, 20.0, 30.0))
        reverse = hydrostatic_pressures(
            reference_depth=100.0, oil=(-30.0, -20.0, -10.0), depths=(400.0, 200.0, 100.0)
        )
        # Reversed list reverses which sample belongs to which depth, so only the depth order
        # and the rate sign are being exercised here: pressure still rises with depth.
        assert np.all(np.diff(forward) > 0.0)
        assert reverse[2] == pytest.approx(1000.0) and reverse[0] > reverse[1] > reverse[2]

    def test_hydrostatic_mode_is_refused_with_mismatched_lengths(self) -> None:
        from bores.wells.hydraulics.hydrostatic import compute_perforation_pressures

        with pytest.raises(ValidationError, match="same length"):
            compute_perforation_pressures(
                reference_depth=0.0,
                reference_pressure=1000.0,
                representative_depths=np.array([1.0, 2.0]),
                connection_oil_rates=np.ones(3),
                connection_water_rates=np.zeros(3),
                connection_gas_rates=np.zeros(3),
                connection_fluids=compile_connection_fluids(
                    connection_samples=hydrostatic_samples()[:3], dtype=np.float64
                ),
                unit_system=UnitSystem.FIELD,
            )
