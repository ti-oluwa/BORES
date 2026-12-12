"""Tests that parameters whose default lives in `bores.constants` resolve it at call time."""

import importlib
import inspect

import numpy as np
import pytest

from bores.constants import Constants, ConstantsContext, c

MOVED_DEFAULTS = [
    (
        "bores.wells.factories",
        "make_perforation",
        "wellbore_radius",
        "DEFAULT_WELLBORE_RADIUS",
        0.25,
    ),
    ("bores.wells.factories", "make_producer", "wellbore_radius", "DEFAULT_WELLBORE_RADIUS", 0.25),
    ("bores.wells.factories", "make_injector", "wellbore_radius", "DEFAULT_WELLBORE_RADIUS", 0.25),
    (
        "bores.blackoil.pvt.factories",
        "build_pvt_dataset",
        "oil_specific_gravity",
        "DEFAULT_OIL_SPECIFIC_GRAVITY",
        0.85,
    ),
    (
        "bores.correlations.core",
        "compute_fluid_in_place",
        "acre_ft_to_bbl",
        "ACRE_FOOT_TO_BARRELS",
        7758,
    ),
    (
        "bores.correlations.core",
        "compute_fluid_in_place",
        "acre_ft_to_ft3",
        "ACRE_FOOT_TO_CUBIC_FEET",
        43560,
    ),
    (
        "bores.grids.containment",
        "cell_contains_point",
        "tolerance",
        "CELL_CONTAINMENT_TOLERANCE",
        1e-6,
    ),
    (
        "bores.grids.containment",
        "get_first_cell_containing_point",
        "tolerance",
        "CELL_CONTAINMENT_TOLERANCE",
        1e-6,
    ),
    (
        "bores.wells.indices.perforations",
        "check_cell_contains_point",
        "tolerance",
        "CELL_CONTAINMENT_TOLERANCE",
        1e-6,
    ),
    (
        "bores.grids.factories.corner_point",
        "make_corner_point_grid",
        "vertex_tolerance",
        "CORNER_POINT_VERTEX_TOLERANCE",
        1e-8,
    ),
    (
        "bores.wells.indices.wells",
        "is_locally_cartesian",
        "tolerance",
        "LOCALLY_CARTESIAN_TOLERANCE",
        0.05,
    ),
    (
        "bores.simulation.linear_solvers",
        "scale_linear_system",
        "epsilon",
        "LINEAR_SYSTEM_SCALING_EPSILON",
        1e-12,
    ),
    (
        "bores.blackoil.pvt.regions",
        "build_co2_temperature_axis",
        "step_fraction",
        "CO2_TEMPERATURE_STEP_FRACTION",
        0.12,
    ),
    (
        "bores.blackoil.pvt.regions",
        "build_co2_temperature_axis",
        "minimum_step",
        "CO2_TEMPERATURE_MINIMUM_STEP",
        0.18,
    ),
    (
        "bores.blackoil.pvt.co2_storage",
        "build_co2_salinity_axis",
        "spacing",
        "CO2_SALINITY_SPACING",
        10000.0,
    ),
    (
        "bores.blackoil.pvt.live_oil",
        "build_live_oil_branch_tables",
        "floor_fraction",
        "LIVE_OIL_FLOOR_FRACTION",
        0.05,
    ),
    (
        "bores.blackoil.satfunc.relperm.hysteresis.land",
        "compute_land_residual_saturation",
        "saturation_epsilon",
        "LAND_EPSILON",
        1e-12,
    ),
    (
        "bores.blackoil.satfunc.relperm.hysteresis.land",
        "compute_land_trapping_coefficient",
        "saturation_epsilon",
        "LAND_EPSILON",
        1e-12,
    ),
    (
        "bores.blackoil.satfunc.utils",
        "compute_killough_scanning_curve",
        "numerical_epsilon",
        "KILLOUGH_SCANNING_EPSILON",
        1e-12,
    ),
    (
        "bores.blackoil.satfunc.utils",
        "compute_killough_scanning_curve_derivative",
        "numerical_epsilon",
        "KILLOUGH_SCANNING_EPSILON",
        1e-12,
    ),
    (
        "bores.blackoil.satfunc.utils",
        "build_saturation_reference_field",
        "minimum_grid_span",
        "MINIMUM_SATURATION_SPAN",
        1e-6,
    ),
    (
        "bores.blackoil.satfunc.utils",
        "build_pchip_interpolant",
        "minimum_scale_span",
        "MINIMUM_SATURATION_SPAN",
        1e-6,
    ),
    (
        "bores.blackoil.pseudo_pressure",
        "compute_gas_pseudo_pressure",
        "reference_pressure",
        "MINIMUM_VALID_PRESSURE",
        14.5,
    ),
]


@pytest.mark.parametrize(("module", "function", "parameter", "constant", "value"), MOVED_DEFAULTS)
def test_default_is_unset_and_the_constant_keeps_the_old_value(
    module, function, parameter, constant, value
):
    signature = inspect.signature(getattr(importlib.import_module(module), function))
    assert signature.parameters[parameter].default is None
    assert getattr(c, constant) == pytest.approx(value)


def test_acre_foot_conversions_follow_the_constants():
    from bores.correlations.core import compute_fluid_in_place

    kwargs = dict(
        area=10.0, thickness=20.0, porosity=0.2, phase_saturation=0.7, formation_volume_factor=1.2
    )
    assert compute_fluid_in_place(**kwargs) == pytest.approx(
        10.0 * 20.0 * 0.2 * 0.7 * 7758.0 / 1.2
    )
    with ConstantsContext(Constants({"ACRE_FOOT_TO_BARRELS": 8000.0})):
        assert compute_fluid_in_place(**kwargs) == pytest.approx(
            10.0 * 20.0 * 0.2 * 0.7 * 8000.0 / 1.2
        )


def brooks_corey_capillary_arguments():
    from bores.types import Wettability

    sw = np.array([0.2, 0.2 + 1e-9, 0.3, 0.6])

    def full(value):
        return np.full_like(sw, value)

    return dict(
        water_saturation=sw,
        oil_saturation=1.0 - sw,
        gas_saturation=np.zeros_like(sw),
        irreducible_water_saturation=full(0.2),
        residual_oil_saturation_water=full(0.2),
        residual_oil_saturation_gas=full(0.1),
        residual_gas_saturation=full(0.05),
        wettability=Wettability.WATER_WET,
        oil_water_entry_pressure_water_wet=2.0,
        oil_water_entry_pressure_oil_wet=1.0,
        oil_water_pore_size_distribution_index_water_wet=2.0,
        oil_water_pore_size_distribution_index_oil_wet=2.0,
        gas_oil_entry_pressure=1.0,
        gas_oil_pore_size_distribution_index=2.0,
    )


def test_capillary_pressure_epsilons_come_from_the_constants():
    from bores.blackoil.satfunc.capillary_pressure.models.brooks_corey import (
        compute_brooks_corey_capillary_pressures,
    )

    arguments = brooks_corey_capillary_arguments()
    by_default = compute_brooks_corey_capillary_pressures(**arguments)[0]
    explicit = compute_brooks_corey_capillary_pressures(
        **arguments,
        saturation_epsilon=c.SATURATION_EPSILON,
        minimum_mobile_pore_space=c.MINIMUM_MOBILE_PORE_SPACE,
    )[0]
    np.testing.assert_array_equal(by_default, explicit)
    # At the irreducible saturation the pressure is capped by the epsilon, 2 / sqrt(epsilon) here.
    assert by_default[0] == pytest.approx(2.0 / np.sqrt(c.SATURATION_EPSILON), rel=1e-5)

    with ConstantsContext(Constants({"SATURATION_EPSILON": 1e-4})):
        looser = compute_brooks_corey_capillary_pressures(**arguments)[0]
    assert looser[0] == pytest.approx(2.0 / np.sqrt(1e-4), rel=1e-5)
    assert looser[2] == pytest.approx(by_default[2])


@pytest.mark.parametrize(
    "function",
    ["get_mixing_rule_partial_derivatives", "compute_central_difference_partial_derivatives"],
)
def test_mixing_rule_step_defaults_to_the_finite_difference_constant(function):
    from bores.blackoil.satfunc.relperm import mixing_rules

    parameter = inspect.signature(getattr(mixing_rules, function)).parameters["epsilon"]
    assert parameter.default is None


def test_land_trapping_coefficient_guard_follows_the_constant():
    from bores.blackoil.satfunc.relperm.hysteresis.land import compute_land_trapping_coefficient

    assert compute_land_trapping_coefficient(
        maximum_residual_saturation=0.0, maximum_non_wetting_saturation=0.5
    ) == pytest.approx(1.0 / 1e-12 - 2.0)
    with ConstantsContext(Constants({"LAND_EPSILON": 1e-3})):
        guarded = compute_land_trapping_coefficient(
            maximum_residual_saturation=0.0, maximum_non_wetting_saturation=0.5
        )
    assert guarded == pytest.approx(1.0 / 1e-3 - 2.0)
