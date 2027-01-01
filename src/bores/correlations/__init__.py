"""
Empirical correlations for the properties of oil, gas and water.

When you don't have a lab report, a correlation estimates the property from what you do have, such
as API gravity, gas gravity and temperature. You can use these to fill PVT tables, to check a
table you were given, or on their own. Units are field units (psia, °F, scf/STB), and most work on
single numbers and arrays alike.

```python
import numpy as np

from bores.correlations import (
    compute_gas_compressibility_factor,
    compute_oil_bubble_point_pressure,
)

bubble_point = compute_oil_bubble_point_pressure(
    gas_gravity=0.8, oil_api_gravity=35.0, temperature=180.0, gas_to_oil_ratio=600.0
)
z = compute_gas_compressibility_factor(
    pressure=np.array([1000.0, 3000.0]), temperature=180.0, gas_gravity=0.7
)
print(bubble_point, z)
```

What's here, by fluid (`oil`, `gas`, `water`, and `core` for what they share): bubble point,
solution gas-oil ratio, formation volume factors, viscosities, densities, compressibilities, the
gas compressibility factor and the gas dissolved in water. Fluids without a correlation go through
CoolProp.

References:
    Standing, M. B. (1947). A pressure-volume-temperature correlation for mixtures of California
        oils and gases. Drilling and Production Practice, API, 275-287.
    Vazquez, M. and Beggs, H. D. (1980). Correlations for fluid physical property prediction.
        Journal of Petroleum Technology 32(6), 968-970.
    Dranchuk, P. M. and Abou-Kassem, J. H. (1975). Calculation of Z factors for natural gases using
        equations of state. Journal of Canadian Petroleum Technology 14(3), 34-36.

Each module lists the sources of its own correlations.
"""

from bores.correlations.core import (
    GAS_ALIASES,
    HENRY_CONSTANTS,
    HENRY_REFERENCE_TEMPERATURE,
    SETSCHENOW_CONSTANTS,
    PropsSI,
    clip_pressure,
    clip_temperature,
    compute_fluid_compressibility,
    compute_fluid_compressibility_factor,
    compute_fluid_density,
    compute_fluid_in_place,
    compute_fluid_viscosity,
    compute_total_fluid_compressibility,
    evaluate_coolprop,
    fahrenheit_to_celsius,
    fahrenheit_to_kelvin,
    fahrenheit_to_rankine,
    get_gas_symbol,
    is_CoolProp_fluid,
    kelvin_to_fahrenheit,
    validate_input_pressure,
    validate_input_temperature,
)
from bores.correlations.gas import (
    compute_co2_fugacity_coefficient,
    compute_gas_compressibility,
    compute_gas_compressibility_factor,
    compute_gas_compressibility_factor_dranchuk_abou_kassem,
    compute_gas_compressibility_factor_hall_yarborough,
    compute_gas_compressibility_factor_papay,
    compute_gas_density,
    compute_gas_formation_volume_factor,
    compute_gas_gravity,
    compute_gas_gravity_from_density,
    compute_gas_molecular_weight,
    compute_gas_pseudocritical_pressure,
    compute_gas_pseudocritical_properties,
    compute_gas_pseudocritical_temperature,
    compute_gas_viscosity,
)
from bores.correlations.oil import (
    compute_base_compressibility,
    compute_dead_oil_viscosity_modified_beggs,
    compute_effective_todd_longstaff_omega,
    compute_gas_to_oil_ratio,
    compute_gas_to_oil_ratio_standing,
    compute_live_oil_density,
    compute_miscibility_transition_factor,
    compute_oil_api_gravity,
    compute_oil_bubble_point_pressure,
    compute_oil_compressibility,
    compute_oil_compressibility_liberation_correction_term,
    compute_oil_formation_volume_factor,
    compute_oil_formation_volume_factor_standing,
    compute_oil_formation_volume_factor_vazquez_and_beggs,
    compute_oil_specific_gravity,
    compute_oil_specific_gravity_from_api_gravity,
    compute_oil_viscosity,
    compute_todd_longstaff_effective_oil_density,
    compute_todd_longstaff_effective_oil_viscosity,
    compute_todd_longstaff_effective_solvent_density,
    compute_todd_longstaff_effective_solvent_viscosity,
    compute_todd_longstaff_mixture_viscosity,
    correct_oil_fvf_for_pressure,
    estimate_bubble_point_pressure_standing,
    estimate_solution_gor,
    get_vazquez_beggs_oil_bubble_point_pressure_coefficients,
    get_vazquez_beggs_oil_fvf_coefficients,
)
from bores.correlations.water import (
    compute_co2_water_content_spycher_pruess,
    compute_gas_free_water_formation_volume_factor,
    compute_gas_solubility_in_water,
    compute_gas_solubility_in_water_duan_sun_co2,
    compute_gas_solubility_in_water_henry_law,
    compute_gas_solubility_in_water_mccain_methane,
    compute_gas_solubility_in_water_pressure_derivative,
    compute_salinity_from_molality,
    compute_salt_molality,
    compute_water_bubble_point_pressure,
    compute_water_compressibility,
    compute_water_density,
    compute_water_density_batzle,
    compute_water_density_mccain,
    compute_water_formation_volume_factor,
    compute_water_mass_per_stock_tank_barrel,
    compute_water_standard_density,
    compute_water_vapor_pressure,
    compute_water_viscosity,
    compute_water_viscosity_batzle,
)

__all__ = [
    "GAS_ALIASES",
    "HENRY_CONSTANTS",
    "HENRY_REFERENCE_TEMPERATURE",
    "SETSCHENOW_CONSTANTS",
    "PropsSI",
    "clip_pressure",
    "clip_temperature",
    "compute_base_compressibility",
    "compute_co2_fugacity_coefficient",
    "compute_co2_water_content_spycher_pruess",
    "compute_dead_oil_viscosity_modified_beggs",
    "compute_effective_todd_longstaff_omega",
    "compute_fluid_compressibility",
    "compute_fluid_compressibility_factor",
    "compute_fluid_density",
    "compute_fluid_in_place",
    "compute_fluid_viscosity",
    "compute_gas_compressibility",
    "compute_gas_compressibility_factor",
    "compute_gas_compressibility_factor_dranchuk_abou_kassem",
    "compute_gas_compressibility_factor_hall_yarborough",
    "compute_gas_compressibility_factor_papay",
    "compute_gas_density",
    "compute_gas_formation_volume_factor",
    "compute_gas_free_water_formation_volume_factor",
    "compute_gas_gravity",
    "compute_gas_gravity_from_density",
    "compute_gas_molecular_weight",
    "compute_gas_pseudocritical_pressure",
    "compute_gas_pseudocritical_properties",
    "compute_gas_pseudocritical_temperature",
    "compute_gas_solubility_in_water",
    "compute_gas_solubility_in_water_duan_sun_co2",
    "compute_gas_solubility_in_water_henry_law",
    "compute_gas_solubility_in_water_mccain_methane",
    "compute_gas_solubility_in_water_pressure_derivative",
    "compute_gas_to_oil_ratio",
    "compute_gas_to_oil_ratio_standing",
    "compute_gas_viscosity",
    "compute_live_oil_density",
    "compute_miscibility_transition_factor",
    "compute_oil_api_gravity",
    "compute_oil_bubble_point_pressure",
    "compute_oil_compressibility",
    "compute_oil_compressibility_liberation_correction_term",
    "compute_oil_formation_volume_factor",
    "compute_oil_formation_volume_factor_standing",
    "compute_oil_formation_volume_factor_vazquez_and_beggs",
    "compute_oil_specific_gravity",
    "compute_oil_specific_gravity_from_api_gravity",
    "compute_oil_viscosity",
    "compute_salinity_from_molality",
    "compute_salt_molality",
    "compute_todd_longstaff_effective_oil_density",
    "compute_todd_longstaff_effective_oil_viscosity",
    "compute_todd_longstaff_effective_solvent_density",
    "compute_todd_longstaff_effective_solvent_viscosity",
    "compute_todd_longstaff_mixture_viscosity",
    "compute_total_fluid_compressibility",
    "compute_water_bubble_point_pressure",
    "compute_water_compressibility",
    "compute_water_density",
    "compute_water_density_batzle",
    "compute_water_density_mccain",
    "compute_water_formation_volume_factor",
    "compute_water_mass_per_stock_tank_barrel",
    "compute_water_standard_density",
    "compute_water_vapor_pressure",
    "compute_water_viscosity",
    "compute_water_viscosity_batzle",
    "correct_oil_fvf_for_pressure",
    "estimate_bubble_point_pressure_standing",
    "estimate_solution_gor",
    "evaluate_coolprop",
    "fahrenheit_to_celsius",
    "fahrenheit_to_kelvin",
    "fahrenheit_to_rankine",
    "get_gas_symbol",
    "get_vazquez_beggs_oil_bubble_point_pressure_coefficients",
    "get_vazquez_beggs_oil_fvf_coefficients",
    "is_CoolProp_fluid",
    "kelvin_to_fahrenheit",
    "validate_input_pressure",
    "validate_input_temperature",
]
