"""
Unit systems and the conversion between them.

The conversion factors come from `bores.constants`, which derives them from exact definitions and
cites its sources.
"""

import contextvars
import typing
import warnings
from datetime import datetime, timedelta
from uuid import uuid4

import numpy as np

from bores.constants import Constants, c
from bores.errors import ValidationError
from bores.types import Number, UnitConversionFactors, UnitConversionTable, UnitSystem

__all__ = [
    "UNIT_SYSTEM",
    "UnitSystemContext",
    "build_unit_conversion_table",
    "get_minimum_valid_pressure",
    "get_unit_system",
    "resolve_unit_conversion_table",
    "set_unit_system",
    "u",
]


DEFAULT_CONTEXT_ID = uuid4().hex
_unit_system_context: contextvars.ContextVar[tuple[UnitSystem, str]] = contextvars.ContextVar(
    "unit_system_context", default=(UnitSystem.FIELD, DEFAULT_CONTEXT_ID)
)


class UnitSystemContext:
    """
    Context manager for temporary process-local unit-system overrides.

    The previous unit system is restored when the context exits, including
    when the context body raises an exception. Contexts can be nested.

    Example:

    ```python
    from bores.types import UnitSystem
    from bores.units import UnitSystemContext, get_unit_system

    with UnitSystemContext(UnitSystem.SI):
        assert get_unit_system() is UnitSystem.SI

    assert get_unit_system() is UnitSystem.FIELD
    ```
    """

    __slots__ = ("_entry_depth", "_id", "_token", "_unit_system")

    def __init__(self, unit_system: UnitSystem | str) -> None:
        """
        Initializes a temporary unit-system override.

        :param unit_system: Unit system to use within the context.
        """
        self._unit_system = UnitSystem(unit_system)
        self._entry_depth = 0
        self._id = uuid4().hex
        self._token: contextvars.Token[tuple[UnitSystem, str]] | None = None

    @property
    def id(self) -> str:
        """Returns the context ID."""
        return self._id

    @property
    def unit_system(self) -> UnitSystem:
        """Returns the unit system configured for this context."""
        return self._unit_system

    def __enter__(self) -> UnitSystem:
        """Enters the context and activate its unit system."""
        context_id = _unit_system_context.get()[1]
        if context_id == self._id:
            warnings.warn(
                f"Unit system context {context_id!r} is already active; re-entering it is unnecessary.",
                UserWarning,
                stacklevel=2,
            )
            self._entry_depth += 1
            return self._unit_system

        if self._entry_depth:
            raise RuntimeError(
                f"Unit system context {context_id!r} is already active in another context."
            )

        self._token = _unit_system_context.set((self._unit_system, self._id))
        self._entry_depth = 1
        return self._unit_system

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> None:
        """Exits the context and restore the previous unit system."""
        if self._entry_depth == 0 or _unit_system_context.get()[1] != self._id:
            return

        self._entry_depth -= 1
        if self._entry_depth == 0 and self._token is not None:
            _unit_system_context.reset(self._token)
            self._token = None


@typing.final
class __UnitSystemProxy:
    """Proxy exposing the unit system active in the current context."""

    @property
    def value(self) -> UnitSystem:
        """
        Gets the current context's `UnitSystem` instance.

        :return: Current `UnitSystem` instance
        """
        return get_unit_system()

    @property
    def context_id(self) -> str:
        """
        Gets the current context's ID.

        :return: `UnitSystemContext` ID.
        """
        return _unit_system_context.get()[1]

    def in_default_context(self) -> bool:
        """Returns `True` if we are the default (process local) `UnitSystem` context"""
        return self.context_id == DEFAULT_CONTEXT_ID

    def __str__(self) -> str:
        return self.value.value

    def __repr__(self) -> str:
        return repr(self.value)

    def __eq__(self, other: object) -> bool:
        return self.value == other

    def __hash__(self) -> int:
        return hash(self.value)

    def __getattr__(self, name: str) -> typing.Any:
        return getattr(self.value, name)

    def __dir__(self):
        default = super().__dir__()
        return sorted({*default, *self.value.__dir__()})


UNIT_SYSTEM = u = __UnitSystemProxy()
"""Global proxy to access the active unit system."""


def get_unit_system() -> UnitSystem:
    """Returns the unit system active in the current context."""
    return _unit_system_context.get()[0]


def set_unit_system(unit_system: UnitSystem | str, /) -> None:
    """
    Sets the process-local default unit system.

    This function must only be called outside a `UnitSystemContext`. Use the
    context manager for temporary unit-system overrides.

    :raises ValidationError: If called inside a `UnitSystemContext`.
    """
    if u.context_id != DEFAULT_CONTEXT_ID:
        raise ValidationError(
            "Cannot set unit system. Are you in a `UnitSystemContext`? "
            "Only call in default context"
        )
    _unit_system_context.set((UnitSystem(unit_system), DEFAULT_CONTEXT_ID))


def build_unit_conversion_table(constants: Constants | None = None) -> UnitConversionTable:
    """
    Builds a complete unit conversion table from the provided or default
    constants registry.

    All numeric values are read from `constants` (or the global `c`
    proxy) so they stay in sync with any application-level overrides made
    via `ConstantsContext`.

    Each entry converts every dimensional quantity from the source
    `UnitSystem` to the target `UnitSystem`. The twelve source -> target
    pairs cover all ordered combinations of FIELD, METRIC, LAB, and SI
    (same-system pairs are handled by `IDENTITY_FACTORS` in
    `get_conversion_factors`).

    Intermediate factors are derived algebraically from the primitives
    stored in the constants registry so no magic numbers are hard-coded
    here.
    """
    constants_ = constants if constants is not None else c

    # Primitive conversion factors from the constants registry
    psi_to_pa: Number = constants_.PSI_TO_PASCAL  # 6894.757 Pa/psi
    psi_to_bar: Number = constants_.PSI_TO_BAR  # 0.0689476 bar/psi
    atm_to_pa: Number = constants_.ATM_TO_PASCAL  # 101 325.0 Pa/atm
    ft_to_m: Number = constants_.FEET_TO_METERS  # 0.3048 m/ft
    m_to_ft: Number = constants_.METERS_TO_FEET  # 3.28084 ft/m
    lbm_ft3_to_kg_m3: Number = constants_.POUNDS_PER_CUBIC_FEET_TO_KILOGRAM_PER_CUBIC_METER
    lbm_ft3_to_g_cm3: Number = constants_.POUNDS_PER_CUBIC_FEET_TO_GRAMS_PER_CUBIC_METER
    cp_to_pas: Number = constants_.CENTIPOISE_TO_PASCAL_SECONDS  # 0.001
    md_to_m2: Number = constants_.MILLIDARCY_TO_SQUARE_METER  # 9.869233e-16
    scf_stb_to_sm3_sm3: Number = constants_.SCF_PER_STB_TO_CUBIC_METER_PER_CUBIC_METER
    stb_to_m3: Number = constants_.STB_TO_CUBIC_METER  # 0.158987
    scf_to_m3: Number = constants_.SCF_TO_SCM  # 0.0283168
    seconds_per_day: Number = constants_.SECONDS_PER_DAY  # 86400.0
    hours_per_day: Number = constants_.HOURS_PER_DAY  # 24.0

    # Derived intermediates (no magic numbers beyond what is above)
    cm_to_m: Number = 0.01
    m_to_cm: Number = 100.0
    ft_to_cm: Number = ft_to_m * m_to_cm
    cm_to_ft: Number = cm_to_m * m_to_ft
    kg_m3_to_g_cm3: Number = 1000.0 * cm_to_m**3  # kg/m3 -> g/cm3 (1e-3)

    bar_to_pascal: Number = psi_to_pa / psi_to_bar  # 100 000 Pa/bar
    psi_to_atm: Number = psi_to_pa / atm_to_pa
    bar_to_atm: Number = bar_to_pascal / atm_to_pa

    # Volume (reservoir)
    ft3_to_m3: Number = ft_to_m**3
    m3_to_ft3: Number = m_to_ft**3
    ft3_to_cm3: Number = ft_to_cm**3
    cm3_to_ft3: Number = cm_to_ft**3
    m3_to_cm3: Number = m_to_cm**3
    cm3_to_m3: Number = cm_to_m**3

    # Time
    seconds_per_hour: Number = seconds_per_day / hours_per_day  # 3600.0
    days_per_second: Number = 1.0 / seconds_per_day

    # Surface volumes
    # STB -> m³: stb_to_m3
    # STB -> cm³:
    stb_to_cm3: Number = stb_to_m3 * m3_to_cm3
    # SCF -> m³: scf_to_m3
    # SCF -> cm³:
    scf_to_cm3: Number = scf_to_m3 * m3_to_cm3
    # Sm³ -> scc:
    sm3_to_scc: Number = m3_to_cm3
    # scc -> Sm³:
    scc_to_sm3: Number = cm3_to_m3

    # GOR: SCF/STB -> Sm³/Sm³
    # = (scf_to_m3) / (stb_to_m3)  -- same as scf_stb_to_sm3_sm3
    gor_field_to_metric: Number = scf_stb_to_sm3_sm3
    # GOR: Sm³/Sm³ -> SCF/STB
    gor_metric_to_field: Number = 1.0 / scf_stb_to_sm3_sm3
    # GOR: SCF/STB -> scc/scc  (scf->scc / stb->scc)
    gor_field_to_lab: Number = scf_to_cm3 / stb_to_cm3
    # GOR: scc/scc -> SCF/STB
    gor_lab_to_field: Number = 1.0 / gor_field_to_lab
    # GOR: Sm³/Sm³ -> scc/scc  (both dimensionless, same ratio - 1.0)
    # Sm³/Sm³ and scc/scc are both volume/volume in their respective systems;
    # the numerical value of the ratio is unchanged.
    gor_metric_to_lab: Number = 1.0
    gor_lab_to_metric: Number = 1.0

    # OGR (Rv): STB/SCF -> Sm³/Sm³
    ogr_field_to_metric: Number = stb_to_m3 / scf_to_m3
    ogr_metric_to_field: Number = 1.0 / ogr_field_to_metric
    ogr_field_to_lab: Number = stb_to_cm3 / scf_to_cm3
    ogr_lab_to_field: Number = 1.0 / ogr_field_to_lab
    ogr_metric_to_lab: Number = 1.0
    ogr_lab_to_metric: Number = 1.0

    # FVF
    # liquid FVF: rb/STB -> rm³/Sm³
    # rb = reservoir barrel = ft³/5.614583 ... but FVF is dimensionless ratio
    # rb/STB and rm³/Sm³ are both (reservoir vol)/(surface vol); what changes
    # is the unit of each. rb/STB = 5.614583 ft³ / (5.614583 ft³) = 1 numerically
    # if reservoir and surface are same fluid. The actual conversion factor
    # between rb/STB and rm³/Sm³ is:
    #   (rb -> rm³) / (STB -> Sm³) = (stb_to_m3) / (stb_to_m3) = 1.0
    # Similarly rcf/SCF -> rm³/Sm³ = (ft3_to_m3) / (scf_to_m3)
    liquid_fvf_field_to_metric: Number = 1.0  # rb/STB -> rm³/Sm³
    liquid_fvf_field_to_lab: Number = 1.0  # rb/STB -> rcc/scc
    liquid_fvf_field_to_si: Number = 1.0  # rb/STB -> rm³/Sm³
    gas_fvf_field_to_metric: Number = ft3_to_m3 / scf_to_m3  # rcf/SCF -> rm³/Sm³
    gas_fvf_field_to_lab: Number = ft3_to_cm3 / scf_to_cm3  # rcf/SCF -> rcc/scc
    gas_fvf_metric_to_field: Number = 1.0 / gas_fvf_field_to_metric
    gas_fvf_lab_to_field: Number = 1.0 / gas_fvf_field_to_lab

    # Surface liquid rates: STB/day -> Sm³/day, scc/hr, Sm³/s
    liquid_rate_field_to_metric: Number = stb_to_m3  # STB/day -> Sm³/day
    liquid_rate_field_to_lab: Number = stb_to_cm3 / hours_per_day  # STB/day -> scc/hr
    liquid_rate_field_to_si: Number = stb_to_m3 / seconds_per_day  # STB/day -> Sm³/s
    liquid_rate_metric_to_field: Number = 1.0 / liquid_rate_field_to_metric
    liquid_rate_metric_to_lab: Number = m3_to_cm3 / hours_per_day  # Sm³/day -> scc/hr
    liquid_rate_metric_to_si: Number = days_per_second  # Sm³/day -> Sm³/s
    liquid_rate_lab_to_field: Number = 1.0 / liquid_rate_field_to_lab
    liquid_rate_lab_to_metric: Number = 1.0 / liquid_rate_metric_to_lab
    liquid_rate_lab_to_si: Number = cm3_to_m3 / seconds_per_hour  # scc/hr -> Sm³/s
    liquid_rate_si_to_field: Number = 1.0 / liquid_rate_field_to_si
    liquid_rate_si_to_metric: Number = 1.0 / liquid_rate_metric_to_si
    liquid_rate_si_to_lab: Number = 1.0 / liquid_rate_lab_to_si

    # Surface gas rates: SCF/day -> Sm³/day, scc/hr, Sm³/s
    gas_rate_field_to_metric: Number = scf_to_m3  # SCF/day -> Sm³/day
    gas_rate_field_to_lab: Number = scf_to_cm3 / hours_per_day  # SCF/day -> scc/hr
    gas_rate_field_to_si: Number = scf_to_m3 / seconds_per_day  # SCF/day -> Sm³/s
    gas_rate_metric_to_field: Number = 1.0 / gas_rate_field_to_metric
    gas_rate_metric_to_lab: Number = m3_to_cm3 / hours_per_day  # Sm³/day -> scc/hr
    gas_rate_metric_to_si: Number = days_per_second  # Sm³/day -> Sm³/s
    gas_rate_lab_to_field: Number = 1.0 / gas_rate_field_to_lab
    gas_rate_lab_to_metric: Number = 1.0 / gas_rate_metric_to_lab
    gas_rate_lab_to_si: Number = cm3_to_m3 / seconds_per_hour  # scc/hr -> Sm³/s
    gas_rate_si_to_field: Number = 1.0 / gas_rate_field_to_si
    gas_rate_si_to_metric: Number = 1.0 / gas_rate_metric_to_si
    gas_rate_si_to_lab: Number = 1.0 / gas_rate_lab_to_si

    # Reservoir rates: ft³/day -> m³/day, cm³/hr, m³/s
    reservoir_rate_field_to_metric: Number = ft3_to_m3  # ft³/day -> m³/day
    reservoir_rate_field_to_lab: Number = ft3_to_cm3 / hours_per_day  # ft³/day -> cm³/hr
    reservoir_rate_field_to_si: Number = ft3_to_m3 / seconds_per_day  # ft³/day -> m³/s
    reservoir_rate_metric_to_field: Number = 1.0 / reservoir_rate_field_to_metric
    reservoir_rate_metric_to_lab: Number = m3_to_cm3 / hours_per_day  # m³/day -> cm³/hr
    reservoir_rate_metric_to_si: Number = days_per_second  # m³/day -> m³/s
    reservoir_rate_lab_to_field: Number = 1.0 / reservoir_rate_field_to_lab
    reservoir_rate_lab_to_metric: Number = 1.0 / reservoir_rate_metric_to_lab
    reservoir_rate_lab_to_si: Number = cm3_to_m3 / seconds_per_hour  # cm³/hr -> m³/s
    reservoir_rate_si_to_field: Number = 1.0 / reservoir_rate_field_to_si
    reservoir_rate_si_to_metric: Number = 1.0 / reservoir_rate_metric_to_si
    reservoir_rate_si_to_lab: Number = 1.0 / reservoir_rate_lab_to_si

    # Mass
    mass_field_to_metric: Number = lbm_ft3_to_kg_m3 * ft3_to_m3  # lbm -> kg
    mass_field_to_lab: Number = lbm_ft3_to_g_cm3 * ft3_to_cm3  # lbm -> g
    mass_metric_to_field: Number = 1.0 / mass_field_to_metric
    mass_metric_to_lab: Number = 1.0 / kg_m3_to_g_cm3  # kg -> g (1000)
    mass_lab_to_field: Number = 1.0 / mass_field_to_lab
    mass_lab_to_metric: Number = kg_m3_to_g_cm3  # g -> kg

    def inverse(x: Number) -> Number:
        return 1.0 / x

    table: UnitConversionTable = {
        ##############
        # FIELD -> *
        ##############
        (UnitSystem.FIELD, UnitSystem.METRIC): UnitConversionFactors(
            pressure=psi_to_bar,
            length=ft_to_m,
            area=ft_to_m**2,
            volume=ft3_to_m3,
            time=1.0,  # day -> day
            mass=mass_field_to_metric,
            temperature=5.0 / 9.0,
            temperature_offset=(-32.0) * (5.0 / 9.0),  # °F -> °C
            density=lbm_ft3_to_kg_m3,
            viscosity=1.0,  # cP -> cP
            permeability=1.0,  # mD -> mD
            compressibility=inverse(psi_to_bar),
            liquid_surface_volume=stb_to_m3,
            gas_surface_volume=scf_to_m3,
            liquid_fvf=liquid_fvf_field_to_metric,
            gas_fvf=gas_fvf_field_to_metric,
            gas_oil_ratio=gor_field_to_metric,
            oil_gas_ratio=ogr_field_to_metric,
            liquid_surface_rate=liquid_rate_field_to_metric,
            gas_surface_rate=gas_rate_field_to_metric,
            reservoir_rate=reservoir_rate_field_to_metric,
        ),
        (UnitSystem.FIELD, UnitSystem.SI): UnitConversionFactors(
            pressure=psi_to_pa,
            length=ft_to_m,
            area=ft_to_m**2,
            volume=ft3_to_m3,
            time=seconds_per_day,  # day -> s
            mass=mass_field_to_metric,  # lbm -> kg (SI mass = kg)
            temperature=5.0 / 9.0,
            temperature_offset=(-32.0 * 5.0 / 9.0) + 273.15,  # °F -> K
            density=lbm_ft3_to_kg_m3,
            viscosity=cp_to_pas,
            permeability=md_to_m2,
            compressibility=inverse(psi_to_pa),
            liquid_surface_volume=stb_to_m3,
            gas_surface_volume=scf_to_m3,
            liquid_fvf=liquid_fvf_field_to_si,
            gas_fvf=gas_fvf_field_to_metric,  # rcf/SCF -> rm³/Sm³ same as metric
            gas_oil_ratio=gor_field_to_metric,
            oil_gas_ratio=ogr_field_to_metric,
            liquid_surface_rate=liquid_rate_field_to_si,
            gas_surface_rate=gas_rate_field_to_si,
            reservoir_rate=reservoir_rate_field_to_si,
        ),
        (UnitSystem.FIELD, UnitSystem.LAB): UnitConversionFactors(
            pressure=psi_to_atm,
            length=ft_to_cm,
            area=ft_to_cm**2,
            volume=ft3_to_cm3,
            time=hours_per_day,  # day -> hr
            mass=mass_field_to_lab,
            temperature=5.0 / 9.0,
            temperature_offset=(-32.0) * (5.0 / 9.0),  # °F -> °C
            density=lbm_ft3_to_g_cm3,
            viscosity=1.0,  # cP -> cP
            permeability=1.0,  # mD -> mD
            compressibility=inverse(psi_to_atm),
            liquid_surface_volume=stb_to_cm3,
            gas_surface_volume=scf_to_cm3,
            liquid_fvf=liquid_fvf_field_to_lab,
            gas_fvf=gas_fvf_field_to_lab,
            gas_oil_ratio=gor_field_to_lab,
            oil_gas_ratio=ogr_field_to_lab,
            liquid_surface_rate=liquid_rate_field_to_lab,
            gas_surface_rate=gas_rate_field_to_lab,
            reservoir_rate=reservoir_rate_field_to_lab,
        ),
        ##############
        # METRIC -> *
        ##############
        (UnitSystem.METRIC, UnitSystem.FIELD): UnitConversionFactors(
            pressure=inverse(psi_to_bar),
            length=m_to_ft,
            area=m_to_ft**2,
            volume=m3_to_ft3,
            time=1.0,  # day -> day
            mass=mass_metric_to_field,
            temperature=9.0 / 5.0,
            temperature_offset=32.0,  # °C -> °F
            density=inverse(lbm_ft3_to_kg_m3),
            viscosity=1.0,
            permeability=1.0,
            compressibility=psi_to_bar,
            liquid_surface_volume=inverse(stb_to_m3),
            gas_surface_volume=inverse(scf_to_m3),
            liquid_fvf=inverse(liquid_fvf_field_to_metric),
            gas_fvf=gas_fvf_metric_to_field,
            gas_oil_ratio=gor_metric_to_field,
            oil_gas_ratio=ogr_metric_to_field,
            liquid_surface_rate=liquid_rate_metric_to_field,
            gas_surface_rate=gas_rate_metric_to_field,
            reservoir_rate=reservoir_rate_metric_to_field,
        ),
        (UnitSystem.METRIC, UnitSystem.SI): UnitConversionFactors(
            pressure=bar_to_pascal,
            length=1.0,
            area=1.0,
            volume=1.0,
            time=seconds_per_day,  # day -> s
            mass=1.0,  # kg -> kg
            temperature=1.0,
            temperature_offset=273.15,  # °C -> K
            density=1.0,
            viscosity=cp_to_pas,
            permeability=md_to_m2,
            compressibility=inverse(bar_to_pascal),
            liquid_surface_volume=1.0,  # Sm³ -> Sm³
            gas_surface_volume=1.0,
            liquid_fvf=1.0,
            gas_fvf=1.0,
            gas_oil_ratio=1.0,
            oil_gas_ratio=1.0,
            liquid_surface_rate=liquid_rate_metric_to_si,
            gas_surface_rate=gas_rate_metric_to_si,
            reservoir_rate=reservoir_rate_metric_to_si,
        ),
        (UnitSystem.METRIC, UnitSystem.LAB): UnitConversionFactors(
            pressure=bar_to_atm,
            length=m_to_cm,
            area=m_to_cm**2,
            volume=m3_to_cm3,
            time=hours_per_day,  # day -> hr
            mass=mass_metric_to_lab,
            temperature=1.0,
            temperature_offset=0.0,  # °C -> °C
            density=kg_m3_to_g_cm3,
            viscosity=1.0,
            permeability=1.0,
            compressibility=inverse(bar_to_atm),
            liquid_surface_volume=sm3_to_scc,  # Sm³ -> scc
            gas_surface_volume=sm3_to_scc,
            liquid_fvf=1.0,
            gas_fvf=1.0,
            gas_oil_ratio=gor_metric_to_lab,
            oil_gas_ratio=ogr_metric_to_lab,
            liquid_surface_rate=liquid_rate_metric_to_lab,
            gas_surface_rate=gas_rate_metric_to_lab,
            reservoir_rate=reservoir_rate_metric_to_lab,
        ),
        ##############
        # SI -> *
        ##############
        (UnitSystem.SI, UnitSystem.FIELD): UnitConversionFactors(
            pressure=inverse(psi_to_pa),
            length=m_to_ft,
            area=m_to_ft**2,
            volume=m3_to_ft3,
            time=days_per_second,  # s -> day
            mass=inverse(mass_field_to_metric),
            temperature=9.0 / 5.0,
            temperature_offset=(-273.15 * 9.0 / 5.0) + 32.0,  # K -> °F
            density=inverse(lbm_ft3_to_kg_m3),
            viscosity=inverse(cp_to_pas),
            permeability=inverse(md_to_m2),
            compressibility=psi_to_pa,
            liquid_surface_volume=inverse(stb_to_m3),
            gas_surface_volume=inverse(scf_to_m3),
            liquid_fvf=inverse(liquid_fvf_field_to_si),
            gas_fvf=inverse(gas_fvf_field_to_metric),
            gas_oil_ratio=gor_metric_to_field,
            oil_gas_ratio=ogr_metric_to_field,
            liquid_surface_rate=liquid_rate_si_to_field,
            gas_surface_rate=gas_rate_si_to_field,
            reservoir_rate=reservoir_rate_si_to_field,
        ),
        (UnitSystem.SI, UnitSystem.METRIC): UnitConversionFactors(
            pressure=inverse(bar_to_pascal),
            length=1.0,
            area=1.0,
            volume=1.0,
            time=days_per_second,  # s -> day
            mass=1.0,
            temperature=1.0,
            temperature_offset=-273.15,  # K -> °C
            density=1.0,
            viscosity=inverse(cp_to_pas),
            permeability=inverse(md_to_m2),
            compressibility=bar_to_pascal,
            liquid_surface_volume=1.0,
            gas_surface_volume=1.0,
            liquid_fvf=1.0,
            gas_fvf=1.0,
            gas_oil_ratio=1.0,
            oil_gas_ratio=1.0,
            liquid_surface_rate=liquid_rate_si_to_metric,
            gas_surface_rate=gas_rate_si_to_metric,
            reservoir_rate=reservoir_rate_si_to_metric,
        ),
        (UnitSystem.SI, UnitSystem.LAB): UnitConversionFactors(
            pressure=inverse(atm_to_pa),
            length=m_to_cm,
            area=m_to_cm**2,
            volume=m3_to_cm3,
            time=inverse(seconds_per_hour),  # s -> hr
            mass=mass_metric_to_lab,  # kg -> g
            temperature=1.0,
            temperature_offset=-273.15,  # K -> °C
            density=kg_m3_to_g_cm3,
            viscosity=inverse(cp_to_pas),
            permeability=inverse(md_to_m2),
            compressibility=atm_to_pa,
            liquid_surface_volume=sm3_to_scc,
            gas_surface_volume=sm3_to_scc,
            liquid_fvf=1.0,
            gas_fvf=1.0,
            gas_oil_ratio=gor_metric_to_lab,
            oil_gas_ratio=ogr_metric_to_lab,
            liquid_surface_rate=liquid_rate_si_to_lab,
            gas_surface_rate=gas_rate_si_to_lab,
            reservoir_rate=reservoir_rate_si_to_lab,
        ),
        ##############
        # LAB -> *
        ##############
        (UnitSystem.LAB, UnitSystem.FIELD): UnitConversionFactors(
            pressure=inverse(psi_to_atm),
            length=cm_to_ft,
            area=cm_to_ft**2,
            volume=cm3_to_ft3,
            time=inverse(hours_per_day),  # hr -> day
            mass=mass_lab_to_field,
            temperature=9.0 / 5.0,
            temperature_offset=32.0,  # °C -> °F
            density=inverse(lbm_ft3_to_g_cm3),
            viscosity=1.0,
            permeability=1.0,
            compressibility=psi_to_atm,
            liquid_surface_volume=inverse(stb_to_cm3),
            gas_surface_volume=inverse(scf_to_cm3),
            liquid_fvf=inverse(liquid_fvf_field_to_lab),
            gas_fvf=gas_fvf_lab_to_field,
            gas_oil_ratio=gor_lab_to_field,
            oil_gas_ratio=ogr_lab_to_field,
            liquid_surface_rate=liquid_rate_lab_to_field,
            gas_surface_rate=gas_rate_lab_to_field,
            reservoir_rate=reservoir_rate_lab_to_field,
        ),
        (UnitSystem.LAB, UnitSystem.METRIC): UnitConversionFactors(
            pressure=inverse(bar_to_atm),
            length=cm_to_m,
            area=cm_to_m**2,
            volume=cm3_to_m3,
            time=inverse(hours_per_day),  # hr -> day
            mass=mass_lab_to_metric,
            temperature=1.0,
            temperature_offset=0.0,  # °C -> °C
            density=inverse(kg_m3_to_g_cm3),
            viscosity=1.0,
            permeability=1.0,
            compressibility=bar_to_atm,
            liquid_surface_volume=scc_to_sm3,
            gas_surface_volume=scc_to_sm3,
            liquid_fvf=1.0,
            gas_fvf=1.0,
            gas_oil_ratio=gor_lab_to_metric,
            oil_gas_ratio=ogr_lab_to_metric,
            liquid_surface_rate=liquid_rate_lab_to_metric,
            gas_surface_rate=gas_rate_lab_to_metric,
            reservoir_rate=reservoir_rate_lab_to_metric,
        ),
        (UnitSystem.LAB, UnitSystem.SI): UnitConversionFactors(
            pressure=atm_to_pa,
            length=cm_to_m,
            area=cm_to_m**2,
            volume=cm3_to_m3,
            time=seconds_per_hour,  # hr -> s
            mass=mass_lab_to_metric,  # g -> kg
            temperature=1.0,
            temperature_offset=273.15,  # °C -> K
            density=inverse(kg_m3_to_g_cm3),
            viscosity=cp_to_pas,
            permeability=md_to_m2,
            compressibility=inverse(atm_to_pa),
            liquid_surface_volume=scc_to_sm3,
            gas_surface_volume=scc_to_sm3,
            liquid_fvf=1.0,
            gas_fvf=1.0,
            gas_oil_ratio=gor_lab_to_metric,
            oil_gas_ratio=ogr_lab_to_metric,
            liquid_surface_rate=liquid_rate_lab_to_si,
            gas_surface_rate=gas_rate_lab_to_si,
            reservoir_rate=reservoir_rate_lab_to_si,
        ),
    }
    return table


IDENTITY_FACTORS = UnitConversionFactors(
    pressure=1.0,
    length=1.0,
    area=1.0,
    volume=1.0,
    time=1.0,
    mass=1.0,
    temperature=1.0,
    temperature_offset=0.0,
    density=1.0,
    viscosity=1.0,
    permeability=1.0,
    compressibility=1.0,
    liquid_surface_volume=1.0,
    gas_surface_volume=1.0,
    liquid_fvf=1.0,
    gas_fvf=1.0,
    gas_oil_ratio=1.0,
    oil_gas_ratio=1.0,
    liquid_surface_rate=1.0,
    gas_surface_rate=1.0,
    reservoir_rate=1.0,
)
"""Identity unit conversion factors. Has all multiplicative factors as 1.0, and offset 0.0."""

UNIT_CONVERSION_TABLE = build_unit_conversion_table()
"""Default unit conversion table"""


def resolve_unit_conversion_table(
    table: UnitConversionTable | None = None, /
) -> UnitConversionTable:
    """
    Returns the given conversion table, or a freshly built one when `table` is `None`.

    A `convert` that hands work to several other `convert` calls resolves its table once with
    this and passes it down, so the table is built once rather than once per call.
    """
    return table if table is not None else build_unit_conversion_table()


def get_minimum_valid_pressure(unit_system: UnitSystem, /) -> float:
    """
    The lowest pressure the fluid models are valid at, `c.MINIMUM_VALID_PRESSURE` (a field
    pressure, in psi), in the pressure unit of `unit_system`.

    :param unit_system: The unit system to express it in.
    :returns: The pressure, in `unit_system`.
    """
    factor = get_conversion_factors(UnitSystem.FIELD, unit_system)["pressure"]
    return float(c.MINIMUM_VALID_PRESSURE) * float(factor)


def get_conversion_factors(
    from_system: UnitSystem,
    to_system: UnitSystem,
    /,
    *,
    table: UnitConversionTable | None = None,
) -> UnitConversionFactors:
    """
    Returns a dictionary of scalar conversion factors for every physical
    dimension used by the classes in this library.

    Each value converts a quantity expressed in `from_system` to
    `to_system` by **multiplication**, except temperature which uses an
    affine map stored as two keys:

    - "temperature" - multiplicative factor.
    - "temperature_offset" - additive delta (in target units) applied
    *after* scaling: T_to = T_from * scale + offset.

    :param from_system: Source `UnitSystem`.
    :param to_system: Target `UnitSystem`.
    :returns: Conversion-factor dictionary.
    :raises KeyError: If the (from_system, to_system) pair is not defined.
    """
    if from_system == to_system:
        return IDENTITY_FACTORS

    table = resolve_unit_conversion_table(table)
    key = (from_system, to_system)
    if key not in table:
        pairs = [f"{a.value} -> {b.value}" for a, b in table]
        raise KeyError(
            f"No unit conversion defined from {from_system.value!r} "
            f"to {to_system.value!r}. Supported pairs: {pairs}."
        )
    return table[key]


def get_hydrostatic_gradient_factor(unit_system: UnitSystem) -> float:
    """
    Returns the hydrostatic pressure-gradient constant for the given unit
    system.

    The returned value is the multiplier used to convert density into the
    local pressure gradient in each unit system.
    """
    if unit_system == UnitSystem.FIELD:
        return c.HYDROSTATIC_GRADIENT_FACTOR_FIELD  # psi per (lbm/ft^3 * ft)
    elif unit_system == UnitSystem.METRIC:
        return c.HYDROSTATIC_GRADIENT_FACTOR_METRIC  # bar per (kg/m^3 * m)
    elif unit_system == UnitSystem.LAB:
        return c.HYDROSTATIC_GRADIENT_FACTOR_LAB  # atm per (g/cm^3 * cm)
    elif unit_system == UnitSystem.SI:
        return c.HYDROSTATIC_GRADIENT_FACTOR_SI  # Pa per (kg/m^3 * m)
    raise ValueError(f"Unsupported unit system: {unit_system!r}")


def get_darcy_flow_constant(unit_system: UnitSystem) -> float:
    """
    Returns the constant that turns `T_geom * dp / mu` into a reservoir rate in `unit_system`,
    where `T_geom` is the geometric transmissibility `k * A / L` (mD * length) and `dp / mu` is
    pressure over viscosity.

    It is the radial flow constant without its `2 pi`: 6.3283e-3 (ft^3/day) per
    (mD * ft / cP / psi) in FIELD units. A deck NNC transmissibility is already in
    reservoir-rate units, so it needs no constant; a face does.

    :param unit_system: Unit system of the result.
    :returns: The constant.
    """
    if unit_system == UnitSystem.FIELD:
        return c.RADIAL_FLOW_CONSTANT_FIELD / (2.0 * np.pi)
    elif unit_system == UnitSystem.METRIC:
        return c.RADIAL_FLOW_CONSTANT_METRIC / (2.0 * np.pi)
    elif unit_system == UnitSystem.LAB:
        return c.RADIAL_FLOW_CONSTANT_LAB / (2.0 * np.pi)
    elif unit_system == UnitSystem.SI:
        return c.RADIAL_FLOW_CONSTANT_SI / (2.0 * np.pi)
    raise ValueError(f"Unsupported unit system: {unit_system!r}")


TIME_UNIT_PER_UNIT_SYSTEM: dict[UnitSystem, typing.Literal["days", "hours", "seconds"]] = {
    UnitSystem.FIELD: "days",
    UnitSystem.METRIC: "days",
    UnitSystem.LAB: "hours",
    UnitSystem.SI: "seconds",
}
"""Elapsed-time unit each `UnitSystem` uses, matching the deck convention."""


def get_current_date(
    *, start_date: datetime, elapsed_time: Number, unit_system: UnitSystem
) -> datetime:
    """
    Converts an elapsed-time offset into a calendar date.

    :param start_date: The run's start date.
    :param elapsed_time: Time since `start_date`, in `unit_system`'s own
        time unit (days for `FIELD`/`METRIC`, hours for `LAB`, seconds for `SI`).
    :param unit_system: Determines `elapsed_time`'s unit.
    :returns: `start_date` plus `elapsed_time`.
    """
    return start_date + timedelta(**{TIME_UNIT_PER_UNIT_SYSTEM[unit_system]: float(elapsed_time)})


def get_current_time(
    *, start_date: datetime, current_date: datetime, unit_system: UnitSystem
) -> float:
    """
    Converts a calendar date into an elapsed-time offset from `start_date`.

    :param start_date: The run's start date.
    :param current_date: The date to find the elapsed time to.
    :param unit_system: Determines the result's unit (days for
        `FIELD`/`METRIC`, hours for `LAB`, seconds for `SI`).
    :returns: `current_date - start_date`, in `unit_system`'s own time unit.
    """
    total_seconds = (current_date - start_date).total_seconds()
    if unit_system is UnitSystem.SI:
        return total_seconds
    if unit_system is UnitSystem.LAB:
        return total_seconds * c.DAYS_PER_SECOND * c.HOURS_PER_DAY
    return total_seconds * c.DAYS_PER_SECOND
