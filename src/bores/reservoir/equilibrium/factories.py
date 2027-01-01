"""One equilibration region from its datum, contacts and dissolved gas."""

import numpy.typing as npt

from bores.arrays import array
from bores.reservoir.equilibrium.regions import DepthTable, Equilibrium, EquilibriumRegion
from bores.types import Number, UnitSystem

__all__ = ["build_equilibrium"]


def build_equilibrium(
    *,
    datum_depth: Number,
    datum_pressure: Number,
    woc_depth: Number | None = None,
    goc_depth: Number | None = None,
    solution_gor: Number | tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    vaporized_oil_gas_ratio: Number | tuple[npt.ArrayLike, npt.ArrayLike] | None = None,
    unit_system: UnitSystem = UnitSystem.FIELD,
) -> Equilibrium:
    """
    Builds the equilibrium a run starts from, for a reservoir of one equilibration region.

    A ratio is one number for all depths, or `(depths, values)` as `RSVD` and `RVVD` give it,
    held at its end values beyond the depths. In FIELD, `solution_gor` is in scf/STB (not
    Mscf/STB) and `vaporized_oil_gas_ratio` in STB/scf.

    :param datum_depth: Depth at which the pressure is given.
    :param datum_pressure: Pressure at the datum.
    :param woc_depth: Water-oil contact depth.
    :param goc_depth: Gas-oil contact depth.
    :param solution_gor: Gas dissolved in the oil.
    :param vaporized_oil_gas_ratio: Oil vaporized in the gas.
    :param unit_system: The unit system of the numbers.
    :returns: The equilibrium. Build `Equilibrium` yourself for several regions.
    """
    ratios = {}
    for key, value, quantity in (
        ("rsvd", solution_gor, "gas_oil_ratio"),
        ("rvvd", vaporized_oil_gas_ratio, "oil_gas_ratio"),
    ):
        if value is None:
            continue
        if isinstance(value, tuple):
            depths, values = value
        else:
            depths, values = (datum_depth, datum_depth + 1.0), (value, value)
        ratios[key] = DepthTable(
            depths=array(depths, name=f"{key} depths"),
            values=array(values, name=f"{key} values"),
            quantity=quantity,  # type: ignore[arg-type]
            unit_system=unit_system,
        )

    region = EquilibriumRegion(
        datum_depth=datum_depth,
        datum_pressure=datum_pressure,
        woc_depth=woc_depth,
        goc_depth=goc_depth,
        rsvd_table=int("rsvd" in ratios),
        rvvd_table=int("rvvd" in ratios),
        unit_system=unit_system,
    )
    return Equilibrium(
        regions={1: region},
        rsvd_tables={1: ratios["rsvd"]} if "rsvd" in ratios else None,
        rvvd_tables={1: ratios["rvvd"]} if "rvvd" in ratios else None,
        unit_system=unit_system,
    )
