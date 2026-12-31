"""What the tests of the outputs build more than once."""

from bores.types import Boolean, Phases


def make_phases(*, dissolved_gas_in_oil: Boolean = True, vaporized_oil: Boolean = False) -> Phases:
    """Makes the phases of a model with oil, water and gas."""
    return Phases(
        oil=True,
        water=True,
        gas=True,
        dissolved_gas_in_oil=dissolved_gas_in_oil,
        vaporized_oil=vaporized_oil,
        dissolved_gas_in_water=False,
        vaporized_water=False,
        co2_storage=False,
    )
