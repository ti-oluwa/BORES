"""`SetConnectionSkins` (`CSKIN`)."""

import pytest

from bores.schedule.base import ScheduleContext
from bores.types import UnitSystem
from bores.wells.schedule import MultiplyConnectionFactors, SetConnectionSkins
from tests.schedule.test_changes import build_case

pytestmark = pytest.mark.integration

CONTEXT = ScheduleContext(time=1.0, unit_system=UnitSystem.FIELD)


class TestSetConnectionSkins:
    def test_the_connection_factor_changes_as_the_skin_does_in_the_peaceman_equation(self) -> None:
        case = build_case()
        perforations = case.model.wells.perforations  # type: ignore[union-attr]
        factor, resistance, skin = (
            perforations.well_indices[0],
            perforations.resistances[0],
            perforations.skins[0],
        )
        SetConnectionSkins(well_name="PROD", skin=skin + 2.0)(case.model, CONTEXT)
        assert perforations.skins[0] == pytest.approx(skin + 2.0)
        assert perforations.well_indices[0] == pytest.approx(
            factor * resistance / (resistance + 2.0)
        )

    def test_a_multiplier_applied_before_stays(self) -> None:
        skinned = build_case()
        SetConnectionSkins(well_name="PROD", skin=4.0)(skinned.model, CONTEXT)
        halved = build_case()
        MultiplyConnectionFactors(well_names=("PROD",), multiplier=0.5)(halved.model, CONTEXT)
        SetConnectionSkins(well_name="PROD", skin=4.0)(halved.model, CONTEXT)
        assert halved.model.wells.perforations.well_indices[0] == pytest.approx(  # type: ignore[union-attr]
            0.5 * skinned.model.wells.perforations.well_indices[0]  # type: ignore[union-attr]
        )
