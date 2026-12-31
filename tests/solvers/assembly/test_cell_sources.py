"""The sources and sinks of the cells (`SOURCE`)."""

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.reservoir.schedule import SetCellSources, load_source_schedule
from bores.schedule.base import ScheduleContext
from bores.types import UnitSystem
from tests.solvers.assembly.test_wells import assemble
from tests.solvers.factories import make_fresh_case

CONTEXT_TIME = 5.0


class TestSetCellSources:
    def test_the_residual_of_the_cell_loses_the_mass_the_source_adds_to_its_equation(self) -> None:
        case, _, workspace = make_fresh_case(name="three_phase")
        workspace = workspace._replace(
            source_terms=np.zeros((workspace.system.residual.shape[0], 3))
        )
        without = assemble(workspace)
        SetCellSources(cells=(0,), components=(0,), rates=(1000.0,))(
            case.model,
            ScheduleContext(
                time=CONTEXT_TIME,
                unit_system=UnitSystem.FIELD,
                extra={"solver_workspace": workspace},
            ),
        )
        change = assemble(workspace) - without
        row = int(workspace.topology.active.cell_to_row[0])
        scale = workspace.static.inverse_reference_densities[0]
        assert change[row, 0] == pytest.approx(-1000.0 * scale)
        assert np.count_nonzero(change) == 1

    def test_a_later_action_replaces_the_sources_of_an_earlier_one(self) -> None:
        case, _, workspace = make_fresh_case(name="three_phase")
        workspace = workspace._replace(
            source_terms=np.zeros((workspace.system.residual.shape[0], 3))
        )
        context = ScheduleContext(
            time=CONTEXT_TIME, unit_system=UnitSystem.FIELD, extra={"solver_workspace": workspace}
        )
        SetCellSources(cells=(0,), components=(2,), rates=(7.0,))(case.model, context)
        SetCellSources(cells=(1,), components=(1,), rates=(3.0,))(case.model, context)
        terms = workspace.source_terms
        assert terms is not None
        assert np.count_nonzero(terms) == 1


class TestLoadSourceSchedule:
    def test_each_date_holds_every_source_in_effect_and_a_record_restates_its_cell(self) -> None:
        case, _, _ = make_fresh_case(name="three_phase")
        deck = DeckFile(
            "FIELD\nSCHEDULE\nSOURCE\n 1 1 1 OIL 100 /\n/\nTSTEP\n 10 /\n"
            "SOURCE\n 1 1 1 OIL 40 /\n 2 1 1 GAS 5 /\n/\nTSTEP\n 10 /\n"
        )
        first, second = load_source_schedule(deck, grid=case.model.reservoir.grid)
        assert first.action.rates == (100.0,)  # type: ignore[attr-defined]
        assert sorted(second.action.rates) == [5.0, 40.0]  # type: ignore[attr-defined]
        assert second.event.at == 10.0  # type: ignore[attr-defined]
