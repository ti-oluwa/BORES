"""Tests for `bores.outputs.deck`: the plan a deck asks for."""

from pathlib import Path

import pytest

from bores.deck import DeckFile
from bores.outputs.reports import WellTable
from bores.outputs.restart import RestartCadence, RestartMode
from bores.outputs.run import OutputPlan

DECK = """RUNSPEC
DIMENS
1 1 1 /
FIELD
{runspec}
GRID
{grid}
SCHEDULE
{schedule}
TSTEP
 10 /
"""


def make_plan(
    *, tmp_path: Path, runspec: str = "", grid: str = "", schedule: str = ""
) -> OutputPlan:
    deck = DeckFile(DECK.format(runspec=runspec, grid=grid, schedule=schedule))
    return OutputPlan.from_deck(deck, directory=tmp_path)


class TestRestartFromRPTRST:
    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ("BASIC=0", None),
            ("BASIC=1", RestartCadence()),
            ("BASIC=2", RestartCadence()),
            ("BASIC=3 FREQ=4", RestartCadence(frequency=4)),
            ("BASIC=4", RestartCadence(mode=RestartMode.YEARLY)),
            ("BASIC=5", RestartCadence(mode=RestartMode.MONTHLY)),
            ("BASIC=6", RestartCadence(mode=RestartMode.EVERY_STEP)),
        ],
    )
    def test_basic_chooses_when_a_group_is_written(
        self, tmp_path: Path, record: str, expected: RestartCadence | None
    ) -> None:
        plan = make_plan(tmp_path=tmp_path, schedule=f"RPTRST\n {record} /")
        assert plan.restart == expected

    def test_a_deck_without_it_writes_no_restart_file(self, tmp_path: Path) -> None:
        assert make_plan(tmp_path=tmp_path).restart is None


class TestFilesFromKeywords:
    def test_fmtout_asks_for_the_text_form_and_init_for_the_static_file(
        self, tmp_path: Path
    ) -> None:
        plan = make_plan(tmp_path=tmp_path, runspec="FMTOUT", grid="INIT")
        assert [form.value for form in plan.formats] == ["formatted"]
        assert plan.initial

    def test_without_them_the_form_is_binary_and_there_is_no_static_file(
        self, tmp_path: Path
    ) -> None:
        plan = make_plan(tmp_path=tmp_path)
        assert [form.value for form in plan.formats] == ["binary"]
        assert not plan.initial
        assert plan.grid

    def test_rptsched_wells_adds_the_well_table(self, tmp_path: Path) -> None:
        plan = make_plan(tmp_path=tmp_path, schedule="RPTSCHED\n WELLS=1 /")
        assert any(isinstance(report, WellTable) for report in plan.reports)

    def test_a_change_given_to_the_call_wins_over_the_deck(self, tmp_path: Path) -> None:
        deck = DeckFile(DECK.format(runspec="", grid="", schedule="RPTRST\n BASIC=2 /"))
        plan = OutputPlan.from_deck(deck, directory=tmp_path, restart=None, overwrite=True)
        assert plan.restart is None
        assert plan.overwrite


class TestNameOfTheFiles:
    def test_the_name_of_the_deck_file_without_its_extension_names_the_files(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "MYCASE.DATA"
        path.write_text(DECK.format(runspec="", grid="", schedule=""))
        plan = OutputPlan.from_deck(DeckFile(path), directory=tmp_path)
        assert plan.name == "MYCASE"
