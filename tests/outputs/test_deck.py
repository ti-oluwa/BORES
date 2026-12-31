"""Tests for `bores.outputs.deck`: the plan a deck asks for."""

import logging
from pathlib import Path

import pytest

from bores.deck import DeckFile
from bores.outputs.reports import WellTable
from bores.outputs.restart import RestartCadence, RestartMode, RestartSchedule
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
    *, tmp_path: Path, runspec: str = "", grid: str = "", summary: str = "", schedule: str = ""
) -> OutputPlan:
    text = DECK.format(runspec=runspec, grid=grid, schedule=schedule)
    if summary:
        text = text.replace("SCHEDULE\n", f"SUMMARY\n{summary}\nSCHEDULE\n", 1)
    return OutputPlan.from_deck(DeckFile(text), directory=tmp_path)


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

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ("3 4* 5", RestartCadence(frequency=5)),
            ("3 0 0 0 0 5", RestartCadence(frequency=5)),
            ("1* 0 0", None),
            ("1* 1 0", RestartCadence()),
            ("0 4* 5", None),
        ],
    )
    def test_a_position_left_to_its_default_keeps_its_place_in_the_old_form(
        self, tmp_path: Path, record: str, expected: RestartCadence | None
    ) -> None:
        plan = make_plan(tmp_path=tmp_path, schedule=f"RPTRST\n {record} /")
        assert plan.restart == expected

    @pytest.mark.parametrize(
        ("record", "expected"),
        [
            ("BASIC=4 FREQ=3", RestartCadence(mode=RestartMode.YEARLY, frequency=3)),
            ("BASIC=5 FREQ=2", RestartCadence(mode=RestartMode.MONTHLY, frequency=2)),
            ("4 4* 3", RestartCadence(mode=RestartMode.YEARLY, frequency=3)),
        ],
    )
    def test_freq_counts_the_years_and_months_of_the_yearly_and_monthly_forms(
        self, tmp_path: Path, record: str, expected: RestartCadence
    ) -> None:
        plan = make_plan(tmp_path=tmp_path, schedule=f"RPTRST\n {record} /")
        assert plan.restart == expected

    def test_a_later_rptrst_changes_the_cadence_from_when_it_takes_effect(
        self, tmp_path: Path
    ) -> None:
        schedule = "RPTRST\n BASIC=2 /\nTSTEP\n 5 /\nRPTRST\n BASIC=6 /\nTSTEP\n 5 /"
        plan = make_plan(tmp_path=tmp_path, schedule=schedule)
        assert isinstance(plan.restart, RestartSchedule)
        assert plan.get_restart_cadence(time=2.0) == RestartCadence()
        assert plan.get_restart_cadence(time=5.0) == RestartCadence(mode=RestartMode.EVERY_STEP)
        assert plan.restart_is_every_step

    def test_a_later_rptrst_that_gives_only_the_frequency_keeps_the_basic(
        self, tmp_path: Path
    ) -> None:
        schedule = "RPTRST\n BASIC=3 FREQ=2 /\nTSTEP\n 5 /\nRPTRST\n FREQ=4 /\nTSTEP\n 5 /"
        plan = make_plan(tmp_path=tmp_path, schedule=schedule)
        assert plan.get_restart_cadence(time=1.0) == RestartCadence(frequency=2)
        assert plan.get_restart_cadence(time=6.0) == RestartCadence(frequency=4)

    def test_a_cadence_that_never_changes_stays_a_cadence(self, tmp_path: Path) -> None:
        schedule = "RPTRST\n BASIC=2 /\nTSTEP\n 5 /\nRPTRST\n BASIC=1 /\nTSTEP\n 5 /"
        assert make_plan(tmp_path=tmp_path, schedule=schedule).restart == RestartCadence()

    def test_one_that_switches_the_file_off_and_on_again_writes_one(self, tmp_path: Path) -> None:
        schedule = "RPTRST\n BASIC=0 /\nTSTEP\n 5 /\nRPTRST\n BASIC=2 /\nTSTEP\n 5 /"
        plan = make_plan(tmp_path=tmp_path, schedule=schedule)
        assert plan.writes_restart
        assert plan.get_restart_cadence(time=1.0) is None
        assert plan.get_restart_cadence(time=7.0) == RestartCadence()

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

    def test_rptsched_wells_without_a_level_adds_the_well_table_and_level_zero_does_not(
        self, tmp_path: Path
    ) -> None:
        bare = make_plan(tmp_path=tmp_path, schedule="RPTSCHED\n WELLS /")
        off = make_plan(tmp_path=tmp_path, schedule="RPTSCHED\n WELLS=0 /")
        assert any(isinstance(report, WellTable) for report in bare.reports)
        assert not any(isinstance(report, WellTable) for report in off.reports)

    @pytest.mark.parametrize(
        "schedule", ["RPTSCHED\n RESTART=2 /", "RPTSCHED\n 1 0 1 1 /", "RPTSOL\n RESTART=2 /"]
    )
    def test_a_restart_asked_for_by_a_report_keyword_is_said_to_be_left_to_rptrst(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, schedule: str
    ) -> None:
        with caplog.at_level(logging.INFO, logger="bores.outputs.deck"):
            plan = make_plan(tmp_path=tmp_path, schedule=schedule)
        assert plan.restart is None
        said = [record for record in caplog.records if "`RPTRST` decides" in record.getMessage()]
        assert len(said) == 1

    def test_a_change_given_to_the_call_wins_over_the_deck(self, tmp_path: Path) -> None:
        deck = DeckFile(DECK.format(runspec="", grid="", schedule="RPTRST\n BASIC=2 /"))
        plan = OutputPlan.from_deck(deck, directory=tmp_path, restart=None, overwrite=True)
        assert plan.restart is None
        assert plan.overwrite


class TestKeywordsThatChangeWhatIsWritten:
    @pytest.mark.parametrize(
        ("summary", "expected"),
        [("", False), ("RPTONLY", True), ("RPTONLY\nRPTONLYO", False)],
    )
    def test_rptonly_asks_for_rows_at_report_steps_only_and_rptonlyo_turns_it_off(
        self, tmp_path: Path, summary: str, expected: bool
    ) -> None:
        assert make_plan(tmp_path=tmp_path, summary=summary).report_steps_only is expected

    def test_multout_is_said_to_write_the_one_file_all_the_same(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger="bores.outputs.deck"):
            make_plan(tmp_path=tmp_path, runspec="MULTOUT")
        said = [record for record in caplog.records if "MULTOUT" in record.getMessage()]
        assert len(said) == 1

    def test_runsum_is_said_to_leave_the_table_to_the_summary_report(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO, logger="bores.outputs.deck"):
            make_plan(tmp_path=tmp_path, summary="RUNSUM")
        said = [record for record in caplog.records if "RUNSUM" in record.getMessage()]
        assert len(said) == 1


class TestNameOfTheFiles:
    def test_the_name_of_the_deck_file_without_its_extension_names_the_files(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "MYCASE.DATA"
        path.write_text(DECK.format(runspec="", grid="", schedule=""))
        plan = OutputPlan.from_deck(DeckFile(path), directory=tmp_path)
        assert plan.name == "MYCASE"
