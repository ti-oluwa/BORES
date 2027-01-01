"""The RFT file: which wells are written at which report steps, and what is written for them."""

from pathlib import Path

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.outputs.records import ElementType, Record, RecordFile, write_records
from bores.outputs.rft import RFTSchedule, find_rft_cut
from bores.outputs.run import OutputPlan
from bores.simulation.run import run
from bores.simulation.runspec.options.output import RFTRequest
from bores.types import UnitSystem
from tests.outputs.test_run import build_recording_case
from tests.solvers.factories import make_tiny_case


def get_dates_written(requests: list[RFTRequest], open_at: dict[float, list[bool]]) -> list:
    """The rows that are due at each time, for wells `A` and `B` open as given."""
    schedule = RFTSchedule(requests=requests, names=["A", "B"])
    return [
        (time, schedule.get_due(time=time, tolerance=1e-9, is_open=np.array(is_open)))
        for time, is_open in open_at.items()
    ]


ALWAYS_OPEN = {0.0: [True, True], 10.0: [True, True], 20.0: [True, True]}


class TestWhichWellsAreDue:
    @pytest.mark.parametrize(
        ("requests", "expected"),
        [
            ([RFTRequest(time=10.0, wells=("A",), mode="YES")], [[], [0], []]),
            ([RFTRequest(time=10.0, wells=("B",), mode="REPT")], [[], [1], [1]]),
            ([RFTRequest(time=0.0, wells=("*",), mode="TIMESTEP")], [[0, 1]] * 3),
            ([RFTRequest(time=10.0, wells=("A",), mode="WRFT")], [[], [0], []]),
            (
                [
                    RFTRequest(time=0.0, wells=("A",), mode="REPT"),
                    RFTRequest(time=10.0, wells=("A",), mode="NO"),
                ],
                [[0], [], []],
            ),
        ],
        ids=["once", "repeated", "time steps at report steps", "wrft", "stopped"],
    )
    def test_requests_take_effect_at_their_times(
        self, requests: list[RFTRequest], expected: list[list[int]]
    ) -> None:
        assert [rows for _, rows in get_dates_written(requests, ALWAYS_OPEN)] == expected

    @pytest.mark.parametrize(
        "request_",
        [
            RFTRequest(time=0.0, wells=(), mode="WRFT"),
            RFTRequest(time=0.0, wells=("A",), mode="WRFT"),
            RFTRequest(time=0.0, wells=("A",), mode="FOPN"),
        ],
        ids=["every well", "a well by name", "first opening"],
    )
    def test_a_shut_well_is_written_once_when_it_first_opens(self, request_: RFTRequest) -> None:
        open_at = {0.0: [False, True], 10.0: [True, True], 20.0: [True, True]}
        assert [rows for _, rows in get_dates_written([request_], open_at)] == [[], [0], []]


def read_groups(path: Path) -> list[tuple[float, str, dict[str, np.ndarray]]]:
    groups = []
    with RecordFile(path) as file:
        for at in range(len(file.entries)):
            entry = file.entries[at]
            values = file.read(entry)
            if entry.name == "TIME":
                groups.append((float(values[0]), "", {}))
            groups[-1][2][entry.name] = values
    return [(time, str(arrays["WELLETC"][1]).strip(), arrays) for time, _, arrays in groups]


class TestRFTOfARun:
    def test_the_cells_of_the_connections_are_written_at_the_report_steps(
        self, tmp_path: Path
    ) -> None:
        case, _, _ = make_tiny_case(name="layered_five_spot")
        case = case.update(
            runspec=lambda runspec: runspec.update(
                timer=lambda timer: timer and timer.update(simulation_time=10.0)
            )
        )
        plan = OutputPlan(
            directory=tmp_path,
            name="CASE",
            reports=(),
            rft=(RFTRequest(time=0.0, wells=("PROD",), mode="REPT"),),
        )
        list(run(case, outputs=plan, yield_states=False))
        groups = read_groups(tmp_path / "CASE.RFT")

        assert [(time, well) for time, well, _ in groups] == [
            (0.0, "PROD"),
            (5.0, "PROD"),
            (10.0, "PROD"),
        ]
        first = groups[0][2]
        assert list(first) == [
            "TIME",
            "DATE",
            "WELLETC",
            "CONIPOS",
            "CONJPOS",
            "CONKPOS",
            "HOSTGRID",
            "DEPTH",
            "PRESSURE",
            "SWAT",
            "SGAS",
        ]
        assert first["CONKPOS"].tolist() == [1, 2, 3]
        assert first["CONIPOS"].tolist() == [4, 4, 4]
        assert np.all(np.diff(first["DEPTH"]) > 0)
        assert groups[-1][2]["PRESSURE"].max() < first["PRESSURE"].max()

    def test_a_run_that_asks_for_none_writes_no_file(self, tmp_path: Path) -> None:
        plan = OutputPlan(directory=tmp_path, reports=(), rft=False)
        list(run(build_recording_case(days=3.0), outputs=plan, yield_states=False))
        assert not list(tmp_path.glob("*.RFT"))

    def test_a_request_that_is_not_one_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValidationError, match="rft"):
            OutputPlan(directory=tmp_path, rft=("PROD",))  # type: ignore[arg-type]


def test_the_deck_keywords_are_read(tmp_path: Path) -> None:
    path = tmp_path / "CASE.DATA"
    path.write_text(
        "SCHEDULE\nWRFT\n 'A' 'B' /\nWRFTPLT\n 'A' 'REPT' /\n/\nWRFT\n/\n", encoding="ascii"
    )
    deck = DeckFile(path, unit_system=UnitSystem.FIELD)
    assert [record["wells"] for record in deck.get("WRFT")] == [["A", "B"], []]
    assert [(record["well"], record["rft"]) for record in deck.get("WRFTPLT")] == [("A", "REPT")]


def test_a_resumed_run_cuts_the_file_before_the_first_later_date(tmp_path: Path) -> None:
    path = tmp_path / "CASE.RFT"
    records = [
        Record(
            name="TIME", element_type=ElementType.REAL, values=np.array([time], dtype=np.float32)
        )
        for time in (10.0, 20.0)
    ]
    write_records(path=path, records=records)
    with RecordFile(path) as file:
        second = file.entries[1].offset
        end = file.valid_end

    assert find_rft_cut(path=path, time=10.0) == second
    assert find_rft_cut(path=path, time=20.0) == end
