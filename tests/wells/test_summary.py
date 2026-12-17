"""Tests for `bores.wells.summary`: well summary vectors."""

import numpy as np

from bores.deck import DeckFile
from bores.simulation.case import load_summary_schedule


class TestWellScheduleSummary:
    """The well schedule holds no summary items."""

    def test_well_schedule_holds_no_summary_items(self, tmp_path):
        from bores.wells.deck import load_well_schedule

        path = tmp_path / "summary.DATA"
        path.write_text("RUNSPEC\nFIELD\nSUMMARY\nFOPR\nSCHEDULE\nTSTEP\n 10 /\n")
        deck = DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)

        assert load_well_schedule(deck).items == ()
        assert [item.name for item in load_summary_schedule(deck)] == ["summary@10.0"]


class TestPerWellVectors:
    """Per-well vectors and cumulative volumes."""

    def test_cumulative_well_volumes_are_double_precision(self):
        from bores.wells.workspace import build_wells_workspace

        workspace = build_wells_workspace(n_wells=1, n_connections=1)
        assert workspace.cumulative_gas_volumes.dtype == np.float64
