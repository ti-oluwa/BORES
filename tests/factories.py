"""Builders and constants shared by the test modules."""

import pathlib

DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"
"""Directory holding the bundled decks and grids (`SPE1CASE1.DATA`, `Norne.grdecl`, ...)."""

SPE1_DECK = DATA_DIR / "SPE1CASE1.DATA"
"""The SPE1 case 1 deck, used as the reference three-phase black-oil model."""
