"""A reservoir initialised by EQUIL is at rest, so no phase flows between cells that hold it."""

import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.workspace import SimulationWorkspace, build_simulation_workspace
from bores.types import UnitSystem
from tests.factories import DEAD_OIL_WATER_DECK

HYDROSTATIC_SCALE = 0.00694
"""psi per (lbm/ft³ · ft)."""

LAYERS = 6


def make_deck(*, contact_depth: float) -> str:
    """The dead oil and water deck with six layers of 20 ft and its water-oil contact moved."""
    cells = 4 * LAYERS
    text = DEAD_OIL_WATER_DECK.replace("4 1 2 /", f"4 1 {LAYERS} /")
    text = re.sub(r"8\*(1000|0\.3|300|100)", lambda match: f"{cells}*{match.group(1)}", text)
    text = text.replace("4*20 4*30", f"{cells}*20")
    return text.replace("8400 4800 8345 0", f"8400 4800 {contact_depth} 0")


def build_workspace(tmp_path: Path, *, contact_depth: float) -> tuple[SimulationWorkspace, object]:
    path = tmp_path / "equilibrium.DATA"
    path.write_text(make_deck(contact_depth=contact_depth))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        deck = DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD)
        case = SimulationCase.from_deck(deck, temperature=200.0)
    model = case.model
    workspace = build_simulation_workspace(
        reservoir=model.reservoir,
        regions=model.reservoir.regions,
        fluid=model.fluid,
        initial_state=case.initial_state,
        n_wells=0,
        n_connections=0,
        runspec=case.runspec,
        dtype=np.float64,
        diagnostics=True,
    )
    return workspace, model.reservoir.grid


@pytest.mark.integration
class TestEquilibriumHasNoFlux:
    """
    Where a phase is mobile on both sides of a connection, its TPFA potential difference is the
    error of the trapezoid rule that averages the two densities. A phase potential difference is
    `dp - gamma * rho_mean * dd`, and EQUIL integrates `dp = gamma * rho(p) dd` exactly, so the
    difference is that rule's error over one step, `gamma * dd**3 / 12 * d2rho/dz2`. With
    `d2rho/dz2 = gamma**2 * rho * (drho/dp)**2` for a density that depends on pressure alone, it is
    at most `|drho/dp| * gamma**2 * rho * dd**3` (the bound used here, with a constant of one),
    which is a thousandth of a psi for the oil of this deck.
    """

    @pytest.mark.parametrize(
        ("contact_depth", "phase"), [(9000.0, "oil"), (7000.0, "water")], ids=["oil", "water"]
    )
    def test_the_connections_a_phase_flows_through_are_at_rest(
        self, tmp_path: Path, contact_depth: float, phase: str
    ) -> None:
        workspace, grid = build_workspace(tmp_path, contact_depth=contact_depth)
        cells = grid.face_cell_indices[grid.interior_face_indices]
        depths = grid.cell_center_depths
        depth_gap = np.abs(depths[cells[:, 0]] - depths[cells[:, 1]])

        mobility = getattr(workspace.physics.mobility, f"{phase}_mobility")
        density = getattr(workspace.physics.pvt, f"{phase}_density")
        density_slope = getattr(workspace.physics.pvt, f"dρ{phase[0]}_dp")
        potential = getattr(workspace.transmissibilities, f"{phase}_potential_difference")

        mobile_both_sides = (mobility[cells[:, 0]] > 0.0) & (mobility[cells[:, 1]] > 0.0)
        vertical = depth_gap > 0.0
        assert (mobile_both_sides & vertical).any(), "no vertical connection to check"

        bound = (
            np.abs(density_slope[cells[:, 0]])
            * HYDROSTATIC_SCALE**2
            * density[cells[:, 0]]
            * depth_gap**3
        )
        assert np.all(np.abs(potential[mobile_both_sides]) <= bound[mobile_both_sides] + 1e-10)
        assert np.all(potential[mobile_both_sides & ~vertical] == 0.0)
