"""Tests for `bores.solvers.assembly.bridging`."""

import numpy as np
import pytest

from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.model import Reservoir
from bores.reservoir.rock import Permeability, Rock
from bores.solvers.assembly.bridging import build_bridges
from bores.solvers.assembly.topology import (
    ConnectionKind,
    build_active_cell_map,
    build_active_mask,
    build_connections,
    update_connection_transmissibilities,
)
from bores.types import BooleanCellArray, Number, NumberArray, OneDimension

CELLS = 4
"""Cells of the column, one above the other."""

MINIMUM_PORE_VOLUME = 100.0
"""Pore volume under which a cell of the column is removed."""


def make_column(
    *,
    porosity: NumberArray[OneDimension],
    pinch: Number | None,
    pinch_multz: str | None = None,
    multz: NumberArray[OneDimension] | None = None,
    multz_negative: NumberArray[OneDimension] | None = None,
) -> tuple[Reservoir, BooleanCellArray]:
    """Makes a column of four cells, and the cells that take part in the flow."""
    grid = make_cartesian_grid(
        nx=1,
        ny=1,
        nz=CELLS,
        dx=10.0,
        dy=10.0,
        dz=10.0,
        metadata=None if pinch is None else {"pinch": pinch, "pinch_multz": pinch_multz},
        positive_z_transmissibility_multipliers=multz,
        negative_z_transmissibility_multipliers=multz_negative,
    )
    ones = np.ones(CELLS)
    rock = Rock(
        porosity=porosity,  # type: ignore[arg-type]
        absolute_permeability=Permeability(x=ones * 100.0, y=ones * 100.0, z=ones * 100.0),  # type: ignore[arg-type]
        net_to_gross=ones,  # type: ignore[arg-type]
        connate_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        irreducible_water_saturation=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_water=ones * 0.2,  # type: ignore[arg-type]
        residual_oil_saturation_gas=ones * 0.1,  # type: ignore[arg-type]
        residual_gas_saturation=ones * 0.05,  # type: ignore[arg-type]
    )
    reservoir = Reservoir(grid=grid, rock=rock)
    active_mask = build_active_mask(
        grid=grid, reservoir=reservoir, minimum_pore_volume=MINIMUM_PORE_VOLUME
    )
    return reservoir, active_mask


class TestBuildBridges:
    def test_a_removed_cell_is_crossed_with_the_transmissibility_of_two_neighbours(self) -> None:
        reservoir, active_mask = make_column(
            porosity=np.array([0.3, 0.001, 0.3, 0.3]), pinch=1.0e-3
        )
        bridges = build_bridges(grid=reservoir.grid, reservoir=reservoir, active_mask=active_mask)
        assert bridges is not None
        assert bridges.owners.tolist() == [0]
        assert bridges.neighbours.tolist() == [2]
        # The cells above and below the removed one are as far apart as two neighbours are
        face = np.flatnonzero(
            (reservoir.grid.face_cell_indices[reservoir.grid.interior_face_indices] == [2, 3]).all(
                axis=1
            )
        )[0]
        assert bridges.transmissibility[0] == pytest.approx(
            reservoir.transmissibilities.interior[face]
        )

    def test_a_deck_that_does_not_ask_for_pinch_outs_leaves_the_column_cut(self) -> None:
        reservoir, active_mask = make_column(porosity=np.array([0.3, 0.001, 0.3, 0.3]), pinch=None)
        assert (
            build_bridges(grid=reservoir.grid, reservoir=reservoir, active_mask=active_mask)
            is None
        )

    def test_a_cell_with_no_pore_volume_cuts_the_column(self) -> None:
        reservoir, active_mask = make_column(porosity=np.array([0.3, 0.0, 0.3, 0.3]), pinch=1.0e-3)
        assert (
            build_bridges(grid=reservoir.grid, reservoir=reservoir, active_mask=active_mask)
            is None
        )


def bridge_of(**settings) -> float:
    """The transmissibility of the bridge over the second cell of the column."""
    reservoir, active_mask = make_column(
        porosity=np.array([0.3, 0.001, 0.3, 0.3]), pinch=1.0e-3, **settings
    )
    bridges = build_bridges(grid=reservoir.grid, reservoir=reservoir, active_mask=active_mask)
    assert bridges is not None
    return float(bridges.transmissibility[0])


class TestBridgeMultipliers:
    @pytest.mark.parametrize(
        ("pinch_multz", "factor"),
        [(None, 0.5), ("TOP", 0.5), ("ALL", 0.1)],
    )
    def test_multz_of_the_upper_cell_applies_and_of_removed_cells_on_request(
        self, pinch_multz: str | None, factor: float
    ) -> None:
        bridged = bridge_of(multz=np.array([0.5, 0.1, 1.0, 1.0]), pinch_multz=pinch_multz)
        assert bridged == pytest.approx(factor * bridge_of())

    def test_a_negative_multiplier_of_the_lower_cell_applies(self) -> None:
        bridged = bridge_of(multz_negative=np.array([1.0, 0.1, 0.25, 1.0]))
        assert bridged == pytest.approx(0.25 * bridge_of())


class TestBridgesInConnections:
    def test_a_bridge_is_a_connection_that_a_change_of_the_transmissibilities_keeps(self) -> None:
        reservoir, active_mask = make_column(
            porosity=np.array([0.3, 0.001, 0.3, 0.3]), pinch=1.0e-3
        )
        bridges = build_bridges(grid=reservoir.grid, reservoir=reservoir, active_mask=active_mask)
        connections = build_connections(
            grid=reservoir.grid,
            transmissibilities=reservoir.transmissibilities,
            active=build_active_cell_map(active_mask=active_mask),
            darcy_constant=2.0,
            gravity_constant=0.0,
            bridges=bridges,
        )
        bridge = np.flatnonzero(connections.kind == ConnectionKind.BRIDGE)
        assert bridge.shape[0] == 1
        before = connections.transmissibility[bridge[0]]
        assert before == pytest.approx(2.0 * bridges.transmissibility[0])  # type: ignore[union-attr]
        update_connection_transmissibilities(
            connections=connections,
            grid=reservoir.grid,
            transmissibilities=reservoir.transmissibilities,
            darcy_constant=2.0,
        )
        assert connections.transmissibility[bridge[0]] == before
