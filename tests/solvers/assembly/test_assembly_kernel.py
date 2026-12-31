"""
Tests of the flux kernel on closed-form properties, where finite differences are exact.

The properties of a row are simple functions of its unknowns `(p, Sw)` with known derivatives, so
the Jacobian can be checked to round-off, and things the table-driven cases cannot show (the
`ROCKTAB` multiplier, bitwise antisymmetry, hydrostatic rest) can be.
"""

import numpy as np
import pytest
from scipy.optimize import brentq

from bores.solvers.assembly.assembly import assemble_rows
from bores.solvers.assembly.topology import Connections, build_block_pattern, build_row_connections
from bores.solvers.workspace import CellProperties

OIL, WATER = 0, 1
PAIRS = np.array([[1, 1], [0, 0]], dtype=np.int8)  # ww, oo
COMPONENT_ROW = np.array([0, 1, -1], dtype=np.int8)  # oil, water
TIME_STEP = 0.7
INVERSE_REFERENCE_DENSITIES = np.array([1.0 / 50.0, 1.0 / 62.0])
CAPILLARY = 30.0
MULTIPLIER_SLOPE = 2e-4


def water_density(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return 62.0 * (1.0 + 3e-6 * p), 62.0 * 3e-6 * np.ones_like(p)


def oil_density(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return 50.0 * (1.0 + 1e-5 * p), 50.0 * 1e-5 * np.ones_like(p)


def build_properties(x: np.ndarray, *, with_multiplier: bool) -> CellProperties:
    """Properties and derivatives of each row of `x = (p, Sw)`, in closed form."""
    n = x.shape[0]
    p, sw = x[:, 0], x[:, 1]
    zeros2 = lambda k: np.zeros((n, k))  # noqa: E731
    zeros3 = lambda k: np.zeros((n, k, 2))  # noqa: E731

    pressures = zeros2(3)
    pressure_derivatives = zeros3(3)
    pressures[:, OIL] = p
    pressure_derivatives[:, OIL, 0] = 1.0
    pressures[:, WATER] = p - CAPILLARY * (1.0 - sw)
    pressure_derivatives[:, WATER, 0] = 1.0
    pressure_derivatives[:, WATER, 1] = CAPILLARY

    densities = zeros2(3)
    density_derivatives = zeros3(3)
    densities[:, OIL], d_oil = oil_density(p)
    densities[:, WATER], d_water = water_density(p)
    density_derivatives[:, OIL, 0] = d_oil
    density_derivatives[:, WATER, 0] = d_water

    mobilities = zeros2(2)
    mobility_derivatives = zeros3(2)
    # pair 0 is water in water, pair 1 is oil in oil
    mobilities[:, 0] = sw**2 * (1.0 + 1e-4 * p)
    mobility_derivatives[:, 0, 0] = sw**2 * 1e-4
    mobility_derivatives[:, 0, 1] = 2.0 * sw * (1.0 + 1e-4 * p)
    mobilities[:, 1] = 0.4 * (1.0 - sw) ** 2 * (1.0 + 2e-4 * p)
    mobility_derivatives[:, 1, 0] = 0.4 * (1.0 - sw) ** 2 * 2e-4
    mobility_derivatives[:, 1, 1] = -0.8 * (1.0 - sw) * (1.0 + 2e-4 * p)

    mass = zeros2(2)
    mass_derivatives = zeros3(2)
    volume = 100.0
    mass[:, 0] = volume * (1.0 - sw) * (1.0 + 2e-5 * p)
    mass_derivatives[:, 0, 0] = volume * (1.0 - sw) * 2e-5
    mass_derivatives[:, 0, 1] = -volume * (1.0 + 2e-5 * p)
    mass[:, 1] = volume * sw * (1.0 + 1e-5 * p)
    mass_derivatives[:, 1, 0] = volume * sw * 1e-5
    mass_derivatives[:, 1, 1] = volume * (1.0 + 1e-5 * p)

    multipliers = np.ones(n)
    multiplier_derivatives = np.zeros(n)
    if with_multiplier:
        multipliers = 1.0 + MULTIPLIER_SLOPE * (p - 1000.0)
        multiplier_derivatives = np.full(n, MULTIPLIER_SLOPE)

    empty2, empty3 = zeros2(3), zeros3(3)
    return CellProperties(
        saturations=empty2,
        saturation_derivatives=empty3,
        phase_pressures=pressures,
        phase_pressure_derivatives=pressure_derivatives,
        relative_permeabilities=empty2,
        relative_permeability_derivatives=empty3,
        volume_factors=empty2,
        volume_factor_derivatives=empty3,
        viscosities=empty2,
        viscosity_derivatives=empty3,
        densities=densities,
        density_derivatives=density_derivatives,
        ratios=empty2,
        ratio_derivatives=empty3,
        partial_densities=zeros2(2),
        partial_density_derivatives=zeros3(2),
        mobilities=mobilities,
        mobility_derivatives=mobility_derivatives,
        mass=mass,
        mass_derivatives=mass_derivatives,
        transmissibility_multipliers=multipliers,
        transmissibility_multiplier_derivatives=multiplier_derivatives,
    )


def make_chain(
    n: int, *, depth_steps: np.ndarray, thresholds: np.ndarray | float = 0.0
) -> Connections:
    rows = np.stack([np.arange(n - 1), np.arange(1, n)], axis=1).astype(np.int32)
    return Connections(
        rows=rows,
        transmissibility=np.linspace(3.0, 2.0, n - 1),
        depth_difference=depth_steps.astype(np.float64),
        kind=np.zeros(n - 1, dtype=np.int8),
        source=np.arange(n - 1, dtype=np.int32),
        threshold_pressure=np.broadcast_to(thresholds, (n - 1,)).astype(np.float64),
    )


def assemble(
    x: np.ndarray,
    connections: Connections,
    *,
    with_multiplier: bool,
    accumulate: bool = True,
    frozen: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Residual and dense Jacobian of the chain at `x`."""
    n = x.shape[0]
    properties = build_properties(x, with_multiplier=with_multiplier)
    start_mass = (
        build_properties(STATE[:n] * 0.99 + 0.001, with_multiplier=False).mass
        if accumulate
        else properties.mass
    )
    pattern = build_block_pattern(n_rows=n, connections=connections)
    row_connections = build_row_connections(n_rows=n, connections=connections, pattern=pattern)
    residual = np.zeros((n, 2))
    blocks = np.zeros((pattern.n_blocks, 2, 2))
    assemble_rows(
        pairs=PAIRS,
        component_row=COMPONENT_ROW,
        has_oil=True,
        has_water=True,
        has_gas=False,
        time_step_size=TIME_STEP,
        step_start_mass=start_mass,
        inverse_reference_densities=INVERSE_REFERENCE_DENSITIES,
        connection_rows=connections.rows,
        transmissibility=connections.transmissibility,
        depth_difference=connections.depth_difference,
        threshold_pressure=connections.threshold_pressure,
        row_indptr=row_connections.indptr,
        row_connection=row_connections.connection,
        row_sign=row_connections.sign,
        row_slot=row_connections.slot,
        pattern_indptr=pattern.indptr,
        diagonal_slot=pattern.diagonal_slot,
        frozen_upwind=np.full((connections.rows.shape[0], 3), frozen, dtype=np.int8),
        properties=properties,
        out_residual=residual,
        out_blocks=blocks,
    )
    dense = np.zeros((2 * n, 2 * n))
    for row in range(n):
        for slot in range(pattern.indptr[row], pattern.indptr[row + 1]):
            column = pattern.indices[slot]
            dense[2 * row : 2 * row + 2, 2 * column : 2 * column + 2] = blocks[slot]
    return residual, dense


STATE = np.array([[1500.0, 0.45], [1420.0, 0.6], [1610.0, 0.35], [1380.0, 0.7]])
DEPTHS = np.array([4.0, -2.5, 6.0])


@pytest.mark.parametrize("with_multiplier", [False, True], ids=["no ROCKTAB", "ROCKTAB"])
class TestClosedFormJacobian:
    """The Jacobian equals central differences of the residual to round-off."""

    def test_every_entry_matches(self, with_multiplier: bool) -> None:
        connections = make_chain(len(STATE), depth_steps=DEPTHS)
        _, analytic = assemble(STATE, connections, with_multiplier=with_multiplier)
        numeric = np.zeros_like(analytic)
        for row in range(len(STATE)):
            for variable in range(2):
                step = 1e-5 * (1500.0 if variable == 0 else 1.0)
                plus, minus = STATE.copy(), STATE.copy()
                plus[row, variable] += step
                minus[row, variable] -= step
                numeric[:, 2 * row + variable] = (
                    assemble(plus, connections, with_multiplier=with_multiplier)[0].ravel()
                    - assemble(minus, connections, with_multiplier=with_multiplier)[0].ravel()
                ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9 * np.abs(numeric).max())


class TestFluxAntisymmetry:
    """Two rows of one connection see the same flux, with opposite signs, to the last bit."""

    @pytest.mark.parametrize("with_multiplier", [False, True])
    def test_what_leaves_one_row_enters_the_other(self, with_multiplier: bool) -> None:
        connections = make_chain(2, depth_steps=np.array([4.0]))
        residual, _ = assemble(
            STATE[:2], connections, with_multiplier=with_multiplier, accumulate=False
        )
        scaled = residual / INVERSE_REFERENCE_DENSITIES
        assert np.abs(scaled).max() > 0.0
        np.testing.assert_array_equal(
            residual[0] / INVERSE_REFERENCE_DENSITIES, -residual[1] / INVERSE_REFERENCE_DENSITIES
        )


class TestHydrostaticRest:
    """A column whose phase potential is flat carries no flux."""

    def test_a_single_phase_column_in_equilibrium_has_no_residual(self) -> None:
        depth_steps = np.array([4.0, 4.0, 4.0])
        n = 4
        pressures = np.empty(n)
        pressures[0] = 1500.0
        for k in range(n - 1):
            step = depth_steps[k]

            pressures[k + 1] = brentq(
                lambda next_pressure, k=k, step=step: (
                    pressures[k]
                    - next_pressure
                    - 0.5
                    * (
                        water_density(np.array([pressures[k]]))[0][0]
                        + water_density(np.array([next_pressure]))[0][0]
                    )
                    * step
                ),
                0.0,
                5000.0,
                xtol=1e-13,
                rtol=1e-15,
            )
        x = np.stack([pressures, np.ones(n)], axis=1)
        connections = make_chain(n, depth_steps=depth_steps)
        residual, _ = assemble(x, connections, with_multiplier=False, accumulate=False)
        unbalanced = x.copy()
        unbalanced[:, 0] = 1500.0
        reference, _ = assemble(unbalanced, connections, with_multiplier=False, accumulate=False)
        assert np.abs(reference).max() > 0.0
        assert np.abs(residual).max() < 1e-12 * np.abs(reference).max()


class TestFrozenUpwind:
    def chain(self) -> tuple[np.ndarray, Connections]:
        x = STATE[:4].copy()
        x[:, 0] = [4000.0, 3900.0, 3800.0, 3700.0]  # pressure falls along the chain
        return x, make_chain(4, depth_steps=np.zeros(3))

    def test_holding_the_direction_the_potential_already_has_changes_nothing(self) -> None:
        x, connections = self.chain()
        free, _ = assemble(x, connections, with_multiplier=False)
        held, _ = assemble(x, connections, with_multiplier=False, frozen=1)
        np.testing.assert_allclose(held, free, rtol=1e-12)

    def test_holding_the_other_direction_takes_the_mobility_of_the_other_cell(self) -> None:
        x, connections = self.chain()
        free, _ = assemble(x, connections, with_multiplier=False)
        held, _ = assemble(x, connections, with_multiplier=False, frozen=-1)
        assert not np.allclose(held, free, rtol=1e-6)


class TestThresholdPressure:
    """A connection with a threshold pressure carries nothing within it, and the excess beyond it."""

    def pair(self, thresholds: float) -> tuple[np.ndarray, Connections]:
        x = STATE[:2].copy()
        return x, make_chain(2, depth_steps=np.array([4.0]), thresholds=thresholds)

    def potentials(self, x: np.ndarray, depth: float) -> np.ndarray:
        """The oil and water potential differences across the pair."""
        properties = build_properties(x, with_multiplier=False)
        mean_density = 0.5 * (properties.densities[0] + properties.densities[1])
        return (
            properties.phase_pressures[0] - properties.phase_pressures[1] - mean_density * depth
        )[:2]

    def test_nothing_flows_within_the_threshold(self) -> None:
        x, connections = self.pair(thresholds=1.0e6)
        residual, jacobian = assemble(x, connections, with_multiplier=False, accumulate=False)
        assert np.all(residual == 0.0)
        # Only the accumulation is left, which couples no cell to the other
        assert np.all(jacobian[:2, 2:] == 0.0)
        assert np.all(jacobian[2:, :2] == 0.0)

    def test_the_flux_beyond_the_threshold_uses_the_potential_less_the_threshold(self) -> None:
        x, free = self.pair(thresholds=0.0)
        oil_potential, water_potential = self.potentials(x, depth=4.0)[[OIL, WATER]]
        threshold = 0.5 * min(abs(oil_potential), abs(water_potential))
        _, held = self.pair(thresholds=threshold)
        free_residual, _ = assemble(x, free, with_multiplier=False, accumulate=False)
        held_residual, _ = assemble(x, held, with_multiplier=False, accumulate=False)
        oil_ratio = (abs(oil_potential) - threshold) / abs(oil_potential)
        water_ratio = (abs(water_potential) - threshold) / abs(water_potential)
        np.testing.assert_allclose(
            held_residual[0, 0], free_residual[0, 0] * oil_ratio, rtol=1e-12
        )
        np.testing.assert_allclose(
            held_residual[0, 1], free_residual[0, 1] * water_ratio, rtol=1e-12
        )

    def test_each_phase_is_held_by_its_own_potential(self) -> None:
        x, _ = self.pair(thresholds=0.0)
        oil_potential, water_potential = np.abs(self.potentials(x, depth=4.0)[[OIL, WATER]])
        assert oil_potential != water_potential
        between = 0.5 * (oil_potential + water_potential)
        _, held = self.pair(thresholds=between)
        residual, _ = assemble(x, held, with_multiplier=False, accumulate=False)
        flowing = OIL if oil_potential > water_potential else WATER
        assert residual[0, flowing] != 0.0
        assert residual[0, 1 - flowing] == 0.0

    def test_mass_leaving_one_row_enters_the_other(self) -> None:
        x, _ = self.pair(thresholds=0.0)
        threshold = 0.3 * np.abs(self.potentials(x, depth=4.0)).min()
        _, held = self.pair(thresholds=threshold)
        residual, _ = assemble(x, held, with_multiplier=False, accumulate=False)
        np.testing.assert_array_equal(
            residual[0] / INVERSE_REFERENCE_DENSITIES, -residual[1] / INVERSE_REFERENCE_DENSITIES
        )

    @pytest.mark.parametrize(
        "fraction", [0.0, 0.5, 1.0 - 1e-4, 1.0 + 1e-4, 1.5], ids=lambda f: f"{f:.4f} of potential"
    )
    def test_the_jacobian_matches_differences_within_beyond_and_at_the_threshold(
        self, fraction: float
    ) -> None:
        x = STATE[:3].copy()
        free_potentials = np.array([
            self.potentials(x[k : k + 2], depth=DEPTHS[k]) for k in range(2)
        ])
        threshold = fraction * np.abs(free_potentials[:, OIL])
        connections = make_chain(3, depth_steps=DEPTHS[:2], thresholds=threshold)
        _, analytic = assemble(x, connections, with_multiplier=False)
        numeric = np.zeros_like(analytic)
        for row in range(len(x)):
            for variable in range(2):
                step = 1e-9 * (1500.0 if variable == 0 else 1.0)
                plus, minus = x.copy(), x.copy()
                plus[row, variable] += step
                minus[row, variable] -= step
                numeric[:, 2 * row + variable] = (
                    assemble(plus, connections, with_multiplier=False)[0].ravel()
                    - assemble(minus, connections, with_multiplier=False)[0].ravel()
                ) / (2.0 * step)
        scale = np.abs(numeric).max()
        np.testing.assert_allclose(analytic, numeric, rtol=1e-4, atol=1e-6 * scale)
