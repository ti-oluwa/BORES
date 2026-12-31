"""Tests for `bores.solvers.assembly.properties`."""

import numpy as np
import pytest

from bores.reservoir.mass import compute_masses
from bores.solvers.assembly.properties import evaluate_properties
from bores.solvers.unknowns.formulation import VariableTag
from bores.solvers.workspace import SolverWorkspace
from tests.solvers.scenarios import (
    SCENARIOS,
    SINGLE_PRECISION_NOISE,
    finite_difference,
    prepare_workspace,
    restore_workspace,
    step_sizes,
)

VALUE_AND_DERIVATIVE = (
    ("saturations", "saturation_derivatives"),
    ("phase_pressures", "phase_pressure_derivatives"),
    ("relative_permeabilities", "relative_permeability_derivatives"),
    ("volume_factors", "volume_factor_derivatives"),
    ("viscosities", "viscosity_derivatives"),
    ("densities", "density_derivatives"),
    ("ratios", "ratio_derivatives"),
    ("partial_densities", "partial_density_derivatives"),
    ("mobilities", "mobility_derivatives"),
    ("mass", "mass_derivatives"),
)


@pytest.mark.integration
class TestCellPropertyDerivatives:
    """Every property's derivative with respect to each unknown matches a central difference."""

    @pytest.mark.parametrize(("name", "derivative_name"), VALUE_AND_DERIVATIVE)
    def test_derivatives_match_finite_differences(
        self, workspace: SolverWorkspace, name: str, derivative_name: str
    ) -> None:
        """
        The tables are piecewise and stored in single precision, so a difference that straddles a
        knot is wrong whatever the derivative is. An entry is compared only when central
        differences at three step sizes (each a quarter of the last) all agree with the smallest, which
        a difference that straddles a knot does not do, however close the knot. Most entries must be compared, and every one must match.
        """
        steps = step_sizes(workspace)
        analytic = getattr(workspace.properties, derivative_name).copy()
        magnitude = np.abs(getattr(workspace.properties, name)).max()
        compared = total = disagreeing = 0
        divisors = (4.0, 16.0, 64.0)
        for column in range(workspace.phase_system.n_variables):
            differences = [
                finite_difference(workspace, name, column, steps[column] / divisor)
                for divisor in divisors
            ]
            # The tables are single precision, so a difference cannot resolve a slope below
            # `eps * value / step`.
            atols = [
                max(
                    1e-6 * np.abs(differences[2]).max(),
                    SINGLE_PRECISION_NOISE * magnitude / (steps[column] / divisor),
                )
                for divisor in divisors
            ]
            stable = np.ones(differences[0].shape, dtype=bool)
            for k in range(2):
                stable &= np.isclose(
                    differences[k], differences[2], rtol=1e-2, atol=max(atols[k], atols[2])
                )
            total += stable.size
            compared += stable.sum()
            agrees = np.isclose(analytic[..., column], differences[2], rtol=1e-2, atol=atols[2])
            disagreeing += (stable & ~agrees).sum()
        assert disagreeing == 0, f"{name}: {disagreeing} of {total}"
        assert compared >= 0.7 * total


@pytest.mark.integration
class TestPartialDensities:
    """
    The components of a phase add up to its density. The PVT cache reads the density of a
    saturated oil from its own table, so the two agree to table interpolation error, not exactly.
    """

    def test_components_sum_to_the_phase_density(self, workspace: SolverWorkspace) -> None:
        properties = workspace.properties
        pairs = workspace.phase_system.pairs
        for phase in range(3):
            members = pairs[:, 1] == phase
            if not members.any():
                continue
            np.testing.assert_allclose(
                properties.partial_densities[:, members].sum(axis=1),
                properties.densities[:, phase],
                rtol=3e-3,
            )


@pytest.mark.integration
class TestMobilityOfAnAbsentPhase:
    """A phase that is all but absent must not flow: its relative permeability ramps to zero."""

    @staticmethod
    def oil_kr(workspace: SolverWorkspace, *, oil_saturation: float) -> tuple[float, float]:
        """`kro` of row 0 and its derivative against the gas saturation, at the given `So`."""
        water = workspace.state.x[0, 1]
        workspace.state.x[0, 2] = 1.0 - water - oil_saturation
        evaluate_properties(workspace=workspace)
        return (
            workspace.properties.relative_permeabilities[0, 0],
            workspace.properties.relative_permeability_derivatives[0, 0, 2],
        )

    @pytest.fixture
    def workspace(self) -> SolverWorkspace:
        scenario = next(
            s for s in SCENARIOS if s.case == "three_phase" and s.tag is VariableTag.SATURATED
        )
        built, saved = prepare_workspace(scenario)
        yield built
        restore_workspace(built, saved)

    def test_no_oil_means_no_oil_mobility(self, workspace: SolverWorkspace) -> None:
        value, _ = self.oil_kr(workspace, oil_saturation=0.0)
        assert value == 0.0

    def test_the_derivative_follows_the_ramp(self, workspace: SolverWorkspace) -> None:
        presence = workspace.static.oil_presence_saturation
        so = 0.4 * presence
        step = 1e-3 * presence
        _, analytic = self.oil_kr(workspace, oil_saturation=so)
        plus, _ = self.oil_kr(workspace, oil_saturation=so - step)  # Sg up by `step`
        minus, _ = self.oil_kr(workspace, oil_saturation=so + step)
        assert analytic == pytest.approx((plus - minus) / (2.0 * step), rel=2e-2)


@pytest.mark.integration
class TestMassAgainstTheReservoirMasses:
    """The accumulation of each component is what `reservoir.mass.compute_masses` says it is."""

    def test_the_components_hold_the_masses_of_the_state(self, workspace: SolverWorkspace) -> None:
        inputs = workspace.inputs
        system = workspace.phase_system
        properties = workspace.properties
        row_to_cell = workspace.topology.active.row_to_cell
        has_oil = system.component_row[0] >= 0
        carries_water_with_oil = bool(has_oil and np.any(np.all(system.pairs == [1, 2], axis=1)))
        pressure = (
            properties.phase_pressures[:, 0] if has_oil else properties.phase_pressures[:, 1]
        )
        saturations = properties.saturations
        ratios = properties.ratios
        masses = compute_masses(
            pressure=pressure,
            temperature=inputs.temperature[row_to_cell],
            oil_saturation=saturations[:, 0],
            water_saturation=saturations[:, 1],
            gas_saturation=saturations[:, 2],
            solution_gor=ratios[:, 0],
            vaporized_oil_gas_ratio=ratios[:, 2],
            pore_volumes=inputs.pore_volumes[row_to_cell],
            pvt=inputs.fluid.pvt,
            pvt_region_index=inputs.pvt_region[row_to_cell],
            gas_solubility_in_water=ratios[:, 1] if system.component_row[1] >= 0 else None,
            salinity=None if inputs.salinity is None else inputs.salinity[row_to_cell],
            reference_phase=inputs.reference_phase,
            oil_water_capillary_pressure=properties.phase_pressures[:, 0]
            - properties.phase_pressures[:, 1],
            gas_oil_capillary_pressure=properties.phase_pressures[:, 2]
            - properties.phase_pressures[:, 0],
            capillary_effects_enabled=inputs.capillary_effects_enabled,
            vaporized_water=carries_water_with_oil,
            held_vaporized_water_ratio=ratios[:, 3] if carries_water_with_oil else None,
            dtype=np.float64,
        )
        # The water the gas carries: its surface volume of gas, at the volume factor the row holds,
        # times the ratio, as a mass of water
        densities = workspace.static.surface_densities
        free_gas = (
            saturations[:, 2] * inputs.pore_volumes[row_to_cell] / properties.volume_factors[:, 2]
        )
        water_vapor = (
            ratios[:, 3] * free_gas * densities[:, 1] * workspace.static.stb_to_volume_factor
        )
        expected = {
            0: masses.oil_mass + masses.vaporized_oil_mass_in_gas,
            1: masses.water_mass + water_vapor,
            2: np.where(
                workspace.state.tag == VariableTag.DRY_GAS,
                # The tables give the density of gas saturated with its vapor, which a dry row's
                # gas does not have: its mass is that of the surface gas it holds
                free_gas * densities[:, 2] + masses.dissolved_gas_mass_in_water,
                masses.free_gas_mass
                + masses.dissolved_gas_mass_in_oil
                + masses.dissolved_gas_mass_in_water,
            ),
        }
        for component, mass in expected.items():
            equation = system.component_row[component]
            if equation < 0:
                continue
            np.testing.assert_allclose(properties.mass[:, equation], mass, rtol=3e-3)


ALWAYS_STORED = (
    "saturations",
    "phase_pressures",
    "phase_pressure_derivatives",
    "volume_factors",
    "densities",
    "density_derivatives",
    "ratios",
    "mobilities",
    "mobility_derivatives",
    "mass",
    "mass_derivatives",
)
DETAIL_ONLY = (
    "saturation_derivatives",
    "relative_permeabilities",
    "relative_permeability_derivatives",
    "viscosities",
    "viscosity_derivatives",
    "volume_factor_derivatives",
    "ratio_derivatives",
    "partial_densities",
    "partial_density_derivatives",
)


class TestDetailedRows:
    """Only the rows the wells and the boundary read store the intermediate properties."""

    def evaluate(self, workspace: SolverWorkspace, mask: np.ndarray | None) -> dict:
        marked = workspace._replace(detailed_rows=mask)
        marked.state.properties_current[0] = False
        evaluate_properties(workspace=marked, clip_saturations=True)
        return {
            name: getattr(marked.properties, name).copy() for name in ALWAYS_STORED + DETAIL_ONLY
        }

    def test_what_every_reader_needs_is_stored_whatever_the_rows(
        self, workspace: SolverWorkspace
    ) -> None:
        n_rows = workspace.topology.active.n_rows
        every = self.evaluate(workspace, None)
        few = self.evaluate(workspace, np.arange(n_rows) % 5 == 0)
        for name in ALWAYS_STORED:
            np.testing.assert_array_equal(few[name], every[name], err_msg=name)

    def test_a_marked_row_stores_the_same_intermediates_as_when_all_are_stored(
        self, workspace: SolverWorkspace
    ) -> None:
        n_rows = workspace.topology.active.n_rows
        mask = np.arange(n_rows) % 5 == 0
        every = self.evaluate(workspace, None)
        few = self.evaluate(workspace, mask)
        for name in DETAIL_ONLY:
            np.testing.assert_array_equal(few[name][mask], every[name][mask], err_msg=name)


@pytest.mark.integration
class TestDryGasDensity:
    """
    A dry gas row has the density of the saturated gas at its pressure, which is what its own
    volume factor and vapor ratio give (`rho_dry = rho_gs * wetness / Bg_dry` with
    `Bg_dry = Bg_sat * wetness / saturated_wetness`), so the identity is exact. REV-14 pins it, so
    a change of either density cannot break it silently.
    """

    @pytest.fixture
    def workspace(self) -> SolverWorkspace:
        scenario = next(
            s for s in SCENARIOS if s.case == "vaporized_water" and s.tag is VariableTag.DRY_GAS
        )
        built, saved = prepare_workspace(scenario)
        yield built
        restore_workspace(built, saved)

    def test_a_dry_gas_row_has_the_saturated_gas_density(self, workspace: SolverWorkspace) -> None:
        dry = workspace.state.tag == VariableTag.DRY_GAS
        assert dry.any()
        row_to_cell = workspace.topology.active.row_to_cell
        saturated = workspace.pvt_cache.gas_density[row_to_cell]
        np.testing.assert_allclose(
            workspace.properties.densities[dry, 2], saturated[dry], rtol=1e-6
        )
