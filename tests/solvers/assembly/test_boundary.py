"""
Tests of the boundary terms on closed-form cell properties.

A cell of an oil-water system has its unknowns `x = (p, Sw)`, and its properties are smooth
functions of them. Their derivatives come from the complex step, which is exact, so what the
tests check is the boundary kernel and not the tables.
"""

import typing

import numpy as np
import pytest

from bores.reservoir.boundary.aquifers import FetkovichAquifer
from bores.reservoir.boundary.types import ConstantPressureBoundary, ProductivityIndexBoundary
from bores.solvers.assembly.assembly import assemble_rows, assemble_system, begin_step
from bores.solvers.assembly.boundary import assemble_boundary_faces, get_aquifer_low_rank
from bores.solvers.assembly.topology import build_block_pattern, build_row_connections
from bores.solvers.workspace import CellProperties, SolverWorkspace
from bores.types import FluidPhase
from tests.solvers.assembly.test_assembly import dense_jacobian
from tests.solvers.assembly.test_assembly_kernel import PAIRS, make_chain
from tests.solvers.factories import AQUIFER_MODELS, make_aquifer, make_bounded_case, make_tiny_case

OIL, WATER = 0, 1
COMPONENT_ROW = np.array([0, 1, -1], dtype=np.int8)  # oil, water
INVERSE_REFERENCE_DENSITIES = np.array([1.0 / 50.0, 1.0 / 62.0])
CAPILLARY = 30.0
MULTIPLIER_SLOPE = 2e-4
WATER_PHASE_TAG, OIL_PHASE_TAG, NO_PHASE_TAG = 1, 0, -1


def values_at(
    x: np.ndarray, *, compressibility: float, with_multiplier: bool
) -> dict[str, np.ndarray]:
    """The properties of one row at `x`, in closed form. `x` may be complex."""
    p, sw = x[0], x[1]
    a = compressibility
    xi_w = 62.0 * (1.0 + a * 3e-6 * p)
    xi_o = 50.0 * (1.0 + a * 1e-5 * p)
    mu_w = 0.5 * (1.0 + a * 1e-5 * p)
    mu_o = 2.0 * (1.0 + a * 2e-5 * p)
    kr_w, kr_o = sw**2, (1.0 - sw) ** 2
    zero = 0.0 * p
    return {
        "phase_pressures": np.array([p, p - CAPILLARY * (1.0 - sw), zero]),
        "densities": np.array([xi_o, xi_w, zero]),
        "relative_permeabilities": np.array([kr_o, kr_w, zero]),
        "viscosities": np.array([mu_o, mu_w, 1.0 + zero]),
        "partial_densities": np.array([xi_w, xi_o]),  # pairs: water in water, oil in oil
        "mobilities": np.array([xi_w * kr_w / mu_w, xi_o * kr_o / mu_o]),
        "transmissibility_multipliers": np.array(
            1.0 + (MULTIPLIER_SLOPE * (p - 1000.0) if with_multiplier else zero)
        ),
    }


def build_properties(
    x: np.ndarray, *, compressibility: float = 1.0, with_multiplier: bool = False
) -> CellProperties:
    """`CellProperties` of the rows of `x`, derivatives by the complex step."""
    n = x.shape[0]
    fields: dict[str, list[np.ndarray]] = {}
    derivatives: dict[str, list[np.ndarray]] = {}
    for row in range(n):
        base = values_at(x[row], compressibility=compressibility, with_multiplier=with_multiplier)
        slopes = {name: [] for name in base}
        for variable in range(2):
            stepped = x[row].astype(complex)
            stepped[variable] += 1e-30j
            result = values_at(
                stepped, compressibility=compressibility, with_multiplier=with_multiplier
            )
            for name, value in result.items():
                slopes[name].append(np.imag(value) / 1e-30)
        for name, value in base.items():
            fields.setdefault(name, []).append(np.real(value))
            derivatives.setdefault(name, []).append(np.stack(slopes[name], axis=-1))

    def stack(name: str) -> np.ndarray:
        return np.stack(fields[name]).astype(np.float64)

    def stack_derivative(name: str) -> np.ndarray:
        return np.stack(derivatives[name]).astype(np.float64)

    empty = np.zeros((n, 3))
    empty_derivative = np.zeros((n, 3, 2))
    multiplier_derivative = stack_derivative("transmissibility_multipliers")[:, 0]
    return CellProperties(
        saturations=empty,
        saturation_derivatives=empty_derivative,
        phase_pressures=stack("phase_pressures"),
        phase_pressure_derivatives=stack_derivative("phase_pressures"),
        relative_permeabilities=stack("relative_permeabilities"),
        relative_permeability_derivatives=stack_derivative("relative_permeabilities"),
        volume_factors=empty,
        volume_factor_derivatives=empty_derivative,
        viscosities=stack("viscosities"),
        viscosity_derivatives=stack_derivative("viscosities"),
        densities=stack("densities"),
        density_derivatives=stack_derivative("densities"),
        ratios=empty,
        ratio_derivatives=empty_derivative,
        partial_densities=stack("partial_densities"),
        partial_density_derivatives=stack_derivative("partial_densities"),
        mobilities=stack("mobilities"),
        mobility_derivatives=stack_derivative("mobilities"),
        mass=np.zeros((n, 2)),
        mass_derivatives=np.zeros((n, 2, 2)),
        transmissibility_multipliers=stack("transmissibility_multipliers"),
        transmissibility_multiplier_derivatives=multiplier_derivative,
    )


class Faces(typing.NamedTuple):
    """Boundary faces of row 0 and what the cache would hold for them."""

    transmissibility: np.ndarray
    depth_difference: np.ndarray
    is_dirichlet: np.ndarray
    pressure_values: np.ndarray
    flux_values: np.ndarray
    flux_derivatives: np.ndarray
    flux_phase: np.ndarray
    inflow_phase: np.ndarray
    flux_surface: np.ndarray | None = None


def dirichlet_face(*, pressure: float, inflow_phase: int = WATER_PHASE_TAG) -> Faces:
    return Faces(
        transmissibility=np.array([2.5]),
        depth_difference=np.array([3.0]),
        is_dirichlet=np.array([True]),
        pressure_values=np.array([pressure]),
        flux_values=np.zeros(1),
        flux_derivatives=np.zeros(1),
        flux_phase=np.array([NO_PHASE_TAG], dtype=np.int8),
        inflow_phase=np.array([inflow_phase], dtype=np.int8),
    )


def productivity_face(*, index: float, boundary_pressure: float, x: np.ndarray) -> Faces:
    """A water productivity index face: `q = PI * (p_boundary - p_water)`, into the reservoir."""
    properties = build_properties(x[np.newaxis, :])
    water_pressure = properties.phase_pressures[0, WATER]
    return Faces(
        transmissibility=np.array([2.5]),
        depth_difference=np.array([3.0]),
        is_dirichlet=np.array([False]),
        pressure_values=np.zeros(1),
        flux_values=np.array([index * (boundary_pressure - water_pressure)]),
        flux_derivatives=np.array([-index]),
        flux_phase=np.array([WATER_PHASE_TAG], dtype=np.int8),
        inflow_phase=np.array([NO_PHASE_TAG], dtype=np.int8),
    )


def run_kernel(
    x: np.ndarray,
    faces: Faces,
    *,
    with_multiplier: bool = False,
    surface_densities: np.ndarray | None = None,
    inflow: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Residual `(2,)` and block `(2, 2)` of one row with `faces`. `inflow` is added to."""
    properties = build_properties(x[np.newaxis, :], with_multiplier=with_multiplier)
    residual = np.zeros((1, 2))
    blocks = np.zeros((1, 2, 2))
    assemble_boundary_faces(
        pairs=PAIRS,
        component_row=COMPONENT_ROW,
        has_oil=True,
        has_water=True,
        has_gas=False,
        inverse_reference_densities=INVERSE_REFERENCE_DENSITIES,
        surface_densities=np.ones((1, 3)) if surface_densities is None else surface_densities,
        face_position=np.arange(len(faces.transmissibility), dtype=np.int32),
        face_row=np.zeros(len(faces.transmissibility), dtype=np.int32),
        face_transmissibility=faces.transmissibility,
        face_depth_difference=faces.depth_difference,
        is_dirichlet=faces.is_dirichlet,
        pressure_values=faces.pressure_values,
        flux_values=faces.flux_values,
        flux_derivatives=faces.flux_derivatives,
        flux_phase=faces.flux_phase,
        flux_surface=np.zeros(len(faces.flux_phase), dtype=np.bool_)
        if faces.flux_surface is None
        else faces.flux_surface,
        inflow_phase=faces.inflow_phase,
        diagonal_slot=np.zeros(1, dtype=np.int32),
        properties=properties,
        out_residual=residual,
        out_blocks=blocks,
        out_inflow=np.zeros(3) if inflow is None else inflow,
    )
    return residual[0], blocks[0]


STATE = np.array([1500.0, 0.45])


class TestFluxFace:
    def test_a_rate_into_the_reservoir_adds_the_mass_it_carries(self) -> None:
        rate = 12.0
        faces = productivity_face(index=0.0, boundary_pressure=0.0, x=STATE)._replace(
            flux_values=np.array([rate]), flux_derivatives=np.zeros(1)
        )
        residual, _ = run_kernel(STATE, faces)
        water_density = build_properties(STATE[np.newaxis, :]).partial_densities[0, 0]
        assert residual[1] == pytest.approx(-rate * water_density / 62.0, rel=1e-14)
        assert residual[0] == 0.0

    @pytest.mark.parametrize("surface_density", [1.0, 62.0, 100.0])
    def test_the_inflow_is_a_surface_volume_of_its_own_rows_density(
        self, surface_density: float
    ) -> None:
        rate = 12.0
        faces = productivity_face(index=0.0, boundary_pressure=0.0, x=STATE)._replace(
            flux_values=np.array([rate]), flux_derivatives=np.zeros(1)
        )
        inflow = np.zeros(3)
        run_kernel(
            STATE,
            faces,
            surface_densities=np.full((1, 3), surface_density),
            inflow=inflow,
        )
        water_density = build_properties(STATE[np.newaxis, :]).partial_densities[0, 0]
        assert inflow[1] == pytest.approx(rate * water_density / surface_density, rel=1e-14)
        assert inflow[0] == 0.0

    def test_a_rate_out_of_the_reservoir_removes_it(self) -> None:
        faces = productivity_face(index=0.0, boundary_pressure=0.0, x=STATE)._replace(
            flux_values=np.array([-7.0]), flux_derivatives=np.zeros(1)
        )
        residual, _ = run_kernel(STATE, faces)
        assert residual[1] > 0.0

    def test_a_face_with_no_phase_adds_nothing(self) -> None:
        faces = productivity_face(index=0.0, boundary_pressure=0.0, x=STATE)._replace(
            flux_values=np.array([5.0]),
            flux_phase=np.array([NO_PHASE_TAG], dtype=np.int8),
        )
        residual, blocks = run_kernel(STATE, faces)
        assert not residual.any()
        assert not blocks.any()


class TestDirichletFace:
    def test_the_inflow_phase_alone_enters(self) -> None:
        """Both phases are below the face pressure, but only water, the inflow phase, enters."""
        residual, _ = run_kernel(STATE, dirichlet_face(pressure=2500.0))
        assert residual[1] < 0.0
        assert residual[0] == 0.0

    def test_a_phase_above_the_face_pressure_leaves_through_its_own_mobility(self) -> None:
        faces = dirichlet_face(pressure=800.0)
        residual, _ = run_kernel(STATE, faces)
        properties = build_properties(STATE[np.newaxis, :])
        phase_pressures = properties.phase_pressures[0]
        densities = properties.densities[0]
        depth = faces.depth_difference[0]
        for equation, phase, pair in ((0, OIL, 1), (1, WATER, 0)):
            potential = phase_pressures[phase] - 800.0 - densities[phase] * depth
            expected = (
                INVERSE_REFERENCE_DENSITIES[equation]
                * 2.5
                * properties.mobilities[0, pair]
                * potential
            )
            assert residual[equation] == pytest.approx(expected, rel=1e-13)

    def test_water_enters_while_oil_leaves_when_the_face_lies_between_their_pressures(
        self,
    ) -> None:
        face_pressure = 1500.0 - 0.5 * CAPILLARY * (1.0 - STATE[1]) - 3.0 * 62.0
        residual, _ = run_kernel(STATE, dirichlet_face(pressure=face_pressure + 40.0))
        assert residual[1] < 0.0
        assert residual[0] > 0.0


@pytest.mark.parametrize("with_multiplier", [False, True], ids=["no ROCKTAB", "ROCKTAB"])
class TestJacobian:
    """The block equals central differences of the residual."""

    CASES: typing.ClassVar[dict[str, typing.Callable[[np.ndarray], Faces]]] = {
        "water productivity index": lambda x: productivity_face(
            index=3.0, boundary_pressure=1800.0, x=x
        ),
        "leaving at both phases": lambda x: dirichlet_face(pressure=800.0),
        "water entering, oil leaving": lambda x: dirichlet_face(pressure=1430.0),
        "water entering, oil held back": lambda x: dirichlet_face(pressure=2500.0),
    }

    @pytest.mark.parametrize("case", list(CASES))
    def test_every_entry_matches(self, case: str, with_multiplier: bool) -> None:
        _, analytic = run_kernel(STATE, self.CASES[case](STATE), with_multiplier=with_multiplier)
        numeric = np.zeros((2, 2))
        for variable in range(2):
            step = 1e-6 * (1500.0 if variable == 0 else 1.0)
            plus, minus = STATE.copy(), STATE.copy()
            plus[variable] += step
            minus[variable] -= step
            # The face is the one at `STATE`: a productivity index face moves with the iterate.
            numeric[:, variable] = (
                run_kernel(plus, self.CASES[case](plus), with_multiplier=with_multiplier)[0]
                - run_kernel(minus, self.CASES[case](minus), with_multiplier=with_multiplier)[0]
            ) / (2.0 * step)
        np.testing.assert_allclose(analytic, numeric, rtol=1e-6, atol=1e-9 * np.abs(numeric).max())
        assert np.abs(analytic).max() > 0.0


class TestSteadyState:
    def test_pressure_is_linear_between_two_prescribed_pressures(self) -> None:
        """
        Water of constant mobility between two Dirichlet ends: the cell pressures lie on the line
        between the end pressures, spaced by the cell centres (the end faces are half a cell away).
        """
        n = 5
        low, high = 1000.0, 1400.0
        interior_transmissibility = 4.0
        connections = make_chain(n, depth_steps=np.zeros(n - 1))._replace(
            transmissibility=np.full(n - 1, interior_transmissibility)
        )
        pattern = build_block_pattern(n_rows=n, connections=connections)
        row_connections = build_row_connections(n_rows=n, connections=connections, pattern=pattern)
        x = np.column_stack([np.full(n, 0.5 * (low + high)), np.ones(n)])

        def assemble(pressures: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            x[:, 0] = pressures
            properties = build_properties(x, compressibility=0.0)
            residual = np.zeros((n, 2))
            blocks = np.zeros((pattern.n_blocks, 2, 2))
            assemble_rows(
                pairs=PAIRS,
                component_row=COMPONENT_ROW,
                has_oil=True,
                has_water=True,
                has_gas=False,
                time_step_size=1.0,
                step_start_mass=properties.mass,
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
                frozen_upwind=np.zeros((connections.rows.shape[0], 3), dtype=np.int8),
                properties=properties,
                out_residual=residual,
                out_blocks=blocks,
            )
            end_rows = np.array([0, n - 1], dtype=np.int32)
            assemble_boundary_faces(
                pairs=PAIRS,
                component_row=COMPONENT_ROW,
                has_oil=True,
                has_water=True,
                has_gas=False,
                inverse_reference_densities=INVERSE_REFERENCE_DENSITIES,
                surface_densities=np.ones((n, 3)),
                face_position=np.arange(2, dtype=np.int32),
                face_row=end_rows,
                face_transmissibility=np.full(2, 2.0 * interior_transmissibility),
                face_depth_difference=np.zeros(2),
                is_dirichlet=np.array([True, True]),
                pressure_values=np.array([low, high]),
                flux_values=np.zeros(2),
                flux_derivatives=np.zeros(2),
                flux_phase=np.full(2, NO_PHASE_TAG, dtype=np.int8),
                flux_surface=np.zeros(2, dtype=np.bool_),
                inflow_phase=np.full(2, WATER_PHASE_TAG, dtype=np.int8),
                diagonal_slot=pattern.diagonal_slot,
                properties=properties,
                out_residual=residual,
                out_blocks=blocks,
                out_inflow=np.zeros(3),
            )
            dense = np.zeros((n, n))
            for row in range(n):
                for slot in range(pattern.indptr[row], pattern.indptr[row + 1]):
                    dense[row, pattern.indices[slot]] = blocks[slot, 1, 0]
            return residual[:, 1], dense

        pressures = np.full(n, 0.5 * (low + high))
        for _ in range(3):
            residual, jacobian = assemble(pressures)
            pressures = pressures - np.linalg.solve(jacobian, residual)
        # Cell centres sit at (i + 0.5) / n of the way across, the faces at 0 and 1.
        expected = low + (high - low) * (np.arange(n) + 0.5) / n
        np.testing.assert_allclose(pressures, expected, rtol=1e-11)


class TestBoundaryInTheWorkspace:
    """The boundary faces of a real case reach the right rows with the right sign and size."""

    @staticmethod
    def assemble(workspace: SolverWorkspace) -> np.ndarray:
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        return workspace.system.residual.copy()

    def test_every_boundary_face_of_an_active_cell_is_listed(self) -> None:
        _, workspace = make_bounded_case(
            name="three_phase", sides={"west": ConstantPressureBoundary(pressure=3000.0)}
        )
        faces = workspace.topology.boundary_faces
        grid = workspace.inputs.reservoir_model.grid
        assert faces.get_count() == grid.n_boundary_faces
        assert len(np.unique(faces.position)) == faces.get_count()
        assert np.all(faces.transmissibility > 0.0)

    def test_a_productivity_index_face_adds_its_rate_to_its_own_rows_only(self) -> None:
        index = 0.05
        _, with_boundary = make_bounded_case(
            name="dead_oil_water",
            sides={
                "west": ProductivityIndexBoundary(
                    pressure_boundary=5000.0, productivity_index=index, phase=FluidPhase.WATER
                )
            },
        )
        _, _, closed = make_tiny_case(name="dead_oil_water")
        difference = self.assemble(with_boundary) - self.assemble(closed)
        faces = with_boundary.topology.boundary_faces
        boundary = with_boundary.boundary
        assert boundary is not None
        water = with_boundary.phase_system.component_row[1]
        expected = np.zeros_like(difference)
        for position, row in zip(faces.position, faces.row, strict=True):
            if boundary.flux_phase[position] < 0:
                continue
            rate = boundary.cache.flux_values[position]
            assert rate == pytest.approx(
                index * (5000.0 - with_boundary.properties.phase_pressures[row, 1]), rel=1e-12
            )
            xi = with_boundary.properties.partial_densities[row, 0]
            expected[row, water] -= (
                with_boundary.static.inverse_reference_densities[water] * rate * xi
            )
        assert np.abs(expected).max() > 0.0
        np.testing.assert_allclose(difference, expected, rtol=1e-9, atol=1e-12)

    def test_a_pressure_below_the_reservoir_drains_the_cells_beside_it(self) -> None:
        _, with_boundary = make_bounded_case(
            name="three_phase", sides={"west": ConstantPressureBoundary(pressure=1000.0)}
        )
        _, _, closed = make_tiny_case(name="three_phase")
        difference = self.assemble(with_boundary) - self.assemble(closed)
        faces = with_boundary.topology.boundary_faces
        assert with_boundary.boundary is not None
        prescribed = with_boundary.boundary.compiled.static_is_dirichlet[faces.position]
        assert prescribed.any()
        touched = np.unique(faces.row[prescribed])
        untouched = np.setdiff1d(np.arange(difference.shape[0]), touched)
        assert not difference[untouched].any()
        assert np.all(difference[touched][:, 0] > 0.0)

    def test_an_aquifer_above_the_reservoir_pressure_brings_water_in(self) -> None:
        _, with_boundary = make_bounded_case(
            name="dead_oil_water",
            sides={
                "west": FetkovichAquifer(
                    initial_pressure=9000.0,
                    aquifer_productivity_index=50.0,
                    initial_aquifer_water_volume=1e9,
                    aquifer_compressibility=3e-6,
                )
            },
        )
        _, _, closed = make_tiny_case(name="dead_oil_water")
        difference = self.assemble(with_boundary) - self.assemble(closed)
        water = with_boundary.phase_system.component_row[1]
        oil = with_boundary.phase_system.component_row[0]
        assert with_boundary.boundary is not None
        rates = with_boundary.boundary.cache.flux_values
        assert (rates > 0.0).sum() == with_boundary.boundary.compiled.aquifers.face_positions.size
        assert np.all(difference[:, water] <= 0.0)
        assert (difference[:, water] < 0.0).any()
        assert not difference[:, oil].any()


class TestAquiferCoupling:
    AQUIFER = FetkovichAquifer(
        initial_pressure=9000.0,
        aquifer_productivity_index=50.0,
        initial_aquifer_water_volume=1e9,
        aquifer_compressibility=3e-6,
    )

    @staticmethod
    def assemble_dense(workspace: SolverWorkspace) -> tuple[np.ndarray, np.ndarray]:
        from bores.solvers.linear.system import build_coupling_matrix, build_jacobian_matrix

        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        dense = build_jacobian_matrix(workspace=workspace).toarray()
        coupling = build_coupling_matrix(workspace=workspace)
        if coupling is not None:
            dense = dense + coupling.toarray()
        return workspace.system.residual.ravel().copy(), dense

    def test_the_jacobian_has_the_dependence_of_a_face_on_the_other_faces_of_its_aquifer(
        self,
    ) -> None:
        _, with_aquifer = make_bounded_case(name="dead_oil_water", sides={"west": self.AQUIFER})
        _, closed = make_bounded_case(name="dead_oil_water", sides={})
        base, jacobian = self.assemble_dense(with_aquifer)
        base_closed, jacobian_closed = self.assemble_dense(closed)
        n_variables = with_aquifer.state.x.shape[1]
        x = with_aquifer.state.x
        difference = jacobian - jacobian_closed
        columns = [(row, column) for row in range(x.shape[0]) for column in (0,)]
        compared = 0
        for row, column in columns:
            step = 1e-3 * abs(x[row, column])
            numeric = []
            for workspace, reference in ((with_aquifer, base), (closed, base_closed)):
                workspace.state.x[row, column] += step
                begin_step(workspace=workspace)
                assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
                numeric.append((workspace.system.residual.ravel() - reference) / step)
                workspace.state.x[row, column] -= step
            expected = numeric[0] - numeric[1]
            actual = difference[:, row * n_variables + column]
            np.testing.assert_allclose(
                actual, expected, atol=1e-3 * np.abs(difference).max(), rtol=1e-3
            )
            compared += int(np.abs(expected).max() > 1e-6 * np.abs(difference).max())
        assert compared > 1
        # The pressure of one face's cell moves its own equation and its neighbour's
        touched = [
            np.count_nonzero(np.abs(difference[:, row * n_variables]) > 0.0)
            for row in range(x.shape[0])
        ]
        assert max(touched) >= 2


class TestAquiferBorder:
    """The bordered form of the aquifers' coupling solves to what the dense form does."""

    @pytest.mark.parametrize("solver", ["direct", "bicgstab"])
    def test_the_update_equals_the_one_of_the_dense_coupling(
        self, solver: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import bores.solvers.linear.system as linear_system
        from bores.simulation.runspec.options.newton import NewtonOptions

        _, workspace = make_bounded_case(
            name="dead_oil_water", sides={"west": TestAquiferCoupling.AQUIFER}
        )
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        options = NewtonOptions(
            linear_solver=solver, linear_preconditioner="block_ilu0", linear_tolerance=1e-12
        )
        assert linear_system.get_aquifer_low_rank(workspace=workspace) is not None

        linear_system.solve_linear_system(workspace=workspace, newton_options=options)
        bordered = workspace.system.update.copy()
        monkeypatch.setattr(linear_system, "get_aquifer_low_rank", lambda **_: None)
        linear_system.solve_linear_system(workspace=workspace, newton_options=options)
        np.testing.assert_allclose(bordered, workspace.system.update, rtol=1e-8, atol=1e-10)


class TestAquiferLowRankJacobian:
    """The low-rank terms, with the block Jacobian, are the derivatives of the residual."""

    @staticmethod
    def get_operator(workspace: SolverWorkspace) -> np.ndarray:
        """The block Jacobian with the aquifers' coupling written from its low-rank terms."""
        from bores.solvers.linear.system import build_aquifer_border

        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        operator = dense_jacobian(workspace)
        terms = get_aquifer_low_rank(workspace=workspace)
        if terms is not None:
            border = build_aquifer_border(terms=terms, size=operator.shape[0])
            operator = (
                operator
                - border.diagonal.toarray()
                + border.u.toarray() @ np.diag(border.rate_derivatives) @ border.v.toarray().T
            )
        return operator

    @pytest.mark.parametrize("model", AQUIFER_MODELS)
    @pytest.mark.parametrize(
        ("name", "unknowns_with_a_dependence"),
        [("three_phase_capillary", 2), ("dead_oil_water", 1)],
        ids=["capillary", "no-capillary"],
    )
    def test_every_unknown_of_a_face_matches_finite_differences(
        self, model: str, name: str, unknowns_with_a_dependence: int
    ) -> None:
        sides = {
            "west": make_aquifer(model=model, initial_pressure=9000.0),
            "east": make_aquifer(model=model, initial_pressure=9100.0),
        }
        _, with_aquifers = make_bounded_case(name=name, sides=sides)
        _, closed = make_bounded_case(name=name, sides={})
        operator = self.get_operator(with_aquifers) - self.get_operator(closed)
        base = {}
        for key, workspace in (("with", with_aquifers), ("closed", closed)):
            begin_step(workspace=workspace)
            assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
            base[key] = workspace.system.residual.ravel().copy()

        n_variables = with_aquifers.state.x.shape[1]
        x = with_aquifers.state.x
        terms = get_aquifer_low_rank(workspace=with_aquifers)
        assert terms is not None
        face_rows = np.unique(terms.v_rows // n_variables)
        compared = 0
        for row in face_rows:
            for column in range(n_variables):
                if abs(x[row, column]) < 1e-3:
                    continue
                step = 1e-3 * abs(x[row, column])
                numeric = []
                for key, workspace in (("with", with_aquifers), ("closed", closed)):
                    workspace.state.x[row, column] += step
                    begin_step(workspace=workspace)
                    assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
                    numeric.append((workspace.system.residual.ravel() - base[key]) / step)
                    workspace.state.x[row, column] -= step
                expected = numeric[0] - numeric[1]
                actual = operator[:, row * n_variables + column]
                scale = max(
                    np.abs(expected).max(), np.abs(actual).max(), 1e-6 * np.abs(operator).max()
                )
                np.testing.assert_allclose(actual, expected, atol=2e-3 * scale, rtol=2e-3)
                compared += int(np.abs(actual).max() > 1e-6 * np.abs(operator).max())
        assert compared >= unknowns_with_a_dependence * len(face_rows)


class TestWholeJacobianWithWellsAndAquifers:
    """
    The block Jacobian with the cross entries of the wells and the aquifers' coupling is the
    derivative of the whole residual, the wells being solved at each iterate.

    The saturations are spread over the table so that no cell sits at a corner of a relative
    permeability curve, where a difference gives the mean of two slopes.
    """

    RELATIVE_TOLERANCE = 5e-4
    """Of the largest entry. The wells are solved to a tolerance, which a difference amplifies."""

    @staticmethod
    def get_matrix(workspace: SolverWorkspace) -> np.ndarray:
        from bores.solvers.linear.system import build_coupling_matrix

        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        coupling = build_coupling_matrix(workspace=workspace)
        assert coupling is not None
        return dense_jacobian(workspace) + coupling.toarray()

    @pytest.mark.parametrize("model", AQUIFER_MODELS)
    @pytest.mark.parametrize(
        "controls",
        [{}, {"producer_rate": 300.0, "injector_bhp": 4300.0}],
        ids=["deck", "rate-producer-bhp-injector"],
    )
    def test_every_entry_matches_central_differences(
        self, model: str, controls: dict[str, float]
    ) -> None:
        sides = {
            "west": make_aquifer(model=model, initial_pressure=4400.0, strength=0.1),
            "east": make_aquifer(model="fetkovich", initial_pressure=4450.0, strength=0.1),
        }
        _, workspace = make_bounded_case(
            name="layered_five_spot", sides=sides, with_wells=True, **controls
        )
        rng = np.random.default_rng(3)
        workspace.state.x[:, 1] = 0.25 + 0.5 * rng.random(workspace.state.x.shape[0])
        workspace.state.x[:, 0] += rng.uniform(-50.0, 50.0, workspace.state.x.shape[0])
        begin_step(workspace=workspace)
        analytic = self.get_matrix(workspace)
        blocks_only = dense_jacobian(workspace)
        start = workspace.state.x.copy()
        shape = start.shape

        def residual(x: np.ndarray) -> np.ndarray:
            upwind = workspace.upwind
            if upwind is not None:
                upwind.last[:] = 0
                upwind.flips[:] = 0
                upwind.frozen[:] = 0
            workspace.state.x[:] = x.reshape(shape)
            assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
            return workspace.system.residual.copy().ravel()

        numeric = np.zeros_like(analytic)
        for column in range(start.size):
            step = 1e-3 * (abs(start.ravel()[column]) if column % 2 == 0 else 0.2)
            plus, minus = start.ravel().copy(), start.ravel().copy()
            plus[column] += step
            minus[column] -= step
            numeric[:, column] = (residual(plus) - residual(minus)) / (2.0 * step)

        largest = np.abs(analytic).max()
        # The cross entries of the wells and the aquifers' coupling are what the blocks lack
        assert np.abs(analytic - blocks_only).max() > self.RELATIVE_TOLERANCE * largest
        np.testing.assert_allclose(
            analytic, numeric, rtol=0.0, atol=self.RELATIVE_TOLERANCE * largest
        )


class TestAquiferFaceShare:
    """What part of its flux each face of an aquifer gives to the phase the aquifer carries."""

    @staticmethod
    def select(*, initial_pressure: float):
        from bores.solvers.assembly.boundary import select_aquifer_faces

        _, workspace = make_bounded_case(
            name="three_phase_capillary",
            sides={"west": make_aquifer(model="fetkovich", initial_pressure=initial_pressure)},
        )
        begin_step(workspace=workspace)
        assemble_system(workspace=workspace, time_step_size=2.0, time=2.0)
        row_of_position = np.full(workspace.boundary.cache.flux_values.shape[0], -1)
        faces = workspace.topology.boundary_faces
        row_of_position[faces.position] = faces.row
        return workspace, select_aquifer_faces(
            workspace=workspace, aquifer=0, row_of_position=row_of_position
        )

    def test_fluid_entering_is_not_held_back_by_the_mobility_of_the_cell(self) -> None:
        _, selected = self.select(initial_pressure=9000.0)
        assert selected is not None
        assert (selected.rate > 0.0).all()
        np.testing.assert_array_equal(selected.share, 1.0)

    def test_fluid_leaving_takes_the_share_of_the_mobility_of_the_phase(self) -> None:
        workspace, selected = self.select(initial_pressure=100.0)
        assert selected is not None
        assert (selected.rate <= 0.0).all()
        properties = workspace.properties
        mobility = properties.relative_permeabilities / properties.viscosities
        expected = mobility[selected.rows, selected.phase] / mobility[selected.rows].sum(axis=1)
        np.testing.assert_allclose(selected.share, expected)
        assert (selected.share < 1.0).all()
