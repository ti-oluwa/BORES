"""Tests for the stream a producer's reversed connections take their fluid from."""

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.wells.base import FluidPhase
from bores.wells.compile import STOPPED_WELL_TAG, ProducerControlModeTag
from bores.wells.resolution.derivatives import (
    get_control_derivatives,
    solve_rate_derivatives_by_pressure,
)
from bores.wells.resolution.spec import ConnectionPressureMode, WellControlSpec
from bores.wells.workspace import STREAM_COMPONENTS
from tests.wells.factories import (
    CROSSFLOW,
    HYDRAULIC,
    NORMAL,
    SURFACE,
    WELLBORES,
    Well,
    assert_derivatives_match,
)


def solve_densely(
    *,
    count: int,
    dq_dpc: np.ndarray,
    dq_dx_direct: np.ndarray,
    dq_dqg: np.ndarray,
    dq_dstream: np.ndarray,
    dstream_dq: np.ndarray,
    dstream_dx: np.ndarray,
    dpc_dq: np.ndarray,
    dpc_dx: np.ndarray,
    dpc_dbhp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Solves the rate derivatives in the three rates of every connection, the system the reduced
    solve is a rearrangement of, without folding anything: the rates are the unknowns, and the
    stream and the pressures follow from them.
    """
    size = 3 * count
    system = np.eye(size)
    to_cells = np.zeros((size, size + 1))
    for i in range(count):
        for a in range(3):
            row = 3 * i + a
            system[row, 3 * i + 2] -= dq_dqg[i, a]
            for j in range(count):
                for b in range(3):
                    system[row, 3 * j + b] -= dq_dpc[i, a] * dpc_dq[i, 3 * j + b]
                    for c in range(STREAM_COMPONENTS):
                        system[row, 3 * j + b] -= dq_dstream[i, a, c] * dstream_dq[j, c, b]
                for v in range(3):
                    to_cells[row, 3 * j + v] += dq_dpc[i, a] * dpc_dx[i, 3 * j + v]
                    for c in range(STREAM_COMPONENTS):
                        to_cells[row, 3 * j + v] += dq_dstream[i, a, c] * dstream_dx[j, c, v]
            for v in range(3):
                to_cells[row, 3 * i + v] += dq_dx_direct[i, a, v]
            to_cells[row, size] = dq_dpc[i, a] * dpc_dbhp[i]
    solution = np.linalg.solve(system, to_cells)
    return solution[:, :size], solution[:, size]


def make_random_inputs(
    *, count: int, reversed_rows: list[int], seed: int, uniform: bool, non_darcy: bool
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    forward = np.array([row not in reversed_rows for row in range(count)])
    dq_dstream = (
        rng.normal(size=(count, 3, STREAM_COMPONENTS))
        * np.isin(np.arange(count), reversed_rows)[:, None, None]
    )
    dstream_dq = rng.normal(size=(count, STREAM_COMPONENTS, 3)) * forward[:, None, None]
    dstream_dx = rng.normal(size=(count, STREAM_COMPONENTS, 3)) * forward[:, None, None]
    dq_dpc = -np.abs(rng.normal(size=(count, 3))) * 50.0
    dq_dx_direct = rng.normal(size=(count, 3, 3)) * 50.0
    dq_dqg = 0.2 * rng.normal(size=(count, 3)) * non_darcy
    if uniform:
        dpc_dq = np.zeros((count, 3 * count))
        dpc_dx = np.zeros((count, 3 * count))
        dpc_dbhp = np.ones(count)
    else:
        dpc_dq = 1e-3 * rng.normal(size=(count, 3 * count))
        dpc_dx = 1e-2 * rng.normal(size=(count, 3 * count))
        dpc_dbhp = 1.0 + 0.1 * rng.normal(size=count)
    return dict(
        dq_dpc=dq_dpc,
        dq_dx_direct=dq_dx_direct,
        dq_dqg=dq_dqg,
        dq_dstream=dq_dstream,
        dstream_dq=dstream_dq,
        dstream_dx=dstream_dx,
        dpc_dq=dpc_dq,
        dpc_dx=dpc_dx,
        dpc_dbhp=dpc_dbhp,
    )


class TestReducedSolveOnTheStream:
    """The solve in the connection pressures equals the one in every connection's rates."""

    @pytest.mark.parametrize("count", [2, 3, 6, 11])
    @pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "walked"])
    @pytest.mark.parametrize("non_darcy", [False, True], ids=["darcy", "non_darcy"])
    @pytest.mark.parametrize("seed", [0, 1])
    def test_the_derivatives_equal_the_dense_solution_to_ten_digits(
        self, count: int, uniform: bool, non_darcy: bool, seed: int
    ) -> None:
        reversed_rows = [row for row in range(count) if row % 2 == 1]
        inputs = make_random_inputs(
            count=count,
            reversed_rows=reversed_rows,
            seed=seed,
            uniform=uniform,
            non_darcy=non_darcy,
        )
        expected_dx, expected_dbhp = solve_densely(count=count, **inputs)

        size = 3 * count
        dq_dx = np.full(size * size, np.nan)
        dq_dbhp = np.full(size, np.nan)
        solve_rate_derivatives_by_pressure(
            count=count,
            stream_count=len(reversed_rows),
            dq_dpc_buffer=inputs["dq_dpc"].ravel().copy(),
            dq_dx_direct_buffer=inputs["dq_dx_direct"].ravel().copy(),
            dq_dqg_buffer=inputs["dq_dqg"].ravel().copy(),
            dq_dstream_buffer=inputs["dq_dstream"].ravel().copy(),
            dstream_dq_buffer=inputs["dstream_dq"].ravel().copy(),
            dstream_dx_buffer=inputs["dstream_dx"].ravel().copy(),
            dpc_dq_buffer=inputs["dpc_dq"].ravel().copy(),
            dpc_dx_buffer=inputs["dpc_dx"].ravel().copy(),
            dpc_dbhp=inputs["dpc_dbhp"].copy(),
            stream_dpc_buffer=np.full(STREAM_COMPONENTS * count, np.nan),
            stream_dcells_buffer=np.full(STREAM_COMPONENTS * size, np.nan),
            stream_total_buffer=np.full(STREAM_COMPONENTS * (size + 1), np.nan),
            system_buffer=np.full(size * size, np.nan),
            right_hand_side_buffer=np.full(size * (size + 1), np.nan),
            dq_dx_buffer=dq_dx,
            dq_dbhp=dq_dbhp,
        )
        scale = np.abs(expected_dx).max()
        np.testing.assert_allclose(
            dq_dx.reshape(size, size), expected_dx, rtol=1e-10, atol=1e-10 * scale
        )
        np.testing.assert_allclose(
            dq_dbhp, expected_dbhp, rtol=1e-10, atol=1e-10 * np.abs(expected_dbhp).max()
        )

    @pytest.mark.parametrize("uniform", [True, False], ids=["uniform", "walked"])
    def test_with_no_connection_on_the_stream_the_system_is_that_of_the_connections(
        self, uniform: bool
    ) -> None:
        count = 4
        inputs = make_random_inputs(
            count=count, reversed_rows=[], seed=3, uniform=uniform, non_darcy=True
        )
        expected_dx, expected_dbhp = solve_densely(count=count, **inputs)
        size = 3 * count
        dq_dx = np.full(size * size, np.nan)
        dq_dbhp = np.full(size, np.nan)
        solve_rate_derivatives_by_pressure(
            count=count,
            stream_count=0,
            dq_dpc_buffer=inputs["dq_dpc"].ravel().copy(),
            dq_dx_direct_buffer=inputs["dq_dx_direct"].ravel().copy(),
            dq_dqg_buffer=inputs["dq_dqg"].ravel().copy(),
            dq_dstream_buffer=inputs["dq_dstream"].ravel().copy(),
            dstream_dq_buffer=inputs["dstream_dq"].ravel().copy(),
            dstream_dx_buffer=inputs["dstream_dx"].ravel().copy(),
            dpc_dq_buffer=inputs["dpc_dq"].ravel().copy(),
            dpc_dx_buffer=inputs["dpc_dx"].ravel().copy(),
            dpc_dbhp=inputs["dpc_dbhp"].copy(),
            stream_dpc_buffer=np.full(STREAM_COMPONENTS * count, np.nan),
            stream_dcells_buffer=np.full(STREAM_COMPONENTS * size, np.nan),
            stream_total_buffer=np.full(STREAM_COMPONENTS * (size + 1), np.nan),
            system_buffer=np.full(size * size, np.nan),
            right_hand_side_buffer=np.full(size * (size + 1), np.nan),
            dq_dx_buffer=dq_dx,
            dq_dbhp=dq_dbhp,
        )
        np.testing.assert_allclose(
            dq_dx.reshape(size, size),
            expected_dx,
            rtol=1e-10,
            atol=1e-10 * np.abs(expected_dx).max(),
        )
        np.testing.assert_allclose(
            dq_dbhp, expected_dbhp, rtol=1e-10, atol=1e-10 * np.abs(expected_dbhp).max()
        )


class TestStoppedProducer:
    """A producer held to nothing returns every component it takes in, so it nets zero at the surface."""

    @staticmethod
    def resolve_stopped(**options: object) -> Well:
        well = Well(kind="producer", bhp=1500.0, **options)
        well.system.controls.control_modes[0] = ProducerControlModeTag.OIL_RATE
        well.system.controls.target_rates[0] = 0.0
        well.resolve(*CROSSFLOW, derivatives=True)
        return well

    @pytest.mark.parametrize("correlation", [None, *sorted(WELLBORES)])
    def test_no_component_leaves_the_well(self, correlation: str | None) -> None:
        options: dict[str, object] = {}
        if correlation is not None:
            options = dict(
                mode=HYDRAULIC, tubing=WELLBORES[correlation](tubing_inner_diameter=0.25)
            )
        well = self.resolve_stopped(**options)
        workspace = well.workspace
        rates, surface = well.get_rates(CROSSFLOW)
        assert (rates < 0.0).any(), "a connection takes fluid back"
        assert (rates > 0.0).any(), "a connection gives fluid"
        scale = np.abs(surface).sum(axis=0)
        net = np.array([
            workspace.surface_oil_rates[0],
            workspace.surface_water_rates[0],
            workspace.surface_gas_rates[0],
        ])
        np.testing.assert_allclose(net, 0.0, atol=1e-5 * scale.max())
        np.testing.assert_allclose(surface.sum(axis=0), 0.0, atol=1e-5 * scale.max())

    def test_its_control_quantity_is_the_surface_total_of_every_phase(self) -> None:
        well = self.resolve_stopped()
        quantity = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert quantity.quantity == "surface_rate"


class TestStoppedInjector:
    """A stopped injector returns what it injected, and nothing of the formation leaves it."""

    @staticmethod
    def resolve_stopped(*, injected: FluidPhase) -> Well:
        well = Well(kind="injector", bhp=4000.0, injected=injected)
        well.system.open_statuses[0] = STOPPED_WELL_TAG
        well.resolve(*CROSSFLOW, derivatives=True)
        return well

    @pytest.mark.parametrize("injected", [FluidPhase.WATER, FluidPhase.GAS])
    def test_only_the_injected_phase_enters_or_leaves_it(self, injected: FluidPhase) -> None:
        well = self.resolve_stopped(injected=injected)
        workspace = well.workspace
        rates = np.stack(
            [
                workspace.connection_oil_rates,
                workspace.connection_water_rates,
                workspace.connection_gas_rates,
            ],
            axis=1,
        )
        column = {FluidPhase.WATER: 1, FluidPhase.GAS: 2}[injected]
        others = np.delete(rates, column, axis=1)
        np.testing.assert_array_equal(others, 0.0)
        assert (rates[:, column] > 0.0).any() and (rates[:, column] < 0.0).any()
        np.testing.assert_allclose(rates[:, column].sum(), 0.0, atol=1e-5 * np.abs(rates).sum())
        assert workspace.surface_oil_rates[0] == 0.0
        _, surface = well.get_rates(CROSSFLOW)
        np.testing.assert_array_equal(np.delete(surface, column, axis=1), 0.0)

    def test_its_bottom_hole_pressure_follows_the_cells_as_its_control_row_says(self) -> None:
        well = self.resolve_stopped(injected=FluidPhase.WATER)
        row = get_control_derivatives(
            compiled_system=well.system, workspace=well.workspace, well_row=0
        )
        assert row.quantity == "reservoir_rate"
        response = -np.asarray(row.dr_dx)[:, 0] / row.dr_dbhp
        assert np.abs(response).max() > 0.1
        pressures, water, gas = CROSSFLOW
        for cell in range(well.n):
            solved = []
            for shift in (-0.5, 0.5):
                shifted = list(pressures)
                shifted[cell] += shift
                well.resolve(shifted, water, gas)
                solved.append(float(well.workspace.bhps[0]))
            assert (solved[1] - solved[0]) == pytest.approx(response[cell], rel=2e-3, abs=1e-3)


class TestHeldHeads:
    """A well whose connection heads are held applies its reference pressure at every connection."""

    def test_the_mode_cannot_be_asked_for_by_a_case(self) -> None:
        spec = WellControlSpec(connection_pressure_mode=ConnectionPressureMode.HELD_HEADS)
        with pytest.raises(ValidationError, match="HELD_HEADS"):
            spec.validate()

    @pytest.mark.parametrize("correlation", sorted(WELLBORES))
    def test_a_well_with_a_wellbore_model_has_the_same_pressure_at_every_connection(
        self, correlation: str
    ) -> None:
        well = Well(
            kind="producer",
            bhp=1500.0,
            mode=ConnectionPressureMode.HELD_HEADS,
            tubing=WELLBORES[correlation](tubing_inner_diameter=0.25),
            surface_sample=SURFACE,
        )
        well.resolve(*NORMAL)
        np.testing.assert_array_equal(well.workspace.connection_pressures, 1500.0)

    @pytest.mark.parametrize("correlation", sorted(WELLBORES))
    def test_a_well_held_to_a_tubing_head_pressure_meets_it_through_its_model(
        self, correlation: str
    ) -> None:
        well = Well(
            kind="producer",
            bhp=1500.0,
            mode=ConnectionPressureMode.HELD_HEADS,
            tubing=WELLBORES[correlation](tubing_inner_diameter=0.25),
            surface_sample=SURFACE,
        )
        well.system.controls.control_modes[0] = ProducerControlModeTag.THP
        well.system.controls.target_thps[0] = 700.0
        well.resolve(*NORMAL)
        assert well.workspace.thps[0] == pytest.approx(700.0, rel=1e-3)
        np.testing.assert_array_equal(well.workspace.connection_pressures, well.workspace.bhps[0])


class TestOpenInjectorWithAReversedConnection:
    """An injector that takes back from a connection takes back the phase it injects, and nothing else."""

    @pytest.mark.parametrize("injected", [FluidPhase.WATER, FluidPhase.GAS])
    def test_only_the_injected_phase_is_taken_back_and_no_oil_reaches_the_surface(
        self, injected: FluidPhase
    ) -> None:
        well = Well(kind="injector", bhp=2000.0, injected=injected)
        well.resolve(*CROSSFLOW)
        rates, surface = well.get_rates(CROSSFLOW)
        column = {FluidPhase.WATER: 1, FluidPhase.GAS: 2}[injected]
        assert (rates[:, column] < 0.0).any(), "a connection takes the phase back"
        assert (rates[:, column] > 0.0).any(), "a connection takes it in"
        np.testing.assert_array_equal(np.delete(rates, column, axis=1), 0.0)
        np.testing.assert_array_equal(np.delete(surface, column, axis=1), 0.0)
        assert well.workspace.surface_oil_rates[0] == 0.0

    @pytest.mark.parametrize("injected", [FluidPhase.WATER, FluidPhase.GAS])
    def test_the_derivatives_match_finite_differences(self, injected: FluidPhase) -> None:
        well = Well(kind="injector", bhp=2000.0, injected=injected)
        assert_derivatives_match(well, CROSSFLOW, 2000.0)


class TestReversedSplitFallback:
    """Where the stream cannot be split at a cell, the split follows the forward volumes, and so do its derivatives."""

    @staticmethod
    def use_cells_that_cannot_hold_the_stream(monkeypatch: pytest.MonkeyPatch) -> None:
        from tests.wells import factories

        real = factories.get_properties

        def get_properties(pressure, water_saturation, gas_saturation):  # type: ignore[no-untyped-def]
            values, derivatives = real(pressure, water_saturation, gas_saturation)
            if pressure < 3000.0:
                # A solution gas so large that no stream holds it at these cells
                values = {**values, "rs": values["rs"] + 8000.0}
            return values, derivatives

        monkeypatch.setattr(factories, "get_properties", get_properties)

    def test_the_connection_takes_back_the_forward_volume_fractions(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.use_cells_that_cannot_hold_the_stream(monkeypatch)
        well = Well(kind="producer", bhp=3000.0)
        well.resolve(*CROSSFLOW)
        rates, _ = well.get_rates(CROSSFLOW)
        forward = rates[2]
        assert (forward > 0.0).all()
        for connection in (0, 1):
            np.testing.assert_allclose(
                rates[connection] / rates[connection].sum(),
                forward / forward.sum(),
                rtol=1e-9,
            )

    def test_the_derivatives_match_finite_differences(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.use_cells_that_cannot_hold_the_stream(monkeypatch)
        well = Well(kind="producer", bhp=3000.0)
        assert_derivatives_match(well, CROSSFLOW, 3000.0)
