"""Tests for `bores.reservoir.state` and `bores.reservoir.workspace`."""

import typing
import warnings

import numpy as np
import pytest

from bores.deck import DeckFile
from bores.errors import ValidationError
from bores.grids.factories.cartesian import make_cartesian_grid
from bores.reservoir.state import (
    DEFAULT_DATAFRAME_FIELDS,
    HYSTERESIS_DATAFRAME_FIELDS,
    STORED_DATAFRAME_FIELDS,
    Hysteresis,
    ReservoirState,
    advance_phase_hysteresis,
    as_dataframe,
)
from bores.reservoir.workspace import HysteresisWorkspace
from bores.simulation.case.base import SimulationCase
from bores.types import Number, UnitSystem
from tests.factories import N_CELLS, SPE1_DECK, as_columns, make_grid, make_reservoir_state

WATER_PATH = [0.5, 0.3, 0.2, 0.35, 0.5, 0.4]

GAS_PATH = [0.10, 0.25, 0.40, 0.30, 0.20, 0.30, 0.45]


def _walk(
    *,
    water_path: list[Number],
    gas_path: list[Number],
    water_imbibition_when_increasing: bool,
    gas_imbibition_when_increasing: bool,
) -> list[Hysteresis]:
    state = Hysteresis.from_saturation(
        water_saturation=np.array([water_path[0]]),
        gas_saturation=np.array([gas_path[0]]),
    )
    history = []
    for step in range(1, len(gas_path)):
        state = state.advance(
            water_saturation=np.array([water_path[step]]),
            gas_saturation=np.array([gas_path[step]]),
            previous_water_saturation=np.array([water_path[step - 1]]),
            previous_gas_saturation=np.array([gas_path[step - 1]]),
            water_imbibition_when_increasing=water_imbibition_when_increasing,
            gas_imbibition_when_increasing=gas_imbibition_when_increasing,
        )
        history.append(state)
    return history


ARRAYS = [
    "vaporized_oil_gas_ratio",
    "gas_dew_point_pressure",
    "gas_solubility_in_water",
    "water_bubble_point_pressure",
    "oil_mass",
    "water_mass",
    "free_gas_mass",
    "dissolved_gas_mass_in_oil",
    "dissolved_gas_mass_in_water",
    "vaporized_oil_mass_in_gas",
]


@pytest.fixture(scope="module")
def state() -> ReservoirState:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(
            DeckFile(str(SPE1_DECK), encoding="utf-8"), temperature=200.0
        )
    return case.initial_state


class TestHysteresisTracking:
    """The saturation history that feeds the hysteresis scanning curves."""

    def test_non_wetting_gas_imbibes_while_it_falls_from_its_peak(self) -> None:
        history = _walk(
            water_path=[0.2] * len(GAS_PATH),
            gas_path=GAS_PATH,
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert [bool(state.gas_imbibition_flag[0]) for state in history] == [
            False,
            False,
            True,
            True,
            False,
            False,
        ]
        assert [float(state.max_gas_saturation[0]) for state in history] == pytest.approx([
            0.25,
            0.40,
            0.40,
            0.40,
            0.40,
            0.45,
        ])
        # The reversal is the peak, which is what Land turns into trapped gas.
        assert [float(state.gas_reversal_saturation[0]) for state in history] == pytest.approx([
            0.25,
            0.40,
            0.40,
            0.40,
            0.40,
            0.45,
        ])

    def test_wetting_water_imbibes_while_it_rises_from_its_minimum(self) -> None:
        history = _walk(
            water_path=WATER_PATH,
            gas_path=[0.1] * len(WATER_PATH),
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert [bool(state.water_imbibition_flag[0]) for state in history] == [
            False,
            False,
            True,
            True,
            False,
        ]
        assert [float(state.water_reversal_saturation[0]) for state in history] == pytest.approx([
            0.5,
            0.5,
            0.2,
            0.2,
            0.5,
        ])
        assert [float(state.max_water_saturation[0]) for state in history] == pytest.approx([
            0.5,
            0.5,
            0.5,
            0.5,
            0.5,
        ])

    def test_a_change_inside_the_tolerance_does_not_flip_the_regime(self) -> None:
        state = Hysteresis.from_saturation(
            water_saturation=np.array([0.2]), gas_saturation=np.array([0.3])
        )
        wobbled = state.advance(
            water_saturation=np.array([0.2]),
            gas_saturation=np.array([0.3 - 1e-12]),
            previous_water_saturation=np.array([0.2]),
            previous_gas_saturation=np.array([0.3]),
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
            tolerance=1e-6,
        )
        assert not wobbled.gas_imbibition_flag[0]

    def test_each_cell_is_tracked_on_its_own(self) -> None:
        previous = np.array([0.1, 0.4, 0.4])
        new = np.array([0.3, 0.3, 0.4])
        flag = np.zeros(3, dtype=bool)
        maximum = previous.copy()
        reversal = previous.copy()
        new_max, new_flag, new_reversal = advance_phase_hysteresis(
            new_saturation=new,
            previous_saturation=previous,
            max_saturation=maximum,
            imbibition_flag=flag,
            reversal_saturation=reversal,
            imbibition_when_increasing=False,
        )
        np.testing.assert_array_equal(new_flag, [False, True, False])
        np.testing.assert_allclose(new_max, [0.3, 0.4, 0.4])
        np.testing.assert_allclose(new_reversal, [0.3, 0.4, 0.4])

    def test_the_workspace_updates_in_place_and_matches_the_immutable_state(self) -> None:
        rng = np.random.default_rng(7)
        shape = (3, 4)
        water = rng.uniform(0.2, 0.6, shape)
        gas = rng.uniform(0.0, 0.3, shape)
        state = Hysteresis.from_saturation(water_saturation=water, gas_saturation=gas)
        workspace = HysteresisWorkspace.from_state(state)
        arrays = (
            workspace.max_water_saturation,
            workspace.max_gas_saturation,
            workspace.water_imbibition_flag,
            workspace.gas_imbibition_flag,
            workspace.water_reversal_saturation,
            workspace.gas_reversal_saturation,
        )
        previous_water, previous_gas = water, gas
        for _ in range(6):
            new_water = np.clip(previous_water + rng.normal(0.0, 0.05, shape), 0.0, 1.0)
            new_gas = np.clip(previous_gas + rng.normal(0.0, 0.05, shape), 0.0, 1.0)
            arguments = dict(
                water_saturation=new_water,
                gas_saturation=new_gas,
                previous_water_saturation=previous_water,
                previous_gas_saturation=previous_gas,
                water_imbibition_when_increasing=True,
                gas_imbibition_when_increasing=False,
            )
            state = state.advance(**arguments)
            workspace.update(**arguments)
            previous_water, previous_gas = new_water, new_gas

        snapshot = workspace.snapshot()
        for name in (
            "max_water_saturation",
            "max_gas_saturation",
            "min_water_saturation",
            "min_gas_saturation",
            "water_imbibition_flag",
            "gas_imbibition_flag",
            "water_reversal_saturation",
            "gas_reversal_saturation",
        ):
            np.testing.assert_array_equal(getattr(snapshot, name), getattr(state, name))
        assert all(
            before is after
            for before, after in zip(
                arrays,
                (
                    workspace.max_water_saturation,
                    workspace.max_gas_saturation,
                    workspace.water_imbibition_flag,
                    workspace.gas_imbibition_flag,
                    workspace.water_reversal_saturation,
                    workspace.gas_reversal_saturation,
                ),
                strict=True,
            )
        )

    def test_an_output_that_cannot_be_written_in_place_is_rejected(self) -> None:
        saturation = np.full(4, 0.3)
        with pytest.raises(ValidationError):
            advance_phase_hysteresis(
                new_saturation=saturation,
                previous_saturation=saturation,
                max_saturation=saturation,
                imbibition_flag=np.zeros(4, dtype=bool),
                reversal_saturation=saturation,
                imbibition_when_increasing=False,
                out_max_saturation=np.zeros(8)[::2],
            )

    def test_the_historical_minimum_water_saturation_only_ever_falls(self) -> None:
        history = _walk(
            water_path=WATER_PATH,
            gas_path=[0.1] * len(WATER_PATH),
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert [float(state.min_water_saturation[0]) for state in history] == pytest.approx([
            0.3,
            0.2,
            0.2,
            0.2,
            0.2,
        ])

    def test_the_minimum_starts_at_the_initial_water_saturation(self) -> None:
        state = Hysteresis.from_saturation(
            water_saturation=np.array([0.4, 0.6]), gas_saturation=np.array([0.0, 0.1])
        )
        np.testing.assert_allclose(state.min_water_saturation, [0.4, 0.6])

    def test_the_workspace_snapshot_carries_the_minimum(self) -> None:
        state = Hysteresis.from_saturation(
            water_saturation=np.array([0.5, 0.5]), gas_saturation=np.array([0.1, 0.1])
        )
        workspace = HysteresisWorkspace.from_state(state)
        workspace.update(
            water_saturation=np.array([0.3, 0.6]),
            gas_saturation=np.array([0.1, 0.1]),
            previous_water_saturation=np.array([0.5, 0.5]),
            previous_gas_saturation=np.array([0.1, 0.1]),
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        np.testing.assert_allclose(workspace.snapshot().min_water_saturation, [0.3, 0.5])

    def test_the_minimum_and_where_it_is_written_must_be_given_together(self) -> None:
        saturation = np.full(4, 0.3)
        arguments = dict(
            new_saturation=saturation,
            previous_saturation=saturation,
            max_saturation=saturation,
            imbibition_flag=np.zeros(4, dtype=bool),
            reversal_saturation=saturation,
            imbibition_when_increasing=True,
        )
        with pytest.raises(ValidationError):
            advance_phase_hysteresis(**arguments, min_saturation=saturation)
        with pytest.raises(ValidationError):
            advance_phase_hysteresis(**arguments, out_min_saturation=np.empty(4))

    def test_the_historical_minimum_gas_saturation_only_ever_falls(self) -> None:
        history = _walk(
            water_path=[0.2] * len(GAS_PATH),
            gas_path=GAS_PATH,
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert [float(state.min_gas_saturation[0]) for state in history] == pytest.approx([
            0.10,
            0.10,
            0.10,
            0.10,
            0.10,
            0.10,
        ])
        falling = _walk(
            water_path=[0.2] * 5,
            gas_path=[0.4, 0.3, 0.2, 0.25, 0.1],
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert [float(state.min_gas_saturation[0]) for state in falling] == pytest.approx([
            0.3,
            0.2,
            0.2,
            0.1,
        ])

    def test_the_workspace_tracks_the_minimum_gas_saturation_in_place(self) -> None:
        state = Hysteresis.from_saturation(
            water_saturation=np.array([0.5, 0.5]), gas_saturation=np.array([0.3, 0.3])
        )
        np.testing.assert_allclose(state.min_gas_saturation, [0.3, 0.3])
        workspace = HysteresisWorkspace.from_state(state)
        array = workspace.min_gas_saturation
        workspace.update(
            water_saturation=np.array([0.5, 0.5]),
            gas_saturation=np.array([0.1, 0.4]),
            previous_water_saturation=np.array([0.5, 0.5]),
            previous_gas_saturation=np.array([0.3, 0.3]),
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert workspace.min_gas_saturation is array
        np.testing.assert_allclose(workspace.snapshot().min_gas_saturation, [0.1, 0.3])

    def test_a_wetting_phase_that_turns_back_before_its_peak_reverses_where_it_turned(
        self,
    ) -> None:
        # Water falls to 0.2, climbs to 0.6 (its peak), falls to 0.35, climbs to 0.5, then falls again.
        water_path = [0.5, 0.2, 0.6, 0.35, 0.5, 0.45]
        history = _walk(
            water_path=water_path,
            gas_path=[0.1] * len(water_path),
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        flags = [bool(state.water_imbibition_flag[0]) for state in history]
        reversals = [float(state.water_reversal_saturation[0]) for state in history]
        assert flags == [False, True, False, True, False]
        # Turning to imbibition: where it had fallen to. Turning to drainage: where it had climbed to,
        # not the historical maximum of 0.6.
        assert reversals == pytest.approx([0.5, 0.2, 0.6, 0.35, 0.5])
        assert float(history[-1].max_water_saturation[0]) == pytest.approx(0.6)


@pytest.mark.integration
class TestValidate:
    """`ReservoirState.validate` covers every array of the state."""

    def test_a_state_built_from_a_deck_is_valid(self, state: ReservoirState) -> None:
        state.validate()

    @pytest.mark.parametrize("name", ARRAYS)
    def test_a_non_finite_value_is_rejected(self, state: ReservoirState, name: str) -> None:
        broken = np.array(getattr(state, name), copy=True)
        broken[0] = np.nan
        with pytest.raises(ValidationError, match=name):
            state.evolve(**{name: broken}).validate()

    @pytest.mark.parametrize("name", ARRAYS)
    def test_a_negative_value_is_rejected(self, state: ReservoirState, name: str) -> None:
        broken = np.array(getattr(state, name), copy=True)
        broken[0] = -1.0
        with pytest.raises(ValidationError, match=f"{name}.*negative"):
            state.evolve(**{name: broken}).validate()


class TestVaporizedWaterInTheState:
    """A state whose gas carries water reports it."""

    @staticmethod
    def with_vapor() -> ReservoirState:
        base = make_reservoir_state()
        return base.evolve(
            vaporized_water_gas_ratio=np.full(N_CELLS, 2e-5),
            vaporized_water_mass_in_gas=np.full(N_CELLS, 3.0),
        )

    def test_the_total_water_mass_counts_the_vapor(self) -> None:
        state = self.with_vapor()
        np.testing.assert_allclose(state.total_water_mass, state.water_mass + 3.0)

    def test_the_total_water_mass_of_a_state_without_vapor_is_its_water_mass(self) -> None:
        state = make_reservoir_state()
        np.testing.assert_array_equal(state.total_water_mass, state.water_mass)

    def test_the_vapor_fields_survive_a_round_trip(self) -> None:
        state = self.with_vapor()
        loaded = ReservoirState.load(state.dump())
        np.testing.assert_array_equal(loaded.vaporized_water_gas_ratio, 2e-5)
        np.testing.assert_array_equal(loaded.vaporized_water_mass_in_gas, 3.0)

    def test_converting_units_scales_the_vapor_fields(self) -> None:
        state = self.with_vapor()
        converted = state.convert(UnitSystem.METRIC)
        assert not np.allclose(converted.vaporized_water_mass_in_gas, 3.0)
        back = converted.convert(UnitSystem.FIELD)
        np.testing.assert_allclose(back.vaporized_water_gas_ratio, 2e-5, rtol=1e-12)
        np.testing.assert_allclose(back.vaporized_water_mass_in_gas, 3.0, rtol=1e-12)

    def test_a_negative_vapor_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match=r"vaporized_water_gas_ratio.*negative"):
            self.with_vapor().evolve(vaporized_water_gas_ratio=np.full(N_CELLS, -1.0)).validate()


class TestAsDataframe:
    """`ReservoirState.as_dataframe` and `as_dataframe`."""

    def test_a_single_state_has_a_row_for_each_cell_and_no_label(self, backend: str) -> None:
        state = make_reservoir_state()
        columns = as_columns(as_dataframe(state, backend=backend))
        assert list(columns) == ["cell_index", *DEFAULT_DATAFRAME_FIELDS]
        assert columns["cell_index"] == list(range(N_CELLS))
        assert columns["pressure"] == state.pressure.tolist()
        assert columns["water_saturation"] == pytest.approx(state.water_saturation.tolist())

    def test_several_states_stack_in_order_with_a_snapshot_label(self, backend: str) -> None:
        first, second = make_reservoir_state(), make_reservoir_state(shift=-100.0)
        columns = as_columns(as_dataframe([first, second], backend=backend))
        assert columns["snapshot"] == [0] * N_CELLS + [1] * N_CELLS
        assert columns["cell_index"] == list(range(N_CELLS)) * 2
        assert columns["pressure"] == first.pressure.tolist() + second.pressure.tolist()

    def test_times_replace_the_snapshot_label(self, backend: str) -> None:
        states = [make_reservoir_state(), make_reservoir_state(shift=-1.0)]
        columns = as_columns(as_dataframe(states, backend=backend, times=[0.0, 30.0]))
        assert "snapshot" not in columns
        assert columns["time"] == [0.0] * N_CELLS + [30.0] * N_CELLS
        single = as_columns(as_dataframe(states[0], backend=backend, times=5.0))
        assert single["time"] == [5.0] * N_CELLS

    def test_a_generator_of_states_is_accepted(self, backend: str) -> None:
        states = (make_reservoir_state(shift=float(i)) for i in range(3))
        assert as_dataframe(states, backend=backend).shape[0] == 3 * N_CELLS

    def test_fields_choose_the_columns_and_include_derived_ones(self, backend: str) -> None:
        state = make_reservoir_state()
        columns = as_columns(
            as_dataframe(state, backend=backend, fields=["total_gas_mass", "pressure"])
        )
        assert list(columns) == ["cell_index", "total_gas_mass", "pressure"]
        assert columns["total_gas_mass"] == state.total_gas_mass.tolist()

    def test_all_fields_leave_out_those_without_values(self, backend: str) -> None:
        columns = as_columns(as_dataframe(make_reservoir_state(), backend=backend, fields="all"))
        assert "solvent_concentration" not in columns
        assert "pressure" in columns and "oil_mass" in columns
        assert not set(HYSTERESIS_DATAFRAME_FIELDS) & set(columns)

    def test_cells_by_index_and_by_mask(self, backend: str) -> None:
        state = make_reservoir_state()
        by_index = as_columns(as_dataframe(state, backend=backend, cells=[5, 2]))
        assert by_index["cell_index"] == [5, 2]
        assert by_index["pressure"] == [state.pressure[5], state.pressure[2]]
        mask = np.zeros(N_CELLS, dtype=bool)
        mask[[1, 2]] = True
        assert as_columns(as_dataframe(state, backend=backend, cells=mask))["cell_index"] == [1, 2]

    def test_grid_adds_ijk_and_optionally_centroids(self, backend: str) -> None:
        grid = make_grid()
        columns = as_columns(
            as_dataframe(make_reservoir_state(), backend=backend, grid=grid, centroids=True)
        )
        assert list(columns)[:8] == ["cell_index", "i", "j", "k", "x", "y", "z", "pressure"]
        for cell in range(N_CELLS):
            assert (columns["i"][cell], columns["j"][cell], columns["k"][cell]) == grid.ijk_index(
                cell
            )
            assert [columns["x"][cell], columns["y"][cell], columns["z"][cell]] == pytest.approx(
                grid.cell_centroids[cell].tolist()
            )

    def test_grid_columns_repeat_for_every_stacked_state(self, backend: str) -> None:
        states = [make_reservoir_state(), make_reservoir_state(shift=1.0)]
        columns = as_columns(
            as_dataframe(states, backend=backend, grid=make_grid(), cells=[0, 11])
        )
        assert columns["cell_index"] == [0, 11, 0, 11]
        assert columns["k"] == [0, 1, 0, 1]

    def test_units_are_converted_before_reporting(self, backend: str) -> None:
        state = make_reservoir_state()
        columns = as_columns(as_dataframe(state, backend=backend, unit_system=UnitSystem.METRIC))
        expected = state.convert(UnitSystem.METRIC).pressure.tolist()
        assert columns["pressure"] == pytest.approx(expected)
        assert columns["pressure"][0] != state.pressure[0]

    def test_dtype_is_kept_unless_overridden(self, backend: str) -> None:
        state = make_reservoir_state(dtype=np.float32)
        kept = as_dataframe(state, backend=backend, fields=["pressure"])
        assert "32" in str(kept["pressure"].dtype)
        forced = as_dataframe(state, backend=backend, fields=["pressure"], dtype=np.float64)
        assert "64" in str(forced["pressure"].dtype)

    def test_hysteresis_arrays_are_exported_when_the_state_tracks_them(self, backend: str) -> None:
        state = make_reservoir_state(hysteresis=True)
        frame = as_dataframe(state, backend=backend, fields=list(HYSTERESIS_DATAFRAME_FIELDS))
        columns = as_columns(frame)
        assert list(columns) == ["cell_index", *HYSTERESIS_DATAFRAME_FIELDS]
        assert columns["max_water_saturation"] == pytest.approx(
            state.hysteresis.max_water_saturation.tolist()
        )
        assert columns["gas_reversal_saturation"] == pytest.approx(
            state.hysteresis.gas_reversal_saturation.tolist()
        )
        assert columns["water_imbibition_flag"] == [False] * N_CELLS
        assert "bool" in str(frame["gas_imbibition_flag"].dtype).lower()

    def test_hysteresis_export_follows_an_advance_of_the_tracked_history(
        self, backend: str
    ) -> None:
        state = make_reservoir_state(hysteresis=True)
        rising = np.zeros(N_CELLS)
        rising[:4] = 0.1
        water = state.water_saturation + rising
        advanced = state.hysteresis.advance(
            water_saturation=water,
            gas_saturation=state.gas_saturation,
            previous_water_saturation=state.water_saturation,
            previous_gas_saturation=state.gas_saturation,
            water_imbibition_when_increasing=True,
            gas_imbibition_when_increasing=False,
        )
        assert (
            advanced.water_imbibition_flag[:4].all()
            and not advanced.water_imbibition_flag[4:].any()
        )

        columns = as_columns(
            as_dataframe(
                state.evolve(water_saturation=water, hysteresis=advanced),
                backend=backend,
                fields=["max_water_saturation", "water_imbibition_flag"],
            )
        )
        assert columns["water_imbibition_flag"] == advanced.water_imbibition_flag.tolist()
        assert columns["max_water_saturation"] == pytest.approx(
            advanced.max_water_saturation.tolist()
        )
        assert columns["max_water_saturation"][0] > state.hysteresis.max_water_saturation[0]

    def test_all_fields_include_hysteresis_only_when_every_state_has_it(
        self, backend: str
    ) -> None:
        tracked, untracked = make_reservoir_state(hysteresis=True), make_reservoir_state()
        assert "max_water_saturation" in as_columns(
            as_dataframe(tracked, backend=backend, fields="all")
        )
        mixed = as_columns(as_dataframe([tracked, untracked], backend=backend, fields="all"))
        assert "max_water_saturation" not in mixed

    def test_asking_for_hysteresis_a_state_does_not_track_is_rejected(self, backend: str) -> None:
        with pytest.raises(ValidationError, match="hysteresis"):
            as_dataframe(make_reservoir_state(), backend=backend, fields=["max_water_saturation"])
        with pytest.raises(ValidationError, match="state 1"):
            as_dataframe(
                [make_reservoir_state(hysteresis=True), make_reservoir_state()],
                backend=backend,
                fields=["max_water_saturation"],
            )

    def test_empty_input_gives_an_empty_frame_with_the_columns(self, backend: str) -> None:
        frame = as_dataframe([], backend=backend)
        assert frame.shape == (0, 2 + len(DEFAULT_DATAFRAME_FIELDS))
        assert list(frame.columns)[:2] == ["snapshot", "cell_index"]

    def test_an_empty_frame_with_a_grid_has_its_location_columns_and_no_rows(
        self, backend: str
    ) -> None:
        frame = as_dataframe([], backend=backend, grid=make_grid(), centroids=True)
        assert frame.shape[0] == 0
        assert list(frame.columns) == [
            "snapshot",
            "cell_index",
            "i",
            "j",
            "k",
            "x",
            "y",
            "z",
            *DEFAULT_DATAFRAME_FIELDS,
        ]

    def test_all_fields_of_no_states_are_the_stored_ones_without_the_solvent(
        self, backend: str
    ) -> None:
        frame = as_dataframe([], backend=backend, fields="all")
        stored = [name for name in STORED_DATAFRAME_FIELDS if name != "solvent_concentration"]
        assert list(frame.columns) == ["snapshot", "cell_index", *stored]
        assert "vaporized_water_gas_ratio" in stored
        assert "vaporized_water_mass_in_gas" in stored

    def test_all_fields_of_a_state_include_the_water_vapor_fields(self, backend: str) -> None:
        columns = as_columns(as_dataframe(make_reservoir_state(), backend=backend, fields="all"))
        assert columns["vaporized_water_gas_ratio"] == [0.0] * N_CELLS
        assert columns["vaporized_water_mass_in_gas"] == [0.0] * N_CELLS

    @pytest.mark.parametrize("dtype", [np.int32, np.bool_, "U3"])
    def test_a_dtype_that_is_not_floating_point_is_refused(
        self, backend: str, dtype: object
    ) -> None:
        with pytest.raises(ValidationError, match="floating point"):
            as_dataframe(make_reservoir_state(), backend=backend, dtype=dtype)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"fields": ["nope"]}, "Unknown"),
            ({"fields": ["pressure", "pressure"]}, "repeats"),
            ({"fields": ["solvent_concentration"]}, "no values"),
            ({"fields": "some"}, "all"),
            ({"times": [1.0]}, "times"),
            ({"cells": [99]}, "outside"),
            ({"active_only": True}, "grid"),
            ({"centroids": True}, "grid"),
            ({"backend": "arrow"}, "backend"),
        ],
    )
    def test_invalid_requests_are_rejected(self, kwargs: typing.Any, message: str) -> None:
        states = [make_reservoir_state(), make_reservoir_state(shift=1.0)]
        with pytest.raises(ValidationError, match=message):
            as_dataframe(states, **kwargs)

    def test_inconsistent_inputs_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="ReservoirState"):
            as_dataframe([make_reservoir_state(), "state"])
        with pytest.raises(ValidationError, match="unit systems"):
            as_dataframe([
                make_reservoir_state(),
                make_reservoir_state(unit_system=UnitSystem.METRIC),
            ])
        with pytest.raises(ValidationError, match="cells"):
            as_dataframe(make_reservoir_state(), grid=make_cartesian_grid(nx=2, ny=2, nz=2))

    def test_the_method_gives_the_same_frame_as_the_function(self, backend: str) -> None:
        state = make_reservoir_state(hysteresis=True)
        kwargs = {
            "backend": backend,
            "fields": ["pressure", "max_gas_saturation"],
            "cells": [1, 4],
        }
        assert as_columns(state.as_dataframe(time=7.0, **kwargs)) == as_columns(
            as_dataframe(state, times=7.0, **kwargs)
        )
