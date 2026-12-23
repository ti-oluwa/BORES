"""Tests for `bores.simulation.case`."""

import re
import typing
import warnings
from pathlib import Path

import numpy as np
import pytest

import bores.simulation.case as case_module
from bores.blackoil.satfunc.regions import SatFunc
from bores.blackoil.satfunc.relperm.tables import TwoPhaseRelPermTable
from bores.deck import DeckFile
from bores.errors import CaseLoadError, ValidationError
from bores.simulation.case import SimulationCase, load_summary_schedule
from bores.types import Boolean
from tests.factories import SPE1_DECK
from tests.solvers.factories import make_case_with_tubing_limit, make_tiny_case


@pytest.fixture(scope="module")
def gas_oil_only_deck(tmp_path_factory: pytest.TempPathFactory) -> DeckFile:
    """SPE1 without its oil-water table, so that it defines only the gas-oil system."""
    text = SPE1_DECK.read_text(encoding="utf-8")
    without_oil_water = re.sub(r"^SWOF\s*\n.*?/\s*\n", "", text, count=1, flags=re.M | re.S)
    assert without_oil_water != text
    path = tmp_path_factory.mktemp("deck") / "spe1_gas_oil_only.DATA"
    path.write_text(without_oil_water, encoding="utf-8")
    return DeckFile(path, encoding="utf-8")


@pytest.fixture
def recorded_satfunc_options(monkeypatch: pytest.MonkeyPatch) -> dict:
    """The keyword arguments `SatFunc.from_deck` receives; the real one still runs."""
    received = {}
    real = case_module.SatFunc.from_deck

    def recording(*args: DeckFile, **kwargs: typing.Any) -> SatFunc:
        received.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(case_module.SatFunc, "from_deck", recording)
    return received


@pytest.mark.integration
class TestSaturationFunctionOptions:
    """Options `SimulationCase.from_deck` forwards to the saturation functions."""

    def test_a_deck_with_one_system_is_rejected_by_default(
        self, gas_oil_only_deck: DeckFile
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with pytest.raises(CaseLoadError) as raised:
                SimulationCase.from_deck(gas_oil_only_deck, temperature=200.0)
        assert isinstance(raised.value.__cause__, ValidationError)
        assert "allow_two_phase" in str(raised.value.__cause__)

    def test_the_option_is_off_unless_asked_for(self, recorded_satfunc_options: dict) -> None:
        deck_file = DeckFile(SPE1_DECK, encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            SimulationCase.from_deck(deck_file, temperature=200.0)
        assert recorded_satfunc_options["allow_two_phase"] is False

    def test_the_option_reaches_the_saturation_functions(
        self, gas_oil_only_deck: DeckFile, recorded_satfunc_options: dict
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            SimulationCase.from_deck(
                gas_oil_only_deck, temperature=200.0, allow_two_phase_satfunc=True
            )
        assert recorded_satfunc_options["allow_two_phase"] is True

    def test_a_deck_with_one_system_loads_with_a_two_phase_table_when_allowed(
        self, gas_oil_only_deck: DeckFile, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        built = []
        real = case_module.SatFunc.from_deck

        def recording(*args: DeckFile, **kwargs: typing.Any) -> SatFunc:
            satfunc = real(*args, **kwargs)
            built.append(satfunc)
            return satfunc

        monkeypatch.setattr(case_module.SatFunc, "from_deck", recording)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            case = SimulationCase.from_deck(
                gas_oil_only_deck, temperature=200.0, allow_two_phase_satfunc=True
            )
        assert case is not None
        (satfunc,) = built
        assert isinstance(satfunc[1].relative_permeability, TwoPhaseRelPermTable)


class TestWellScheduleSummary:
    """The well schedule holds no summary items."""

    def test_well_schedule_holds_no_summary_items(self, tmp_path: Path) -> None:
        from bores.wells.deck import load_well_schedule

        path = tmp_path / "summary.DATA"
        path.write_text("RUNSPEC\nFIELD\nSUMMARY\nFOPR\nSCHEDULE\nTSTEP\n 10 /\n")
        deck = DeckFile.from_path(path) if hasattr(DeckFile, "from_path") else DeckFile(path)

        assert load_well_schedule(deck).items == ()
        assert [item.name for item in load_summary_schedule(deck)] == ["summary@10.0"]


class TestSummaryOrder:
    """A summary is recorded before the well changes that fall on the same time."""

    def test_summary_comes_before_a_well_change_at_its_time(self, tmp_path: Path) -> None:
        text = SPE1_DECK.read_text(encoding="utf-8")
        start = text.index("\nTSTEP")
        text = (
            text[:start]
            + "\nTSTEP\n 10 /\n\nWCONINJE\n 'INJ' 'GAS' 'OPEN' 'RATE' 50000 1* 9014 /\n/\n"
            + "\nTSTEP\n 10 /\n\nEND\n"
        )
        path = tmp_path / "order.DATA"
        path.write_text(text, encoding="utf-8")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            case = SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)

        names = [item.name for item in case.schedule.items]
        first_change = next(i for i, name in enumerate(names) if name.startswith("wconinje"))
        assert names.index("summary@10.0") < first_change


def write_endscale_deck(*, record: str, tmp_path: Path) -> DeckFile:
    """Writes SPE1 with an `ENDSCALE` of the given record and returns it."""
    text = SPE1_DECK.read_text(encoding="utf-8")
    marker = "\nPROPS\n"
    assert marker in text
    path = tmp_path / "scaled.DATA"
    path.write_text(
        text.replace(marker, f"\nENDSCALE\n {record} /\n{marker}", 1), encoding="utf-8"
    )
    return DeckFile(path, encoding="utf-8")


@pytest.mark.integration
class TestUnsupportedEndpointScaling:
    """Directional end point scaling is refused instead of silently ignored."""

    @pytest.mark.parametrize("record", ["DIRECT REVERS", "DIRECT IRREVERS"])
    def test_endscale_with_direct_is_rejected(self, record: str, tmp_path: Path) -> None:
        deck = write_endscale_deck(record=record, tmp_path=tmp_path)
        with pytest.raises(CaseLoadError, match="not supported"):
            SimulationCase.from_deck(deck, temperature=200.0)

    def test_irrevers_without_direct_is_ignored_with_a_warning(self, tmp_path: Path) -> None:
        deck = write_endscale_deck(record="NODIR IRREVERS", tmp_path=tmp_path)
        with pytest.warns(UserWarning, match="IRREVERS"):
            case = SimulationCase.from_deck(deck, temperature=200.0)
        assert case.initial_state.water_saturation.size > 0


def write_numerical_aquifer_deck(
    *, tmp_path: Path, quiescent: Boolean = False, given_pressure: Boolean = True
) -> DeckFile:
    """Writes SPE1 with a one-cell numerical aquifer at cell (5, 5, 3) and returns it."""
    text = SPE1_DECK.read_text(encoding="utf-8")
    marker = "\nPROPS\n"
    assert marker in text
    path = tmp_path / "numerical_aquifer.DATA"
    pressure = "5000.0" if given_pressure else "1*"
    aquifer = (
        f"\nAQUNUM\n 1 5 5 3 50000.0 200.0 0.3 150.0 8500.0 {pressure} 1 1 /\n/\n"
        "\nAQUCON\n 1 5 5 2 5 2 2 'K+' /\n/\n"
    )
    text = text.replace(marker, aquifer + marker, 1)
    if quiescent:
        assert "\nGRID\n" in text
        text = text.replace("\nGRID\n", "\nEQLOPTS\n QUIESC /\n\nGRID\n", 1)
    path.write_text(text, encoding="utf-8")
    return DeckFile(path, encoding="utf-8")


@pytest.mark.integration
class TestNumericalAquiferDeck:
    """`AQUNUM` and `AQUCON` turn grid cells into a connected, water-filled aquifer."""

    @pytest.fixture(scope="class")
    def case(self, tmp_path_factory: pytest.TempPathFactory) -> SimulationCase:
        deck = write_numerical_aquifer_deck(tmp_path=tmp_path_factory.mktemp("aquifer"))
        return SimulationCase.from_deck(deck, temperature=200.0)

    def test_the_aquifer_cell_has_the_volume_and_depth_of_its_record(
        self, case: SimulationCase
    ) -> None:
        grid = case.model.reservoir.grid
        cell = int(grid.flat_index(4, 4, 2))
        assert grid.cell_volumes[cell] == pytest.approx(50000.0 * 200.0)  # type: ignore[index]
        assert grid.cell_center_depths[cell] == pytest.approx(8500.0)

    def test_it_is_joined_to_the_reservoir_by_one_connection(self, case: SimulationCase) -> None:
        grid = case.model.reservoir.grid
        cell, above = int(grid.flat_index(4, 4, 2)), int(grid.flat_index(4, 4, 1))
        assert grid.n_nnc == 1
        assert grid.nnc_cell_indices.tolist() == [[cell, above]]  # type: ignore[union-attr]
        assert grid.nnc_transmissibilities[0] > 0.0  # type: ignore[index]

    def test_it_starts_full_of_water_at_its_pressure(self, case: SimulationCase) -> None:
        grid, state = case.model.reservoir.grid, case.initial_state
        cell = int(grid.flat_index(4, 4, 2))
        assert state.water_saturation[cell] == 1.0
        assert state.oil_saturation[cell] == 0.0 and state.gas_saturation[cell] == 0.0
        assert state.pressure[cell] == pytest.approx(5000.0)

    @pytest.mark.parametrize(
        ("quiescent", "given_pressure", "warns"),
        [(True, True, True), (True, False, False), (False, True, False)],
        ids=["quiescent with a pressure", "quiescent without one", "not quiescent"],
    )
    def test_a_quiescent_start_with_an_aquifer_pressure_is_warned_about(
        self, tmp_path: Path, *, quiescent: Boolean, given_pressure: Boolean, warns: Boolean
    ) -> None:
        deck = write_numerical_aquifer_deck(
            tmp_path=tmp_path, quiescent=quiescent, given_pressure=given_pressure
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            SimulationCase.from_deck(deck, temperature=200.0)
        assert any("quiescent start" in str(item.message) for item in caught) is warns

    @pytest.mark.parametrize("cell", ["1 1 1", "10 10 3"], ids=["the injector", "the producer"])
    def test_a_well_in_an_aquifer_cell_sees_the_aquifers_sizes(
        self, tmp_path: Path, cell: str
    ) -> None:
        text = SPE1_DECK.read_text(encoding="utf-8")
        aquifer = f"\nAQUNUM\n 1 {cell} 40000.0 250.0 0.3 150.0 8500.0 1* 1 1 /\n/\n"
        path = tmp_path / "well_in_aquifer.DATA"
        path.write_text(text.replace("\nPROPS\n", aquifer + "\nPROPS\n", 1), encoding="utf-8")
        case = SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)
        grid = case.model.reservoir.grid
        i, j, k = (int(value) - 1 for value in cell.split())
        index = i + 10 * j + 100 * k
        assert grid.cell_length_x[index] == pytest.approx(200.0)
        assert grid.cell_length_y[index] == pytest.approx(200.0)
        assert grid.cell_length_z[index] == pytest.approx(250.0)
        assert np.prod([
            grid.cell_length_x[index],
            grid.cell_length_y[index],
            grid.cell_length_z[index],
        ]) == pytest.approx(grid.cell_volumes[index])

    def test_the_other_cells_are_not_water_filled(self, case: SimulationCase) -> None:
        grid, state = case.model.reservoir.grid, case.initial_state
        cell = int(grid.flat_index(4, 4, 2))
        assert (state.water_saturation[np.arange(grid.n_cells) != cell] < 1.0).all()


class TestMultregtDeck:
    """`MULTREGT` in a deck multiplies the transmissibility between its regions."""

    def load(self, tmp_path: Path, *, records: str) -> SimulationCase:
        text = SPE1_DECK.read_text(encoding="utf-8")
        layers = " ".join(str(1 if cell < 100 else 2) for cell in range(300))
        path = tmp_path / "multregt.DATA"
        path.write_text(
            text.replace(
                "\nPROPS\n", f"\nMULTNUM\n {layers} /\nMULTREGT\n{records}/\n\nPROPS\n", 1
            ),
            encoding="utf-8",
        )
        return SimulationCase.from_deck(DeckFile(path, encoding="utf-8"), temperature=200.0)

    def test_a_zero_multiplier_seals_the_faces_between_the_regions(self, tmp_path: Path) -> None:
        sealed = self.load(tmp_path, records=" 1 2 0.0 Z /\n").model.reservoir.transmissibilities
        open_ = self.load(tmp_path, records=" 1 2 1.0 Z /\n").model.reservoir.transmissibilities
        assert (sealed.interior == 0).sum() == 100
        assert (open_.interior == 0).sum() == 0

    def test_a_direction_that_does_not_cross_the_regions_changes_nothing(
        self, tmp_path: Path
    ) -> None:
        horizontal = self.load(tmp_path, records=" 1 2 0.0 X /\n").model.reservoir
        plain = self.load(tmp_path, records=" 1 2 1.0 /\n").model.reservoir
        np.testing.assert_array_equal(
            horizontal.transmissibilities.interior, plain.transmissibilities.interior
        )


PICKLED_CASES = [
    "dead_oil_water",
    "three_phase",
    "three_phase_capillary",
    "three_phase_scaled",
    "three_phase_hysteresis",
    "gas_water",
    "buckley_leverett",
    "five_spot",
    "faulted",
    "wet_gas",
    "dissolved_gas_in_water",
    "vaporized_water",
]


@pytest.mark.integration
class TestPickling:
    """A case pickles and comes back as an equal, working case, to be sent to another process."""

    @staticmethod
    def arrays_of(case: SimulationCase) -> dict[str, np.ndarray]:
        state = case.initial_state
        return {
            "pressure": state.pressure,
            "water_saturation": state.water_saturation,
            "oil_saturation": state.oil_saturation,
            "gas_saturation": state.gas_saturation,
            "cell_volumes": case.model.reservoir.grid.cell_volumes,
        }

    @pytest.mark.parametrize("name", PICKLED_CASES)
    def test_the_copy_holds_the_same_arrays_with_the_same_layout(self, name: str) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name=name)
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        expected, actual = self.arrays_of(case), self.arrays_of(copy)
        for key, array in expected.items():
            assert actual[key].dtype == array.dtype
            assert actual[key].flags.c_contiguous == array.flags.c_contiguous
            assert np.array_equal(actual[key], array, equal_nan=True)
        assert copy.title == case.title
        assert copy.runspec.timer.simulation_time == case.runspec.timer.simulation_time

    def test_a_case_pickles_to_a_few_hundred_kilobytes_with_each_array_once(self) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        assert len(pickle.dumps(case, protocol=5)) < 600_000

    def test_a_case_whose_workspace_is_built_still_pickles(self) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name="three_phase")
        assert case.workspace is not None
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        assert np.array_equal(copy.initial_state.pressure, case.initial_state.pressure)

    @pytest.mark.parametrize("name", ["three_phase", "wet_gas"])
    def test_the_copy_runs_to_the_same_final_state(self, name: str) -> None:
        import pickle

        case, _, _ = make_tiny_case.__wrapped__(name=name)
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        final = [
            list(each.run(display="none", yield_states=True))[-1].state for each in (case, copy)
        ]
        for field in ("pressure", "water_saturation", "gas_saturation", "oil_saturation"):
            assert np.array_equal(
                getattr(final[0].reservoir, field), getattr(final[1].reservoir, field)
            )

    def test_a_case_with_tubing_performance_runs_to_the_same_final_pressure(self) -> None:
        import pickle

        case = make_case_with_tubing_limit(thp=500.0)
        copy = pickle.loads(pickle.dumps(case, protocol=5))
        final = [
            list(each.run(display="none", yield_states=True))[-1].state for each in (case, copy)
        ]
        assert np.array_equal(final[0].reservoir.pressure, final[1].reservoir.pressure)
