"""Tests for `bores.dataframes`: the shared plumbing behind every `as_dataframe`."""

import datetime
import subprocess
import sys
import typing

import numpy as np
import pytest

from bores.dataframes import (
    Column,
    build_dataframe,
    get_grid_columns,
    get_label_column,
    resolve_backend,
    resolve_backend_name,
    resolve_times,
    select_cells,
)
from bores.errors import ValidationError
from bores.types import BooleanArray, IntArray, OneDimension
from tests.factories import N_CELLS, as_columns, is_categorical, make_grid


class FakeGrid:
    """Just what `select_cells` reads of a grid: a cell count and which cells are active."""

    def __init__(self, active: list[bool]) -> None:
        self.active = np.asarray(active)
        self.n_cells = self.active.size

    def are_cells_active(self, indices: IntArray[OneDimension]) -> BooleanArray[OneDimension]:
        return self.active[indices]


def test_unknown_backend_is_rejected() -> None:
    with pytest.raises(ValidationError, match="backend"):
        resolve_backend("arrow")


def test_environment_variable_selects_default_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BORES_DATAFRAME_BACKEND", "polars")
    pytest.importorskip("polars")

    assert resolve_backend_name() == "polars"
    frame = build_dataframe([Column(name="x", values=np.array([1.0]))])
    assert type(frame).__module__.startswith("polars")


def test_explicit_backend_overrides_environment_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BORES_DATAFRAME_BACKEND", "polars")
    pytest.importorskip("pandas")

    assert resolve_backend_name("pandas") == "pandas"
    frame = build_dataframe([Column(name="x", values=np.array([1.0]))], backend="pandas")
    assert type(frame).__module__.startswith("pandas")


@pytest.mark.parametrize("name", ["pandas", "polars"])
def test_missing_library_gives_an_install_hint(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=rf"bores-framework\[{name}\]"):
        build_dataframe([Column(name="a", values=np.zeros(1))], backend=name)


def test_importing_bores_does_not_import_either_library() -> None:
    code = (
        "import sys, bores.dataframes, bores.schedule.summary, bores.reservoir.state, "
        "bores.wells.state, bores.blackoil.state\n"
        "assert 'pandas' not in sys.modules and 'polars' not in sys.modules"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_columns_keep_their_values_and_missing_entries(backend: str) -> None:
    dates = [datetime.datetime(2020, 1, 1), None, datetime.datetime(2020, 1, 3)]
    frame = build_dataframe(
        [
            Column(name="x", values=np.array([1.0, np.nan, 3.0]), missing_is_null=True),
            Column(name="step", values=[1, None, 3], kind="int"),
            Column(name="n", values=np.array([4, 5, 6]), kind="int"),
            Column(name="flag", values=[True, False, True], kind="bool"),
            Column(name="name", values=["a", None, "c"], kind="str"),
            Column(name="date", values=dates, kind="datetime"),
        ],
        backend=backend,
    )
    columns = as_columns(frame)
    assert columns["x"] == [1.0, None, 3.0]
    assert columns["step"] == [1, None, 3]
    assert columns["n"] == [4, 5, 6]
    assert columns["flag"] == [True, False, True]
    assert columns["name"] == ["a", None, "c"]
    assert [None if d is None else d.day for d in columns["date"]] == [1, None, 3]


def test_missing_float_is_a_null_in_polars_and_nan_in_pandas(backend: str) -> None:
    frame = build_dataframe(
        [Column(name="x", values=np.array([1.0, np.nan]), missing_is_null=True)], backend=backend
    )
    if backend == "polars":
        assert frame["x"].null_count() == 1 and frame["x"].is_nan().sum() == 0
    else:
        assert np.isnan(frame["x"].iloc[1])


def test_float_column_that_is_not_marked_keeps_nan_in_polars(backend: str) -> None:
    frame = build_dataframe([Column(name="x", values=np.array([1.0, np.nan]))], backend=backend)
    if backend == "polars":
        assert frame["x"].null_count() == 0 and frame["x"].is_nan().sum() == 1


def test_categorical_text_column(backend: str) -> None:
    frame = build_dataframe(
        [Column(name="well", values=["a", "b", "a"], kind="str", categorical=True)],
        backend=backend,
    )
    assert is_categorical(frame["well"])
    assert as_columns(frame)["well"] == ["a", "b", "a"]


def test_repeated_names_and_unequal_lengths_are_rejected(backend: str) -> None:
    with pytest.raises(ValidationError, match="distinct"):
        build_dataframe(
            [Column(name="a", values=np.zeros(2)), Column(name="a", values=np.zeros(2))],
            backend=backend,
        )
    with pytest.raises(ValidationError, match="equal lengths"):
        build_dataframe(
            [Column(name="a", values=np.zeros(2)), Column(name="b", values=np.zeros(3))],
            backend=backend,
        )


def test_no_columns_gives_an_empty_frame(backend: str) -> None:
    assert build_dataframe([], backend=backend).shape == (0, 0)


def test_select_cells_by_default_takes_every_cell() -> None:
    chosen = select_cells(n_cells=5, cells=None, grid=None, active_only=False)
    assert chosen.tolist() == [0, 1, 2, 3, 4]


def test_select_cells_by_indices_and_by_mask_keep_the_request_order() -> None:
    assert select_cells(n_cells=5, cells=[3, 1], grid=None, active_only=False).tolist() == [3, 1]
    mask = np.array([False, True, False, True, True])
    assert select_cells(n_cells=5, cells=mask, grid=None, active_only=False).tolist() == [1, 3, 4]


def test_select_cells_drops_inactive_cells() -> None:
    grid = FakeGrid([True, False, True, True, False])
    chosen = select_cells(n_cells=5, cells=None, grid=grid, active_only=True)
    assert chosen.tolist() == [0, 2, 3]
    chosen = select_cells(n_cells=5, cells=[4, 3, 1, 0], grid=grid, active_only=True)
    assert chosen.tolist() == [3, 0]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"cells": [5]}, "outside"),
        ({"cells": [-1]}, "outside"),
        ({"cells": [1, 1]}, "repeat"),
        ({"cells": np.ones(3, dtype=bool)}, "mask"),
        ({"cells": [0.5]}, "integer"),
        ({"cells": [[0, 1]]}, "one-dimensional"),
        ({"active_only": True}, "grid"),
    ],
)
def test_select_cells_rejects_bad_requests(kwargs: typing.Any, message: str) -> None:
    arguments = {"n_cells": 5, "cells": None, "grid": None, "active_only": False} | kwargs
    with pytest.raises(ValidationError, match=message):
        select_cells(**arguments)


def test_select_cells_rejects_a_grid_of_another_size() -> None:
    with pytest.raises(ValidationError, match="cells"):
        select_cells(n_cells=5, cells=None, grid=FakeGrid([True] * 4), active_only=False)


def test_grid_columns_give_ijk_that_round_trip_and_centroids() -> None:
    grid = make_grid()
    indices = np.array([0, 4, 7, 11], dtype=np.int64)
    columns = {
        c.name: c.values for c in get_grid_columns(grid=grid, cell_indices=indices, centroids=True)
    }
    assert list(columns) == ["i", "j", "k", "x", "y", "z"]
    for row, cell in enumerate(indices):
        assert (columns["i"][row], columns["j"][row], columns["k"][row]) == grid.ijk_index(
            int(cell)
        )
    np.testing.assert_allclose(
        np.column_stack([columns["x"], columns["y"], columns["z"]]), grid.cell_centroids[indices]
    )


def test_grid_columns_without_a_grid() -> None:
    indices = np.array([0], dtype=np.int64)
    assert get_grid_columns(grid=None, cell_indices=indices, centroids=False) == []
    with pytest.raises(ValidationError, match="grid"):
        get_grid_columns(grid=None, cell_indices=indices, centroids=True)


def test_resolve_times() -> None:
    assert resolve_times(None, count=2) is None
    assert resolve_times(5.0, count=1) == [5.0]
    assert resolve_times([1.0, 2.0], count=2) == [1.0, 2.0]
    with pytest.raises(ValidationError, match="times"):
        resolve_times([1.0], count=2)


def test_label_column_is_time_or_snapshot_or_nothing() -> None:
    time = get_label_column(times=[0.0, 30.0], row_counts=[2, 1], is_single=False)
    assert time.name == "time" and time.values.tolist() == [0.0, 0.0, 30.0]
    snapshot = get_label_column(times=None, row_counts=[2, 1], is_single=False)
    assert snapshot.name == "snapshot" and snapshot.values.tolist() == [0, 0, 1]
    assert get_label_column(times=None, row_counts=[N_CELLS], is_single=True) is None


class TestColumnsWithNothingInThem:
    """A frame with no rows has the columns, and the types, a frame with rows would have."""

    @pytest.mark.parametrize(
        "kind, expected",
        [
            ("float", "float64"),
            ("int", "int64"),
            ("bool", "bool"),
            ("str", "object"),
            ("datetime", "datetime64[ns]"),
        ],
    )
    def test_pandas_gives_each_empty_column_its_kinds_type(self, kind: str, expected: str) -> None:
        pytest.importorskip("pandas")
        values: typing.Any = np.empty(0) if kind == "float" else []
        frame = build_dataframe([Column(name="x", values=values, kind=kind)], backend="pandas")
        assert (frame.shape, str(frame["x"].dtype)) == ((0, 1), expected)

    @pytest.mark.parametrize(
        "kind, expected",
        [
            ("float", "Float64"),
            ("int", "Int64"),
            ("bool", "Boolean"),
            ("str", "String"),
            ("datetime", "Datetime(time_unit='us', time_zone=None)"),
        ],
    )
    def test_polars_gives_each_empty_column_its_kinds_type(self, kind: str, expected: str) -> None:
        pytest.importorskip("polars")
        values: typing.Any = np.empty(0) if kind == "float" else []
        frame = build_dataframe([Column(name="x", values=values, kind=kind)], backend="polars")
        assert (frame.shape, str(frame["x"].dtype)) == ((0, 1), expected)


class TestBooleansThatAreMissing:
    """A boolean that is not known is missing in both libraries, never `False`."""

    def test_a_missing_boolean_stays_missing(self, backend: str) -> None:
        frame = build_dataframe(
            [Column(name="flag", values=[True, None, False], kind="bool")], backend=backend
        )
        assert as_columns(frame)["flag"] == [True, None, False]

    def test_booleans_that_are_all_known_keep_the_plain_boolean_type(self, backend: str) -> None:
        frame = build_dataframe(
            [Column(name="flag", values=[True, False], kind="bool")], backend=backend
        )
        assert str(frame["flag"].dtype).lower().startswith("bool")


class TestCentroidsOfAGridThatHasNone:
    """A grid without centroids is refused by name, not by a failed assertion."""

    def test_it_is_a_validation_error(self) -> None:
        class NoCentroids:
            dimensions = None
            cell_centroids = None

        with pytest.raises(ValidationError, match="centroids"):
            get_grid_columns(
                grid=typing.cast("typing.Any", NoCentroids()),
                cell_indices=np.array([0], dtype=np.int64),
                centroids=True,
            )


class TestTimesAsAnArray:
    """A single time may come as a NumPy scalar or a zero-dimensional array."""

    @pytest.mark.parametrize("times", [np.float64(5.0), np.array(5.0)])
    def test_it_counts_as_one_time(self, times: typing.Any) -> None:
        assert resolve_times(times, count=1) == [5.0]
