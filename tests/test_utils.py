"""Tests for `bores.utils`."""

from collections.abc import Iterator
from datetime import datetime, timedelta

import numpy as np
import pytest

from bores.constants import c
from bores.precision import with_precision
from bores.types import (
    AnyDimension,
    BooleanArray,
    FloatArray,
    FloatOrArray,
    IntCellArray,
    Number,
    NumberArray,
    OneDimension,
    UnitSystem,
)
from bores.utils import (
    TIME_UNIT_PER_UNIT_SYSTEM,
    any_positive,
    apply_mask,
    array,
    clip,
    clip_scalar,
    close_iterator,
    get_current_date,
    get_current_time,
    get_darcy_flow_constant,
    get_hydrostatic_gradient_factor,
    get_mask,
    is_scalar_like,
    iterate_regions,
    max_,
    min_,
    none_if_nan,
    safe_json_dumps,
    safe_json_loads,
    scale,
    scale_and_offset,
    scale_non_empty,
)


class TestArray:
    """`array` builds arrays in the active precision unless told otherwise."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_uses_the_active_precision(self, dtype: type[np.floating]) -> None:
        with with_precision(dtype):
            assert array([1, 2, 3]).dtype == dtype

    def test_an_explicit_dtype_wins(self) -> None:
        with with_precision(np.float32):
            assert array([1, 2], dtype=np.int64).dtype == np.int64


class TestClip:
    """`clip` and `clip_scalar` bound a value into `[low, high]`."""

    @pytest.mark.parametrize(
        ("value", "expected"), [(-1.0, 0.0), (0.5, 0.5), (2.0, 1.0), (0.0, 0.0), (1.0, 1.0)]
    )
    def test_clip_scalar(self, value: Number, expected: Number) -> None:
        assert clip_scalar(value, 0.0, 1.0) == expected

    def test_clip_applies_elementwise(self) -> None:
        values = np.array([-1.0, 0.25, 3.0])
        np.testing.assert_array_equal(clip(values, 0.0, 1.0), [0.0, 0.25, 1.0])


class TestMasks:
    """`apply_mask` writes into the selected cells and `get_mask` fills the others."""

    @pytest.mark.parametrize("shape", [(4,), (3, 2), (2, 2, 2)])
    def test_apply_mask_copies_values_only_where_selected(self, shape: tuple[int, ...]) -> None:
        a = np.zeros(shape)
        mask = np.zeros(shape, dtype=bool)
        mask.flat[::2] = True
        values = np.full(shape, 5.0)
        apply_mask(a, mask, values)
        np.testing.assert_array_equal(a, np.where(mask, 5.0, 0.0))

    @pytest.mark.parametrize("shape", [(3, 2), (2, 2, 2), (2, 2, 2, 2)])
    def test_get_mask_keeps_selected_cells_and_fills_the_rest(
        self, shape: tuple[int, ...]
    ) -> None:
        a = np.arange(np.prod(shape), dtype=np.float64).reshape(shape)
        mask = a % 2 == 0
        result = get_mask(a, mask, -1.0)
        np.testing.assert_array_equal(result, np.where(mask, a, -1.0))
        assert result is not a

    def test_get_mask_defaults_to_nan(self) -> None:
        a = np.ones((2, 2))
        result = get_mask(a, np.array([[True, False], [False, True]]))
        assert np.isnan(result[0, 1]) and np.isnan(result[1, 0])
        assert result[0, 0] == 1.0


class TestMinMax:
    """`min_` and `max_` take a float or an array."""

    def test_a_float_is_returned_unchanged(self) -> None:
        assert min_(2.5) == 2.5
        assert max_(2.5) == 2.5

    def test_an_array_is_reduced(self) -> None:
        values = np.array([3.0, -1.0, 2.0])
        assert min_(values) == -1.0
        assert max_(values) == 3.0


class TestScaling:
    """`scale`, `scale_non_empty` and `scale_and_offset` keep the dtype and skip trivial work."""

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_scale_keeps_the_dtype(self, dtype: type[np.floating]) -> None:
        result = scale(np.array([1.0, 2.0], dtype=dtype), 3.0)
        assert result.dtype == dtype
        np.testing.assert_allclose(result, [3.0, 6.0])

    def test_scale_by_one_returns_the_same_object(self) -> None:
        values = np.array([1.0, 2.0])
        assert scale(values, 1) is values

    def test_none_passes_through(self) -> None:
        assert scale(None, 2.0) is None
        assert scale_non_empty(None, 2.0) is None
        assert scale_and_offset(None, 2.0, 1.0) is None

    def test_scale_works_on_a_scalar(self) -> None:
        assert scale(2.0, 4.0) == 8.0

    def test_scale_non_empty_leaves_an_empty_array_alone(self) -> None:
        empty = np.array([])
        assert scale_non_empty(empty, 3.0) is empty

    def test_scale_non_empty_leaves_zero_alone_and_scales_the_rest(self) -> None:
        assert scale_non_empty(0.0, 3.0) == 0.0
        assert scale_non_empty(2.0, 3.0) == 6.0

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_scale_and_offset_applies_the_affine_map(self, dtype: type[np.floating]) -> None:
        result = scale_and_offset(np.array([0.0, 100.0], dtype=dtype), 1.8, 32.0)
        assert result.dtype == dtype
        np.testing.assert_allclose(result, [32.0, 212.0], rtol=1e-6)

    def test_scale_and_offset_with_nothing_to_do_returns_the_same_object(self) -> None:
        values = np.array([1.0])
        assert scale_and_offset(values, 1, 0) is values


class TestHydrostaticGradientFactor:
    """The factor turns a density into a pressure gradient in the unit system's units."""

    @pytest.mark.parametrize(
        ("unit_system", "constant"),
        [
            (UnitSystem.FIELD, "HYDROSTATIC_GRADIENT_FACTOR_FIELD"),
            (UnitSystem.METRIC, "HYDROSTATIC_GRADIENT_FACTOR_METRIC"),
            (UnitSystem.LAB, "HYDROSTATIC_GRADIENT_FACTOR_LAB"),
            (UnitSystem.SI, "HYDROSTATIC_GRADIENT_FACTOR_SI"),
        ],
    )
    def test_reads_the_constant_of_the_unit_system(
        self, unit_system: UnitSystem, constant: str
    ) -> None:
        assert get_hydrostatic_gradient_factor(unit_system) == getattr(c, constant)

    def test_fresh_water_gradient_in_field_units_is_about_0_433_psi_per_ft(self) -> None:
        assert 62.4 * get_hydrostatic_gradient_factor(UnitSystem.FIELD) == pytest.approx(
            0.433, rel=1e-2
        )

    def test_fresh_water_gradient_in_si_units_is_about_9806_pa_per_m(self) -> None:
        assert 1000.0 * get_hydrostatic_gradient_factor(UnitSystem.SI) == pytest.approx(
            9806.65, rel=1e-3
        )


class TestDates:
    """Elapsed time and calendar dates convert each way in the unit system's time unit."""

    START = datetime(2020, 1, 1)

    def test_each_unit_system_has_a_time_unit(self) -> None:
        assert set(TIME_UNIT_PER_UNIT_SYSTEM) == set(UnitSystem)

    @pytest.mark.parametrize(
        ("unit_system", "elapsed", "expected"),
        [
            (UnitSystem.FIELD, 10.0, timedelta(days=10)),
            (UnitSystem.METRIC, 1.5, timedelta(days=1, hours=12)),
            (UnitSystem.LAB, 36.0, timedelta(days=1, hours=12)),
            (UnitSystem.SI, 3600.0, timedelta(hours=1)),
        ],
    )
    def test_get_current_date(
        self, unit_system: UnitSystem, elapsed: Number, expected: timedelta
    ) -> None:
        date = get_current_date(
            start_date=self.START, elapsed_time=elapsed, unit_system=unit_system
        )
        assert date == self.START + expected

    @pytest.mark.parametrize("unit_system", list(UnitSystem))
    def test_the_two_conversions_are_inverses(self, unit_system: UnitSystem) -> None:
        date = get_current_date(start_date=self.START, elapsed_time=7.25, unit_system=unit_system)
        elapsed = get_current_time(
            start_date=self.START, current_date=date, unit_system=unit_system
        )
        assert elapsed == pytest.approx(7.25)

    def test_get_current_time_in_days(self) -> None:
        elapsed = get_current_time(
            start_date=self.START,
            current_date=self.START + timedelta(days=3, hours=12),
            unit_system=UnitSystem.FIELD,
        )
        assert elapsed == pytest.approx(3.5)


class TestSafeJson:
    """Arrays survive a JSON round trip: small ones as lists, large ones as base64."""

    @pytest.mark.parametrize(
        "values",
        [
            np.arange(6, dtype=np.float64).reshape(2, 3),
            np.arange(10, dtype=np.int32),
            np.linspace(0.0, 1.0, 500, dtype=np.float32),
            np.arange(2000, dtype=np.float64).reshape(20, 100),
            np.arange(60, dtype=np.float64).reshape(3, 4, 5),
        ],
        ids=["small-2d", "small-int", "large-1d", "large-2d", "3d"],
    )
    def test_an_array_round_trips_with_its_dtype_and_shape(
        self, values: NumberArray[AnyDimension]
    ) -> None:
        restored = safe_json_loads(safe_json_dumps({"values": values}))["values"]
        assert restored.dtype == values.dtype
        assert restored.shape == values.shape
        np.testing.assert_array_equal(restored, values)

    def test_arrays_inside_lists_and_nested_dicts_are_decoded(self) -> None:
        data = {"a": [{"b": np.arange(3.0)}], "n": 1, "s": "text"}
        restored = safe_json_loads(safe_json_dumps(data))
        np.testing.assert_array_equal(restored["a"][0]["b"], np.arange(3.0))
        assert restored["n"] == 1 and restored["s"] == "text"

    def test_an_unsupported_object_is_rejected(self) -> None:
        with pytest.raises(TypeError, match="not JSON serializable"):
            safe_json_dumps({"x": object()})


class TestIterateRegions:
    """`iterate_regions` yields each region with a selector for its cells."""

    def test_a_single_region_is_selected_with_a_slice(self) -> None:
        regions = list(iterate_regions(np.array([4, 4, 4])))
        assert len(regions) == 1
        number, selector = regions[0]
        assert number == 4
        assert selector == slice(None)

    def test_several_regions_are_selected_with_masks_in_ascending_order(self) -> None:
        region_index: IntCellArray = np.array([2, 1, 2, 3])
        found = {int(number): selector for number, selector in iterate_regions(region_index)}
        assert list(found) == [1, 2, 3]
        mask: BooleanArray[OneDimension] = found[2]
        np.testing.assert_array_equal(mask, [True, False, True, False])


class TestSmallHelpers:
    """Small predicates and converters."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (np.array([-1.0, 0.0]), False),
            (np.array([-1.0, 0.1]), True),
            (np.array([0.0, 0.0]), False),
            (np.array([]), False),
        ],
    )
    def test_any_positive(self, value: FloatArray[OneDimension], expected: bool) -> None:
        assert any_positive(value) is expected

    def test_none_if_nan(self) -> None:
        assert none_if_nan(float("nan")) is None
        assert none_if_nan(0.0) == 0.0

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(1.0, True), (np.float32(1.0), True), (np.array(1.0), True), (np.ones(2), False)],
    )
    def test_is_scalar_like(self, value: FloatOrArray[AnyDimension], expected: bool) -> None:
        assert is_scalar_like(value) is expected

    def test_close_iterator_closes_a_generator(self) -> None:
        def numbers() -> Iterator[int]:
            yield 1
            yield 2

        generator = numbers()
        next(generator)
        close_iterator(generator)
        with pytest.raises(StopIteration):
            next(generator)

    def test_close_iterator_ignores_an_object_without_close(self) -> None:
        close_iterator(iter([1, 2]))

    def test_close_iterator_logs_and_swallows_a_failing_close(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        class Broken:
            def close(self) -> None:
                raise RuntimeError("cannot close")

        with caplog.at_level("WARNING"):
            close_iterator(Broken())
        assert "cannot close" in caplog.text


class TestDarcyFlowConstant:
    """The constant that turns `k A / L * dp / mu` into a reservoir rate, in each unit system."""

    @pytest.mark.parametrize(
        ("unit_system", "expected"),
        [
            # Textbook values: ft3/day per mD ft/cP/psi, m3/day per mD m/cP/bar, cm3/hr per
            # mD cm/cP/atm, and the SI constant, which is 1
            (UnitSystem.FIELD, 6.3283e-3),
            (UnitSystem.METRIC, 8.5270e-3),
            (UnitSystem.LAB, 3.6),
            (UnitSystem.SI, 1.0),
        ],
    )
    def test_it_matches_the_textbook_value(self, unit_system: UnitSystem, expected: float) -> None:
        assert get_darcy_flow_constant(unit_system) == pytest.approx(expected, rel=1e-4)

    def test_a_face_and_an_nnc_carrying_the_scaled_value_give_the_same_flux(self) -> None:
        from bores.grids.factories.cartesian import make_cartesian_grid
        from bores.reservoir.transmissibility import ConnectionTransmissibilities
        from bores.solvers.topology import build_active_cell_map, build_connections

        geometric = 12.5
        constant = get_darcy_flow_constant(UnitSystem.FIELD)
        active = build_active_cell_map(active_mask=np.ones(2, dtype=bool))

        def rate(*, grid: object, transmissibilities: ConnectionTransmissibilities) -> float:
            connections = build_connections(
                grid=grid,  # type: ignore[arg-type]
                transmissibilities=transmissibilities,
                active=active,
                darcy_constant=constant,
                gravity_constant=0.0,
            )
            assert connections.get_count() == 1
            return float(connections.transmissibility[0] * 100.0 / 2.0)

        by_face = rate(
            grid=make_cartesian_grid(nx=2, ny=1, nz=1, dx=10.0, dy=10.0, dz=5.0),
            transmissibilities=ConnectionTransmissibilities(
                interior=np.array([geometric]),
                boundary=np.zeros(0),
                nnc=None,
                unit_system=UnitSystem.FIELD,
            ),
        )
        by_nnc = rate(
            grid=make_cartesian_grid(
                nx=2,
                ny=1,
                nz=1,
                dx=10.0,
                dy=10.0,
                dz=5.0,
                nnc_cell_indices=np.array([[0, 1]]),
                nnc_transmissibilities=np.array([constant * geometric]),
            ),
            transmissibilities=ConnectionTransmissibilities(
                interior=np.zeros(1),
                boundary=np.zeros(0),
                nnc=np.array([constant * geometric]),
                unit_system=UnitSystem.FIELD,
            ),
        )
        assert by_nnc == pytest.approx(by_face, rel=1e-12)
