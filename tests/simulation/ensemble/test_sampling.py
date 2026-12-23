"""Tests for `bores.simulation.ensemble.sampling`."""

import typing

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.simulation.ensemble.sampling import sample_grid, sample_latin_hypercube, sample_uniform

RANGES = {"rate": (5e3, 2e4), "skin": (-2.0, 8.0)}


class TestSampleGrid:
    """`sample_grid` takes every combination, last axis fastest."""

    def test_the_last_axis_changes_fastest(self) -> None:
        samples = sample_grid(rate=[1, 2], skin=["a", "b", "c"])
        assert len(samples) == 6
        assert samples[:3] == [
            {"rate": 1, "skin": "a"},
            {"rate": 1, "skin": "b"},
            {"rate": 1, "skin": "c"},
        ]
        assert samples[3] == {"rate": 2, "skin": "a"}

    def test_no_axes_gives_one_empty_member(self) -> None:
        assert sample_grid() == [{}]

    def test_an_empty_axis_is_refused(self) -> None:
        with pytest.raises(ValidationError, match="rate"):
            sample_grid(rate=[], skin=[1])


@pytest.mark.parametrize("sampler", [sample_uniform, sample_latin_hypercube])
class TestRandomSamplers:
    """Both random samplers are seeded, bounded and plain Python."""

    def test_the_same_seed_gives_the_same_members(self, sampler: typing.Callable) -> None:
        assert sampler(RANGES, count=10, seed=3) == sampler(RANGES, count=10, seed=3)

    def test_another_seed_gives_other_members(self, sampler: typing.Callable) -> None:
        assert sampler(RANGES, count=10, seed=3) != sampler(RANGES, count=10, seed=4)

    def test_values_stay_inside_their_ranges(self, sampler: typing.Callable) -> None:
        for sample in sampler(RANGES, count=50, seed=1):
            for name, (low, high) in RANGES.items():
                assert low <= sample[name] <= high
                assert type(sample[name]) is float

    def test_a_degenerate_range_gives_its_single_value(self, sampler: typing.Callable) -> None:
        samples = sampler({"x": (2.0, 2.0)}, count=4, seed=0)
        assert [sample["x"] for sample in samples] == [2.0] * 4

    @pytest.mark.parametrize(
        ("ranges", "count"),
        [
            ({"x": (1.0, 0.0)}, 3),
            ({"x": (0.0, float("inf"))}, 3),
            ({"x": (0.0, 1.0)}, 0),
        ],
    )
    def test_bad_input_is_refused(
        self, sampler: typing.Callable, ranges: dict, count: int
    ) -> None:
        with pytest.raises(ValidationError):
            sampler(ranges, count=count, seed=0)


class TestSampleLatinHypercube:
    """Each stratum of each parameter is used exactly once."""

    @pytest.mark.parametrize("count", [1, 5, 40])
    def test_every_stratum_holds_one_sample(self, count: int) -> None:
        samples = sample_latin_hypercube(RANGES, count=count, seed=11)
        for name, (low, high) in RANGES.items():
            unit = np.array([sample[name] for sample in samples])
            strata = np.floor((unit - low) / (high - low) * count).astype(int)
            strata = np.minimum(strata, count - 1)
            assert sorted(strata) == list(range(count))

    def test_a_parameter_pairs_its_strata_in_a_shuffled_order(self) -> None:
        samples = sample_latin_hypercube(RANGES, count=30, seed=2)
        first = np.argsort([s["rate"] for s in samples])
        second = np.argsort([s["skin"] for s in samples])
        assert not np.array_equal(first, second)
