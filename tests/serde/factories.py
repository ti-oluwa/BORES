"""Builders shared by the serde tests."""

import attrs
import numpy as np

from bores.serde import Serializable
from bores.types import FloatArray, OneDimension, ThreeDimensions

SMALL_GRID: ThreeDimensions = (6, 5, 4)
"""A grid small enough that every array stays inline in the array stores."""

LARGE_GRID: ThreeDimensions = (20, 20, 12)
"""4800 cells: above the default size at which the array stores write a dataset."""


@attrs.define
class Inner(Serializable):
    """A nested record that holds an array."""

    coefficient: float
    profile: FloatArray[OneDimension]


@attrs.define
class Sample(Serializable):
    """A stand-in for a reservoir state: scalars, optional values, arrays and nesting."""

    step: int
    time: float
    label: str
    note: str | None
    pressure: FloatArray[ThreeDimensions]
    saturation: FloatArray[ThreeDimensions]
    regions: dict[str, Inner]
    tags: list[str] = attrs.field(factory=list)


def make_sample(step: int = 0, *, shape: ThreeDimensions = SMALL_GRID) -> Sample:
    """A sample whose pressure varies per cell and whose saturation is uniform."""
    rng = np.random.default_rng(step)
    return Sample(
        step=step,
        time=1.5 * step,
        label=f"state-{step}",
        note=None if step % 2 == 0 else "odd",
        pressure=rng.random(shape) * 3000.0,
        saturation=np.full(shape, 0.25),
        regions={
            "1": Inner(coefficient=1.0 + step, profile=rng.random(8)),
            "2": Inner(coefficient=2.0 + step, profile=rng.random(8)),
        },
        tags=["a", "b"],
    )


def assert_samples_equal(*, actual: Sample, expected: Sample) -> None:
    """Asserts that two samples hold the same data, bit for bit in the arrays."""
    assert actual.step == expected.step
    assert actual.time == expected.time
    assert actual.label == expected.label
    assert actual.note == expected.note
    assert actual.tags == expected.tags
    assert actual.pressure.dtype == expected.pressure.dtype
    np.testing.assert_array_equal(actual.pressure, expected.pressure)
    np.testing.assert_array_equal(actual.saturation, expected.saturation)
    assert list(actual.regions) == list(expected.regions)
    for key, inner in expected.regions.items():
        assert actual.regions[key].coefficient == inner.coefficient
        np.testing.assert_array_equal(actual.regions[key].profile, inner.profile)
