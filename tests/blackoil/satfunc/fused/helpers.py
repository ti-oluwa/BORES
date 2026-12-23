"""What the tests of the fused backends share: reading a region both ways and comparing."""

import typing

import numpy as np
import pytest

from bores.blackoil.caches import satfunc as satfunc_cache
from bores.blackoil.caches.satfunc import SatFuncCache, compute_satfunc_cache
from bores.blackoil.satfunc.fused import FusedResult
from bores.blackoil.satfunc.relperm.mixing_rules import MixingRule
from bores.types import FloatArray, OneDimension


def make_saturations(
    size: int, seed: int = 3
) -> tuple[FloatArray[OneDimension], FloatArray[OneDimension], FloatArray[OneDimension]]:
    """Saturations with some cells at the end-points and some that do not add up to one."""
    rng = np.random.default_rng(seed)
    sw = rng.uniform(0.2, 0.9, size)
    sw[::7] = 0.25
    sg = (1.0 - sw) * rng.random(size)
    sg[::11] = 0.0
    so = 1.0 - sw - sg
    so[::13] *= 0.93
    return (
        typing.cast("FloatArray[OneDimension]", sw),
        typing.cast("FloatArray[OneDimension]", so),
        typing.cast("FloatArray[OneDimension]", sg),
    )


def make_state(size: int, seed: int = 5) -> dict[str, typing.Any]:
    """Saturations, with some that do not add up to one, and a history that has reversed."""
    rng = np.random.default_rng(seed)
    sw = rng.uniform(0.2, 0.7, size)
    sg = (1.0 - sw) * rng.random(size) * 0.6
    so = 1.0 - sw - sg
    so[::9] *= 0.95
    peak_gas = np.minimum(sg + rng.uniform(0.0, 0.2, size), 0.7)
    return dict(
        water_saturation=sw,
        oil_saturation=so,
        gas_saturation=sg,
        max_gas_saturation=peak_gas,
        gas_reversal_saturation=peak_gas,
        gas_imbibition_flag=rng.random(size) > 0.3,
        max_water_saturation=np.minimum(sw + rng.uniform(0.0, 0.1, size), 0.9),
        min_water_saturation=np.maximum(sw - rng.uniform(0.0, 0.1, size), 0.2),
        water_imbibition_flag=rng.random(size) > 0.3,
        water_reversal_saturation=np.maximum(sw - 0.05, 0.2),
    )


def compute_both(
    monkeypatch: pytest.MonkeyPatch, **arguments: typing.Any
) -> tuple[SatFuncCache, SatFuncCache]:
    """The cache read through the fused backends and wholly through the tables."""
    fused = compute_satfunc_cache(**arguments)
    with monkeypatch.context() as patch:
        patch.setattr(
            satfunc_cache,
            "evaluate_fused",
            lambda _: FusedResult(relperm=False, capillary_pressure=False),
        )
        tables = compute_satfunc_cache(**arguments)
    return fused, tables


def assert_same(fused: SatFuncCache, tables: SatFuncCache) -> None:
    """Every field of the two caches is equal."""
    for name in SatFuncCache._fields:
        np.testing.assert_array_equal(getattr(fused, name), getattr(tables, name), err_msg=name)


def make_custom_rule() -> MixingRule:
    """A mixing rule of the user's own, which has no compiled form."""

    def take_smaller(*, kro_w: typing.Any, kro_g: typing.Any, **_: typing.Any) -> typing.Any:
        return min(kro_w, kro_g)

    def get_zero_partials(**_: typing.Any) -> typing.Any:
        return (0.0,) * 7

    return MixingRule(func=take_smaller, dfunc=get_zero_partials)
