"""
Three-phase oil relative permeability mixing rules.

A mixing rule builds the three-phase oil relative permeability `kro` from the two
two-phase oil curves, `kro_w` (oil-water system, at the current `Sw`) and `kro_g`
(gas-oil system, at the current `Sg`), together with the water and gas relative
permeabilities and the saturations.

Every registered rule honors the two-phase limits, for any oil endpoint `kr_max`:

- no gas (`Sg = 0`): `kro = kro_w`
- connate water (`Sw = swc`): `kro = kro_g`
- both (`Sw = swc`, `Sg = 0`): `kro = kr_max`

| Rule                  | Character          | Notes                                           |
|-----------------------|--------------------|-------------------------------------------------|
| `baker_linear_rule`   | Moderate | Saturation-weighted interpolation (Baker, 1988), the two oil curves read at their own phase's saturation. |
| `eclipse_rule`        | Moderate (default for decks) | Baker's weights with both oil curves read at the cell's oil saturation. Tabular relative permeability only. |
| `stone_I_rule`        | Moderate           | Stone's first model, Aziz-Settari normalization, Fayers-Matthews `Som`. |
| `stone_II_rule`       | Moderate           | Stone's second model, normalized.              |
| `min_rule`            | Very conservative  | Lower bound: `min(kro_w, kro_g)`.              |

**Rule signature**

```python
kro = rule(
    kro_w,
    kro_g,
    krw,
    krg,
    kr_max,
    water_saturation,
    oil_saturation,
    gas_saturation,
    irreducible_water_saturation,
    residual_oil_saturation_water,
    residual_oil_saturation_gas,
)
```

`kro_w`, `kro_g` and `kr_max` must be on the same scale (both raw, or both divided by
`kr_max` with `kr_max = 1`): every rule is positively homogeneous in them,
`rule(c*kro_w, c*kro_g, krw, krg, c*kr_max, ...) = c * rule(kro_w, kro_g, krw, krg, kr_max, ...)`.
`krw` and `krg` are always the raw two-phase values.

Divisions by saturation ranges, mobile saturation weights and `kr_max` are guarded with
the dtype-aware `c.MINIMUM_MOBILE_PORE_SPACE`, read inside each rule.

At points where a rule is not differentiable (the `min_rule` tie, the cap at `kr_max`),
a one-sided or subgradient convention is used, documented on the rule.

A rule is phase-agnostic. For a system where oil is not the intermediate phase, a
caller applies it to the intermediate phase by passing the phases in the roles the
arguments name: the wetting phase as "water", the intermediate phase as "oil", and the
wetting phase's irreducible saturation as `irreducible_water_saturation`.

References:
    Baker, L. E. (1988). Three-phase relative permeability correlations. SPE 17369, SPE/DOE
        Enhanced Oil Recovery Symposium.
    Stone, H. L. (1970). Probability model for estimating three-phase relative permeability.
        Journal of Petroleum Technology 22(2), 214-218.
    Stone, H. L. (1973). Estimation of three-phase relative permeability and residual oil data.
        Journal of Canadian Petroleum Technology 12(4), 53-61.
    Fayers, F. J. and Matthews, J. D. (1984). Evaluation of normalized Stone's methods for
        estimating three-phase relative permeabilities. SPE Journal 24(2), 224-232.
    Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science Publishers,
        London.

Where the code differs from the published form: Stone I uses the Aziz and Settari normalization
with the minimum oil saturation of Fayers and Matthews; Stone II is normalized by the oil end point
and bounded to `[0, kr_max]` because the published form can go negative at low oil saturation. The
default rule for decks reads both oil curves at the cell's oil saturation, with Baker's weights;
this is the documented behaviour of the deck's default three-phase rule, not a published paper.
"""

import math
import threading
import typing
from collections.abc import Mapping

import attrs
import numba
import numpy as np

from bores.blackoil.satfunc.utils import PARALLEL_SIZE_THRESHOLD, get_floating_dtype
from bores.constants import c
from bores.errors import ValidationError
from bores.types import (
    AnyDimension,
    MixingRuleDFunc,
    MixingRuleFunc,
    MixingRulePartialDerivatives,
    NDimension,
    Number,
    NumberArray,
    NumberOrArray,
    OneDimension,
)

__all__ = [
    "MixingRule",
    "baker_linear_rule",
    "compute_central_difference_partial_derivatives",
    "eclipse_rule",
    "get_builtin_rule_id",
    "get_mixing_rule",
    "get_mixing_rule_partial_derivatives",
    "list_mixing_rules",
    "min_rule",
    "mixing_rule",
    "stone_II_rule",
    "stone_I_rule",
]

MIN_RULE = 0
"""Identifier of `min_rule` in the compiled kernels."""

BAKER_LINEAR_RULE = 1
"""Identifier of `baker_linear_rule` in the compiled kernels."""

STONE_II_RULE = 2
"""Identifier of `stone_II_rule` in the compiled kernels."""

STONE_I_RULE = 3
"""Identifier of `stone_I_rule` in the compiled kernels."""

ECLIPSE_RULE = 4
"""
Identifier of `eclipse_rule`. It mixes with Baker's functions, so a kernel reads it as
`BAKER_LINEAR_RULE` once it has read the oil curves at the oil saturation.
"""


@typing.final
@attrs.mutable
class MixingRule:
    """
    Wraps a mixing-rule callable together with an optional analytical
    partial-derivative function.

    **Construction**:

    Normally produced by the `@mixing_rule` decorator, which registers the
    rule and returns a `MixingRule` instance. You can also build one directly:

    ``python
    my_rule = MixingRule(func=my_func)
    ``

    **Attaching an analytical derivative later**:

    Use `MixingRule.dfunc` as a decorator. The function takes the same keyword
    arguments as the rule and returns the seven partial derivatives, either as a
    `MixingRulePartialDerivatives` dict or as the tuple
    `(dkro_dkro_w, dkro_dkro_g, dkro_dkrw, dkro_dkrg, dkro_dsw, dkro_dso, dkro_dsg)`:

    ``python
    @my_rule.dfunc
    def _(kro_w, kro_g, krw, krg, kr_max,
          water_saturation, oil_saturation, gas_saturation,
          irreducible_water_saturation,
          residual_oil_saturation_water,
          residual_oil_saturation_gas):
        ...
    ``

    **Protocol-compatible objects**:

    If the wrapped callable also has a `partial_derivatives` method (i.e. it
    is a class instance that matches `MixingRuleFunc` and exposes its own
    derivative logic), that method is automatically promoted to `_dfunc`
    during post-initialization.

    Without an analytical derivative, the derivatives are estimated with central
    finite differences.
    """

    func: typing.Union[MixingRuleFunc, "MixingRule"]
    _dfunc: MixingRuleDFunc | None = attrs.field(default=None, alias="dfunc")
    reads_at_oil_saturation: bool = False
    """
    Whether the rule takes the two oil curves read at the cell's oil saturation, `kro_w` at
    `Sw + Sg` and `kro_g` at `Sg + Sw - swc`, instead of each at its own phase's saturation. The tables read the curves there and add the chain-rule terms
    that follow from it.
    """

    takes_exponent: bool = False
    """
    Whether the rule takes the `stone_exponent` argument, an exponent given per saturation
    region. The tables pass it only to a rule for which this is set.
    """

    def __attrs_post_init__(self) -> None:
        # If the wrapped callable advertises its own partial_derivatives,
        # promote it automatically (protocol-compatible class pattern).
        if self._dfunc is None:
            dfunc = getattr(self.func, "partial_derivatives", None)
            if callable(dfunc):
                self._dfunc = typing.cast(MixingRuleDFunc, dfunc)

    def dfunc(self, fn: MixingRuleDFunc, /) -> MixingRuleDFunc:
        """
        Registers an analytical partial-derivative function for
        this mixing rule. See the class docstring for the expected signature.
        """
        self._dfunc = fn
        return fn

    def __call__(
        self,
        kro_w: NumberOrArray[NDimension],
        kro_g: NumberOrArray[NDimension],
        krw: NumberOrArray[NDimension],
        krg: NumberOrArray[NDimension],
        kr_max: NumberOrArray[NDimension],
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        irreducible_water_saturation: NumberOrArray[NDimension],
        residual_oil_saturation_water: NumberOrArray[NDimension],
        residual_oil_saturation_gas: NumberOrArray[NDimension],
        stone_exponent: NumberOrArray[NDimension] | None = None,
    ) -> NumberOrArray[NDimension]:
        extra = {} if stone_exponent is None else {"stone_exponent": stone_exponent}
        return self.func(
            kro_w=kro_w,
            kro_g=kro_g,
            krw=krw,
            krg=krg,
            kr_max=kr_max,
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            irreducible_water_saturation=irreducible_water_saturation,
            residual_oil_saturation_water=residual_oil_saturation_water,
            residual_oil_saturation_gas=residual_oil_saturation_gas,
            **extra,
        )

    def partial_derivatives(
        self,
        kro_w: NumberOrArray[NDimension],
        kro_g: NumberOrArray[NDimension],
        krw: NumberOrArray[NDimension],
        krg: NumberOrArray[NDimension],
        kr_max: NumberOrArray[NDimension],
        water_saturation: NumberOrArray[NDimension],
        oil_saturation: NumberOrArray[NDimension],
        gas_saturation: NumberOrArray[NDimension],
        irreducible_water_saturation: NumberOrArray[NDimension],
        residual_oil_saturation_water: NumberOrArray[NDimension],
        residual_oil_saturation_gas: NumberOrArray[NDimension],
        epsilon: Number | None = None,
        stone_exponent: NumberOrArray[NDimension] | None = None,
    ) -> MixingRulePartialDerivatives:
        """
        Returns the seven partial derivatives of this mixing rule.

        If an analytical derivative function has been registered (via
        `@rule.dfunc` or auto-detected from `func.partial_derivatives`),
        it is called directly. Otherwise the derivatives are estimated with
        central finite differences.

        The derivatives are with respect to the rule's own arguments, treating the
        three saturations as independent. The chain-rule terms from `kro_w`, `kro_g`,
        `krw` and `krg` back to the physical saturations are assembled by the caller.

        :param kro_w: Two-phase oil relative permeability, oil-water system.
        :param kro_g: Two-phase oil relative permeability, gas-oil system.
        :param krw: Two-phase water relative permeability.
        :param krg: Two-phase gas relative permeability.
        :param kr_max: Oil relative permeability at connate water, on the same scale
            as `kro_w` and `kro_g`.
        :param water_saturation: Current water saturation.
        :param oil_saturation: Current oil saturation.
        :param gas_saturation: Current gas saturation.
        :param irreducible_water_saturation: Connate/irreducible water saturation.
        :param residual_oil_saturation_water: Residual oil saturation to water flood.
        :param residual_oil_saturation_gas: Residual oil saturation to gas flood.
        :param epsilon: Step size for central differences (fallback path only).
            Defaults to the `FINITE_DIFFERENCE_EPSILON` constant.
        :param stone_exponent: The exponent of a rule with `takes_exponent`, else `None`.
        :return: A `MixingRulePartialDerivatives` dictionary.
        """
        if epsilon is None:
            epsilon = c.FINITE_DIFFERENCE_EPSILON
        extra = {} if stone_exponent is None else {"stone_exponent": stone_exponent}
        if self._dfunc is not None:
            derivatives = self._dfunc(
                kro_w=kro_w,
                kro_g=kro_g,
                krw=krw,
                krg=krg,
                kr_max=kr_max,
                water_saturation=water_saturation,
                oil_saturation=oil_saturation,
                gas_saturation=gas_saturation,
                irreducible_water_saturation=irreducible_water_saturation,
                residual_oil_saturation_water=residual_oil_saturation_water,
                residual_oil_saturation_gas=residual_oil_saturation_gas,
                **extra,
            )
            if isinstance(derivatives, Mapping):
                return derivatives  # type: ignore[return-value]

            return MixingRulePartialDerivatives(
                dkro_dkro_w=derivatives[0],
                dkro_dkro_g=derivatives[1],
                dkro_dkrw=derivatives[2],
                dkro_dkrg=derivatives[3],
                dkro_dsw_explicit=derivatives[4],
                dkro_dso_explicit=derivatives[5],
                dkro_dsg_explicit=derivatives[6],
            )
        return compute_central_difference_partial_derivatives(
            rule=self,
            kro_w=kro_w,
            kro_g=kro_g,
            krw=krw,
            krg=krg,
            kr_max=kr_max,
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            irreducible_water_saturation=irreducible_water_saturation,
            residual_oil_saturation_water=residual_oil_saturation_water,
            residual_oil_saturation_gas=residual_oil_saturation_gas,
            epsilon=epsilon,
        )

    def __reduce__(self) -> tuple[typing.Any, tuple[typing.Any, ...]]:
        """
        Pickles a registered rule by its name, so the copy is the registered rule of the process
        that loads it (and a built-in stays recognised by the compiled kernels). Other rules
        pickle their functions, which must then be importable module-level functions.

        :returns: What `pickle` needs to rebuild the rule.
        """
        name = _registered_name(self)
        if name is not None:
            return (get_mixing_rule, (name,))
        return (_rebuild_mixing_rule, (self.func, self._dfunc, self.reads_at_oil_saturation))

    def __str__(self) -> str:
        return (
            str(self.func.__name__)  # type: ignore[attr-defined]
            if hasattr(self.func, "__name__")
            else repr(self.func)
        )

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(func={self.func!r}, dfunc={self._dfunc!r})"

    def __hash__(self) -> int:
        def resolve_callable_identity(obj: typing.Any):
            # unwrap nested `MixingRule`
            if isinstance(obj, MixingRule):
                return resolve_callable_identity(obj.func)
            return id(obj)

        func_id = resolve_callable_identity(self.func)
        dfunc_id = id(self._dfunc) if self._dfunc is not None else 0
        return hash((func_id, dfunc_id))


def compute_central_difference_partial_derivatives(
    rule: MixingRuleFunc,
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
    epsilon: Number | None = None,
) -> MixingRulePartialDerivatives:
    """
    Computes the seven partial derivatives of a mixing rule by central finite
    differences. Used when a rule has no analytical derivative.

    The step is `epsilon` for saturations and `epsilon * max(1, |x|)` for the relative
    permeabilities. The endpoints and `kr_max` are held fixed.

    :param rule: The mixing rule callable.
    :param kro_w: Two-phase oil relative permeability, oil-water system.
    :param kro_g: Two-phase oil relative permeability, gas-oil system.
    :param krw: Two-phase water relative permeability.
    :param krg: Two-phase gas relative permeability.
    :param kr_max: Oil relative permeability at connate water.
    :param water_saturation: Water saturation.
    :param oil_saturation: Oil saturation.
    :param gas_saturation: Gas saturation.
    :param irreducible_water_saturation: Connate/irreducible water saturation.
    :param residual_oil_saturation_water: Residual oil saturation to water flood.
    :param residual_oil_saturation_gas: Residual oil saturation to gas flood.
    :param epsilon: Base step size.
        Defaults to the `FINITE_DIFFERENCE_EPSILON` constant.
    :return: A `MixingRulePartialDerivatives` dictionary.
    """
    if epsilon is None:
        epsilon = c.FINITE_DIFFERENCE_EPSILON
    base = {
        "kro_w": kro_w,
        "kro_g": kro_g,
        "krw": krw,
        "krg": krg,
        "kr_max": kr_max,
        "water_saturation": water_saturation,
        "oil_saturation": oil_saturation,
        "gas_saturation": gas_saturation,
        "irreducible_water_saturation": irreducible_water_saturation,
        "residual_oil_saturation_water": residual_oil_saturation_water,
        "residual_oil_saturation_gas": residual_oil_saturation_gas,
    }
    is_saturation = {"water_saturation", "oil_saturation", "gas_saturation"}

    def partial(name: str) -> NumberOrArray[AnyDimension]:
        value = np.asarray(base[name], dtype=np.float64)
        step = epsilon if name in is_saturation else epsilon * np.maximum(1.0, np.abs(value))
        plus = dict(base, **{name: value + step})  # type: ignore[operator]
        minus = dict(base, **{name: value - step})  # type: ignore[operator]
        return (rule(**plus) - rule(**minus)) / (2.0 * step)  # type: ignore[call-arg]

    return MixingRulePartialDerivatives(
        dkro_dkro_w=partial("kro_w"),
        dkro_dkro_g=partial("kro_g"),
        dkro_dkrw=partial("krw"),
        dkro_dkrg=partial("krg"),
        dkro_dsw_explicit=partial("water_saturation"),
        dkro_dso_explicit=partial("oil_saturation"),
        dkro_dsg_explicit=partial("gas_saturation"),
    )


MIXING_RULES: dict[str, MixingRule] = {}
"""Registry of mixing rule functions."""
_lock = threading.Lock()


@typing.overload
def mixing_rule(func: MixingRuleFunc | MixingRule) -> MixingRule: ...
@typing.overload
def mixing_rule(
    func: None = None, name: str | None = None, override: bool = False
) -> typing.Callable[[MixingRuleFunc | MixingRule], MixingRule]: ...
@typing.overload
def mixing_rule(
    func: MixingRuleFunc | MixingRule, name: str | None = None, override: bool = False
) -> MixingRule: ...


def mixing_rule(
    func: MixingRuleFunc | MixingRule | None = None,
    name: str | None = None,
    override: bool = False,
) -> MixingRule | typing.Callable[[MixingRuleFunc | MixingRule], MixingRule]:
    """
    Registers a mixing rule function or `MixingRule` instance.

    **Behaviour**:

    - If `func` is a plain callable (matching `MixingRuleFunc`), it is wrapped
      in a new `MixingRule` and the wrapper is registered.
    - If `func` is already a `MixingRule`, it is registered as-is.
    - The registered (and possibly newly wrapped) `MixingRule` is returned, so
      the decorated name in the module namespace holds a `MixingRule`, not a
      bare function.

    **Plain function**:

    ```python
    @mixing_rule
    def my_rule(
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    ):
        return np.minimum(kro_w, kro_g)
    ```

    **Protocol-compatible class**:

    ```python
    class MyRule:
        def __call__(self, *, kro_w, kro_g, krw, krg, kr_max, ...): ...
        def partial_derivatives(self, *, kro_w, kro_g, krw, krg, kr_max, ...): ...

    my_rule = mixing_rule(MyRule())
    ```

    **With keyword arguments**:

    ```python
    @mixing_rule(name="custom", override=True)
    def my_rule(...): ...
    ```

    A custom rule should honor the two-phase limits described in the module docstring.

    :param func: The function or `MixingRule` to register. When omitted, the
        decorator is called with keyword arguments and returns a one-argument decorator.
    :param name: Registry key. Defaults to `func.__name__`.
    :param override: If `False` (default), raises on duplicate names.
    :return: The registered `MixingRule` instance.
    """

    def register(f: MixingRuleFunc | MixingRule, /) -> MixingRule:
        # Determine the registry key
        rule_name = name or getattr(f, "__name__", None)
        if rule_name is None:
            raise ValueError(
                "Mixing rule must have a `__name__` attribute or `name` must be provided."
            )

        # Wrap plain callables; pass `MixingRule` instances through
        if isinstance(f, MixingRule):
            rule = f
        else:
            rule = MixingRule(func=f)

        with _lock:
            if rule_name in MIXING_RULES and not override:
                raise ValidationError(
                    f"Mixing rule '{rule_name}' is already registered. "
                    "Use `override=True` or provide a different name."
                )
            MIXING_RULES[rule_name] = rule
        return rule

    if func is None:
        return register
    return register(func)


def _registered_name(rule: MixingRule) -> str | None:
    """
    Returns the name `rule` is registered under, or `None` if it is not registered or is a
    built-in whose function or derivative has been replaced since (a registered copy would differ).

    :param rule: The rule to look up.
    :returns: The registry name.
    """
    with _lock:
        names = [name for name, registered in MIXING_RULES.items() if registered is rule]
    if not names:
        return None
    for builtin, _, func, dfunc in BUILTIN_RULES:
        if builtin is rule and not (rule.func is func and rule._dfunc is dfunc):
            return None
    return names[0]


def _rebuild_mixing_rule(
    func: typing.Any, dfunc: typing.Any, reads_at_oil_saturation: bool
) -> MixingRule:
    """
    Rebuilds an unregistered rule from its pickled parts.

    :param func: The mixing function.
    :param dfunc: The analytical partial derivatives, or `None`.
    :param reads_at_oil_saturation: Whether the rule reads the oil curves at the oil saturation.
    :returns: The rule.
    """
    return MixingRule(func=func, dfunc=dfunc, reads_at_oil_saturation=reads_at_oil_saturation)


def list_mixing_rules() -> list[str]:
    """
    Lists all registered mixing rule names.

    :return: List of registered mixing rule names.
    """
    with _lock:
        return list(MIXING_RULES.keys())


def get_mixing_rule(name: str) -> MixingRule:
    """
    Gets a registered mixing rule function by name.

    :param name: Registered name of the mixing rule.
    :return: Mixing rule function.
    :raises ValidationError: If the mixing rule is not registered.
    """
    with _lock:
        if name in MIXING_RULES:
            return MIXING_RULES[name]
    raise ValidationError(
        f"Mixing rule '{name}' is not registered. Use `@mixing_rule` to register."
    )


def get_mixing_rule_partial_derivatives(
    rule: MixingRule | MixingRuleFunc,
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
    epsilon: Number | None = None,
    stone_exponent: NumberOrArray[NDimension] | None = None,
) -> MixingRulePartialDerivatives:
    """
    Computes the partial derivatives of a mixing rule with respect to each of its
    seven varying arguments, using the analytical derivative when the rule has
    one and central differences otherwise.

    The returned dictionary holds:

    - `dkro_dkro_w`, `dkro_dkro_g`: sensitivity to the two-phase oil kr values.
    - `dkro_dkrw`, `dkro_dkrg`: sensitivity to the water and gas kr values.
    - `dkro_dsw_explicit`, `dkro_dso_explicit`, `dkro_dsg_explicit`: the explicit
      dependence on each saturation argument.

    :param rule: The mixing rule callable.
    :param kro_w: Two-phase oil relative permeability, oil-water system.
    :param kro_g: Two-phase oil relative permeability, gas-oil system.
    :param krw: Two-phase water relative permeability.
    :param krg: Two-phase gas relative permeability.
    :param kr_max: Oil relative permeability at connate water.
    :param water_saturation: Water saturation.
    :param oil_saturation: Oil saturation.
    :param gas_saturation: Gas saturation.
    :param irreducible_water_saturation: Connate/irreducible water saturation.
    :param residual_oil_saturation_water: Residual oil saturation to water flood.
    :param residual_oil_saturation_gas: Residual oil saturation to gas flood.
    :param epsilon: Finite difference step size (fallback path only).
        Defaults to the `FINITE_DIFFERENCE_EPSILON` constant.
    :param stone_exponent: The exponent of a rule with `takes_exponent`, else `None`.
    :return: A `MixingRulePartialDerivatives` dictionary.
    """
    if epsilon is None:
        epsilon = c.FINITE_DIFFERENCE_EPSILON
    if isinstance(rule, MixingRule):
        return rule.partial_derivatives(
            kro_w=kro_w,
            kro_g=kro_g,
            krw=krw,
            krg=krg,
            kr_max=kr_max,
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            irreducible_water_saturation=irreducible_water_saturation,
            residual_oil_saturation_water=residual_oil_saturation_water,
            residual_oil_saturation_gas=residual_oil_saturation_gas,
            epsilon=epsilon,
            stone_exponent=stone_exponent,
        )
    return compute_central_difference_partial_derivatives(
        rule=rule,
        kro_w=kro_w,
        kro_g=kro_g,
        krw=krw,
        krg=krg,
        kr_max=kr_max,
        water_saturation=water_saturation,
        oil_saturation=oil_saturation,
        gas_saturation=gas_saturation,
        irreducible_water_saturation=irreducible_water_saturation,
        residual_oil_saturation_water=residual_oil_saturation_water,
        residual_oil_saturation_gas=residual_oil_saturation_gas,
        epsilon=epsilon,
    )


def _prepare_rule_inputs(
    *values: NumberOrArray[NDimension],
) -> tuple[tuple[int, ...], tuple[NumberArray[OneDimension], ...]]:
    """
    Broadcasts the inputs of a rule to a common shape and flatten them to float64 arrays
    for the jitted loops.

    A single-element input (e.g. a scalar endpoint) is passed as a one-element array that
    the loops read at index 0, so it is not copied to the full size.

    :param values: Rule arguments.
    :return: Two-tuple of the broadcast shape and the flattened arguments.
    """
    arrays = [np.asarray(value, dtype=np.float64) for value in values]
    shape = np.broadcast_shapes(*(array.shape for array in arrays))
    prepared = tuple(
        array.reshape(1)
        if array.size == 1
        else np.ascontiguousarray(np.broadcast_to(array, shape)).ravel()
        for array in arrays
    )
    return shape, prepared


def _restore_shape(
    flat: NumberArray[OneDimension],
    shape: tuple[int, ...],
) -> NumberOrArray[NDimension]:
    """Reshapes a loop result to the broadcast shape (a scalar for scalar inputs)."""
    result = flat.reshape(shape)
    return result[()] if result.ndim == 0 else result  # type: ignore[return-value]


def run_rule(
    loop: typing.Callable[..., None],
    parallel_loop: typing.Callable[..., None],
    like: NumberOrArray[NDimension],
    *values: NumberOrArray[NDimension],
) -> NumberOrArray[NDimension]:
    """
    Runs a jitted value loop and returns the result in the floating dtype of `like`.

    The result is written straight into an array of that dtype. `parallel_loop` is used once the
    number of elements reaches `PARALLEL_SIZE_THRESHOLD`, `loop` otherwise. The guard
    `c.MINIMUM_MOBILE_PORE_SPACE` is read here, at call time, so it follows the active dtype.
    """
    shape, arrays = _prepare_rule_inputs(*values)
    size = math.prod(shape)
    flat = np.empty(size, dtype=get_floating_dtype(like))
    selected = parallel_loop if size >= PARALLEL_SIZE_THRESHOLD else loop
    selected(*arrays, size, c.MINIMUM_MOBILE_PORE_SPACE, flat)
    return _restore_shape(flat=flat, shape=shape)


def run_rule_derivatives(
    loop: typing.Callable[..., tuple[NumberArray[OneDimension], ...]],
    parallel_loop: typing.Callable[..., tuple[NumberArray[OneDimension], ...]],
    *values: NumberOrArray[NDimension],
) -> tuple[
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
]:
    """
    Runs a jitted derivative loop and returns the seven partial derivatives.

    `parallel_loop` is used once the number of elements reaches `PARALLEL_SIZE_THRESHOLD`,
    `loop` otherwise.
    """
    shape, arrays = _prepare_rule_inputs(*values)
    size = math.prod(shape)
    selected = parallel_loop if size >= PARALLEL_SIZE_THRESHOLD else loop
    outputs = selected(*arrays, size, c.MINIMUM_MOBILE_PORE_SPACE)
    return typing.cast(
        "tuple[NumberOrArray[NDimension], NumberOrArray[NDimension], NumberOrArray[NDimension], NumberOrArray[NDimension], NumberOrArray[NDimension], NumberOrArray[NDimension], NumberOrArray[NDimension]]",
        tuple(_restore_shape(flat=output, shape=shape) for output in outputs),
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def element_at(array: NumberArray[OneDimension], index: int) -> Number:
    """Returns element `index` of `array`, or its only element when it holds a single value."""
    return array[0] if array.size == 1 else array[index]  # type: ignore[return-value]


@numba.njit(cache=True, inline="always", error_model="numpy")
def _min_value(kro_w: Number, kro_g: Number) -> Number:
    return min(kro_w, kro_g)


@numba.njit(cache=True, inline="always", error_model="numpy")
def _min_derivatives(
    kro_w: Number, kro_g: Number
) -> tuple[Number, Number, Number, Number, Number, Number, Number]:
    if kro_w < kro_g:
        return 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    if kro_w > kro_g:
        return 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    return 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0


@numba.njit(cache=True, error_model="numpy")
def _min_value_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in range(size):
        out[i] = _min_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
        )


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _min_value_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in numba.prange(size):  # type: ignore
        out[i] = _min_value(
            kro_w=element_at(array=kw, index=i), kro_g=element_at(array=kg, index=i)
        )


@numba.njit(cache=True, error_model="numpy")
def _min_derivative_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in range(size):
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _min_derivatives(
            kro_w=element_at(array=kw, index=i), kro_g=element_at(array=kg, index=i)
        )
    return d0, d1, d2, d3, d4, d5, d6


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _min_derivative_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in numba.prange(size):  # type: ignore
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _min_derivatives(
            kro_w=element_at(array=kw, index=i), kro_g=element_at(array=kg, index=i)
        )
    return d0, d1, d2, d3, d4, d5, d6


@mixing_rule
def min_rule(
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
) -> NumberOrArray[NDimension]:
    """
    Returns minimum rule: `kro = min(kro_w, kro_g)`.

    A conservative lower bound on the three-phase oil relative permeability. It
    honors the two-phase limits because `kro_g = kr_max >= kro_w` with no gas and
    `kro_w = kr_max >= kro_g` at connate water.
    """
    return run_rule(  # type: ignore[arg-type]
        _min_value_loop,
        _min_value_parallel_loop,
        kro_w,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    )


@min_rule.dfunc
def _(
    *,
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
) -> tuple[
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
]:
    """
    Derivatives of the minimum rule. At a tie (`kro_w == kro_g`) the subgradient
    convention is used: both derivatives are 0.5.
    """
    return run_rule_derivatives(  # type: ignore[arg-type]
        _min_derivative_loop,
        _min_derivative_parallel_loop,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def _baker_value(
    kro_w: Number,
    kro_g: Number,
    water_saturation: Number,
    gas_saturation: Number,
    irreducible_water_saturation: Number,
    minimum_mobile_pore_space: Number,
) -> Number:
    gas = max(gas_saturation, 0.0)
    mobile_water = max(water_saturation - irreducible_water_saturation, 0.0)
    total = gas + mobile_water
    if total <= minimum_mobile_pore_space:
        return 0.5 * (kro_w + kro_g)
    return (gas * kro_g + mobile_water * kro_w) / total


@numba.njit(cache=True, inline="always", error_model="numpy")
def _baker_derivatives(
    kro_w: Number,
    kro_g: Number,
    water_saturation: Number,
    gas_saturation: Number,
    irreducible_water_saturation: Number,
    minimum_mobile_pore_space: Number,
) -> tuple[Number, Number, Number, Number, Number, Number, Number]:
    gas = max(gas_saturation, 0.0)
    mobile_water = max(water_saturation - irreducible_water_saturation, 0.0)
    total = gas + mobile_water
    if total <= minimum_mobile_pore_space:
        return 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0

    d_sw = (
        gas * (kro_w - kro_g) / (total * total)
        if water_saturation > irreducible_water_saturation
        else 0.0
    )
    d_sg = mobile_water * (kro_g - kro_w) / (total * total)
    return mobile_water / total, gas / total, 0.0, 0.0, d_sw, 0.0, d_sg


@numba.njit(cache=True, error_model="numpy")
def _baker_value_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in range(size):
        out[i] = _baker_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            water_saturation=element_at(array=sw, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            minimum_mobile_pore_space=epsilon,
        )


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _baker_value_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in numba.prange(size):  # type: ignore
        out[i] = _baker_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            water_saturation=element_at(array=sw, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            minimum_mobile_pore_space=epsilon,
        )


@numba.njit(cache=True, error_model="numpy")
def _baker_derivative_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in range(size):
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _baker_derivatives(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            water_saturation=element_at(array=sw, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            minimum_mobile_pore_space=epsilon,
        )
    return d0, d1, d2, d3, d4, d5, d6


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _baker_derivative_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in numba.prange(size):  # type: ignore
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _baker_derivatives(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            water_saturation=element_at(array=sw, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            minimum_mobile_pore_space=epsilon,
        )
    return d0, d1, d2, d3, d4, d5, d6


@mixing_rule
def baker_linear_rule(
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
) -> NumberOrArray[NDimension]:
    """
    Returns Baker's saturation-weighted interpolation (Baker, 1988), the default:

        kro = (Sg * kro_g + (Sw - swc) * kro_w) / (Sg + (Sw - swc))

    with `Sw - swc` floored at zero. Honors the two-phase limits exactly. At the
    corner `Sw = swc, Sg = 0` the weights vanish (below `c.MINIMUM_MOBILE_PORE_SPACE`)
    and the rule returns the mean of `kro_w` and `kro_g`, which both equal `kr_max` there.
    """
    return run_rule(  # type: ignore[arg-type]
        _baker_value_loop,
        _baker_value_parallel_loop,
        kro_w,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    )


@baker_linear_rule.dfunc
def _(
    *,
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
) -> tuple[
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
]:
    """
    Derivatives of Baker's rule. With `W = Sw - swc` (floored at 0) and `T = Sg + W`:

        d/dkro_w = W / T          d/dkro_g = Sg / T
        d/dSw    = Sg (kro_w - kro_g) / T²     (zero when Sw <= swc)
        d/dSg    = W (kro_g - kro_w) / T²
        d/dSo    = 0

    At the degenerate corner (`T` below `c.MINIMUM_MOBILE_PORE_SPACE`) the value is the
    mean of the two curves, so the kr derivatives are 0.5 and the saturation derivatives
    are 0.
    """
    return run_rule_derivatives(  # type: ignore[arg-type]
        _baker_derivative_loop,
        _baker_derivative_parallel_loop,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    )


eclipse_rule = mixing_rule(
    MixingRule(
        func=baker_linear_rule.func,
        dfunc=baker_linear_rule._dfunc,
        reads_at_oil_saturation=True,
    ),
    name="eclipse_rule",
)
"""
Baker's weights `kro = (Sg * kro_g + (Sw - swc) * kro_w) / (Sg + Sw - swc)` with `kro_w` read at
`Sw + Sg` and `kro_g` at `Sg + Sw - swc`, which is the default oil model for decks. Both
curves are then read where the oil saturation puts them, so the oil mobility falls with both
phases at once. It agrees with `baker_linear_rule` only where `Sw = swc` or `Sg = 0`.

The rule's own partials are those of Baker's. The tables, which read the curves, add the terms
for the curves' own slopes along both saturations.
"""


def require_own_saturation_curves(rule: typing.Any, *, owner: str) -> None:
    """
    Raises if a rule reads the oil curves at the oil saturation, for a model that cannot.

    :param rule: The mixing rule.
    :param owner: What is being built, for the message.
    :raises ValidationError: If `rule.reads_at_oil_saturation`.
    """
    if getattr(rule, "reads_at_oil_saturation", False):
        name = next((name for name, known in MIXING_RULES.items() if known is rule), str(rule))
        raise ValidationError(
            f"{owner} cannot use `{name}`, which reads the two oil curves at the oil saturation "
            "and so needs tabular relative permeability without hysteresis. "
            "Use `baker_linear_rule`, or a tabular table."
        )


@numba.njit(cache=True, inline="always", error_model="numpy")
def _stone_II_value(
    kro_w: Number,
    kro_g: Number,
    krw: Number,
    krg: Number,
    kr_max: Number,
    minimum_mobile_pore_space: Number,
) -> Number:
    krocw = max(kr_max, minimum_mobile_pore_space)
    raw = krocw * ((kro_w / krocw + krw) * (kro_g / krocw + krg) - krw - krg)
    return min(max(raw, 0.0), krocw)


@numba.njit(cache=True, inline="always", error_model="numpy")
def _stone_II_derivatives(
    kro_w: Number,
    kro_g: Number,
    krw: Number,
    krg: Number,
    kr_max: Number,
    minimum_mobile_pore_space: Number,
) -> tuple[Number, Number, Number, Number, Number, Number, Number]:
    krocw = max(kr_max, minimum_mobile_pore_space)
    a = kro_w / krocw + krw
    b = kro_g / krocw + krg
    raw = krocw * (a * b - krw - krg)
    if raw > 0.0 and raw < krocw:
        return b, a, krocw * (b - 1.0), krocw * (a - 1.0), 0.0, 0.0, 0.0
    return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0


@numba.njit(cache=True, error_model="numpy")
def _stone_II_value_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in range(size):
        out[i] = _stone_II_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            krw=element_at(array=rw, index=i),
            krg=element_at(array=rg, index=i),
            kr_max=element_at(array=km, index=i),
            minimum_mobile_pore_space=epsilon,
        )


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _stone_II_value_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in numba.prange(size):  # type: ignore
        out[i] = _stone_II_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            krw=element_at(array=rw, index=i),
            krg=element_at(array=rg, index=i),
            kr_max=element_at(array=km, index=i),
            minimum_mobile_pore_space=epsilon,
        )


@numba.njit(cache=True, error_model="numpy")
def _stone_II_derivative_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in range(size):
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _stone_II_derivatives(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            krw=element_at(array=rw, index=i),
            krg=element_at(array=rg, index=i),
            kr_max=element_at(array=km, index=i),
            minimum_mobile_pore_space=epsilon,
        )
    return d0, d1, d2, d3, d4, d5, d6


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _stone_II_derivative_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in numba.prange(size):  # type: ignore
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _stone_II_derivatives(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            krw=element_at(array=rw, index=i),
            krg=element_at(array=rg, index=i),
            kr_max=element_at(array=km, index=i),
            minimum_mobile_pore_space=epsilon,
        )
    return d0, d1, d2, d3, d4, d5, d6


@mixing_rule
def stone_II_rule(
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
) -> NumberOrArray[NDimension]:
    """
    Returns Stone's second model (Stone, 1973), normalized by the oil endpoint `krocw = kr_max`:

        kro = krocw * [(kro_w / krocw + krw) * (kro_g / krocw + krg) - (krw + krg)]

    The result is bounded to `[0, kr_max]`. Stone II can go negative at low oil
    saturation and can slightly exceed the oil endpoint, and neither is physical.
    """
    return run_rule(  # type: ignore[arg-type]
        _stone_II_value_loop,
        _stone_II_value_parallel_loop,
        kro_w,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    )


@stone_II_rule.dfunc
def _(
    *,
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
) -> tuple[
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
]:
    """
    Derivatives of Stone II. With `A = kro_w/krocw + krw` and `B = kro_g/krocw + krg`:

        d/dkro_w = B     d/dkro_g = A
        d/dkrw   = krocw (B - 1)     d/dkrg = krocw (A - 1)

    All are zero where the result is bounded (at 0 or at `krocw`). There is no explicit
    saturation dependence.
    """
    return run_rule_derivatives(  # type: ignore[arg-type]
        _stone_II_derivative_loop,
        _stone_II_derivative_parallel_loop,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
    )


@numba.njit(cache=True, inline="always", error_model="numpy")
def _stone_I_terms(
    kro_w: Number,
    kro_g: Number,
    kr_max: Number,
    water_saturation: Number,
    oil_saturation: Number,
    gas_saturation: Number,
    irreducible_water_saturation: Number,
    residual_oil_saturation_water: Number,
    residual_oil_saturation_gas: Number,
    minimum_mobile_pore_space: Number,
    exponent: Number = 1.0,
) -> tuple[bool, Number, Number, bool, Number, Number, Number, Number, Number, Number, Number]:
    """
    Returns intermediate quantities of Stone I (Aziz-Settari normalization, with the
    Fayers-Matthews minimum oil saturation).

        alpha = 1 - Sg / (1 - swc - sorg)              clipped to [0, 1]
        Som   = alpha * sorw + (1 - alpha) * sorg
        D     = 1 - swc - Som
        So*   = (So - Som) / D,   Sw* = (Sw - swc) / D,   Sg* = Sg / D
        Y     = 1 - Sw*,          Z   = 1 - Sg*
        kro   = (kro_w * kro_g / krocw) * (So* / (Y * Z)) ** exponent

    where `Sw - swc` is floored at zero. An `exponent` of 1 gives Stone's form with no power
    taken.

    :return: `(usable, krocw, gas_range, alpha_active, D, So*, Sw - swc, Y, Z, C, kro)`.
        `usable` is False where `So <= Som` or a denominator is below
        `minimum_mobile_pore_space`; `kro` is then 0.
    """
    krocw = max(kr_max, minimum_mobile_pore_space)
    gas_range = max(
        1.0 - irreducible_water_saturation - residual_oil_saturation_gas, minimum_mobile_pore_space
    )
    alpha_raw = 1.0 - gas_saturation / gas_range
    alpha = min(max(alpha_raw, 0.0), 1.0)
    alpha_active = bool(alpha_raw > 0.0 and alpha_raw < 1.0)
    som = residual_oil_saturation_gas + alpha * (
        residual_oil_saturation_water - residual_oil_saturation_gas
    )
    mobile_range = 1.0 - irreducible_water_saturation - som
    excess_oil = oil_saturation - som
    mobile_water = max(water_saturation - irreducible_water_saturation, 0.0)
    if excess_oil > 0.0 and mobile_range > minimum_mobile_pore_space:
        so_star = excess_oil / mobile_range
        y = 1.0 - mobile_water / mobile_range
        z = 1.0 - gas_saturation / mobile_range
        if y > minimum_mobile_pore_space and z > minimum_mobile_pore_space:
            c = kro_w * kro_g / krocw
            return (
                True,
                krocw,
                gas_range,
                alpha_active,
                mobile_range,
                so_star,
                mobile_water,
                y,
                z,
                c,
                (
                    c * so_star / (y * z)
                    if exponent == 1.0
                    else c * (so_star / (y * z)) ** exponent
                ),
            )
    return (False, krocw, gas_range, alpha_active, 1.0, 0.0, mobile_water, 1.0, 1.0, 0.0, 0.0)


@numba.njit(cache=True, inline="always", error_model="numpy")
def _stone_I_value(
    kro_w: Number,
    kro_g: Number,
    kr_max: Number,
    water_saturation: Number,
    oil_saturation: Number,
    gas_saturation: Number,
    irreducible_water_saturation: Number,
    residual_oil_saturation_water: Number,
    residual_oil_saturation_gas: Number,
    minimum_mobile_pore_space: Number,
    exponent: Number = 1.0,
) -> Number:
    terms = _stone_I_terms(
        kro_w=kro_w,
        kro_g=kro_g,
        kr_max=kr_max,
        water_saturation=water_saturation,
        oil_saturation=oil_saturation,
        gas_saturation=gas_saturation,
        irreducible_water_saturation=irreducible_water_saturation,
        residual_oil_saturation_water=residual_oil_saturation_water,
        residual_oil_saturation_gas=residual_oil_saturation_gas,
        minimum_mobile_pore_space=minimum_mobile_pore_space,
        exponent=exponent,
    )
    return min(max(terms[10], 0.0), terms[1])


@numba.njit(cache=True, inline="always", error_model="numpy")
def _stone_I_derivatives(
    kro_w: Number,
    kro_g: Number,
    kr_max: Number,
    water_saturation: Number,
    oil_saturation: Number,
    gas_saturation: Number,
    irreducible_water_saturation: Number,
    residual_oil_saturation_water: Number,
    residual_oil_saturation_gas: Number,
    minimum_mobile_pore_space: Number,
    exponent: Number = 1.0,
) -> tuple[Number, Number, Number, Number, Number, Number, Number]:
    usable, krocw, gas_range, alpha_active, d, so_star, mobile_water, y, z, c, raw = (
        _stone_I_terms(
            kro_w=kro_w,
            kro_g=kro_g,
            kr_max=kr_max,
            water_saturation=water_saturation,
            oil_saturation=oil_saturation,
            gas_saturation=gas_saturation,
            irreducible_water_saturation=irreducible_water_saturation,
            residual_oil_saturation_water=residual_oil_saturation_water,
            residual_oil_saturation_gas=residual_oil_saturation_gas,
            minimum_mobile_pore_space=minimum_mobile_pore_space,
            exponent=exponent,
        )
    )
    if not (usable and raw > 0.0 and raw < krocw):
        return 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

    d_gas = (
        (residual_oil_saturation_water - residual_oil_saturation_gas) / gas_range
        if alpha_active
        else 0.0
    )
    so_star_prime = d_gas * (1.0 - irreducible_water_saturation - oil_saturation) / (d * d)
    y_prime = mobile_water * d_gas / (d * d)
    z_prime = -1.0 / d + gas_saturation * d_gas / (d * d)
    base = so_star / (y * z)
    # The slope of `base ** exponent` is `exponent * base ** (exponent - 1)` times that of `base`
    power = base if exponent == 1.0 else base**exponent
    chain = 1.0 if exponent == 1.0 else exponent * base ** (exponent - 1.0)
    d_sw = (
        chain * c * so_star / (y * y * z * d)
        if water_saturation > irreducible_water_saturation
        else 0.0
    )
    d_so = chain * c / (d * y * z)
    d_sg = (
        chain
        * c
        * (
            so_star_prime / (y * z)
            - so_star * y_prime / (y * y * z)
            - so_star * z_prime / (y * z * z)
        )
    )
    return kro_g / krocw * power, kro_w / krocw * power, 0.0, 0.0, d_sw, d_so, d_sg


@numba.njit(cache=True, error_model="numpy")
def _stone_I_value_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    eta: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in range(size):
        out[i] = _stone_I_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            kr_max=element_at(array=km, index=i),
            water_saturation=element_at(array=sw, index=i),
            oil_saturation=element_at(array=so, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            residual_oil_saturation_water=element_at(array=sorw, index=i),
            residual_oil_saturation_gas=element_at(array=sorg, index=i),
            minimum_mobile_pore_space=epsilon,
            exponent=element_at(array=eta, index=i),
        )


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _stone_I_value_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    eta: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
    out: NumberArray[OneDimension],
) -> None:
    for i in numba.prange(size):  # type: ignore
        out[i] = _stone_I_value(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            kr_max=element_at(array=km, index=i),
            water_saturation=element_at(array=sw, index=i),
            oil_saturation=element_at(array=so, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            residual_oil_saturation_water=element_at(array=sorw, index=i),
            residual_oil_saturation_gas=element_at(array=sorg, index=i),
            minimum_mobile_pore_space=epsilon,
            exponent=element_at(array=eta, index=i),
        )


@numba.njit(cache=True, error_model="numpy")
def _stone_I_derivative_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    eta: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in range(size):
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _stone_I_derivatives(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            kr_max=element_at(array=km, index=i),
            water_saturation=element_at(array=sw, index=i),
            oil_saturation=element_at(array=so, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            residual_oil_saturation_water=element_at(array=sorw, index=i),
            residual_oil_saturation_gas=element_at(array=sorg, index=i),
            minimum_mobile_pore_space=epsilon,
            exponent=element_at(array=eta, index=i),
        )
    return d0, d1, d2, d3, d4, d5, d6


@numba.njit(cache=True, error_model="numpy", parallel=True)
def _stone_I_derivative_parallel_loop(
    kw: NumberArray[OneDimension],
    kg: NumberArray[OneDimension],
    rw: NumberArray[OneDimension],
    rg: NumberArray[OneDimension],
    km: NumberArray[OneDimension],
    sw: NumberArray[OneDimension],
    so: NumberArray[OneDimension],
    sg: NumberArray[OneDimension],
    swc: NumberArray[OneDimension],
    sorw: NumberArray[OneDimension],
    sorg: NumberArray[OneDimension],
    eta: NumberArray[OneDimension],
    size: int,
    epsilon: Number,
) -> tuple[
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
    NumberArray[OneDimension],
]:
    d0 = np.empty(size, dtype=np.float64)
    d1 = np.empty(size, dtype=np.float64)
    d2 = np.empty(size, dtype=np.float64)
    d3 = np.empty(size, dtype=np.float64)
    d4 = np.empty(size, dtype=np.float64)
    d5 = np.empty(size, dtype=np.float64)
    d6 = np.empty(size, dtype=np.float64)
    for i in numba.prange(size):  # type: ignore
        d0[i], d1[i], d2[i], d3[i], d4[i], d5[i], d6[i] = _stone_I_derivatives(
            kro_w=element_at(array=kw, index=i),
            kro_g=element_at(array=kg, index=i),
            kr_max=element_at(array=km, index=i),
            water_saturation=element_at(array=sw, index=i),
            oil_saturation=element_at(array=so, index=i),
            gas_saturation=element_at(array=sg, index=i),
            irreducible_water_saturation=element_at(array=swc, index=i),
            residual_oil_saturation_water=element_at(array=sorw, index=i),
            residual_oil_saturation_gas=element_at(array=sorg, index=i),
            minimum_mobile_pore_space=epsilon,
            exponent=element_at(array=eta, index=i),
        )
    return d0, d1, d2, d3, d4, d5, d6


@mixing_rule
def stone_I_rule(
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
    stone_exponent: NumberOrArray[NDimension] = 1.0,
) -> NumberOrArray[NDimension]:
    """
    Returns Stone's first model (Stone, 1970) in the Aziz-Settari normalization, with the
    minimum oil saturation of Fayers and Matthews (1984):

        alpha = 1 - Sg / (1 - swc - sorg)
        Som   = alpha * sorw + (1 - alpha) * sorg
        So*   = (So - Som) / (1 - swc - Som)
        Sw*   = (Sw - swc) / (1 - swc - Som)
        Sg*   = Sg / (1 - swc - Som)
        kro   = krocw * So*^n * beta_w * beta_g
        beta_w = (kro_w / krocw) / (1 - Sw*)^n
        beta_g = (kro_g / krocw) / (1 - Sg*)^n

    with `krocw = kr_max` and `n = stone_exponent`, which is 1 for Stone's own form, so that
    `kro = (kro_w * kro_g / krocw) * (So* / ((1 - Sw*) (1 - Sg*)))^n`. Honors the two-phase
    limits exactly for any `n`. The result is zero at or below `Som` and is bounded to
    `[0, kr_max]`.

    The exponent `n` is the one the deck gives as `STONE1EX`, one value per saturation region.

    :param stone_exponent: The exponent `n`, positive. Default 1.

    References:
        Stone, H. L. (1970). Probability model for estimating three-phase relative
            permeability. Journal of Petroleum Technology 22(2), 214-218.
        Aziz, K. and Settari, A. (1979). Petroleum Reservoir Simulation. Applied Science
            Publishers, London.
        Fayers, F. J. and Matthews, J. D. (1984). Evaluation of normalized Stone's methods for
            estimating three-phase relative permeabilities. SPE Journal 24(2), 224-232.
    """
    return run_rule(  # type: ignore[arg-type]
        _stone_I_value_loop,
        _stone_I_value_parallel_loop,
        kro_w,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
        stone_exponent,
    )


@stone_I_rule.dfunc
def _(
    *,
    kro_w: NumberOrArray[NDimension],
    kro_g: NumberOrArray[NDimension],
    krw: NumberOrArray[NDimension],
    krg: NumberOrArray[NDimension],
    kr_max: NumberOrArray[NDimension],
    water_saturation: NumberOrArray[NDimension],
    oil_saturation: NumberOrArray[NDimension],
    gas_saturation: NumberOrArray[NDimension],
    irreducible_water_saturation: NumberOrArray[NDimension],
    residual_oil_saturation_water: NumberOrArray[NDimension],
    residual_oil_saturation_gas: NumberOrArray[NDimension],
    stone_exponent: NumberOrArray[NDimension] = 1.0,
) -> tuple[
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
    NumberOrArray[NDimension],
]:
    """
    Returns exact gradient of `stone_I_rule` with respect to its arguments, treating the three
    saturations as independent. With `C = kro_w * kro_g / krocw`, `B = So* / (Y Z)`,
    `f = C B^n` and `P = n B^(n-1)` (`P = 1` for `n = 1`):

        d/dkro_w = (kro_g / krocw) B^n
        d/dkro_g = (kro_w / krocw) B^n
        d/dSw    = P C So* / (Y² Z D)        (zero when Sw <= swc)
        d/dSo    = P C / (D Y Z)
        d/dSg    = P C [So*' / (Y Z) - So* Y' / (Y² Z) - So* Z' / (Y Z²)]

    where `Dg = dD/dSg = (sorw - sorg) / (1 - swc - sorg)` while `0 < alpha < 1`
    (else 0), and

        So*' = Dg (1 - swc - So) / D²
        Y'   = (Sw - swc)+ Dg / D²
        Z'   = -1 / D + Sg Dg / D²

    All are zero where the result is zero or bounded at `kr_max`. There is no
    dependence on `krw` or `krg`.
    """
    return run_rule_derivatives(  # type: ignore[arg-type]
        _stone_I_derivative_loop,
        _stone_I_derivative_parallel_loop,
        kro_w,
        kro_g,
        krw,
        krg,
        kr_max,
        water_saturation,
        oil_saturation,
        gas_saturation,
        irreducible_water_saturation,
        residual_oil_saturation_water,
        residual_oil_saturation_gas,
        stone_exponent,
    )


stone_I_rule.takes_exponent = True

BUILTIN_RULES = tuple(
    (rule, rule_id, rule.func, rule._dfunc)
    for rule, rule_id in (
        (min_rule, MIN_RULE),
        (baker_linear_rule, BAKER_LINEAR_RULE),
        (stone_II_rule, STONE_II_RULE),
        (stone_I_rule, STONE_I_RULE),
        (eclipse_rule, ECLIPSE_RULE),
    )
)


def get_builtin_rule_id(rule: typing.Any) -> int | None:
    """
    Returns identifier that the compiled relative permeability kernels use for a built-in mixing rule.

    Only the unmodified built-in rules have an identifier. A rule that is not a built-in, or a
    built-in whose function or derivative function has been replaced (for example through
    `rule.dfunc`), has none, so the caller must evaluate it as an ordinary Python callable.

    :param rule: Mixing rule to look up.
    :return: The rule identifier, or `None` if the rule must be evaluated as a Python callable.
    """
    for builtin, rule_id, func, dfunc in BUILTIN_RULES:
        if rule is builtin:
            if builtin.func is func and builtin._dfunc is dfunc:
                return rule_id
            return None
    return None
