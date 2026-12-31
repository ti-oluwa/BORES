"""Tests for `bores.solvers.unknowns.formulation`."""

import warnings

import numpy as np
import pytest

from bores.errors import ValidationError
from bores.simulation.runspec.options.physics import PhysicsOptions
from bores.solvers.unknowns.formulation import (
    PhaseSystem,
    VariableTag,
    build_phase_system,
    regime_flags_from_tag,
)
from bores.types import FluidPhase, Phases

OIL, WATER, GAS = FluidPhase.OIL, FluidPhase.WATER, FluidPhase.GAS
SATURATED = VariableTag.SATURATED
UNDERSATURATED_OIL = VariableTag.UNDERSATURATED_OIL
UNDERSATURATED_GAS = VariableTag.UNDERSATURATED_GAS
UNDERSATURATED_WATER = VariableTag.UNDERSATURATED_WATER
DRY_GAS = VariableTag.DRY_GAS
DRY_SATURATED = VariableTag.DRY_SATURATED
DRY_UNDERSATURATED_GAS = VariableTag.DRY_UNDERSATURATED_GAS

ww, gw, oo, go, gg, og, wg = (1, 1), (2, 1), (0, 0), (2, 0), (2, 2), (0, 2), (1, 2)


def make_phases(
    *,
    oil: bool = False,
    water: bool = False,
    gas: bool = False,
    disgas: bool = False,
    vapoil: bool = False,
    disgasw: bool = False,
    vapwat: bool = False,
) -> Phases:
    return Phases(
        oil=oil,
        water=water,
        gas=gas,
        dissolved_gas_in_oil=disgas,
        vaporized_oil=vapoil,
        dissolved_gas_in_water=disgasw,
        vaporized_water=vapwat,
        co2_storage=False,
    )


CASES = {
    "water": (
        make_phases(water=True),
        dict(
            components=(WATER,), water_column=-1, switch_column=-1, pairs=[ww], tags=(SATURATED,)
        ),
    ),
    "dead_oil_water": (
        make_phases(oil=True, water=True),
        dict(
            components=(OIL, WATER),
            water_column=1,
            switch_column=-1,
            pairs=[ww, oo],
            tags=(SATURATED,),
        ),
    ),
    "live_oil": (
        make_phases(oil=True, water=True, gas=True, disgas=True),
        dict(
            components=(OIL, WATER, GAS),
            water_column=1,
            switch_column=2,
            pairs=[ww, oo, go, gg],
            tags=(SATURATED, UNDERSATURATED_OIL),
        ),
    ),
    "live_oil_and_vaporized_oil": (
        make_phases(oil=True, water=True, gas=True, disgas=True, vapoil=True),
        dict(
            components=(OIL, WATER, GAS),
            water_column=1,
            switch_column=2,
            pairs=[ww, oo, go, gg, og],
            tags=(SATURATED, UNDERSATURATED_OIL, UNDERSATURATED_GAS),
        ),
    ),
    "gas_water": (
        make_phases(water=True, gas=True),
        dict(
            components=(WATER, GAS),
            water_column=-1,
            switch_column=1,
            pairs=[ww, gg],
            tags=(SATURATED,),
        ),
    ),
    "gas_water_dissolved": (
        make_phases(water=True, gas=True, disgasw=True),
        dict(
            components=(WATER, GAS),
            water_column=-1,
            switch_column=1,
            pairs=[ww, gw, gg],
            tags=(SATURATED, UNDERSATURATED_WATER),
        ),
    ),
    "gas_water_dissolved_and_vaporized": (
        make_phases(water=True, gas=True, disgasw=True, vapwat=True),
        dict(
            components=(WATER, GAS),
            water_column=-1,
            switch_column=1,
            pairs=[ww, gw, gg, wg],
            tags=(SATURATED, UNDERSATURATED_WATER, DRY_GAS),
        ),
    ),
}


def build(phases: Phases, **options: object) -> PhaseSystem:
    return build_phase_system(
        phases=phases,
        physics_options=PhysicsOptions(**options),  # type: ignore[arg-type]
    )


class TestWaterVaporBesideOil:
    """Gas that carries water beside oil has a pair for it and the tags of a row with no liquid water."""

    def test_a_pair_and_the_dry_tags_are_allowed_with_vaporized_oil(self) -> None:
        system = build(
            make_phases(oil=True, water=True, gas=True, disgas=True, vapoil=True, vapwat=True)
        )
        assert system.pairs.tolist()[-1] == list(wg)
        assert DRY_SATURATED in system.allowed_tags
        assert DRY_UNDERSATURATED_GAS in system.allowed_tags

    def test_the_second_dry_tag_needs_vaporized_oil_and_neither_survives_a_frozen_pressure(
        self,
    ) -> None:
        phases = make_phases(oil=True, water=True, gas=True, disgas=True, vapwat=True)
        assert DRY_UNDERSATURATED_GAS not in build(phases).allowed_tags
        assert build(phases, freeze_saturation_pressure=True).allowed_tags == (SATURATED,)


class TestPhaseSystem:
    """Each model gets the components, columns, pairs and tags its phases call for."""

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_the_system_has_the_expected_shape(self, name: str) -> None:
        phases, expected = CASES[name]
        system = build(phases)
        assert system.components == expected["components"]
        assert system.n_components == system.n_variables == len(expected["components"])
        assert system.water_column == expected["water_column"]
        assert system.switch_column == expected["switch_column"]
        assert system.pairs.tolist() == [list(pair) for pair in expected["pairs"]]
        assert system.allowed_tags == expected["tags"]

    @pytest.mark.parametrize("name", sorted(CASES))
    def test_the_columns_are_compact(self, name: str) -> None:
        phases, _ = CASES[name]
        system = build(phases)
        used = {0} | {c for c in (system.water_column, system.switch_column) if c >= 0}
        assert used == set(range(system.n_variables))

    def test_the_component_rows_index_the_components(self) -> None:
        system = build(CASES["gas_water"][0])
        assert system.component_row.tolist() == [-1, 0, 1]
        assert system.component_row.dtype == np.int8

    @pytest.mark.parametrize(
        ("name", "reference"), [("dead_oil_water", OIL), ("gas_water", WATER), ("water", WATER)]
    )
    def test_the_reference_phase_is_oil_when_there_is_oil(
        self, name: str, reference: FluidPhase
    ) -> None:
        assert build(CASES[name][0]).reference_phase == reference

    @pytest.mark.parametrize("name", ["live_oil", "live_oil_and_vaporized_oil"])
    def test_a_frozen_saturation_pressure_leaves_nothing_to_switch(self, name: str) -> None:
        assert build(CASES[name][0], freeze_saturation_pressure=True).allowed_tags == (SATURATED,)


class TestRefusals:
    """What the solver cannot yet solve is refused, naming the option."""

    def test_a_miscibility_model(self) -> None:
        with pytest.raises(ValidationError, match="miscibility"):
            build(CASES["live_oil"][0], miscibility="todd-longstaff")

    def test_dissolved_gas_in_water_beside_oil(self) -> None:
        phases = make_phases(oil=True, water=True, gas=True, disgas=True, disgasw=True)
        with pytest.raises(ValidationError, match="DISGASW"):
            build(phases)

    @pytest.mark.parametrize(
        "option",
        ["maximum_solution_gor_increase_rate", "maximum_vaporized_oil_gas_ratio_increase_rate"],
    )
    def test_a_limit_on_the_growth_rate_of_a_ratio_is_accepted_silently(self, option: str) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            system = build(CASES["live_oil"][0], **{option: 1.0})
        assert system is not None

    def test_oil_and_gas_without_water(self) -> None:
        with pytest.raises(ValidationError, match="without water"):
            build(make_phases(oil=True, gas=True, disgas=True))


class TestRegimeFlags:
    """A row's tag says which phase is undersaturated, at the row's cell."""

    def test_each_tag_clears_only_its_own_flag(self) -> None:
        tag = np.array(
            [
                SATURATED,
                UNDERSATURATED_OIL,
                UNDERSATURATED_GAS,
                UNDERSATURATED_WATER,
                DRY_SATURATED,
                DRY_UNDERSATURATED_GAS,
            ],
            dtype=np.int8,
        )
        row_to_cell = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
        flags = [np.ones(6, dtype=bool) for _ in range(3)]
        regime_flags_from_tag(
            tag=tag,
            row_to_cell=row_to_cell,
            out_oil_is_saturated=flags[0],
            out_gas_is_saturated=flags[1],
            out_water_is_saturated=flags[2],
        )
        oil, gas, water = flags
        assert oil.tolist() == [True, False, True, True, True, True]
        assert gas.tolist() == [True, True, False, True, True, False]
        assert water.tolist() == [True, True, True, False, True, True]

    def test_a_cell_without_a_row_keeps_its_flags(self) -> None:
        tag = np.array([UNDERSATURATED_OIL], dtype=np.int8)
        row_to_cell = np.array([2], dtype=np.int32)
        flags = [np.ones(4, dtype=bool) for _ in range(3)]
        regime_flags_from_tag(
            tag=tag,
            row_to_cell=row_to_cell,
            out_oil_is_saturated=flags[0],
            out_gas_is_saturated=flags[1],
            out_water_is_saturated=flags[2],
        )
        assert flags[0].tolist() == [True, True, False, True]
