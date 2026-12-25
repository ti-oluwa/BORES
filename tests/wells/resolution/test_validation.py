"""Tests for `bores.wells.resolution.validation`."""

import attrs
import numpy as np
import pytest

from bores.errors import ValidationError
from bores.simulation.runspec.options.wells import ConnectionPressureMode
from bores.wells.controls import THPLimit
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.resolution.validation import validate_well_resolution
from bores.wells.runtime.compile import InjectorControlModeTag, ProducerControlModeTag
from tests.wells.factories import Well, make_vfp_table, make_vfp_tables, set_control


def validate(well: Well, *, tubing: object | None = None) -> None:
    tubing = well.tubing if tubing is None else tubing
    validate_well_resolution(
        compiled_system=well.system,
        get_tubing_performance=lambda row: tubing,
        options=well.options,
    )


class TestTubingHeadPressureNeeds:
    """A well asked for a tubing head pressure needs a way to find one."""

    @pytest.mark.parametrize("kind", ["producer", "injector"])
    def test_a_thp_control_without_tubing_names_the_well(self, kind: str) -> None:
        well = Well(kind=kind)
        mode = ProducerControlModeTag.THP if kind == "producer" else InjectorControlModeTag.THP
        set_control(well, mode)
        with pytest.raises(ValidationError, match=r"Well 'W'.*requires a `WellBoreModel`"):
            validate(well)

    def test_a_thp_limit_without_tubing_names_the_well(self) -> None:
        well = Well(limits=[THPLimit(min_value=200.0)])
        with pytest.raises(ValidationError, match=r"Well 'W'.*THP limit is present"):
            validate(well)

    def test_a_wellbore_model_is_enough(self) -> None:
        well = Well(limits=[THPLimit(min_value=200.0)])
        validate(well, tubing=homogeneous_wellbore(tubing_inner_diameter=2.5))

    def test_a_vfp_table_the_well_selects_is_enough(self) -> None:
        well = Well(limits=[THPLimit(min_value=200.0)])
        well.system.controls.vfp_table_numbers[0] = 3
        validate(well, tubing=make_vfp_tables())

    def test_a_collection_of_tables_the_well_selects_none_of_is_not(self) -> None:
        well = Well(limits=[THPLimit(min_value=200.0)])
        with pytest.raises(ValidationError, match="THP limit is present"):
            validate(well, tubing=make_vfp_tables())

    def test_a_table_with_one_thp_point_cannot_give_a_thp(self) -> None:
        well = Well(limits=[THPLimit(min_value=200.0)])
        table = make_vfp_table(number=3)
        data = attrs.evolve(table._data, thps=table._data.thps[:1], bhps=table._data.bhps[:, :1])
        one_point = type(table)(data, warn_on_extrapolation=False)
        well.system.controls.vfp_table_numbers[0] = 3
        tubing = type(make_vfp_tables())(producers={3: one_point}, injectors={})
        with pytest.raises(ValidationError, match="single THP point"):
            validate(well, tubing=tubing)


class TestConnectionPressures:
    """Pressures that must be distributed need a wellbore model."""

    def test_a_well_without_a_model_is_refused_under_hydraulic_pressures(self) -> None:
        well = Well(mode=ConnectionPressureMode.HYDRAULIC)
        with pytest.raises(ValidationError, match=r"Well 'W'.*`HYDRAULIC`"):
            validate(well)

    def test_a_shut_well_without_a_model_stands(self) -> None:
        well = Well(mode=ConnectionPressureMode.HYDRAULIC)
        well.system.open_statuses[0] = 0
        validate(well)

    def test_a_pending_well_without_a_model_is_refused_too(self) -> None:
        well = Well(mode=ConnectionPressureMode.HYDRAULIC)
        well.system.schedule_statuses[0] = 0
        with pytest.raises(ValidationError, match="HYDRAULIC"):
            validate(well)


class TestWellboreModel:
    """A wellbore model must be one that can be solved."""

    def test_tubing_of_no_width_is_refused(self) -> None:
        well = Well(mode=ConnectionPressureMode.HYDRAULIC)
        model = homogeneous_wellbore(tubing_inner_diameter=2.5)
        broken = model._replace(options=model.options._replace(tubing_inner_diameter=0.0))
        with pytest.raises(ValidationError, match="tubing_inner_diameter"):
            validate(well, tubing=broken)

    def test_a_correlation_that_is_not_known_is_refused(self) -> None:
        well = Well(mode=ConnectionPressureMode.HYDRAULIC)
        model = homogeneous_wellbore(tubing_inner_diameter=2.5)
        with pytest.raises(ValidationError, match="Unknown wellbore model"):
            validate(well, tubing=model._replace(name="made_up"))


class TestControlMode:
    """The control of a well must be one its kind has."""

    def test_a_mode_that_is_not_a_tag_is_refused(self) -> None:
        well = Well()
        well.system.controls.control_modes[0] = 99
        with pytest.raises(ValidationError, match="ProducerControlModeTag"):
            validate(well)

    def test_a_well_with_no_control_is_not_looked_at(self) -> None:
        well = Well()
        well.system.controls.control_modes[0] = ProducerControlModeTag.UNSET
        well.system.controls.control_modes[0]
        validate(well)

    def test_a_group_well_without_an_allocation_is_refused_once_groups_are_allocated(self) -> None:
        well = Well()
        set_control(well, ProducerControlModeTag.GROUP)
        validate(well)
        with pytest.raises(ValidationError, match="GRUP"):
            validate_well_resolution(
                compiled_system=well.system,
                get_tubing_performance=lambda row: None,
                options=well.options,
                group_allocated=np.zeros(1, dtype=bool),
            )


class TestVfpTableNumber:
    """A well that names a table that is not there is refused."""

    def test_a_number_without_a_table_names_the_well(self) -> None:
        well = Well(kind="producer")
        well.system.controls.vfp_table_numbers[0] = 77
        with pytest.raises(ValidationError, match=r"Well 'W'.*77"):
            validate(well, tubing=make_vfp_tables())

    def test_a_producer_table_is_not_looked_for_among_injectors(self) -> None:
        well = Well(kind="injector")
        well.system.controls.vfp_table_numbers[0] = 3
        with pytest.raises(ValidationError, match="injector"):
            validate(well, tubing=make_vfp_tables())

    def test_a_table_that_is_there_passes(self) -> None:
        well = Well(kind="producer")
        well.system.controls.vfp_table_numbers[0] = 3
        validate(well, tubing=make_vfp_tables())
