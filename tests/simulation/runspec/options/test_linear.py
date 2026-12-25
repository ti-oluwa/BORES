"""Tests for `bores.simulation.runspec.options.linear`."""

import json

import pytest

from bores.errors import ValidationError
from bores.serde.base import converter
from bores.simulation.runspec.options import linear
from bores.simulation.runspec.options.newton import NewtonOptions
from bores.solvers.linear.preconditioners import amg
from bores.solvers.linear.preconditioners.data import get_preconditioner_parameters
from bores.solvers.linear.solvers import bicgstab, gmres


class TestDefaults:
    """What every field is when it is not given."""

    def test_the_bicgstab_parameters_are_the_module_constants(self) -> None:
        parameters = linear.BiCGSTABOptions().to_kernel_parameters()
        assert parameters == bicgstab.get_bicgstab_parameters()
        assert parameters.breakdown_factor == bicgstab.BREAKDOWN_FACTOR
        assert parameters.maximum_restarts == bicgstab.MAXIMUM_RESTARTS

    def test_the_gmres_parameters_are_the_module_constants(self) -> None:
        parameters = linear.GMRESOptions().to_kernel_parameters()
        assert parameters == gmres.get_gmres_parameters()
        assert parameters.restart == gmres.GMRES_RESTART

    def test_the_multigrid_parameters_are_the_module_constants(self) -> None:
        parameters = linear.AMGOptions().to_kernel_parameters()
        assert parameters == amg.get_amg_parameters()
        assert parameters.damping == amg.JACOBI_DAMPING
        assert parameters.coarse_sweeps == amg.COARSE_SWEEPS

    def test_the_cpr_parameters_carry_the_pressure_multigrid(self) -> None:
        options = linear.CPROptions(pressure={"smoother": "jacobi"})  # type: ignore[arg-type]
        parameters = options.to_kernel_parameters(pressure_index=1)
        assert parameters.pressure_index == 1
        assert parameters.amg == amg.get_amg_parameters(smoother="jacobi")
        assert linear.CPROptions().to_kernel_parameters() == get_preconditioner_parameters()

    @pytest.mark.parametrize(
        "parameters",
        [
            bicgstab.get_bicgstab_parameters(),
            gmres.get_gmres_parameters(),
            amg.get_amg_parameters(),
            get_preconditioner_parameters(),
        ],
    )
    def test_a_parameter_tuple_holds_only_numbers_of_one_type_per_field(
        self, parameters: tuple
    ) -> None:
        for value in parameters._asdict().values():  # type: ignore[attr-defined]
            if isinstance(value, tuple):
                continue
            assert type(value) in (int, float)


class TestLinearOptionsOfNewton:
    """The settings of every solver and preconditioner, held by name."""

    def test_every_name_has_its_defaults_when_none_is_given(self) -> None:
        options = NewtonOptions().linear_options
        assert set(options._fields) == set(linear.LINEAR_OPTION_NAMES)
        assert options.gmres == linear.GMRESOptions()

    def test_a_mapping_is_the_same_as_the_typed_class(self) -> None:
        mapped = NewtonOptions(linear_options={"gmres": {"restart": 40}})
        typed = NewtonOptions(linear_options={"gmres": linear.GMRESOptions(restart=40)})
        assert mapped == typed
        assert hash(mapped.linear_options) == hash(typed.linear_options)
        assert mapped.linear_options.gmres.restart == 40
        assert mapped.linear_options.bicgstab == linear.BiCGSTABOptions()

    @pytest.mark.parametrize(
        ("given", "match"),
        [
            ({"lgmres": {}}, "lgmres"),
            ({"gmres": {"restarts": 3}}, "restarts"),
            ({"gmres": {"restart": 0}}, "restart"),
            ({"gmres": {"restart": 2.5}}, "restart"),
            ({"gmres": {"restart": "30"}}, "restart"),
            ({"gmres": {"reorthogonalization_factor": 1.5}}, "reorthogonalization_factor"),
            ({"amg": {"smoother": "sor"}}, "smoother"),
            ({"cpr": {"second_stage": "ilu"}}, "second_stage"),
            ({"cpr": {"pressure": {"post_sweeps": 0}}}, "post_sweeps"),
            ({"block_jacobi": {"damping": 0.0}}, "damping"),
            ({"direct": {"maximum_rows": -1}}, "maximum_rows"),
            ({"gmres": 3}, "gmres"),
            ([("gmres", {})], "mapping"),
        ],
    )
    def test_a_wrong_name_field_type_or_range_is_refused_when_the_options_are_made(
        self, given: object, match: str
    ) -> None:
        with pytest.raises(ValidationError, match=match):
            NewtonOptions(linear_options=given)  # type: ignore[arg-type]

    def test_the_names_and_fields_are_listed_in_the_message(self) -> None:
        with pytest.raises(ValidationError, match="restart"):
            NewtonOptions(linear_options={"gmres": {"bad": 1}})
        with pytest.raises(ValidationError, match="cpr"):
            NewtonOptions(linear_options={"bad": {}})

    def test_the_options_cannot_be_changed_once_made(self) -> None:
        options = NewtonOptions()
        with pytest.raises(AttributeError):
            options.linear_options.gmres = linear.GMRESOptions()  # type: ignore[misc]

    def test_custom_options_round_trip_as_plain_text(self) -> None:
        options = NewtonOptions(
            linear_solver=["gmres", "direct"],
            linear_scaling=("row", "column"),
            linear_options={
                "gmres": {"restart": 40},
                "cpr": {"second_stage": "block_jacobi", "pressure": {"smoother": "jacobi"}},
                "direct": {"maximum_rows": 10},
            },
        )
        text = json.dumps(converter.unstructure(options))
        assert converter.structure(json.loads(text), NewtonOptions) == options


class TestKernelParameters:
    """The parameters the kernels read are made once for a set of options."""

    def test_a_custom_restart_reaches_the_kernel_parameters(self) -> None:
        options = NewtonOptions(linear_options={"gmres": {"restart": 40}}).linear_options
        parameters = linear.make_kernel_parameters(options)
        assert parameters.gmres.restart == 40
        assert parameters.bicgstab == bicgstab.get_bicgstab_parameters()

    def test_two_sets_of_options_have_their_own_parameters(self) -> None:
        first = linear.make_kernel_parameters(
            NewtonOptions(linear_options={"gmres": {"restart": 10}}).linear_options
        )
        second = linear.make_kernel_parameters(
            NewtonOptions(linear_options={"gmres": {"restart": 50}}).linear_options
        )
        assert (first.gmres.restart, second.gmres.restart) == (10, 50)

    def test_the_names_give_their_parameters_and_other_names_are_refused(self) -> None:
        parameters = linear.make_kernel_parameters(NewtonOptions().linear_options)
        assert parameters.get_solver("gmres") is parameters.gmres
        assert parameters.get_preconditioner("amg") is parameters.amg
        with pytest.raises(ValidationError, match="direct"):
            parameters.get_solver("direct")
        with pytest.raises(ValidationError, match="ilu"):
            parameters.get_preconditioner("ilu")
