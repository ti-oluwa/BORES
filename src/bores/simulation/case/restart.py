"""
What the restart files take from a running case: gathered only when a group is written.
"""

import typing

import numpy as np

from bores.blackoil.caches.satfunc import compute_satfunc_cache
from bores.outputs.restart_records import (
    RestartAquifers,
    RestartDetails,
    build_threshold_pressure_matrix,
)
from bores.types import NumberArray, OneDimension, TwoDimensions

if typing.TYPE_CHECKING:
    from bores.simulation.case.base import SimulationCase
    from bores.solvers.workspace import SolverWorkspace

__all__ = ["RestartGatherer"]


class RestartGatherer:
    """
    Gathers what a restart group holds beyond the state of the reservoir and the wells. What
    does not change in a run (`PPCW`, `THRESHPR`) is worked out for the first group and kept.
    """

    def __init__(self, *, case: "SimulationCase", workspace: "SolverWorkspace") -> None:
        """
        :param case: The case that runs.
        :param workspace: The solver workspace of the run.
        """
        self.case = case
        self.workspace = workspace
        self.gathered_statics = False
        self.capillary_maximum: NumberArray[OneDimension] | None = None
        self.thresholds: NumberArray[TwoDimensions] | None = None

    def gather_statics(self) -> None:
        """Works out what does not change in a run."""
        self.gathered_statics = True
        reservoir = self.case.model.reservoir
        inputs = self.workspace.inputs
        if (
            reservoir.rock.initial_water_saturation is not None
            and inputs.capillary_effects_enabled
        ):
            saturation = np.zeros_like(inputs.reservoir.water_saturation)
            curves = compute_satfunc_cache(
                water_saturation=saturation,
                oil_saturation=saturation + 1.0,  # type: ignore[arg-type]
                gas_saturation=saturation,
                saturation_region=inputs.saturation_region,
                satfunc=inputs.fluid.satfunc,
                region_groups=inputs.region_groups,
                endpoints=inputs.endpoints,
                leverett_rock=inputs.leverett_rock,
                capillary_effects_enabled=True,
            )
            self.capillary_maximum = np.array(curves.oil_water_capillary_pressure)  # type: ignore[assignment]

        regions = reservoir.regions
        table = regions.threshold_pressures if regions is not None else None
        if table is None or regions is None or regions.equilibrium_region is None:
            return

        table = table.convert(self.case.model.unit_system)
        connections = self.workspace.topology.connections
        numbers = np.asarray(regions.equilibrium_region)
        row_numbers = numbers[self.workspace.topology.active.row_to_cell]
        self.thresholds = build_threshold_pressure_matrix(
            regions=numbers,  # type: ignore[arg-type]
            pair_keys=table.pair_keys,  # type: ignore[arg-type]
            pair_pressures=table.pressures,
            connection_regions=row_numbers[connections.rows],  # type: ignore[arg-type]
            connection_thresholds=connections.threshold_pressure,
        )

    def gather(self) -> RestartDetails:
        """
        Gathers what a group holds at the state the run is at.

        :returns: The details of the group.
        """
        if not self.gathered_statics:
            self.gather_statics()

        workspace = self.workspace
        curves = workspace.satfunc_cache
        boundary = workspace.boundary
        aquifers = None
        if boundary is not None and boundary.compiled.aquifer_names:
            aquifers = RestartAquifers(
                compiled=boundary.compiled,
                workspace=boundary.aquifer_workspace,
                flux_values=boundary.cache.flux_values,
            )
        return RestartDetails(
            water_relative_permeability=curves.water_relative_permeability,
            oil_relative_permeability=curves.oil_relative_permeability,
            gas_relative_permeability=curves.gas_relative_permeability,
            maximum_water_capillary_pressure=self.capillary_maximum,
            threshold_pressures=self.thresholds,
            aquifers=aquifers,
        )
