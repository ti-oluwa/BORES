"""
Appends groups to a restart file: the well and solution records, and the codes that state how a
well is controlled.
"""

import logging
import math
import typing
from pathlib import Path

import numpy as np

from bores.logs.utils import warn_once
from bores.outputs.naming import to_file_text
from bores.outputs.records import ElementType, RecordWriter
from bores.outputs.restart.aquifers import write_aquifers
from bores.outputs.restart.details import RestartDetails
from bores.outputs.restart.layout import (
    AQUIFER_ITEMS,
    CONNECTION_ITEMS,
    WELL_ITEMS,
    HeaderItem,
    RestartLayout,
    WellIntegerItem,
    WellValueItem,
    build_headers,
)
from bores.outputs.units import FileQuantity
from bores.types import (
    Boolean,
    IntArray,
    Integer,
    Number,
    NumberArray,
    OneDimension,
    TwoDimensions,
)
from bores.wells.controls import LimitKind
from bores.wells.runtime.compile import (
    UNSET_INT,
    InjectorControlModeTag,
    ProducerControlModeTag,
)

if typing.TYPE_CHECKING:
    from bores.reservoir.state import ReservoirState
    from bores.wells.runtime.compile import CompiledLimits, CompiledWellSystem
    from bores.wells.runtime.workspace import WellsWorkspace

__all__ = ["RestartWriter", "get_control_code"]

logger = logging.getLogger(__name__)


UNSET = 1.0e20
"""What a target or limit that is not set holds in `SWEL`."""


PRODUCER_CONTROL_CODES: dict[int, int] = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 7, 6: 6, 9: 5}
"""The code of a producer's control by the tag of the compiled control mode: oil, water, gas,
liquid and reservoir volume rates 1 to 5, a pressure at the bottom 7 and at the tubing head 6.
The bottom-hole pressure (7) and the gas rate (3) have been checked against a file, the others
follow the conventional numbering. Control by a group has no entry: it is written as
`GROUP_CONTROL_CODE`."""


INJECTOR_RATE_CODES: dict[int, int] = {0: 1, 1: 2, 2: 3}
"""The code of an injector's rate control by the tag of its injected phase: oil 1, water 2, gas 3."""


INJECTOR_OTHER_CODES: dict[int, int] = {1: 5, 2: 7, 3: 6}
"""The code of an injector's other controls by the tag of its mode: reservoir volume rate 5, a
pressure at the bottom 7 and at the tubing head 6. Control by a group is `GROUP_CONTROL_CODE`."""


GROUP_CONTROL_CODE = -1
"""The code of a well that is on group control, which is the same for a producer and an injector."""


LIMIT_RATE_CODES: dict[int, int] = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5}
"""The code of the control a well is held at when a limit on a rate binds, by the tag of the rate's
quantity: oil, water, gas, liquid and reservoir volume rates 1 to 5."""


BOTTOM_HOLE_PRESSURE_CODE = 7
"""The code of control by the pressure at the bottom of the well."""


TUBING_HEAD_PRESSURE_CODE = 6
"""The code of control by the pressure at the tubing head."""


WELL_TYPE_PRODUCER = 1
"""The code of a producer in `IWEL`."""


WELL_TYPE_INJECTORS: dict[int, int] = {0: 2, 1: 3, 2: 4}
"""The code of an injector by the tag of what it injects: oil 2, water 3, gas 4."""


PRODUCER_TARGET_ITEMS: dict[int, int] = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4}
"""The item of `SWEL` that holds a producer's target, by the tag of its control mode: the oil,
water, gas, liquid and reservoir volume rates."""


CELL_RECORDS: tuple[str, ...] = (
    "GASKR",
    "OILKR",
    "PPCW",
    "PRESSURE",
    "RS",
    "RSW",
    "RV",
    "RVW",
    "SGAS",
    "SGMAX",
    "SGMIN",
    "SGHYIMB",
    "SGHYREV",
    "SOMAX",
    "SWAT",
    "SWHYIMB",
    "SWHYREV",
    "SWMAX",
    "SWMIN",
    "WATKR",
)
"""The solution arrays a group can hold, in the order they are written."""


def get_control_code(
    *,
    mode: Integer,
    is_injector: Boolean,
    phase: Integer,
    limits: "CompiledLimits",
    limit_row: Integer,
) -> Integer:
    """
    Gives the code of the control a well is held at: the limit that binds if one does, otherwise
    group control, otherwise the control the well was given.

    :param mode: The tag of the control mode the well was given.
    :param is_injector: Whether the well is an injector.
    :param phase: The tag of the phase an injector injects.
    :param limits: The compiled limits of the wells.
    :param limit_row: The row in `limits` of the limit that binds, `UNSET_INT` if none does.
    :returns: The code, `0` if the control is not known.
    """
    if is_injector:
        own = (
            INJECTOR_RATE_CODES.get(int(phase), 0)
            if mode == InjectorControlModeTag.RATE
            else INJECTOR_OTHER_CODES.get(int(mode), 0)
        )
        on_group = mode == InjectorControlModeTag.GROUP
    else:
        own = PRODUCER_CONTROL_CODES.get(int(mode), 0)
        on_group = mode == ProducerControlModeTag.GROUP

    if limit_row != UNSET_INT:
        kind = int(limits.kinds[limit_row])
        if kind == LimitKind.BHP:
            return BOTTOM_HOLE_PRESSURE_CODE
        if kind == LimitKind.THP:
            return TUBING_HEAD_PRESSURE_CODE
        if kind == LimitKind.RATE:
            return LIMIT_RATE_CODES.get(int(limits.quantities[limit_row]), own)
    return GROUP_CONTROL_CODE if on_group else own


class RestartWriter:
    """
    Appends the groups of a restart file. A group is written whole or not at all, so a killed
    run leaves a file that ends at a group, and a write that fails leaves the file as it was.
    """

    def __init__(
        self,
        *,
        layout: RestartLayout,
        path: Path,
        formatted: Boolean = False,
        append: Boolean = False,
        keep_until: Integer | None = None,
        overwrite: Boolean = False,
        sync_interval: Number = 30.0,
        numbered: Boolean = True,
    ) -> None:
        """
        :param layout: What the groups share.
        :param path: The restart file.
        :param formatted: Whether to write text.
        :param append: Continue a file that is there, after cutting off a group that was cut off.
        :param keep_until: With `append`, a byte offset at the end of a record to cut back to.
        :param overwrite: Without `append`, replace a file that is there.
        :param sync_interval: Seconds between the times the file is forced to disk.
        :param numbered: Whether each group starts with its number (`SEQNUM`), which the file of
            one report step leaves out, its number being in the name.
        """
        self.layout = layout
        """What the groups share."""

        self.numbered = numbered
        """Whether each group starts with `SEQNUM`."""

        self.writer = RecordWriter(
            path,
            formatted=formatted,
            append=append,
            keep_until=keep_until,
            group_end="ENDSOL",
            overwrite=overwrite,
            sync_interval=sync_interval,
        )
        """The writer of the records."""

        self.solution: dict[str, NumberArray[OneDimension]] = {}
        """Where each solution array is gathered and converted before it is written, reused by
        every group."""

        count = layout.n_wells
        most = layout.most_connections
        self.well_integers = np.zeros(count * WELL_ITEMS[0], dtype=np.int32)
        """`IWEL`, reused by every group."""

        self.well_targets = np.zeros(count * WELL_ITEMS[1], dtype=np.float64)
        """`SWEL`, reused by every group."""

        self.well_values = np.zeros(count * WELL_ITEMS[2], dtype=np.float64)
        """`XWEL`, reused by every group."""

        self.connection_integers = np.zeros(count * most * CONNECTION_ITEMS[0], dtype=np.int32)
        """`ICON`, reused by every group."""

        self.connection_constants = np.zeros(count * most * CONNECTION_ITEMS[1], dtype=np.float64)
        """`SCON`, reused by every group."""

        self.connection_values = np.zeros(count * most * CONNECTION_ITEMS[2], dtype=np.float64)
        """`XCON`, reused by every group."""

        counts = np.array([rows.shape[0] for rows in layout.well_connections], dtype=np.int64)
        self.connection_rows = np.concatenate([
            np.zeros(0, dtype=np.int64),
            *layout.well_connections,
        ])
        """The compiled row of each connection, well by well."""

        self.connection_wells = np.repeat(np.arange(counts.shape[0]), counts)
        """The well of each of `connection_rows`."""

        self.connection_numbers = np.arange(self.connection_rows.shape[0]) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        """The place of each connection among its well's, from 0."""

        slots = self.connection_wells * most + self.connection_numbers
        self.integer_slots = slots * CONNECTION_ITEMS[0]
        """Where each connection starts in `ICON`."""

        self.constant_slots = slots * CONNECTION_ITEMS[1]
        """Where each connection starts in `SCON`."""

        self.value_slots = slots * CONNECTION_ITEMS[2]
        """Where each connection starts in `XCON`."""

        single = counts[self.connection_wells] == 1
        items = np.arange(3)
        self.single_values = self.value_slots[single, None] + items
        """The surface rate places in `XCON` of the connections of wells that have one."""

        self.single_wells = self.connection_wells[single, None] * WELL_ITEMS[2] + items
        """The surface rate places in `XWEL` of the wells of `single_values`."""

        self.signs = np.ones(count, dtype=np.float64)
        """-1 for each injector and 1 for each producer, filled for each group."""

        self.gathered = np.empty(self.connection_rows.shape[0], dtype=np.float64)
        """Where a per-connection array is gathered before it is placed, reused."""

        self.summed = np.empty(self.connection_rows.shape[0], dtype=np.float64)
        """Where the rates of the three phases of each connection are added, reused."""

    def add_group(
        self,
        *,
        sequence: Integer,
        time: Number,
        time_steps: Integer,
        reservoir: "ReservoirState",
        wells: "CompiledWellSystem | None" = None,
        well_workspace: "WellsWorkspace | None" = None,
        connection_rates: NumberArray[TwoDimensions] | None = None,
        details: RestartDetails | None = None,
    ) -> None:
        """
        Writes one group: the state of the reservoir and of the wells at one time.

        :param sequence: The number of the report step, `0` for the state at the start.
        :param time: The elapsed time, in the unit of the model.
        :param time_steps: The accepted steps so far.
        :param reservoir: The state of every cell.
        :param wells: The compiled wells, with `well_workspace`. Left out at the start, when the
            wells have not flowed.
        :param well_workspace: The rates and totals of the wells.
        :param connection_rates: The surface oil, water and gas rates of each compiled
            connection, one row each.
        :param details: What the run knows beyond the state, `None` to write none of it.
        :raises ValidationError: If a value does not fit its type in the file.
        :raises OSError: If the disk refuses the write. The file is cut back to the last group.
        """
        pending = self.writer.pending
        queued = len(pending)
        try:
            writing_wells = (
                wells is not None and well_workspace is not None and self.layout.n_wells > 0
            )
            self.write_headers(
                sequence=sequence, time=time, time_steps=time_steps, with_wells=writing_wells
            )
            if writing_wells:
                assert wells is not None and well_workspace is not None
                self.write_wells(
                    wells=wells, workspace=well_workspace, surface_rates=connection_rates
                )

            if details is not None and details.aquifers is not None:
                self.write_aquifer_records(details=details)

            self.writer.add(name="STARTSOL", element_type=ElementType.MESSAGE)
            self.write_solution(reservoir=reservoir, details=details)
            self.writer.add(name="ENDSOL", element_type=ElementType.MESSAGE)
            self.writer.commit()
        except BaseException:
            del pending[queued:]
            raise

    def write_headers(
        self, *, sequence: Integer, time: Number, time_steps: Integer, with_wells: Boolean
    ) -> None:
        """
        Adds `SEQNUM` and the three header records of a group.

        :param sequence: The number of the report step.
        :param time: The elapsed time, in the unit of the model.
        :param time_steps: The accepted steps so far.
        :param with_wells: Whether the group holds the records of the wells.
        """
        integers, logicals, doubles = build_headers(
            layout=self.layout,
            sequence=sequence,
            time=time,
            time_steps=time_steps,
            with_wells=with_wells,
        )
        add = self.writer.add
        if self.numbered:
            add(name="SEQNUM", values=[sequence], element_type=ElementType.INTEGER)
        add(name="INTEHEAD", values=integers, element_type=ElementType.INTEGER)
        add(name="LOGIHEAD", values=logicals, element_type=ElementType.LOGICAL)
        add(name="DOUBHEAD", values=doubles, element_type=ElementType.DOUBLE)

    def write_aquifer_records(self, *, details: RestartDetails) -> None:
        """
        Adds the records of the analytic aquifers, and notes their sizes in `INTEHEAD`.

        :param details: What the run knows beyond the state, with its aquifers.
        """
        assert details.aquifers is not None
        headers = next(
            record for record in reversed(self.writer.pending) if record.name == "INTEHEAD"
        )
        count, most = write_aquifers(
            writer=self.writer,
            aquifers=details.aquifers,
            dimensions=self.layout.dimensions,
            factors=self.layout.factors,
        )
        if count:
            # The writer reads the values when the group is committed
            integers = typing.cast("IntArray[OneDimension]", headers.values)
            first = HeaderItem.AQUIFERS
            integers[first : first + 2 + len(AQUIFER_ITEMS)] = (count, most, *AQUIFER_ITEMS)

    def write_solution(
        self, *, reservoir: "ReservoirState", details: RestartDetails | None = None
    ) -> None:
        """
        Adds the solution arrays between `STARTSOL` and `ENDSOL` for the phases that flow.

        :param reservoir: The state of every cell.
        :param details: What the run knows beyond the state.
        """
        layout = self.layout
        phases = layout.phases
        factors = layout.factors
        arrays: list[tuple[str, typing.Any, Number]] = [
            ("PRESSURE", reservoir.pressure, factors[FileQuantity.PRESSURE])
        ]
        if phases.dissolved_gas_in_oil:
            arrays.append((
                "RS",
                reservoir.solution_gor,
                factors[FileQuantity.SOLUTION_GAS_OIL_RATIO],
            ))
        if phases.vaporized_oil:
            arrays.append((
                "RV",
                reservoir.vaporized_oil_gas_ratio,
                factors[FileQuantity.OIL_GAS_RATIO],
            ))

        if phases.gas:
            arrays.append(("SGAS", reservoir.gas_saturation, 1.0))
        if phases.water:
            arrays.append(("SWAT", reservoir.water_saturation, 1.0))
        if phases.dissolved_gas_in_water:
            arrays.append((
                "RSW",
                reservoir.gas_solubility_in_water,
                factors[FileQuantity.SOLUTION_GAS_OIL_RATIO],
            ))
        if phases.vaporized_water:
            arrays.append((
                "RVW",
                reservoir.vaporized_water_gas_ratio,
                factors[FileQuantity.OIL_GAS_RATIO],
            ))

        history = reservoir.hysteresis
        if history is not None:
            if phases.water:
                if phases.oil:
                    # The highest oil saturation of the oil-water system is what the lowest
                    # water saturation leaves, which is taken from 1 once it is gathered
                    arrays.append(("SOMAX", history.min_water_saturation, 1.0))
                arrays.extend((
                    ("SWMAX", history.max_water_saturation, 1.0),
                    ("SWMIN", history.min_water_saturation, 1.0),
                    ("SWHYREV", history.water_reversal_saturation, 1.0),
                    ("SWHYIMB", history.water_imbibition_flag, 1.0),
                ))

            if phases.gas:
                arrays.extend((
                    ("SGMAX", history.max_gas_saturation, 1.0),
                    ("SGMIN", history.min_gas_saturation, 1.0),
                    ("SGHYREV", history.gas_reversal_saturation, 1.0),
                    ("SGHYIMB", history.gas_imbibition_flag, 1.0),
                ))

        if details is not None:
            for name, present, values in (
                ("WATKR", phases.water, details.water_relative_permeability),
                ("OILKR", phases.oil, details.oil_relative_permeability),
                ("GASKR", phases.gas, details.gas_relative_permeability),
            ):
                if present and values is not None:
                    arrays.append((name, values, 1.0))

            if details.maximum_water_capillary_pressure is not None:
                arrays.append((
                    "PPCW",
                    details.maximum_water_capillary_pressure,
                    factors[FileQuantity.PRESSURE],
                ))

        arrays.sort(key=lambda item: CELL_RECORDS.index(item[0]))
        for name, array, factor in arrays:
            # The writer reads the values when the group is committed, so each array has its own
            values = self.solution.get(name)
            if values is None:
                values = self.solution[name] = np.empty(layout.active_cells.shape[0])

            np.take(
                np.asarray(array, dtype=np.float64), layout.active_cells, out=values, mode="clip"
            )
            if factor != 1.0:
                np.multiply(values, factor, out=values)
            if name == "SOMAX":
                np.subtract(1.0, values, out=values)

            # A viewer shows these as real values
            if not (np.isfinite(values.min(initial=0.0)) and np.isfinite(values.max(initial=0.0))):
                warn_once(
                    logger,
                    "restart-not-finite",
                    "The array %s of a restart group holds values that are not finite.",
                    name,
                )
            self.writer.add(name=name, values=values, element_type=ElementType.REAL)

        if details is not None and details.threshold_pressures is not None:
            self.writer.add(
                name="THRESHPR",
                values=details.threshold_pressures.reshape(-1) * factors[FileQuantity.PRESSURE],  # type: ignore[arg-type]
                element_type=ElementType.REAL,
            )

    def write_wells(
        self,
        *,
        wells: "CompiledWellSystem",
        workspace: "WellsWorkspace",
        surface_rates: NumberArray[TwoDimensions] | None = None,
    ) -> None:
        """
        Adds the records of the wells and of their connections.

        :param wells: The compiled wells.
        :param workspace: The rates and totals of the wells.
        """
        layout = self.layout
        factors = layout.factors
        count = layout.n_wells
        iwel, swel, xwel = self.well_integers, self.well_targets, self.well_values
        iwel.fill(0)
        swel.fill(UNSET)
        xwel.fill(0.0)
        self.connection_integers.fill(0)
        self.connection_constants.fill(0.0)
        self.connection_values.fill(0.0)

        controls = wells.controls
        liquid_rate = factors[FileQuantity.LIQUID_RATE]
        gas_rate = factors[FileQuantity.GAS_RATE]
        reservoir_rate = factors[FileQuantity.RESERVOIR_RATE]
        liquid_volume = factors[FileQuantity.LIQUID_VOLUME]
        gas_volume = factors[FileQuantity.GAS_VOLUME]
        pressure = factors[FileQuantity.PRESSURE]
        injector = 1

        def finite(value: Number) -> Number:
            return float(value) if math.isfinite(value) else 0.0

        for row in range(count):
            first = row * WELL_ITEMS[0]
            kind = wells.well_kinds[row]
            is_injector = kind == injector
            rows = layout.well_connections[row]
            head = layout.well_heads[row]
            open_well = wells.schedule_statuses[row] == 1 and wells.open_statuses[row] == 1
            mode = int(controls.control_modes[row])
            phase = int(controls.injected_phases[row]) if is_injector else 0
            sign = -1.0 if is_injector else 1.0
            self.signs[row] = sign

            iwel[first : first + 5] = (head[0], head[1], head[2], head[3], rows.shape[0])
            iwel[first + WellIntegerItem.TYPE] = (
                WELL_TYPE_INJECTORS.get(phase, 4) if is_injector else WELL_TYPE_PRODUCER
            )
            code = get_control_code(
                mode=mode,
                is_injector=is_injector,
                phase=phase,
                limits=controls.limits,
                limit_row=workspace.active_limit_rows[row],
            )
            iwel[first + 7] = code
            iwel[first + 8] = code
            iwel[first + WellIntegerItem.OPEN] = 1 if open_well else 0

            target = controls.target_rates[row]
            if np.isfinite(target):
                if is_injector and mode == 0:
                    swel[row * WELL_ITEMS[1] + min(phase, 2)] = target * (
                        gas_rate if phase == 2 else liquid_rate
                    )
                elif not is_injector and mode in PRODUCER_TARGET_ITEMS:
                    item = PRODUCER_TARGET_ITEMS[mode]
                    swel[row * WELL_ITEMS[1] + item] = target * (
                        gas_rate if mode == 2 else reservoir_rate if mode == 4 else liquid_rate
                    )

            limit = controls.target_bhps[row]
            if np.isfinite(limit):
                swel[row * WELL_ITEMS[1] + 6] = limit * pressure

            oil = finite(workspace.surface_oil_rates[row]) * sign
            water = finite(workspace.surface_water_rates[row]) * sign
            gas = finite(workspace.surface_gas_rates[row]) * sign
            total = (
                finite(workspace.oil_rates[row])
                + finite(workspace.water_rates[row])
                + finite(workspace.gas_rates[row])
            ) * sign
            offset = row * WELL_ITEMS[2]
            xwel[offset + 0] = oil * liquid_rate
            xwel[offset + 1] = water * liquid_rate
            xwel[offset + 2] = gas * gas_rate
            xwel[offset + 3] = (oil + water) * liquid_rate
            xwel[offset + 4] = total * reservoir_rate
            xwel[offset + 6] = finite(workspace.bhps[row]) * pressure
            xwel[offset + 5] = finite(workspace.thps[row]) * pressure
            if not is_injector:
                liquid = abs(oil) + abs(water)
                xwel[offset + 7] = abs(water) / liquid if liquid > 0 else 0.0
                xwel[offset + 8] = (
                    abs(gas) / abs(oil) * factors[FileQuantity.GAS_OIL_RATIO] if oil else 0.0
                )

            first_total = (
                WellValueItem.INJECTION_TOTALS if is_injector else WellValueItem.PRODUCTION_TOTALS
            )
            xwel[offset + first_total] = (
                finite(workspace.cumulative_oil_volumes[row]) * liquid_volume
            )
            xwel[offset + first_total + 1] = (
                finite(workspace.cumulative_water_volumes[row]) * liquid_volume
            )
            xwel[offset + first_total + 2] = (
                finite(workspace.cumulative_gas_volumes[row]) * gas_volume
            )

        self.write_connections(wells=wells, workspace=workspace, surface_rates=surface_rates)

        add = self.writer.add
        names: list[str] = []
        for name in layout.well_names:
            text = to_file_text(name, formatted=self.writer.formatted)
            if text != name:
                warn_once(
                    logger,
                    "well-names-changed",
                    "A well name holds characters a file cannot hold (%r), so the restart file "
                    "holds it as plain ASCII.",
                    name,
                )
            # Three words of 8 characters hold a name of up to 24, the first piece first
            names.extend(text[at : at + 8] for at in (0, 8, 16))

        add(name="IWEL", values=iwel, element_type=ElementType.INTEGER)
        add(name="SWEL", values=swel, element_type=ElementType.REAL)
        add(name="XWEL", values=xwel, element_type=ElementType.DOUBLE)
        add(name="ZWEL", values=names, element_type=ElementType.CHARACTER)
        add(name="ICON", values=self.connection_integers, element_type=ElementType.INTEGER)
        add(name="SCON", values=self.connection_constants, element_type=ElementType.REAL)
        add(name="XCON", values=self.connection_values, element_type=ElementType.DOUBLE)

    def gather(self, values: NumberArray[OneDimension]) -> NumberArray[OneDimension]:
        """
        Gathers the values of each connection into a reused buffer, with a value that is not
        finite as 0.

        :param values: One value for each compiled connection.
        :returns: One value for each of `connection_rows`.
        """
        gathered = self.gathered
        np.take(values, self.connection_rows, out=gathered, mode="clip")
        np.nan_to_num(gathered, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return gathered

    def write_connections(
        self,
        *,
        wells: "CompiledWellSystem",
        workspace: "WellsWorkspace",
        surface_rates: NumberArray[TwoDimensions] | None = None,
    ) -> None:
        """
        Fills `ICON`, `SCON` and `XCON`. `XWEL` and `signs` are filled first, as a well with one
        connection gives it all it produces or takes, which is exact.

        :param wells: The compiled wells.
        :param workspace: The rates and totals of the wells.
        :param surface_rates: The surface oil, water and gas rates of each compiled connection.
            Without them those of a well with more than one connection are 0.
        """
        layout = self.layout
        rows = self.connection_rows
        perforations = wells.perforations
        pressure = layout.factors[FileQuantity.PRESSURE]
        reservoir_rate = layout.factors[FileQuantity.RESERVOIR_RATE]
        icon, scon, xcon = (
            self.connection_integers,
            self.connection_constants,
            self.connection_values,
        )

        at = self.integer_slots
        icon[at] = self.connection_numbers + 1
        icon[at[:, None] + np.arange(1, 4)] = layout.connection_ijk.reshape(-1, 3)[rows]
        icon[at + 5] = (perforations.completion_statuses[rows] == 1) & (
            perforations.row_statuses[rows] == 1
        )
        icon[at + 13] = layout.connection_directions[rows]

        shift = self.constant_slots
        factor = self.gather(perforations.well_indices)
        factor *= layout.connection_factor_scale
        scon[shift] = factor
        scon[shift + 11] = factor
        scon[shift + 1] = self.gather(perforations.representative_depths)
        diameter = self.gather(perforations.wellbore_radii)
        diameter *= 2.0
        scon[shift + 2] = diameter

        level = self.value_slots
        connection_pressure = self.gather(workspace.connection_pressures)
        connection_pressure *= pressure
        xcon[level + 34] = connection_pressure
        self.summed[:] = self.gather(workspace.connection_oil_rates)
        self.summed += self.gather(workspace.connection_water_rates)
        self.summed += self.gather(workspace.connection_gas_rates)
        self.summed *= self.signs[self.connection_wells]
        self.summed *= reservoir_rate
        xcon[level + 49] = self.summed
        if surface_rates is not None:
            liquid = layout.factors[FileQuantity.LIQUID_RATE]
            factors = (liquid, liquid, layout.factors[FileQuantity.GAS_RATE])
            signs = self.signs[self.connection_wells]
            for phase, factor in enumerate(factors):
                values = self.gather(surface_rates[:, phase])  # type: ignore[arg-type]
                values *= signs
                values *= factor
                xcon[level + phase] = values

        xcon[self.single_values] = self.well_values[self.single_wells]

    def close(self) -> None:
        """Forces the file to disk and closes it."""
        self.writer.close()
