"""Small cases for the solver tests, built once and shared."""

import functools
import re
import tempfile
import typing
import warnings
from pathlib import Path

import attrs
import numpy as np
from scipy import sparse

from bores.deck import DeckFile
from bores.reservoir.boundary.aquifers import CarterTracyAquifer, FetkovichAquifer
from bores.reservoir.boundary.aquifers.carter_tracy import AquiferInfluenceTable
from bores.reservoir.boundary.base import BoundaryCondition
from bores.reservoir.boundary.compile import compile_boundary_conditions
from bores.reservoir.boundary.factories import make_boundary_conditions
from bores.simulation.case.base import SimulationCase
from bores.simulation.case.workspace import SimulationWorkspace, build_simulation_workspace
from bores.solvers.linear.system import AquiferBorder
from bores.solvers.workspace import SolverWorkspace, build_solver_workspace
from bores.types import Boolean, Number, UnitSystem
from bores.wells.hydraulics.homogeneous import homogeneous_wellbore
from bores.wells.runtime.compile import InjectorControlModeTag, ProducerControlModeTag, WellKind
from tests.factories import (
    CO2STORE_GAS_WATER_DECK,
    DEAD_OIL_WATER_DECK,
    SPE1_DECK,
    SPE3_DECK,
    build_buckley_leverett_text,
    build_faulted_text,
    build_five_spot_text,
    build_gas_water_text,
)


def without_drsdt(text: str) -> str:
    """
    A deck without its `DRSDT` record, which the solver warns about until it applies the limit.
    SPE1 sets it to zero, so that its dissolved gas ratio cannot rise.
    """
    return re.sub(r"^DRSDT\s*\n\s*0\s*/\s*$", "", text, flags=re.M)


def build_dissolved_gas_in_water_text() -> str:
    """
    The OPM CO2 storage deck without vaporized water, which the solver does not support, and with
    a gas-water contact at mid-depth, which the equilibration needs and the deck leaves at zero.
    """
    text = CO2STORE_GAS_WATER_DECK.read_text()
    text = re.sub(r"^VAPWAT\s*$", "", text, flags=re.M)
    return text.replace(" 0 200 0 0 0 0 0 0 0 /", " 0 200 50 0 0 0 0 0 0 /")


def build_vaporized_water_text() -> str:
    """
    The OPM CO2 storage deck with its vaporized water, and with a gas-water contact at mid-depth
    so that the column has free gas above brine, which is where the vapor matters.
    """
    text = CO2STORE_GAS_WATER_DECK.read_text()
    return text.replace(" 0 200 0 0 0 0 0 0 0 /", " 0 200 50 0 0 0 0 0 0 /")


VAPOR_ROW_FACTORS = ((0.0, 0.97, 1.02), (0.5, 0.985, 1.01), (1.0, 1.0, 1.0))
"""
The rows of each pressure of a `PVTGW` made by `with_water_vapor`: the fraction of the saturated
`Rvw`, of the saturated `Bg` and of the saturated viscosity.
"""

VAPOR_SATURATED_RATIO = 0.005
"""STB/Mscf of water in the saturated gas of `with_water_vapor`."""

FAINT_SATURATED_RATIO = 1e-12
"""STB/Mscf of water in a saturated gas so thin that it has no effect on a run."""


def with_water_vapor(
    text: str, *, vaporized_oil: Boolean, saturated_ratio: Number = VAPOR_SATURATED_RATIO
) -> str:
    """
    A deck with `VAPWAT` and a `PVTGW` whose saturated rows are its gas table's saturated rows.

    :param text: A deck with oil, gas and water, in FIELD units.
    :param vaporized_oil: Whether the deck's gas is `PVTG` (`VAPOIL`). The `PVDG` of a deck without
        it is replaced, so that `PVTGW` alone is the gas.
    :param saturated_ratio: `Rvw` of the saturated rows, in STB/Mscf.
    :returns: The deck text.
    """
    text = re.sub(r"^WATER\s*$", "WATER\nVAPWAT", text, count=1, flags=re.M)
    if vaporized_oil:
        block = re.search(r"^PVTG\b.*?^/\s*$", text, flags=re.M | re.S)
        rows = re.findall(
            r"^[ \t]*([0-9.]+)[ \t]+[0-9.]+[ \t]+([0-9.]+)[ \t]+([0-9.]+)",
            block.group(0),
            flags=re.M,  # type: ignore[union-attr]
        )
        # The first row of a pressure is its saturated one
        seen: dict[str, tuple[str, str]] = {}
        for pressure, fvf, viscosity in rows:
            seen.setdefault(pressure, (fvf, viscosity))
        saturated = [(float(p), float(f), float(v)) for p, (f, v) in seen.items()]
    else:
        block = re.search(r"^PVDG\b.*?/[ \t]*$", text, flags=re.M | re.S)
        saturated = [
            (float(p), float(f), float(v))
            for p, f, v in re.findall(
                r"^([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)",
                block.group(0),
                flags=re.M,  # type: ignore[union-attr]
            )
        ]
        text = text.replace(block.group(0), "")  # type: ignore[union-attr]
    lines = ["PVTGW"]
    for pressure, fvf, viscosity in saturated:
        for index, (ratio, fvf_factor, viscosity_factor) in enumerate(VAPOR_ROW_FACTORS):
            lead = f"{pressure:g}" if index == 0 else ""
            end = " /" if index == len(VAPOR_ROW_FACTORS) - 1 else ""
            lines.append(
                f"{lead:>8} {ratio * saturated_ratio:.6g} {fvf * fvf_factor:.9g} "
                f"{viscosity * viscosity_factor:.9g}{end}"
            )
    lines.append("/\n")
    return re.sub(r"^PVTW\b", "\n".join(lines) + "\nPVTW", text, count=1, flags=re.M)


IMBIBITION_RELATIVE_PERMEABILITY_FACTOR = 0.3
"""How much lower the imbibition curves of `with_hysteresis` are than the drainage curves."""


def with_hysteresis(text: str) -> str:
    """
    A deck with saturation hysteresis: a second table set, the first with its water and gas
    relative permeabilities scaled by `IMBIBITION_RELATIVE_PERMEABILITY_FACTOR`, used by every
    cell as its imbibition curves (`IMBNUM 2`), `SATNUM 1` for the drainage curves.

    :param text: A deck with one `SWOF` and one `SGOF` table, `TABDIMS` left empty and no
        `REGIONS` section, such as SPE1.
    :returns: The deck text.
    """
    lines = text.split("\n")

    def scaled_copy(keyword: str) -> None:
        start = next(i for i, line in enumerate(lines) if line.strip() == keyword)
        end = next(i for i in range(start, len(lines)) if lines[i].rstrip().endswith("/"))
        copy = []
        for line in lines[start + 1 : end + 1]:
            content = line.split("--")[0].strip().rstrip("/").split()
            if not content:
                continue
            content[1] = repr(float(content[1]) * IMBIBITION_RELATIVE_PERMEABILITY_FACTOR)
            copy.append(" ".join(content))
        copy[-1] += " /"
        lines[end + 1 : end + 1] = copy

    scaled_copy("SWOF")
    scaled_copy("SGOF")
    out = "\n".join(lines)
    out = out.replace("TABDIMS\n/", "TABDIMS\n 2 /", 1)
    out = out.replace("RUNSPEC\n", "RUNSPEC\nSATOPTS\n HYSTER /\n", 1)
    out = out.replace(
        "\nSOLUTION\n", "\nREGIONS\nSATNUM\n 300*1 /\nIMBNUM\n 300*2 /\n\nSOLUTION\n", 1
    )
    return out.replace("\nPVTW", "\nEHYSTR\n 0.1 0 1.0 0.1 BOTH RETR DRAIN WATER /\n\nPVTW", 1)


def with_group_oil_target(text: str, *, group: str, oil_rate: float) -> str:
    """
    A deck whose group `group` is held to an oil rate by a `GCONPROD` record. The producer is put
    under group control (`GRUP`), as a well with a control of its own is not held to a group
    target.

    :param text: A deck with a `WCONINJE` record, such as SPE1.
    :param group: The group the producers belong to.
    :param oil_rate: The group's oil rate target.
    :returns: The deck text.
    """
    text = re.sub(r"('PROD'\s+'OPEN'\s+)'ORAT'", r"\1'GRUP'", text, count=1)
    return text.replace(
        "\nWCONINJE",
        f"\nGCONPROD\n '{group}' 'ORAT' {oil_rate} 3* 'NONE' 'YES' /\n/\n\nWCONINJE",
        1,
    )


def with_group_shortfall(text: str, *, group: str, oil_rate: float) -> str:
    """
    A deck whose group `group` is held to an oil rate by two producers under group control, one
    of which, `PROD`, sits at a bottom-hole pressure limit too high to deliver its share, so that
    the other, `PROD2`, makes up what it leaves short.

    :param text: A deck with the SPE1 well records.
    :param group: The group the producers belong to.
    :param oil_rate: The group's oil rate target.
    :returns: The deck text.
    """
    text = re.sub(
        r"(\t'INJ'\s+'G1')",
        "\t'PROD2'\t  'G1'\t   1\t  10   8400\t       'OIL' /\n\\1",
        text,
        count=1,
    )
    text = re.sub(
        r"(\t'INJ'\s+1\s+1\s+1\s+1\s+'OPEN')",
        "\t'PROD2'\t 1\t  10\t   3\t   3\t    'OPEN'\t    1*\t  1*\t  0.5 /\n\\1",
        text,
        count=1,
    )
    text = re.sub(
        r"\t'PROD'\s+'OPEN'\s+'ORAT'\s+20000\s+4\*\s+1000 /",
        "\t'PROD'   'OPEN'   'GRUP'   100000   4*   4300 /\n"
        "\t'PROD2'  'OPEN'   'GRUP'   100000   4*   1000 /",
        text,
        count=1,
    )
    return text.replace(
        "\nWCONINJE",
        f"\nGCONPROD\n '{group}' 'ORAT' {oil_rate} 3* 'NONE' 'YES' /\n/\n\nWCONINJE",
        1,
    )


def with_imbibition_capillary_pressure(text: str, *, factor: float) -> str:
    """
    Scales the capillary pressure of the second `SWOF` and `SGOF` tables of a deck with saturation
    hysteresis, which are the imbibition curves, so that a cell that turns round changes phase
    pressures.

    :param text: A deck from `with_hysteresis`, whose tables carry a capillary pressure.
    :param factor: What the imbibition capillary pressure is multiplied by.
    :returns: The deck text.
    """
    lines = text.split("\n")
    for keyword in ("SWOF", "SGOF"):
        start = next(i for i, line in enumerate(lines) if line.strip() == keyword)
        tables_ended = 0
        for index in range(start + 1, len(lines)):
            content = lines[index].split("--")[0].strip().rstrip("/").split()
            ends = lines[index].split("--")[0].rstrip().endswith("/")
            if content and tables_ended == 1:
                content[3] = repr(float(content[3]) * factor)
                lines[index] = " ".join(content) + (" /" if ends else "")
            if ends:
                tables_ended += 1
            if tables_ended == 2:
                break
    return "\n".join(lines)


def with_capillary_pressure(text: str) -> str:
    """
    A deck whose `SWOF` and `SGOF` tables carry a capillary pressure, falling from 10 psi at the
    lowest water saturation to zero at the highest, and rising 6 psi per unit of gas saturation.

    :param text: A deck with `SWOF` and `SGOF` tables, such as SPE1.
    :returns: The deck text.
    """
    lines = text.split("\n")

    def rewrite(keyword: str, pressure: typing.Callable[[float], float]) -> None:
        start = next(i for i, line in enumerate(lines) if line.strip() == keyword)
        end = next(i for i in range(start, len(lines)) if lines[i].rstrip().endswith("/"))
        for index in range(start + 1, end + 1):
            content = lines[index].split("--")[0].strip().rstrip("/").split()
            if not content:
                continue
            content[3] = repr(pressure(float(content[0])))
            lines[index] = " ".join(content) + (" /" if index == end else "")

    rewrite("SWOF", lambda sw: 10.0 * (1.0 - sw) / 0.88)
    rewrite("SGOF", lambda sg: 6.0 * sg)
    return "\n".join(lines)


def with_endpoint_scaling(text: str) -> str:
    """
    A deck whose cells have their own connate and critical water saturations (`SWL`, `SWCR`), so
    the saturation functions are scaled cell by cell.

    :param text: A deck with 300 cells and a `PVTW` record, such as SPE1.
    :returns: The deck text.
    """
    connate = " ".join(f"{0.10 + 0.01 * (cell % 5):.2f}" for cell in range(300))
    out = text.replace("RUNSPEC\n", "RUNSPEC\nENDSCALE\n/\n", 1)
    return out.replace("\nPVTW", f"\nSWL\n {connate} /\n\nSWCR\n {connate} /\n\nPVTW", 1)


def as_depletion(text: str) -> str:
    """
    A deck whose injector is shut and whose timer runs sixty ten-day steps, so that the producer
    depletes the reservoir by solution gas drive.

    :param text: A deck with a gas injector `INJ` and a `TSTEP` record, such as SPE1.
    :returns: The deck text.
    """
    text = re.sub(r"('INJ'\s+'GAS'\s+)'OPEN'", r"\1'SHUT'", text, count=1)
    return re.sub(r"TSTEP\n(--.*\n)*\s*[^\n]*/", "TSTEP\n 60*10 /", text, count=1)


def with_economic_limit(text: str, *, minimum_oil_rate: float) -> str:
    """
    A deck whose producer `PROD` is shut by a `WECON` oil rate floor.

    :param text: A deck with a `WCONPROD` record for `PROD`, such as SPE1.
    :param minimum_oil_rate: The rate under which the well is shut.
    :returns: The deck text.
    """
    return text.replace(
        "\nWCONINJE",
        f"\nWECON\n 'PROD' {minimum_oil_rate} 0 1* 1* 1* WELL /\n/\n\nWCONINJE",
        1,
    )


def with_threshold_pressures(
    text: str, *, record: str, second_region_pressure: float = 4800.0
) -> str:
    """
    A deck whose first layer is equilibration region 1 and whose other layers are region 2, with
    threshold pressures between them.

    :param text: The SPE1 deck, which has one equilibration region and 100 cells to a layer.
    :param record: The records of `THPRES`, such as `"1 2 100 /"`, `"1 2 /"` for the equilibrium
        default, or `""` for none.
    :param second_region_pressure: The pressure at the datum depth of region 2 (the pressure of
        region 1 is 4800), which sets the pressure difference between the regions at the start.
    :returns: The deck text.
    """
    text = text.replace("EQLDIMS\n/", "EQLDIMS\n 2 /\n\nEQLOPTS\n 'THPRES' /", 1)
    text = text.replace("\nSOLUTION\n", "\nREGIONS\n\nEQLNUM\n 100*1 200*2 /\n\nSOLUTION\n", 1)
    text = text.replace(
        "\t8400 4800 8450 0 8300 0 1 0 0 /",
        f"\t8400 4800 8450 0 8300 0 1 0 0 /\n\t8400 {second_region_pressure} 8450 0 8300 0 2 0 0 /",
        1,
    )
    return text.replace(
        "8450 1.270 /\n", f"8450 1.270 /\n8300 1.270\n8450 1.270 /\n\nTHPRES\n{record}\n/\n", 1
    )


DECKS = {
    "dead_oil_water": lambda: DEAD_OIL_WATER_DECK,
    "three_phase": lambda: without_drsdt(SPE1_DECK.read_text()),
    "three_phase_drsdt": SPE1_DECK.read_text,
    "threshold_given": lambda: with_threshold_pressures(
        SPE1_DECK.read_text(encoding="utf-8"), record="1 2 100 /"
    ),
    "threshold_default": lambda: with_threshold_pressures(
        SPE1_DECK.read_text(encoding="utf-8"), record="1 2 /", second_region_pressure=4850.0
    ),
    "three_phase_group_target": lambda: with_group_oil_target(
        without_drsdt(SPE1_DECK.read_text(encoding="utf-8")), group="G1", oil_rate=5000.0
    ),
    "three_phase_group_shortfall": lambda: with_group_shortfall(
        without_drsdt(SPE1_DECK.read_text(encoding="utf-8")), group="G1", oil_rate=30000.0
    ),
    "three_phase_two_producers": lambda: with_group_shortfall(
        without_drsdt(SPE1_DECK.read_text(encoding="utf-8")), group="G1", oil_rate=5000.0
    ).replace("'GRUP'   100000   4*   4300", "'GRUP'   100000   4*   1000"),
    "three_phase_depletion": lambda: as_depletion(without_drsdt(SPE1_DECK.read_text())),
    "three_phase_capillary": lambda: with_capillary_pressure(without_drsdt(SPE1_DECK.read_text())),
    "three_phase_scaled": lambda: with_endpoint_scaling(without_drsdt(SPE1_DECK.read_text())),
    "three_phase_economic_limit": lambda: with_economic_limit(
        without_drsdt(SPE1_DECK.read_text()), minimum_oil_rate=1e9
    ),
    "three_phase_hysteresis": lambda: with_hysteresis(without_drsdt(SPE1_DECK.read_text())),
    "three_phase_capillary_hysteresis": lambda: with_imbibition_capillary_pressure(
        with_hysteresis(with_capillary_pressure(without_drsdt(SPE1_DECK.read_text()))),
        factor=0.3,
    ),
    "gas_water": lambda: without_drsdt(build_gas_water_text()),
    "buckley_leverett": build_buckley_leverett_text,
    "five_spot": build_five_spot_text,
    "layered_five_spot": lambda: build_five_spot_text(size=4, layers=3),
    "faulted": build_faulted_text,
    "wet_gas": SPE3_DECK.read_text,
    "dissolved_gas_in_water": build_dissolved_gas_in_water_text,
    "vaporized_water": build_vaporized_water_text,
    "wet_gas_water_vapor": lambda: with_water_vapor(SPE3_DECK.read_text(), vaporized_oil=True),
    "wet_gas_faint_water_vapor": lambda: with_water_vapor(
        SPE3_DECK.read_text(), vaporized_oil=True, saturated_ratio=FAINT_SATURATED_RATIO
    ),
    "live_oil_water_vapor": lambda: with_water_vapor(
        without_drsdt(SPE1_DECK.read_text()), vaporized_oil=False
    ),
}


@functools.cache
def make_tiny_case(*, name: str) -> tuple[SimulationCase, SimulationWorkspace, SolverWorkspace]:
    """
    Builds a small case from a bundled deck: the case, its simulation workspace and its solver
    workspace. Cached per name, so callers must not mutate what they get back.

    :param name: `"dead_oil_water"` (two phases, nothing switches), `"three_phase"` (SPE1:
        live oil with free gas capable of switching) or `"gas_water"` (SPE1 turned gas-water).
    :returns: `(case, simulation_workspace, solver_workspace)`.
    """
    path = Path(tempfile.mkdtemp()) / f"{name}.DATA"
    path.write_text(DECKS[name]())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case = SimulationCase.from_deck(
            DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD),
            temperature=200.0,
            curve_interpolation="smooth",
        )
        model = case.model
        simulation_workspace = build_simulation_workspace(
            reservoir=model.reservoir,
            regions=model.reservoir.regions,
            fluid=model.fluid,
            initial_state=case.initial_state,
            n_wells=0,
            n_connections=0,
            runspec=case.runspec,
            dtype=np.float64,
        )
        solver_workspace = build_solver_workspace(
            case=case, simulation_workspace=simulation_workspace
        )
    return case, simulation_workspace, solver_workspace


make_fresh_case = make_tiny_case.__wrapped__
"""Like `make_tiny_case`, but builds a new case each time, for a test that runs or changes it."""


def make_case_with_tubing_limit(*, thp: float, with_tubing: bool = True) -> SimulationCase:
    """
    SPE1 whose producer `PROD` has a tubing head pressure limit of `thp`, with a homogeneous
    wellbore of 2.5 inch tubing as its tubing performance. Not cached.

    :param thp: The producer's THP limit, in psi.
    :param with_tubing: Give the producer tubing performance, which a THP limit needs.
    :returns: The case.
    """
    text = re.sub(
        r"('PROD'\s+'OPEN'\s+'ORAT'\s+20000\s+4\*\s+1000)\s*/",
        rf"\1 {thp} /",
        without_drsdt(SPE1_DECK.read_text(encoding="utf-8")),
        count=1,
    )
    path = Path(tempfile.mkdtemp()) / "tubing.DATA"
    path.write_text(text)
    tubing = (
        homogeneous_wellbore(tubing_inner_diameter=2.5, unit_system=UnitSystem.FIELD)
        if with_tubing
        else None
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SimulationCase.from_deck(
            DeckFile(str(path), encoding="utf-8", unit_system=UnitSystem.FIELD),
            tubing_performance=tubing,
            temperature=200.0,
        )


def make_case_with_nnc(
    *, name: str, cells: tuple[int, int], transmissibility: float
) -> SimulationCase:
    """
    A fresh case `name` whose grid has one non-neighbour connection between two cells. Not cached.

    :param name: A name `make_tiny_case` knows.
    :param cells: The two cells the connection joins, by cell index.
    :param transmissibility: Its flow transmissibility.
    :returns: The case.
    """
    case, _, _ = make_tiny_case.__wrapped__(name=name)
    reservoir = case.model.reservoir
    grid = attrs.evolve(
        reservoir.grid,  # type: ignore[type-var]
        nnc_cell_indices=np.array([cells], dtype=np.int32),
        nnc_transmissibilities=np.array([transmissibility]),
    )
    # The reservoir is not an attrs class and keeps the transmissibilities it computed from the
    # grid it was built with
    object.__setattr__(reservoir, "grid", grid)
    reservoir.invalidate_transmissibilities()
    object.__setattr__(case, "_workspace", None)
    return case


AQUIFER_MODELS = (
    "fetkovich",
    "carter_tracy_infinite",
    "carter_tracy_bounded",
    "carter_tracy_table",
    "carter_tracy_physical",
)
"""Every analytic aquifer model `make_aquifer` builds."""


def make_aquifer(
    *, model: str, initial_pressure: Number, strength: Number = 1.0
) -> BoundaryCondition:
    """
    Builds an analytic aquifer of one of the models, each of about the same strength: at a
    `strength` of one, a pressure drop of a psi brings in some thousands of reservoir cubic feet a
    day over the first days.

    :param model: One of `AQUIFER_MODELS`.
    :param initial_pressure: The pressure the aquifer starts at.
    :param strength: What the aquifer's productivity or constant is multiplied by.
    :returns: The aquifer.
    """
    if model == "fetkovich":
        return FetkovichAquifer(
            initial_pressure=initial_pressure,
            aquifer_productivity_index=5000.0 * strength,
            initial_aquifer_water_volume=1e9,
            aquifer_compressibility=3e-6,
        )
    calibrated = {
        "initial_pressure": initial_pressure,
        "aquifer_constant": 5000.0 * strength,
        "dimensionless_time_scale": 1.0,
    }
    if model == "carter_tracy_infinite":
        return CarterTracyAquifer(**calibrated)
    if model == "carter_tracy_bounded":
        return CarterTracyAquifer(
            **calibrated, bounded_aquifer=True, dimensionless_radius_ratio=5.0
        )
    if model == "carter_tracy_table":
        table = AquiferInfluenceTable(
            times=np.array([0.0, 0.5, 1.0, 5.0, 20.0, 100.0]),
            pressures=np.array([0.0, 0.45, 0.8, 1.9, 2.9, 4.2]),
        )
        return CarterTracyAquifer(**calibrated, influence_table=table)
    if model == "carter_tracy_physical":
        return CarterTracyAquifer(
            initial_pressure=initial_pressure,
            aquifer_permeability=1000.0,
            aquifer_porosity=0.2,
            aquifer_compressibility=3e-6,
            water_viscosity=0.5,
            inner_radius=12000.0,
            aquifer_thickness=9.2 * strength,
        )
    raise ValueError(f"Unknown aquifer model {model!r}")


def make_bounded_case(
    *,
    name: str,
    sides: dict[str, BoundaryCondition],
    with_wells: Boolean = False,
    producer_rate: Number | None = None,
    injector_bhp: Number | None = None,
) -> tuple[SimulationCase, SolverWorkspace]:
    """
    Builds the tiny case `name` with boundary conditions on some sides of its grid. Not cached,
    because the boundary conditions differ per call.

    :param name: A name `make_tiny_case` knows.
    :param sides: The condition on each side, by side name (`"west"` and so on).
    :param with_wells: Whether the case keeps the wells of its deck. Without them the grid has
        none.
    :param producer_rate: A liquid rate (surface volume per day) that holds every producer, in
        place of the control of the deck. Needs `with_wells`.
    :param injector_bhp: A bottom-hole pressure that holds every injector, in place of the control
        of the deck. Needs `with_wells`.
    :returns: The case and its solver workspace.
    """
    case, _, _ = make_tiny_case(name=name)
    reservoir = case.model.reservoir
    compiled = compile_boundary_conditions(
        boundary_conditions=make_boundary_conditions(reservoir.grid, sides=sides),
        reservoir=reservoir,
        dtype=np.float64,
    )
    model = case.model._replace(boundary_conditions=compiled)
    wells = model.wells
    if (
        with_wells
        and wells is not None
        and (producer_rate is not None or injector_bhp is not None)
    ):
        controls = wells.controls
        is_producer = controls.well_kinds == WellKind.PRODUCER
        modes = controls.control_modes.copy()
        target_rates = controls.target_rates.copy()
        target_bhps = controls.target_bhps.copy()
        if producer_rate is not None:
            modes[is_producer] = ProducerControlModeTag.LIQUID_RATE
            target_rates[is_producer] = producer_rate
        if injector_bhp is not None:
            modes[~is_producer] = InjectorControlModeTag.BHP
            target_bhps[~is_producer] = injector_bhp
        wells = wells._replace(
            controls=controls._replace(
                control_modes=modes, target_rates=target_rates, target_bhps=target_bhps
            )
        )
        model = model._replace(wells=wells)
    bounded = attrs.evolve(case, model=model)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if with_wells:
            simulation_workspace = bounded.build_workspace(dtype=np.float64)
        else:
            simulation_workspace = build_simulation_workspace(
                reservoir=reservoir,
                regions=reservoir.regions,
                fluid=bounded.model.fluid,
                initial_state=bounded.initial_state,
                n_wells=0,
                n_connections=0,
                runspec=bounded.runspec,
                boundary_conditions=compiled,
                dtype=np.float64,
            )
        return bounded, build_solver_workspace(
            case=bounded, simulation_workspace=simulation_workspace
        )


def make_case_with_wells(*, name: str) -> tuple[SimulationCase, SolverWorkspace]:
    """
    Builds the tiny case `name` with its deck's wells in the solver workspace. The case is a
    copy with its own compiled wells, because a test changes their open status and rates.

    :param name: A name `make_tiny_case` knows.
    :returns: The case and its solver workspace.
    """
    shared, _, _ = make_tiny_case(name=name)
    case = attrs.evolve(
        shared, model=shared.model._replace(wells=shared.model.wells.copy_mutable())
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case, build_solver_workspace(
            case=case, simulation_workspace=case.build_workspace(dtype=np.float64)
        )


def make_case_with_bhp_wells(
    *, name: str, producer_bhp: float, injector_bhp: float
) -> tuple[SimulationCase, SolverWorkspace]:
    """
    As `make_case_with_wells`, with every well held at a bottom-hole pressure, so that their
    rates depend on the cells and nothing else.

    :param name: A name `make_tiny_case` knows.
    :param producer_bhp: Bottom-hole pressure of the producers.
    :param injector_bhp: Bottom-hole pressure of the injectors.
    :returns: The case and its solver workspace.
    """
    case, _, _ = make_tiny_case(name=name)
    wells = case.model.wells
    assert wells is not None
    controls = wells.controls
    kinds = controls.well_kinds
    modes = np.where(
        kinds == WellKind.PRODUCER, ProducerControlModeTag.BHP, InjectorControlModeTag.BHP
    )
    targets = np.where(kinds == WellKind.PRODUCER, producer_bhp, injector_bhp)
    bounded = attrs.evolve(
        case,
        model=case.model._replace(
            wells=wells._replace(
                controls=controls._replace(
                    control_modes=modes.astype(controls.control_modes.dtype), target_bhps=targets
                )
            )
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bounded, build_solver_workspace(
            case=bounded, simulation_workspace=bounded.build_workspace(dtype=np.float64)
        )


def make_limited_workspace(*, name: str, **limits: float | bool) -> SolverWorkspace:
    """
    Builds the solver workspace of the tiny case `name` with limits on the rise of `Rs` and `Rv`
    (`maximum_solution_gor_increase_rate`, `solution_gor_limit_applies_to_all_cells`,
    `maximum_vaporized_oil_gas_ratio_increase_rate`). Not cached, because it is moved around.

    :param name: A name `make_tiny_case` knows.
    :param limits: Physics options to set.
    :returns: The solver workspace of the evolved case.
    """
    case, _, _ = make_tiny_case(name=name)
    physics = attrs.evolve(case.runspec.physics_options, **limits)
    limited = attrs.evolve(case, runspec=attrs.evolve(case.runspec, physics_options=physics))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_solver_workspace(
            case=limited, simulation_workspace=limited.build_workspace(dtype=np.float64)
        )


def make_hysteresis_workspace(*, name: str) -> SolverWorkspace:
    """
    Builds the solver workspace of the tiny case `name`, a deck with saturation hysteresis, so
    that it keeps a saturation history. Not cached, because the history is moved around.

    :param name: A name `make_tiny_case` knows.
    :returns: The solver workspace of the case.
    """
    case, _, _ = make_tiny_case(name=name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return build_solver_workspace(
            case=case, simulation_workspace=case.build_workspace(dtype=np.float64)
        )


class BorderedSystem(typing.NamedTuple):
    """A system of 3x3 blocks with an aquifer coupling, built without a simulation."""

    sparse_part: sparse.bsr_array
    """The blocks without the cells' own entries of the coupling."""

    matrix: sparse.csr_array
    """The blocks as the Jacobian holds them: with the cells' own entries."""

    border: AquiferBorder
    """The coupling."""

    rhs: np.ndarray
    """The right-hand side."""


def make_bordered_system(
    *, shape: tuple[int, int, int], aquifer_sides: int = 1, strength: float = 5.0, seed: int = 0
) -> BorderedSystem:
    """
    Builds a non-symmetric block system on a grid of cells (a seven-point stencil of 3x3 blocks)
    with aquifer coupling on the first `aquifer_sides` of its west and east faces: one term for
    the first equation of each, over every cell of the face.

    :param shape: Cells in `i`, `j` and `k`.
    :param aquifer_sides: 1 for an aquifer on the west face, 2 for one on the east face too.
    :param strength: The `Λ` of each term.
    :param seed: Seed of the random generator.
    :returns: The system.
    """
    generator = np.random.default_rng(seed)
    nx, ny, nz = shape
    cells = nx * ny * nz
    size = 3 * cells

    def chain(length: int) -> sparse.csr_array:
        return sparse.diags_array(
            [np.ones(length - 1), np.ones(length - 1)], offsets=[-1, 1], format="csr"
        )

    adjacency = (
        sparse.kron(sparse.identity(nz * ny), chain(nx))
        + sparse.kron(sparse.identity(nz), sparse.kron(chain(ny), sparse.identity(nx)))
        + sparse.kron(chain(nz), sparse.identity(nx * ny))
    )
    off_block = -0.4 * (np.eye(3) + 0.3 * generator.standard_normal((3, 3)))
    diagonal_block = 6.0 * np.eye(3) + 0.5 * generator.standard_normal((3, 3))
    base = sparse.csr_array(
        sparse.kron(adjacency, off_block) + sparse.kron(sparse.identity(cells), diagonal_block)
    )

    u_rows, u_columns, u_values = [], [], []
    v_rows, v_columns, v_values = [], [], []
    own_rows, own_columns, own_values = [], [], []
    slopes = np.array([1.0, 0.1, 0.05])
    index = np.arange(cells).reshape(nz, ny, nx)
    for term, face in enumerate([0, nx - 1][:aquifer_sides]):
        face_cells = index[:, :, face].ravel()
        weights = -generator.uniform(0.5, 1.5, face_cells.size) / np.sqrt(face_cells.size)
        u_rows.append(3 * face_cells)
        u_columns.append(np.full(face_cells.size, term))
        u_values.append(weights)
        for column, slope in enumerate(slopes):
            v_rows.append(3 * face_cells + column)
            v_columns.append(np.full(face_cells.size, term))
            v_values.append(-weights * slope)
            own_rows.append(3 * face_cells)
            own_columns.append(3 * face_cells + column)
            own_values.append(strength * weights * (-weights * slope))

    def stack(parts: list) -> np.ndarray:
        return np.concatenate(parts)

    terms = aquifer_sides
    border = AquiferBorder(
        u=sparse.csr_array(
            (stack(u_values), (stack(u_rows), stack(u_columns))), shape=(size, terms)
        ),
        v=sparse.csr_array(
            (stack(v_values), (stack(v_rows), stack(v_columns))), shape=(size, terms)
        ),
        rate_derivatives=np.full(terms, strength),
        diagonal=sparse.csr_array(
            (stack(own_values), (stack(own_rows), stack(own_columns))), shape=(size, size)
        ),
    )
    matrix = sparse.csr_array(base + border.diagonal)
    return BorderedSystem(
        sparse_part=sparse.bsr_array(base, blocksize=(3, 3)),
        matrix=matrix,
        border=border,
        rhs=generator.standard_normal(size),
    )
