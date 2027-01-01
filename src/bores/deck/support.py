"""
What the deck loaders do with each keyword a deck can hold.

The deck index (`DeckFile`) knows every keyword that is written in a deck, but a keyword being
parsed does not mean a loader uses it, and a keyword the index does not know is skipped without a
word. A run that skips a keyword which changes the results gives a wrong answer that looks right.
This module holds one status for each keyword and checks a deck against them before anything is
loaded, in one pass over the deck's index, so nothing is parsed except the few records of partly
supported keywords whose items are looked at.

A keyword is one of:

* supported: a loader reads it and acts on all of it,
* partial: a loader reads it, but some of its items or modes are not used,
* harmless: nothing it says can change the results (output control, sizes, solver tuning),
* critical: no loader acts on it, and ignoring it changes the results.

For a partly supported keyword only the items the deck sets that are not used are reported, each
with the value the deck gave, so a deck that uses only the supported items raises nothing. A keyword
that is not in the table is unknown. Under `"high"` strictness a critical finding stops the load and
every critical finding is named at once. Under `"low"` it is one warning instead. Partial and
unknown findings are one warning each, and harmless ones a single debug log.
"""

import enum
import logging
import types
import typing
import warnings
from collections.abc import Collection, Iterable, Mapping

import attrs

from bores.deck.file import DeckFile
from bores.deck.keywords.schedule import TUNING
from bores.errors import ValidationError
from bores.types import Boolean, Integer
from bores.utils import render_table

__all__ = [
    "ITEM_RULES",
    "KEYWORD_SUPPORT",
    "SECTION_OVERRIDES",
    "ItemRule",
    "KeywordFinding",
    "KeywordStatus",
    "KeywordStrictness",
    "KeywordSupport",
    "KeywordSupportReport",
    "KeywordSupportWarning",
    "UnsupportedKeywordError",
    "check_keyword_support",
    "describe_keyword_support",
]

logger = logging.getLogger(__name__)

KeywordStrictness = typing.Literal["high", "low"]
"""How a critical keyword is treated: `"high"` stops the load, `"low"` warns and goes on."""


class KeywordSupport(enum.Enum):
    """How much of a keyword the loaders act on."""

    SUPPORTED = "supported"
    """Every item of the keyword is read and acted on."""

    PARTIAL = "partial"
    """The keyword is read, but some of its items or modes are not used."""

    HARMLESS = "harmless"
    """Ignoring the keyword cannot change the results."""

    CRITICAL = "critical"
    """Nothing acts on the keyword, and ignoring it changes the results."""

    UNKNOWN = "unknown"
    """The keyword is not in the table, so nothing is known about what ignoring it does."""


@attrs.frozen
class KeywordStatus:
    """What the loaders do with one keyword."""

    support: KeywordSupport
    """How much of the keyword is acted on."""

    note: str
    """What is and is not used, as a short sentence. Mostly empty for a supported keyword."""

    alternative: str = ""
    """What to do instead, where the deck or the case can say the same thing. Empty if nothing."""


@attrs.frozen
class ItemRule:
    """An item of a partly supported keyword that is not used."""

    note: str
    """What is not done with the item, and what that does to the result."""

    support: KeywordSupport = KeywordSupport.PARTIAL
    """How much the unused item matters: `CRITICAL` if it changes the results, `HARMLESS` if not."""

    values: frozenset[str] | None = None
    """The upper-case values that are not used. `None` means any value other than the default."""

    requires: str = ""
    """A keyword the deck must also hold for the item to matter. Empty if it matters alone."""


@attrs.frozen
class KeywordFinding:
    """A keyword, or one item of a keyword, found in a deck, with what the loaders do with it."""

    keyword: str
    """The upper-case keyword name."""

    support: KeywordSupport
    """How the loaders treat what was found."""

    section: str
    """The section the keyword is in, such as `GRID`. Empty before the first section keyword."""

    line: Integer
    """The line of the first record of the keyword, counted in the deck text after its includes
    are inlined. `0` if the index does not know it."""

    file: str
    """The deck file the keyword was read from, or empty for a deck made from text or bytes."""

    item: str
    """The item the finding is about, such as `max_empty_gap`, or empty for the whole keyword."""

    value: str
    """The value the deck gave the item, or empty."""

    note: str
    """What is not done, and what that does to the result. Empty for an unknown keyword."""

    alternative: str
    """What to do instead, where there is a way. Empty if not."""

    def describe(self) -> str:
        """Returns the finding as one line: where it is, what it is, and what is lost."""
        where = " ".join(
            part
            for part in (
                self.section,
                f"line {self.line}" if self.line > 0 else "",
                f"of {self.file}" if self.file else "",
            )
            if part
        )
        what = self.keyword
        if self.item:
            what += f" item {self.item}" + (f" = {self.value}" if self.value else "")
        text = f"{what} ({where}): " if where else f"{what}: "
        text += self.note or "Nothing is known about it, so it is ignored."
        if self.alternative:
            text += f" Instead: {self.alternative}"
        return text


@attrs.frozen
class KeywordSupportReport:
    """What a deck holds, by how well the loaders support each keyword."""

    critical: tuple[KeywordFinding, ...]
    """Findings that no loader acts on and that change the results."""

    partial: tuple[KeywordFinding, ...]
    """Items of partly supported keywords that the deck sets and that are not used."""

    harmless: tuple[KeywordFinding, ...]
    """Findings that cannot change the results, including summary vectors that are not recorded."""

    unknown: tuple[KeywordFinding, ...]
    """Keywords that are not in the table. Nothing is known about what ignoring them does."""

    def describe(self) -> str:
        """
        Describes every finding, one line each, grouped by severity with the counts.

        :returns: The counts on the first line, then the critical, partial, unknown and harmless
            findings under a heading each. Empty classes are left out.
        """
        lines = [
            f"{len(self.critical)} critical, {len(self.partial)} partial, "
            f"{len(self.unknown)} unknown, {len(self.harmless)} harmless."
        ]
        for title, findings in (
            ("Critical (not supported, changes the results)", self.critical),
            ("Partial (items that are not used)", self.partial),
            ("Unknown (not in the table, ignored)", self.unknown),
            ("Harmless (cannot change the results)", self.harmless),
        ):
            if findings:
                lines.append(f"{title}:")
                lines.extend(f"  {finding.describe()}" for finding in findings)
        return "\n".join(lines)


class KeywordSupportWarning(UserWarning):
    """A deck holds keywords that are not or only partly supported."""


class UnsupportedKeywordError(ValidationError):
    """A deck holds keywords that are not supported and would change the results."""


def build_table(
    groups: Iterable[tuple[KeywordSupport, str, Iterable[str]]],
) -> Mapping[str, KeywordStatus]:
    """
    Builds the keyword table from groups of keywords that share a status and a note.

    :param groups: Each group's support, note and keyword names.
    :returns: A read-only mapping from the upper-case keyword name to its status, with the
        alternative `ALTERNATIVES` gives it.
    :raises ValueError: If a keyword is in more than one group.
    """
    table: dict[str, KeywordStatus] = {}
    for support, note, names in groups:
        for name in names:
            if name in table:
                raise ValueError(f"Keyword {name} is given more than one status.")
            table[name] = KeywordStatus(
                support=support, note=note, alternative=ALTERNATIVES.get(name, "")
            )
    return types.MappingProxyType(table)


ALTERNATIVES: Mapping[str, str] = {
    "RESTART": "Give `initial_state` to `load_case`.",
}
"""What to write or pass instead of a keyword that is not supported, where there is a way."""

SUPPORTED_KEYWORDS: str = (
    "THPRES AAQP AAQR ENDSKIP SKIP SKIP100 SKIP300 AAQT ACTNUM ADD ADDREG ANQP ANQR ANQT AQUANCON AQUFET AQUFETP AQUFLUX AQUNUM AQUTAB BGKR BGSAT "
    "BOKR BOSAT BOX BPORV BPR BPRESSUR BRS BRV BSGAS BSOIL BSWAT BWKR BWSAT CECON CO2STOR CO2STORE "
    "COMPDAT COORD COPY COPYREG CSKIN DATES DENSITY DIMENS DISGAS DISGASW DX DXV DY DYV DZ DZV EDIT EHYSTR "
    "ENDBOX EQLNUM EQUALREG EQUALS FAULTS FGIP FGIPG FGIPL FGIR FGIT FBHPDEF FGOR FGPR FGPT FIELD FIPNUM FLPR FOIP "
    "FOIPG FOIPL FOIR FOIT FOPR FOPT FPORV FPR FPRH FPRP FWCT FWIP FWIPG FWIPL FWIR FWIT FWPR "
    "FWPT GAS GASWAT GDORIENT GRAVITY GRID GRIDUNIT GRUPTREE IKRG IKRGR IKRO IKRORG IKRORW IKRW "
    "IKRWR IMBNUM IPCG IPCW ISGCR ISGL ISGLPC ISGU ISOGCR ISOWCR ISWCR ISWL ISWLPC ISWU JFUNC KRG "
    "KRGR KRO KRORG KRORW KRW KRWR LAB MAPAXES MAPUNITS MAXVALUE METRIC MINPORV MINPV MINPVV MINVALUE MULTFLT "
    "MULTIPLY MULTNUM MULTIREG MULTPV MULTREGT MULTX MULTX- MULTY MULTY- MULTZ MULTZ- NEWTON NOSIM NTG OIL "
    "OPERATE OPERATER OPERNUM PBVD PCG PCW PDVD PERMX PERMY PERMZ PINCHOUT PORO PORV PRESSURE PROPS PVCDO PVCO "
    "PVDG PVDO PVTG PVTGW PVTNUM PVTO PVTW REGIONS RGFR RGFT RGFTG RGFTL RGIP RGIPG RGIPL ROCK ROCKNUM ROCKTAB "
    "ROFR ROFT ROFTG ROFTL ROIP "
    "ROIPG ROIPL RPORV RPR RPRH RPRP RS RSVD RSW RTEMP RTEMPVD RUNSPEC RV RVVD RVW RVWVD RWIP "
    "RWFR RWFT RWIPG RWIPL SALINITY SATNUM SCALECRS SCHEDULE SGAS SGCR SGFN SGL SGLPC SGOF SGOFLET SGU SGWFN SLGOF SOF2 "
    "SOF3 SOGCR SOIL SOLUTION SOWCR START STCOND SUMMARY SWAT SWATINIT SWCON SWCR SWCRIT SWFN SWL "
    "SWLPC SWOF SWOFLET SWU TEMPVD TIMESTEP TITLE TOPS TRANX TRANY TRANZ TSTEP VAPOIL VAPWAT VFPINJ VFPPROD WATER WBHP "
    "WCONINJH WCONPROD WDFAC WELOPEN WELPI WELTARG WGIR WGIT WGOR WGPR WGPT WLIFT WLIST WLPR WOIR WOIT WOPR "
    "WOPT WPIMULT WTHP WTMULT WWCT WWIR WWIT WWPR WWPT ZCORN"
)
"""The keywords that are read and acted on in full, separated by spaces."""

SUPPORTED_NOTES: Mapping[str, str] = {
    "EDITNNC": "The multiplier of the diffusivity is outside the model and is not used.",
    "EDITNNCR": "The diffusivity is outside the model and is not used. The region multiplier applies once to the replaced value, where the reference applies it twice.",
    "FLUXNUM": "It is the region array of `MULTREGT` records that name `F`. The flow between regions (`ROFR`, `RGFT`, ...) is reported between `FIPNUM` regions, not `FLUXNUM` regions.",
    "AQUCT": "The initial salt concentration is outside the model and is not used.",
    "EQUIL": "The compositional items and the option for initializing the gas phase are outside the model and are not used.",
    "STONE": "Selects Stone's second model, as `STONE2` does. A `mixing_rule` passed to `load_case` overrides it.",
    "STONE1": "Selects Stone's first model, with the exponent `STONE1EX` gives. A `mixing_rule` passed to `load_case` overrides it.",
    "STONE1EX": "The exponent applies with `STONE1`, and is ignored by another model. It is refused for a deck with hysteresis.",
    "STONE2": "Selects Stone's second model. A `mixing_rule` passed to `load_case` overrides it.",
    "WCONINJE": "The steam ratios are outside the model and are not used.",
}
"""The keywords that are used in full, though they hold items that belong to models this one does not have."""

PARTIAL_NOTES: Mapping[str, str] = {
    "ADDZCORN": "The depths are added to the box's corners, with the continuity flags at its sides. The top and bottom flag is not used.",
    "AQUCON": "The vertical equilibrium fractions are not used.",
    "COMPSEGS": "A range of cells is refused, and the penetration direction and thermal contact length are not used.",
    "DRSDT": "Only the record in effect at the start of the run is used, and a later one is warned about when the case is loaded.",
    "DRVDT": "Only the record in effect at the start of the run is used, and a later one is warned about when the case is loaded.",
    "ENDSCALE": "End point scaling is used. The combination mode is not, and directional scaling (`DIRECT`) is refused when the case is loaded.",
    "EQLOPTS": "`QUIESC` and `THPRES` are used. `IRREVERS` makes threshold pressures act in one direction, which is not done, and `MOBILE` has no effect.",
    "GCONINJE": "Reinjection and voidage replacement targets and the response to the parent group are not used.",
    "GCONPROD": "The exceed actions, subordinate application and reservoir fluid, calorific and linear combined targets are not used.",
    "GECON": "The maximum number of open wells is not used.",
    "NNC": "The cells and transmissibility are used. The saturation and pressure table numbers, diffusivity, vertical equilibrium faces and velocity dependent flow items are not.",
    "NONNC": "Connections across faults are still created from the grid.",
    "PINCH": "Only the thickness threshold is used. The gap mode, the largest empty gap, the pinch-out option and the `MULTZ` option are not.",
    "ROCKCOMP": "Tabulated rock compaction is read as reversible. The other compaction options are not used.",
    "ROCKOPTS": "The region array that selects the rock tables is used. The stress, storage and equilibration options are not.",
    "SATOPTS": "`HYSTER` is used. `DIRECT`, `IRREVERS` and `SURFTENS` are read but change nothing.",
    "SPECGRID": "The number of cells is used. The number of reservoirs and the radial grid flag are not.",
    "TUNING": "The time step sizes and growth, the cut after a failed step, the material balance tolerance, the Newton and linear iteration limits, the convergence targets and the pressure and saturation change limits are used, from the date of each TUNING. The remaining items are not.",
    "WCONHIST": "The wet gas and natural gas liquid rates are not used.",
    "SOURCE": "The enthalpy and temperature of the source are not used. The rate is the mass rate of the surface component, and a rate stays until it is stated again.",
    "WDFACCOR": "The coefficient of the correlation is taken from the permeability and porosity of each connection's cell and the thickness of the cell (that of the connection, its permeability thickness over the permeability of the cell, where the deck gave one), and it is added to the well's own `WDFAC` coefficient.",
    "WECON": "The secondary limits, follow-on wells, limited quantity and the gas-liquid, liquid rate, temperature and reservoir fluid rate limits are not used.",
    "WECONINJ": "The limit is the minimum rate of injection, and only that: the potential (`POTN`) is not used, and the well is shut when the rate falls below it.",
    "WELDRAW": "The limit is applied to a producer's rate, as the drawdown averaged over its connections; a limit taken as the largest drawdown of the connections (`GRID_BLOCKS` MAX) is not supported, and one that also bounds the well's potential (`USE_LIMIT` YES) changes nothing, since no potential is computed.",
    "WELSEGS": "The segment tree is used, but the pressure drop model, flow model, diameters, roughness, areas and volumes have no effect.",
    "WELSPECS": "The auto-shut behaviour, density calculation and well model are not used.",
    "WINJMULT": "The pressure of a whole well (`WREV`) is taken as the mean of its connections' pressures.",
    "WGRUPCON": "The group control availability, guide rate phase and scaling factor are not used.",
}
"""The keywords that are used in part, and what is not used."""

HARMLESS_GROUPS: tuple[tuple[str, str], ...] = (
    (
        "It selects output files or their format, which does not change the results.",
        "ALLNNC DATUM DEBUG ECHO FILLEPS FIPABC FIPABCDE FIPRE2 FIPZON FMTIN FMTOUT GRIDFILE INIT "
        "MESSAGES MLINEARS MSGFILE MULTOUT NOECHO NOINSPEC NORSSPEC PERFORMA RPTGRID RPTGRIDL "
        "RPTONLY RPTONLYO RPTPROPS RPTRST RPTSCHED RPTSOL RUNSUM SAVE UNIFIN UNIFOUT WRFTPLT",
    ),
    (
        "It only sets how much space the deck's tables and lists take, which does not change the results.",
        "ACTDIMS AQUDIMS DTABDIMS EQLDIMS FAULTDIM GRIDOPTS PIMTDIMS REGDIMS SMRYDIMS TABDIMS "
        "UDADIMS UDQDIMS UDTDIMS VFPIDIMS VFPPDIMS WELLDIMS WSEGDIMS",
    ),
    (
        "It tunes numerical methods, so the run's own settings apply.",
        "AIM CPR EXTRAPMS FULLIMP NEXTSTEP NSTACK NUPCOL PARALLEL TUNINGDP WSEGITER ZIPPY2",
    ),
    ("It selects the transmissibility calculation that is used anyway.", "NEWTRAN"),
    ("It sets pressure averaging for well block pressures, which are not reported.", "WPAVE"),
    ("It names directories for includes, which fail on their own if they are not found.", "PATHS"),
    ("It marks the end of the deck.", "END"),
    (
        "It sets the injection temperature, which does not matter as the run is isothermal.",
        "WTEMP",
    ),
    ("It only orders the connections of a well for reporting.", "COMPLUMP COMPORD"),
    (
        "It is an option or array that a report lists on a line of its own, and only chooses what is written.",
        "AMF BLACKOIL DEN DENG DENO DENW FILEUNIT FIPAQU FIPAREAS FIPLAYER PSAT VELOCITY VGAS "
        "VISC VMF VOIL VWAT XMF YMF",
    ),
)
"""The keywords that cannot change the results, with why."""

CRITICAL_GROUPS: tuple[tuple[str, str], ...] = (
    (
        "Threshold pressures that depend on the depth of a fault are not applied, so flow across the fault starts at any pressure difference.",
        "THPRESFT",
    ),
    (
        "The older transmissibility calculation is not available, and it differs on a corner-point grid (`COORD` and `ZCORN`).",
        "OLDTRAN",
    ),
    ("Radial grids are not supported.", "DR DRV DTHETA DTHETAV INRAD OUTRAD PERMR RADIAL SPIDER"),
    (
        "Local grid refinement is not supported.",
        "AMALGAM CARFIN COMPDATL ENDFIN LGR REFINE WELSPECL",
    ),
    ("Dual porosity is not supported.", "DUALPERM DUALPORO DZMTRX SIGMA"),
    ("Boundary conditions are not supported.", "BCCON BCPROP"),
    (
        "Geomechanics is not supported.",
        "BCMECH BIOTCOEF LAME MECH MECHSOLV PRATIO SMODULUS YMODULE",
    ),
    (
        "Compaction by a two-dimensional or hysteretic table is not supported.",
        "OVERBURD PERMFACT ROCK2D ROCK2DTR ROCKTABH ROCKWNOD",
    ),
    (
        "Thermal modelling is not supported.",
        "ENTHALPY GASDENT GASJT GASVISCT HEATCR HEATCRT OILDENT OILVISCT PERMTHT SPECHA SPECHB "
        "SPECHEAT SPECHG SPECHH SPECROCK TEMP TEMPI THCONR THERMAL THERMEXR WATVISCT",
    ),
    (
        "Polymer flooding is not supported.",
        "PLMIXNUM PLMIXPAR PLYADS PLYMAX PLYMWINJ PLYROCK PLYSHLOG PLYVISC PLYVMH POLYMER POLYMW "
        "SKPRPOLY SKPRWAT WPMITAB WPOLYMER WSKPTAB",
    ),
    (
        "Solvent and miscible flow are not supported.",
        "MISC MISCIBLE PMISC PVDS PVTSOL SDENSITY SOLVENT SSFN SSOL TLMIXPAR TOLCRIT WSOLVENT",
    ),
    ("Foam is not supported.", "FOAM FOAMADS FOAMMOB FOAMOPTS FOAMROCK WFOAM"),
    (
        "Brine and salt precipitation are not supported.",
        "BRINE PRECSALT PVTWSALT RWGSALT SALT SALTP SALTPVD SALTSOL SALTVD WSALT",
    ),
    (
        "Microbial processes are not supported.",
        "BIOFILM BIOFPARA DIFFMICP MICP SBIOF SCALC SMICR SOXYG SUREA WMICP",
    ),
    (
        "Compositional modelling is not supported.",
        "ACF BIC C1 C10 C15 C20 C3 C6 CNAMES CO2 COMPS COMPVD DECANE EOS FACTLI METHANE MW NCOMPS "
        "OMEGAA OMEGAB PCRIT PREFT SSHIFT TBOIL TCRIT VCRIT ZCRIT ZCRITVIS ZMF ZMFVD",
    ),
    (
        "Tracers are not modelled.",
        "BCTRACER TBLKFGT TBLKFIW1 TBLKFIW2 TBLKFOT TBLKFTR1 TBLKFTR2 TBLKFX11 TBLKFX12 TBLKSGT "
        "TBLKSX11 TBLKSX12 TRACER TRACERS TRACITVD TRDIFGT TRDIFIW1 TVDPF2FB TVDPF4FB TVDPFDFB "
        "TVDPFGT1 TVDPFGT2 TVDPFHTO TVDPFS36 TVDPFSEA TVDPFTFB TVDPFWT1 TVDPFWT2 TVDPSGT1 "
        "TVDPSGT2 WTRACER",
    ),
    (
        "Diffusion and dispersion are not modelled.",
        "DIFFAGAS DIFFAWAT DIFFC DIFFCGAS DIFFCOIL DIFFUSE DISPERC",
    ),
    ("Tracking the oil's API gravity is not supported.", "API APIGROUP APIVD"),
    (
        "Hydrogen and carbon dioxide solubility models are not supported.",
        "CO2SOL H2SOL H2STORE TPSA",
    ),
    ("Gravity drainage is not supported.", "GRAVDR"),
    (
        "Directional saturation regions are not supported.",
        "IMBNUMX IMBNUMY IMBNUMZ KRNUMX KRNUMY KRNUMZ",
    ),
    ("Its limits on dissolution and vaporization are not applied.", "DRSDTCON DRSDTR VAPPARS"),
    ("Closed wells are never tested for reopening.", "WTEST"),
    (
        "A limit or multiplier on a well's connections or injection is not applied.",
        "WINJCLN WINJDAM WINJFCNC WVFPDP WVFPEXP",
    ),
    ("The injected gas stream is not applied.", "WELLSTRE WINJGAS"),
    ("Well cycling is not applied.", "WCYCLE"),
    (
        "Guide rates, efficiency factors and gas sales are not applied.",
        "GCONSALE GCONSUMP GEFAC GUIDERAT WEFAC",
    ),
    ("Group pressure maintenance is not applied.", "GPMAINT"),
    (
        "Production networks are not supported.",
        "BRANPROP GNETINJE GRUPNET NETBALAN NETWORK NODEPROP",
    ),
    ("Master and slave reservoirs are not supported.", "GRUPMAST GRUPSLAV SLAVES"),
    ("Gas lift optimization is not applied.", "GLIFTLIM GLIFTOPT LIFTOPT WLIFTOPT"),
    (
        "User defined quantities are not evaluated, so what depends on them is not applied.",
        "ASSIGN DEFINE UDQ UDQPARAM UDT UNITS UPDATE",
    ),
    ("Conditional actions are not applied.", "ACTIONG ACTIONW ACTIONX ENDACTIO PYACTION"),
    (
        "Segment devices (inflow control and valves) are not applied.",
        "WSEGAICD WSEGHEAT WSEGSICD WSEGVALV",
    ),
    ("Well trajectories are not applied.", "COMPTRAJ WELTRAJ"),
    ("Satellite production and injection are not applied.", "GSATINJE GSATPROD GSATPTAB"),
    (
        "The state is not read from a restart file, so a deck that restarts is refused when its initial state is made, unless the case gives its own.",
        "RESTART SKIPREST",
    ),
    ("Hysteresis of water alternating gas injection is not supported.", "WAGHYSTR"),
)
"""The keywords that no loader acts on and that change the results, with what is lost."""


def make_rules(
    note: str, names: str, support: KeywordSupport = KeywordSupport.PARTIAL
) -> dict[str, ItemRule]:
    """Gives every item in `names` (separated by spaces) the same rule."""
    return {name: ItemRule(note=note, support=support) for name in names.split()}


USED_TUNING_ITEMS: frozenset[str] = frozenset({
    "initial_time_step",
    "maximum_time_step",
    "minimum_time_step",
    "maximum_time_step_increase_factor",
    "convergence_failure_cut_factor",
    "maximum_increase_factor_after_convergence_failure",
    "maximum_well_solution_iterations",
    "maximum_well_pressure_iterations",
    "maximum_material_balance_error",
    "maximum_newton_iterations",
    "minimum_newton_iterations",
    "maximum_linear_iterations",
    "target_nonlinear_convergence_error",
    "target_material_balance_error",
    "maximum_nonlinear_convergence_error",
    "maximum_pressure_change_per_time_step",
    "maximum_saturation_change_per_time_step",
})
"""The `TUNING` items the timer, the Newton options, the step limits and the well solve read, at the
start and at the date of each later `TUNING`."""

ITEM_RULES: Mapping[str, Mapping[str, ItemRule]] = types.MappingProxyType({
    "ADDZCORN": make_rules(
        "The flag is not used, so the shift covers every corner of the layers in the box.",
        "top_bottom_flag",
    ),
    "AQUCON": make_rules(
        "The aquifer's connection is not treated as vertical equilibrium, so its flow differs.",
        "vertical_equilibrium_fraction vertical_equilibrium_pressure_fraction",
    ),
    "COMPSEGS": make_rules(
        "It only matters for heat exchange, which is not modelled.",
        "penetration_direction thermal_contact_length",
        KeywordSupport.HARMLESS,
    ),
    "DRSDT": {
        "schedule_time": ItemRule(
            note="A later record is not applied at its time, only the one at the start is used."
        )
    },
    "DRVDT": {
        "schedule_time": ItemRule(
            note="A later record is not applied at its time, only the one at the start is used."
        )
    },
    "ENDSCALE": {
        "directional": ItemRule(
            note="Directional end point scaling needs the relative permeability of each face "
            "direction, so the case refuses it when it is loaded.",
            support=KeywordSupport.CRITICAL,
            values=frozenset({"DIRECT"}),
        ),
        "combination_mode": ItemRule(note="The way scaled end points combine is not chosen."),
    },
    "EQLOPTS": {
        "IRREVERS": ItemRule(
            note="Threshold pressures apply to flow in both directions, so the one-way "
            "threshold is not made.",
            support=KeywordSupport.CRITICAL,
            requires="THPRES",
        ),
        "MOBILE": ItemRule(note="The mobile fluid end point correction is not made."),
    },
    "SOURCE": make_rules(
        "The heat of the source is outside the model and is not used.",
        "enthalpy temperature",
        KeywordSupport.HARMLESS,
    ),
    "WECONINJ": {
        "limited_quantity": ItemRule(
            note="The limit is always on the rate of injection, so the potential is not used.",
            values=frozenset({"POTN"}),
        )
    },
    "WELDRAW": {
        "use_limit": ItemRule(
            note="The item bounds the well's potential, which is not computed, so it changes "
            "nothing.",
            support=KeywordSupport.HARMLESS,
        ),
        "grid_blocks": ItemRule(
            note="The drawdown is averaged over the connections, so the largest is not used.",
            values=frozenset({"MAX"}),
        ),
    },
    "GCONINJE": make_rules(
        "Reinjection and voidage replacement targets and the response to the parent group are not applied.",
        "reinjection_fraction voidage_replacement_fraction respond_to_parent reinjection_group "
        "voidage_replacement_group",
    ),
    "GCONPROD": make_rules(
        "The exceed action, the subordinate application and the extra targets are not applied.",
        "exceed_action apply_to_subordinates water_exceed_action gas_exceed_action "
        "liquid_exceed_action reservoir_fluid_target reservoir_volume_balance_fraction "
        "calorific_target linear_combined_target linear_combined_exceed_action",
    ),
    "GECON": make_rules("The limit on open wells is not applied.", "max_open_wells"),
    "NNC": {
        **make_rules(
            "The table numbers of the connection are not used, so it takes the saturation and "
            "pressure tables of its cells.",
            "first_cell_saturation_table second_cell_saturation_table "
            "first_cell_pressure_table second_cell_pressure_table",
        ),
        **make_rules(
            "The connection is not made a vertical equilibrium face.",
            "first_cell_vertical_equilibrium_face second_cell_vertical_equilibrium_face",
        ),
        **make_rules(
            "The velocity dependent flow is not applied to the connection.",
            "velocity_dependent_flow_area velocity_dependent_flow_permeability",
        ),
        **make_rules(
            "It only matters for diffusion, which is not modelled.",
            "diffusivity simulator_dependent_item",
            KeywordSupport.HARMLESS,
        ),
    },
    "PINCH": make_rules(
        "The pinch-out option is not used, so the cells it would connect or join are not.",
        "gap_mode max_empty_gap pinchout_option multz_option",
    ),
    "ROCKOPTS": make_rules(
        "The option is not used, so the rock tables are chosen as without it.",
        "stress_option store_option equilibration_option",
    ),
    "SATOPTS": {
        "DIRECT": ItemRule(
            note="Directional relative permeability is not applied.",
            support=KeywordSupport.CRITICAL,
        ),
        "SURFTENS": ItemRule(
            note="Dependence on surface tension is not applied.", support=KeywordSupport.CRITICAL
        ),
        "IRREVERS": ItemRule(note="It only matters with directional relative permeability."),
    },
    "SPECGRID": make_rules(
        "The grid is read as one reservoir with Cartesian axes.", "numres gflag"
    ),
    "TUNING": {
        **{
            item.name: ItemRule(note="The solver does not use this limit or target.")
            for _, group in TUNING.records
            for item in group
            if item.name not in USED_TUNING_ITEMS
        },
        "maximum_linear_convergence_error": ItemRule(
            note="It bounds another measure of the linear error than the solver's relative "
            "residual, so the linear tolerance is left as it is."
        ),
        "maximum_well_flow_convergence_error": ItemRule(
            note="It bounds another measure of the well error than the well convergence "
            "tolerance, so the tolerance is left as it is."
        ),
    },
    "WCONHIST": make_rules(
        "The wet gas and natural gas liquid rates are not used.",
        "wet_gas_rate natural_gas_liquid_rate",
    ),
    "WECON": make_rules(
        "The limit or action is not applied, so the well keeps producing past it.",
        "follow_on_well limited_quantity second_max_water_cut second_water_cut_workover_action "
        "max_gas_liquid_ratio min_liquid_production_rate max_temperature min_reservoir_fluid_rate",
    ),
    "WELSPECS": {
        **make_rules(
            "The item is not used, so the well takes its standard behaviour.",
            "density_calculation_method well_model",
        ),
        **make_rules(
            "It belongs to a model this one does not have.",
            "frontsim_item_1 frontsim_item_2 polymer_table_number",
            KeywordSupport.HARMLESS,
        ),
    },
    "WGRUPCON": make_rules(
        "The group control setting of the well is not applied.",
        "available_for_group_control guide_rate_phase scaling_factor",
    ),
})
"""For each partly supported keyword that has named items, the items that are not used."""

OLDTRAN_ON_BLOCKS = KeywordStatus(
    support=KeywordSupport.HARMLESS,
    note="The grid is made of rectangular blocks (no `COORD` and `ZCORN`), where both transmissibility calculations agree.",
)
"""What `OLDTRAN` is on a grid without corner points."""

SECTION_OVERRIDES: Mapping[tuple[str, str], KeywordStatus] = types.MappingProxyType({
    (name, "SCHEDULE"): KeywordStatus(
        support=KeywordSupport.CRITICAL,
        note="In the schedule it is applied from the start of the run, not at its date, so "
        "the multipliers are wrong until then.",
        alternative="Put it in the `GRID` or `EDIT` section.",
    )
    for name in "MULTX MULTX- MULTY MULTY- MULTZ MULTZ- MULTFLT".split()
})
"""The status of a keyword in a section where it means something else than in its own."""

KEYWORD_SUPPORT: Mapping[str, KeywordStatus] = build_table((
    (KeywordSupport.SUPPORTED, "", SUPPORTED_KEYWORDS.split()),
    *((KeywordSupport.SUPPORTED, note, (name,)) for name, note in SUPPORTED_NOTES.items()),
    *((KeywordSupport.PARTIAL, note, (name,)) for name, note in PARTIAL_NOTES.items()),
    *((KeywordSupport.HARMLESS, note, names.split()) for note, names in HARMLESS_GROUPS),
    *((KeywordSupport.CRITICAL, note, names.split()) for note, names in CRITICAL_GROUPS),
))
"""The status of every keyword the loaders know of, by upper-case name."""

SUMMARY_VECTOR_NOTE = (
    "It asks for a summary vector that is not recorded, which does not change the results."
)
"""Why a keyword of the `SUMMARY` section that is not in the table is harmless."""


def items_of(deck_file: DeckFile, name: str) -> list[tuple[dict[str, typing.Any], Integer]]:
    """
    Reads the records of a keyword as flat dictionaries of item to value.

    :param deck_file: The deck to read.
    :param name: The upper-case keyword name.
    :returns: Each record with the line it starts on (`0` if the index has fewer lines than
        records). A keyword with groups of items has them merged, and an option list gives each
        option as an item named by itself.
    """
    parsed = deck_file.get_shared(name)
    if parsed is None:
        return []
    lines = deck_file.lines_of(name)
    records = [parsed] if isinstance(parsed, dict) else list(parsed)
    entries: list[tuple[dict[str, typing.Any], Integer]] = []
    for position, record in enumerate(records):
        if isinstance(record, dict):
            flat: dict[str, typing.Any] = {}
            for item, value in record.items():
                if isinstance(value, dict):
                    flat.update(value)
                else:
                    flat[item] = value
        else:
            flat = {str(record).upper(): str(record).upper()}
        line = lines[position] if len(lines) == len(records) else (lines[0] if lines else 0)
        entries.append((flat, line))
    return entries


def differs(value: typing.Any, default: typing.Any) -> Boolean:
    """Returns whether a value the deck gave is other than the item's default."""
    if value is None:
        return False
    try:
        return bool(value != default)
    except ValueError:
        return True


def format_value(value: typing.Any) -> str:
    """Writes an item's value the way a deck would."""
    if isinstance(value, float) or hasattr(value, "dtype"):
        return f"{float(value):g}"
    return str(value)


def find_unused_items(
    deck_file: DeckFile,
    name: str,
    *,
    section: str,
    line: Integer,
    file: str,
    present: Collection[str],
) -> list[KeywordFinding]:
    """
    Finds the items of a partly supported keyword that the deck sets and that are not used.

    :param deck_file: The deck to read.
    :param name: The upper-case keyword name.
    :param section: The section the keyword is first in.
    :param line: The line of its first record.
    :param file: The deck file, or empty.
    :param present: The keywords the deck holds, for the rules that need another keyword.
    :returns: One finding for each item and value, at the line of the first record that sets it.
    """
    rules = ITEM_RULES[name]
    defaults = {**deck_file.field_defaults(name), "schedule_time": 0.0}
    found: dict[tuple[str, str], KeywordFinding] = {}
    try:
        entries = items_of(deck_file, name)
    except ValidationError as error:
        return [
            KeywordFinding(
                keyword=name,
                support=KeywordSupport.PARTIAL,
                section=section,
                line=line,
                file=file,
                item="",
                value="",
                note=f"Its items could not be checked: {error}",
                alternative="",
            )
        ]
    for entry, entry_line in entries:
        for item, rule in rules.items():
            value = entry.get(item)
            if value is None or (rule.requires and rule.requires not in present):
                continue
            if rule.values is None:
                hit = differs(value, defaults.get(item))
            else:
                hit = str(value).upper() in rule.values
            written = format_value(value)
            if hit and (item, written) not in found:
                found[item, written] = KeywordFinding(
                    keyword=name,
                    support=rule.support,
                    section=section,
                    line=entry_line or line,
                    file=file,
                    item=item,
                    value="" if item == written else written,
                    note=rule.note,
                    alternative="",
                )
    return list(found.values())


def check_keyword_support(
    deck_file: DeckFile,
    *,
    strictness: KeywordStrictness = "high",
    stacklevel: int = 2,
) -> KeywordSupportReport:
    """
    Checks which of a deck's keywords the loaders support, before anything is loaded.

    One pass over the deck's index gives each distinct keyword with its section and line, and
    each is one lookup in the table. Only the records of partly supported keywords that are in the
    deck are read, to see which of their items the deck sets.

    :param deck_file: The deck to check.
    :param strictness: `"high"` raises `UnsupportedKeywordError`, naming every critical finding at
        once, if the deck holds any. `"low"` gives one warning for them instead and goes on.
        Partial and unknown findings are one warning each, and harmless ones one debug log, in
        both.
    :param stacklevel: The stack level the warnings point at, as for `warnings.warn`.
    :returns: The report, in the order the keywords appear in the deck.
    :raises ValidationError: If `strictness` is not `"high"` or `"low"`.
    :raises UnsupportedKeywordError: If `strictness` is `"high"` and the deck holds a critical
        finding.
    """
    if strictness not in ("high", "low"):
        raise ValidationError(f"`strictness` must be 'high' or 'low', not {strictness!r}.")

    file = str(deck_file.path) if deck_file.path is not None else ""
    critical: list[KeywordFinding] = []
    partial: list[KeywordFinding] = []
    harmless: list[KeywordFinding] = []
    unknown: list[KeywordFinding] = []
    by_support = {
        KeywordSupport.CRITICAL: critical,
        KeywordSupport.PARTIAL: partial,
        KeywordSupport.HARMLESS: harmless,
    }

    occurrences = deck_file.first_occurrences()
    corner_point = "COORD" in occurrences and "ZCORN" in occurrences
    for name, (section, line) in occurrences.items():
        status = SECTION_OVERRIDES.get((name, section)) or KEYWORD_SUPPORT.get(name)
        if name == "OLDTRAN" and not corner_point:
            status = OLDTRAN_ON_BLOCKS

        if status is None:
            if section == "SUMMARY":
                status = KeywordStatus(support=KeywordSupport.HARMLESS, note=SUMMARY_VECTOR_NOTE)
            else:
                unknown.append(
                    KeywordFinding(
                        keyword=name,
                        support=KeywordSupport.UNKNOWN,
                        section=section,
                        line=line,
                        file=file,
                        item="",
                        value="",
                        note="",
                        alternative="",
                    )
                )
                continue

        if status.support is KeywordSupport.SUPPORTED:
            continue
        if status.support is KeywordSupport.PARTIAL and name in ITEM_RULES:
            for finding in find_unused_items(
                deck_file, name, section=section, line=line, file=file, present=occurrences
            ):
                by_support[finding.support].append(finding)
            continue

        by_support[status.support].append(
            KeywordFinding(
                keyword=name,
                support=status.support,
                section=section,
                line=line,
                file=file,
                item="",
                value="",
                note=status.note,
                alternative=status.alternative,
            )
        )

    report = KeywordSupportReport(
        critical=tuple(critical),
        partial=tuple(partial),
        harmless=tuple(harmless),
        unknown=tuple(unknown),
    )

    if report.harmless:
        logger.debug(
            "The deck holds %d keywords or items that do not change the results: %s.",
            len(report.harmless),
            ", ".join(finding.keyword for finding in report.harmless),
        )

    if report.critical:
        problem = (
            f"The deck holds {len(report.critical)} keyword findings that are not supported and "
            "would change the results if they were:\n"
            + "\n".join(f"  {finding.describe()}" for finding in report.critical)
        )
        if strictness == "high":
            raise UnsupportedKeywordError(
                problem + "\nRemove them, or load with `strictness='low'` to go on without them "
                "and accept results that differ from what the deck asks for."
            )
        warnings.warn(
            problem
            + "\nThe run goes on without them, so its results differ from what the deck asks for.",
            KeywordSupportWarning,
            stacklevel=stacklevel,
        )

    if report.partial:
        warnings.warn(
            f"The deck sets {len(report.partial)} items that are not used:\n"
            + "\n".join(f"  {finding.describe()}" for finding in report.partial),
            KeywordSupportWarning,
            stacklevel=stacklevel,
        )

    if report.unknown:
        warnings.warn(
            f"The deck holds {len(report.unknown)} keywords that are not known and are ignored, "
            "so whether that changes the results is not known:\n"
            + "\n".join(f"  {finding.describe()}" for finding in report.unknown)
            + "\nA name that is not a keyword, such as a well name on a line of its own, can be "
            "listed here.",
            KeywordSupportWarning,
            stacklevel=stacklevel,
        )
    return report


def describe_keyword_support(*, table: Boolean = False) -> str:
    """
    Describes the status of every keyword in the table.

    :param table: Whether to draw a table (`bores.utils.render_table`) instead of plain lines.
    :returns: The keywords grouped by status, critical first, each with what is and is not used.
    """
    order = (
        KeywordSupport.CRITICAL,
        KeywordSupport.PARTIAL,
        KeywordSupport.HARMLESS,
        KeywordSupport.SUPPORTED,
    )
    rows = [
        (name, status.support.value, (status.note + " " + status.alternative).strip())
        for support in order
        for name, status in sorted(KEYWORD_SUPPORT.items())
        if status.support == support
    ]
    if table:
        return render_table(
            title="Keyword support",
            columns=("Keyword", "Support", "What is and is not used"),
            rows=rows,
        )
    return "\n".join(f"{name:<10}{support:<10}{note}".rstrip() for name, support, note in rows)
