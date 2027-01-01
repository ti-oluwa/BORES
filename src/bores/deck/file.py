"""Entry point for parsing Eclipse / GRDECL decks."""

import copy
import logging
import os
import typing
from collections.abc import Collection
from pathlib import Path

import numpy as np
from typing_extensions import Self, TypeVar

from bores.datastructures import GridDimensions
from bores.deck.core import MAXIMUM_GRID_CELLS, Deck, DeckParseError, report, resolve_source
from bores.deck.keywords.base import ArrayKeyword, Keyword, TimeUnit, get_schedule_clock
from bores.deck.keywords.grid import (
    ACTNUM,
    ADDZCORN,
    AQUCON,
    AQUNUM,
    COORD,
    DIMENS,
    DX,
    DXV,
    DY,
    DYV,
    DZ,
    DZV,
    EDITNNC,
    EDITNNCR,
    FAULTS,
    GDORIENT,
    GRIDFILE,
    GRIDUNIT,
    INIT,
    JFUNC,
    MAPAXES,
    MAPUNITS,
    MINPORV,
    MINPV,
    MINPVV,
    MULTFLT,
    MULTPV,
    MULTREGT,
    MULTX,
    MULTX_MINUS,
    MULTY,
    MULTY_MINUS,
    MULTZ,
    MULTZ_MINUS,
    NEWTRAN,
    NNC,
    NTG,
    OLDTRAN,
    PERMX,
    PERMY,
    PERMZ,
    PINCH,
    PINCHOUT,
    PORO,
    PORV,
    SPECGRID,
    TOPS,
    TRANX,
    TRANY,
    TRANZ,
    ZCORN,
)
from bores.deck.keywords.props import (
    AQUTAB,
    DENSITY,
    EHYSTR,
    GRAVITY,
    IKRG,
    IKRGR,
    IKRO,
    IKRORG,
    IKRORW,
    IKRW,
    IKRWR,
    IPCG,
    IPCW,
    ISGCR,
    ISGL,
    ISGLPC,
    ISGU,
    ISOGCR,
    ISOWCR,
    ISWCR,
    ISWL,
    ISWLPC,
    ISWU,
    KRG,
    KRGR,
    KRO,
    KRORG,
    KRORW,
    KRW,
    KRWR,
    PCG,
    PCW,
    PVCDO,
    PVCO,
    PVDG,
    PVDO,
    PVTG,
    PVTGW,
    PVTO,
    PVTW,
    ROCK,
    ROCKOPTS,
    ROCKTAB,
    SALINITY,
    SCALECRS,
    SGCR,
    SGFN,
    SGL,
    SGLPC,
    SGOF,
    SGOFLET,
    SGU,
    SGWFN,
    SLGOF,
    SOF2,
    SOF3,
    SOGCR,
    SOWCR,
    STCOND,
    STONE1EX,
    SWATINIT,
    SWCON,
    SWCR,
    SWCRIT,
    SWFN,
    SWL,
    SWLPC,
    SWOF,
    SWOFLET,
    SWU,
    TRACER,
)
from bores.deck.keywords.regions import (
    EQLNUM,
    FIPNUM,
    FLUXNUM,
    IMBNUM,
    MULTNUM,
    OPERNUM,
    PVTNUM,
    ROCKNUM,
    SATNUM,
)
from bores.deck.keywords.runspec import (
    CO2STOR,
    CO2STORE,
    DISGAS,
    DISGASW,
    ENDSCALE,
    EQLDIMS,
    EQLOPTS,
    FAULTDIM,
    FIELD,
    FMTIN,
    FMTOUT,
    GAS,
    GASWAT,
    LAB,
    MESSAGES,
    METRIC,
    MULTOUT,
    NOECHO,
    NOSIM,
    NSTACK,
    OIL,
    PIMTDIMS,
    REGDIMS,
    SATOPTS,
    START,
    TABDIMS,
    TITLE,
    UNIFIN,
    UNIFOUT,
    VAPOIL,
    VAPWAT,
    VFPIDIMS,
    VFPPDIMS,
    WATER,
    WELLDIMS,
)
from bores.deck.keywords.schedule import (
    CECON,
    COMPDAT,
    COMPSEGS,
    CSKIN,
    DATES,
    DRSDT,
    DRVDT,
    FBHPDEF,
    GCONINJE,
    GCONPROD,
    GECON,
    GRUPTREE,
    SOURCE,
    TSTEP,
    TUNING,
    VFPINJ,
    VFPPROD,
    WCONHIST,
    WCONINJE,
    WCONINJH,
    WCONPROD,
    WDFAC,
    WDFACCOR,
    WECON,
    WECONINJ,
    WELDRAW,
    WELOPEN,
    WELPI,
    WELSEGS,
    WELSPECS,
    WELTARG,
    WGRUPCON,
    WINJMULT,
    WLIFT,
    WLIST,
    WPAVE,
    WPIMULT,
    WRFT,
    WRFTPLT,
    WTEST,
    WTMULT,
    ZIPPY2,
)
from bores.deck.keywords.sections import (
    EDIT,
    GRID,
    PROPS,
    REGIONS,
    RUNSPEC,
    SCHEDULE,
    SOLUTION,
    SUMMARY,
)
from bores.deck.keywords.solution import (
    AQUANCON,
    AQUCT,
    AQUFET,
    AQUFETP,
    AQUFLUX,
    EQUIL,
    PBVD,
    PDVD,
    PRESSURE,
    RESTART,
    RS,
    RSVD,
    RSW,
    RTEMP,
    RTEMPVD,
    RV,
    RVVD,
    RVW,
    RVWVD,
    SGAS,
    SOIL,
    SWAT,
    TEMPVD,
    THPRES,
    tvdpf,
    tvdpf_tracer,
)
from bores.deck.keywords.summary import (
    AAQP,
    AAQR,
    AAQT,
    ANQP,
    ANQR,
    ANQT,
    BGKR,
    BGSAT,
    BOKR,
    BOSAT,
    BPORV,
    BPR,
    BPRESSUR,
    BRS,
    BRV,
    BSGAS,
    BSOIL,
    BSWAT,
    BWKR,
    BWSAT,
    FGIP,
    FGIPG,
    FGIPL,
    FGIR,
    FGIT,
    FGOR,
    FGPR,
    FGPT,
    FLPR,
    FOIP,
    FOIPG,
    FOIPL,
    FOIR,
    FOIT,
    FOPR,
    FOPT,
    FPORV,
    FPR,
    FPRH,
    FPRP,
    FWCT,
    FWIP,
    FWIPG,
    FWIPL,
    FWIR,
    FWIT,
    FWPR,
    FWPT,
    MLINEARS,
    NEWTON,
    RGFR,
    RGFT,
    RGFTG,
    RGFTL,
    RGIP,
    RGIPG,
    RGIPL,
    ROFR,
    ROFT,
    ROFTG,
    ROFTL,
    ROIP,
    ROIPG,
    ROIPL,
    RPORV,
    RPR,
    RPRH,
    RPRP,
    RPTONLY,
    RPTONLYO,
    RPTPROPS,
    RPTRST,
    RPTSCHED,
    RPTSOL,
    RUNSUM,
    RWFR,
    RWFT,
    RWIP,
    RWIPG,
    RWIPL,
    TIMESTEP,
    WBHP,
    WGIR,
    WGIT,
    WGOR,
    WGPR,
    WGPT,
    WLPR,
    WOIR,
    WOIT,
    WOPR,
    WOPT,
    WTHP,
    WWCT,
    WWIR,
    WWIT,
    WWPR,
    WWPT,
)
from bores.deck.operators import Operation, resolve_operations
from bores.files.names import to_path
from bores.logs import timed
from bores.types import Integer, Number, PathOrStr, TextOrPath, UnitSystem

__all__ = ["DEFAULT_KEYWORDS", "DataFile", "DeckFile"]

T = TypeVar("T")

DIMENSION_KEYWORDS = ("SPECGRID", "DIMENS")

SECTION_KEYWORDS = frozenset({
    EDIT,
    GRID,
    PROPS,
    REGIONS,
    RUNSPEC,
    SCHEDULE,
    SOLUTION,
    SUMMARY,
})
"""The keywords that open a section of a deck."""

RUNSPEC_KEYWORDS = frozenset({
    ENDSCALE,
    EQLOPTS,
    FAULTDIM,
    FMTIN,
    FMTOUT,
    MESSAGES,
    NOECHO,
    NSTACK,
    PIMTDIMS,
    SATOPTS,
    VFPIDIMS,
    VFPPDIMS,
    DISGAS,
    DISGASW,
    CO2STOR,
    CO2STORE,
    GASWAT,
    VAPWAT,
    EQLDIMS,
    FIELD,
    GAS,
    LAB,
    METRIC,
    MULTOUT,
    NOSIM,
    OIL,
    REGDIMS,
    START,
    TABDIMS,
    TITLE,
    UNIFIN,
    UNIFOUT,
    VAPOIL,
    WATER,
    WELLDIMS,
})
"""The keywords of the `RUNSPEC` section."""

GRID_KEYWORDS = frozenset({
    GDORIENT,
    GRIDFILE,
    MINPV,
    NEWTRAN,
    OLDTRAN,
    ACTNUM,
    AQUCON,
    AQUNUM,
    MULTREGT,
    COORD,
    DIMENS,
    DX,
    DXV,
    DY,
    DYV,
    DZ,
    DZV,
    FAULTS,
    GRIDUNIT,
    INIT,
    MAPAXES,
    MAPUNITS,
    MULTFLT,
    MULTX,
    MULTX_MINUS,
    MULTY,
    MULTY_MINUS,
    MULTZ,
    MULTZ_MINUS,
    NNC,
    NTG,
    PERMX,
    PERMY,
    PERMZ,
    JFUNC,
    PINCH,
    PINCHOUT,
    PORO,
    PORV,
    SPECGRID,
    TOPS,
    ZCORN,
    ADDZCORN,
    MULTPV,
    MINPORV,
    MINPVV,
    TRANX,
    TRANY,
    TRANZ,
    EDITNNC,
    EDITNNCR,
})
"""The keywords of the `GRID` section."""

REGIONS_KEYWORDS = frozenset({
    EQLNUM,
    FIPNUM,
    FLUXNUM,
    IMBNUM,
    MULTNUM,
    OPERNUM,
    PVTNUM,
    ROCKNUM,
    SATNUM,
})
"""The keywords of the `REGIONS` section."""

PROPS_KEYWORDS = frozenset({
    ISGCR,
    IKRG,
    IKRGR,
    IKRO,
    IKRORG,
    IKRORW,
    IKRW,
    IKRWR,
    IPCG,
    IPCW,
    SGLPC,
    SWLPC,
    KRW,
    KRWR,
    KRO,
    KRORW,
    KRORG,
    KRG,
    KRGR,
    PCW,
    SWATINIT,
    PCG,
    ISGL,
    ISGLPC,
    ISGU,
    ISOGCR,
    ISOWCR,
    ISWCR,
    ISWL,
    ISWLPC,
    ISWU,
    SCALECRS,
    SGCR,
    SGL,
    SGU,
    SOGCR,
    SOWCR,
    SWCON,
    SWCR,
    SWCRIT,
    SWL,
    SWU,
    TRACER,
    DENSITY,
    EHYSTR,
    GRAVITY,
    PVCDO,
    PVCO,
    PVDG,
    PVDO,
    PVTG,
    PVTGW,
    PVTO,
    AQUTAB,
    PVTW,
    ROCK,
    ROCKOPTS,
    ROCKTAB,
    SGFN,
    SGWFN,
    SALINITY,
    STCOND,
    SGOF,
    SOF2,
    SOF3,
    STONE1EX,
    SWFN,
    SWOF,
    SLGOF,
    SWOFLET,
    SGOFLET,
})
"""The keywords of the `PROPS` section."""

SOLUTION_KEYWORDS = frozenset({
    AQUANCON,
    AQUCT,
    AQUFETP,
    AQUFET,
    AQUFLUX,
    EQUIL,
    PBVD,
    PDVD,
    PRESSURE,
    RESTART,
    RS,
    RSW,
    RV,
    SGAS,
    SOIL,
    SWAT,
    RTEMP,
    RTEMPVD,
    TEMPVD,
    THPRES,
    RSVD,
    RVVD,
    RVW,
    RVWVD,
})
"""The keywords of the `SOLUTION` section."""

SCHEDULE_KEYWORDS = frozenset({
    TUNING,
    ZIPPY2,
    COMPDAT,
    COMPSEGS,
    DATES,
    DRSDT,
    DRVDT,
    GCONINJE,
    GCONPROD,
    GRUPTREE,
    TSTEP,
    WECON,
    WELOPEN,
    WRFT,
    WRFTPLT,
    WELSEGS,
    WELSPECS,
    WELTARG,
    WLIFT,
    VFPINJ,
    VFPPROD,
    WCONINJE,
    WCONPROD,
    WPIMULT,
    WTEST,
    CECON,
    CSKIN,
    FBHPDEF,
    SOURCE,
    WDFACCOR,
    WECONINJ,
    WELDRAW,
    WINJMULT,
    WTMULT,
    WLIST,
    WGRUPCON,
    GECON,
    WELPI,
    WPAVE,
    WCONHIST,
    WCONINJH,
    WDFAC,
})
"""The keywords of the `SCHEDULE` section."""

SUMMARY_KEYWORDS = frozenset({
    MLINEARS,
    RUNSUM,
    NEWTON,
    RPTONLY,
    RPTONLYO,
    RPTPROPS,
    RPTSOL,
    BGKR,
    BGSAT,
    BOKR,
    BOSAT,
    BPORV,
    BPR,
    BPRESSUR,
    BRS,
    BRV,
    BSGAS,
    BSOIL,
    BSWAT,
    BWKR,
    BWSAT,
    FGIR,
    FGIT,
    FGOR,
    FGPR,
    FGPT,
    FLPR,
    FOIR,
    FOIT,
    FOPR,
    FOPT,
    FWCT,
    FWIR,
    FWIT,
    FWPR,
    FWPT,
    RGIP,
    ROIP,
    RPTRST,
    RPTSCHED,
    RWIP,
    RWIPL,
    RWIPG,
    TIMESTEP,
    FPR,
    FPRH,
    FPRP,
    FPORV,
    FOIP,
    FOIPL,
    FOIPG,
    FGIP,
    FGIPL,
    FGIPG,
    AAQP,
    AAQR,
    AAQT,
    ANQP,
    ANQR,
    ANQT,
    FWIP,
    FWIPL,
    FWIPG,
    RPR,
    RPRH,
    RPRP,
    RPORV,
    ROFR,
    ROFT,
    ROFTL,
    ROFTG,
    RGFR,
    RGFT,
    RGFTL,
    RGFTG,
    RWFR,
    RWFT,
    ROIPL,
    ROIPG,
    RGIPL,
    RGIPG,
    WBHP,
    WGIR,
    WGIT,
    WGOR,
    WGPR,
    WGPT,
    WLPR,
    WOIR,
    WOIT,
    WOPR,
    WOPT,
    WTHP,
    WWCT,
    WWIR,
    WWIT,
    WWPR,
    WWPT,
})
"""The keywords of the `SUMMARY` section."""

DEFAULT_KEYWORDS: frozenset[Keyword[typing.Any]] = (
    SECTION_KEYWORDS
    | RUNSPEC_KEYWORDS
    | GRID_KEYWORDS
    | REGIONS_KEYWORDS
    | PROPS_KEYWORDS
    | SOLUTION_KEYWORDS
    | SCHEDULE_KEYWORDS
    | SUMMARY_KEYWORDS
)
"""Every keyword the deck reads by default: the union of the keywords of each section."""


logger = logging.getLogger(__name__)


def find_source_path(source: TextOrPath) -> Path | None:
    """
    Finds the file a deck source names.

    :param source: What `DeckFile` was given: a path, raw text or bytes.
    :returns: The absolute path if `source` is a path or a single-line string naming a file,
        otherwise `None`.
    """
    if isinstance(source, bytes):
        return None
    if isinstance(source, os.PathLike):
        return to_path(source).resolve()
    if isinstance(source, str) and "\n" not in source:
        try:
            candidate = Path(source)
            if candidate.is_file():
                return candidate.resolve()
        except (OSError, ValueError):
            return None
    return None


RECORD_SOURCES: typing.Mapping[str, tuple[str, ...]] = {
    "AQUFETP": ("AQUFET",),
    "AQUANCON": ("AQUFET",),
}
"""The keywords that hold records of a keyword in a form of their own, by that keyword: an
`AQUFET` record is an `AQUFETP` and an `AQUANCON` record."""


def get_table_sources() -> typing.Mapping[str, tuple[str, ...]]:
    """
    Returns the keywords a deck can write in place of a saturation table keyword, by that keyword
    (`bores.blackoil.satfunc.deck.TABLE_SOURCES`).

    The saturation functions import this module, so they are imported only when first asked.
    """
    from bores.blackoil.satfunc.deck import TABLE_SOURCES

    return TABLE_SOURCES


class DeckFile:
    """
    A parsed deck (*.DATA / *.GRDECL) file.

    Comment-stripped, `INCLUDE`-resolved text plus a registry of `bores.deck.keywords.base.Keyword`
    objects, exposed through `get`.

    **Usage**:

    ```python
    from bores.deck import DeckFile, DEFAULT_KEYWORDS
    from bores.deck import keywords as k

    df = DeckFile("path/to/model.DATA")
    poro = df.get(
        "PORO"
    )  # typing.Any but actually np.ndarray (n_cells,) or None (poor typing support)
    faults = df.get(k.FAULTS)  # list[dict[str, typing.Any]] or None (better typing support)

    # With extra keywords not in the default set:
    df2 = DeckFile(text, keywords=DEFAULT_KEYWORDS | {MyCustomKeyword()})
    val = df2.get("MYCUSTOM")
    ```

    **Adding a new keyword**:

    ```python
    from bores.deck.keywords.base import ArrayKeyword

    df.add_keywords(ArrayKeyword("MYARRAY"))
    val = df.get("MYARRAY")
    ```

    **Or pass it at construction time**:
    ```python
    df = DeckFile(source, keywords=[ArrayKeyword("MYARRAY"), ...])
    ```
    """

    __slots__ = (
        "__weakref__",
        "_cache",
        "_deck",
        "_operation_targets",
        "_operations",
        "_registry",
        "_report_times",
        "_schedule_times",
        "_shared",
        "dimensions",
        "encoding",
        "include_root",
        "maximum_copy_operations",
        "maximum_grid_cells",
        "path",
        "strict",
        "unit_system",
    )

    path: Path | None
    """
    The absolute path the deck was read from, `None` for a deck made from raw text or bytes. With
    `encoding`, `unit_system`, `strict` and `include_root` it is what another process needs to read the same deck
    again, instead of being sent the parsed one.
    """

    encoding: str
    """The text encoding the deck was read with."""

    include_root: Path | None
    """The directory every `INCLUDE`d file had to be in, `None` if any file could be."""

    maximum_grid_cells: Integer
    """Most cells the deck may declare in `SPECGRID` or `DIMENS`."""

    maximum_copy_operations: Integer | None
    """Most records that may be replayed to resolve the sources of the `COPY` records of one array,
    `None` for no limit."""

    def __init__(
        self,
        source: TextOrPath,
        *,
        keywords: Collection[Keyword[typing.Any]] = DEFAULT_KEYWORDS,
        encoding: str = "ascii",
        unit_system: UnitSystem | None = None,
        strict: bool = False,
        load_tracer_keywords: bool = True,
        include_root: PathOrStr | None = None,
        maximum_grid_cells: Integer | None = None,
        maximum_copy_operations: Integer | None = None,
    ) -> None:
        """
        Initializes the deck file.

        :param source: A file path, raw deck text `str`, or raw deck
            `bytes`. Filesystem paths and `Path` objects are read from
            disk; `INCLUDE` directives are resolved relative to the source
            file's directory. Raw text input drops `INCLUDE` directives with a warning.
            A `str` of more than one line is raw deck text. A single-line `str` is read as a file
            if one exists at that path, and otherwise as raw deck text if it is a lone keyword
            (such as `METRIC`); anything else is a missing-file error. To be explicit, use
            `from_text`, `from_file` or `from_bytes`.
        :param keywords: Supported `bores.deck.keywords.base.Keyword`
            instances. Only supported keywords can be read from the file.
        :param encoding: Text encoding for file/bytes input (default `"ascii"`).
        :param unit_system: The unit system to use for the deck. If not provided,
            the deck is scanned for a `FIELD`, `METRIC`, `LAB` or `SI` keyword.
            If none is found, a `DeckParseError` is raised.
            Do not provide this argument if you want the unit system to be auto-detected.
        :param strict: How to treat input that is malformed or ambiguous but that a lenient parse
            can still make something of. When `False` (the default) a warning is emitted and the
            parser falls back to a documented behaviour. When `True` a `DeckParseError` is raised
            instead. This covers: data without a terminating `/`, an unclosed quote, a keyword
            that may appear once appearing again, `SPECGRID` and `DIMENS` disagreeing, several
            unit-system keywords, an `INCLUDE` in raw text, an unreadable `BOX` or operator
            record, and (when the arrays are read) a single value standing in for a whole array,
            defaulted (`N*`) array entries and a malformed `START`, `DATES` or `TSTEP`.
            Asking for a keyword that is not registered, or that is absent, is never an error:
            `get` returns `None`.
        :param load_tracer_keywords: Whether to automatically register tracer concentration
            keywords (`TVDPF<name>`) found in the deck.
        :param include_root: The directory every `INCLUDE`d file has to be in, as the files are
            found after links are followed. A deck may include any file its reader can open, by an
            absolute path or with `..`, so pass this for a deck from someone else; and do not show
            its parse errors to whoever sent it. The deck itself need not be in it. `None` follows
            any path.
        :param maximum_grid_cells: Most cells `SPECGRID` or `DIMENS` may declare. `None` allows
            `MAXIMUM_GRID_CELLS`. Raise it only for a deck you trust: every array of the grid
            takes memory for each cell.
        :param maximum_copy_operations: Most records that may be replayed to resolve the sources
            of the `COPY` records of one array. `None` sets no limit: a deck from someone else may
            chain `COPY` records, and the time grows with the length of the chain.
        :raises DeckParseError: If a file cannot be read, or the deck is malformed (see `strict`),
            an included file is outside `include_root`, or the grid has an extent below 1 or more
            cells than `maximum_grid_cells`.
        """
        if maximum_grid_cells is not None and maximum_grid_cells < 1:
            raise ValueError(f"`maximum_grid_cells` must be at least 1, got {maximum_grid_cells}.")

        self.maximum_grid_cells = (
            MAXIMUM_GRID_CELLS if maximum_grid_cells is None else maximum_grid_cells
        )
        self.strict = strict
        self.maximum_copy_operations = maximum_copy_operations
        self.encoding = encoding
        self.include_root = None if include_root is None else to_path(include_root).absolute()
        self.path = find_source_path(source)
        with timed(logger, "Parsing the deck", level=logging.INFO):
            self._deck = Deck(
                resolve_source(
                    source, encoding=encoding, strict=strict, include_root=self.include_root
                ),
                strict=strict,
                maximum_copy_operations=maximum_copy_operations,
            )

        self._registry = {keyword.name: keyword for keyword in keywords}
        if load_tracer_keywords:
            self.register_tracer_keywords()

        self._cache: dict[str, typing.Any] = {}
        self._shared: dict[str, typing.Any] = {}
        self.dimensions = self._resolve_dimensions()
        deck_unit_system = unit_system if unit_system is not None else self._resolve_unit_system()
        if deck_unit_system is None:
            raise DeckParseError(
                "Could not detect deck unit system. Perhaps you passed a standalone PVT, GRDECL or relperm include file. "
                "Provide `unit_system` on instantiation. If `source` was meant as a file path, "
                "check that the file exists."
            )

        self.unit_system = deck_unit_system
        self._operations: list[Operation] | None = None
        self._operation_targets: frozenset[str] = frozenset()
        self._resolve_operations()

        self._schedule_times, self._report_times = get_schedule_clock(
            self._deck, time_unit=self.time_unit
        )

    @property
    def time_unit(self) -> TimeUnit:
        """The unit the deck counts elapsed time in."""
        if self.unit_system == UnitSystem.LAB:
            return "hours"
        if self.unit_system == UnitSystem.SI:
            return "seconds"
        return "days"

    def count_from_restart(self, *, time: Number, report_step: Integer) -> Self:
        """
        Gives the deck as a restart without `SKIPREST` reads it: `TSTEP` counts from the date of
        the restart. See `get_schedule_clock`.

        :param time: The elapsed time of the restart, in the deck's time unit.
        :param report_step: The report step of the restart.
        :returns: A copy with those times. It shares the parsed records with this deck.
        """
        deck_file = copy.copy(self)
        deck_file._cache = {}
        deck_file._schedule_times, deck_file._report_times = get_schedule_clock(
            self._deck,
            time_unit=self.time_unit,
            restart_time=time,
            restart_report_step=report_step,
        )
        return deck_file

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        keywords: Collection[Keyword[typing.Any]] = DEFAULT_KEYWORDS,
        unit_system: UnitSystem | None = None,
        strict: bool = False,
        load_tracer_keywords: bool = True,
        maximum_grid_cells: Integer | None = None,
        maximum_copy_operations: Integer | None = None,
    ) -> Self:
        """
        Parses raw deck text. Unlike the plain constructor this never treats `text` as a path, even
        when it is a single line (such as `"METRIC"`).

        `INCLUDE` directives cannot be followed from raw text; see `strict`.

        :param text: The deck text.
        :param keywords: See `DeckFile`.
        :param unit_system: See `DeckFile`.
        :param strict: See `DeckFile`.
        :param load_tracer_keywords: See `DeckFile`.
        :param maximum_grid_cells: See `DeckFile`.
        :param maximum_copy_operations: See `DeckFile`.
        """
        if not isinstance(text, str):
            raise TypeError(f"`text` must be a str, got {type(text).__name__}.")

        # A trailing newline makes a one-line text unambiguously raw text, and changes nothing else.
        return cls(
            text if ("\n" in text or "\r" in text) else text + "\n",
            keywords=keywords,
            unit_system=unit_system,
            strict=strict,
            load_tracer_keywords=load_tracer_keywords,
            maximum_grid_cells=maximum_grid_cells,
            maximum_copy_operations=maximum_copy_operations,
        )

    @classmethod
    def from_file(
        cls,
        path: PathOrStr,
        *,
        keywords: Collection[Keyword[typing.Any]] = DEFAULT_KEYWORDS,
        encoding: str = "ascii",
        unit_system: UnitSystem | None = None,
        strict: bool = False,
        load_tracer_keywords: bool = True,
        include_root: PathOrStr | None = None,
        maximum_grid_cells: Integer | None = None,
        maximum_copy_operations: Integer | None = None,
    ) -> Self:
        """
        Parses a deck file. `INCLUDE` directives are resolved relative to the file's directory.

        :param path: Path of the file.
        :param keywords: See `DeckFile`.
        :param encoding: Text encoding of the file and of every included file.
        :param unit_system: See `DeckFile`.
        :param strict: See `DeckFile`.
        :param load_tracer_keywords: See `DeckFile`.
        :param include_root: See `DeckFile`.
        :param maximum_grid_cells: See `DeckFile`.
        :param maximum_copy_operations: See `DeckFile`.
        :raises DeckParseError: If the file does not exist or cannot be read.
        """
        return cls(
            to_path(path),
            keywords=keywords,
            encoding=encoding,
            unit_system=unit_system,
            strict=strict,
            load_tracer_keywords=load_tracer_keywords,
            include_root=include_root,
            maximum_grid_cells=maximum_grid_cells,
            maximum_copy_operations=maximum_copy_operations,
        )

    from_path = from_file

    @classmethod
    def from_bytes(
        cls,
        data: bytes,
        *,
        keywords: Collection[Keyword[typing.Any]] = DEFAULT_KEYWORDS,
        encoding: str = "ascii",
        unit_system: UnitSystem | None = None,
        strict: bool = False,
        load_tracer_keywords: bool = True,
        maximum_grid_cells: Integer | None = None,
        maximum_copy_operations: Integer | None = None,
    ) -> Self:
        """
        Parses raw deck bytes. `INCLUDE` directives cannot be followed from bytes; see `strict`.

        :param data: The encoded deck text.
        :param keywords: See `DeckFile`.
        :param encoding: Text encoding of `data`.
        :param unit_system: See `DeckFile`.
        :param strict: See `DeckFile`.
        :param load_tracer_keywords: See `DeckFile`.
        :param maximum_grid_cells: See `DeckFile`.
        :param maximum_copy_operations: See `DeckFile`.
        """
        return cls(
            data,
            keywords=keywords,
            encoding=encoding,
            unit_system=unit_system,
            strict=strict,
            load_tracer_keywords=load_tracer_keywords,
            maximum_grid_cells=maximum_grid_cells,
            maximum_copy_operations=maximum_copy_operations,
        )

    @property
    def report_times(self) -> list[float]:
        """
        Returns every report time the deck asks for, in the deck's own time unit (days for `FIELD` and
        `METRIC`, hours for `LAB`, seconds for `SI`): `0.0`, each entry of every `TSTEP` and each
        date of every `DATES`, sorted and without repeats. The last one is where the deck's
        schedule ends.
        """
        return list(self._report_times)

    def _resolve_dimensions(self) -> GridDimensions | None:
        """
        Resolves grid extent from `SPECGRID` (preferred) or `DIMENS`.

        If both are present and disagree, `SPECGRID` is used and the conflict is reported
        (an error when `strict`).

        :returns: A `GridDimensions`, or `None`
            if neither keyword is present (decks consisting only of e.g.
            PVT / relperm tables).
        """
        declared: list[tuple[str, GridDimensions]] = []
        for name in DIMENSION_KEYWORDS:
            if self._deck.get_first_record_for(name) is None:
                continue
            keyword = self._registry.get(name)
            if keyword is None:
                continue
            parsed = keyword.parse(self._deck, None)
            if parsed is None:
                continue
            declared.append((
                name,
                GridDimensions(nx=int(parsed["nx"]), ny=int(parsed["ny"]), nz=int(parsed["nz"])),
            ))

        if not declared:
            return None

        for name, dimensions in declared:
            extents = (dimensions.nx, dimensions.ny, dimensions.nz)
            if min(extents) < 1:
                raise DeckParseError(
                    f"`{name}` declares a {dimensions.nx}x{dimensions.ny}x{dimensions.nz} grid, "
                    "and every extent must be at least 1."
                )

            # Python integers do not wrap, so the product is exact whatever the extents.
            cells = dimensions.nx * dimensions.ny * dimensions.nz
            if cells > self.maximum_grid_cells:
                raise DeckParseError(
                    f"`{name}` declares a {dimensions.nx}x{dimensions.ny}x{dimensions.nz} grid, "
                    f"which is more than the {self.maximum_grid_cells:,} cells that are allowed "
                    "(pass `maximum_grid_cells` to allow more)."
                )

        chosen_name, chosen = declared[0]
        for name, other in declared[1:]:
            if other != chosen:
                report(
                    f"`{chosen_name}` declares a {chosen.nx}x{chosen.ny}x{chosen.nz} grid but "
                    f"`{name}` declares {other.nx}x{other.ny}x{other.nz}. Using `{chosen_name}`.",
                    strict=self.strict,
                    stacklevel=3,
                )
        return chosen

    def _resolve_unit_system(self) -> UnitSystem | None:
        """
        Resolves the unit system from the `RUNSPEC` unit keywords.

        Decks declare exactly one of `FIELD`, `METRIC`, or `LAB` (`SI` is also recognised
        as a BORES extension). When none is present (e.g. a standalone PVT or relperm include
        file), returns `None`. When several are present the deck is contradicting itself: that is
        reported (an error when `strict`) and, if parsing carries on, the first of `METRIC`,
        `LAB`, `FIELD`, `SI` wins.

        :returns: The `UnitSystem` declared in the deck. `None` if not present.
        """
        declared = [
            (name, unit_system)
            for name, unit_system in (
                ("METRIC", UnitSystem.METRIC),
                ("LAB", UnitSystem.LAB),
                ("FIELD", UnitSystem.FIELD),
                ("SI", UnitSystem.SI),
            )
            if self._deck.has(name)
        ]
        if not declared:
            return None

        if len(declared) > 1:
            names = ", ".join(f"`{name}`" for name, _ in declared)
            report(
                f"The deck declares more than one unit system ({names}). "
                f"Using `{declared[0][0]}`.",
                strict=self.strict,
                stacklevel=3,
            )
        return declared[0][1]

    def _array_info(self) -> dict[str, tuple[Number, tuple[str, ...] | None]]:
        """Describes what a `COPY` needs to know about each registered array keyword to read it as a source."""
        return {
            name: (
                keyword.default_value,
                tuple(keyword.column_shape) if keyword.column_shape else None,
            )
            for name, keyword in self._registry.items()
            if isinstance(keyword, ArrayKeyword)
        }

    def _resolve_operations(self) -> None:
        """Returns (Re-)resolve the `BOX` / operator records, which depend on the grid dimensions."""
        self._operations = (
            resolve_operations(self._deck, self.dimensions, array_info=self._array_info())
            if self.dimensions is not None
            else None
        )
        self._operation_targets = (
            frozenset(operation.target for operation in self._operations)
            if self._operations
            else frozenset()
        )

    @property
    def deck(self) -> Deck:
        """Returns the underlying scanned `bores.deck.core.Deck`."""
        return self._deck

    @property
    def keywords(self) -> list[str]:
        """
        Returns every unique keyword in the deck, in file order, including
        keywords with no record of their own that are nonetheless resolvable
        because an operator (`EQUALS`/`ADD`/`MULTIPLY`/`COPY`/`MAXVALUE`/
        `MINVALUE`) targets them (e.g. `DZ` set purely via `EQUALS`).

        Operator-only names are appended after the literal ones, sorted,
        since they have no single file position of their own to order by.
        """
        literal = self._deck.keywords
        operator_only = sorted(self._operation_targets - set(literal))
        return literal + operator_only

    def register_tracer_keywords(self) -> None:
        """
        Registers the `TVDPF<name>` keyword of every tracer concentration table in the deck.

        The tracer name is part of the keyword, so no fixed list of them can cover every deck.
        A keyword that is already registered, such as one passed in `keywords`, is kept.
        """
        for name in self._deck.keywords:
            tracer = tvdpf_tracer(name)
            if tracer is not None and name not in self._registry:
                self._registry[name] = tvdpf(tracer)

    def add_keywords(self, *keywords: Keyword[typing.Any]) -> None:
        """
        Registers additional keywords (or override existing ones by name).

        Clears any cached value for a keyword name that is being replaced. Registering a grid
        dimension keyword (`SPECGRID` / `DIMENS`), or an array keyword that a `COPY` reads from,
        re-resolves the operators that depend on it, and so clears the whole cache.

        :param keywords: One or more `bores.deck.keywords.base.Keyword`
            instances.
        """
        for keyword in keywords:
            self._registry[keyword.name] = keyword
            self._cache.pop(keyword.name, None)
            self._shared.pop(keyword.name, None)

        dimensions_changed = any(keyword.name in DIMENSION_KEYWORDS for keyword in keywords)
        if dimensions_changed:
            self.dimensions = self._resolve_dimensions()

        # An operator's `COPY` records how to read its source array, so a source registered (or
        # replaced) now needs the operators resolved again.
        copy_sources = {op.source for op in self._operations or () if op.source is not None}
        if dimensions_changed or any(
            isinstance(keyword, ArrayKeyword) and keyword.name in copy_sources
            for keyword in keywords
        ):
            self._resolve_operations()
            self._cache.clear()
            self._shared.clear()

    def _location_suffix(self, name: str) -> str:
        """Returns where `name` is in the deck, as ` (line 12)` for an error message, or empty."""
        location = self._deck.describe_location(name)
        return f" ({location})" if location else ""

    def has(self, k: str | Keyword[typing.Any], /) -> bool:
        """
        Returns whether `k` occurs anywhere in the deck. Either as an
        explicit record of its own, or as the target of a `BOX`/`EQUALS`/
        `ADD`/`MULTIPLY`/`COPY`/`MAXVALUE`/`MINVALUE` operator record. A saturation table keyword
        (`SWOF`, `SGOF`) also counts as present when the deck writes the keyword that stands for
        it (`SWOFLET`, `SLGOF`, `SGOFLET`).

        A keyword like `DZ` set purely via `EQUALS 'DZ' ... /` never appears
        as its own record line, but `ArrayKeyword.parse` can still fully
        resolve it from the operator timeline alone, so it counts as present.
        """
        name = k.name if isinstance(k, Keyword) else k.upper()
        return (
            self._deck.has(name)
            or name in self._operation_targets
            or any(
                self._deck.has(source)
                for source in (*get_table_sources().get(name, ()), *RECORD_SOURCES.get(name, ()))
            )
        )

    def has_many(self, *ks: str | Keyword[typing.Any]) -> dict[str, bool]:
        """
        Returns, for each of `ks`, whether it occurs in the deck, as `has` would answer it.

        This is the cheap way to check up front which of the keywords a loader needs are there:
        one lookup per name against the index built when the deck was scanned (plus the set of
        operator targets), with nothing parsed. A keyword counts as present when it has a record
        of its own or is the target of a `BOX`/`EQUALS`/`ADD`/`MULTIPLY`/`COPY`/`MAXVALUE`/
        `MINVALUE` record.

        Presence is not a promise that the keyword parses: its record may be empty or malformed,
        and a keyword that is not registered on this `DeckFile` is present here but `get` still
        returns `None` for it.

        :param ks: Keyword names (case-insensitive) or `Keyword` objects.
        :returns: `{NAME: present}` with upper-cased names, in the order given. A name given more
            than once appears once.
        """
        names = [k.name.upper() if isinstance(k, Keyword) else k.upper() for k in ks]
        targets = self._operation_targets
        return {
            name: present
            or name in targets
            or any(
                self._deck.has(source)
                for source in (*get_table_sources().get(name, ()), *RECORD_SOURCES.get(name, ()))
            )
            for name, present in self._deck.has_many(*names).items()
        }

    def describe_location(self, k: str, /) -> str:
        """
        Says where a keyword is in the deck, for use in messages.

        :param k: Keyword name, case-insensitive.
        :returns: `"line 155"` for one occurrence, `"lines 155, 340"` for several, or an empty
            string if the keyword is absent or its lines are unknown.
        """
        return self._deck.describe_location(k)

    def lines_of(self, k: str, /) -> list[Integer]:
        """
        Lists the lines of every record of a keyword, in file order.

        :param k: Keyword name, case-insensitive.
        :returns: The line of each record, counted in the deck text after includes are inlined.
            Empty if the keyword is absent.
        """
        return [record.line for record in self._deck.get_records_for(k)]

    def field_defaults(self, k: str, /) -> dict[str, typing.Any]:
        """
        Gives the value each item of a keyword's record takes when the deck leaves it out.

        :param k: Keyword name, case-insensitive.
        :returns: `{item: default}` for a record keyword, flattened over the groups of a
            keyword that has them. Empty for a keyword that has no named items or is not
            registered on this deck.
        """
        keyword = self._registry.get(k.upper())
        if keyword is None:
            return {}
        fields = getattr(keyword, "fields", None)
        if fields is not None:
            return {field.name: field.default for field in fields}
        groups = getattr(keyword, "records", None)
        if groups is None:
            return {}
        return {field.name: field.default for _, group in groups for field in group}

    def first_occurrences(self) -> dict[str, tuple[str, Integer]]:
        """
        Finds where each keyword of the deck first appears, in one pass over the scanned records.

        A section runs from its own keyword to the next section keyword. This reads the index of
        the scanned deck and parses nothing. Lines count in the deck text after its includes are
        inlined and its skipped blocks are blanked.

        :returns: `{NAME: (section, line)}` in file order, with the section name upper-case and
            empty before the first section keyword. A section keyword maps to itself.
        """
        section_names = {keyword.name for keyword in SECTION_KEYWORDS}
        found: dict[str, tuple[str, Integer]] = {}
        section = ""
        for record in self._deck.records:
            name = record.keyword
            if name in section_names:
                section = name
            if name not in found:
                found[name] = (section, record.line)
        return found

    def has_after(self, k: str, section: str, /) -> bool:
        """
        Returns whether keyword `k` has a record after the keyword that opens `section`, such as
        `MULTREGT` after `SCHEDULE`. A deck without that section has none.

        :param k: Keyword name, case-insensitive.
        :param section: Name of the section keyword, such as `"SCHEDULE"`.
        :returns: `True` if a record of `k` starts after the section's first record.
        """
        opening = self._deck.get_first_record_for(section)
        if opening is None:
            return False
        return any(record.start > opening.start for record in self._deck.get_records_for(k))

    def has_any(self, *ks: str | Keyword[typing.Any]) -> bool:
        """Returns whether at least one of `ks` occurs in the deck, as `has` would answer it."""
        return any(self.has(k) for k in ks)

    def missing(self, *ks: str | Keyword[typing.Any]) -> list[str]:
        """
        Returns the names among `ks` that do not occur in the deck, in the order given.

        :param ks: Keyword names (case-insensitive) or `Keyword` objects.
        :returns: Upper-cased names of the absent keywords. Empty when every one is present.
        """
        return [name for name, present in self.has_many(*ks).items() if not present]

    @typing.overload
    def get(self, k: Keyword[T], /, *, use_cache: bool = ...) -> T | None: ...

    @typing.overload
    def get(self, k: str, /, *, use_cache: bool = ...) -> typing.Any | None: ...

    def get(
        self, k: str | Keyword[typing.Any], /, *, use_cache: bool = False
    ) -> typing.Any | None:
        """
        Parses and returns the value of keyword `k`.

        :param k: Keyword `k`, case-insensitive or a `Keyword` object (never cached if `Keyword` object).
        :param use_cache: Whether to read/write the per-`DeckFile`
            value cache. Off by default, so every call parses afresh and returns an array of its
            own. With `True`, a repeated call returns the cached value (see the warning below).

            Warning:
                A cached value is shared by every caller, so changing it in place would change
                what every later `get` returns. To make that impossible for arrays, a cached
                `numpy` array is read-only (writing to it raises `ValueError`; take a `.copy()`
                to modify it). Any other cached value (a list or dict) is copied on every read,
                so changing it only changes your copy. With `use_cache=False` each call returns a
                fresh, writable array.

        :returns: The keyword's parsed value, or `None` if it is absent
            from the deck or not registered.
        """
        if isinstance(k, Keyword):
            if not self.has(k.name):
                return None
            try:
                return k.parse(
                    self._deck,
                    self.dimensions,
                    operations=self._operations,
                    schedule_times=self._schedule_times,
                )
            except (ValueError, TypeError) as exc:
                raise DeckParseError(
                    f"Could not parse keyword `{k.name}`{self._location_suffix(k.name)}: {exc}"
                ) from exc

        key = k.upper()
        if key not in self._registry or not self.has(key):
            return None

        if key in get_table_sources() and not self._deck.has(key):
            from bores.blackoil.satfunc.deck import read_table_source

            return read_table_source(self, key)

        if use_cache and key in self._cache:
            cached = self._cache[key]
            return cached if isinstance(cached, np.ndarray) else copy.deepcopy(cached)

        try:
            value = self._registry[key].parse(
                self._deck,
                self.dimensions,
                operations=self._operations,
                schedule_times=self._schedule_times,
            )
        except (ValueError, TypeError) as exc:
            raise DeckParseError(
                f"Could not parse keyword `{key}`{self._location_suffix(key)}: {exc}"
            ) from exc

        if use_cache:
            if isinstance(value, np.ndarray):
                value.flags.writeable = False
                self._cache[key] = value
            else:
                self._cache[key] = copy.deepcopy(value)
        return value

    def get_shared(self, k: str, /) -> typing.Any | None:
        """
        Parses keyword `k` once and returns that same value on every later call.

        Meant for loaders that read the same keyword more than once, whether over many regions
        or across separate stages that each read the wells. Unlike `get(use_cache=True)`, nothing
        is copied, which for the record tables a deck is mostly made of is cheaper than parsing
        again. The cost is that every caller gets the same object.

        Warning:
            Treat the returned value as read-only. Changing it changes what every later caller
            of `get_shared` receives. Use `get` for a value of your own to modify.

        The value is dropped when `add_keywords` changes how the keyword (or the grid
        dimensions it depends on) is read. A keyword that is absent or not registered gives
        `None`, and that too is remembered.

        :param k: Keyword name, case-insensitive.
        :returns: The keyword's parsed value, or `None` as `get` would return it.
        """
        key = k.upper()
        if key not in self._shared:
            self._shared[key] = self.get(key)
        return self._shared[key]

    def get_many(
        self, *ks: str | Keyword[typing.Any], use_cache: bool = False
    ) -> dict[str, typing.Any | None]:
        """
        Gets several keywords at once, as the batch form of `get`.

        :param ks: Keywords to retrieve.
        :param use_cache: Passed through to `get`.
        :returns: `{name: value}` dict in the order requested.
        """
        return {
            k.name if isinstance(k, Keyword) else k: self.get(k, use_cache=use_cache) for k in ks
        }


DataFile = DeckFile  # Alias
