"""
Eclipse / GRDECL keyword deck parsing engine.

This package provides a composable framework for reading deck-style keyword
decks (GRDECL include files, full `.DATA` decks, etc.).

**Usage Example**:

```python
from bores.deck import DeckFile

df = DeckFile("model.DATA")
poro = df.get("PORO")  # ndarray (n_cells,) or None
coord = df.get("COORD")  # ndarray (ny+1, nx+1, 6) or None

# Say what the source is, instead of letting the constructor work it out:
DeckFile.from_file("model.DATA")
DeckFile.from_text("METRIC\nSPECGRID\n 10 10 3 1 F /\n")
DeckFile.from_bytes(raw_bytes)

# Malformed or ambiguous input warns by default; `strict=True` raises `DeckParseError` instead.
df = DeckFile("model.DATA", strict=True)
```

**Decks you do not trust**: an `INCLUDE` may name any file the process can read, which is what a
deck of your own needs. Pass `include_root` to confine every include to one directory, and do not
show the parse errors to whoever sent the deck: they quote the deck's lines.
"""

import typing

from bores.deck.core import (
    Deck as Deck,
)
from bores.deck.core import (
    DeckParseError as DeckParseError,
)
from bores.deck.core import (
    Record as Record,
)
from bores.deck.core import (
    parse_repeat_token as parse_repeat_token,
)
from bores.deck.core import (
    tokenize as tokenize,
)
from bores.deck.file import (
    DEFAULT_KEYWORDS as DEFAULT_KEYWORDS,
)
from bores.deck.file import (
    DeckFile as DeckFile,
)
from bores.deck.keywords import (
    AAQP as AAQP,
)
from bores.deck.keywords import (
    AAQR as AAQR,
)
from bores.deck.keywords import (
    AAQT as AAQT,
)
from bores.deck.keywords import (
    ACTNUM as ACTNUM,
)
from bores.deck.keywords import (
    ADDZCORN as ADDZCORN,
)
from bores.deck.keywords import (
    ANQP as ANQP,
)
from bores.deck.keywords import (
    ANQR as ANQR,
)
from bores.deck.keywords import (
    ANQT as ANQT,
)
from bores.deck.keywords import (
    AQUANCON as AQUANCON,
)
from bores.deck.keywords import (
    AQUCT as AQUCT,
)
from bores.deck.keywords import (
    AQUFET as AQUFET,
)
from bores.deck.keywords import (
    AQUFETP as AQUFETP,
)
from bores.deck.keywords import (
    AQUFLUX as AQUFLUX,
)
from bores.deck.keywords import (
    AQUTAB as AQUTAB,
)
from bores.deck.keywords import (
    BGKR as BGKR,
)
from bores.deck.keywords import (
    BGSAT as BGSAT,
)
from bores.deck.keywords import (
    BOKR as BOKR,
)
from bores.deck.keywords import (
    BOSAT as BOSAT,
)
from bores.deck.keywords import (
    BPORV as BPORV,
)
from bores.deck.keywords import (
    BPR as BPR,
)
from bores.deck.keywords import (
    BPRESSUR as BPRESSUR,
)
from bores.deck.keywords import (
    BRS as BRS,
)
from bores.deck.keywords import (
    BRV as BRV,
)
from bores.deck.keywords import (
    BSGAS as BSGAS,
)
from bores.deck.keywords import (
    BSOIL as BSOIL,
)
from bores.deck.keywords import (
    BSWAT as BSWAT,
)
from bores.deck.keywords import (
    BWKR as BWKR,
)
from bores.deck.keywords import (
    BWSAT as BWSAT,
)
from bores.deck.keywords import (
    CECON as CECON,
)
from bores.deck.keywords import (
    CO2STOR as CO2STOR,
)
from bores.deck.keywords import (
    CO2STORE as CO2STORE,
)
from bores.deck.keywords import (
    COMPDAT as COMPDAT,
)
from bores.deck.keywords import (
    COORD as COORD,
)
from bores.deck.keywords import (
    CSKIN as CSKIN,
)
from bores.deck.keywords import (
    DATES as DATES,
)
from bores.deck.keywords import (
    DENSITY as DENSITY,
)
from bores.deck.keywords import (
    DIMENS as DIMENS,
)
from bores.deck.keywords import (
    DISGAS as DISGAS,
)
from bores.deck.keywords import (
    DISGASW as DISGASW,
)
from bores.deck.keywords import (
    DRSDT as DRSDT,
)
from bores.deck.keywords import (
    DRVDT as DRVDT,
)
from bores.deck.keywords import (
    DX as DX,
)
from bores.deck.keywords import (
    DXV as DXV,
)
from bores.deck.keywords import (
    DY as DY,
)
from bores.deck.keywords import (
    DYV as DYV,
)
from bores.deck.keywords import (
    DZ as DZ,
)
from bores.deck.keywords import (
    DZV as DZV,
)
from bores.deck.keywords import (
    EDIT as EDIT,
)
from bores.deck.keywords import (
    EDITNNC as EDITNNC,
)
from bores.deck.keywords import (
    EDITNNCR as EDITNNCR,
)
from bores.deck.keywords import (
    EHYSTR as EHYSTR,
)
from bores.deck.keywords import (
    ENDSCALE as ENDSCALE,
)
from bores.deck.keywords import (
    EQLDIMS as EQLDIMS,
)
from bores.deck.keywords import (
    EQLNUM as EQLNUM,
)
from bores.deck.keywords import (
    EQLOPTS as EQLOPTS,
)
from bores.deck.keywords import (
    EQUIL as EQUIL,
)
from bores.deck.keywords import (
    FAULTDIM as FAULTDIM,
)
from bores.deck.keywords import (
    FAULTS as FAULTS,
)
from bores.deck.keywords import (
    FBHPDEF as FBHPDEF,
)
from bores.deck.keywords import (
    FGIP as FGIP,
)
from bores.deck.keywords import (
    FGIPG as FGIPG,
)
from bores.deck.keywords import (
    FGIPL as FGIPL,
)
from bores.deck.keywords import (
    FGIR as FGIR,
)
from bores.deck.keywords import (
    FGIT as FGIT,
)
from bores.deck.keywords import (
    FGOR as FGOR,
)
from bores.deck.keywords import (
    FGPR as FGPR,
)
from bores.deck.keywords import (
    FGPT as FGPT,
)
from bores.deck.keywords import (
    FIELD as FIELD,
)
from bores.deck.keywords import (
    FIPNUM as FIPNUM,
)
from bores.deck.keywords import (
    FLPR as FLPR,
)
from bores.deck.keywords import (
    FLUXNUM as FLUXNUM,
)
from bores.deck.keywords import (
    FMTIN as FMTIN,
)
from bores.deck.keywords import (
    FMTOUT as FMTOUT,
)
from bores.deck.keywords import (
    FOIP as FOIP,
)
from bores.deck.keywords import (
    FOIPG as FOIPG,
)
from bores.deck.keywords import (
    FOIPL as FOIPL,
)
from bores.deck.keywords import (
    FOIR as FOIR,
)
from bores.deck.keywords import (
    FOIT as FOIT,
)
from bores.deck.keywords import (
    FOPR as FOPR,
)
from bores.deck.keywords import (
    FOPT as FOPT,
)
from bores.deck.keywords import (
    FPORV as FPORV,
)
from bores.deck.keywords import (
    FPR as FPR,
)
from bores.deck.keywords import (
    FPRH as FPRH,
)
from bores.deck.keywords import (
    FPRP as FPRP,
)
from bores.deck.keywords import (
    FWCT as FWCT,
)
from bores.deck.keywords import (
    FWIP as FWIP,
)
from bores.deck.keywords import (
    FWIPG as FWIPG,
)
from bores.deck.keywords import (
    FWIPL as FWIPL,
)
from bores.deck.keywords import (
    FWIR as FWIR,
)
from bores.deck.keywords import (
    FWIT as FWIT,
)
from bores.deck.keywords import (
    FWPR as FWPR,
)
from bores.deck.keywords import (
    FWPT as FWPT,
)
from bores.deck.keywords import (
    GAS as GAS,
)
from bores.deck.keywords import (
    GASWAT as GASWAT,
)
from bores.deck.keywords import (
    GCONINJE as GCONINJE,
)
from bores.deck.keywords import (
    GCONPROD as GCONPROD,
)
from bores.deck.keywords import (
    GDORIENT as GDORIENT,
)
from bores.deck.keywords import (
    GECON as GECON,
)
from bores.deck.keywords import (
    GRAVITY as GRAVITY,
)
from bores.deck.keywords import (
    GRID as GRID,
)
from bores.deck.keywords import (
    GRIDFILE as GRIDFILE,
)
from bores.deck.keywords import (
    GRIDUNIT as GRIDUNIT,
)
from bores.deck.keywords import (
    GRUPTREE as GRUPTREE,
)
from bores.deck.keywords import (
    IKRG as IKRG,
)
from bores.deck.keywords import (
    IKRGR as IKRGR,
)
from bores.deck.keywords import (
    IKRO as IKRO,
)
from bores.deck.keywords import (
    IKRORG as IKRORG,
)
from bores.deck.keywords import (
    IKRORW as IKRORW,
)
from bores.deck.keywords import (
    IKRW as IKRW,
)
from bores.deck.keywords import (
    IKRWR as IKRWR,
)
from bores.deck.keywords import (
    IMBNUM as IMBNUM,
)
from bores.deck.keywords import (
    INIT as INIT,
)
from bores.deck.keywords import (
    IPCG as IPCG,
)
from bores.deck.keywords import (
    IPCW as IPCW,
)
from bores.deck.keywords import (
    ISGCR as ISGCR,
)
from bores.deck.keywords import (
    ISGL as ISGL,
)
from bores.deck.keywords import (
    ISGLPC as ISGLPC,
)
from bores.deck.keywords import (
    ISGU as ISGU,
)
from bores.deck.keywords import (
    ISOGCR as ISOGCR,
)
from bores.deck.keywords import (
    ISOWCR as ISOWCR,
)
from bores.deck.keywords import (
    ISWCR as ISWCR,
)
from bores.deck.keywords import (
    ISWL as ISWL,
)
from bores.deck.keywords import (
    ISWLPC as ISWLPC,
)
from bores.deck.keywords import (
    ISWU as ISWU,
)
from bores.deck.keywords import (
    JFUNC as JFUNC,
)
from bores.deck.keywords import (
    KRG as KRG,
)
from bores.deck.keywords import (
    KRGR as KRGR,
)
from bores.deck.keywords import (
    KRO as KRO,
)
from bores.deck.keywords import (
    KRORG as KRORG,
)
from bores.deck.keywords import (
    KRORW as KRORW,
)
from bores.deck.keywords import (
    KRW as KRW,
)
from bores.deck.keywords import (
    KRWR as KRWR,
)
from bores.deck.keywords import (
    LAB as LAB,
)
from bores.deck.keywords import (
    MAPAXES as MAPAXES,
)
from bores.deck.keywords import (
    MAPUNITS as MAPUNITS,
)
from bores.deck.keywords import (
    MESSAGES as MESSAGES,
)
from bores.deck.keywords import (
    METRIC as METRIC,
)
from bores.deck.keywords import (
    MINPORV as MINPORV,
)
from bores.deck.keywords import (
    MINPV as MINPV,
)
from bores.deck.keywords import (
    MINPVV as MINPVV,
)
from bores.deck.keywords import (
    MLINEARS as MLINEARS,
)
from bores.deck.keywords import (
    MULTFLT as MULTFLT,
)
from bores.deck.keywords import (
    MULTNUM as MULTNUM,
)
from bores.deck.keywords import (
    MULTOUT as MULTOUT,
)
from bores.deck.keywords import (
    MULTPV as MULTPV,
)
from bores.deck.keywords import (
    MULTX as MULTX,
)
from bores.deck.keywords import (
    MULTX_MINUS as MULTX_MINUS,
)
from bores.deck.keywords import (
    MULTY as MULTY,
)
from bores.deck.keywords import (
    MULTY_MINUS as MULTY_MINUS,
)
from bores.deck.keywords import (
    MULTZ as MULTZ,
)
from bores.deck.keywords import (
    MULTZ_MINUS as MULTZ_MINUS,
)
from bores.deck.keywords import (
    NEWTON as NEWTON,
)
from bores.deck.keywords import (
    NEWTRAN as NEWTRAN,
)
from bores.deck.keywords import (
    NNC as NNC,
)
from bores.deck.keywords import (
    NOECHO as NOECHO,
)
from bores.deck.keywords import (
    NOSIM as NOSIM,
)
from bores.deck.keywords import (
    NSTACK as NSTACK,
)
from bores.deck.keywords import (
    NTG as NTG,
)
from bores.deck.keywords import (
    OIL as OIL,
)
from bores.deck.keywords import (
    OLDTRAN as OLDTRAN,
)
from bores.deck.keywords import (
    OPERNUM as OPERNUM,
)
from bores.deck.keywords import (
    PBVD as PBVD,
)
from bores.deck.keywords import (
    PCG as PCG,
)
from bores.deck.keywords import (
    PCW as PCW,
)
from bores.deck.keywords import (
    PDVD as PDVD,
)
from bores.deck.keywords import (
    PERMX as PERMX,
)
from bores.deck.keywords import (
    PERMY as PERMY,
)
from bores.deck.keywords import (
    PERMZ as PERMZ,
)
from bores.deck.keywords import (
    PIMTDIMS as PIMTDIMS,
)
from bores.deck.keywords import (
    PINCH as PINCH,
)
from bores.deck.keywords import (
    PINCHOUT as PINCHOUT,
)
from bores.deck.keywords import (
    PORO as PORO,
)
from bores.deck.keywords import (
    PORV as PORV,
)
from bores.deck.keywords import (
    PRESSURE as PRESSURE,
)
from bores.deck.keywords import (
    PROPS as PROPS,
)
from bores.deck.keywords import (
    PVCDO as PVCDO,
)
from bores.deck.keywords import (
    PVCO as PVCO,
)
from bores.deck.keywords import (
    PVDG as PVDG,
)
from bores.deck.keywords import (
    PVDO as PVDO,
)
from bores.deck.keywords import (
    PVTG as PVTG,
)
from bores.deck.keywords import (
    PVTGW as PVTGW,
)
from bores.deck.keywords import (
    PVTNUM as PVTNUM,
)
from bores.deck.keywords import (
    PVTO as PVTO,
)
from bores.deck.keywords import (
    PVTW as PVTW,
)
from bores.deck.keywords import (
    REGDIMS as REGDIMS,
)
from bores.deck.keywords import (
    REGIONS as REGIONS,
)
from bores.deck.keywords import (
    RESTART as RESTART,
)
from bores.deck.keywords import (
    RGFR as RGFR,
)
from bores.deck.keywords import (
    RGFT as RGFT,
)
from bores.deck.keywords import (
    RGFTG as RGFTG,
)
from bores.deck.keywords import (
    RGFTL as RGFTL,
)
from bores.deck.keywords import (
    RGIP as RGIP,
)
from bores.deck.keywords import (
    RGIPG as RGIPG,
)
from bores.deck.keywords import (
    RGIPL as RGIPL,
)
from bores.deck.keywords import (
    ROCK as ROCK,
)
from bores.deck.keywords import (
    ROCKNUM as ROCKNUM,
)
from bores.deck.keywords import (
    ROCKOPTS as ROCKOPTS,
)
from bores.deck.keywords import (
    ROCKTAB as ROCKTAB,
)
from bores.deck.keywords import (
    ROFR as ROFR,
)
from bores.deck.keywords import (
    ROFT as ROFT,
)
from bores.deck.keywords import (
    ROFTG as ROFTG,
)
from bores.deck.keywords import (
    ROFTL as ROFTL,
)
from bores.deck.keywords import (
    ROIP as ROIP,
)
from bores.deck.keywords import (
    ROIPG as ROIPG,
)
from bores.deck.keywords import (
    ROIPL as ROIPL,
)
from bores.deck.keywords import (
    RPORV as RPORV,
)
from bores.deck.keywords import (
    RPR as RPR,
)
from bores.deck.keywords import (
    RPRH as RPRH,
)
from bores.deck.keywords import (
    RPRP as RPRP,
)
from bores.deck.keywords import (
    RPTONLY as RPTONLY,
)
from bores.deck.keywords import (
    RPTONLYO as RPTONLYO,
)
from bores.deck.keywords import (
    RPTPROPS as RPTPROPS,
)
from bores.deck.keywords import (
    RPTRST as RPTRST,
)
from bores.deck.keywords import (
    RPTSCHED as RPTSCHED,
)
from bores.deck.keywords import (
    RPTSOL as RPTSOL,
)
from bores.deck.keywords import (
    RS as RS,
)
from bores.deck.keywords import (
    RSVD as RSVD,
)
from bores.deck.keywords import (
    RSW as RSW,
)
from bores.deck.keywords import (
    RTEMP as RTEMP,
)
from bores.deck.keywords import (
    RTEMPVD as RTEMPVD,
)
from bores.deck.keywords import (
    RUNSPEC as RUNSPEC,
)
from bores.deck.keywords import (
    RUNSUM as RUNSUM,
)
from bores.deck.keywords import (
    RV as RV,
)
from bores.deck.keywords import (
    RVVD as RVVD,
)
from bores.deck.keywords import (
    RVW as RVW,
)
from bores.deck.keywords import (
    RVWVD as RVWVD,
)
from bores.deck.keywords import (
    RWFR as RWFR,
)
from bores.deck.keywords import (
    RWFT as RWFT,
)
from bores.deck.keywords import (
    RWIP as RWIP,
)
from bores.deck.keywords import (
    RWIPG as RWIPG,
)
from bores.deck.keywords import (
    RWIPL as RWIPL,
)
from bores.deck.keywords import (
    SALINITY as SALINITY,
)
from bores.deck.keywords import (
    SATNUM as SATNUM,
)
from bores.deck.keywords import (
    SATOPTS as SATOPTS,
)
from bores.deck.keywords import (
    SCALECRS as SCALECRS,
)
from bores.deck.keywords import (
    SCHEDULE as SCHEDULE,
)
from bores.deck.keywords import (
    SG as SG,
)
from bores.deck.keywords import (
    SGAS as SGAS,
)
from bores.deck.keywords import (
    SGCR as SGCR,
)
from bores.deck.keywords import (
    SGFN as SGFN,
)
from bores.deck.keywords import (
    SGL as SGL,
)
from bores.deck.keywords import (
    SGLPC as SGLPC,
)
from bores.deck.keywords import (
    SGOF as SGOF,
)
from bores.deck.keywords import (
    SGOFLET as SGOFLET,
)
from bores.deck.keywords import (
    SGU as SGU,
)
from bores.deck.keywords import (
    SGWFN as SGWFN,
)
from bores.deck.keywords import (
    SLGOF as SLGOF,
)
from bores.deck.keywords import (
    SO as SO,
)
from bores.deck.keywords import (
    SOF2 as SOF2,
)
from bores.deck.keywords import (
    SOF3 as SOF3,
)
from bores.deck.keywords import (
    SOGCR as SOGCR,
)
from bores.deck.keywords import (
    SOIL as SOIL,
)
from bores.deck.keywords import (
    SOLUTION as SOLUTION,
)
from bores.deck.keywords import (
    SOURCE as SOURCE,
)
from bores.deck.keywords import (
    SOWCR as SOWCR,
)
from bores.deck.keywords import (
    SPECGRID as SPECGRID,
)
from bores.deck.keywords import (
    START as START,
)
from bores.deck.keywords import (
    STCOND as STCOND,
)
from bores.deck.keywords import (
    STONE1EX as STONE1EX,
)
from bores.deck.keywords import (
    SUMMARY as SUMMARY,
)
from bores.deck.keywords import (
    SW as SW,
)
from bores.deck.keywords import (
    SWAT as SWAT,
)
from bores.deck.keywords import (
    SWATINIT as SWATINIT,
)
from bores.deck.keywords import (
    SWCR as SWCR,
)
from bores.deck.keywords import (
    SWFN as SWFN,
)
from bores.deck.keywords import (
    SWL as SWL,
)
from bores.deck.keywords import (
    SWLPC as SWLPC,
)
from bores.deck.keywords import (
    SWOF as SWOF,
)
from bores.deck.keywords import (
    SWOFLET as SWOFLET,
)
from bores.deck.keywords import (
    SWU as SWU,
)
from bores.deck.keywords import (
    TABDIMS as TABDIMS,
)
from bores.deck.keywords import (
    TEMPVD as TEMPVD,
)
from bores.deck.keywords import (
    THPRES as THPRES,
)
from bores.deck.keywords import (
    TIMESTEP as TIMESTEP,
)
from bores.deck.keywords import (
    TITLE as TITLE,
)
from bores.deck.keywords import (
    TOPS as TOPS,
)
from bores.deck.keywords import (
    TRACER as TRACER,
)
from bores.deck.keywords import (
    TRANX as TRANX,
)
from bores.deck.keywords import (
    TRANY as TRANY,
)
from bores.deck.keywords import (
    TRANZ as TRANZ,
)
from bores.deck.keywords import (
    TSTEP as TSTEP,
)
from bores.deck.keywords import (
    TUNING as TUNING,
)
from bores.deck.keywords import (
    UNIFIN as UNIFIN,
)
from bores.deck.keywords import (
    UNIFOUT as UNIFOUT,
)
from bores.deck.keywords import (
    VAPOIL as VAPOIL,
)
from bores.deck.keywords import (
    VAPWAT as VAPWAT,
)
from bores.deck.keywords import (
    VFPIDIMS as VFPIDIMS,
)
from bores.deck.keywords import (
    VFPPDIMS as VFPPDIMS,
)
from bores.deck.keywords import (
    WATER as WATER,
)
from bores.deck.keywords import (
    WBHP as WBHP,
)
from bores.deck.keywords import (
    WCONHIST as WCONHIST,
)
from bores.deck.keywords import (
    WCONINJE as WCONINJE,
)
from bores.deck.keywords import (
    WCONINJH as WCONINJH,
)
from bores.deck.keywords import (
    WCONPROD as WCONPROD,
)
from bores.deck.keywords import (
    WDFAC as WDFAC,
)
from bores.deck.keywords import (
    WDFACCOR as WDFACCOR,
)
from bores.deck.keywords import (
    WECON as WECON,
)
from bores.deck.keywords import (
    WECONINJ as WECONINJ,
)
from bores.deck.keywords import (
    WELDRAW as WELDRAW,
)
from bores.deck.keywords import (
    WELLDIMS as WELLDIMS,
)
from bores.deck.keywords import (
    WELOPEN as WELOPEN,
)
from bores.deck.keywords import (
    WELPI as WELPI,
)
from bores.deck.keywords import (
    WELSPECS as WELSPECS,
)
from bores.deck.keywords import (
    WELTARG as WELTARG,
)
from bores.deck.keywords import (
    WGIR as WGIR,
)
from bores.deck.keywords import (
    WGIT as WGIT,
)
from bores.deck.keywords import (
    WGOR as WGOR,
)
from bores.deck.keywords import (
    WGPR as WGPR,
)
from bores.deck.keywords import (
    WGPT as WGPT,
)
from bores.deck.keywords import (
    WGRUPCON as WGRUPCON,
)
from bores.deck.keywords import (
    WINJMULT as WINJMULT,
)
from bores.deck.keywords import (
    WLIST as WLIST,
)
from bores.deck.keywords import (
    WLPR as WLPR,
)
from bores.deck.keywords import (
    WOIR as WOIR,
)
from bores.deck.keywords import (
    WOIT as WOIT,
)
from bores.deck.keywords import (
    WOPR as WOPR,
)
from bores.deck.keywords import (
    WOPT as WOPT,
)
from bores.deck.keywords import (
    WPAVE as WPAVE,
)
from bores.deck.keywords import (
    WPIMULT as WPIMULT,
)
from bores.deck.keywords import (
    WRFT as WRFT,
)
from bores.deck.keywords import (
    WRFTPLT as WRFTPLT,
)
from bores.deck.keywords import (
    WTEST as WTEST,
)
from bores.deck.keywords import (
    WTHP as WTHP,
)
from bores.deck.keywords import (
    WTMULT as WTMULT,
)
from bores.deck.keywords import (
    WWCT as WWCT,
)
from bores.deck.keywords import (
    WWIR as WWIR,
)
from bores.deck.keywords import (
    WWIT as WWIT,
)
from bores.deck.keywords import (
    WWPR as WWPR,
)
from bores.deck.keywords import (
    WWPT as WWPT,
)
from bores.deck.keywords import (
    ZCORN as ZCORN,
)
from bores.deck.keywords import (
    ZIPPY2 as ZIPPY2,
)
from bores.deck.keywords import (
    ArrayKeyword as ArrayKeyword,
)
from bores.deck.keywords import (
    DateKeyword as DateKeyword,
)
from bores.deck.keywords import (
    DatesKeyword as DatesKeyword,
)
from bores.deck.keywords import (
    Field as Field,
)
from bores.deck.keywords import (
    FlagKeyword as FlagKeyword,
)
from bores.deck.keywords import (
    Keyword as Keyword,
)
from bores.deck.keywords import (
    MultiRecordScheduledKeyword as MultiRecordScheduledKeyword,
)
from bores.deck.keywords import (
    OptionListKeyword as OptionListKeyword,
)
from bores.deck.keywords import (
    RecordKeyword as RecordKeyword,
)
from bores.deck.keywords import (
    RepeatedRecordKeyword as RepeatedRecordKeyword,
)
from bores.deck.keywords import (
    SettingsKeyword as SettingsKeyword,
)
from bores.deck.keywords import (
    TableKeyword as TableKeyword,
)
from bores.deck.keywords import (
    tvdpf as tvdpf,
)
from bores.deck.keywords import (
    tvdpf_tracer as tvdpf_tracer,
)
from bores.deck.operators import (
    OPERATOR_CONTROL_KEYWORDS as OPERATOR_CONTROL_KEYWORDS,
)
from bores.deck.operators import (
    Operation as Operation,
)
from bores.deck.operators import (
    apply_operation as apply_operation,
)
from bores.deck.operators import (
    resolve_operations as resolve_operations,
)
from bores.deck.phases import (
    DeckPhases as DeckPhases,
)
from bores.deck.phases import (
    read_deck_phases as read_deck_phases,
)
from bores.exports import export_lazily

# Imported on first use (see `bores.exports`)
if typing.TYPE_CHECKING:
    from bores.deck.support import (
        KeywordStrictness as KeywordStrictness,
    )
    from bores.deck.support import (
        KeywordSupportReport as KeywordSupportReport,
    )
    from bores.deck.support import (
        check_keyword_support as check_keyword_support,
    )
    from bores.deck.support import (
        describe_keyword_support as describe_keyword_support,
    )
else:
    __getattr__, __dir__, __all__ = export_lazily(__name__)
