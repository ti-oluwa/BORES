# Sources cited in the code

Where each published method, correlation, model or table that BORES implements is cited, so an audit
starts here. How to cite is in `.agents/guides/references.md`. Citations are in module docstrings
(a `References` list), and at the function or comment where one function implements one equation.
Update this file when you add or change a citation.

Every citation here is one the author is sure exists. A detail that is not certain is marked
`(to verify)` in the source and listed at the end. A reference marked "(already cited)" was in the
code before the references pass and was left as it was.

## correlations (`correlations/`)

- `oil.py`: Standing (1947) and Standing (1981) for Rs and Bo, Vazquez and Beggs (1980) for Bo, Rs,
  the bubble point and the compressibility, Beggs and Robinson (1975) with the Egbogah and Ng
  (1990) dead-oil form for viscosity, Todd and Longstaff (1972) for the miscible mixing, McCain
  (1991). Differences from the published form are stated in the module: Bo switches from Standing
  to Vazquez and Beggs at 100 F, and the Standing bubble point uses the exponent 1/1.2048, not 0.83.
- `gas.py`: Lee, Gonzalez and Eakin (1966) viscosity; Hall and Yarborough (1973), Dranchuk and
  Abou-Kassem (1975) and Papay for Z, all fits of the Standing and Katz (1942) chart; Sutton (1985),
  Wichert and Aziz (1972) and Carr, Kobayashi and Burrows (1954) for the pseudocritical properties;
  Duan, Moller and Weare (1992) for the CO2 equation of state.
- `water.py`: McCain (1990, 1991), Batzle and Wang (1992), Dodson and Standing (1944), Wagner and
  Pruss (1993), Spycher, Pruess and Ennis-King (2003), Duan and Sun (2003); Henry's law with a
  Setschenow term is named, not cited.
- `core.py`: CoolProp (Bell et al., 2014).

## blackoil (`blackoil/`)

- `pvt/co2_storage.py`: Span and Wagner (1996), Batzle and Wang (1992), Duan and Sun (2003), Garcia
  (2001), Spycher et al. (2003), CoolProp.
- `pvt/factories.py`: points at the correlations above. `pvt/live_oil.py`: the interpolation of the
  reciprocal formation volume factor and of `1/(B·μ)` (viscosity as their ratio) is the documented
  use of the PVTO, PVTG, PVDO and PVDG tables, no paper.
  `pvt/regions.py`: so is the undersaturated branch a one-row PVTG pressure group borrows.
  `pvt/data.py` (`WaterVaporData`) and `pvt/water_vapor.py`: the rule `1/Bg(P, Rv, Rvw) = 1/Bg(P, Rv) + E(P, Rvw)`
  (and the same for `1/(μ·Bg)`) that adds the water vapor of `PVTGW` to a gas that also carries oil is
  BORES's own design, stated in the module docstring, no paper. The changing unknown that follows is
  Coats (1982), see `solvers`.
  `interpolation.evaluate_anchored_point`: blending undersaturated branches from their saturated
  end is our own design, no paper.
- `pseudo_pressure.py`: Al-Hussainy, Ramey and Crawford (1966); PCHIP interpolation, Fritsch and
  Carlson (1980). `satfunc/curves.py`: PCHIP.
- `satfunc/relperm/models/brooks_corey.py`, `fused/models.py`: Brooks and Corey (1964), Corey (1954).
  `relperm/models/let.py`: Lomeland, Ebeltoft and Thomas (2005).
- `satfunc/capillary_pressure/models/`: Brooks and Corey (1964), Leverett (1941), van Genuchten (1980).
- `satfunc/relperm/mixing_rules.py`: Baker (1988), Stone (1970, 1973), Aziz and Settari (1979), Fayers
  and Matthews (1984). Stone II is bounded to `[0, kr_max]`, which the published form is not.
  Stone I's exponent `n` (`STONE1EX`) powers the whole factor `So* / ((1 - Sw*)(1 - Sg*))`; the form with
  `n = 1` is the published one.
- `satfunc/hysteresis.py`, and `relperm/hysteresis/` (already cited): Land (1968), Killough (1976),
  Carlson (1981); `capillary_pressure/hysteresis/` (already cited): Killough (1976) with a curvature
  parameter.
- `satfunc/scaling/`: end-point scaling and `SWATINIT` follow the keywords' documented behaviour; no paper.

## satfunc deck tables (`blackoil/satfunc/deck.py`)

- `deck.py`: Lomeland, Ebeltoft and Thomas (2005) for the LET relative permeability
  shape and Lomeland (2018) for the LET capillary pressure shape (to verify). Where the normalized
  saturations and end points sit for each curve follows a reference simulator's documented
  behaviour, checked against its output.

## reservoir (`reservoir/`), grids, initialization

- `reservoir/boundary/aquifers/`: Carter and Tracy (1960), Fetkovich (1971), van Everdingen and Hurst
  (1949), Klins, Bouchard and Cable (1988), Edwardson et al. (1962) for the pD fit, Ahmed (2010). BORES
  adds the influence table (`AQUTAB`) and `restrict_to_faces`, which the papers do not have.
- `reservoir/transmissibility/`: the two-point flux approximation (Aziz and Settari, 1979; Peaceman,
  1977). `reservoir/rock/compressibility.py`: the `ROCK` and `ROCKTAB` behaviour, no paper.
  `reservoir/rock/scaling/jfunction.py`: Leverett (1941). `reservoir/equilibrium/regions.py`,
  `initialization.py`: hydrostatic columns by fourth-order Runge-Kutta and capillary-gravity
  equilibrium; Ertekin, Abou-Kassem and King (2001) as a general reference.
- `grids/base.py`: Newell's method for polygons, and the divergence theorem for volumes and centroids.
  `grids/factories/corner_point.py`, `voronoi.py`, `seeds.py`: the pillar format and the Voronoi (PEBI) tessellation,
  named, no paper.

## wells (`wells/`)

- `indices/wells.py`, `indices/perforations.py`, `solvers/assembly/wells.py`: Peaceman (1978, 1983). The
  isotropic equivalent radius for cells that are not locally Cartesian is not from the paper.
- `hydraulics/`: Beggs and Brill (1973), Hagedorn and Brown (1965) with the Griffith bubble-flow
  correction, Gray (1974, API 14B form), Woldesemayat and Ghajar (2007), Colebrook (1939) for friction;
  `homogeneous.py` is the no-slip mixture. `vfp.py` and `resolution/tubing/performance.py`: the VFP
  keywords' behaviour. `groups.py`, `resolution/groups/`: the group keywords' behaviour.

## solvers (`solvers/`), timestep, ensemble, constants

- `newton/newton.py`, `unknowns/`: Coats (1982) for variable switching, Appleyard et al. (1981) for
  the chop of a saturation that crosses its critical value, Peaceman (1977). The relaxation and
  stagnation safeguards, and the `CNV` and `MB` measures, are BORES's own or common practice.
- `linear/system.py`: Eisenstat and Walker (1996) forcing term, Dembo, Eisenstat and Steihaug (1982).
- `linear/krylov/`: van der Vorst (1992) BiCGSTAB, Saad and Schultz (1986) GMRES, Saad
  (1993) FGMRES, de Sturler (1999), Parks et al. (2006) and Hicken and Zingg (2010) for GCROT and
  recycling, Sonneveld and van Gijzen (2008) and van Gijzen and Sonneveld (2011) for IDR(s).
- `linear/preconditioners/`: Meijerink and van der Vorst (1977) ILU(0) (with BORES's domains), Wallis
  (1983) and Wallis, Kendall and Little (1985) for CPR, Notay (2010) for the pairing aggregation and the K-cycle.
- `timestep/control.py`: heuristics, no paper. `simulation/ensemble/sampling.py`: McKay, Beckman and
  Conover (1979). `constants.py`: exact unit definitions, Tiesinga et al. (2021) as the CODATA source.

## UNCERTAIN: every `(to verify)` in the source

Check these against the real sources. `grep -rn "to verify" src/bores` finds them.

- Papay (1968) citation details, `correlations/gas.py`.
- Dodson and Standing (1944) pages, and the source of the salinity effect on water compressibility,
  `correlations/water.py`.
- Garcia (2001) report number LBNL-49023, and which published correlation CoolProp uses for CO2
  viscosity, `blackoil/pvt/co2_storage.py`.
- The details of Lomeland (2018), the LET capillary pressure, `blackoil/satfunc/deck.py`.
- A primary source for end-point scaling and `SWATINIT`, `blackoil/satfunc/scaling/`.
- The exact form of the `ROCK` pore volume multiplier, `reservoir/rock/compressibility.py`.
- Klins, Bouchard and Cable (1988) pages, and whether Edwardson et al. (1962) is the source of the
  pD fit, `reservoir/boundary/aquifers/`.
- A citation for the divergence-theorem volumes, and where Newell's method is described (Sutherland,
  Sproull and Schumacker, 1974), `grids/base.py`.
- The chapter of Ertekin et al. (2001) for initialization, `initialization.py`.
- Griffith and Wallis (1961) as the bubble-slip source, and 0.8 ft/s, `wells/hydraulics/hagedorn_brown.py`.
- Woldesemayat and Ghajar (2007) volume and pages, `wells/hydraulics/`.
- Appleyard, Cheshire and Pollard (1981) pages, `solvers/newton/newton.py`, `solvers/unknowns/`.
- Notay (2010) as the pairing variant used, `solvers/linear/preconditioners/amg.py`.
- A source for the `CNV` and `MB` measures, `solvers/newton/convergence.py`.
- Which constants come directly from CODATA 2018, `constants.py`.
- The CPR pressure weights (Wallis weights or another), `solvers/linear/preconditioners/cpr.py`.

## outputs (`outputs/`)

- `records/`: the record layout (blocks framed by their length, big-endian, 1000 and 105 element
  blocks, the type tags, `X231`, the text fields) is the file format described in resfo, "The File
  Format", <https://resfo.readthedocs.io/en/latest/the_file_format.html>, and checked against result
  files that other simulators wrote. `units.py`: the labels (`PSIA`, `STB/DAY`, `MSCF`, ...) are those the
  files carry. No code of any other implementation is used.
