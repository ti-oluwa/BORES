# Deck keyword support (`src/bores/deck/support.py`)

What the loaders do with each keyword, from `KEYWORD_SUPPORT` (the source of truth; `describe_keyword_support(table=True)` prints it). `check_keyword_support(deck_file, strictness=)` runs from `load_case(keyword_strictness='high')`: critical keywords stop the load (`UnsupportedKeywordError`), `'low'` warns; partial and unknown keywords are one `KeywordSupportWarning` each; harmless ones one debug log. Unknown keywords inside `SUMMARY` count as harmless (vector not recorded). A `SKIP`/`SKIP100` block is dropped by `core.strip_skipped`, so it does not count. Findings carry section, line and file.

Counts: supported 288, partial 28, harmless 88, critical 250

## CRITICAL (effort to support in brackets)

- [medium] Threshold pressures that depend on the depth of a fault are not applied, so flow across the fault starts at any pressure difference. `THPRESFT`
- [medium] The older transmissibility calculation is not available, and it differs on a corner-point grid (`COORD` and `ZCORN`). `OLDTRAN`
- [large] Radial grids are not supported. `DR DRV DTHETA DTHETAV INRAD OUTRAD PERMR RADIAL SPIDER`
- [large] Local grid refinement is not supported. `AMALGAM CARFIN COMPDATL ENDFIN LGR REFINE WELSPECL`
- [large] Dual porosity is not supported. `DUALPERM DUALPORO DZMTRX SIGMA`
- [medium] Boundary conditions are not supported. `BCCON BCPROP`
- [large] Geomechanics is not supported. `BCMECH BIOTCOEF LAME MECH MECHSOLV PRATIO SMODULUS YMODULE`
- [medium] Compaction by a two-dimensional or hysteretic table is not supported. `OVERBURD PERMFACT ROCK2D ROCK2DTR ROCKTABH ROCKWNOD`
- [large] Thermal modelling is not supported. `ENTHALPY GASDENT GASJT GASVISCT HEATCR HEATCRT OILDENT OILVISCT PERMTHT SPECHA SPECHB SPECHEAT SPECHG SPECHH SPECROCK TEMP TEMPI THCONR THERMAL THERMEXR WATVISCT`
- [large] Polymer flooding is not supported. `PLMIXNUM PLMIXPAR PLYADS PLYMAX PLYMWINJ PLYROCK PLYSHLOG PLYVISC PLYVMH POLYMER POLYMW SKPRPOLY SKPRWAT WPMITAB WPOLYMER WSKPTAB`
- [large] Solvent and miscible flow are not supported. `MISC MISCIBLE PMISC PVDS PVTSOL SDENSITY SOLVENT SSFN SSOL TLMIXPAR TOLCRIT WSOLVENT`
- [large] Foam is not supported. `FOAM FOAMADS FOAMMOB FOAMOPTS FOAMROCK WFOAM`
- [large] Brine and salt precipitation are not supported. `BRINE PRECSALT PVTWSALT RWGSALT SALT SALTP SALTPVD SALTSOL SALTVD WSALT`
- [large] Microbial processes are not supported. `BIOFILM BIOFPARA DIFFMICP MICP SBIOF SCALC SMICR SOXYG SUREA WMICP`
- [large] Compositional modelling is not supported. `ACF BIC C1 C10 C15 C20 C3 C6 CNAMES CO2 COMPS COMPVD DECANE EOS FACTLI METHANE MW NCOMPS OMEGAA OMEGAB PCRIT PREFT SSHIFT TBOIL TCRIT VCRIT ZCRIT ZCRITVIS ZMF ZMFVD`
- [large] Tracers are not modelled. `BCTRACER TBLKFGT TBLKFIW1 TBLKFIW2 TBLKFOT TBLKFTR1 TBLKFTR2 TBLKFX11 TBLKFX12 TBLKSGT TBLKSX11 TBLKSX12 TRACER TRACERS TRACITVD TRDIFGT TRDIFIW1 TVDPF2FB TVDPF4FB TVDPFDFB TVDPFGT1 TVDPFGT2 TVDPFHTO TVDPFS36 TVDPFSEA TVDPFTFB TVDPFWT1 TVDPFWT2 TVDPSGT1 TVDPSGT2 WTRACER`
- [medium] Diffusion and dispersion are not modelled. `DIFFAGAS DIFFAWAT DIFFC DIFFCGAS DIFFCOIL DIFFUSE DISPERC`
- [medium] Tracking the oil's API gravity is not supported. `API APIGROUP APIVD`
- [medium] Hydrogen and carbon dioxide solubility models are not supported. `CO2SOL H2SOL H2STORE TPSA`
- [medium] Gravity drainage is not supported. `GRAVDR`
- [medium] Directional saturation regions are not supported. `IMBNUMX IMBNUMY IMBNUMZ KRNUMX KRNUMY KRNUMZ`
- [medium] Its limits on dissolution and vaporization are not applied. `DRSDTCON DRSDTR VAPPARS`
- [medium] Closed wells are never tested for reopening. `WTEST`
- [small] A limit or multiplier on a well's connections or injection is not applied. `WINJCLN WINJDAM WINJFCNC WVFPDP WVFPEXP`
- [medium] The injected gas stream is not applied. `WELLSTRE WINJGAS`
- [medium] Well cycling is not applied. `WCYCLE`
- [large] Guide rates, efficiency factors and gas sales are not applied. `GCONSALE GCONSUMP GEFAC GUIDERAT WEFAC`
- [large] Group pressure maintenance is not applied. `GPMAINT`
- [large] Production networks are not supported. `BRANPROP GNETINJE GRUPNET NETBALAN NETWORK NODEPROP`
- [large] Master and slave reservoirs are not supported. `GRUPMAST GRUPSLAV SLAVES`
- [large] Gas lift optimization is not applied. `GLIFTLIM GLIFTOPT LIFTOPT WLIFTOPT`
- [large] User defined quantities are not evaluated, so what depends on them is not applied. `ASSIGN DEFINE UDQ UDQPARAM UDT UNITS UPDATE`
- [large] Conditional actions are not applied. `ACTIONG ACTIONW ACTIONX ENDACTIO PYACTION`
- [medium] Segment devices (inflow control and valves) are not applied. `WSEGAICD WSEGHEAT WSEGSICD WSEGVALV`
- [medium] Well trajectories are not applied. `COMPTRAJ WELTRAJ`
- [large] Satellite production and injection are not applied. `GSATINJE GSATPROD GSATPTAB`
- [large] The state is not read from a restart file, so a deck that restarts is refused when its initial state is made, unless the case gives its own. `RESTART SKIPREST`
- [medium] Hysteresis of water alternating gas injection is not supported. `WAGHYSTR`

## PARTIAL

- `ADDZCORN`: The depths are added to the box's corners, with the continuity flags at its sides. The top and bottom flag is not used.
- `AQUCON`: The vertical equilibrium fractions are not used.
- `COMPSEGS`: A range of cells is refused, and the penetration direction and thermal contact length are not used.
- `DRSDT`: Only the record in effect at the start of the run is used, and a later one is warned about when the case is loaded.
- `DRVDT`: Only the record in effect at the start of the run is used, and a later one is warned about when the case is loaded.
- `ENDSCALE`: End point scaling is used. The combination mode is not, and directional scaling (`DIRECT`) is refused when the case is loaded.
- `EQLOPTS`: `QUIESC` and `THPRES` are used. `IRREVERS` makes threshold pressures act in one direction, which is not done, and `MOBILE` has no effect.
- `GCONINJE`: Reinjection and voidage replacement targets and the response to the parent group are not used.
- `GCONPROD`: The exceed actions, subordinate application and reservoir fluid, calorific and linear combined targets are not used.
- `GECON`: The maximum number of open wells is not used.
- `NNC`: The cells and transmissibility are used. The saturation and pressure table numbers, diffusivity, vertical equilibrium faces and velocity dependent flow items are not.
- `NONNC`: Connections across faults are still created from the grid.
- `PINCH`: Only the thickness threshold is used. The gap mode, the largest empty gap, the pinch-out option and the `MULTZ` option are not.
- `ROCKCOMP`: Tabulated rock compaction is read as reversible. The other compaction options are not used.
- `ROCKOPTS`: The region array that selects the rock tables is used. The stress, storage and equilibration options are not.
- `SATOPTS`: `HYSTER` is used. `DIRECT`, `IRREVERS` and `SURFTENS` are read but change nothing.
- `SOURCE`: The enthalpy and temperature of the source are not used. The rate is the mass rate of the surface component, and a rate stays until it is stated again.
- `SPECGRID`: The number of cells is used. The number of reservoirs and the radial grid flag are not.
- `TUNING`: The time step sizes and growth, the cut after a failed step, the material balance tolerance, the Newton and linear iteration limits, the convergence targets and the pressure and saturation change limits are used, from the date of each TUNING. The remaining items are not.
- `WCONHIST`: The wet gas and natural gas liquid rates are not used.
- `WDFACCOR`: The coefficient of the correlation is taken from the permeability and porosity of each connection's cell and the thickness of the cell (that of the connection, its permeability thickness over the permeability of the cell, where the deck gave one), and it is added to the well's own `WDFAC` coefficient. The density and viscosity of the gas are held at the iterate in the derivative of the rate.
- `WECON`: The secondary limits, follow-on wells, limited quantity and the gas-liquid, liquid rate, temperature and reservoir fluid rate limits are not used.
- `WECONINJ`: The limit is the minimum rate of injection, and only that: the potential (`POTN`) is not used, and the well is shut when the rate falls below it.
- `WELDRAW`: The limit is applied to a producer's rate, as the drawdown averaged over its connections; a limit taken as the largest drawdown of the connections (`GRID_BLOCKS` MAX) is not supported, and one that also bounds the well's potential (`USE_LIMIT` YES) changes nothing, since no potential is computed.
- `WELSEGS`: The segment tree is used, but the pressure drop model, flow model, diameters, roughness, areas and volumes have no effect.
- `WELSPECS`: The auto-shut behaviour, density calculation and well model are not used.
- `WGRUPCON`: The group control availability, guide rate phase and scaling factor are not used.
- `WINJMULT`: The pressure of a whole well (`WREV`) is taken as the mean of its connections' pressures.

## HARMLESS

- It selects output files or their format, which does not change the results. `ALLNNC DATUM DEBUG ECHO FILLEPS FIPABC FIPABCDE FIPRE2 FIPZON FMTIN FMTOUT GRIDFILE INIT MESSAGES MLINEARS MSGFILE MULTOUT NOECHO NOINSPEC NORSSPEC PERFORMA RPTGRID RPTGRIDL RPTONLY RPTONLYO RPTPROPS RPTRST RPTSCHED RPTSOL RUNSUM SAVE UNIFIN UNIFOUT WRFTPLT`
- It only sets how much space the deck's tables and lists take, which does not change the results. `ACTDIMS AQUDIMS DTABDIMS EQLDIMS FAULTDIM GRIDOPTS PIMTDIMS REGDIMS SMRYDIMS TABDIMS UDADIMS UDQDIMS UDTDIMS VFPIDIMS VFPPDIMS WELLDIMS WSEGDIMS`
- It tunes numerical methods, so the run's own settings apply. `AIM CPR EXTRAPMS FULLIMP NEXTSTEP NSTACK NUPCOL PARALLEL TUNINGDP WSEGITER ZIPPY2`
- It selects the transmissibility calculation that is used anyway. `NEWTRAN`
- It sets pressure averaging for well block pressures, which are not reported. `WPAVE`
- It names directories for includes, which fail on their own if they are not found. `PATHS`
- It marks the end of the deck. `END`
- It sets the injection temperature, which does not matter as the run is isothermal. `WTEMP`
- It only orders the connections of a well for reporting. `COMPLUMP COMPORD`
- It is an option or array that a report lists on a line of its own, and only chooses what is written. `AMF BLACKOIL DEN DENG DENO DENW FILEUNIT FIPAQU FIPAREAS FIPLAYER PSAT VELOCITY VGAS VISC VMF VOIL VWAT XMF YMF`

## PARTIAL items (reported only when the deck sets them; CRITICAL ones stop a `high` load)

- `ADDZCORN`: top_bottom_flag (partial)
- `AQUCON`: vertical_equilibrium_fraction (partial), vertical_equilibrium_pressure_fraction (partial)
- `COMPSEGS`: penetration_direction (harmless), thermal_contact_length (harmless)
- `DRSDT`: schedule_time (partial)
- `DRVDT`: schedule_time (partial)
- `ENDSCALE`: directional (critical), combination_mode (partial)
- `EQLOPTS`: IRREVERS (critical), MOBILE (partial)
- `GCONINJE`: reinjection_fraction (partial), voidage_replacement_fraction (partial), respond_to_parent (partial), reinjection_group (partial), voidage_replacement_group (partial)
- `GCONPROD`: exceed_action (partial), apply_to_subordinates (partial), water_exceed_action (partial), gas_exceed_action (partial), liquid_exceed_action (partial), reservoir_fluid_target (partial), reservoir_volume_balance_fraction (partial), calorific_target (partial), linear_combined_target (partial), linear_combined_exceed_action (partial)
- `GECON`: max_open_wells (partial)
- `NNC`: first_cell_saturation_table (partial), second_cell_saturation_table (partial), first_cell_pressure_table (partial), second_cell_pressure_table (partial), first_cell_vertical_equilibrium_face (partial), second_cell_vertical_equilibrium_face (partial), velocity_dependent_flow_area (partial), velocity_dependent_flow_permeability (partial), diffusivity (harmless), simulator_dependent_item (harmless)
- `PINCH`: gap_mode (partial), max_empty_gap (partial), pinchout_option (partial), multz_option (partial)
- `ROCKOPTS`: stress_option (partial), store_option (partial), equilibration_option (partial)
- `SATOPTS`: DIRECT (critical), SURFTENS (critical), IRREVERS (partial)
- `SOURCE`: enthalpy (harmless), temperature (harmless)
- `SPECGRID`: numres (partial), gflag (partial)
- `TUNING`: every item except convergence_failure_cut_factor, initial_time_step, maximum_linear_iterations, maximum_material_balance_error, maximum_newton_iterations, maximum_nonlinear_convergence_error, maximum_pressure_change_per_time_step, maximum_saturation_change_per_time_step, maximum_time_step, maximum_time_step_increase_factor, minimum_newton_iterations, minimum_time_step, target_material_balance_error, target_nonlinear_convergence_error (partial).
- `WCONHIST`: wet_gas_rate (partial), natural_gas_liquid_rate (partial)
- `WECON`: follow_on_well (partial), limited_quantity (partial), second_max_water_cut (partial), second_water_cut_workover_action (partial), max_gas_liquid_ratio (partial), min_liquid_production_rate (partial), max_temperature (partial), min_reservoir_fluid_rate (partial)
- `WECONINJ`: limited_quantity (partial)
- `WELDRAW`: use_limit (harmless), grid_blocks (partial)
- `WELSPECS`: auto_shut (partial), density_calculation_method (partial), well_model (partial), frontsim_item_1 (harmless), frontsim_item_2 (harmless), polymer_table_number (harmless)
- `WGRUPCON`: available_for_group_control (partial), guide_rate_phase (partial), scaling_factor (partial)

## Section overrides

- `MULTX` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.
- `MULTX-` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.
- `MULTY` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.
- `MULTY-` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.
- `MULTZ` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.
- `MULTZ-` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.
- `MULTFLT` in `SCHEDULE`: critical. In the schedule it is applied from the start of the run, not at its date, so the multipliers are wrong until then.

## SUPPORTED with a note

- `EDITNNC`: The multiplier of the diffusivity is outside the model and is not used.
- `EDITNNCR`: The diffusivity is outside the model and is not used. The region multiplier applies once to the replaced value, where the reference applies it twice.
- `FLUXNUM`: It is used only as the region array of `MULTREGT` records that name `F`; no flow between regions is reported.
- `AQUCT`: The initial salt concentration is outside the model and is not used.
- `EQUIL`: The compositional items and the option for initializing the gas phase are outside the model and are not used.
- `STONE`: Selects Stone's second model, as `STONE2` does. A `mixing_rule` passed to `load_case` overrides it.
- `STONE1`: Selects Stone's first model, with the exponent `STONE1EX` gives. A `mixing_rule` passed to `load_case` overrides it.
- `STONE1EX`: The exponent applies with `STONE1`, and is ignored by another model. It is refused for a deck with hysteresis.
- `STONE2`: Selects Stone's second model. A `mixing_rule` passed to `load_case` overrides it.
- `WCONINJE`: The steam ratios are outside the model and are not used.

## SUPPORTED

AAQP AAQR ENDSKIP SKIP SKIP100 SKIP300 AAQT ACTNUM ADD ADDREG ANQP ANQR ANQT AQUANCON AQUFET AQUFETP AQUFLUX
AQUNUM AQUTAB BGKR BGSAT BOKR BOSAT BOX BPORV BPR BPRESSUR BRS BRV BSGAS BSOIL BSWAT BWKR BWSAT CO2STOR
CO2STORE COMPDAT COORD COPY COPYREG CSKIN DATES DENSITY DIMENS DISGAS DISGASW DX DXV DY DYV DZ DZV EDIT EHYSTR
ENDBOX EQLNUM EQUALREG EQUALS FAULTS FGIP FGIPG FGIPL FGIR FGIT FBHPDEF FGOR FGPR FGPT FIELD FIPNUM FLPR FOIP
FOIPG FOIPL FOIR FOIT FOPR FOPT FPORV FPR FPRH FPRP FWCT FWIP FWIPG FWIPL FWIR FWIT FWPR FWPT GAS GASWAT
GDORIENT GRAVITY GRID GRIDUNIT GRUPTREE IKRG IKRGR IKRO IKRORG IKRORW IKRW IKRWR IMBNUM IPCG IPCW ISGCR ISGL
ISGLPC ISGU ISOGCR ISOWCR ISWCR ISWL ISWLPC ISWU JFUNC KRG KRGR KRO KRORG KRORW KRW KRWR LAB MAPAXES MAPUNITS
MAXVALUE METRIC MINPORV MINPV MINPVV MINVALUE MULTFLT MULTIPLY MULTNUM MULTIREG MULTPV MULTREGT MULTX MULTX-
MULTY MULTY- MULTZ MULTZ- NEWTON NOSIM NTG OIL OPERATE OPERATER OPERNUM PBVD PCG PCW PDVD PERMX PERMY PERMZ
PINCHOUT PORO PORV PRESSURE PROPS PVCDO PVCO PVDG PVDO PVTG PVTGW PVTNUM PVTO PVTW REGIONS RGFR RGFT RGFTG RGFTL RGIP RGIPG RGIPL
ROCK ROCKNUM ROCKTAB ROFR ROFT ROFTG ROFTL ROIP ROIPG ROIPL RPORV RPR RPRH RPRP RS RSVD RSW RTEMP RTEMPVD RUNSPEC RV RVVD RVW RVWVD
RWFR RWFT RWIP RWIPG RWIPL SALINITY SATNUM SCALECRS SCHEDULE SGAS SGCR SGFN SGL SGLPC SGOF SGOFLET SGU SGWFN SLGOF SOF2
SOF3 SOGCR SOIL SOLUTION SOWCR START STCOND SUMMARY SWAT SWATINIT SWCON SWCR SWCRIT SWFN SWL SWLPC SWOF
SWOFLET SWU TEMPVD THPRES TIMESTEP TITLE TOPS TRANX TRANY TRANZ TSTEP VAPOIL VAPWAT VFPINJ VFPPROD WATER WBHP
WCONINJH WCONPROD WDFAC WELOPEN WELPI WELTARG WGIR WGIT WGOR WGPR WGPT WLIFT WLIST WLPR WOIR WOIT WOPR WOPT
WPIMULT WTHP WTMULT WWCT WWIR WWIT WWPR WWPT ZCORN
