# legacy — `simulation.old/` and `solvers.old/` (≈45k lines, NOT imported by live code)

Previous Cartesian-grid, `ModelAnalyst`-era implementation, kept as the reference to port from for the **solver kernel (not started)**. Only `scripts/keyword_map.py` mentions them (as excluded paths). Don't extend them; when porting, move the concept into the new packages and delete the old file.
## solvers.old/
- `base.py` (1376L): `Solution` result of a solve substep, `CachedPreconditionerFactory` (new copy lives in `simulation/linear_solvers.py`).
- `implicit/pressure.py` (1781L) `ImplicitPressureSolution`; `implicit/transport.py` (3293L) implicit saturation Newton solve (`ImplicitSaturationSolution`, `NewtonConvergenceInfo`); `implicit/linesearch.py` cubic (Moré–Thuente-style) line search.
- `explicit/transport.py` (2190L), `explicit/miscible.py` (1576L): explicit saturation + Todd-Longstaff miscible (CFL meta, flux meta, volume meta); `rates.py` (601L, rate computations; not inspected).
- Original scheme: IMPES-ish pressure (implicit) + saturation transport (explicit or implicit Newton), now to be replaced by a **fully implicit** kernel.
## simulation.old/
`simulate.py` (2328L: `Run`, `StepResult`, main loop), `config.py` (`Config`), `timing.py` (→ `timestep/control.py`), `states.py` (`ModelState`, `RatesInfo`), `streams.py` (→ `serde/stream.py`), `monitoring.py` (`Monitor`, `RunStats`, `StepDiagnostics`), `analyses.py` (4392L: volumetrics, material balance (Havlena–Odeh), sweep efficiency, decline curves, front analysis — planned "post-simulation analysis"), `validation.py` (→ `validation.py`), `initialization.py` (zero-flow cold-start check), `material_balance.py`, `updates.py`, `cells.py`.
