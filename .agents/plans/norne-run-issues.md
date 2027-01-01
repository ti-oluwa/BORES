# Norne: remaining issues, evidence and fix plan

Measured on an export of HEAD `28cf75fe`, with prototype changes in a second export. Every run was
under the 6 GB cap. The reference is the `flow` 2026.04 output in `data/norne`. Tracers and other
unsupported features are left out.

## Where the run stands

| | owner's run | HEAD, to day 1141 | F1+F2, to day 3312 | flow |
|---|---|---|---|---|
| steps / cuts | 1434 / 218 | 703 / 105 | 590 / 40 | 354 / 0 |
| linear failures | 19 | 43 | 0 | 0 |
| wall time | 35 min | about 10 min | 11.3 min | 5.9 min (2 threads) |

F1 and F2 were measured together, not one by one. In the window day 201 to 602 they take 179 s to
57 s and 20 cuts to 2. Field values up to day 907 move by about 1%.

F1+F2 make the run fast. They do not make it right: F3 to F5 do that, and F3 makes the run harder
until F4 is in (see "Not finished").

## Fixes, in order

### F1. Linear failures: a full-of-water cell tagged as undersaturated gas

All 16 failing systems examined hold rows with tag `UNDERSATURATED_GAS` and `Sw` exactly 1. With no
gas the `Rv` column is zero, so the diagonal block is singular. CPR, `bicgstab`, `fgmres` and `gcrot`
all stall on those rows, with corrections up to 1e12 and more. Raising the limit from 40 to 250
iterations does not help, nor does a 64-bit basis.

"Reported convergence but residual 0.0499" is not a bug in `fgmres`. Its estimate loses accuracy on a
singular system, and the check on the true residual rightly refuses the answer.

In `solvers/unknowns/variables.py`, `apply_variable_switching`, test the room that is left as well as
the saturation asked for:

```python
if (
    allow_undersaturated_gas
    and unlocked
    and unknown > oil_presence_saturation
    and 1.0 - water > oil_presence_saturation
):
    tags[row] = UNDERSATURATED_GAS
```

Safety net, not tested: when every solver misses the tolerance but the best true residual is below
1e-2 (what flow accepts), use that answer. Several failures had reached 1.2e-3 to 3.5e-3.

### F2. Crawling Newton: the chop at a ratio's edge holds back the whole row

Of 89 non-linear cuts up to day 1141, 77 failed on gas CNV with mass balance fine, mostly one cell
creeping by about 2% an iteration. Cell 2694 was asked for 0.317 bar and given 0.0099: the chop at the
`Rv` edge scales pressure and water too, and the edge moves with pressure.

In `apply_newton_update`, in the `row_tag != SATURATED` branch, keep a `ratio_fraction` (1.0 at the
start of each row) instead of lowering `fraction`, and use it only for the ratio:

```python
ratio_fraction = (edge - start) / raw
...
change_ratio = min(step, relaxation * ratio_fraction) * update[row, switch_column]
```

### F3. Wells lost for good: same-date `WELOPEN` and `COMPDAT` run in the wrong order

This is the main cause of the wrong results. The deck writes `WELOPEN 'X' 'SHUT' 0 0 0` and, below it on
the same date, `COMPDAT` records that open the new connections. We always run `COMPDAT` first and
`WELOPEN` after it, so the new connections are shut too, and a later `WCONINJE` or `WCONHIST` cannot
open them. B-1H, C-2H, C-4H, E-3H and F-3H stop for good (also B-3H and E-4AH have the same pattern).

Commit `d47aeb4c` (zeros act on connections) is right and must stay: flow prints "All completions in
well C-4H is shut" for these records, and the wells come back only through `COMPDAT`.

Fix: in `load_well_schedule` (`wells/deck.py`), run same-date `COMPDAT` and `WELOPEN` in deck order.
The prototype only moved `COMPDAT` after everything else on its date, which is enough for Norne but is
not general. The docstring states the fixed order and needs changing. Add a test with both orders.

Measured with F1, F2, F3 and F4 (flow / before F3 / after):

| day | FPR bar | FGIR sm3/d | FWIT sm3 |
|---|---|---|---|
| 596 | 239.5 / 232.7 / 240.4 | 4.587e6 / 0 / 4.587e6 | 2.538e6 / 2.43e6 / 2.50e6 |
| 907 | 243.0 / 229.8 / 247.5 | 3.427e6 / 3.427e6 / 3.427e6 | 1.037e7 / 0.669e7 / 1.021e7 |
| 1302 | 248.8 / 220.8 / 258.9 | 3.109e6 / 3.109e6 / 3.109e6 | 2.498e7 / 1.354e7 / 2.482e7 |
| 1802 | 256.2 / 205.0 / 262.6 | 0 / 0 / -1.0e4 | 4.649e7 / 2.557e7 / 4.503e7 |

By day 1803 every injector's cumulative equals flow's to three digits, except C-1H.

### F4. An injector draws its injected phase out of cells that hold none

A connection of an injector whose cell is above the wellbore pressure "takes back the phase it injects
and no other, with the total mobility of the cell". C-4H (gas) has a connection in (12,35,20), which is
full of water. It took gas that is not there, no Newton update could balance the cell, and the run
stopped at day 543 at the minimum step size. HEAD hides this because F3 had shut C-4H.

Fix tested: a reversed injector connection uses the cell's own mobility of the injected phase, in the
rate (`accumulate_rates`, `wells/runtime/workspace.py`) and in the derivative
(`wells/resolution/derivatives/connections.py`, the `elif allows_crossflow` branch). Giving it zero flow
instead was also tried and is worse: the connection switches on and off and the run stops at day 696.
The full form is to draw every phase of the cell at its own mobility, as a producer does. Not tested.

### F5. Decks with hysteresis silently get another three-phase oil rule

`satfunc/regions.py` gives a deck without `STONE1`/`STONE2` the `eclipse_rule`, except when it has
hysteresis: then it takes `baker_linear_rule`, "which the tables with hysteresis cannot read yet".
Nothing tells the user. At equal saturations, oil mobility in cells that hold gas is 1.37 times as high
(median; up to 2 times), in cells that never reversed as well.

Three runs from day 0 with F1 to F4 in place separate the rule from hysteresis itself:

| | flow | hysteresis + Baker (today) | no hysteresis + Baker | no hysteresis + eclipse rule |
|---|---|---|---|---|
| water rate, day 152 | 22.7 | 15.4 | 15.4 | 19.8 |
| water rate, day 297 | 62.1 | 34.3 | 34.0 | 49.9 |
| water rate, day 541 | 761 | 459 | 452 | 655 |
| C-1H BHP, day 541 | 487 | 600 (limit) | 497 | 505 |
| cuts to day 602 | | 4 | 2 | 2 |

The rule accounts for most of the missing water: with the right one, water is 80 to 87% of flow's on these days
instead of 55 to 68%. The eclipse rule together with hysteresis could not be run, as the code refuses it.

Fix: let the Carlson and Killough tables, and their fused kernels (`fused/hysteresis/carlson.py` and
`common.py`, which refuse `ECLIPSE_RULE`), read the two oil curves at the oil saturation. Until then,
log a warning at load. Water and oil curves themselves were checked and equal the deck's.

### F6. Gas hysteresis makes water injector C-1H too hard to inject into

40 cuts are left after F1 and F2. The worst are cells 38091 and 39400 of C-1H, with the well's
active limit changing at every iteration. Flow needs 487 to 527 bar for rates at which we reach the 600
bar limit, so the well should not be at a limit at all. This also stops the run at day 1874.

What is known: BHP is within 5 bar of flow's until C-1H injects gas. Connections, well indices and the
water curve agree with the deck. With hysteresis off the excess is gone (table above), with either oil
rule. `SATNUM` and `IMBNUM` here differ only in the critical gas saturation (0.03 and 0.22), so the
fault is in how gas is scanned. The exact line is not found. Next step: compare our Carlson gas curve
with a small gas-then-water injection case run in `flow` (`/usr/local/bin/flow` is installed).

As a safeguard, hold the choice of limit after two or three flips in a step, as is done for upwind
directions. Not tested.

### F7. Smaller items

1. Failed linear solves are booked as "Convergence check". To day 1141 they were 76.8 of 80 s, and the check
   itself 1.9 s. In `solvers/newton/newton.py`, reset `mark` after a failed solve, before `finish`. F1
   removes nearly all of the time itself.
2. The final panel is right: the step was accepted by the relaxed rule (CNV up to 0.1, from the deck's
   `TUNING`, over at most 3% of the pore volume). 449 of 590 accepted steps pass that way, over at most
   0.15% of the pore volume, with mass balance within 1e-7. Show it as "relaxed" with the limit in use.
3. Warnings print twice because `load_case` validates and `run_case` validates again
   (`simulation/case/run.py`). Skip the second pass for an unchanged case, or log only new findings.
4. The 10 cells with free gas above the bubble point lie just above the gas-oil contact. They keep the
   `Rs` of the datum (120.25) where flow takes the saturated value (120.9). Use the saturated `Rs`
   wherever free gas is present.
5. `SWATINIT` not honoured in 57,943 cells is expected at and below the free water level. Water in place
   equals flow's to 2e-6.
6. Volumes near 1e-6 for wells that never flowed are solver residue of a zero target. Report zero.
   Done: rates at or below 1e-8 add nothing to a well's volumes.
7. Two gas cells above the PVT table (594 bar): cells near injectors held at 600 bar. Probably goes with F5
   and F6; not checked.
   No cell left the table in a run to day 602 after F5 and F6; later days are not checked.

## Results against flow

With HEAD's schedule order: pressure about 80 bar low by day 2582, oil 7% low and water 10 times low in total
at day 2002, water injected 44% low.

With F1 to F4, at day 1802: pressure +6 bar, oil total +8%, gas total -1%, water injected -3%, water
produced 2.6 times low. F5 explains most of the water, and is likely to lower the oil excess too.

Unsupported items are not needed to explain the gaps so far. `WTEST` appears only in 2006, past the
comparison. `NETBALAN` has no network to act on. `VAPPARS` changes `Rs` and `Rv` and may explain a small
part; it was not tested.

## Tolerances

With flow's own CNV tolerances (0.01, and 1 over 3% of pore volume), 82 of 89 non-linear cuts on HEAD would have
passed, and accepted iterations to day 1141 would fall from 1974 to 1168. This was counted from the logged
iterations, not run. The deck's `TUNING` asks for the tighter values, and flow ignores it by default. Keep
the deck's values, and offer the looser ones as an option.

## Not finished

- No run with F3 has reached the end. With F1 to F4 it goes from day 400 to day 1874 (322 steps, 29 cuts,
  530 s) and stops there at the minimum step size, on C-1H (F6). Put F5 and F6 in before judging the full
  schedule. **Do not ship F3 without F4**, or the deck stops at day 543.
- A step refused at the minimum step size ends the run. Consider accepting it with a warning when mass
  balance holds and only CNV fails.
- F1 and F2 apart, the accept-at-1e-2 fallback, and the limit hold have not been measured.

## Attend later

**Norne fails at step 0 on HEAD (3797cad6 / a81b8fbb).** Symptom: every step down to the minimum
size is refused with `LINEAR_SOLVE`: "bicgstab with cpr could not factor the coarsest level of the
multigrid hierarchy; gcrot with block_ilu0 produced a value that is not finite after 0 iterations".
CNV at iteration 0 is finite (about 0.1). Before this the run reached day 2828. Suspect, not
confirmed: f9c32705 (three-point end-point scaling where the table's middle is one of its ends),
for example a zero or non-finite derivative. To confirm, run step 0 with and without that commit's
change to `blackoil/satfunc/scaling/common.py`.
