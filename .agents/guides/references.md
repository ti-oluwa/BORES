# How BORES cites its sources

Reservoir simulation is built on published methods, correlations and tables. A reader must be able
to see where each one comes from and check it. Add a reference whenever you write or change code
that implements any of these.

## What needs a reference

- A correlation (PVT, viscosity, compressibility, surface tension, wellbore flow).
- A model or curve (relative permeability, capillary pressure, hysteresis, end-point scaling).
- A numerical method (Newton and its safeguards, linear solvers, preconditioners, upwinding, time
  step control, CPR, ILU).
- A physical or engineering formulation (black-oil equations, aquifer models, well models,
  equilibration, transmissibility, unit conversions that come from a standard).
- A table of constants or tabulated functions (influence functions, standard conditions).
- A choice that follows a reference simulator's documented behaviour. Say what the behaviour is.
  Do not name another simulator as a reason for a default.

Plain arithmetic, a textbook identity and our own design need none.

## Where it goes

- Module docstring: a `References` list for the main sources of the module.
- Function or class docstring: a `References` line when that one function implements a specific
  equation or correlation, with the equation number or table when you know it.
- A short comment at the line, where a constant, coefficient or special case comes from a source.
- Never only in a commit message or a plan.

Format, one source per line, in this order: authors, year, title, venue and volume, pages or
equation. Example:

    References:
        Standing, M. B. (1947). A pressure-volume-temperature correlation for mixtures of
        California oils and gases. Drilling and Production Practice, API, 275-287.

## The rules that keep it honest

- Cite only a source you are sure exists and says this. If you are not sure of a detail (year,
  page, equation number), leave that detail out and write `(to verify)` after the entry. Never
  invent a citation, a page or an equation number.
- Name the method even when you cannot cite it, for example "Baker's linear rule for three-phase
  oil relative permeability", so a reader can search for it.
- A change from the published form (a clamp, a smoothing, a different unit) is stated next to the
  reference: what the paper says, and what the code does differently and why.
- Code in a file with `@njit` kernels: editing the file makes numba recompile its cache (up to
  tens of minutes for the wells kernels). Add references to such files together, in one commit,
  and say so in the commit message.
- Licences: facts, equations and short citations are fine. Do not paste code or long text from a
  GPL or AGPL source, and do not translate it line by line.

## Where the list of what is covered lives

`.agents/codemap/references.md` lists the sources by package, so an audit starts there. Update it
in the same change when you add a reference.
