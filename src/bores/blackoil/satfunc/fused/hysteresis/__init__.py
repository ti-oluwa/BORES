"""
The hysteresis backend: the relative permeability tables with saturation history, read through
the same packed curves and chunked readers as the tabular tables.

- `carlson`: `CarlsonRelPermTable`, in one chunk loop, as the translation of a cell's saturation
  depends on its reversal alone.
- `killough`: `KilloughRelPermTable`, in stages over the region, running the table's own scan
  kernels on curves read by the chunked readers.
- `blended`: `BlendedKilloughRelPermTable`, with Land's trapping run on the whole region.

Capillary pressure is read by the capillary pressure backends, whatever the relative permeability table is.
"""
