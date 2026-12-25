"""
Analytic aquifer boundary conditions.

References:
    Carter, R. D. and Tracy, G. W. (1960). An improved method for calculating water influx.
        Transactions of the AIME 219, 415-417.
    Fetkovich, M. J. (1971). A simplified approach to water influx calculations - finite aquifer
        systems. Journal of Petroleum Technology 23(7), 814-828.
    van Everdingen, A. F. and Hurst, W. (1949). The application of the Laplace transformation to
        flow problems in reservoirs. Transactions of the AIME 186, 305-324.
    Klins, M. A., Bouchard, A. J. and Cable, C. L. (1988). A polynomial approach to the van
        Everdingen-Hurst dimensionless variables for water encroachment. SPE Reservoir Engineering
        3(1), 320-326 (to verify pages).
    Edwardson, M. J., Girner, H. M., Parkison, H. R., Williams, C. D. and Matthews, C. S. (1962).
        Calculation of formation temperature disturbances caused by mud circulation. Journal of
        Petroleum Technology 14(4), 416-426 (to verify that this is the source of the pD fit).
    Ahmed, T. (2010). Reservoir Engineering Handbook, 4th ed. Gulf Professional Publishing,
        Burlington.

Where the code differs from the published form: a Carter-Tracy aquifer may be given an influence
table (`AQUTAB`), which replaces the dimensionless pressure function; the bounded form uses a
Bessel-root series for the finite-aquifer pD of van Everdingen and Hurst. The polynomial fits of
the infinite aquifer pD are cited next to the functions in `carter_tracy.py`.
"""

from bores.reservoir.boundary.aquifers.carter_tracy import CarterTracyAquifer
from bores.reservoir.boundary.aquifers.fetkovich import FetkovichAquifer

__all__ = ["CarterTracyAquifer", "FetkovichAquifer"]
