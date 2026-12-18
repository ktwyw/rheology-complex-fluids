"""Rheology of Complex Fluids by Computing: a small NumPy package under an open book of executed notebooks.

The core needs NumPy only.  SciPy is used in :mod:`rheocomplex.reference` (independent
checks) and Matplotlib only in :mod:`rheocomplex.plotting`.
"""

from . import einstein, gap, jeffery, spheroid_stress, drops, forces, hardspheres, packing, colloids, flocs, coils, chains, reptation, blends, temperature, sample

__version__ = "1.0.0"

__all__ = ["einstein", "gap", "jeffery", "spheroid_stress", "drops", "forces", "hardspheres", "packing", "colloids", "flocs", "coils", "chains", "reptation", "blends", "temperature", "sample", "__version__"]
