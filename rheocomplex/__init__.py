"""Rheology of Complex Fluids by Computing: a small NumPy package under an open book of executed notebooks.

The core needs NumPy only.  SciPy is used in :mod:`rheocomplex.reference` (independent
checks) and Matplotlib only in :mod:`rheocomplex.plotting`.
"""

from __future__ import annotations

import importlib

from . import (
    blends,
    chains,
    coils,
    colloids,
    drops,
    einstein,
    flocs,
    forces,
    gap,
    hardspheres,
    jeffery,
    packing,
    reptation,
    sample,
    spheroid_stress,
    temperature,
)

__version__ = "1.1.0"

_LAZY_SUBMODULES = frozenset({"plotting", "reference"})


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "__version__",
    "blends",
    "chains",
    "coils",
    "colloids",
    "drops",
    "einstein",
    "flocs",
    "forces",
    "gap",
    "hardspheres",
    "jeffery",
    "packing",
    "reptation",
    "sample",
    "spheroid_stress",
    "temperature",
]
