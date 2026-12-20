"""Shared scalar, integer, and array input validation helpers for rheocomplex."""

from __future__ import annotations

import math

import numpy as np


def as_real_float(
    val,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
) -> float:
    """Convert ``val`` to a finite Python ``float``, rejecting booleans, complex values, and NaN/Inf."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool")
    if isinstance(val, (complex, np.complexfloating)):
        raise TypeError(f"{name} must be a real number, not complex")
    arr = np.asarray(val)
    if arr.ndim != 0 or arr.dtype.kind in ("b", "c", "O", "U", "S"):
        if arr.ndim != 0:
            raise ValueError(f"{name} must be a scalar real number")
        raise TypeError(f"{name} must be a real number")
    out = float(arr)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if positive and out <= 0.0:
        raise ValueError(f"{name} must be positive (> 0), got {out}")
    if non_negative and out < 0.0:
        raise ValueError(f"{name} must be non-negative (>= 0), got {out}")
    return out


def as_int_param(val, name: str, *, min_value: int | None = None) -> int:
    """Convert ``val`` to a Python ``int``, rejecting booleans and non-integers."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    out = int(val)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def as_real_array(
    val,
    name: str,
    *,
    positive: bool = False,
    non_negative: bool = False,
    allow_empty: bool = True,
) -> np.ndarray:
    """Convert ``val`` to a finite ``float64`` NumPy array, rejecting booleans and complex inputs."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must contain real numbers, not bool")
    if isinstance(val, (complex, np.complexfloating)):
        raise TypeError(f"{name} must contain real numbers, not complex")
    raw = np.asarray(val)
    if raw.dtype.kind == "b":
        raise TypeError(f"{name} must contain real numbers, not bool")
    if raw.dtype.kind == "c":
        raise TypeError(f"{name} must contain real numbers, not complex")
    arr = np.asarray(raw, dtype=float)
    if not allow_empty and arr.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if arr.size > 0 and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite real values")
    if positive and arr.size > 0 and np.any(arr <= 0.0):
        raise ValueError(f"{name} must be positive (> 0)")
    if non_negative and arr.size > 0 and np.any(arr < 0.0):
        raise ValueError(f"{name} must be non-negative (>= 0)")
    return arr
