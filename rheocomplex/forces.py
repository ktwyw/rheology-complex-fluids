"""Chapter 6: forces between colloidal particles.  Dispersion (Hamaker) attraction between spheres, the electric
double layer from the Poisson-Boltzmann equation between plates and the Derjaguin approximation, their sum (DLVO),
the stability ratio, the critical coagulation concentration, and a mixing model of steric repulsion.  NumPy only.
SI units; potentials in volts, energies in joules unless stated."""

from functools import lru_cache

import numpy as np

from ._validation import as_real_array, as_real_float

__all__ = ["E_CHARGE", "EPS0", "KB", "N_AVOGADRO", "T_ROOM", "EPS_WATER", "thermal_voltage", "kappa", "debye_length",
           "effective_hamaker", "hamaker_spheres", "hamaker_near", "hamaker_far", "pb_gap_from_midplane", "pb_midplane",
           "pb_pressure", "pb_sphere_integral", "double_layer_pb", "double_layer_thin", "double_layer_thick",
           "double_layer_weak_overlap", "dlvo", "barrier", "stability_ratio", "critical_coagulation_concentration",
           "steric_mixing", "peclet", "force_groups"]

E_CHARGE = 1.602176634e-19      # C
EPS0 = 8.8541878128e-12         # F/m
KB = 1.380649e-23               # J/K
N_AVOGADRO = 6.02214076e23      # 1/mol
T_ROOM = 298.15                 # K (assumed)
EPS_WATER = 78.5                # relative permittivity of water at 25 C (assumed)


def thermal_voltage(T=T_ROOM, z=1):
    """k_B T / (z e), 25.7 mV for z = 1 at 298.15 K."""
    T_v = as_real_float(T, "T", positive=True)
    z_v = as_real_float(z, "z", positive=True)
    return KB * T_v / (z_v * E_CHARGE)


def kappa(c_molar, z=1, eps_r=EPS_WATER, T=T_ROOM):
    """Debye-Hueckel constant (1/m) of a symmetric z:z electrolyte of concentration c_molar (mol/L):
    kappa^2 = 2 n z^2 e^2 / (eps k_B T), n the number of ions of one sign per volume."""
    c_arr = as_real_array(c_molar, "c_molar", positive=True)
    z_v = as_real_float(z, "z", positive=True)
    eps_v = as_real_float(eps_r, "eps_r", positive=True)
    T_v = as_real_float(T, "T", positive=True)
    n = c_arr * 1e3 * N_AVOGADRO
    out = np.sqrt(2.0 * n * (z_v * E_CHARGE) ** 2 / (eps_v * EPS0 * KB * T_v))
    return float(out) if np.ndim(c_molar) == 0 else out


def debye_length(c_molar, z=1, eps_r=EPS_WATER, T=T_ROOM):
    """1 / kappa in metres."""
    return 1.0 / kappa(c_molar, z, eps_r, T)


def effective_hamaker(A_particle, A_medium):
    """Hamaker constant of two bodies of the material 'particle' across the medium (combining relation):
    (sqrt(A_p) - sqrt(A_m))^2."""
    return (np.sqrt(A_particle) - np.sqrt(A_medium)) ** 2


def _trapezoid(y, x):
    """Trapezoidal integration along the last axis, compatible with NumPy 1.24-2.x."""
    y = np.asarray(y, float)
    x = np.asarray(x, float)
    return np.sum(0.5 * (y[..., 1:] + y[..., :-1]) * np.diff(x), axis=-1)


def hamaker_spheres(H, a, A):
    """Dispersion energy of two equal spheres of radius a at the surface separation H (Hamaker 1937), without
    retardation: -(A/6) [2a^2/(R^2 - 4a^2) + 2a^2/R^2 + ln(1 - 4a^2/R^2)], R = 2a + H."""
    H_in = H
    H = np.asarray(H, float)
    if np.any(H <= 0) or a <= 0:
        raise ValueError("H and a must be positive")
    s = 4.0 * a**2 / (2.0 * a + H) ** 2
    n = np.arange(3, 15, dtype=float)
    s_small = np.where(s < 1e-2, s, 0.0)
    series = -(A / 6.0) * s**3 * np.sum(((n - 2.0) / (2.0 * n)) * s_small[..., None] ** (n - 3.0), axis=-1)
    s_safe = np.where(s < 1e-2, 0.5, s)
    one_minus_s = H * (4.0 * a + H) / (2.0 * a + H) ** 2
    one_minus_safe = np.where(s < 1e-2, 0.5, one_minus_s)
    exact = -(A / 6.0) * (0.5 * s_safe / one_minus_safe + 0.5 * s_safe + np.log(one_minus_safe))
    out = np.where(s < 1e-2, series, exact)
    return float(out) if np.ndim(H_in) == 0 else out


def hamaker_near(H, a, A):
    """Limit H << a: -A a / (12 H)."""
    return -A * a / (12 * np.asarray(H, float))


def hamaker_far(H, a, A):
    """Limit H >> a: -(16/9) A (a/R)^6."""
    return -16 / 9 * A * (a / (2 * a + np.asarray(H, float))) ** 6


@lru_cache(maxsize=8)
def _gauss01(n):
    """Gauss-Legendre nodes and weights on (0, 1)."""
    s, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (s + 1), 0.5 * w


def pb_gap_from_midplane(y0, ym, n=400):
    """Gap kappa h between two plates of reduced potential y0 = z e psi0 / k_B T when the reduced potential in the
    mid-plane is ym (0 < ym < y0; scalar or array), from the first integral of the Poisson-Boltzmann equation
    y'' = sinh y:  kappa h / 2 = integral from ym to y0 of dy / sqrt(2 (cosh y - cosh ym))."""
    ym = np.asarray(ym, float)
    if np.any(ym <= 0) or np.any(ym >= y0):
        raise ValueError("need 0 < ym < y0")
    s, w = _gauss01(n)
    d = (y0 - ym)[..., None]
    dy = d * s**2                                                  # y - ym: the substitution removes the singularity
    # cosh y - cosh ym = 2 sinh(ym + dy/2) sinh(dy/2), accurate for small differences
    den = np.sqrt(4 * np.sinh(ym[..., None] + 0.5 * dy) * np.sinh(0.5 * dy))
    return 2 * np.sum(w * 2 * d * s / den, axis=-1)


def pb_midplane(y0, kh):
    """Reduced mid-plane potential for plates of reduced potential y0 > 0 at the gap kappa h (bisection)."""
    if y0 <= 0 or kh <= 0:
        raise ValueError("y0 and kh must be positive")
    if kh > 36.0:
        return float(8.0 * np.tanh(0.25 * y0) * np.exp(-0.5 * kh))
    dy_asym = 0.125 * kh**2 * np.sinh(y0)
    if dy_asym <= 1e-12 * y0:
        return float(y0 - dy_asym)
    lo = min(np.log(y0) - 30.0, np.log(8.0 * np.tanh(0.25 * y0)) - 0.5 * kh - 2.0)
    hi = np.log(y0) + np.log1p(-1e-15)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if pb_gap_from_midplane(y0, np.exp(mid)) > kh:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi)))


def pb_pressure(y0, kh):
    """Repulsive pressure between the plates in units of n k_B T: 2 (cosh ym - 1) = 4 sinh^2(ym / 2)."""
    ym = pb_midplane(y0, kh)
    return float(4.0 * np.sinh(0.5 * ym) ** 2)


def pb_sphere_integral(y0, kH, n=3000):
    """I(kappa H) = double integral of the plate pressure (units n k_B T, lengths 1/kappa) from kappa H to infinity,
    for plates at constant reduced potential y0.  The energy of two spheres in the Derjaguin approximation is
    V = (pi/2) eps a (k_B T / z e)^2 I.  Returns I at the values kH (array).  The pressure is tabulated against the
    mid-plane potential, which avoids solving for it at each gap."""
    if y0 < 0:
        raise ValueError("y0 must be non-negative")
    kH_in = np.asarray(kH, float)
    kH = np.atleast_1d(kH_in)
    if y0 == 0:
        zeros = np.zeros_like(kH)
        return float(zeros.flat[0]) if kH_in.ndim == 0 else zeros.reshape(kH_in.shape)
    g = np.tanh(y0 / 4)
    # mid-plane potentials from just below y0 (small gap) down to very small values (large gap)
    ym = y0 * np.concatenate([1 - np.geomspace(1e-9, 0.5, n // 2), np.geomspace(0.5, 1e-7, n // 2)[1:]])
    x = pb_gap_from_midplane(y0, ym)                               # increasing gap
    P = 4.0 * np.sinh(0.5 * ym) ** 2
    tail = 64 * g**2 * np.exp(-x[-1])                              # weak overlap beyond the largest gap
    seg = 0.5 * (P[1:] + P[:-1]) * np.diff(x)
    W = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]]) + tail
    segW = 0.5 * (W[1:] + W[:-1]) * np.diff(x)
    I = np.concatenate([np.cumsum(segW[::-1])[::-1], [0.0]]) + tail
    out = np.interp(np.clip(kH, x[0], x[-1]), x, I)
    res = np.where(kH > x[-1], 64 * g**2 * np.exp(-np.minimum(kH, 700.0)), out)   # weak overlap beyond the table
    return float(res.flat[0]) if kH_in.ndim == 0 else res.reshape(kH_in.shape)


def double_layer_pb(H, a, psi0, kap, z=1, eps_r=EPS_WATER, T=T_ROOM):
    """Double-layer energy of two equal spheres at constant surface potential from the nonlinear Poisson-Boltzmann
    equation between plates and the Derjaguin approximation (kappa a >> 1, H << a)."""
    y0 = abs(psi0) / thermal_voltage(T, z)
    return 0.5 * np.pi * eps_r * EPS0 * a * thermal_voltage(T, z) ** 2 * pb_sphere_integral(y0, kap * np.asarray(H, float))


def double_layer_thin(H, a, psi0, kap, eps_r=EPS_WATER):
    """Linear (small potential) result for thin double layers at constant potential:
    2 pi eps a psi0^2 ln(1 + exp(-kappa H)) (Hogg, Healy and Fuerstenau 1966)."""
    return 2 * np.pi * eps_r * EPS0 * a * psi0**2 * np.log1p(np.exp(-kap * np.asarray(H, float)))


def double_layer_thick(H, a, psi0, kap, eps_r=EPS_WATER):
    """Small potentials and thick double layers: 4 pi eps a psi0^2 exp(-kappa H) / (2 + H/a)."""
    H = np.asarray(H, float)
    return 4 * np.pi * eps_r * EPS0 * a * psi0**2 * np.exp(-kap * H) / (2 + H / a)


def double_layer_weak_overlap(H, a, psi0, kap, z=1, eps_r=EPS_WATER, T=T_ROOM):
    """Weak overlap of two double layers of any potential: 32 pi eps a (k_B T/z e)^2 tanh^2(z e psi0/4 k_B T)
    exp(-kappa H)."""
    g = np.tanh(abs(psi0) / (4 * thermal_voltage(T, z)))
    return 32 * np.pi * eps_r * EPS0 * a * thermal_voltage(T, z) ** 2 * g**2 * np.exp(-kap * np.asarray(H, float))


def dlvo(H, a, A, psi0, c_molar, z=1, model="weak", eps_r=EPS_WATER, T=T_ROOM):
    """Sum of the Hamaker attraction and the double-layer repulsion of two equal spheres.
    model: 'weak' (weak overlap), 'thin' (linear, thin layers), 'thick' (linear, thick layers) or 'pb'."""
    kap = kappa(c_molar, z, eps_r, T)
    rep = {"weak": lambda: double_layer_weak_overlap(H, a, psi0, kap, z, eps_r, T),
           "thin": lambda: double_layer_thin(H, a, psi0, kap, eps_r),
           "thick": lambda: double_layer_thick(H, a, psi0, kap, eps_r),
           "pb": lambda: double_layer_pb(H, a, psi0, kap, z, eps_r, T)}
    if model not in rep:
        raise ValueError("model must be 'weak', 'thin', 'thick' or 'pb'")
    return hamaker_spheres(H, a, A) + rep[model]()


def barrier(a, A, psi0, c_molar, z=1, model="weak", H_min=0.2e-9, n=3000, T=T_ROOM, **kw):
    """Height of the energy barrier (largest value of the DLVO energy for H >= H_min) and the separation at which
    it lies.  Returns (V_max, H_max); V_max <= 0 means no barrier."""
    eps_r = kw.get("eps_r", EPS_WATER)
    H_hi = max(50.0 * a, 20.0 * float(debye_length(c_molar, z, eps_r, T)))
    H = np.geomspace(H_min, H_hi, n)
    V = dlvo(H, a, A, psi0, c_molar, z, model, T=T, **kw)
    loc = np.nonzero((V[1:-1] >= V[:-2]) & (V[1:-1] >= V[2:]))[0] + 1
    if len(loc) > 0:
        k = int(loc[np.argmax(V[loc])])
        if V[0] > V[k]:
            k = 0
    else:
        k = int(np.argmax(V[:-1]))
    return float(V[k]), float(H[k])


def stability_ratio(a, A, psi0, c_molar, z=1, model="weak", H_min=0.2e-9, n=6000, T=T_ROOM, **kw):
    """Stability ratio of Fuchs (1934) without hydrodynamic interaction,
    W = 2a integral from H_min to infinity of exp(V / k_B T) dH / (2a + H)^2, divided by the same integral without
    the repulsion (Hamaker attraction alone), so that W = 1 for fast coagulation."""
    H = np.geomspace(H_min, 1e4 * a, n)
    V = dlvo(H, a, A, psi0, c_molar, z, model, T=T, **kw)
    Va = hamaker_spheres(H, a, A)
    w = 1 / (2 * a + H) ** 2
    u = V / (KB * T)
    u_max = float(np.max(u))
    den = float(_trapezoid(np.exp(Va / (KB * T)) * w, H))
    if u_max > 700.0:
        scaled_num = float(_trapezoid(np.exp(np.maximum(u - u_max, -745.0)) * w, H))
        log_ratio = u_max + np.log(scaled_num / den)
        return float(np.exp(log_ratio)) if log_ratio < 709.78 else np.inf
    num = float(_trapezoid(np.exp(u) * w, H))
    return float(num / den)


def critical_coagulation_concentration(A, psi0, z=1, eps_r=EPS_WATER, T=T_ROOM):
    """Concentration (mol/L) of a z:z electrolyte at which the barrier vanishes (V = 0 and dV/dH = 0), with the
    weak-overlap repulsion and the near-contact attraction -A a/(12 H).  It does not depend on the radius."""
    g = np.tanh(abs(psi0) / (4 * thermal_voltage(T, z)))
    B_over_a = 32 * np.pi * eps_r * EPS0 * thermal_voltage(T, z) ** 2 * g**2
    kap_c = 12 * B_over_a / (np.e * A)
    n = kap_c**2 * eps_r * EPS0 * KB * T / (2 * (z * E_CHARGE) ** 2)
    return n / (1e3 * N_AVOGADRO)


def steric_mixing(H, a, delta, phi_p, chi, v_s, T=T_ROOM):
    """Free energy of mixing of two polymer layers of thickness delta and polymer volume fraction phi_p on spheres
    of radius a, for delta <= H < 2 delta (overlap without compression):
    4 pi (a + delta) k_B T phi_p^2 (1/2 - chi) (delta - H/2)^2 / v_s, v_s the volume of a solvent molecule.
    Zero for H >= 2 delta; for H < delta the layers are compressed and the model returns nan."""
    H = np.asarray(H, float)
    V = 4 * np.pi * (a + delta) * KB * T * phi_p**2 * (0.5 - chi) * (delta - 0.5 * H) ** 2 / v_s
    V = np.where(H >= 2 * delta, 0.0, V)
    return np.where(H < delta, np.nan, V)


def peclet(rate, a, eta_s, T=T_ROOM):
    """Pe = eta_s rate a^3 / k_B T."""
    return eta_s * rate * a**3 / (KB * T)


def force_groups(a, A, psi0, delta=None, chi=None, v_s=None, eps_r=EPS_WATER, T=T_ROOM):
    """Dimensionless groups that compare the colloidal forces with the thermal energy:
    A / k_B T, eps psi0^2 a / k_B T and, if a polymer layer is given, a delta^2 (1/2 - chi) / v_s."""
    out = {"dispersion": A / (KB * T), "electrostatic": eps_r * EPS0 * psi0**2 * a / (KB * T)}
    if delta is not None:
        out["steric"] = a * delta**2 * (0.5 - chi) / v_s
    return out
