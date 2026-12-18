"""From a polymer sample to its linear moduli and flow curve (Chapter 16): the chain of Chapters 11 to 15
in one place.

A sample is a set of molar masses with weight fractions.  The functions give the relaxation time of each
chain in the melt, the relaxation spectrum of the mixture (double reptation for the terminal part, Rouse modes
of the strands between entanglements above it), its change with temperature, the flow curve by the Cox-Merz
rule, and the pressure drop in a capillary.  The numbers in MELT are assumed values of the size found for
polystyrene; they are the melt of Chapters 13 to 15.  NumPy only.
"""
import numpy as np

from .blends import double_reptation_spectrum
from .reptation import fluctuation_factor
from .temperature import vertical_shift, wlf_shift

__all__ = [
    "MELT",
    "capillary_flow_rate",
    "capillary_pressure_drop",
    "chain_time",
    "crossover",
    "flow_curve",
    "melt_spectrum",
    "moduli",
    "shift_spectrum",
    "steady_compliance",
    "viscosity_average",
    "zero_shear_viscosity",
]

#: assumed melt: reference temperature (K), density (kg/m^3), entanglement molar mass (kg/mol), plateau
#: modulus (Pa), time of an entanglement strand (s), WLF constants at the reference, thermal expansion (1/K)
MELT = dict(T_ref=453.15, rho=970.0, M_e=17.0, G_N=2.15e5, tau_e=3.0e-4, C1=5.263, C2=130.15, expansion=6.0e-4)


def chain_time(M, M_e=17.0, tau_e=3.0e-4):
    """Terminal time (s) given to a chain of molar mass M (same unit as M_e): the single time that reproduces
    the zero-shear viscosity of its monodisperse melt, eta_0/G_N.  For entangled chains this is
    (pi^2/4) Z^3 tau_e (1 - 1.47/Z^(1/2))^3 (Chapter 13, reptation with fluctuations); it is not allowed to
    fall below the Rouse value (pi^2/12) Z tau_e, which takes over near four entanglements (an assumed,
    simple crossover)."""
    Z = np.atleast_1d(np.asarray(M, float)) / M_e
    rouse = np.pi**2 / 12 * Z * tau_e
    f = np.zeros_like(Z)
    ok = Z > 2.5
    f[ok] = fluctuation_factor(Z[ok]) ** 1.5
    return np.maximum(np.pi**2 / 4 * Z**3 * tau_e * f, rouse)


def melt_spectrum(M, w, M_e=17.0, G_N=2.15e5, tau_e=3.0e-4, strand_modes=40):
    """Relaxation spectrum (moduli in Pa, times in s) of a linear melt with weight fractions w of the molar
    masses M: double reptation with the times of chain_time, and strand_modes Rouse modes of the strands
    between entanglements, each of modulus G_N with the times tau_e/(2 q^2)."""
    g, t = double_reptation_spectrum(w, chain_time(M, M_e, tau_e))
    q = np.arange(1, strand_modes + 1.0)
    return np.concatenate([G_N * g, G_N * np.ones_like(q)]), np.concatenate([t, tau_e / (2 * q**2)])


def shift_spectrum(g, t, T, T_ref=453.15, C1=5.263, C2=130.15, expansion=6.0e-4):
    """The spectrum at the temperature T (K): every time multiplied by a_T (WLF) and every modulus by b_T."""
    return np.asarray(g) * vertical_shift(T, T_ref, expansion), np.asarray(t) * 10 ** wlf_shift(T, T_ref, C1, C2)


def moduli(omega, g, t):
    """(G', G'') in the units of g at the angular frequencies omega."""
    x = np.atleast_1d(np.asarray(omega, float))[:, None] * np.asarray(t)[None, :]
    g = np.asarray(g)[None, :]
    return (g * x**2 / (1 + x**2)).sum(axis=1), (g * x / (1 + x**2)).sum(axis=1)


def zero_shear_viscosity(g, t):
    """Sum of g_i tau_i."""
    return float(np.sum(np.asarray(g) * np.asarray(t)))


def steady_compliance(g, t):
    """Sum of g_i tau_i^2 over the square of the viscosity."""
    g, t = np.asarray(g), np.asarray(t)
    return float(np.sum(g * t**2) / np.sum(g * t) ** 2)


def flow_curve(rate, g, t):
    """Shear viscosity at the shear rates given, by the Cox-Merz rule: the magnitude of the complex viscosity
    at the angular frequency equal to the rate."""
    r = np.atleast_1d(np.asarray(rate, float))
    g_arr = np.asarray(g, float)[None, :]
    t_arr = np.asarray(t, float)[None, :]
    x = r[:, None] * t_arr
    eta_p = (g_arr * t_arr / (1.0 + x**2)).sum(axis=1)
    eta_pp = (g_arr * t_arr * x / (1.0 + x**2)).sum(axis=1)
    return np.hypot(eta_p, eta_pp)


def crossover(g, t, lo=1e-6, hi=1e6, points=2401):
    """Lowest angular frequency at which G' = G'', and the modulus there; (nan, nan) if they do not cross."""
    w = np.geomspace(lo, hi, points)
    gp, gpp = moduli(w, g, t)
    d = np.log(gp / gpp)
    k = np.nonzero((d[:-1] < 0) & (d[1:] >= 0))[0]
    if len(k) == 0:
        return np.nan, np.nan
    k = k[0]
    f = -d[k] / (d[k + 1] - d[k])
    return float(w[k] * (w[k + 1] / w[k]) ** f), float(gp[k] * (gp[k + 1] / gp[k]) ** f)


def viscosity_average(M, w, a):
    """Viscosity-average molar mass (sum of w_i M_i^a)^(1/a) for the Mark-Houwink exponent a."""
    M, w = np.asarray(M, float), np.asarray(w, float)
    return float((np.sum(w * M**a) / np.sum(w)) ** (1 / a))


def _stress_at(rate, viscosity_of_rate):
    eta = float(np.asarray(viscosity_of_rate(np.array([rate], dtype=float)), dtype=float).ravel()[0])
    return eta * rate


def _capillary_at_wall_rate(rate_w, radius, viscosity_of_rate, points, rate_min):
    r_lo = min(rate_min, rate_w * 1e-6)
    r = np.geomspace(r_lo, rate_w, points)
    eta = np.broadcast_to(np.asarray(viscosity_of_rate(r), dtype=float), r.shape)
    tau = eta * r
    if np.any(np.diff(tau) <= 0):
        raise ValueError("the shear stress does not rise with the shear rate")
    f = tau**2 * r                                   # below the first point the liquid is Newtonian
    integral = f[0] * tau[0] / 4 + np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(tau))
    return float(np.pi * radius**3 / tau[-1] ** 3 * integral), float(tau[-1])


def capillary_flow_rate(wall_stress, radius, viscosity_of_rate, points=1000, rate_min=1e-6):
    """Volume flow rate (m^3/s) in a long capillary of the given radius (m) at the wall shear stress (Pa), for a
    liquid with the viscosity function viscosity_of_rate(rates): Q = (pi R^3/tau_w^3) times the integral of
    tau^2 rate d tau from 0 to tau_w.  The stress must rise with the rate.  Returns (Q, wall shear rate)."""
    if wall_stress <= 0 or radius <= 0 or rate_min <= 0:
        raise ValueError("wall_stress, radius and rate_min must be positive")
    lo, hi = rate_min, 1e12
    if _stress_at(hi, viscosity_of_rate) < wall_stress:
        raise ValueError("the wall stress is not reached below a rate of 1e12 1/s")
    while _stress_at(lo, viscosity_of_rate) > wall_stress and lo > 1e-30:
        lo *= 1e-3
    if _stress_at(lo, viscosity_of_rate) > wall_stress:
        raise ValueError("the wall stress is smaller than the stress at rate 1e-30 1/s")
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        if _stress_at(mid, viscosity_of_rate) < wall_stress:
            lo = mid
        else:
            hi = mid
    rate_w = np.sqrt(lo * hi)
    return _capillary_at_wall_rate(rate_w, radius, viscosity_of_rate, points, rate_min)[0], float(rate_w)


def capillary_pressure_drop(Q, radius, length, viscosity_of_rate, points=1000, rate_min=1e-6):
    """Pressure drop (Pa) over a capillary of the given radius and length (m) at the flow rate Q (m^3/s), without
    entrance loss, by bisection on the wall shear rate.  Returns (pressure drop, wall shear rate, apparent
    wall shear rate 4Q/(pi R^3))."""
    if Q <= 0 or radius <= 0 or length <= 0 or rate_min <= 0:
        raise ValueError("Q, radius, length and rate_min must be positive")
    apparent = 4 * Q / (np.pi * radius**3)
    lo, hi = max(apparent / 10, 1e-30), max(apparent * 1e3, 1e-24)
    while _capillary_at_wall_rate(lo, radius, viscosity_of_rate, points, rate_min)[0] > Q and lo > 1e-30:
        lo *= 1e-3
    while _capillary_at_wall_rate(hi, radius, viscosity_of_rate, points, rate_min)[0] < Q and hi < 1e12:
        hi = min(hi * 1e3, 1e12)
    if _capillary_at_wall_rate(hi, radius, viscosity_of_rate, points, rate_min)[0] < Q:
        raise ValueError("the flow rate Q is not reached below a wall shear rate of 1e12 1/s")
    for _ in range(60):
        mid = np.sqrt(lo * hi)
        if _capillary_at_wall_rate(mid, radius, viscosity_of_rate, points, rate_min)[0] < Q:
            lo = mid
        else:
            hi = mid
    rate_w = np.sqrt(lo * hi)
    tau_w = _capillary_at_wall_rate(rate_w, radius, viscosity_of_rate, points, rate_min)[1]
    return float(2 * length * tau_w / radius), float(rate_w), float(apparent)
