"""From a polymer sample to its linear moduli and flow curve (Chapter 16): the chain of Chapters 11 to 15
in one place.

A sample is a set of molar masses with weight fractions.  The functions give the relaxation time of each
chain in the melt, the relaxation spectrum of the mixture (double reptation for the terminal part, Rouse modes
of the strands between entanglements above it), its change with temperature, the flow curve by the Cox-Merz
rule, and the pressure drop in a capillary.  The numbers in MELT are assumed values of the size found for
polystyrene; they are the melt of Chapters 13 to 15.  NumPy only.
"""
import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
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
    M_arr = np.atleast_1d(as_real_array(M, "M", positive=True, allow_empty=False))
    me_v = as_real_float(M_e, "M_e", positive=True)
    taue_v = as_real_float(tau_e, "tau_e", positive=True)
    Z = M_arr / me_v
    rouse = np.pi**2 / 12 * Z * taue_v
    f = np.zeros_like(Z)
    ok = Z > 2.5
    f[ok] = fluctuation_factor(Z[ok]) ** 1.5
    return np.maximum(np.pi**2 / 4 * Z**3 * taue_v * f, rouse)


def melt_spectrum(M, w, M_e=17.0, G_N=2.15e5, tau_e=3.0e-4, strand_modes=40):
    """Relaxation spectrum (moduli in Pa, times in s) of a linear melt with weight fractions w of the molar
    masses M: double reptation with the times of chain_time, and strand_modes Rouse modes of the strands
    between entanglements, each of modulus G_N with the times tau_e/(2 q^2)."""
    gn_v = as_real_float(G_N, "G_N", positive=True)
    taue_v = as_real_float(tau_e, "tau_e", positive=True)
    sm_v = as_int_param(strand_modes, "strand_modes", min_value=0)
    g, t = double_reptation_spectrum(w, chain_time(M, M_e, taue_v))
    if sm_v == 0:
        return gn_v * g, t
    q = np.arange(1, sm_v + 1.0)
    return np.concatenate([gn_v * g, gn_v * np.ones_like(q)]), np.concatenate([t, taue_v / (2 * q**2)])


def shift_spectrum(g, t, T, T_ref=453.15, C1=5.263, C2=130.15, expansion=6.0e-4):
    """The spectrum at the temperature T (K): every time multiplied by a_T (WLF) and every modulus by b_T."""
    log_aT = float(wlf_shift(T, T_ref, C1, C2))
    if log_aT > 300.0:
        raise ValueError("WLF shift factor exceeds float64 range near T_inf")
    return np.asarray(g, float) * vertical_shift(T, T_ref, expansion), np.asarray(t, float) * (10.0**log_aT)


def moduli(omega, g, t):
    """(G', G'') in the units of g at the angular frequencies omega."""
    from .chains import _maxwell_kernels

    w_arr = np.atleast_1d(np.asarray(omega, dtype=float))
    g_arr = np.asarray(g, dtype=float)
    t_arr = np.asarray(t, dtype=float)
    x = w_arr[:, None] * t_arr[None, :]
    ks, kl = _maxwell_kernels(x)
    return ks @ g_arr, kl @ g_arr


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
    if np.all(r == 0.0):
        return np.full(len(r), zero_shear_viscosity(g, t))
    gp, gpp = moduli(r, g, t)
    out = np.empty(len(r))
    zero = r == 0.0
    out[zero] = zero_shear_viscosity(g, t)
    out[~zero] = np.hypot(gp[~zero], gpp[~zero]) / np.abs(r[~zero])
    return out


def crossover(g, t, lo=1e-6, hi=1e6, points=2401):
    """Lowest angular frequency at which G' = G'', and the modulus there; (nan, nan) if they do not cross."""
    w = np.geomspace(lo, hi, points)
    gp, gpp = moduli(w, g, t)
    diff = gp - gpp
    idx = np.nonzero((diff[:-1] < 0) & (diff[1:] >= 0))[0]
    if len(idx) == 0:
        return np.nan, np.nan
    k = int(idx[0])
    if gp[k] > 0 and gpp[k] > 0 and gp[k + 1] > 0 and gpp[k + 1] > 0:
        d0 = float(np.log(gp[k] / gpp[k]))
        d1 = float(np.log(gp[k + 1] / gpp[k + 1]))
        f = 0.0 if d1 == d0 else -d0 / (d1 - d0)
        return float(w[k] * (w[k + 1] / w[k]) ** f), float(gp[k] * (gp[k + 1] / gp[k]) ** f)
    f = float(-diff[k] / (diff[k + 1] - diff[k]))
    return float(w[k] + f * (w[k + 1] - w[k])), float(gp[k] + f * (gp[k + 1] - gp[k]))


def viscosity_average(M, w, a):
    """Viscosity-average molar mass (sum of w_i M_i^a)^(1/a) for the Mark-Houwink exponent a."""
    M_arr = as_real_array(M, "M", positive=True, allow_empty=False)
    w_arr = as_real_array(w, "w", non_negative=True, allow_empty=False)
    a_v = as_real_float(a, "a")
    if a_v == 0.0:
        raise ValueError("exponent a must be non-zero")
    if M_arr.shape != w_arr.shape or float(np.sum(w_arr)) <= 0.0:
        raise ValueError("need matching M > 0 and non-negative weights w with positive sum")
    return float((np.sum(w_arr * M_arr**a_v) / np.sum(w_arr)) ** (1.0 / a_v))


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
    entrance loss, by bracketed secant/bisection on the wall shear rate.  Returns (pressure drop, wall shear rate,
    apparent wall shear rate 4Q/(pi R^3))."""
    if Q <= 0 or radius <= 0 or length <= 0 or rate_min <= 0:
        raise ValueError("Q, radius, length and rate_min must be positive")
    apparent = 4 * Q / (np.pi * radius**3)
    lo, hi = max(apparent / 10, 1e-100), max(apparent * 1e3, 1e-24)
    q_lo = _capillary_at_wall_rate(lo, radius, viscosity_of_rate, points, rate_min)[0]
    while q_lo > Q and lo > 1e-100:
        hi = lo
        lo *= 1e-3
        q_lo = _capillary_at_wall_rate(lo, radius, viscosity_of_rate, points, rate_min)[0]
    if q_lo > Q:
        raise ValueError("the flow rate Q is smaller than the flow rate at wall shear rate 1e-100 1/s")
    q_hi = _capillary_at_wall_rate(hi, radius, viscosity_of_rate, points, rate_min)[0]
    while q_hi < Q and hi < 1e12:
        lo, q_lo = hi, q_hi
        hi = min(hi * 1e3, 1e12)
        q_hi = _capillary_at_wall_rate(hi, radius, viscosity_of_rate, points, rate_min)[0]
    if q_hi < Q:
        raise ValueError("the flow rate Q is not reached below a wall shear rate of 1e12 1/s")

    # Fast single-pass cumulative WR pre-scan narrows [lo, hi] to ~5% before exact quadrature refinement
    r_scan = np.geomspace(min(rate_min, lo * 1e-6), hi, 256)
    eta_scan = np.broadcast_to(np.asarray(viscosity_of_rate(r_scan), dtype=float), r_scan.shape)
    tau_scan = eta_scan * r_scan
    if np.all(np.diff(tau_scan) > 0):
        f_scan = (tau_scan ** 2) * r_scan
        cum = f_scan[0] * tau_scan[0] / 4.0 + np.concatenate([[0.0], np.cumsum(0.5 * (f_scan[1:] + f_scan[:-1]) * np.diff(tau_scan))])
        q_scan = (np.pi * (radius ** 3) / (tau_scan ** 3)) * cum
        mask = r_scan >= lo
        idx_scan = np.nonzero(mask)[0]
        if idx_scan.size >= 2:
            pos = int(np.searchsorted(q_scan[idx_scan], Q))
            if 0 < pos < idx_scan.size:
                cand_lo = float(r_scan[idx_scan[max(pos - 2, 0)]])
                cand_hi = float(r_scan[idx_scan[min(pos + 1, idx_scan.size - 1)]])
                qc_lo = _capillary_at_wall_rate(cand_lo, radius, viscosity_of_rate, points, rate_min)[0]
                qc_hi = _capillary_at_wall_rate(cand_hi, radius, viscosity_of_rate, points, rate_min)[0]
                if qc_lo <= Q <= qc_hi:
                    lo, hi, q_lo, q_hi = cand_lo, cand_hi, qc_lo, qc_hi

    # Safeguarded log-secant / bisection hybrid converges to machine precision in ~6 evaluations
    log_lo, log_hi = float(np.log(lo)), float(np.log(hi))
    f_lo, f_hi = float(np.log(q_lo / Q)), float(np.log(q_hi / Q))
    for _ in range(40):
        if log_hi - log_lo <= 1e-13 * (1.0 + abs(log_lo)):
            break
        if f_hi != f_lo:
            log_sec = log_lo - f_lo * (log_hi - log_lo) / (f_hi - f_lo)
            margin = 0.05 * (log_hi - log_lo)
            log_mid = log_sec if (log_lo + margin < log_sec < log_hi - margin) else 0.5 * (log_lo + log_hi)
        else:
            log_mid = 0.5 * (log_lo + log_hi)
        mid = float(np.exp(log_mid))
        q_mid = _capillary_at_wall_rate(mid, radius, viscosity_of_rate, points, rate_min)[0]
        f_mid = float(np.log(q_mid / Q))
        if abs(f_mid) <= 1e-14:
            log_lo = log_hi = log_mid
            break
        if f_mid < 0.0:
            log_lo, f_lo = log_mid, f_mid
        else:
            log_hi, f_hi = log_mid, f_mid
    rate_w = float(np.exp(0.5 * (log_lo + log_hi)))
    tau_w = _capillary_at_wall_rate(rate_w, radius, viscosity_of_rate, points, rate_min)[1]
    return float(2 * length * tau_w / radius), float(rate_w), float(apparent)
