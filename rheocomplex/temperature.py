"""Chapter 15: temperature.  Shift factors of the Arrhenius and Williams-Landel-Ferry forms, the free-volume
derivation of the latter (Doolittle 1951; Williams, Landel and Ferry 1955), change of the reference temperature,
apparent activation energy, vertical shift, glass temperature against molar mass (Fox and Flory 1950), and the
construction of a master curve from isothermal data by shifting, with fits of the shift factors.  NumPy only."""

import numpy as np

from ._validation import as_real_array, as_real_float

__all__ = ["R_GAS", "LN10", "arrhenius_shift", "wlf_shift", "wlf_change_reference", "wlf_activation_energy",
           "vogel_temperature", "doolittle_shift", "wlf_from_free_volume", "free_volume_from_wlf", "vertical_shift",
           "fox_flory_tg", "best_shift", "master_curve", "fit_wlf", "fit_arrhenius", "WLF_TABLE"]

R_GAS = 8.314462618             # J/(mol K)
LN10 = np.log(10.0)
#: literature constants (reference temperature in K, C1, C2 in K, glass temperature in K)
WLF_TABLE = {"polystyrene": (373.0, 13.7, 50.0, 373.0), "polyisobutylene": (298.0, 8.61, 200.4, 205.0),
             "polydimethylsiloxane": (303.0, 1.90, 222.0, 150.0)}


def arrhenius_shift(T, T_ref, E):
    """log10 of the shift factor for the activation energy E (J/mol): (E / (2.303 R)) (1/T - 1/T_ref)."""
    T_in = T
    T_arr = as_real_array(T, "T", positive=True)
    Tref_v = as_real_float(T_ref, "T_ref", positive=True)
    E_v = as_real_float(E, "E")
    out = E_v / (LN10 * R_GAS) * (1.0 / T_arr - 1.0 / Tref_v)
    return float(out) if np.ndim(T_in) == 0 else out


def wlf_shift(T, T_ref, C1, C2):
    """log10 of the shift factor of the Williams-Landel-Ferry form: -C1 (T - T_ref) / (C2 + T - T_ref).
    Valid above the Vogel temperature T_ref - C2."""
    T_in = T
    T_arr = as_real_array(T, "T")
    Tref_v = as_real_float(T_ref, "T_ref")
    C1_v = as_real_float(C1, "C1")
    C2_v = as_real_float(C2, "C2")
    d = T_arr - Tref_v
    if np.any(C2_v + d <= 0):
        raise ValueError("temperature at or below the Vogel temperature T_ref - C2")
    out = -C1_v * d / (C2_v + d)
    return float(out) if np.ndim(T_in) == 0 else out


def wlf_change_reference(C1, C2, T_ref, T_new):
    """Constants of the same shift law referred to the temperature T_new: C1 C2/(C2 + dT) and C2 + dT."""
    d = T_new - T_ref
    if C2 + d <= 0:
        raise ValueError("new reference at or below the Vogel temperature")
    return C1 * C2 / (C2 + d), C2 + d


def wlf_activation_energy(T, T_ref, C1, C2):
    """Apparent activation energy R d ln(a_T)/d(1/T) (J/mol): 2.303 R C1 C2 T^2 / (C2 + T - T_ref)^2."""
    T_in = T
    T = np.asarray(T, float)
    if np.any(C2 + T - T_ref <= 0):
        raise ValueError("temperature at or below the Vogel temperature T_ref - C2")
    out = LN10 * R_GAS * C1 * C2 * T**2 / (C2 + T - T_ref) ** 2
    return float(out) if np.ndim(T_in) == 0 else out


def vogel_temperature(T_ref, C2):
    """Temperature at which the shift factor of the WLF form diverges: T_ref - C2."""
    return T_ref - C2


def doolittle_shift(T, T_ref, f_ref, alpha_f, B=1.0):
    """log10 of the shift factor from the free-volume equation ln(eta) = ln(A) + B/f with the fractional free
    volume f = f_ref + alpha_f (T - T_ref): (B/2.303) (1/f - 1/f_ref)."""
    f = f_ref + alpha_f * (np.asarray(T, float) - T_ref)
    if np.any(f <= 0):
        raise ValueError("free volume not positive")
    return B / LN10 * (1 / f - 1 / f_ref)


def wlf_from_free_volume(f_ref, alpha_f, B=1.0):
    """WLF constants from the free volume: C1 = B/(2.303 f_ref), C2 = f_ref/alpha_f."""
    fr_v = as_real_float(f_ref, "f_ref", positive=True)
    af_v = as_real_float(alpha_f, "alpha_f", positive=True)
    B_v = as_real_float(B, "B", positive=True)
    return B_v / (LN10 * fr_v), fr_v / af_v


def free_volume_from_wlf(C1, C2, B=1.0):
    """Fractional free volume at the reference temperature and its thermal expansion from WLF constants."""
    c1_v = as_real_float(C1, "C1", positive=True)
    c2_v = as_real_float(C2, "C2", positive=True)
    B_v = as_real_float(B, "B", positive=True)
    f = B_v / (LN10 * c1_v)
    return f, f / c2_v


def vertical_shift(T, T_ref, expansion=0.0):
    """Factor b_T = rho T / (rho_ref T_ref) by which moduli at T exceed those at the reference temperature at the
    same reduced frequency; the density falls as rho_ref (1 - expansion (T - T_ref))."""
    T_in = T
    T_arr = as_real_array(T, "T", positive=True)
    Tref_v = as_real_float(T_ref, "T_ref", positive=True)
    exp_v = as_real_float(expansion, "expansion")
    if np.any(1.0 - exp_v * (T_arr - Tref_v) <= 0.0):
        raise ValueError("density factor 1 - expansion * (T - T_ref) must be positive")
    out = (1.0 - exp_v * (T_arr - Tref_v)) * T_arr / Tref_v
    return float(out) if np.ndim(T_in) == 0 else out


def fox_flory_tg(M_n, Tg_inf, K):
    """Glass temperature of chains of number-average molar mass M_n: Tg_inf - K / M_n."""
    M_in = M_n
    mn_arr = as_real_array(M_n, "M_n", positive=True)
    tg_v = as_real_float(Tg_inf, "Tg_inf")
    k_v = as_real_float(K, "K")
    out = tg_v - k_v / mn_arr
    return float(out) if np.ndim(M_in) == 0 else out


def _mismatch(xa, ya_list, xb, yb_list, s, min_overlap):
    lo, hi = max(xa[0], xb[0] + s), min(xa[-1], xb[-1] + s)
    if hi - lo < min_overlap:
        return np.inf
    mb = (xb + s >= lo) & (xb + s <= hi)
    ma = (xa >= lo) & (xa <= hi)
    if mb.sum() < 3 or ma.sum() < 3:
        return np.inf
    # symmetric: points of b compared with a interpolated, and points of a with b interpolated, so that the
    # error of linear interpolation on a curved line does not favour one direction of shift
    one = np.mean([np.mean((np.interp(xb[mb] + s, xa, ya) - yb[mb]) ** 2) for ya, yb in zip(ya_list, yb_list)])
    two = np.mean([np.mean((np.interp(xa[ma] - s, xb, yb) - ya[ma]) ** 2) for ya, yb in zip(ya_list, yb_list)])
    return float(0.5 * (one + two))


def best_shift(xa, ya_list, xb, yb_list, search=(-4.0, 4.0), step=0.01, min_overlap=0.5):
    """Horizontal shift s (in decades) that brings curve b onto curve a: it minimises the mean square difference
    of the ordinates (lists of arrays, e.g. log G' and log G'') over the range where b, moved to xb + s, overlaps
    a by at least min_overlap decades.  xa and xb are increasing arrays of log10 frequency.  A grid search is
    refined by a parabola through the three best points.  Returns (s, mismatch)."""
    xa = np.asarray(xa, float)
    xb = np.asarray(xb, float)
    ya_list = [np.asarray(ya, float) for ya in ya_list]
    yb_list = [np.asarray(yb, float) for yb in yb_list]
    grid = np.arange(search[0], search[1] + step / 2, step)
    val = np.array([_mismatch(xa, ya_list, xb, yb_list, s, min_overlap) for s in grid])
    if not np.isfinite(val).any():
        raise ValueError("the curves never overlap enough")
    i = int(np.nanargmin(np.where(np.isfinite(val), val, np.nan)))
    s = float(grid[i])
    best_m = float(val[i])
    if 0 < i < len(grid) - 1 and np.isfinite(val[i - 1]) and np.isfinite(val[i + 1]):
        den = val[i - 1] - 2 * val[i] + val[i + 1]
        if den > 0:
            s_cand = float(grid[i] + 0.5 * step * (val[i - 1] - val[i + 1]) / den)
            m_cand = _mismatch(xa, ya_list, xb, yb_list, s_cand, min_overlap)
            if np.isfinite(m_cand) and m_cand <= best_m:
                s, best_m = s_cand, float(m_cand)
    return s, best_m


def master_curve(log_omega, log_moduli, ref, vertical=None, min_overlap=0.5):
    """Shift isothermal data onto the isotherm number 'ref'.  log_omega: list of arrays of log10 frequency (one
    per temperature, increasing); log_moduli: list (per temperature) of lists of ordinate arrays (log10 G',
    log10 G''); vertical: optional array of log10 b_T subtracted from the ordinates before shifting.
    Each isotherm is shifted onto its already shifted neighbour, moving outwards from the reference;
    neighbours must overlap by at least min_overlap decades (ValueError otherwise).
    Returns (log10 a_T per temperature, mismatch per temperature)."""
    n = len(log_omega)
    v = np.zeros(n) if vertical is None else np.asarray(vertical, float)
    y = [[np.asarray(c, float) - v[k] for c in log_moduli[k]] for k in range(n)]
    shift, miss = np.zeros(n), np.zeros(n)
    for order in (range(ref + 1, n), range(ref - 1, -1, -1)):
        prev = ref
        for k in order:
            ds, m = best_shift(
                np.asarray(log_omega[prev], float),
                y[prev],
                np.asarray(log_omega[k], float),
                y[k],
                min_overlap=min_overlap,
            )
            shift[k], miss[k] = shift[prev] + ds, m
            prev = k
    return shift, miss


def fit_wlf(T, log_aT, T_ref):
    """WLF constants from shift factors by the linear form (T - T_ref)/log a_T = -C2/C1 - (T - T_ref)/C1
    (the reference temperature itself is left out).  Returns (C1, C2)."""
    T, la = np.asarray(T, float), np.asarray(log_aT, float)
    m = np.abs(T - T_ref) > 1e-9
    if m.sum() < 2 or np.any(la[m] == 0):
        raise ValueError("need at least two non-reference temperatures with non-zero shift log_aT")
    slope, intercept = np.polyfit(T[m] - T_ref, (T[m] - T_ref) / la[m], 1)
    C1 = -1 / slope
    return float(C1), float(-intercept * C1)


def fit_arrhenius(T, log_aT):
    """Activation energy (J/mol) from the slope of log a_T against 1/T."""
    return float(np.polyfit(1 / np.asarray(T, float), np.asarray(log_aT, float), 1)[0] * LN10 * R_GAS)
