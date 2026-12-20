"""Chapter 14: molecular weight distribution and branching.  Averages of a distribution, log-normal and most
probable distributions, the linear and the double reptation mixing rules (des Cloizeaux 1988; Tsenoglou 1991) with
their spectra, viscosity and compliance, the Rouse compliance of a mixture, the Cox-Merz estimate of the flow
curve, the size of star molecules (Zimm and Stockmayer 1949) and the relaxation of star arms by retraction in a
potential (Pearson and Helfand 1984; Ball and McLeish 1989).  From structure to rheology only.  NumPy only."""

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .reptation import tube_survival

__all__ = ["averages", "lognormal_fractions", "most_probable_fractions", "binary", "linear_spectrum",
           "double_reptation_spectrum", "spectrum_viscosity", "spectrum_compliance", "spectrum_moduli",
           "complex_viscosity", "relaxation_series_kernel", "integrate_relaxation", "rouse_blend_compliance",
           "rouse_blend_spectrum", "star_contraction", "star_rg2", "arm_potential", "arm_weight",
           "first_passage_time", "first_passage_simulation", "star_relaxation", "star_viscosity"]


def averages(M, w):
    """Number, weight, z and z+1 averages (M_n, M_w, M_z, M_z+1) for weight fractions w of the molar masses M."""
    M, w = np.asarray(M, float), np.asarray(w, float)
    if M.size == 0 or M.shape != w.shape or np.any(M <= 0) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("need matching non-empty M > 0 and non-negative weights w with positive sum")
    w = w / w.sum()
    m = [np.sum(w * M**k) for k in (-1, 1, 2, 3)]
    return 1 / m[0], m[1], m[2] / m[1], m[3] / m[2]


def lognormal_fractions(M_w, dispersity, n=60, width=4.5):
    """Weight fractions of a log-normal distribution with the weight average M_w and M_w/M_n = dispersity, on a
    grid of n molar masses equally spaced in ln M.  For this distribution M_z/M_w = M_w/M_n.  Returns (M, w)."""
    if M_w <= 0 or dispersity < 1.0:
        raise ValueError("need M_w > 0 and dispersity M_w/M_n >= 1")
    if dispersity == 1.0:
        return np.array([float(M_w)]), np.array([1.0])
    s2 = np.log(dispersity)
    mu = np.log(M_w) - s2 / 2
    x = np.linspace(mu - width * np.sqrt(s2), mu + width * np.sqrt(s2), n)
    w = np.exp(-(x - mu) ** 2 / (2 * s2))
    return np.exp(x), w / w.sum()


def most_probable_fractions(M_n, n=80, M_max_factor=25.0):
    """Weight fractions of the most probable (Flory) distribution, w(M) ~ M exp(-M/M_n) dM, on a logarithmic
    grid; M_w/M_n = 2 and M_z/M_w = 3/2.  Returns (M, w)."""
    M = np.geomspace(M_n * 1e-3, M_n * M_max_factor, n)
    w = M * np.exp(-M / M_n) * M                      # extra factor M: equal steps in ln M
    return M, w / w.sum()


def binary(M_1, M_2, w_2):
    """A mixture of two components: returns (M, w) with the weight fraction w_2 of the second."""
    return np.array([M_1, M_2], float), np.array([1 - w_2, w_2], float)


def linear_spectrum(w, tau):
    """Relaxation spectrum (weights, times) of the linear mixing rule with one time per component:
    G(t)/G_N = sum of w_i exp(-t/tau_i).  Each chain relaxes as in its own monodisperse melt."""
    w = np.asarray(w, float)
    return w / w.sum(), np.asarray(tau, float)


def double_reptation_spectrum(w, tau):
    """Relaxation spectrum (weights, times) of double reptation with an exponential kernel:
    G(t)/G_N = [sum of w_i exp(-t/(2 tau_i))]^2 = sum over i, j of w_i w_j exp(-t/tau_ij),
    1/tau_ij = (1/tau_i + 1/tau_j)/2.  A monodisperse sample keeps its time tau."""
    w = np.asarray(w, float)
    tau = np.asarray(tau, float)
    if w.size == 0 or w.shape != tau.shape or np.any(w < 0) or w.sum() <= 0 or np.any(tau <= 0):
        raise ValueError("need matching non-empty tau > 0 and non-negative weights w with positive sum")
    w = w / w.sum()
    g = np.outer(w, w).ravel()
    t = (2 / (1 / tau[:, None] + 1 / tau[None, :])).ravel()
    return g, t


def spectrum_viscosity(g, t):
    """Zero-shear viscosity over G_N: sum of g_i tau_i."""
    return float(np.sum(np.asarray(g) * np.asarray(t)))


def spectrum_compliance(g, t):
    """Steady-state compliance times G_N: sum of g_i tau_i^2 over (sum of g_i tau_i)^2."""
    g, t = np.asarray(g), np.asarray(t)
    return float(np.sum(g * t**2) / np.sum(g * t) ** 2)


def spectrum_moduli(omega, g, t):
    """(G', G'') over G_N for a discrete spectrum."""
    from .chains import _maxwell_kernels

    x = np.atleast_1d(np.asarray(omega, float))[:, None] * np.asarray(t, float)[None, :]
    g = np.asarray(g, float)[None, :]
    ks, kl = _maxwell_kernels(x)
    return (g * ks).sum(axis=1), (g * kl).sum(axis=1)


def complex_viscosity(omega, g, t):
    """Magnitude of the complex viscosity over G_N; by the Cox-Merz rule an estimate of the steady shear
    viscosity at the shear rate equal to omega."""
    w = np.atleast_1d(np.asarray(omega, float))
    if np.all(w == 0.0):
        return np.full(len(w), spectrum_viscosity(g, t))
    gp, gpp = spectrum_moduli(w, g, t)
    out = np.empty(len(w))
    zero = w == 0.0
    out[zero] = spectrum_viscosity(g, t)
    out[~zero] = np.hypot(gp[~zero], gpp[~zero]) / np.abs(w[~zero])
    return out


def relaxation_series_kernel(t, w, tau, rule="double"):
    """G(t)/G_N with the reptation series mu(t/tau_i) of Chapter 13 for each component:
    rule='linear': sum of w_i mu_i; rule='double': (sum of w_i mu_i^(1/2))^2."""
    w = np.asarray(w, float)
    w = w / w.sum()
    t = np.atleast_1d(np.asarray(t, float))
    mu = np.array([tube_survival(t, ti, terms=400) for ti in np.asarray(tau, float)])
    if rule == "linear":
        return (w[:, None] * mu).sum(axis=0)
    if rule == "double":
        return (w[:, None] * np.sqrt(mu)).sum(axis=0) ** 2
    raise ValueError("rule must be 'linear' or 'double'")


def integrate_relaxation(t, G):
    """(viscosity, compliance) from a relaxation modulus sampled at the times t: the integral of G and the
    integral of t G over the square of the first (trapezoidal rule; the grid must cover the whole decay)."""
    t = np.asarray(t, float)
    G = np.asarray(G, float)
    eta = np.sum(0.5 * (G[1:] + G[:-1]) * np.diff(t))
    m1 = np.sum(0.5 * ((t * G)[1:] + (t * G)[:-1]) * np.diff(t))
    return float(eta), float(m1 / eta**2)


def rouse_blend_compliance(M, w):
    """Steady-state compliance of an unentangled (Rouse) mixture times rho R T: (2/5) M_z M_z+1 / M_w."""
    _, Mw, Mz, Mz1 = averages(M, w)
    return 0.4 * Mz * Mz1 / Mw


def rouse_blend_spectrum(M, w, modes=400):
    """Spectrum of a Rouse mixture in reduced units: component i has the weights w_i/M_i for each mode p
    (stress in units of rho R T) and the times M_i^2/p^2 (in units of the time of unit molar mass)."""
    M, w = np.asarray(M, float), np.asarray(w, float)
    w = w / w.sum()
    p = np.arange(1, modes + 1.0)
    g = np.repeat(w / M, modes)
    t = (M[:, None] ** 2 / p[None, :] ** 2).ravel()
    return g, t


def star_contraction(f):
    """Ratio of the mean-square radius of gyration of a star with f equal arms to that of the linear chain of
    the same molar mass: g = (3 f - 2)/f^2 (Zimm and Stockmayer 1949)."""
    f = np.asarray(f, float)
    return (3 * f - 2) / f**2


def star_rg2(f, n_arm, samples, rng):
    """Mean-square radius of gyration of freely jointed stars with f arms of n_arm unit bonds each, by Monte
    Carlo sampling (the branch point is one of the f n_arm + 1 points)."""
    b = rng.normal(size=(samples, f, n_arm, 3))
    b /= np.linalg.norm(b, axis=-1, keepdims=True)
    x = np.cumsum(b, axis=2).reshape(samples, f * n_arm, 3)
    x = np.concatenate([np.zeros((samples, 1, 3)), x], axis=1)
    d = x - x.mean(axis=1, keepdims=True)
    return float(np.mean(np.sum(d * d, axis=-1)))


def arm_potential(s, Z_a, dilution=False, nu=1.875):
    """Free energy (in kT) of an arm of Z_a entanglements whose end has retracted by the fraction s of the arm:
    nu Z_a s^2 in a fixed network, nu Z_a (s^2 - 2 s^3/3) with dynamic dilution; nu = 15/8."""
    s = np.asarray(s, float)
    return nu * Z_a * (s**2 - 2 * s**3 / 3) if dilution else nu * Z_a * s**2


def arm_weight(s, dilution=False):
    """Fraction of the modulus released per unit s when the arm retracts past s: 1 in a fixed network,
    2 (1 - s) with dynamic dilution."""
    s = np.asarray(s, float)
    return 2 * (1 - s) if dilution else np.ones_like(s)


def first_passage_time(s, Z_a, dilution=False, nu=1.875, points=4001):
    """Mean time for the arm end, diffusing in the potential `arm_potential` with unit diffusion coefficient in s
    and a reflecting wall at s = 0, to reach the depth s for the first time:
    integral from 0 to s of exp(U(y)) [integral from 0 to y of exp(-U(z)) dz] dy.  Returns an array for array s."""
    za_v = as_real_float(Z_a, "Z_a", non_negative=True)
    nu_v = as_real_float(nu, "nu", positive=True)
    pts_v = as_int_param(points, "points", min_value=11)
    s = np.atleast_1d(as_real_array(s, "s", non_negative=True))
    if np.any(s > 1.0) and dilution:
        raise ValueError("retraction depth s must lie in [0, 1] with dynamic dilution")
    s_max = float(s.max())
    if s_max == 0.0:
        return np.zeros_like(s)
    y = np.linspace(0.0, s_max, pts_v)
    U = arm_potential(y, za_v, dilution, nu_v)
    if float(np.max(U)) > 700.0:
        raise ValueError("arm potential exceeds 700 kT (first-passage time overflows float64)")
    dy = np.diff(y)
    dU = np.diff(U)
    edU = np.exp(dU)
    f = np.zeros(len(y))
    for k in range(len(dy)):
        f[k + 1] = edU[k] * f[k] + 0.5 * dy[k] * (edU[k] + 1.0)
    outer = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * dy)])
    return np.interp(s, y, outer)


def first_passage_simulation(s_target, Z_a, walkers, dt, rng, dilution=False, nu=1.875, max_steps=2000000):
    """Mean first-passage time to the depth s_target by Brownian dynamics of the arm end in the potential
    (unit diffusion coefficient, reflecting wall at s = 0).  Returns (mean, standard error)."""
    s = np.zeros(walkers)
    t_hit = np.full(walkers, np.nan)
    alive = np.ones(walkers, bool)
    amp = np.sqrt(2 * dt)
    for k in range(1, max_steps + 1):
        sa = s[alive]
        force = -(2 * nu * Z_a * (sa - sa**2) if dilution else 2 * nu * Z_a * sa)
        sa = np.abs(sa + force * dt + amp * rng.normal(size=sa.size))
        s[alive] = sa
        hit = alive.copy()
        hit[alive] = sa >= s_target
        t_hit[hit] = k * dt
        alive &= ~hit
        if not alive.any():
            break
    if alive.any():
        raise RuntimeError("some walkers did not arrive; increase max_steps")
    return float(t_hit.mean()), float(t_hit.std(ddof=1) / np.sqrt(walkers))


def star_relaxation(t, Z_a, dilution=False, points=400, nu=1.875):
    """G(t)/G_N of a melt of stars whose arms relax by retraction: the integral over s of the weight
    `arm_weight` times exp(-t/tau(s)), with tau(s) the first-passage time (in units in which the diffusion
    coefficient of the arm end in s is one)."""
    s = (np.arange(points) + 0.5) / points
    tau = first_passage_time(s, Z_a, dilution, nu=nu)
    wgt = arm_weight(s, dilution) / points
    t = np.atleast_1d(np.asarray(t, float))
    return (wgt[None, :] * np.exp(-t[:, None] / tau[None, :])).sum(axis=1)


def star_viscosity(Z_a, dilution=False, points=400, nu=1.875):
    """(viscosity over G_N, compliance times G_N, longest time) of the star melt, in the units of
    `star_relaxation`: the integrals of the spectrum of retraction times."""
    pts_v = as_int_param(points, "points", min_value=2)
    s = (np.arange(pts_v) + 0.5) / pts_v
    tau = first_passage_time(s, Z_a, dilution, nu=nu)
    wgt = arm_weight(s, dilution) / pts_v
    tau_max = float(np.max(tau))
    u = tau / tau_max
    u_eta = float(np.sum(wgt * u))
    eta = float(u_eta * tau_max)
    comp = float(np.sum(wgt * (u * u)) / (u_eta * u_eta))
    return eta, comp, float(first_passage_time(1.0, Z_a, dilution, nu=nu)[0])
