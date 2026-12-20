"""Chapter 5: dilute emulsions.  A drop of viscosity p eta_s and radius a in a liquid of viscosity eta_s, with
interfacial tension Gamma: the Stokes flow in and around a spherical drop in a linear flow (Taylor 1932), the
small-deformation theory of the shape, and the stress of a dilute emulsion to first order in the deformation.
NumPy only.  The shape is r = a (1 + n.S.n) with a symmetric traceless tensor S."""

import numpy as np

from ._validation import as_real_array, as_real_float
from .einstein import _check_traceless_symmetric

__all__ = [
    "capillary_number",
    "cox_deformation",
    "critical_capillary_taylor",
    "deformation_and_angle",
    "drop_time",
    "dynamic_viscosity",
    "evolve_shape",
    "high_frequency_coefficient",
    "limiting_deformation",
    "normal_stress_jump_coefficient",
    "particle_stress",
    "pressure_inside",
    "pressure_outside",
    "psi1_coefficient",
    "relaxation_factor",
    "shape_rate",
    "steady_shape_shear",
    "strain_coupling",
    "taylor_coefficient",
    "taylor_deformation",
    "tension_coefficient",
    "velocity_inside",
    "velocity_outside",
]


def _check_p(p):
    p_arr = as_real_array(p, "p", non_negative=True)
    return p_arr


def taylor_coefficient(p):
    """Coefficient of phi in the viscosity of a dilute emulsion, (1 + 5p/2) / (1 + p): 1 for bubbles, 5/2 for rigid
    spheres (Taylor 1932)."""
    _check_p(p)
    return (1 + 2.5 * p) / (1 + p)


def high_frequency_coefficient(p):
    """Coefficient of phi when the interfacial tension has no time to act, 5 (p - 1) / (2p + 3)."""
    _check_p(p)
    return 5 * (p - 1) / (2 * p + 3)


def drop_time(a, eta_s, Gamma):
    """lambda_d = a eta_s / Gamma."""
    a_v = as_real_float(a, "a", positive=True)
    eta_v = as_real_float(eta_s, "eta_s", positive=True)
    gam_v = as_real_float(Gamma, "Gamma", positive=True)
    return a_v * eta_v / gam_v


def capillary_number(rate, a, eta_s, Gamma):
    """Ca = eta_s rate a / Gamma."""
    return rate * drop_time(a, eta_s, Gamma)


def relaxation_factor(p):
    """Relaxation time of the shape over lambda_d: (2p + 3)(19p + 16) / (40 (p + 1))."""
    _check_p(p)
    p = np.asarray(p, float)
    out = ((2 * p + 3) / (40 * (p + 1))) * (19 * p + 16)
    return float(out) if out.ndim == 0 else out


def strain_coupling(p):
    """c1 = 5 / (2p + 3): rate of growth of the shape tensor per unit rate of strain."""
    _check_p(p)
    return 5 / (2 * p + 3)


def tension_coefficient(p):
    """kappa = 8 / (2p + 3): the stress carried by the deformed interfaces is kappa (Gamma phi / a) S."""
    _check_p(p)
    return 8 / (2 * p + 3)


def velocity_outside(x, E, p, a=1.0):
    """Velocity outside a spherical drop held spherical by its interfacial tension, in the flow u = E.x."""
    _check_p(p)
    if a <= 0:
        raise ValueError("a must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, float))
    r = np.linalg.norm(x, axis=1)[:, None]
    if np.any(r == 0.0):
        raise ValueError("points must not lie at the origin")
    Ex = x @ E.T
    q = np.sum(x * Ex, axis=1)[:, None]
    c3, c5 = (5 * p + 2) / (2 * (p + 1)), p / (p + 1)
    return Ex - c3 * a**3 * x * q / r**5 - c5 * a**5 * (Ex / r**5 - 2.5 * x * q / r**7)


def velocity_inside(x, E, p, a=1.0):
    """Velocity inside the same drop."""
    _check_p(p)
    if a <= 0:
        raise ValueError("a must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, float))
    r2 = np.sum(x * x, axis=1)[:, None]
    Ex = x @ E.T
    q = np.sum(x * Ex, axis=1)[:, None]
    return ((5 * r2 / a**2 - 3) * Ex - 2 * x * q / a**2) / (2 * (p + 1))


def pressure_outside(x, E, p, a=1.0, eta_s=1.0):
    """Pressure outside the drop (zero far away)."""
    _check_p(p)
    if a <= 0 or eta_s <= 0:
        raise ValueError("a and eta_s must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, float))
    r = np.linalg.norm(x, axis=1)
    if np.any(r == 0.0):
        raise ValueError("points must not lie at the origin")
    q = np.einsum("ni,ij,nj->n", x, E, x)
    return -(5 * p + 2) / (p + 1) * eta_s * a**3 * q / r**5


def pressure_inside(x, E, p, a=1.0, eta_s=1.0):
    """Pressure inside the drop, up to the constant 2 Gamma / a."""
    _check_p(p)
    if a <= 0 or eta_s <= 0:
        raise ValueError("a and eta_s must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, float))
    q = np.einsum("ni,ij,nj->n", x, E, x)
    return 21 * p * eta_s * q / (2 * (p + 1) * a**2)


def normal_stress_jump_coefficient(p):
    """J in: (normal stress outside) - (normal stress inside) = constant + J eta_s n.E.n on the spherical drop,
    J = (19p + 16) / (2 (p + 1))."""
    _check_p(p)
    return (19 * p + 16) / (2 * (p + 1))


def taylor_deformation(Ca, p):
    """D = (L - B)/(L + B) to first order in Ca in simple shear: |Ca| (19p + 16) / (16p + 16) (Taylor 1934)."""
    _check_p(p)
    return np.abs(np.asarray(Ca, float)) * ((19 * p + 16) / (16 * (p + 1)))


def limiting_deformation(p):
    """Deformation of a viscous drop at large shear rate in the small-deformation theory, 5 / (2 (2p + 3))."""
    return 0.5 * strain_coupling(p)


def steady_shape_shear(Ca, p):
    """Steady shape tensor in simple shear u1 = gamma_dot x2 from the small-deformation theory with rotation.
    Returns (S11, S12) with S22 = -S11, S33 = 0; x = gamma_dot tau = Ca relaxation_factor(p)."""
    from .chains import _maxwell_kernels

    ca_arr = as_real_array(Ca, "Ca")
    x = ca_arr * relaxation_factor(p)
    c1 = strain_coupling(p)
    ks, kl = _maxwell_kernels(x)
    s11, s12 = 0.5 * c1 * ks, 0.5 * c1 * kl
    if np.ndim(Ca) == 0 and np.ndim(p) == 0:
        return float(s11), float(s12)
    return s11, s12


def deformation_and_angle(S):
    """D = (L - B)/(L + B) and the angle (radians) of the long axis from the 1-axis in the 1-2 plane, for a shape
    tensor S (first order: D is half the difference of the largest and smallest principal values)."""
    S = np.asarray(S, float)
    w, v = np.linalg.eigh(S)
    k = np.argmax(w)
    ang = np.arctan2(v[1, k], v[0, k])
    ang = (ang + np.pi / 2) % np.pi - np.pi / 2
    return 0.5 * (w.max() - w.min()), ang


def cox_deformation(Ca, p):
    """Formula of Cox (1969) for small Ca or large p: D = 5 (19p + 16) / (4 (p + 1) sqrt((20/Ca)^2 + (19p)^2))."""
    _check_p(p)
    ca_arr = np.abs(np.asarray(Ca, float))
    p_arr = np.asarray(p, float)
    out = 5.0 * ((19.0 * p_arr + 16.0) / (4.0 * (p_arr + 1.0))) * ca_arr / np.hypot(20.0, 19.0 * p_arr * ca_arr)
    return float(out) if out.ndim == 0 else out


def shape_rate(S, L, p, lam_d):
    """dS/dt = W.S - S.W + c1 E - S / tau, with tau = lam_d relaxation_factor(p)."""
    lam_v = as_real_float(lam_d, "lam_d", positive=True)
    L = np.asarray(L, float)
    E, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
    return W @ S - S @ W + strain_coupling(p) * E - S / (lam_v * relaxation_factor(p))


def evolve_shape(S0, L_of_t, p, lam_d, t):
    """Shape tensor at the times t (increasing) by the classical Runge-Kutta method with the given steps."""
    S = np.array(S0, float)
    out = [S.copy()]
    for t0, t1 in zip(t[:-1], t[1:]):
        h = t1 - t0
        k1 = shape_rate(S, L_of_t(t0), p, lam_d)
        k2 = shape_rate(S + 0.5 * h * k1, L_of_t(t0 + 0.5 * h), p, lam_d)
        k3 = shape_rate(S + 0.5 * h * k2, L_of_t(t0 + 0.5 * h), p, lam_d)
        k4 = shape_rate(S + h * k3, L_of_t(t1), p, lam_d)
        S = S + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(S.copy())
    return np.array(out)


def particle_stress(E, S, p, eta_s=1.0, Gamma=1.0, a=1.0):
    """Particle stress per unit volume fraction, to first order in the deformation:
    2 eta_s [5 (p - 1)/(2p + 3)] E + [8/(2p + 3)] (Gamma / a) S."""
    eta_v = as_real_float(eta_s, "eta_s", positive=True)
    gam_v = as_real_float(Gamma, "Gamma", positive=True)
    a_v = as_real_float(a, "a", positive=True)
    return 2 * eta_v * high_frequency_coefficient(p) * np.asarray(E, float) + tension_coefficient(p) * gam_v / a_v * np.asarray(S, float)


def psi1_coefficient(p):
    """First normal stress coefficient of a dilute emulsion over eta_s lambda_d phi: (19p + 16)^2 / (40 (p + 1)^2)."""
    _check_p(p)
    p_arr = np.asarray(p, float)
    out = ((19.0 * p_arr + 16.0) / (p_arr + 1.0)) ** 2 / 40.0
    return float(out) if out.ndim == 0 else out


def dynamic_viscosity(omega, p, lam_d):
    """Complex intrinsic viscosity [eta'] - i [eta''] of a dilute emulsion in small-amplitude oscillation (one
    relaxation time tau).  Returns ([eta'], [eta''])."""
    from .chains import _maxwell_kernels

    lam_v = as_real_float(lam_d, "lam_d", positive=True)
    w_arr = as_real_array(omega, "omega")
    x = w_arr * lam_v * relaxation_factor(p)
    hi, lo = high_frequency_coefficient(p), taylor_coefficient(p)
    ks, kl = _maxwell_kernels(x)
    return hi + (lo - hi) * (1.0 - ks), (lo - hi) * kl


def critical_capillary_taylor(p):
    """Capillary number at which the first-order deformation reaches 1/2 (Taylor's estimate of bursting):
    8 (p + 1) / (19p + 16)."""
    _check_p(p)
    return 8 * (p + 1) / (19 * p + 16)
