"""Dilute suspension of rigid spheres: the Einstein viscosity and the limits of a dilute test.

NumPy only.  Lengths in metres, viscosity in Pa s, densities in kg/m^3.  The Stokes
solution of a rigid sphere in a linear strain flow is written in closed form; the
stresslet, the relative viscosity laws, the settling time and the checks on the
dilute window follow from it.
"""

import numpy as np

from ._validation import as_real_array, as_real_float

G = 9.81  # m/s^2, standard gravity

__all__ = [
    "G", "disturbance_velocity", "total_velocity", "disturbance_pressure", "surface_traction",
    "stresslet", "relative_viscosity_einstein", "relative_viscosity_batchelor",
    "extensional_viscosity_ratio", "stokes_velocity", "settling_time", "particle_reynolds",
    "dilute_window", "intrinsic_viscosity_extrapolation", "einstein_error",
]


def _check_traceless_symmetric(E):
    E = np.asarray(E, dtype=float)
    if E.shape != (3, 3) or not np.allclose(E, E.T) or abs(np.trace(E)) > 1e-12 * (1 + np.abs(E).max()):
        raise ValueError("E must be a symmetric traceless 3 x 3 matrix")
    return E


def total_velocity(x, E, a=1.0):
    """Velocity of the fluid at the points x (n, 3) about a fixed rigid sphere of radius a
    in the ambient linear flow u = E.x (E symmetric, traceless).  Zero on |x| = a."""
    if a <= 0:
        raise ValueError("a must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, dtype=float))
    r = np.linalg.norm(x, axis=1)[:, None]
    if np.any(r < a * (1 - 1e-12)):
        raise ValueError("points must lie outside the sphere")
    Ex = x @ E.T
    xEx = np.sum(x * Ex, axis=1)[:, None]
    return Ex - 2.5 * a**3 * xEx * x / r**5 - a**5 * (Ex / r**5 - 2.5 * xEx * x / r**7)


def disturbance_velocity(x, E, a=1.0):
    """Velocity disturbance u' = u - E.x caused by the sphere."""
    if a <= 0:
        raise ValueError("a must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, dtype=float))
    r = np.linalg.norm(x, axis=1)[:, None]
    if np.any(r < a * (1 - 1e-12)):
        raise ValueError("points must lie outside the sphere")
    Ex = x @ E.T
    xEx = np.sum(x * Ex, axis=1)[:, None]
    return -2.5 * a**3 * xEx * x / r**5 - a**5 * (Ex / r**5 - 2.5 * xEx * x / r**7)


def disturbance_pressure(x, E, eta=1.0, a=1.0):
    """Pressure disturbance of the sphere in the linear strain flow."""
    if a <= 0 or eta <= 0:
        raise ValueError("a and eta must be positive")
    E = _check_traceless_symmetric(E)
    x = np.atleast_2d(np.asarray(x, dtype=float))
    r = np.linalg.norm(x, axis=1)
    if np.any(r < a * (1 - 1e-12)):
        raise ValueError("points must lie outside the sphere")
    return -5.0 * eta * a**3 * np.einsum("ni,ij,nj->n", x, E, x) / r**5


def surface_traction(n, E, eta=1.0):
    """Force per area that the fluid exerts on the sphere surface with outward unit normal n,
    apart from the isotropic pressure: f = 5 eta E.n (see Section 1.2)."""
    if eta <= 0:
        raise ValueError("eta must be positive")
    E = _check_traceless_symmetric(E)
    n_arr = np.atleast_2d(np.asarray(n, dtype=float))
    if not np.allclose(np.linalg.norm(n_arr, axis=1), 1.0, atol=1e-6):
        raise ValueError("n must consist of unit normal vectors")
    return 5.0 * eta * n_arr @ E.T


def stresslet(E, eta=1.0, a=1.0):
    """Symmetric stresslet S = (20 pi / 3) eta a^3 E of one rigid sphere in the strain E."""
    if a <= 0 or eta <= 0:
        raise ValueError("a and eta must be positive")
    return 20.0 * np.pi / 3.0 * eta * a**3 * _check_traceless_symmetric(E)


def relative_viscosity_einstein(phi):
    """Einstein law, eta / eta_s = 1 + 5 phi / 2, valid for phi well below 0.05."""
    phi_in = phi
    phi = as_real_array(phi, "phi")
    if np.any(phi < 0) or np.any(phi > 0.74):
        raise ValueError("volume fraction must lie between 0 and 0.74")
    out = 1.0 + 2.5 * phi
    return float(out) if np.ndim(phi_in) == 0 else out


def relative_viscosity_batchelor(phi, k2=6.2):
    """Einstein law with the second-order term k2 phi^2 (k2 = 6.2: Brownian spheres, Batchelor 1977;
    7.6: weak Brownian motion in pure straining, Batchelor and Green 1972)."""
    phi_in = phi
    phi = as_real_array(phi, "phi")
    k2_v = as_real_float(k2, "k2")
    if np.any(phi < 0) or np.any(phi > 0.74):
        raise ValueError("volume fraction must lie between 0 and 0.74")
    out = 1.0 + 2.5 * phi + k2_v * phi**2
    return float(out) if np.ndim(phi_in) == 0 else out


def einstein_error(phi, k2=6.2):
    """Relative error of the Einstein law against the law with the phi^2 term (cancellation-free at tiny phi)."""
    phi_in = phi
    phi_arr = as_real_array(phi, "phi")
    k2_v = as_real_float(k2, "k2")
    denom = relative_viscosity_batchelor(phi_arr, k2_v)
    out = (k2_v * (phi_arr ** 2)) / denom
    return float(out) if np.ndim(phi_in) == 0 else out


def extensional_viscosity_ratio(phi):
    """Uniaxial extensional viscosity over the extensional viscosity of the fluid (3 eta_s):
    the dilute suspension is Newtonian, so it equals 1 + 5 phi / 2."""
    return relative_viscosity_einstein(phi)


def stokes_velocity(a, delta_rho, eta, g=G):
    """Terminal speed 2 delta_rho g a^2 / (9 eta) of a sphere (sign: positive when heavier)."""
    if a <= 0 or eta <= 0:
        raise ValueError("a and eta must be positive")
    return 2.0 * delta_rho * g * a**2 / (9.0 * eta)


def settling_time(h, a, delta_rho, eta, fraction=0.1, g=G):
    """Time for a sphere to settle through the fraction `fraction` of the height h at the Stokes speed."""
    if h <= 0 or fraction < 0:
        raise ValueError("h must be positive and fraction non-negative")
    v = abs(stokes_velocity(a, delta_rho, eta, g))
    if v == 0:
        return np.inf
    return fraction * h / v


def particle_reynolds(rho, shear_rate, a, eta):
    """Particle Reynolds number rho |gamma_dot| a^2 / eta."""
    if rho <= 0 or a <= 0 or eta <= 0:
        raise ValueError("rho, a and eta must be positive")
    return rho * np.abs(shear_rate) * a**2 / eta


def dilute_window(a, gap, height, rho_s, rho_p, eta, shear_rate, test_time, g=G):
    """Check a dilute test against three limits.

    Returns a dict with the fraction of the sample height that a sphere settles during the test, the particle
    Reynolds number and the ratio a / gap, each with a Boolean flag (settled fraction < 0.1, Re_p < 0.1,
    a / gap < 0.01), and `ok` for all three together."""
    if gap <= 0 or height <= 0 or rho_s <= 0 or rho_p <= 0 or test_time < 0:
        raise ValueError("gap, height, rho_s and rho_p must be positive and test_time non-negative")
    v = abs(stokes_velocity(a, rho_p - rho_s, eta, g))
    settled = v * test_time / height
    re = float(particle_reynolds(rho_s, shear_rate, a, eta))
    ratio = a / gap
    return {
        "settled": settled, "settled_ok": bool(settled < 0.1),
        "Re_p": re, "Re_ok": bool(re < 0.1),
        "a_over_gap": ratio, "gap_ok": bool(ratio < 0.01),
        "ok": bool(settled < 0.1 and re < 0.1 and ratio < 0.01),
    }


def intrinsic_viscosity_extrapolation(phi, eta_r, phi_max=None):
    """Intrinsic viscosity [eta] from relative viscosities by a straight-line fit of the reduced
    viscosity (eta_r - 1) / phi against phi over the points with phi <= phi_max, extrapolated to phi = 0."""
    phi = np.asarray(phi, dtype=float)
    eta_r = np.asarray(eta_r, dtype=float)
    if phi.shape != eta_r.shape or np.any(phi <= 0):
        raise ValueError("phi and eta_r must have equal shape and phi must be positive")
    m = np.ones_like(phi, bool) if phi_max is None else phi <= phi_max
    if m.sum() < 2:
        raise ValueError("at least two points are needed")
    slope, icpt = np.polyfit(phi[m], (eta_r[m] - 1) / phi[m], 1)
    return icpt, slope
