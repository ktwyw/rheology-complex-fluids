"""Orientation of rigid spheroids in a linear flow: Jeffery orbits, rotary diffusion and Brownian orientation.

NumPy only.  The axis of symmetry of a spheroid is the unit vector ``e``; ``r = a / b`` is the axis ratio (semi-axis
along the symmetry axis over the equatorial semi-axis), so that ``r > 1`` is prolate and ``r < 1`` oblate.  In simple
shear ``u_1 = gamma_dot * x_2`` the angle ``phi`` is measured in the flow-gradient plane from the gradient axis, so that
``e = (sin phi, cos phi, 0)`` and ``phi = 90 degrees`` is alignment with the flow."""

import numpy as np

__all__ = ["KB", "T_ROOM", "shape_factor", "jeffery_rate", "phidot_planar", "phi_planar", "period", "orbit_constant",
           "time_fraction", "rotational_friction", "rotary_diffusion", "rotary_diffusion_sphere",
           "rotary_diffusion_disk", "rotary_diffusion_rod", "planar_distribution", "planar_distribution_spectral",
           "low_pe_e1e2", "simulate_orientations"]

KB = 1.380649e-23      # J/K
T_ROOM = 298.15        # K (assumed)


def _check_r(r):
    r = np.asarray(r, float)
    if np.any(r <= 0):
        raise ValueError("the axis ratio must be positive")
    return r


def shape_factor(r):
    """beta = (r^2 - 1) / (r^2 + 1): 0 for a sphere, tends to 1 for a long rod and to -1 for a thin disk."""
    r = _check_r(r)
    return (r**2 - 1) / (r**2 + 1)


def jeffery_rate(e, L, r):
    """Rate of change of the unit vector e (shape (..., 3)) of a spheroid in the flow u = L.x (Jeffery 1922):
    de/dt = W.e + beta (E.e - e (e.E.e)), with E and W the symmetric and antisymmetric parts of L."""
    L = np.asarray(L, float)
    E, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
    e = np.asarray(e, float)
    Ee = e @ E.T
    return e @ W.T + shape_factor(r) * (Ee - e * np.sum(e * Ee, axis=-1, keepdims=True))


def phidot_planar(phi, r, gamma_dot):
    """Rotation rate of the axis in the plane of shear, d phi/dt = gamma_dot (r^2 cos^2 phi + sin^2 phi) / (r^2 + 1)."""
    r = _check_r(r)
    return gamma_dot * (r**2 * np.cos(phi) ** 2 + np.sin(phi) ** 2) / (r**2 + 1)


def _lift_psi(phi, r):
    """Smooth continuous lift of psi = arctan(tan(phi) / r) without branch-cut jumps."""
    phi = np.asarray(phi, float)
    return phi + np.arctan2((1.0 - r) * np.sin(phi) * np.cos(phi), r * np.cos(phi) ** 2 + np.sin(phi) ** 2)


def phi_planar(t, r, gamma_dot, phi0=0.0):
    """Closed solution tan(phi) = r tan(gamma_dot t / (r + 1/r) + psi0), tan(psi0) = tan(phi0)/r, as a continuous angle."""
    r = _check_r(r)
    psi = gamma_dot * np.asarray(t, float) / (r + 1.0 / r) + _lift_psi(phi0, r)
    phi = psi + np.arctan2((r - 1.0) * np.sin(psi) * np.cos(psi), np.cos(psi) ** 2 + r * np.sin(psi) ** 2)
    return phi if np.ndim(psi) else float(phi)


def period(r, gamma_dot):
    """Period of the Jeffery orbit T = (2 pi / gamma_dot) (r + 1/r)."""
    r = _check_r(r)
    if gamma_dot <= 0:
        raise ValueError("gamma_dot must be positive")
    return 2 * np.pi / gamma_dot * (r + 1 / r)


def orbit_constant(e, r):
    """Constant of the Jeffery orbit, C = sqrt(e1^2 + r^2 e2^2) / (r |e3|); infinite for an axis in the plane of shear."""
    e = np.asarray(e, float)
    r = _check_r(r)
    with np.errstate(divide="ignore"):
        return np.sqrt(e[..., 0] ** 2 + r**2 * e[..., 1] ** 2) / (r * np.abs(e[..., 2]))


def time_fraction(r, phi_lo, phi_hi):
    """Fraction of one period in which the axis, rotating in the plane of shear, lies between phi_lo and phi_hi
    (angles from the gradient axis); the time is proportional to psi = arctan(tan(phi) / r).  Because e and -e are the
    same orientation, the fraction counts the interval and its opposite: it is the fraction of the period in which the
    axis lies in either."""
    r = _check_r(r)
    out = (_lift_psi(phi_hi, r) - _lift_psi(phi_lo, r)) / np.pi
    return float(out) if np.ndim(out) == 0 else out


def rotational_friction(a, b, eta=1.0):
    """Rotational friction coefficient of a spheroid about an axis through its centre perpendicular to the axis of
    symmetry (Perrin 1934): zeta = 32 pi eta (a^4 - b^4) / (3 [(2a^2 - b^2) S - 2a]), a = semi-axis of symmetry,
    b = equatorial semi-axis, S = 2 ln((a + xi)/b)/xi with xi = sqrt(a^2-b^2) (prolate) or 2 arctan(xi/a)/xi with
    xi = sqrt(b^2-a^2) (oblate)."""
    if a <= 0 or b <= 0 or eta <= 0:
        raise ValueError("semi-axes and viscosity must be positive")
    eps = a / b - 1.0
    if abs(eps) < 1e-2:
        return 8 * np.pi * eta * b**3 * (
            1.0 + 1.2 * eps + (12.0 / 35.0) * eps**2 - (2.0 / 175.0) * eps**3 + (8.0 / 1925.0) * eps**4
        )
    if a > b:
        xi = np.sqrt(a * a - b * b)
        S = 2 * np.log((a + xi) / b) / xi
    else:
        xi = np.sqrt(b * b - a * a)
        S = 2 * np.arctan(xi / a) / xi
    return 32 * np.pi * eta * (a**4 - b**4) / (3 * ((2 * a * a - b * b) * S - 2 * a))


def rotary_diffusion(a, b, eta, T=T_ROOM):
    """Rotary diffusion coefficient of the axis of a spheroid, D_r = k_B T / zeta (Einstein relation), in 1/s."""
    return KB * T / rotational_friction(a, b, eta)


def rotary_diffusion_sphere(a, eta, T=T_ROOM):
    """D_r = k_B T / (8 pi eta a^3)."""
    return KB * T / (8 * np.pi * eta * a**3)


def rotary_diffusion_disk(b, eta, T=T_ROOM):
    """Thin circular disk of radius b: D_r = 3 k_B T / (32 eta b^3)."""
    return 3 * KB * T / (32 * eta * b**3)


def rotary_diffusion_rod(a, r, eta, T=T_ROOM):
    """Long thin prolate spheroid of semi-axis a and axis ratio r >> 1: D_r = 3 k_B T (ln 2r - 1/2) / (8 pi eta a^3)."""
    if r <= 1:
        raise ValueError("the long-rod formula needs r > 1")
    return 3 * KB * T * (np.log(2 * r) - 0.5) / (8 * np.pi * eta * a**3)


def _G(phi, r):
    # integral of d phi/dt / gamma_dot: G = phi/2 + beta sin(2 phi)/4
    return phi / 2 + shape_factor(r) * np.sin(2 * phi) / 4


def planar_distribution(Pe, r, n=720, m=4000):
    """Steady distribution f(phi) of an axis confined to the plane of shear with rotary diffusion (D_r = 1, shear rate Pe),
    from the closed solution f(phi) ~ int_phi^{phi+pi} exp(Pe [G(phi) - G(s)]) ds (sinh-clustered midpoint quadrature
    with m points), normalised to int_0^pi f d phi = 1.  Returns (phi, f) on n points of [0, pi)."""
    if Pe < 0:
        raise ValueError("Pe must be non-negative")
    phi = np.arange(n) * np.pi / n
    u = (np.arange(m) + 0.5) / m
    if Pe < 1e-2:
        s = np.pi * u
        ds = np.full(m, np.pi / m)
    else:
        k = float(np.log1p(Pe)) + 1.0
        sh_k = float(np.sinh(k))
        s = np.pi * np.sinh(k * u) / sh_k
        ds = (np.pi * k / (m * sh_k)) * np.cosh(k * u)
    Gp = _G(phi, r)
    f = np.empty(n)
    for idx, (p, gp) in enumerate(zip(phi, Gp)):
        f[idx] = np.sum(np.exp(np.maximum(Pe * (gp - _G(p + s, r)), -745.0)) * ds)
    f /= np.sum(f) * np.pi / n
    return phi, f


def planar_distribution_spectral(Pe, r, n=128):
    """The same distribution from the Fourier collocation of f'' - Pe (g f)' = 0 on the circle of period pi
    (null vector of the discrete operator, normalised as above).  Returns (phi, f)."""
    if Pe < 0:
        raise ValueError("Pe must be non-negative")
    phi = np.arange(n) * np.pi / n
    k = np.fft.fftfreq(n, d=1.0 / n) * 2          # wave numbers for period pi
    Fm = np.fft.fft(np.eye(n), axis=0)
    D1 = np.real(np.fft.ifft(1j * k[:, None] * Fm, axis=0))
    D2 = np.real(np.fft.ifft(-(k[:, None] ** 2) * Fm, axis=0))
    g = np.diag(phidot_planar(phi, r, 1.0))
    A = D2 - Pe * D1 @ g
    A = np.vstack([A, np.ones(n)])
    rhs = np.zeros(n + 1)
    rhs[-1] = n / np.pi
    f = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return phi, f


def low_pe_e1e2(r, Pe):
    """Small-Pe limit of <e1 e2> in simple shear for free three-dimensional rotation: beta Pe / 30 (D_r = 1, shear rate Pe)."""
    return shape_factor(r) * Pe / 30.0


def simulate_orientations(r, Pe, n=20000, dt=2e-3, t_end=3.0, t_avg=1.0, planar=False, seed=1):
    """Brownian simulation of n axes in simple shear (D_r = 1, shear rate Pe) with the Euler-Maruyama scheme
    (Ito: de = [Jeffery - 2 e] dt + sqrt(2) (I - e e) dW, renormalised) or, for planar=True, d phi = Pe g dt + sqrt(2) dW.
    The axes start isotropic (random in the plane for planar=True).  Returns the averages over the particles and over
    the times t >= t_avg of (e1 e2, e1^2, e2^2, e3^2) as an array of four numbers, and the final axes."""
    if n < 1 or dt <= 0 or t_avg < 0 or t_end <= t_avg:
        raise ValueError("need n >= 1, dt > 0, and 0 <= t_avg < t_end")
    steps = int(round(t_end / dt))
    start = int(round(t_avg / dt))
    if steps <= start:
        raise ValueError("t_end - t_avg must span at least one time step dt")
    rng = np.random.default_rng(seed)
    L = np.zeros((3, 3))
    L[0, 1] = Pe
    if planar:
        phi = rng.uniform(0, np.pi, n)
    else:
        e = rng.normal(size=(n, 3))
        e /= np.linalg.norm(e, axis=1, keepdims=True)
    acc, count = np.zeros(4), 0
    for k in range(steps):
        if planar:
            phi = phi + phidot_planar(phi, r, Pe) * dt + np.sqrt(2 * dt) * rng.normal(size=n)
        else:
            xi = rng.normal(size=(n, 3))
            xi -= np.sum(xi * e, axis=1, keepdims=True) * e
            e = e + (jeffery_rate(e, L, r) - 2 * e) * dt + np.sqrt(2 * dt) * xi
            e /= np.linalg.norm(e, axis=1, keepdims=True)
        if k >= start:
            if planar:
                acc += [np.mean(np.sin(phi) * np.cos(phi)), np.mean(np.sin(phi) ** 2), np.mean(np.cos(phi) ** 2), 0.0]
            else:
                acc += [np.mean(e[:, 0] * e[:, 1]), np.mean(e[:, 0] ** 2), np.mean(e[:, 1] ** 2), np.mean(e[:, 2] ** 2)]
            count += 1
    return acc / count, (phi if planar else e)
