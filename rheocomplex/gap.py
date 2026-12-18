"""Particles in a gap: settling, Brownian diffusion and drift.

NumPy only.  The concentration c(y, t) of a dilute suspension across a gap 0 <= y <= h obeys
dc/dt = d/dy (D dc/dy - v c) with no flux through the walls.  Units: metres, seconds, kelvin, Pa s.
"""

import numpy as np

KB = 1.380649e-23   # J/K, Boltzmann constant
T_ROOM = 298.15     # K, assumed temperature

__all__ = [
    "KB", "T_ROOM", "stokes_einstein", "sedimentation_length", "peclet", "steady_settling_profile",
    "relaxation_time", "steady_profile_from_drift", "gaussian_profile", "radius_for_peclet",
    "ho_leal_K", "solve_transport",
]


def stokes_einstein(a, eta, T=T_ROOM):
    """Diffusion coefficient kT / (6 pi eta a) of a sphere of radius a in a liquid of viscosity eta."""
    if a <= 0 or eta <= 0 or T <= 0:
        raise ValueError("a, eta and T must be positive")
    return KB * T / (6 * np.pi * eta * a)


def sedimentation_length(a, delta_rho, eta, T=T_ROOM, g=9.81):
    """Length D / v_S = kT / (buoyant weight) over which Brownian motion carries a sphere against gravity."""
    v = 2 * abs(delta_rho) * g * a**2 / (9 * eta)
    if v == 0:
        return np.inf
    return stokes_einstein(a, eta, T) / v


def peclet(h, a, delta_rho, eta, T=T_ROOM, g=9.81):
    """Settling Peclet number h / (sedimentation length) = v_S h / D."""
    return h / sedimentation_length(a, delta_rho, eta, T, g)


def radius_for_peclet(pe, h, delta_rho, eta, T=T_ROOM, g=9.81):
    """Radius at which the settling Peclet number of a gap h equals pe (Pe is proportional to a^4)."""
    # Pe = h * (2 drho g a^2 / (9 eta)) * 6 pi eta a / (kT) = 4 pi drho g h a^3 / (3 kT)  -> a^3
    return (3 * KB * T * pe / (4 * np.pi * abs(delta_rho) * g * h)) ** (1 / 3)


def steady_settling_profile(y, h, pe):
    """Steady concentration c / c_mean of settling particles with diffusion: pe exp(-pe y/h) / (1 - exp(-pe)).
    Gravity points towards y = 0; pe may be zero (uniform)."""
    y = np.asarray(y, dtype=float)
    if abs(pe) < 1e-12:
        return np.ones_like(y)
    return pe * np.exp(-pe * y / h) / (-np.expm1(-pe))


def relaxation_time(h, D, v):
    """Slowest relaxation time of the no-flux problem with constant drift v: 1 / (v^2/(4D) + pi^2 D / h^2)."""
    return 1.0 / (v**2 / (4 * D) + np.pi**2 * D / h**2)


def steady_profile_from_drift(drift, D, h, n=2001):
    """Steady profile c / c_mean for a drift velocity function drift(y), from c ~ exp(integral of drift / D).
    Returns (y, c) on n points (trapezoidal rule)."""
    y = np.linspace(0, h, n)
    v = np.asarray(drift(y), dtype=float)
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(y))]) / D
    c = np.exp(phi - phi.max())
    c /= np.sum(0.5 * (c[1:] + c[:-1]) * np.diff(y)) / h
    return y, c


def gaussian_profile(y, h, lam):
    """Steady profile exp(-lam xi^2) / mean for the linear drift v = -V xi, xi = 2y/h - 1, lam = V h / (4 D)
    (drift towards the centre when lam > 0)."""
    y = np.asarray(y, dtype=float)
    xi = 2 * y / h - 1
    xs = np.linspace(-1, 1, 20001)
    mean = np.sum(0.5 * (np.exp(-lam * xs[1:] ** 2) + np.exp(-lam * xs[:-1] ** 2)) * np.diff(xs)) / 2
    return np.exp(-lam * xi**2) / mean


def ho_leal_K(rho_p, u_bar, a, h, T=T_ROOM):
    """Migration number K = rho_p u_bar^2 a^4 / (h k T) of Ho and Leal, with u_bar the mean speed that
    their criterion uses (1/2 of the largest speed in Couette flow, 2/3 in plane Poiseuille flow)."""
    return rho_p * u_bar**2 * a**4 / (h * KB * T)


def _thomas(lower, diag, upper, rhs):
    n = len(diag)
    cp = np.empty(n - 1)
    dp = np.empty(n)
    cp[0] = upper[0] / diag[0]
    dp[0] = rhs[0] / diag[0]
    for i in range(1, n):
        den = diag[i] - lower[i - 1] * cp[i - 1]
        if i < n - 1:
            cp[i] = upper[i] / den
        dp[i] = (rhs[i] - lower[i - 1] * dp[i - 1]) / den
    x = np.empty(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def solve_transport(c0, D, v, h, t_end, dt, theta=0.5, save_times=()):
    """Finite-volume solution of dc/dt = d/dy(D dc/dy - v c) with no flux at y = 0 and y = h.

    c0 holds the n cell averages at t = 0; v is a number or a function of y evaluated at the cell faces.
    Central fluxes, second order in space; theta = 0.5 (Crank-Nicolson, second order in time) or 1 (backward
    Euler).  The total of c is conserved to rounding.  Returns (y cell centres, c at t_end, list of c at save_times)."""
    c = np.array(c0, dtype=float)
    n = len(c)
    d = h / n
    yc = (np.arange(n) + 0.5) * d
    yf = np.arange(1, n) * d
    vf = np.full(n - 1, float(v)) if np.isscalar(v) else np.asarray(v(yf), dtype=float)
    # flux at interior face i+1/2:  J = v (c_i + c_{i+1})/2 - D (c_{i+1} - c_i)/d ;  dc_i/dt = -(J_{i+1/2} - J_{i-1/2})/d
    a_lo = np.zeros(n); a_di = np.zeros(n); a_up = np.zeros(n)   # dc/dt = A c
    for i in range(n - 1):                                         # face between i and i+1
        # -J/d contributes to cell i, +J/d to cell i+1
        a_di[i] += -(vf[i] / 2 + D / d) / d
        a_up[i] += (-(vf[i] / 2) + D / d) / d
        a_lo[i + 1] += (vf[i] / 2 + D / d) / d
        a_di[i + 1] += ((vf[i] / 2) - D / d) / d
    nsteps = int(round(t_end / dt))
    if abs(nsteps * dt - t_end) > 1e-9 * max(t_end, dt):
        raise ValueError("t_end must be a multiple of dt")
    saves = {int(round(t / dt)): t for t in save_times}
    out = []
    lo, di, up = -theta * dt * a_lo[1:], 1 - theta * dt * a_di, -theta * dt * a_up[:-1]
    for k in range(1, nsteps + 1):
        rhs = c + (1 - theta) * dt * (a_di * c + np.r_[0.0, a_lo[1:] * c[:-1]] + np.r_[a_up[:-1] * c[1:], 0.0])
        c = _thomas(lo, di, up, rhs)
        if k in saves:
            out.append(c.copy())
    return yc, c, out
