"""Chapter 9: stable colloidal suspensions.  Particles that repel each other at a distance behave as larger hard
spheres: the effective size from the pair potential, the coefficient of phi^2 in the viscosity of charged spheres
(Russel 1978), the viscosity at higher concentration through the effective volume fraction, a scaling estimate of
shear thinning, and the high-frequency shear modulus from the pair potential.  NumPy only; SI units."""

import numpy as np

from .forces import EPS0, EPS_WATER, KB, T_ROOM, _trapezoid
from .hardspheres import krieger_dougherty

__all__ = ["screened_coulomb", "alpha", "closest_approach", "closest_approach_two_step", "barker_henderson_diameter",
           "effective_volume_fraction", "steric_effective_volume_fraction", "quadratic_coefficient",
           "low_shear_viscosity", "closest_approach_in_shear", "neighbour_distance", "high_frequency_modulus"]


def screened_coulomb(r, a, psi0, kap, eps_r=EPS_WATER, derivative=0):
    """Linearised screened Coulomb repulsion of two charged spheres with centres r apart:
    V = 4 pi eps a^2 psi0^2 exp(-kappa (r - 2a)) / r.  derivative = 1 or 2 returns dV/dr or d2V/dr2."""
    r = np.asarray(r, float)
    B = 4 * np.pi * eps_r * EPS0 * a**2 * psi0**2
    e = np.exp(-kap * (r - 2 * a))
    if derivative == 0:
        return B * e / r
    if derivative == 1:
        return -B * e * (kap * r + 1) / r**2
    if derivative == 2:
        return B * e * (kap**2 * r**2 + 2 * kap * r + 2) / r**3
    raise ValueError("derivative must be 0, 1 or 2")


def alpha(a, psi0, kap, eps_r=EPS_WATER, T=T_ROOM):
    """alpha = 4 pi eps psi0^2 a^2 kappa exp(2 a kappa) / k_B T, so that V / k_B T = alpha exp(-kappa r)/(kappa r)."""
    return 4 * np.pi * eps_r * EPS0 * psi0**2 * a**2 * kap * np.exp(2 * a * kap) / (KB * T)


def _log_alpha(a, psi0, kap, eps_r, T):
    return np.log(4 * np.pi * eps_r * EPS0 * psi0**2 * a**2 * kap / (KB * T)) + 2 * a * kap


def closest_approach(a, psi0, kap, energy=1.0, eps_r=EPS_WATER, T=T_ROOM):
    """Centre-to-centre distance L at which the repulsion equals energy * k_B T: the root of
    alpha exp(-kappa L)/(kappa L) = energy, by bisection (with ln alpha, to avoid overflow).  Not less than 2a."""
    if a <= 0 or kap <= 0 or energy <= 0 or T <= 0:
        raise ValueError("a, kap, energy and T must be positive")
    if psi0 == 0:
        return 2.0 * a
    la = _log_alpha(a, psi0, kap, eps_r, T) - np.log(energy)
    f = lambda x: la - x - np.log(x)                    # x = kappa L
    lo, hi = 2 * kap * a, max(la, 2 * kap * a) + 50.0
    if f(lo) <= 0:
        return 2 * a
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi) / kap


def closest_approach_two_step(a, psi0, kap, eps_r=EPS_WATER, T=T_ROOM):
    """Two steps of the iteration kappa L = ln(alpha / kappa L) started from ln(alpha):
    L = (1/kappa) ln[alpha / ln(alpha / ln alpha)]."""
    if a <= 0 or kap <= 0 or T <= 0:
        raise ValueError("a, kap and T must be positive")
    if psi0 == 0:
        return 2.0 * a
    la = _log_alpha(a, psi0, kap, eps_r, T)
    if la <= np.e:
        return 2.0 * a
    return max(2.0 * a, float((la - np.log(la - np.log(la))) / kap))


def barker_henderson_diameter(V_over_kT, r_min, r_max, n=20000):
    """Effective hard-sphere diameter of a soft repulsion (Barker and Henderson 1967):
    d = r_min + integral from r_min to r_max of [1 - exp(-V/k_B T)] dr, r_min being the hard core (2a)."""
    if r_min < 0 or r_max < r_min or n < 2:
        raise ValueError("need 0 <= r_min <= r_max and n >= 2")
    r = np.linspace(r_min, r_max, n)
    return float(r_min + _trapezoid(-np.expm1(-np.asarray(V_over_kT(r), dtype=float)), r))


def effective_volume_fraction(phi, L, a):
    """phi (L / 2a)^3: the volume fraction of hard spheres of diameter L."""
    return np.asarray(phi, float) * (L / (2 * a)) ** 3


def steric_effective_volume_fraction(phi, delta, a):
    """phi (1 + delta/a)^3 for a layer of thickness delta."""
    return np.asarray(phi, float) * (1 + delta / a) ** 3


def quadratic_coefficient(L_over_a):
    """Coefficient of phi^2 in the low-shear viscosity of charged spheres with closest approach L
    (Russel 1978): 2.5 + (3/40) (L/a)^5.  Far-field hydrodynamics only: 4.9 for hard spheres (L = 2a)."""
    return 2.5 + 3 / 40 * np.asarray(L_over_a, float) ** 5


def low_shear_viscosity(phi, L, a, phi_max=0.63):
    """Krieger-Dougherty relation with the effective volume fraction; nan at and above maximum packing."""
    pe = np.atleast_1d(effective_volume_fraction(phi, L, a))
    out = np.full(pe.shape, np.nan)
    ok = pe < phi_max
    out[ok] = krieger_dougherty(pe[ok], phi_max)
    return out if out.size > 1 else float(out[0])


def closest_approach_in_shear(a, psi0, kap, eta_s, rate, coefficient=6 * np.pi, eps_r=EPS_WATER):
    """Scaling estimate of the distance to which a shear flow pushes two charged spheres together: the repulsive
    force -dV/dr equals coefficient * eta_s a^2 rate (the coefficient 6 pi is an assumed scale).  Not less than 2a."""
    if a <= 0 or kap <= 0 or eta_s <= 0 or coefficient <= 0 or rate < 0:
        raise ValueError("a, kap, eta_s and coefficient must be positive and rate non-negative")
    if psi0 == 0:
        return 2.0 * a
    if rate == 0:
        return np.inf
    # Solve in log-force space so small shear rates never underflow exp(-kap * r)
    log_F = np.log(coefficient * eta_s * a**2 * rate)
    log_B = np.log(4 * np.pi * eps_r * EPS0 * a**2 * psi0**2) + 2 * kap * a
    g = lambda r: log_B - kap * r + np.log(kap * r + 1.0) - 2.0 * np.log(r) - log_F
    lo = 2.0 * a
    if g(lo) <= 0:
        return lo
    span = 200.0 / kap
    while g(lo + span) > 0:
        span *= 2.0
    hi = lo + span
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def neighbour_distance(phi, a, phi_m=0.7405):
    """Centre distance R of nearest neighbours in a regular arrangement that would be close packed (phi_m) at
    contact: R = 2a (phi_m/phi)^(1/3)."""
    return 2 * a * (phi_m / np.asarray(phi, float)) ** (1 / 3)


def high_frequency_modulus(phi, a, dV, d2V, z=12, phi_m=0.7405):
    """Shear modulus of an arrangement in which every particle has z neighbours at the distance R, deformed
    affinely and averaged over orientations: G = (n z / 30) [R^2 V''(R) + 4 R V'(R)], n = 3 phi / (4 pi a^3).
    dV and d2V are functions of r."""
    R = neighbour_distance(phi, a, phi_m)
    n = 3 * np.asarray(phi, float) / (4 * np.pi * a**3)
    return n * z / 30 * (R**2 * d2V(R) + 4 * R * dV(R))
