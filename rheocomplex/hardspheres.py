"""Chapter 7: Brownian hard spheres.  The viscosity against the volume fraction (Krieger and Dougherty 1959), the
flow curve between the two Newtonian plateaus (Krieger 1972), the equation of state of hard spheres, and a
Brownian dynamics simulation of hard spheres in shear without hydrodynamic interactions.  NumPy only."""

import numpy as np

from ._validation import as_real_array, as_real_float

__all__ = ["PHI_MAX_LOW", "PHI_MAX_HIGH", "krieger_dougherty", "kd_quadratic_coefficient", "batchelor",
           "phi_from_viscosity", "reduced_stress", "viscosity_at_stress", "viscosity_at_rate", "carnahan_starling",
           "contact_value", "brownian_viscosity_no_hi", "brownian_dynamics", "fit_krieger_dougherty"]

PHI_MAX_LOW = 0.63       # maximum packing at low shear rates (value used with Eq. 7.1)
PHI_MAX_HIGH = 0.71      # maximum packing at high shear rates


def krieger_dougherty(phi, phi_max=PHI_MAX_LOW, intrinsic=2.5):
    """Relative viscosity (1 - phi/phi_max)^(-intrinsic phi_max); refuses phi >= phi_max."""
    phi = np.asarray(phi, float)
    if np.any(phi < 0) or np.any(phi >= phi_max):
        raise ValueError("need 0 <= phi < phi_max")
    return (1 - phi / phi_max) ** (-intrinsic * phi_max)


def kd_quadratic_coefficient(phi_max, intrinsic=2.5):
    """Coefficient of phi^2 in the expansion of the Krieger-Dougherty relation: k (k + 1/phi_max) / 2."""
    return 0.5 * intrinsic * (intrinsic + 1 / phi_max)


def batchelor(phi):
    """1 + 2.5 phi + 6.2 phi^2 (Brownian spheres at low shear rate, Batchelor 1977)."""
    phi = np.asarray(phi, float)
    return 1 + 2.5 * phi + 6.2 * phi**2


def phi_from_viscosity(eta_r, phi_max=PHI_MAX_LOW, intrinsic=2.5):
    """Volume fraction that gives the relative viscosity eta_r in the Krieger-Dougherty relation."""
    eta_in = eta_r
    eta_arr = as_real_array(eta_r, "eta_r")
    pm_v = as_real_float(phi_max, "phi_max", positive=True)
    intr_v = as_real_float(intrinsic, "intrinsic", positive=True)
    if np.any(eta_arr < 1.0):
        raise ValueError("the relative viscosity must be at least 1")
    out = pm_v * (-np.expm1(-np.log(eta_arr) / (intr_v * pm_v)))
    return float(out) if np.ndim(eta_in) == 0 else out


def reduced_stress(sigma, a, T=298.15):
    """sigma a^3 / k_B T."""
    return sigma * a**3 / (1.380649e-23 * T)


def viscosity_at_stress(sigma_r, eta0, eta_inf, sigma_c):
    """Flow curve at the reduced stress sigma_r: eta_inf + (eta0 - eta_inf) / (1 + sigma_r / sigma_c)."""
    if eta0 < eta_inf or sigma_c <= 0:
        raise ValueError("need eta0 >= eta_inf and sigma_c > 0")
    return eta_inf + (eta0 - eta_inf) / (1 + np.asarray(sigma_r, float) / sigma_c)


def viscosity_at_rate(pe, eta0, eta_inf, sigma_c):
    """The same flow curve at a given Peclet number pe = eta_s gamma_dot a^3 / k_B T, for which
    sigma_r = eta_r pe: the positive root of b eta^2 + (1 - b eta_inf) eta - eta0 = 0 with b = pe / sigma_c."""
    if eta0 < eta_inf or sigma_c <= 0:
        raise ValueError("need eta0 >= eta_inf and sigma_c > 0")
    pe_arr = np.asarray(pe, float)
    if np.any(pe_arr < 0):
        raise ValueError("pe must be non-negative")
    b = pe_arr / sigma_c
    c = 1.0 - b * eta_inf
    disc = np.sqrt(c**2 + 4.0 * b * eta0)
    b_safe = np.where(c < 0.0, b, 1.0)
    out = np.where(c >= 0.0, 2.0 * eta0 / (c + disc), (-c + disc) / (2.0 * b_safe))
    return float(out) if np.ndim(pe) == 0 else out


def carnahan_starling(phi):
    """Compressibility factor Pi / (n k_B T) of the hard-sphere fluid (Carnahan and Starling 1969)."""
    phi = np.asarray(phi, float)
    if np.any(phi < 0) or np.any(phi >= 1):
        raise ValueError("need 0 <= phi < 1")
    return (1 + phi + phi**2 - phi**3) / (1 - phi) ** 3


def contact_value(phi):
    """Pair distribution at contact from the same equation of state, (1 - phi/2) / (1 - phi)^3."""
    phi = np.asarray(phi, float)
    if np.any(phi < 0) or np.any(phi >= 1):
        raise ValueError("need 0 <= phi < 1")
    return (1 - phi / 2) / (1 - phi) ** 3


def brownian_viscosity_no_hi(phi):
    """Estimate of the Brownian (thermodynamic) part of the low-shear relative viscosity of hard spheres without
    hydrodynamic interactions, (12/5) phi^2 g(2a): exact in the dilute limit, an estimate otherwise."""
    return 2.4 * np.asarray(phi, float) ** 2 * contact_value(phi)


def _start(N, L, rng):
    """Starting configuration without overlaps: random sequential insertion, or a cubic lattice if that fails."""
    pts = []
    for _ in range(200 * N):
        c = rng.uniform(0, L, 3)
        if pts:
            d = np.array(pts) - c
            d -= np.round(d / L) * L
            if np.min(np.sum(d * d, axis=1)) < 4.0:
                continue
        pts.append(c)
        if len(pts) == N:
            return np.array(pts)
    m = int(np.ceil(N ** (1 / 3)))
    if L / m < 2.0:
        raise ValueError("volume fraction too high for the starting configuration")
    g = (np.arange(m) + 0.5) * L / m
    lat = np.array(np.meshgrid(g, g, g, indexing="ij")).reshape(3, -1).T
    return lat[rng.permutation(len(lat))[:N]]


def brownian_dynamics(N=108, phi=0.3, pe=0.0, dt=2e-4, steps=4000, equil=1000, seed=1):
    """Brownian dynamics of N hard spheres of radius 1 in a periodic box, in simple shear u1 = gamma_dot x2 with
    sheared (Lees-Edwards) images, without hydrodynamic interactions.  Units: radius a, time a^2/D_0, energy k_B T,
    so that pe = gamma_dot a^2 / D_0.  Each step moves the spheres with the flow and a random displacement and then
    separates every overlapping pair along its line of centres ('potential-free' algorithm); the displacements
    needed give the hard-sphere stress.

    Returns a dictionary: compressibility factor Z, hard-sphere shear stress sxy in units of n k_B T (per-step
    samples and mean), first normal stress difference n1 (same units), and the number of samples."""
    if N < 2 or not (0 < phi < 0.74) or dt <= 0 or equil < 0 or steps <= equil:
        raise ValueError("need N >= 2, 0 < phi < 0.74, dt > 0, and steps > equil >= 0")
    rng = np.random.default_rng(seed)
    L = (N * 4 * np.pi / 3 / phi) ** (1 / 3)
    x = _start(N, L, rng)
    iu = np.triu_indices(N, 1)
    strain = 0.0
    S = np.zeros((3, 3))
    sxy_samples = []
    count = 0
    for step in range(steps):
        x = x + np.sqrt(2 * dt) * rng.normal(size=(N, 3))
        x[:, 0] += pe * x[:, 1] * dt
        strain = (strain + pe * dt) % 1.0
        sweep_S = np.zeros((3, 3))
        for _ in range(12):
            d = x[iu[0]] - x[iu[1]]
            ny = np.round(d[:, 1] / L)
            d[:, 0] -= ny * strain * L
            d[:, 1] -= ny * L
            d[:, 0] -= np.round(d[:, 0] / L) * L
            d[:, 2] -= np.round(d[:, 2] / L) * L
            r2 = np.sum(d * d, axis=1)
            ov = np.nonzero(r2 < 4.0)[0]
            if ov.size == 0:
                break
            r = np.sqrt(r2[ov])
            push = ((2.0 - r) / r)[:, None] * d[ov]              # relative displacement that restores contact
            np.add.at(x, iu[0][ov], 0.5 * push)
            np.add.at(x, iu[1][ov], -0.5 * push)
            sweep_S += d[ov].T @ push
        # wrap into the sheared cell
        ny = np.floor(x[:, 1] / L)
        x[:, 0] -= ny * strain * L
        x[:, 1] -= ny * L
        x[:, 0] -= np.floor(x[:, 0] / L) * L
        x[:, 2] -= np.floor(x[:, 2] / L) * L
        if step >= equil:
            # stress = n k_B T [ -I - (1 / (2 N dt)) sum over pairs of r (relative displacement) ] with friction 1
            S += sweep_S
            sxy_samples.append(-sweep_S[0, 1] / (2 * N * dt))
            count += 1
    S = S / (2 * N * dt * count)                                   # in units of n k_B T, sign: pressure positive
    return {"Z": 1 + np.trace(S) / 3, "sxy": -0.5 * (S[0, 1] + S[1, 0]), "n1": -(S[0, 0] - S[1, 1]),
            "sxy_samples": np.array(sxy_samples), "samples": count, "box": L}


def fit_krieger_dougherty(phi, eta_r, intrinsic=2.5):
    """Least-squares fit of phi_max in the Krieger-Dougherty relation to data (in the logarithm of the viscosity),
    by a search over phi_max.  Returns (phi_max, rms deviation of ln eta_r)."""
    phi, eta_r = np.asarray(phi, float), np.asarray(eta_r, float)
    grid = np.linspace(phi.max() * 1.0005, 0.999, 20000)
    res = [np.sqrt(np.mean((np.log(eta_r) + intrinsic * pm * np.log(1 - phi / pm)) ** 2)) for pm in grid]
    k = int(np.argmin(res))
    return float(grid[k]), float(res[k])
