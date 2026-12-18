"""Chapter 8: particle size distribution and maximum packing.  The ideal packing of binary and multimodal mixtures
(Furnas 1931), a simulated random close packing of spheres of one or two sizes (overlap removal with a contracting
outer diameter, after Jodrey and Tory 1985), the viscosity of bimodal suspensions (through the maximum packing, and
by the method of Farris 1968), and fibres in extension (Batchelor 1971).  NumPy only."""

import numpy as np

from .hardspheres import krieger_dougherty

__all__ = ["ideal_binary_packing", "ideal_binary_optimum", "ideal_multimodal_packing", "random_close_packing",
           "coordination", "bimodal_viscosity", "farris_viscosity", "fibre_extensional_viscosity",
           "fibre_extensional_viscosity_dilute"]


def ideal_binary_packing(xi, phi_m=0.63):
    """Maximum packing of a mixture of large spheres and much smaller ones (size ratio -> infinity); xi is the
    fraction of the solid volume that is small.  The smaller of phi_m / (1 - xi) (small spheres in the voids of the
    packed large ones) and 1 / (1 - xi + xi/phi_m) (large spheres dispersed in the packed small ones)."""
    xi = np.asarray(xi, float)
    if np.any(xi < 0) or np.any(xi > 1):
        raise ValueError("xi must lie between 0 and 1")
    with np.errstate(divide="ignore"):
        return np.minimum(phi_m / (1 - xi), 1 / (1 - xi + xi / phi_m))


def ideal_binary_optimum(phi_m=0.63):
    """Composition and packing at the optimum: xi* = (1 - phi_m)/(2 - phi_m), phi* = 1 - (1 - phi_m)^2."""
    return (1 - phi_m) / (2 - phi_m), 1 - (1 - phi_m) ** 2


def ideal_multimodal_packing(k, phi_m=0.63):
    """Best packing of k widely separated sizes: 1 - (1 - phi_m)^k."""
    return 1 - (1 - phi_m) ** k


def random_close_packing(N=300, size_ratio=1.0, xi=0.0, rate=2e-3, seed=1, max_iter=40000, history=False):
    """Random close packing of N spheres in a periodic cube of side 1.  The spheres have relative radii 1 (small)
    and size_ratio (large); xi is the fraction of the solid volume in the small ones (ignored for size_ratio = 1).

    Algorithm: every sphere has an outer radius s_out rho_i, chosen at the start so that the nominal volume
    fraction exceeds 1; overlapping pairs are pushed apart by half their overlap; the scale s_in is the largest
    one without any overlap; s_out is reduced by the fraction 'rate' of its distance from s_in in every iteration,
    until the two meet.  Returns a dictionary with the volume fraction phi (at the scale s_in), the positions x,
    the radii, the iterations and, if history=True, the two volume fractions against the iteration."""
    if N < 2:
        raise ValueError("need at least 2 spheres")
    if size_ratio < 1.0:
        raise ValueError("size_ratio must be >= 1.0 (large radius over small radius)")
    rng = np.random.default_rng(seed)
    if size_ratio == 1.0:
        rho = np.ones(N)
    else:
        if not 0 < xi < 1:
            raise ValueError("xi must lie strictly between 0 and 1 for two sizes")
        # numbers from the volume fractions: n_s / n_l = xi / (1 - xi) * size_ratio^3
        ratio_n = xi / (1 - xi) * size_ratio**3
        n_l = max(1, int(round(N / (1 + ratio_n))))
        rho = np.concatenate([np.full(n_l, float(size_ratio)), np.ones(N - n_l)])
    vol = 4 * np.pi / 3 * np.sum(rho**3)
    x = rng.uniform(0, 1, (N, 3))
    iu = np.triu_indices(N, 1)
    rsum = rho[iu[0]] + rho[iu[1]]
    s_out = (1.2 / vol) ** (1 / 3)
    hist = []
    for it in range(max_iter):
        d = x[iu[0]] - x[iu[1]]
        d -= np.round(d)
        r = np.sqrt(np.sum(d * d, axis=1))
        s_in = np.min(r / rsum)
        if history and it % 20 == 0:
            hist.append((it, vol * s_in**3, vol * s_out**3))
        if s_out <= s_in:
            break
        ov = np.nonzero(r < s_out * rsum)[0]
        push = (0.5 * (s_out * rsum[ov] - r[ov]) / r[ov])[:, None] * d[ov]
        np.add.at(x, iu[0][ov], 0.5 * push)
        np.add.at(x, iu[1][ov], -0.5 * push)
        x %= 1.0
        s_out -= rate * (s_out - s_in) + 1e-7 * s_out
    out = {"phi": float(vol * s_in**3), "x": x, "radii": s_in * rho, "iterations": it, "n_large": int(np.sum(rho > 1))}
    if history:
        out["history"] = np.array(hist)
    return out


def coordination(x, radii, tol=0.02):
    """Mean number of neighbours of a sphere whose surfaces are closer than tol times the sum of the two radii."""
    N = len(x)
    iu = np.triu_indices(N, 1)
    d = x[iu[0]] - x[iu[1]]
    d -= np.round(d)
    r = np.sqrt(np.sum(d * d, axis=1))
    return 2 * np.sum(r < (1 + tol) * (radii[iu[0]] + radii[iu[1]])) / N


def bimodal_viscosity(phi, xi, phi_m=0.63, phi_max_of_xi=None):
    """Relative viscosity of a bimodal suspension from the Krieger-Dougherty relation with the maximum packing of
    the mixture: the ideal one, or the function phi_max_of_xi if given.  nan above the maximum packing."""
    pm_raw = ideal_binary_packing(xi, phi_m) if phi_max_of_xi is None else np.asarray(phi_max_of_xi(xi), float)
    phi_b, pm = np.broadcast_arrays(np.asarray(phi, float), np.asarray(pm_raw, float))
    if np.any(phi_b < 0):
        raise ValueError("phi must be non-negative")
    out = np.full(phi_b.shape, np.nan)
    ok = phi_b < pm
    out[ok] = (1 - phi_b[ok] / pm[ok]) ** (-2.5 * pm[ok])
    return out


def farris_viscosity(phi, xi, phi_m=0.63):
    """Method of Farris (1968) for widely separated sizes: the small spheres and the liquid form a medium of
    relative viscosity eta_r(phi_s') in which the large spheres are suspended at their own volume fraction,
    eta_r = eta_r(phi_s') eta_r(phi_l), with phi_l = (1 - xi) phi and phi_s' = xi phi / (1 - phi_l)."""
    phi_in, xi_in = phi, xi
    phi, xi = np.broadcast_arrays(np.asarray(phi, float), np.asarray(xi, float))
    if np.any(phi < 0) or np.any((xi < 0) | (xi > 1)):
        raise ValueError("need phi >= 0 and 0 <= xi <= 1")
    phi_l = (1 - xi) * phi
    denom = np.where(phi_l < 1.0, 1.0 - phi_l, 1.0)
    phi_s = np.where(phi_l < 1.0, xi * phi / denom, np.inf)
    out = np.full(phi.shape, np.nan)
    ok = (phi_l < phi_m) & (phi_s < phi_m)
    out[ok] = krieger_dougherty(phi_s[ok], phi_m) * krieger_dougherty(phi_l[ok], phi_m)
    return float(out) if (np.ndim(phi_in) == 0 and np.ndim(xi_in) == 0) else out


def fibre_extensional_viscosity(phi, r):
    """Uniaxial extensional viscosity over eta_s of aligned fibres of aspect ratio r whose spacing is between their
    diameter and their length (Batchelor 1971): 3 + 4 phi r^2 / (3 ln(pi / phi))."""
    phi = np.asarray(phi, float)
    if np.any(phi <= 0) or np.any(phi >= 1) or np.any(np.asarray(r, float) <= 1):
        raise ValueError("need 0 < phi < 1 and r > 1")
    return 3 + 4 * phi * r**2 / (3 * np.log(np.pi / phi))


def fibre_extensional_viscosity_dilute(phi, r):
    """Uniaxial extensional viscosity over eta_s of isolated aligned circular-cylinder fibres of aspect ratio r = L/d
    (Batchelor 1971; Mewis and Metzner 1974): 3 + 2 phi r^2 / (3 (ln 2r - 3/2))."""
    phi = np.asarray(phi, float)
    r_arr = np.asarray(r, float)
    if np.any(phi < 0) or np.any(phi >= 1) or np.any(r_arr <= 0.5 * np.exp(1.5)):
        raise ValueError("need 0 <= phi < 1 and ln(2r) > 3/2")
    return 3 + 2 * phi * r_arr**2 / (3 * (np.log(2 * r_arr) - 1.5))
