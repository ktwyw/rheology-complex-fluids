"""Chapter 11: the size of polymer coils.  Freely jointed chains and chains with a fixed valence angle (Monte Carlo
and exact averages), self-avoiding walks on the cubic lattice (exact enumeration and the pivot algorithm of
Lal 1969 and Madras and Sokal 1988), the expansion factor of Flory (1949), the Flory-Fox relation for the intrinsic
viscosity, the Huggins and Martin equations, overlap concentrations and the blob relations of the semidilute
solution (Daoud et al. 1975).  NumPy only."""

import numpy as np

from ._validation import as_real_array

__all__ = ["N_AVOGADRO", "PHI_FLORY", "NU_SAW", "freely_jointed_chain", "fixed_angle_chain", "r2_fixed_angle",
           "rg2_freely_jointed", "r4_freely_jointed", "end_distance_density", "radius_of_gyration_squared",
           "saw_enumerate", "SAW_COUNTS", "pivot_saw", "block_error", "flory_expansion", "flory_local_exponent",
           "flory_fox", "equivalent_sphere_radius", "mark_houwink", "huggins", "martin", "overlap_concentration",
           "blob_exponents", "semidilute_size", "theta_crossover"]

N_AVOGADRO = 6.02214076e23      # 1/mol
PHI_FLORY = 2.5e23              # 1/mol with r in cm and [eta] in cm^3/g (assumed value in the measured range)
NU_SAW = 0.5876                 # exponent of the self-avoiding walk in three dimensions (Clisby 2010)
#: number of self-avoiding walks of n = 0, 1, 2, ... steps on the simple cubic lattice (published counts)
SAW_COUNTS = (1, 6, 30, 150, 726, 3534, 16926, 81390, 387966, 1853886, 8809878)


def _unit_vectors(shape, rng):
    v = rng.normal(size=shape + (3,))
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def freely_jointed_chain(n, samples, rng, bond=1.0, positions=False):
    """Chains of n bonds of length 'bond' with independent random directions.  Returns the end-to-end vectors
    (samples by 3), or the positions of all n + 1 points (samples by n + 1 by 3) with positions=True."""
    b = bond * _unit_vectors((samples, n), rng)
    if positions:
        x = np.zeros((samples, n + 1, 3))
        x[:, 1:] = np.cumsum(b, axis=1)
        return x
    return b.sum(axis=1)


def fixed_angle_chain(n, samples, rng, valence_angle_deg=109.5, bond=1.0, positions=False):
    """Chains of n bonds with a fixed valence angle between successive bonds and free rotation about the bonds."""
    if n < 0 or samples < 1 or bond <= 0:
        raise ValueError("need n >= 0, samples >= 1 and bond > 0")
    x = np.zeros((samples, n + 1, 3))
    if n == 0:
        return x if positions else x[:, -1]
    gamma = np.pi - np.radians(valence_angle_deg)          # angle between successive bond vectors
    cg, sg = np.cos(gamma), np.sin(gamma)
    u = _unit_vectors((samples,), rng)
    x[:, 1] = bond * u
    for i in range(2, n + 1):
        v = _unit_vectors((samples,), rng)
        w = v - np.sum(v * u, axis=1, keepdims=True) * u    # random direction perpendicular to the last bond
        w /= np.linalg.norm(w, axis=1, keepdims=True)
        u = cg * u + sg * w
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        x[:, i] = x[:, i - 1] + bond * u
    return x if positions else x[:, -1]


def r2_fixed_angle(n, valence_angle_deg=109.5, bond=1.0):
    """Exact mean-square end-to-end distance of the chain with a fixed valence angle and free rotation:
    n l^2 [(1 + a)/(1 - a) - 2 a (1 - a^n) / (n (1 - a)^2)], a = -cos(valence angle)."""
    n_in, ang_in = n, valence_angle_deg
    n_arr = np.asarray(n, float)
    ang_arr = np.asarray(valence_angle_deg, float)
    if np.any(n_arr < 0) or bond <= 0 or np.any((ang_arr <= 0) | (ang_arr > 180)):
        raise ValueError("need n >= 0, bond > 0 and 0 < valence_angle_deg <= 180")
    theta = np.radians(ang_arr)
    eps = 2.0 * np.cos(0.5 * theta) ** 2  # 1 - a in [0, 2), cancellation-free near 180 deg
    n_b, eps_b = np.broadcast_arrays(n_arr, eps)
    rod = (eps_b < 0.5) & (n_b * eps_b < 1e-3)
    eps_safe = np.where(rod, 0.1, eps_b)
    a_safe = 1.0 - eps_safe
    pow_term = np.where(
        a_safe > 0.0,
        -np.expm1(n_b * np.log1p(-np.where(a_safe > 0.0, eps_safe, 0.1))),
        1.0 - a_safe**n_b,
    )
    exact = n_b * (2.0 - eps_safe) / eps_safe - 2.0 * a_safe * pow_term / eps_safe**2
    series = (
        n_b**2
        - eps_b * n_b * (n_b**2 - 1.0) / 3.0
        + eps_b**2 * n_b * (n_b**2 - 1.0) * (n_b - 2.0) / 12.0
    )
    out = bond**2 * np.where(rod, series, exact)
    return float(out) if (np.ndim(n_in) == 0 and np.ndim(ang_in) == 0) else out


def rg2_freely_jointed(n, bond=1.0):
    """Exact mean-square radius of gyration of the n + 1 points of a freely jointed chain: l^2 n (n + 2)/(6 (n + 1))."""
    n = np.asarray(n, float)
    return bond**2 * n * (n + 2) / (6 * (n + 1))


def r4_freely_jointed(n, bond=1.0):
    """Exact fourth moment of the end-to-end distance of a freely jointed chain: l^4 (5 n^2 - 2 n)/3."""
    n = np.asarray(n, float)
    return bond**4 * (5 * n**2 - 2 * n) / 3


def end_distance_density(r, r2_mean):
    """Gaussian probability density of the end-to-end distance r for the mean square r2_mean:
    4 pi r^2 (3 / (2 pi <r^2>))^(3/2) exp(-3 r^2 / (2 <r^2>))."""
    r = np.asarray(r, float)
    return 4 * np.pi * r**2 * (3 / (2 * np.pi * r2_mean)) ** 1.5 * np.exp(-1.5 * r**2 / r2_mean)


def radius_of_gyration_squared(x):
    """Squared radius of gyration of each chain in x (... by points by 3)."""
    x = np.asarray(x, float)
    d = x - x.mean(axis=-2, keepdims=True)
    return np.mean(np.sum(d * d, axis=-1), axis=-1)


def saw_enumerate(n_max):
    """Exact enumeration of the self-avoiding walks on the simple cubic lattice up to n_max steps, by a
    depth-first search with the first step fixed (the result is multiplied by 6).  Returns the arrays
    (number of walks, mean-square end-to-end distance) for n = 0 ... n_max.  The cost grows as 4.7^n."""
    if n_max > 11:
        raise ValueError("enumeration beyond 11 steps takes too long here")
    count = np.zeros(n_max + 1)
    r2 = np.zeros(n_max + 1)
    count[0] = 1
    if n_max == 0:
        return count, r2
    steps = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
    visited = {(0, 0, 0), (1, 0, 0)}

    def walk(x, y, z, n):
        count[n] += 6
        r2[n] += 6 * (x * x + y * y + z * z)
        if n == n_max:
            return
        for dx, dy, dz in steps:
            p = (x + dx, y + dy, z + dz)
            if p not in visited:
                visited.add(p)
                walk(p[0], p[1], p[2], n + 1)
                visited.discard(p)

    walk(1, 0, 0, 1)
    r2[1:] /= count[1:]
    return count, r2


def _symmetries():
    """The 47 symmetry operations of the cubic lattice other than the identity (signed permutation matrices)."""
    ops = []
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    for p in perms:
        for s0 in (1, -1):
            for s1 in (1, -1):
                for s2 in (1, -1):
                    m = np.zeros((3, 3), np.int64)
                    m[0, p[0]], m[1, p[1]], m[2, p[2]] = s0, s1, s2
                    if not np.array_equal(m, np.eye(3, dtype=np.int64)):
                        ops.append(m)
    return np.array(ops)


_OPS = _symmetries()


def pivot_saw(N, samples, rng, equilibration=None, stride=None, avoid=True):
    """Self-avoiding walks of N steps on the simple cubic lattice by the pivot algorithm: a site is chosen at
    random, the part of the walk beyond it is turned by a random symmetry operation of the lattice about that
    site, and the move is accepted if the new walk does not intersect itself.

    Returns a dictionary with the arrays 'r2' and 'rg2' (one value per sample, taken every 'stride' attempted
    moves after 'equilibration' attempts), the fraction of accepted moves, and the last walk.  With avoid=False
    every move is accepted and the result is a random walk without immediate constraint (a test of the sampler)."""
    if N < 2:
        raise ValueError("need at least two steps")
    x = np.zeros((N + 1, 3), np.int64)
    x[:, 0] = np.arange(N + 1)                                # start from a rod
    equilibration = 20 * N if equilibration is None else equilibration
    stride = max(N // 10, 5) if stride is None else stride
    base = 4 * N + 3
    off = 2 * N + 1
    key = lambda p: ((p[:, 0] + off) * base + (p[:, 1] + off)) * base + (p[:, 2] + off)
    r2 = np.empty(samples)
    rg2 = np.empty(samples)
    accepted = 0
    total = equilibration + samples * stride
    pivots = rng.integers(1, N, total)
    which = rng.integers(0, len(_OPS), total)
    for t in range(total):
        k = pivots[t]
        if k >= N // 2:                                        # turn the shorter part
            new = x[k] + (x[k + 1:] - x[k]) @ _OPS[which[t]].T
            ok = (not avoid) or np.intersect1d(key(x[:k]), key(new), assume_unique=True).size == 0
            if ok:
                x[k + 1:] = new
        else:
            new = x[k] + (x[:k] - x[k]) @ _OPS[which[t]].T
            ok = (not avoid) or np.intersect1d(key(x[k + 1:]), key(new), assume_unique=True).size == 0
            if ok:
                x[:k] = new
                x -= x[0]
        accepted += ok
        if t >= equilibration and (t - equilibration + 1) % stride == 0:
            i = (t - equilibration) // stride
            d = x[-1] - x[0]
            r2[i] = d @ d
            c = x - x.mean(axis=0)
            rg2[i] = np.mean(np.sum(c * c, axis=1))
    return {"r2": r2, "rg2": rg2, "acceptance": accepted / total, "walk": x.copy()}


def block_error(values, blocks=20):
    """Mean and its standard error from the scatter of the means of 'blocks' consecutive blocks."""
    v = np.asarray(values, float)
    if blocks < 2 or len(v) < blocks:
        raise ValueError("need blocks >= 2 and at least one sample per block")
    m = len(v) // blocks
    b = v[:m * blocks].reshape(blocks, m).mean(axis=1)
    return float(v.mean()), float(b.std(ddof=1) / np.sqrt(blocks))


def _flory_delta_and_u(z_arr: np.ndarray):
    """Solve alpha^5 - alpha^3 = z without small-z cancellation or large-z overflow.

    For z <= 1: solve (1 + d)^3 * d * (2 + d) = z for d = alpha - 1 >= 0 (alpha = 1 + d).
    For z > 1:  solve u^5 - c * u^3 - 1 = 0 for u = alpha / z^(1/5) in (1, 1.3248), where c = z^(-2/5) < 1.
    """
    small = z_arr <= 1.0
    zs = np.where(small, z_arr, 0.0)
    d = 0.5 * zs / (1.0 + 0.65 * zs)
    for _ in range(12):
        opd = 1.0 + d
        f = (opd ** 3) * d * (2.0 + d) - zs
        fp = (opd ** 2) * (2.0 + 8.0 * d + 5.0 * d * d)
        d = np.maximum(d - f / fp, 0.0)

    zb = np.where(small, 1.0, z_arr)
    c = zb ** (-0.4)
    u = 1.0 + 0.2 * c
    for _ in range(12):
        u2 = u * u
        f = u2 * u2 * u - c * u2 * u - 1.0
        fp = u2 * (5.0 * u2 - 3.0 * c)
        u = np.maximum(u - f / fp, 1.0)
    return small, d, u, zb


def flory_expansion(z):
    """Expansion factor alpha from alpha^5 - alpha^3 = z (z >= 0), by scale-safe Newton iteration."""
    z_in = z
    z_arr = as_real_array(z, "z", non_negative=True)
    small, d, u, zb = _flory_delta_and_u(z_arr)
    out = np.where(small, 1.0 + d, (zb ** 0.2) * u)
    return float(out) if np.ndim(z_in) == 0 else out


def flory_local_exponent(z):
    """d ln(alpha) / d ln(M) at fixed temperature, where z is proportional to M^(1/2):
    (alpha^2 - 1) / (2 (5 alpha^2 - 3)) = z / (2 (2 alpha^3 + 5 z)); it rises smoothly from 0 to 1/10."""
    z_in = z
    z_arr = as_real_array(z, "z", non_negative=True)
    small, d, u, zb = _flory_delta_and_u(z_arr)
    a_small = 1.0 + d
    # Using alpha^5 - alpha^3 = z eliminates alpha^2 - 1 subtraction near z = 0:
    # (alpha^2 - 1) / (2 (5 alpha^2 - 3)) = alpha^3 (alpha^2 - 1) / (2 (5 alpha^5 - 3 alpha^3)) = z / (2 (5 z + 2 alpha^3))
    exp_small = z_arr / (2.0 * (5.0 * z_arr + 2.0 * (a_small ** 3)))
    # For z > 1, factor out z so large z up to 1e300 never overflows alpha^3:
    exp_big = 1.0 / (2.0 * (5.0 + 2.0 * (u ** 3) * (zb ** (-0.4))))
    out = np.where(small, exp_small, exp_big)
    return float(out) if np.ndim(z_in) == 0 else out


def flory_fox(r2_cm2, M, phi=PHI_FLORY):
    """Intrinsic viscosity (cm^3/g) from the mean-square end-to-end distance (cm^2) and the molar mass (g/mol)."""
    return phi * np.asarray(r2_cm2, float) ** 1.5 / M


def equivalent_sphere_radius(phi=PHI_FLORY):
    """Radius of the Einstein sphere that gives the same intrinsic viscosity, as a fraction of the
    root-mean-square end-to-end distance: [phi / (2.5 N_A 4 pi / 3)]^(1/3)."""
    return (phi / (2.5 * N_AVOGADRO * 4 * np.pi / 3)) ** (1 / 3)


def mark_houwink(M, K, a):
    """Intrinsic viscosity K M^a."""
    return K * np.asarray(M, float) ** a


def huggins(c, eta_int, k_h, terms=2):
    """Relative viscosity 1 + [eta] c + k' ([eta] c)^2 (terms=2), or 1 + [eta] c (terms=1)."""
    x = eta_int * np.asarray(c, float)
    return 1 + x + (k_h * x**2 if terms >= 2 else 0.0)


def martin(c, eta_int, k_m):
    """Relative viscosity of the Martin equation, 1 + [eta] c exp(k [eta] c)."""
    x = eta_int * np.asarray(c, float)
    return 1 + x * np.exp(k_m * x)


def overlap_concentration(M, size_cm, kind="rg"):
    """Overlap concentration (g/cm^3): the concentration inside one coil.  kind='rg': M / (N_A (4 pi / 3) R_g^3),
    with size_cm the radius of gyration; kind='r': M / (N_A <r^2>^(3/2)), with size_cm the root-mean-square
    end-to-end distance."""
    if kind == "rg":
        return M / (N_AVOGADRO * 4 / 3 * np.pi * size_cm**3)
    if kind == "r":
        return M / (N_AVOGADRO * size_cm**3)
    raise ValueError("kind must be 'rg' or 'r'")


def blob_exponents(nu=0.6):
    """Exponents of the semidilute solution for a swelling exponent nu (r ~ M^nu): returns a dictionary with
    c* ~ M^(1 - 3 nu), xi ~ c^(-nu/(3 nu - 1)), monomers per blob ~ c^(-1/(3 nu - 1)),
    <r^2> ~ c^(-(2 nu - 1)/(3 nu - 1)) and the osmotic pressure ~ c^(3 nu/(3 nu - 1))."""
    if not 0.5 < nu < 1:
        raise ValueError("need 1/2 < nu < 1")
    return {"overlap_M": 1 - 3 * nu, "xi_c": -nu / (3 * nu - 1), "blob_c": -1 / (3 * nu - 1),
            "r2_c": -(2 * nu - 1) / (3 * nu - 1), "pressure_c": 3 * nu / (3 * nu - 1)}


def theta_crossover(c_star, alpha, nu=0.6):
    """Concentration above which the coils have their unperturbed size: c* alpha^(2 (3 nu - 1)/(2 nu - 1))
    (c* alpha^8 for nu = 3/5), with alpha the expansion factor at infinite dilution."""
    if not 0.5 < nu < 1 or c_star <= 0 or np.any(np.asarray(alpha, float) < 1.0):
        raise ValueError("need 1/2 < nu < 1, c_star > 0 and alpha >= 1")
    return c_star * alpha ** (2 * (3 * nu - 1) / (2 * nu - 1))


def semidilute_size(c, c_star, alpha, nu=0.6):
    """Mean-square end-to-end distance over its unperturbed value at the concentration c: alpha^2 below c*,
    alpha^2 (c/c*)^(-(2 nu - 1)/(3 nu - 1)) between c* and the crossover of `theta_crossover`, one above."""
    if not 0.5 < nu < 1 or c_star <= 0 or np.any(np.asarray(alpha, float) < 1.0):
        raise ValueError("need 1/2 < nu < 1, c_star > 0 and alpha >= 1")
    c_in = c
    c = np.asarray(c, float)
    if np.any(c < 0):
        raise ValueError("concentration c must be non-negative")
    e = -(2 * nu - 1) / (3 * nu - 1)
    c_safe = np.where(c > 0, c, c_star)
    scaled = np.where(c > 0, alpha**2 * (c_safe / c_star) ** e, alpha**2)
    out = np.clip(scaled, 1.0, alpha**2)
    return float(out) if np.ndim(c_in) == 0 else out
