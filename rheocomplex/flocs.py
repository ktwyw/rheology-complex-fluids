"""Chapter 10: flocculated suspensions.  Fractal aggregates by simulation on a cubic lattice (particle-cluster
aggregation after Witten and Sander 1981; cluster-cluster aggregation after Meakin 1983 and Kolb, Botet and Jullien
1983), the fractal dimension, the size of the flocs at the gel point, the scaling of the modulus of a gel with
concentration (Shih et al. 1990), and a structural-kinetics model of yield and thixotropy.  NumPy only."""

import numpy as np

__all__ = ["particle_cluster_aggregate", "cluster_cluster_aggregation", "radius_of_gyration", "mass_radius_dimension",
           "power_law_fit", "floc_volume_fraction", "floc_size_at_gel", "modulus_exponent", "strain_limit_exponent",
           "structure_equilibrium", "structure_stress", "steady_flow_curve", "structure_step", "evolve_structure", "chain_stiffness",
           "growth_dimension", "pair_count", "correlation_length", "random_walk_chain"]

_STEPS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def particle_cluster_aggregate(N=3000, seed=1, walkers=256):
    """Particle-cluster (diffusion-limited) aggregation on a cubic lattice: random walkers released far from a seed
    stick where they first touch the cluster.  Many walkers move at once; those that touch in the same sweep are
    added together.  Returns the integer coordinates of the N particles (the seed at the origin)."""
    rng = np.random.default_rng(seed)
    M = int(4 * N ** (1 / 2.3)) + 40                        # half-size of the grid, larger than the final cluster
    occ = np.zeros((2 * M + 1,) * 3, bool)
    near = np.zeros_like(occ)                               # sites next to the cluster
    def add(p):
        occ[p[0] + M, p[1] + M, p[2] + M] = True
        for s in _STEPS:
            q = p + s + M
            near[q[0], q[1], q[2]] = True
    add(np.zeros(3, int))
    pts = [np.zeros(3, int)]
    rmax = 1.0
    def launch(k):
        v = rng.normal(size=(k, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return np.round(v * (rmax + 5)).astype(int)
    w = launch(walkers)
    while len(pts) < N:
        w += _STEPS[rng.integers(0, 6, len(w))]
        r2 = np.sum(w * w, axis=1)
        far = r2 > (2 * rmax + 20) ** 2                     # walkers that strayed too far are released again
        if far.any():
            w[far] = launch(int(far.sum()))
        idx = w + M
        hit = near[idx[:, 0], idx[:, 1], idx[:, 2]] & ~occ[idx[:, 0], idx[:, 1], idx[:, 2]]
        if hit.any():
            for p in w[hit]:
                if not occ[p[0] + M, p[1] + M, p[2] + M] and len(pts) < N:
                    add(p.copy())
                    pts.append(p.copy())
                    rmax = max(rmax, float(np.sqrt(np.sum(p * p))))
            if rmax + 30 > M:
                raise RuntimeError("grid too small")
            w[hit] = launch(int(hit.sum()))
    return np.array(pts)


def radius_of_gyration(x):
    """Radius of gyration of the points x."""
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(np.sum((x - x.mean(axis=0)) ** 2, axis=1))))


def cluster_cluster_aggregation(N=2000, phi=0.02, seed=1, max_moves=30000000, stop_clusters=1, mobility_exponent=-0.55,
                                sticking_probability=1.0):
    """Cluster-cluster aggregation on a periodic cubic lattice.  N particles are placed at random at the site
    fraction phi; clusters move by one lattice step in a random direction, chosen with a probability proportional
    to (size)^mobility_exponent (-1/D for Stokes-Einstein diffusion of a fractal cluster), and clusters that become
    neighbours join for good.  Runs until stop_clusters clusters remain.

    With sticking_probability below one, two clusters that touch join with that probability each time one of
    them is moved while they touch (reaction-limited aggregation in the limit of a small probability).

    Returns a dictionary: 'records' with (size, radius of gyration) of every cluster at the moment it is formed by
    a merger, 'clusters' (list of coordinate arrays at the end, unwrapped: each cluster is connected without
    reference to the periodic images; take them modulo 'box' for positions in the box), 'box', and 'history'
    (moves, number of clusters)."""
    if N < 1 or not (0 < phi <= 1) or not (0 < sticking_probability <= 1):
        raise ValueError("need N >= 1, 0 < phi <= 1, and 0 < sticking_probability <= 1")
    rng = np.random.default_rng(seed)
    L = max(int(round((N / phi) ** (1 / 3))), int(np.ceil(N ** (1 / 3))))
    flat = rng.choice(L**3, N, replace=False)
    xyz = np.array(np.unravel_index(flat, (L, L, L))).T
    grid = np.zeros((L, L, L), np.int32)
    wrapped, free = {}, {}
    for i, p in enumerate(xyz, start=1):
        grid[p[0], p[1], p[2]] = i
        wrapped[i] = p[None, :].copy()
        free[i] = p[None, :].copy()
    records, history = [], []
    rg = lambda c: float(np.sqrt(np.mean(np.sum((c - c.mean(axis=0)) ** 2, axis=1))))

    def merge_around(cid):
        grew, again = False, True
        while again:
            again = False
            pts = wrapped[cid]
            for s in _STEPS:
                q = (pts + s) % L
                g = grid[q[:, 0], q[:, 1], q[:, 2]]
                for other in np.unique(g):
                    other = int(other)
                    if other == 0 or other == cid:
                        continue
                    if sticking_probability < 1 and rng.random() >= sticking_probability:
                        continue
                    i = int(np.argmax(g == other))                       # a contact: point i of cid, site q[i] of other
                    ow, of = wrapped.pop(other), free.pop(other)
                    j = int(np.argmax(np.all(ow == q[i], axis=1)))
                    of = of + (free[cid][i] + s - of[j])                 # place 'other' next to its contact
                    grid[ow[:, 0], ow[:, 1], ow[:, 2]] = cid
                    wrapped[cid] = np.vstack([wrapped[cid], ow])
                    free[cid] = np.vstack([free[cid], of])
                    grew = again = True
                if again:
                    break
        return grew

    for cid in list(wrapped):                               # particles that start as neighbours
        if cid in wrapped and merge_around(cid):
            records.append((len(free[cid]), rg(free[cid])))
    moves = 0
    while len(wrapped) > stop_clusters and moves < max_moves:
        ids = np.fromiter(wrapped.keys(), int)
        sizes = np.array([len(wrapped[i]) for i in ids], float)
        p = sizes ** mobility_exponent
        pick = rng.choice(ids, size=min(64, len(ids)), p=p / p.sum())
        for cid in pick:
            cid = int(cid)
            if cid not in wrapped:
                continue
            pts = wrapped[cid]
            step = _STEPS[rng.integers(0, 6)]
            new = (pts + step) % L
            g = grid[new[:, 0], new[:, 1], new[:, 2]]
            moves += 1
            if np.any((g != 0) & (g != cid)):
                continue
            grid[pts[:, 0], pts[:, 1], pts[:, 2]] = 0
            grid[new[:, 0], new[:, 1], new[:, 2]] = cid
            wrapped[cid] = new
            free[cid] = free[cid] + step
            if merge_around(cid):
                records.append((len(free[cid]), rg(free[cid])))
        history.append((moves, len(wrapped)))
    return {"records": np.array(records, float), "clusters": list(free.values()), "box": L,
            "history": np.array(history, float)}


def power_law_fit(x, y):
    """Least-squares straight line in the logarithms: y = c x^m.  Returns (m, c)."""
    m, lc = np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)
    return float(m), float(np.exp(lc))


def mass_radius_dimension(x, r_min=3.0, r_max_fraction=0.6, n=12):
    """Fractal dimension of one aggregate from the number of particles N(r) within the distance r of its centre of
    mass, fitted between r_min and r_max_fraction of the largest distance.  Returns (D, r, N(r))."""
    x = np.asarray(x, float)
    d = np.sqrt(np.sum((x - x.mean(axis=0)) ** 2, axis=1))
    r = np.geomspace(r_min, r_max_fraction * d.max(), n)
    Nr = np.array([np.sum(d <= ri) for ri in r], float)
    mask = Nr > 0
    if mask.sum() < 2:
        raise ValueError("need at least two non-empty radial shells for power-law fit")
    return power_law_fit(r[mask], Nr[mask])[0], r, Nr


def floc_volume_fraction(phi, R_over_a, D):
    """Volume fraction occupied by flocs of radius R that contain (R/a)^D particles: phi (R/a)^(3-D)."""
    return np.asarray(phi, float) * np.asarray(R_over_a, float) ** (3 - D)


def floc_size_at_gel(phi, D):
    """Floc radius over particle radius at which the flocs fill the volume: phi^(-1/(3-D))."""
    phi = np.asarray(phi, float)
    if np.any(phi <= 0) or np.any(phi >= 1) or not 1 <= D < 3:
        raise ValueError("need 0 < phi < 1 and 1 <= D < 3")
    return phi ** (-1 / (3 - D))


def modulus_exponent(D, x=1.3, regime="strong"):
    """Exponent m of G ~ phi^m for a gel of fractal flocs (Shih et al. 1990): (3 + x)/(3 - D) when the flocs are
    softer than the links between them ('strong' links), 1/(3 - D) when the links are softer ('weak');
    x is the fractal dimension of the stress-bearing backbone of a floc."""
    if regime == "strong":
        return (3 + x) / (3 - D)
    if regime == "weak":
        return 1 / (3 - D)
    raise ValueError("regime must be 'strong' or 'weak'")


def strain_limit_exponent(D, x=1.3, regime="strong"):
    """Exponent of the limit of linearity gamma_c ~ phi^n: -(1 + x)/(3 - D) (strong links), 1/(3 - D) (weak)."""
    if regime == "strong":
        return -(1 + x) / (3 - D)
    if regime == "weak":
        return 1 / (3 - D)
    raise ValueError("regime must be 'strong' or 'weak'")


def structure_equilibrium(rate, k_build, k_break):
    """Equilibrium of d lambda/dt = k_build (1 - lambda) - k_break rate lambda: 1 / (1 + k_break rate / k_build)."""
    r = np.asarray(rate, float)
    if np.any(r < 0) or k_build <= 0 or k_break < 0:
        raise ValueError("need rate >= 0, k_build > 0 and k_break >= 0")
    return 1 / (1 + k_break * r / k_build)


def structure_stress(rate, lam, sigma_y, eta_inf, eta_str):
    """Stress of the structural model: lambda sigma_y + (eta_inf + eta_str lambda) rate."""
    r = np.asarray(rate, float)
    if np.any(r < 0):
        raise ValueError("rate must be non-negative")
    return lam * sigma_y + (eta_inf + eta_str * lam) * r


def steady_flow_curve(rate, sigma_y, eta_inf, eta_str, k_build, k_break):
    """Steady stress at the shear rate 'rate' (structure in equilibrium with the flow)."""
    return structure_stress(rate, structure_equilibrium(rate, k_build, k_break), sigma_y, eta_inf, eta_str)


def structure_step(t, lam0, rate, k_build, k_break):
    """Structure parameter at the time t after the rate is set to 'rate' with lambda = lam0 at t = 0:
    exponential approach to the equilibrium with the rate constant k_build + k_break rate."""
    t_arr = np.asarray(t, float)
    if np.any(t_arr < 0):
        raise ValueError("t must be non-negative")
    le = structure_equilibrium(rate, k_build, k_break)
    return le + (lam0 - le) * np.exp(-(k_build + k_break * np.asarray(rate, float)) * t_arr)


def evolve_structure(t, rate_of_t, lam0, k_build, k_break):
    """Structure parameter at the times t for a shear rate that varies in time, by the classical Runge-Kutta method."""
    f = lambda tt, l: k_build * (1 - l) - k_break * rate_of_t(tt) * l
    lam = [lam0]
    for t0, t1 in zip(t[:-1], t[1:]):
        h, l = t1 - t0, lam[-1]
        k1 = f(t0, l)
        k2 = f(t0 + h / 2, l + h / 2 * k1)
        k3 = f(t0 + h / 2, l + h / 2 * k2)
        k4 = f(t1, l + h * k3)
        lam.append(l + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4))
    return np.array(lam)


def chain_stiffness(points, direction, kappa=1.0):
    """Spring constant of a chain of rigid bonds joined by angular springs of constant kappa (energy
    kappa dtheta^2 / 2 per joint), clamped at its first bond and pulled at its last point along 'direction'.
    A force F at the end puts the moment F x (lever arm) on each joint; in a plane the end moves by
    F sum_i s_i^2 / kappa, with s_i the distance of joint i from the line of the force (Kantor and Webman 1984).
    'points' are the joint positions in the plane of bending (n + 1 by 2), with points[0] pinned to a fixed
    tangent wall by an angular spring of constant kappa (so all n joints points[:-1] bend)."""
    p = np.asarray(points, float)
    d = np.asarray(direction, float)
    norm_d = float(np.linalg.norm(d))
    if norm_d == 0.0:
        raise ValueError("direction must be non-zero")
    d = d / norm_d
    rel = p[-1] - p[:-1]
    s = rel[:, 0] * d[1] - rel[:, 1] * d[0]
    denom = float(np.sum(s * s))
    if denom == 0.0:
        return np.inf
    return kappa / denom


def growth_dimension(x, n_min=30, n=12):
    """Fractal dimension of a particle-cluster aggregate from its growth: the radius of gyration of the first
    k particles (in the order in which they arrived) against k.  Returns (D, k, R_g(k))."""
    x = np.asarray(x, float)
    if n_min < 2 or len(x) <= n_min:
        raise ValueError("need n_min >= 2 and len(x) > n_min")
    k = np.unique(np.geomspace(n_min, len(x), n).astype(int))
    rg = np.array([radius_of_gyration(x[:ki]) for ki in k])
    return power_law_fit(rg, k)[0], k, rg


def pair_count(x, box, r):
    """Mean number of other particles within the distance r of a particle, in a periodic box."""
    x = np.asarray(x, float)
    scalar = np.ndim(r) == 0
    r_arr = np.atleast_1d(np.asarray(r, float))
    count = np.zeros(len(r_arr))
    for i in range(0, len(x), 400):
        d = x[i:i + 400, None, :] - x[None, :, :]
        d -= box * np.round(d / box)
        dist = np.sort(np.sqrt(np.sum(d * d, axis=-1)).ravel())
        count += np.searchsorted(dist, r_arr, side="right")
    out = count / len(x) - 1
    return float(out[0]) if scalar else out


def correlation_length(r, count, phi, level=2.0):
    """Distance at which the mean number of neighbours within r has fallen to 'level' times the number in a
    uniform suspension of the same site fraction, phi (4 pi / 3) r^3 (interpolated in the logarithms)."""
    ratio = np.asarray(count, float) / (phi * 4 / 3 * np.pi * np.asarray(r, float) ** 3)
    for i in range(len(r) - 1):
        if ratio[i] >= level > ratio[i + 1]:
            t = (np.log(ratio[i]) - np.log(level)) / (np.log(ratio[i]) - np.log(ratio[i + 1]))
            return float(np.exp(np.log(r[i]) + t * (np.log(r[i + 1]) - np.log(r[i]))))
    raise ValueError("the ratio does not cross the level in the range of r")


def random_walk_chain(n, rng):
    """A planar lattice walk of n unit bonds without immediate reversals, starting along +x: a model backbone."""
    steps = np.array([[1, 0], [0, 1], [-1, 0], [0, -1]])
    pts = [np.zeros(2), np.array([1.0, 0.0])]
    last = 0
    while len(pts) < n + 1:
        k = int(rng.integers(0, 4))
        if (k + 2) % 4 == last:
            continue
        pts.append(pts[-1] + steps[k])
        last = k
    return np.array(pts)
