"""Chapter 13: entangled polymers.  Plateau modulus and entanglement spacing, the tube model with reptation
(de Gennes 1971; Doi and Edwards 1978): survival of the tube, linear viscoelastic functions, the correction for
contour length fluctuations (Doi 1983), a discretised simulation of reptation (the repton model of Rubinstein 1987),
and the strain measure of the tube model with the independent alignment approximation for large deformations.
NumPy only."""

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float

__all__ = ["R_GAS", "plateau_modulus", "entanglement_molar_mass", "tube_survival", "disengagement_time",
           "rouse_time", "relaxation_modulus", "dynamic_moduli", "zero_shear_viscosity", "steady_compliance",
           "fluctuation_factor", "viscosity_exponent", "survival_by_walkers", "repton_chains", "sphere_points",
           "orientation_tensor", "shear_strain_measure", "damping_function", "extension_strain_measure",
           "steady_shear_stress", "steady_extension_stress"]

R_GAS = 8.314462618             # J/(mol K)


def plateau_modulus(rho, M_e, T):
    """Plateau modulus rho R T / M_e (Pa) for the density rho (kg/m^3), M_e (kg/mol) and T (K): the modulus of a
    rubber whose strands are the chain sections between entanglements."""
    rho_v = as_real_float(rho, "rho", positive=True)
    me_v = as_real_float(M_e, "M_e", positive=True)
    T_v = as_real_float(T, "T", positive=True)
    return rho_v * R_GAS * T_v / me_v


def entanglement_molar_mass(rho, G_N, T):
    """Molar mass between entanglements (kg/mol) from the plateau modulus: rho R T / G_N."""
    rho_v = as_real_float(rho, "rho", positive=True)
    gn_v = as_real_float(G_N, "G_N", positive=True)
    T_v = as_real_float(T, "T", positive=True)
    return rho_v * R_GAS * T_v / gn_v


def tube_survival(t, tau_d, terms=2000):
    """Fraction of the original tube still occupied at the time t:
    sum over odd p of 8/(p^2 pi^2) exp(-p^2 t / tau_d), using the exact short-time Poisson image limit
    1 - 4 sqrt(t / tau_d) / pi^(3/2) for t / tau_d <= 0.05 (where neglected image reflections are < 4e-22)."""
    t_arr = np.atleast_1d(as_real_array(t, "t", non_negative=True))
    tau_v = as_real_float(tau_d, "tau_d", positive=True)
    terms_v = as_int_param(terms, "terms", min_value=1)
    s = t_arr / tau_v
    short = s <= 0.05
    s_short = np.where(short, s, 0.0)
    short_val = 1.0 - 4.0 * np.sqrt(s_short) / (np.pi ** 1.5)
    if np.all(short):
        return short_val
    p = np.arange(1, 2 * terms_v, 2.0)
    s_long = np.where(short, 1.0, s)
    long_val = ((8.0 / (p**2 * np.pi**2))[None, :] * np.exp(-np.outer(s_long, p**2))).sum(axis=1)
    return np.where(short, short_val, long_val)


def disengagement_time(Z, tau_e=1.0):
    """Reptation (disengagement) time 3 Z^3 tau_e for Z = M/M_e entanglements, with tau_e the Rouse time of
    one entanglement strand."""
    return 3 * np.asarray(Z, float) ** 3 * tau_e


def rouse_time(Z, tau_e=1.0):
    """Rouse time of the whole chain, Z^2 tau_e."""
    return np.asarray(Z, float) ** 2 * tau_e


def relaxation_modulus(t, tau_d, G_N=1.0):
    """G(t) = G_N times the tube survival fraction."""
    return G_N * tube_survival(t, tau_d)


def dynamic_moduli(omega, tau_d, G_N=1.0, terms=2000):
    """(G', G'') of pure reptation: sums over odd p with the weights 8/(p^2 pi^2) and the times tau_d/p^2."""
    if tau_d <= 0:
        raise ValueError("tau_d must be positive")
    from .chains import _maxwell_kernels

    w = np.atleast_1d(np.asarray(omega, float))
    p = np.arange(1, 2 * terms, 2.0)
    g = 8 / (p**2 * np.pi**2)
    x = np.outer(w, tau_d / p**2)
    ks, kl = _maxwell_kernels(x)
    return G_N * (g * ks).sum(axis=1), G_N * (g * kl).sum(axis=1)


def zero_shear_viscosity(G_N, tau_d):
    """Zero-shear viscosity of pure reptation, (pi^2/12) G_N tau_d."""
    return np.pi**2 / 12 * G_N * tau_d


def steady_compliance(G_N):
    """Steady-state compliance of pure reptation, 6/(5 G_N)."""
    return 6 / (5 * G_N)


def fluctuation_factor(Z, X=1.47):
    """Factor by which contour length fluctuations shorten the disengagement time: (1 - X/Z^(1/2))^2, with
    X = 1.47 (Doi 1983).  Needs Z > X^2."""
    Z = np.asarray(Z, float)
    if np.any(Z <= X**2):
        raise ValueError("the correction needs Z > X^2")
    return (1 - X / np.sqrt(Z)) ** 2


def viscosity_exponent(Z, X=1.47):
    """Local exponent d ln(eta_0)/d ln(M) with the fluctuation correction, eta_0 ~ Z^3 (1 - X/Z^(1/2))^3:
    3 + (3/2) (X/Z^(1/2)) / (1 - X/Z^(1/2))."""
    Z_arr = np.asarray(Z, float)
    if np.any(Z_arr <= X**2):
        raise ValueError("the correction needs Z > X^2")
    y = X / np.sqrt(Z_arr)
    out = 3 + 1.5 * y / (1 - y)
    return float(out) if np.ndim(Z) == 0 else out


def survival_by_walkers(Z, steps, walkers, rng):
    """Tube survival by direct simulation: the chain occupies Z tube segments and moves along its tube by one
    segment forwards or backwards per time step; a segment of the original tube survives until an end of the
    chain has passed it.  Returns the surviving fraction after 0, 1, ..., steps steps (average over walkers).
    For this walk the curvilinear diffusion coefficient is 1/2 and tau_d = L^2/(pi^2 D) = 2 Z^2 / pi^2."""
    x = np.zeros(walkers)
    hi = np.zeros(walkers)
    lo = np.zeros(walkers)
    out = [1.0]
    for _ in range(steps):
        x += rng.choice((-1.0, 1.0), walkers)
        np.maximum(hi, x, out=hi)
        np.minimum(lo, x, out=lo)
        out.append(float(np.mean(np.clip(Z - (hi - lo), 0, None)) / Z))
    return np.array(out)


def repton_chains(N, chains, sweeps, rng, record=1):
    """The repton model of reptation in one dimension along the tube.  Each chain has N reptons (blobs of stored
    length) in a row of cells; neighbouring reptons are in the same cell or in adjacent cells.  In one attempted
    move a random repton tries to hop to a neighbouring cell; an interior repton may leave its cell only if it is
    not the only link to a neighbour (stored length moves along the chain), an end repton may always retract to
    its neighbour's cell or advance into a new cell.  One sweep is N attempted moves per chain.

    Returns a dictionary with 'time' (sweeps), 'survival' (mean fraction of the cells occupied at time 0 that
    have been occupied ever since), 'msd' (mean-square displacement of the middle of the chain along the tube,
    in cells), and 'length' (mean number of occupied cells)."""
    if N < 2:
        raise ValueError("need at least 2 reptons")
    # link variables s_i = x_{i+1} - x_i in {0, 1}; start with random links (the equilibrium state)
    s = rng.integers(0, 2, size=(chains, N - 1)).astype(np.int8)
    x1 = np.zeros(chains, np.int64)                       # position of the first repton
    idx = np.arange(chains)
    first0, last0 = x1.copy(), x1 + s.sum(axis=1)
    lo, hi = first0.copy(), last0.copy()                  # still-occupied part of the original tube: [lo, hi]
    mid0 = 0.5 * (first0 + last0)
    t_out, surv, msd, length = [0.0], [1.0], [0.0], [float(np.mean(last0 - first0 + 1))]
    cells0 = (last0 - first0 + 1).astype(float)
    for sweep in range(1, sweeps + 1):
        which = rng.integers(0, N, size=(N, chains))
        direction = rng.integers(0, 2, size=(N, chains))  # 1: towards larger x
        for k in range(N):
            i, d = which[k], direction[k]
            # interior repton i (1 <= i <= N-2): forward if s[i-1] = 0 and s[i] = 1; backward if s[i-1] = 1 and s[i] = 0
            if N > 2:
                inner = (i > 0) & (i < N - 1)
                ii = np.where(inner, i, 1)
                left, right = s[idx, ii - 1], s[idx, ii]
                fwd = inner & (d == 1) & (left == 0) & (right == 1)
                bwd = inner & (d == 0) & (left == 1) & (right == 0)
                swap = fwd | bwd
                s[idx[swap], ii[swap] - 1] = right[swap]
                s[idx[swap], ii[swap]] = left[swap]
            # first repton: forward if s[0] = 1 (retract), backward if s[0] = 0 (advance into a new cell)
            f = i == 0
            f_fwd = f & (d == 1) & (s[:, 0] == 1)
            f_bwd = f & (d == 0) & (s[:, 0] == 0)
            s[f_fwd, 0] = 0
            x1[f_fwd] += 1
            s[f_bwd, 0] = 1
            x1[f_bwd] -= 1
            # last repton: forward if s[-1] = 0 (advance), backward if s[-1] = 1 (retract)
            l = i == N - 1
            l_fwd = l & (d == 1) & (s[:, -1] == 0)
            l_bwd = l & (d == 0) & (s[:, -1] == 1)
            s[l_fwd, -1] = 1
            s[l_bwd, -1] = 0
            if f_fwd.any() or l_bwd.any():
                xN = x1 + s.sum(axis=1)
                np.maximum(lo, x1, out=lo)
                np.minimum(hi, xN, out=hi)
        if sweep % record == 0:
            xN = x1 + s.sum(axis=1)
            t_out.append(float(sweep))
            surv.append(float(np.mean(np.clip(hi - lo + 1, 0, None) / cells0)))
            msd.append(float(np.mean((0.5 * (x1 + xN) - mid0) ** 2)))
            length.append(float(np.mean(xN - x1 + 1)))
    return {"time": np.array(t_out), "survival": np.array(surv), "msd": np.array(msd), "length": np.array(length)}


def sphere_points(n=48):
    """Quadrature points and weights on the unit sphere: Gauss-Legendre in cos(theta) (n points) and equally
    spaced in the azimuth (2 n points).  Returns (unit vectors, weights that sum to one)."""
    x, w = np.polynomial.legendre.leggauss(n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    st = np.sqrt(1 - x**2)
    u = np.stack([np.outer(st, np.cos(phi)), np.outer(st, np.sin(phi)), np.outer(x, np.ones(2 * n))], axis=-1).reshape(-1, 3)
    return u, np.repeat(w / (4 * n), 2 * n)


def orientation_tensor(E, n=48):
    """Strain measure of the tube model with independent alignment: 5 (<(E.u)(E.u)/|E.u|^2> - I/3), the average
    taken over isotropic unit vectors u; E is the deformation gradient.  The factor 5 makes the shear component
    equal to the shear strain for small strains."""
    E_arr = np.asarray(E, float)
    scale = float(np.max(np.abs(E_arr)))
    if scale == 0.0:
        raise ValueError("deformation gradient E must be non-zero")
    E_scaled = E_arr / scale
    u, w = sphere_points(n)
    v = u @ E_scaled.T
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return 5 * ((v * w[:, None]).T @ v - np.eye(3) / 3)


def shear_strain_measure(gamma, n=48):
    """(Q12, Q11 - Q22, Q22 - Q33) of the strain measure of `orientation_tensor` for the simple shear strain
    gamma (array allowed).  The average over directions uses the gradient direction as polar axis, with the
    Gauss points concentrated near the plane normal to it, x = sinh(k y)/sinh(k), where the integrand varies
    over a width of 1/gamma at large strains."""
    g = np.atleast_1d(np.asarray(gamma, float))
    y, wy = np.polynomial.legendre.leggauss(2 * n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    cp, sp = np.cos(phi)[None, :], np.sin(phi)[None, :]
    out = np.empty((len(g), 3))
    for k_, gk in enumerate(g):
        k = np.arcsinh(abs(gk)) + 1.0
        x = (np.sinh(k * y) / np.sinh(k))[:, None]
        w = (wy * k * np.cosh(k * y) / np.sinh(k))[:, None] / (4 * n)      # weights sum to one over the sphere
        st = np.sqrt(1 - x**2)
        v1, v2, v3 = st * cp + gk * x, x + 0 * cp, st * sp
        r2 = v1**2 + v2**2 + v3**2
        q12 = 5 * np.sum(w * v1 * v2 / r2)
        q11, q22, q33 = (5 * np.sum(w * c / r2) for c in (v1**2, v2**2, v3**2))
        out[k_] = q12, q11 - q22, q22 - q33
    return out


def damping_function(gamma, n=48):
    """h(gamma) = Q12(gamma)/gamma: the factor by which the modulus after a step strain gamma is lower than
    in the linear range."""
    g = np.atleast_1d(np.asarray(gamma, float))
    out = np.empty_like(g)
    small = np.abs(g) < 1e-4
    out[small] = 1.0 - (5.0 / 21.0) * g[small] ** 2
    if np.any(~small):
        out[~small] = shear_strain_measure(g[~small], n)[:, 0] / g[~small]
    return out


def extension_strain_measure(stretch, n=48):
    """Q11 - Q22 of `orientation_tensor` for a uniaxial extension with the stretch ratio 'stretch' (array allowed)."""
    lam = np.atleast_1d(np.asarray(stretch, float))
    if np.any(lam <= 0):
        raise ValueError("stretch ratio must be positive")
    # Axisymmetric 1D Gauss-Legendre quadrature along the stretch axis with sinh mapping at large stretch
    y, wy = np.polynomial.legendre.leggauss(2 * n)
    out = np.empty(len(lam))
    for k_, lk in enumerate(lam):
        k = abs(np.log(lk)) * 1.5 + 1.0
        x = np.sinh(k * y) / np.sinh(k)
        w = 0.5 * wy * k * np.cosh(k * y) / np.sinh(k)
        # Factor out max(lk^2, lk^-1) so arbitrary stretches never overflow or underflow
        if lk >= 1.0:
            inv3 = lk**-3.0
            num = x**2 - 0.5 * inv3 * (1.0 - x**2)
            den = x**2 + inv3 * (1.0 - x**2)
        else:
            l3 = lk**3.0
            num = l3 * x**2 - 0.5 * (1.0 - x**2)
            den = l3 * x**2 + (1.0 - x**2)
        out[k_] = 5.0 * np.sum(w * num / den)
    return out


def _memory_times_and_weights(tau_d, points):
    # Quadrature nodes s and weights w (summing to 1) for integrals of -d(mu)/ds f(s) ds = int_0^1 f(s(mu)) dmu.
    # Mapping mu = 1 - u^2 (dmu = 2 u du) clusters points near mu -> 1 (short times s -> 0+) while resolving s ~ tau_d.
    s_grid = np.geomspace(1e-13, 60.0, 6000) * tau_d
    mu_grid = tube_survival(s_grid, tau_d, terms=6000)
    u = (np.arange(points) + 0.5) / points
    target = 1.0 - u**2
    w = 2.0 * u / points
    return np.interp(target, mu_grid[::-1], s_grid[::-1]), w


def steady_shear_stress(rate, tau_d=1.0, points=400, n=32):
    """Steady shear stress and first normal stress difference over G_N at the shear rate 'rate' (array allowed):
    the integral of -d(mu)/ds times the strain measure at the strain rate*s (time-strain separable equation with
    the reptation memory function)."""
    s, w = _memory_times_and_weights(tau_d, points)
    r = np.atleast_1d(np.asarray(rate, float))
    out = np.empty((len(r), 2))
    for k, rk in enumerate(r):
        q = shear_strain_measure(rk * s, n)
        out[k] = float(np.sum(w * q[:, 0])), float(np.sum(w * q[:, 1]))
    return out


def steady_extension_stress(rate, tau_d=1.0, points=400, n=32):
    """Steady tensile stress (sigma_11 - sigma_22) over G_N in uniaxial extension at the rate 'rate'."""
    s, w = _memory_times_and_weights(tau_d, points)
    r = np.atleast_1d(np.asarray(rate, float))
    return np.array([float(np.sum(w * extension_strain_measure(np.exp(np.clip(rk * s, -100.0, 100.0)), n))) for rk in r])
