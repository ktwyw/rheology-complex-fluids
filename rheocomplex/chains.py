"""Chapter 12: dilute polymer solutions.  The Hookean dumbbell (second-moment equation, closed material
functions, Brownian dynamics), the Rouse chain (Rouse 1953) and the Zimm chain with pre-averaged hydrodynamic
interaction (Zimm 1956): relaxation spectra, dynamic moduli and intrinsic viscosity.  NumPy only.

Units: unless stated otherwise lengths are in units of (kT/H)^(1/2), with H the spring constant, times in
units chosen by the caller through the dumbbell relaxation time lam = zeta/(4 H), and polymer stresses in units
of n k T (n chains per volume).  The conformation tensor is c = H <RR> / (k T), equal to the unit tensor at rest."""

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float

__all__ = ["K_BOLTZMANN", "R_GAS", "PHI_ZIMM", "spring_constant", "dumbbell_time", "shear", "extension",
           "conformation_rate", "evolve_conformation", "steady_shear_conformation", "steady_extension_conformation",
           "shear_startup", "extension_startup", "extension_viscosity", "polymer_stress", "brownian_dumbbells",
           "rouse_matrix", "rouse_eigenvalues", "zimm_eigenvalues", "relaxation_times", "relaxation_modulus",
           "dynamic_moduli", "steady_compliance_factor", "flory_constant", "intrinsic_viscosity",
           "longest_time_from_intrinsic_viscosity", "brownian_chain", "end_vector_correlation"]

K_BOLTZMANN = 1.380649e-23      # J/K
R_GAS = 8.314462618             # J/(mol K)
N_AVOGADRO = 6.02214076e23      # 1/mol
PHI_ZIMM = 2.84e23              # 1/mol, non-draining limit with pre-averaged interaction (Zimm 1956), cgs units


def spring_constant(r2_mean, T=298.15):
    """Spring constant of the Gaussian chain, H = 3 k T / <r^2> (N/m for <r^2> in m^2)."""
    r2_v = as_real_array(r2_mean, "r2_mean", positive=True)
    T_v = as_real_float(T, "T", positive=True)
    out = 3.0 * K_BOLTZMANN * T_v / r2_v
    return float(out) if np.ndim(r2_mean) == 0 else out


def dumbbell_time(zeta, H):
    """Relaxation time of the Hookean dumbbell, zeta / (4 H)."""
    z_v = as_real_array(zeta, "zeta", positive=True)
    h_v = as_real_array(H, "H", positive=True)
    out = z_v / (4.0 * h_v)
    return float(out) if (np.ndim(zeta) == 0 and np.ndim(H) == 0) else out


def shear(rate):
    """Velocity gradient of simple shear, v_1 = rate x_2 (kappa_12 = rate)."""
    k = np.zeros((3, 3))
    k[0, 1] = rate
    return k


def extension(rate):
    """Velocity gradient of uniaxial extension, diag(rate, -rate/2, -rate/2)."""
    return np.diag([rate, -rate / 2, -rate / 2])


def conformation_rate(c, kappa, lam):
    """dc/dt = kappa.c + c.kappa^T - (c - I)/lam: the second-moment equation of the Hookean dumbbell."""
    return kappa @ c + c @ kappa.T - (c - np.eye(3)) / lam


def evolve_conformation(t, kappa_of_t, lam, c0=None):
    """Conformation tensor at the times t for a velocity gradient that may vary in time (classical Runge-Kutta)."""
    c = np.eye(3) if c0 is None else np.array(c0, float)
    out = [c.copy()]
    for t0, t1 in zip(t[:-1], t[1:]):
        h = t1 - t0
        k1 = conformation_rate(c, kappa_of_t(t0), lam)
        k2 = conformation_rate(c + h / 2 * k1, kappa_of_t(t0 + h / 2), lam)
        k3 = conformation_rate(c + h / 2 * k2, kappa_of_t(t0 + h / 2), lam)
        k4 = conformation_rate(c + h * k3, kappa_of_t(t1), lam)
        c = c + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(c.copy())
    return np.array(out)


def polymer_stress(c):
    """Polymer stress over n k T: c - I (tension positive)."""
    return np.asarray(c, float) - np.eye(3)


def steady_shear_conformation(wi):
    """Steady conformation in shear at the Weissenberg number wi = rate lam: c11 = 1 + 2 wi^2, c12 = wi, c22 = c33 = 1."""
    c = np.eye(3)
    c[0, 0] = 1 + 2 * wi**2
    c[0, 1] = c[1, 0] = wi
    return c


def steady_extension_conformation(wi):
    """Steady conformation in uniaxial extension at wi = rate lam < 1/2: c11 = 1/(1 - 2 wi), c22 = c33 = 1/(1 + wi)."""
    if wi >= 0.5 or wi <= -1:
        raise ValueError("no steady state for wi >= 1/2 (or wi <= -1)")
    return np.diag([1 / (1 - 2 * wi), 1 / (1 + wi), 1 / (1 + wi)])


def _phi2_decay(s):
    """Cancellation-free ``1 - exp(-s) * (1 + s)`` for ``s >= 0``."""
    s = np.asarray(s, dtype=float)
    small = s < 1e-2
    ss = np.where(small, s, 0.0)
    series = (ss * ss) * (0.5 - ss * (1.0 / 3.0 - ss * (1.0 / 8.0 - ss * (1.0 / 30.0 - ss / 144.0))))
    safe_s = np.where(small, 1.0, s)
    exact = 1.0 - np.exp(-safe_s) * (1.0 + safe_s)
    return np.where(small, series, exact)


def shear_startup(t, wi, lam=1.0):
    """Start-up of steady shear from rest: returns (shear stress, first normal stress difference) over n k T:
    wi (1 - e^(-t/lam)) and 2 wi^2 [1 - e^(-t/lam) (1 + t/lam)]."""
    lam_v = as_real_float(lam, "lam", positive=True)
    t_arr = as_real_array(t, "t", non_negative=True)
    wi_arr = as_real_array(wi, "wi")
    scalar = np.ndim(t) == 0 and np.ndim(wi) == 0
    s = t_arr / lam_v
    tau12 = wi_arr * (-np.expm1(-s))
    n1 = 2.0 * (wi_arr ** 2) * _phi2_decay(s)
    if scalar:
        return float(tau12), float(n1)
    return tau12, n1


def _phi1(z):
    """Cancellation- and overflow-free evaluation of ``(1 - exp(-z)) / z``."""
    z = np.asarray(z, dtype=float)
    small = np.abs(z) < 1e-4
    zs = np.where(small, z, 0.0)
    series = 1.0 - zs * (0.5 - zs * (1.0 / 6.0 - zs * (1.0 / 24.0 - zs / 120.0)))
    neg_huge = z < -700.0
    z_safe = np.where(small | neg_huge, 1.0, z)
    reg = -np.expm1(-z_safe) / z_safe
    with np.errstate(over="ignore"):
        huge_val = np.where(neg_huge, np.exp(np.where(neg_huge, -z, 0.0)) / np.where(neg_huge, -z, 1.0), 0.0)
    return np.where(small, series, np.where(neg_huge, huge_val, reg))


def extension_startup(t, wi, lam=1.0):
    """Start-up of uniaxial extension from rest: (c11, c22) at the time t; valid for any wi (c11 grows without
    bound for wi >= 1/2 and c22 for wi <= -1)."""
    lam_v = as_real_float(lam, "lam", positive=True)
    t_arr = as_real_array(t, "t", non_negative=True)
    wi_arr_in = as_real_array(wi, "wi")
    scalar = np.ndim(t) == 0 and np.ndim(wi) == 0
    s, wi_arr = np.broadcast_arrays(t_arr / lam_v, wi_arr_in)
    c11 = 1.0 + 2.0 * wi_arr * s * _phi1((1.0 - 2.0 * wi_arr) * s)
    c22 = 1.0 - wi_arr * s * _phi1((1.0 + wi_arr) * s)
    if scalar:
        return float(c11), float(c22)
    return c11, c22


def extension_viscosity(wi):
    """Polymer part of the steady uniaxial extensional viscosity over n k T lam: 3 / ((1 + wi)(1 - 2 wi))."""
    wi_in = wi
    wi = np.asarray(wi, float)
    if np.any((wi >= 0.5) | (wi <= -1.0)):
        raise ValueError("no steady state for wi >= 1/2 or wi <= -1")
    out = 3 / ((1 + wi) * (1 - 2 * wi))
    return float(out) if np.ndim(wi_in) == 0 else out


def brownian_dumbbells(samples, kappa, lam, dt, steps, rng, q0=None, record=1):
    """Brownian dynamics of Hookean dumbbells in a homogeneous flow (Euler-Maruyama):
    dQ = (kappa.Q - Q / (2 lam)) dt + (dt / lam)^(1/2) w, with w a vector of unit normal numbers.
    Starts from equilibrium (unit normal components) unless q0 is given.  Returns (times, conformation tensors
    <QQ> at every 'record' steps, final connector vectors)."""
    q = rng.normal(size=(samples, 3)) if q0 is None else np.array(q0, float)
    kT = np.asarray(kappa, float).T
    t, c = [0.0], [q.T @ q / samples]
    amp = np.sqrt(dt / lam)
    for i in range(1, steps + 1):
        q = q + (q @ kT - q / (2 * lam)) * dt + amp * rng.normal(size=q.shape)
        if i % record == 0:
            t.append(i * dt)
            c.append(q.T @ q / samples)
    return np.array(t), np.array(c), q


def _difference(N):
    d = np.zeros((N - 1, N))
    i = np.arange(N - 1)
    d[i, i], d[i, i + 1] = -1.0, 1.0
    return d


def rouse_matrix(N):
    """Connectivity matrix of a chain of N beads joined by N - 1 springs (N by N, tridiagonal)."""
    N_v = as_int_param(N, "N", min_value=2)
    d = _difference(N_v)
    return d.T @ d


def rouse_eigenvalues(N):
    """The N - 1 non-zero eigenvalues of the Rouse matrix: 4 sin^2(i pi / (2 N)), i = 1 ... N - 1."""
    N_v = as_int_param(N, "N", min_value=2)
    i = np.arange(1, N_v)
    return 4 * np.sin(i * np.pi / (2 * N_v)) ** 2


def zimm_eigenvalues(N, h_star=0.25):
    """The N - 1 non-zero eigenvalues of the product of the pre-averaged mobility matrix and the Rouse matrix,
    in increasing order.  The mobility matrix is 1 on the diagonal and h* (2/|i - j|)^(1/2) elsewhere, with the
    hydrodynamic interaction parameter h* = zeta / (eta_s b (12 pi^3)^(1/2)), b the root-mean-square spring
    length.  h* = 0 gives the Rouse chain."""
    N_v = as_int_param(N, "N", min_value=2)
    hs_v = as_real_float(h_star, "h_star")
    if not 0.0 <= hs_v < 0.5:
        raise ValueError("h* must lie in [0, 0.5)")
    idx = np.arange(N_v)
    dist = np.abs(idx[:, None] - idx[None, :]).astype(float)
    mob = np.where(dist > 0, hs_v * np.sqrt(2 / np.maximum(dist, 1)), 1.0)
    d = _difference(N_v)
    return np.linalg.eigvalsh(d @ mob @ d.T)


def relaxation_times(eigenvalues, lam=1.0):
    """Relaxation times of the modes, 2 lam / a_i, with lam = zeta / (4 H) the time of the dumbbell made of
    one spring (for two beads a_1 = 2 and the time is lam)."""
    lam_v = as_real_float(lam, "lam", positive=True)
    eig_arr = as_real_array(eigenvalues, "eigenvalues", positive=True, allow_empty=False)
    return 2.0 * lam_v / eig_arr


def relaxation_modulus(t, times):
    """G(t) over n k T: the sum of exp(-t / lam_i)."""
    t_arr = np.atleast_1d(as_real_array(t, "t", non_negative=True))
    times_arr = as_real_array(times, "times", positive=True, allow_empty=False)
    return np.exp(-t_arr[:, None] / times_arr[None, :]).sum(axis=1)


def _maxwell_kernels(x):
    """Overflow-safe (x^2 / (1 + x^2), x / (1 + x^2)) for arbitrary float64 x."""
    x = np.asarray(x, dtype=float)
    if x.size == 0 or float(np.max(np.abs(x))) <= 1e150:
        x2 = x * x
        inv_den = 1.0 / (1.0 + x2)
        return x2 * inv_den, x * inv_den
    big = np.abs(x) > 1.0
    x_small = np.where(big, 0.0, x)
    inv = np.where(big, 1.0 / np.where(big, x, 1.0), 0.0)
    k_storage = np.where(big, 1.0 / (1.0 + inv**2), x_small**2 / (1.0 + x_small**2))
    k_loss = np.where(big, inv / (1.0 + inv**2), x_small / (1.0 + x_small**2))
    return k_storage, k_loss


def dynamic_moduli(omega, times):
    """(G', G'') over n k T of the polymer for the relaxation times 'times'."""
    x = np.atleast_1d(np.asarray(omega, float))[:, None] * np.asarray(times, float)[None, :]
    ks, kl = _maxwell_kernels(x)
    return ks.sum(axis=1), kl.sum(axis=1)


def steady_compliance_factor(times):
    """Sum of lam_i^2 over the square of the sum of lam_i: the steady-state compliance of the polymer
    contribution times n k T (1 for one mode, 2/5 for a long Rouse chain)."""
    times = np.asarray(times, float)
    return float(np.sum(times**2) / np.sum(times) ** 2)


def flory_constant(N, h_star=0.25):
    """Flory constant Phi = [eta] M / <r^2>^(3/2) (1/mol, for cgs units) of a Zimm chain of N beads:
    N_A h* (12 pi^3)^(1/2) sum(1/a_i) / (6 (N - 1)^(3/2))."""
    a = zimm_eigenvalues(N, h_star)
    return N_AVOGADRO * h_star * np.sqrt(12 * np.pi**3) * np.sum(1 / a) / (6 * (N - 1) ** 1.5)


def intrinsic_viscosity(times_s, M, eta_s, T=298.15):
    """Intrinsic viscosity (m^3/kg) from the relaxation times (s): R T sum(lam_i) / (M eta_s), M in kg/mol."""
    return R_GAS * T * np.sum(times_s) / (M * eta_s)


def longest_time_from_intrinsic_viscosity(eta_int, M, eta_s, T=298.15, spectrum_sum=np.pi**2 / 6):
    """Longest relaxation time (s) from the intrinsic viscosity (m^3/kg), M (kg/mol) and the solvent viscosity:
    [eta] eta_s M / (R T S), with S the sum of lam_i/lam_1 (pi^2/6 for the Rouse chain, 2.37 for the Zimm chain)."""
    return eta_int * eta_s * M / (R_GAS * T * spectrum_sum)


def brownian_chain(N, samples, lam, dt, steps, rng, record=1):
    """Brownian dynamics of free-draining bead-spring chains at rest, started from equilibrium:
    dx = -(A x) dt / (4 lam) + (dt / (2 lam))^(1/2) w for each Cartesian component.
    Returns (times, end-to-end vectors at every 'record' steps: array times by samples by 3)."""
    springs = rng.normal(size=(samples, N - 1, 3))
    x = np.concatenate([np.zeros((samples, 1, 3)), np.cumsum(springs, axis=1)], axis=1)
    A = rouse_matrix(N)
    amp = np.sqrt(dt / (2 * lam))
    t, ends = [0.0], [x[:, -1] - x[:, 0]]
    for i in range(1, steps + 1):
        x = x - np.matmul(A, x) * dt / (4 * lam) + amp * rng.normal(size=x.shape)
        if i % record == 0:
            t.append(i * dt)
            ends.append(x[:, -1] - x[:, 0])
    return np.array(t), np.array(ends)


def end_vector_correlation(t, N, lam=1.0):
    """Exact <R(0).R(t)> of the end-to-end vector of the free-draining chain of N beads, in units of kT/H:
    the sum over modes of 3 (v_N - v_1)^2 / a_i exp(-a_i t / (4 lam)), with v the eigenvectors of the Rouse matrix."""
    a, v = np.linalg.eigh(rouse_matrix(N))
    w = 3 * (v[-1, 1:] - v[0, 1:]) ** 2 / a[1:]
    t = np.atleast_1d(np.asarray(t, float))
    return (w[None, :] * np.exp(-a[1:][None, :] * t[:, None] / (4 * lam))).sum(axis=1)
