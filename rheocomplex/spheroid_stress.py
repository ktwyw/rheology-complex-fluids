"""Chapter 4: the stress of a dilute suspension of Brownian spheroids.

The stresslet of one spheroid follows from the resistance functions of a spheroid (closed forms, Jeffery 1922, in the
notation of Kim and Karrila 1991); the orientation distribution in any linear flow is found by a Galerkin method in
spherical harmonics; the stress is the average over the distribution plus the Brownian stress.  NumPy only.
The symmetry semi-axis is a, the equatorial semi-axis b, the axis ratio r = a/b; rates are in units of D_r."""

import numpy as np

from ._validation import as_int_param, as_real_array, as_real_float
from .einstein import _check_traceless_symmetric
from .jeffery import shape_factor

__all__ = [
    "OrientationSolver",
    "aligned_limits_extension",
    "dynamic_viscosity",
    "extension_distribution_moments",
    "extension_viscosity",
    "low_pe_viscosity",
    "moments",
    "particle_stress",
    "resistance_functions",
    "rod_extension_limits",
    "rod_viscosity_low_pe",
    "shear_functions",
    "stress_coefficients",
    "stresslet_free",
]


def resistance_functions(r):
    """Resistance functions of a spheroid of axis ratio r, made dimensionless with the symmetry semi-axis a:
    torque 8 pi eta a^3 Y^C, coupling Y^H, stresslet (20/3) pi eta a^3 (X^M, Y^M, Z^M).  The closed forms for the
    prolate spheroid are continued to the oblate one (imaginary eccentricity).  Returns a dictionary."""
    r = as_real_float(r, "r", positive=True)
    if abs(r - 1.0) < 0.05:
        s = (r - 1.0) * (r + 1.0) / (r * r)
        m = np.arange(18, dtype=float)
        sm = s**m
        d1 = float(np.sum(8.0 * (m + 1.0) / ((2.0 * m + 1.0) * (2.0 * m + 3.0)) * sm))
        dx = float(np.sum(8.0 * (m + 1.0) / ((2.0 * m + 3.0) * (2.0 * m + 5.0)) * sm))
        ny = -8.0 / 3.0 + float(np.sum(4.0 / ((2.0 * m + 3.0) * (2.0 * m + 5.0)) * (s * sm)))
        dy = float(np.sum(-12.0 / ((2.0 * m + 3.0) * (2.0 * m + 5.0)) * sm))
        dz = float(np.sum(48.0 / ((2.0 * m + 1.0) * (2.0 * m + 3.0) * (2.0 * m + 5.0)) * sm))
        return {
            "YC": 4.0 * (2.0 - s) / (3.0 * d1),
            "YH": 4.0 * s / (3.0 * d1),
            "XM": 8.0 / (15.0 * dx),
            "YM": 4.0 * ny / (5.0 * dy * d1),
            "ZM": 16.0 * (1.0 - s) / (5.0 * dz),
        }
    inv_r2 = 1.0 / (r * r)
    if r > 1.0:
        e = np.sqrt(1.0 - inv_r2)
        L = 2.0 * np.log(r * (1.0 + e))
    else:
        xi = np.sqrt(inv_r2 - 1.0)
        e = 1j * xi
        L = 2.0j * np.arctan(xi)
    d1 = -2.0 * e + (2.0 - inv_r2) * L
    out = {
        "YC": (4.0 / 3.0) * e**3 * (1.0 + inv_r2) / d1,
        "YH": (4.0 / 3.0) * e**5 / d1,
        "XM": (8.0 / 15.0) * e**5 / ((2.0 + inv_r2) * L - 6.0 * e),
        "YM": (4.0 / 5.0) * e**5 * (2.0 * e * (2.0 * inv_r2 - 1.0) - inv_r2 * L)
              / ((2.0 * e * (-1.0 - 2.0 * inv_r2) + 3.0 * inv_r2 * L) * d1),
        "ZM": (16.0 / 5.0) * e**5 * inv_r2 / (3.0 * inv_r2**2 * L - 2.0 * e * (5.0 * inv_r2 - 2.0)),
    }
    return {k: float(np.real(v)) for k, v in out.items()}


def stress_coefficients(r):
    """Coefficients (A, B, C, F) of the particle stress of a dilute suspension of torque-free spheroids,
    sigma_p = 2 eta_s phi [2 A <eeee>:E + 2 B (<ee>.E + E.<ee>) + C E + F D_r <ee>] + isotropic part.
    For a sphere (0, 0, 5/2, 0)."""
    r = float(r)
    f = resistance_functions(r)
    k = 2.5 * r**2                                       # (20/3) pi a^3 / (2 V), V = 4 pi a b^2 / 3
    if abs(r - 1.0) < 0.05:
        yf = f["YM"] - 0.6 * f["YH"] ** 2 / f["YC"]
        B = 0.5 * k * (yf - f["ZM"])
    else:
        eps = 1.0 / (r * r)
        if r > 1.0:
            e = np.sqrt(1.0 - eps)
            L = 2.0 * np.log(r * (1.0 + e))
        else:
            xi = np.sqrt(eps - 1.0)
            e = 1j * xi
            L = 2.0j * np.arctan(xi)
        num_b = 2.0 * e**5 * eps * (6.0 * L + 9.0 * eps * L - 22.0 * e - 8.0 * e * eps)
        den_b = (1.0 + eps) * (2.0 * e * (1.0 + 2.0 * eps) - 3.0 * eps * L) * (2.0 * e * (2.0 - 5.0 * eps) + 3.0 * eps**2 * L)
        B = float(np.real(num_b / den_b))
    A = 0.75 * k * (f["XM"] - f["ZM"]) - 2.0 * B
    C = k * f["ZM"]
    F = 9 * r**2 * f["YH"]                               # 3 beta zeta / (2 eta V) with zeta = 8 pi eta a^3 Y^C
    return A, B, C, F


def stresslet_free(e, E, r, a=1.0, eta=1.0):
    """Stresslet of one torque-free spheroid with its axis along e in a flow with rate of strain E."""
    if a <= 0 or eta <= 0:
        raise ValueError("a and eta must be positive")
    f = resistance_functions(r)
    yf = f["YM"] - 0.6 * f["YH"] ** 2 / f["YC"]
    e = np.asarray(e, float)
    norm_e = np.linalg.norm(e)
    if norm_e == 0:
        raise ValueError("axis vector e must be non-zero")
    e = e / norm_e
    E = _check_traceless_symmetric(E)
    ee = np.outer(e, e)
    s = e @ E @ e
    E0 = 1.5 * s * (ee - np.eye(3) / 3)
    E1 = ee @ E + E @ ee - 2 * s * ee
    E2 = E - E0 - E1
    return 20 / 3 * np.pi * eta * a**3 * (f["XM"] * E0 + yf * E1 + f["ZM"] * E2)


class OrientationSolver:
    """Galerkin solution of the equation of the orientation distribution f(e) of a spheroid in the flow u = L.x,
    df/dt = -div(f de/dt) + D_r lap f with D_r = 1, in real spherical harmonics of even degree up to lmax.
    The polar axis is the 3-axis (the vorticity axis of the simple shear u1 = gamma_dot x2)."""

    def __init__(self, lmax=24):
        lmax = as_int_param(lmax, "lmax", min_value=2)
        if lmax % 2:
            raise ValueError("lmax must be even and at least 2")
        self.lmax = lmax
        nmu, nph = lmax + 4, 2 * lmax + 8
        mu, wmu = np.polynomial.legendre.leggauss(nmu)
        ph = 2 * np.pi * np.arange(nph) / nph
        MU, PH = np.meshgrid(mu, ph, indexing="ij")
        self.w = (wmu[:, None] * np.full(nph, 2 * np.pi / nph)[None, :]).ravel()
        mu_, ph_ = MU.ravel(), PH.ravel()
        s = np.sqrt(1 - mu_**2)
        self.e = np.c_[s * np.cos(ph_), s * np.sin(ph_), mu_]
        Y, dYmu, dYph, ls = [], [], [], []
        for m in range(0, lmax + 1):
            P = {m: s**m}
            if m + 1 <= lmax:
                P[m + 1] = mu_ * (2 * m + 1) * P[m]
            for l in range(m + 2, lmax + 1):
                P[l] = (mu_ * (2 * l - 1) * P[l - 1] - (l + m - 1) * P[l - 2]) / (l - m)
            for l in range(m, lmax + 1):
                if l % 2:
                    continue
                Pl = P[l]
                Plm1 = P[l - 1] if l - 1 >= m else 0.0
                dP = (l * mu_ * Pl - (l + m) * Plm1) / (mu_**2 - 1)
                for trig, dtrig in ((np.cos, lambda x: -np.sin(x)), (np.sin, np.cos)) if m else ((np.cos, None),):
                    y = Pl * trig(m * ph_)
                    norm = np.sqrt(np.sum(self.w * y * y))
                    Y.append(y / norm)
                    dYmu.append(dP * trig(m * ph_) / norm)
                    dYph.append(m * Pl * dtrig(m * ph_) / norm if m else np.zeros_like(y))
                    ls.append(l)
        order = np.argsort(ls, kind="stable")
        self.Y = np.array(Y)[order]
        self.dYmu = np.array(dYmu)[order]
        self.dYph = np.array(dYph)[order]
        self.l = np.array(ls)[order]

    def operator(self, L, r):
        """Matrix M with dc/dt = M c for the coefficients c of f = sum c_j Y_j (weak form)."""
        L = np.asarray(L, float)
        E, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
        e = self.e
        Ee = e @ E.T
        edot = e @ W.T + shape_factor(r) * (Ee - e * np.sum(e * Ee, axis=1, keepdims=True))
        phdot = (e[:, 0] * edot[:, 1] - e[:, 1] * edot[:, 0]) / (e[:, 0] ** 2 + e[:, 1] ** 2)
        adv = self.dYmu * edot[:, 2] + self.dYph * phdot          # (de/dt).grad Y_i on the grid
        K = (adv * self.w) @ self.Y.T
        return K - np.diag(self.l * (self.l + 1.0))

    def steady_coefficients(self, L, r):
        """Spherical-harmonic coefficients c of the steady orientation distribution (c[0] = (4 pi)^(-1/2))."""
        M = self.operator(L, r)
        c = np.zeros(len(self.l))
        c[0] = 1.0 / np.sqrt(4.0 * np.pi)
        c[1:] = np.linalg.solve(M[1:, 1:], -M[1:, 0] * c[0])
        return c

    def steady(self, L, r):
        """Steady distribution on the quadrature points (normalised to 1 over the sphere)."""
        return self.steady_coefficients(L, r) @ self.Y

    def evolve(self, f0, L, r, t):
        """Distribution at the times t (array, increasing from 0) from the distribution f0 on the quadrature points,
        by the eigenvectors of the operator."""
        M = self.operator(L, r)
        lam, V = np.linalg.eig(M)
        c0 = np.linalg.solve(V, (self.Y * self.w) @ f0)
        return [np.real((V * np.exp(lam * tt)) @ c0) @ self.Y for tt in np.atleast_1d(t)]


def moments(e, w, f):
    """Second and fourth moments <ee>, <eeee> of a distribution f given on points e with weights w."""
    wf = w * f
    A2 = np.einsum("n,ni,nj->ij", wf, e, e)
    A4 = np.einsum("n,ni,nj,nk,nl->ijkl", wf, e, e, e, e)
    return A2, A4


def particle_stress(E, A2, A4, r, D_r=1.0):
    """Deviatoric particle stress divided by eta_s phi, from the moments of the orientation; the second returned
    value is the Brownian part alone."""
    A, B, C, F = stress_coefficients(r)
    E = np.asarray(E, float)
    hyd = 2 * (2 * A * np.einsum("ijkl,kl->ij", A4, E) + 2 * B * (A2 @ E + E @ A2) + C * E)
    bro = 2 * F * D_r * A2
    dev = lambda s: s - np.trace(s) / 3 * np.eye(3)
    return dev(hyd + bro), dev(bro)


def _isotropic_fourth_moment():
    I4 = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l_ in range(3):
                    I4[i, j, k, l_] = ((i == j) * (k == l_) + (i == k) * (j == l_) + (i == l_) * (j == k)) / 15.0
    return I4


_ISO_A2 = np.eye(3) / 3.0
_ISO_A4 = _isotropic_fourth_moment()


def shear_functions(Pe, r, solver=None):
    """Steady simple shear u1 = gamma_dot x2 with Pe = gamma_dot / D_r.  Returns the intrinsic viscosity
    [eta] = (eta - eta_s) / (eta_s phi), the intrinsic normal stress differences N1 / (eta_s phi D_r) and
    N2 / (eta_s phi D_r), and the Brownian part of the intrinsic viscosity."""
    Pe_v = as_real_float(Pe, "Pe")
    r_v = as_real_float(r, "r", positive=True)
    solver = solver or OrientationSolver(24)
    if Pe_v == 0.0:
        return low_pe_viscosity(r_v), 0.0, 0.0, stress_coefficients(r_v)[3] * shape_factor(r_v) / 15.0

    # At small |Pe|, separate odd (O(Pe), O(Pe^3)) and even (O(Pe^2), O(Pe^4)) perturbation modes of the
    # Galerkin operator so [eta] and [N_1], [N_2] suffer zero O(1) isotropic-moment cancellation down to |Pe| = 1e-150.
    if abs(Pe_v) < 1e-2:
        L1 = np.zeros((3, 3))
        L1[0, 1] = 1.0
        diag_l = solver.l[1:] * (solver.l[1:] + 1.0)
        K1 = solver.operator(L1, r_v) + np.diag(solver.l * (solver.l + 1.0))
        c0 = 1.0 / np.sqrt(4.0 * np.pi)
        c1 = (K1[1:, 0] * c0) / diag_l
        K11 = K1[1:, 1:]
        c2 = (K11 @ c1) / diag_l
        c3 = (K11 @ c2) / diag_l
        c4 = (K11 @ c3) / diag_l
        pe2 = Pe_v * Pe_v
        # Odd anisotropy / Pe -> shear stress / Pe; Even anisotropy -> normal stresses (proportional to Pe^2)
        f_odd_over_pe = (c1 + pe2 * c3) @ solver.Y[1:]
        f_even = (pe2 * (c2 + pe2 * c4)) @ solver.Y[1:]
        dA2_odd, dA4_odd = moments(solver.e, solver.w, f_odd_over_pe)
        dA2_even, dA4_even = moments(solver.e, solver.w, f_even)
        E1 = 0.5 * (L1 + L1.T)
        # Hydrodynamic stress is O(Pe) * (_ISO + Pe^2 * dA_even_over_pe2); Brownian stress is 2*F*dA2
        A, B, C, F = stress_coefficients(r_v)
        A2_tot_even = _ISO_A2 + dA2_even
        A4_tot_even = _ISO_A4 + dA4_even
        hyd_over_pe = 2.0 * (2.0 * A * np.einsum("ijkl,kl->ij", A4_tot_even, E1) + 2.0 * B * (A2_tot_even @ E1 + E1 @ A2_tot_even) + C * E1)
        bro_over_pe = 2.0 * F * dA2_odd
        eta_int = float(hyd_over_pe[0, 1] + bro_over_pe[0, 1])
        eta_bro = float(bro_over_pe[0, 1])
        # Normal stresses come from Pe * (even hydrodynamic from odd anisotropy*Pe) + Brownian even anisotropy
        hyd_norm = 2.0 * (Pe_v * Pe_v) * (2.0 * A * np.einsum("ijkl,kl->ij", dA4_odd, E1) + 2.0 * B * (dA2_odd @ E1 + E1 @ dA2_odd))
        bro_norm = 2.0 * F * dA2_even
        s_norm = hyd_norm + bro_norm
        return eta_int, float(s_norm[0, 0] - s_norm[1, 1]), float(s_norm[1, 1] - s_norm[2, 2]), eta_bro

    L = np.zeros((3, 3))
    L[0, 1] = Pe_v
    c = solver.steady_coefficients(L, r_v)
    dA2, dA4 = moments(solver.e, solver.w, c[1:] @ solver.Y[1:])
    s, sb = particle_stress(0.5 * (L + L.T), _ISO_A2 + dA2, _ISO_A4 + dA4, r_v)
    # Subtract the isotropic part of A2 directly in sb so Brownian stress never suffers 1/3 - 1/3 grid roundoff
    F = stress_coefficients(r_v)[3]
    sb_exact = 2.0 * F * (dA2 - np.trace(dA2) / 3.0 * np.eye(3))
    s_exact = (s - sb) + sb_exact
    return float(s_exact[0, 1] / Pe_v), float(s_exact[0, 0] - s_exact[1, 1]), float(s_exact[1, 1] - s_exact[2, 2]), float(sb_exact[0, 1] / Pe_v)


def low_pe_viscosity(r):
    """Intrinsic viscosity at Pe -> 0: 4A/15 + 4B/3 + C + F beta / 15 (the last term is the Brownian stress)."""
    A, B, C, F = stress_coefficients(r)
    return 4 * A / 15 + 4 * B / 3 + C + F * shape_factor(r) / 15


def dynamic_viscosity(omega, r, D_r=1.0):
    """Complex intrinsic viscosity [eta*] = [eta'] - i [eta''] in small-amplitude oscillation: one relaxation time
    1 / (6 D_r).  Returns ([eta'], [eta''])."""
    from .chains import _maxwell_kernels

    r_v = as_real_float(r, "r", positive=True)
    dr_v = as_real_float(D_r, "D_r", positive=True)
    w_arr = as_real_array(omega, "omega")
    A, B, C, F = stress_coefficients(r_v)
    lam = 1.0 / (6.0 * dr_v)
    x = w_arr * lam
    g = F * shape_factor(r_v) / 15.0
    ks, kl = _maxwell_kernels(x)
    return 4 * A / 15 + 4 * B / 3 + C + g * (1.0 - ks), g * kl


def _extension_moments_and_anisotropy(Pe, r, n=400):
    """Return (<e1^2>, <e1^4>, (<e1^2> - <e2^2>)) for f ~ exp(g mu^2), g = (3/4) beta Pe,
    using an exact 9-term power series for |g| < 1e-2 and boundary-layer Gauss-Legendre quadrature for |g| > 25."""
    Pe_v = as_real_float(Pe, "Pe")
    r_v = as_real_float(r, "r", positive=True)
    n_v = as_int_param(n, "n", min_value=8)
    g = 0.75 * shape_factor(r_v) * Pe_v
    if abs(g) < 1e-2:
        j = np.arange(9, dtype=float)
        fac = np.array([1.0, 1.0, 2.0, 6.0, 24.0, 120.0, 720.0, 5040.0, 40320.0])
        gj = (g ** j) / fac
        i0 = float(np.sum(gj / (2.0 * j + 1.0)))
        i1 = float(np.sum(gj / (2.0 * j + 3.0)))
        i2 = float(np.sum(gj / (2.0 * j + 5.0)))
        # Exact cancellation-free <e1^2> - <e2^2> = (3 m2 - 1) / 2 = sum_{j>=1} (g^j/j!) * (2j) / ((2j+1)(2j+3)) / I_0
        j1 = j[1:]
        aniso = float(np.sum(gj[1:] * (2.0 * j1) / ((2.0 * j1 + 1.0) * (2.0 * j1 + 3.0))) / i0)
        return i1 / i0, i2 / i0, aniso

    xi, wi = np.polynomial.legendre.leggauss(n_v)
    t01 = 0.5 * (xi + 1.0)
    w01 = 0.5 * wi
    if g > 25.0:
        # Concentrate all quadrature nodes in the pole boundary layer 1 - mu = u^2 <= min(1, 45 / g)
        u_max = min(1.0, float(np.sqrt(45.0 / g)))
        u = u_max * t01
        mu = 1.0 - u * u
        # g * (mu^2 - 1) = -g * u^2 * (2 - u^2) <= 0
        wt = w01 * (2.0 * u_max * u) * np.exp(-g * u * u * (2.0 - u * u))
    elif g < -25.0:
        # Concentrate all quadrature nodes in the equatorial Gaussian sheet mu <= min(1, sqrt(45 / |g|))
        mu_max = min(1.0, float(np.sqrt(45.0 / (-g))))
        mu = mu_max * t01
        wt = w01 * mu_max * np.exp(g * mu * mu)
    else:
        mu = t01
        eg = g * mu * mu
        wt = w01 * np.exp(eg - float(np.max(eg)))
    wt /= float(np.sum(wt))
    m2 = float(np.sum(wt * mu * mu))
    m4 = float(np.sum(wt * (mu ** 4)))
    return m2, m4, 0.5 * (3.0 * m2 - 1.0)


def extension_distribution_moments(Pe, r, n=400):
    """Uniaxial extension along the 1-axis with rate eps_dot = Pe D_r (Pe < 0: compression).  The flow has no
    vorticity and the steady distribution is the Boltzmann form f ~ exp(3 beta Pe e1^2 / 4).  Returns
    (<e1^2>, <e1^4>) by Gauss-Legendre quadrature (with small-Pe power series and large-|Pe| boundary-layer mapping)."""
    m2, m4, _ = _extension_moments_and_anisotropy(Pe, r, n=n)
    return m2, m4


def extension_viscosity(Pe, r):
    """Intrinsic viscosity in uniaxial extension, (eta_u - 3 eta_s) / (3 eta_s phi), at Pe = eps_dot / D_r."""
    Pe_v = as_real_float(Pe, "Pe")
    r_v = as_real_float(r, "r", positive=True)
    if Pe_v == 0.0:
        return low_pe_viscosity(r_v)
    A, B, C, F = stress_coefficients(r_v)
    m2, m4, aniso = _extension_moments_and_anisotropy(Pe_v, r_v)
    # axisymmetric moments about the 1-axis; E = Pe diag(1, -1/2, -1/2)
    q11 = Pe_v * (m4 - 0.5 * (m2 - m4))
    e22 = 0.5 * (m2 - m4)
    e2222 = 3.0 / 8.0 * (1.0 - 2.0 * m2 + m4)
    e2233 = 1.0 / 8.0 * (1.0 - 2.0 * m2 + m4)
    q22 = Pe_v * (e22 - 0.5 * (e2222 + e2233))
    a11, a22 = m2, 0.5 * (1.0 - m2)
    hyd_over_pe = 2.0 * (2.0 * A * ((q11 - q22) / Pe_v) + 2.0 * B * (2.0 * a11 + a22) + 1.5 * C)
    bro_over_pe = 2.0 * F * (aniso / Pe_v)
    return float((hyd_over_pe + bro_over_pe) / 3.0)


def aligned_limits_extension(r):
    """Limits of the intrinsic viscosity in uniaxial extension for |Pe| -> infinity when beta > 0 (prolate): axis along
    the stretching direction (Pe -> +infinity), and axes spread evenly in the plane normal to the compression
    direction (Pe -> -infinity).  For beta < 0 the two limits are exchanged."""
    A, B, C, _ = stress_coefficients(r)
    along = (2 * (2 * A * 1.0 + 2 * B * 2.0 + 1.5 * C)) / 3        # m2 = m4 = 1
    # m2 = m4 = 0: <e2^4> = 3/8, <e2^2 e3^2> = 1/8
    q22 = -0.5 * (3 / 8 + 1 / 8)
    plane = (2 * (2 * A * (0 - q22) + 2 * B * 0.5 + 1.5 * C)) / 3
    return (along, plane) if r >= 1 else (plane, along)


def rod_viscosity_low_pe(r):
    """Literature formula for long prolate spheroids at Pe -> 0:
    r^2/15 [3/(ln 2r - 1/2) + 1/(ln 2r - 3/2)] + 8/5."""
    r_arr = np.asarray(r, float)
    if np.any(r_arr <= 0.5 * np.exp(1.5)):
        raise ValueError("slender-rod formula requires ln(2r) > 3/2 (r > 2.241)")
    return r_arr**2 / 15 * (3 / (np.log(2 * r_arr) - 0.5) + 1 / (np.log(2 * r_arr) - 1.5)) + 1.6


def rod_extension_limits(r):
    """Literature formulas for long prolate spheroids in uniaxial extension at Pe -> +infinity and -infinity,
    r^2 / (3 (ln 2r - 3/2)) - 6 ln(2r) / r^2 and r^2 / (12 (ln 2r - 3/2)) + 5/2 - 6 ln(2r) / r^2."""
    r_arr = np.asarray(r, float)
    if np.any(r_arr <= 0.5 * np.exp(1.5)):
        raise ValueError("slender-rod formula requires ln(2r) > 3/2 (r > 2.241)")
    lead = r_arr**2 / (np.log(2 * r_arr) - 1.5)
    tail = 6 * np.log(2 * r_arr) / r_arr**2
    return lead / 3 - tail, lead / 12 + 2.5 - tail
