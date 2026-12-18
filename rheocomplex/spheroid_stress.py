"""Chapter 4: the stress of a dilute suspension of Brownian spheroids.

The stresslet of one spheroid follows from the resistance functions of a spheroid (closed forms, Jeffery 1922, in the
notation of Kim and Karrila 1991); the orientation distribution in any linear flow is found by a Galerkin method in
spherical harmonics; the stress is the average over the distribution plus the Brownian stress.  NumPy only.
The symmetry semi-axis is a, the equatorial semi-axis b, the axis ratio r = a/b; rates are in units of D_r."""

import numpy as np

from .jeffery import shape_factor

__all__ = ["resistance_functions", "stress_coefficients", "stresslet_free", "OrientationSolver", "moments",
           "particle_stress", "shear_functions", "extension_distribution_moments", "extension_viscosity",
           "low_pe_viscosity", "dynamic_viscosity", "aligned_limits_extension", "rod_viscosity_low_pe",
           "rod_extension_limits"]


def resistance_functions(r):
    """Resistance functions of a spheroid of axis ratio r, made dimensionless with the symmetry semi-axis a:
    torque 8 pi eta a^3 Y^C, coupling Y^H, stresslet (20/3) pi eta a^3 (X^M, Y^M, Z^M).  The closed forms for the
    prolate spheroid are continued to the oblate one (imaginary eccentricity).  Returns a dictionary."""
    r = float(r)
    if r <= 0:
        raise ValueError("the axis ratio must be positive")
    if abs(r - 1) < 4.999e-3:
        # the closed forms lose accuracy near the sphere: quadratic interpolation through the sphere (all 1, Y^H = 0)
        h = 5e-3
        lo, hi = resistance_functions(1 - h), resistance_functions(1 + h)
        x = (r - 1) / h
        mid = {"YC": 1.0, "YH": 0.0, "XM": 1.0, "YM": 1.0, "ZM": 1.0}
        return {k: 0.5 * x * (x - 1) * lo[k] + (1 - x * x) * mid[k] + 0.5 * x * (x + 1) * hi[k] for k in lo}
    e = np.sqrt(complex(1 - 1 / r**2))
    L = np.log((1 + e) / (1 - e))
    out = {
        "YC": 4 / 3 * e**3 * (2 - e**2) / (-2 * e + (1 + e**2) * L),
        "YH": 4 / 3 * e**5 / (-2 * e + (1 + e**2) * L),
        "XM": 8 / 15 * e**5 / ((3 - e**2) * L - 6 * e),
        "YM": 4 / 5 * e**5 * (2 * e * (1 - 2 * e**2) - (1 - e**2) * L)
              / ((2 * e * (2 * e**2 - 3) + 3 * (1 - e**2) * L) * (-2 * e + (1 + e**2) * L)),
        "ZM": 16 / 5 * e**5 * (1 - e**2) / (3 * (1 - e**2) ** 2 * L - 2 * e * (3 - 5 * e**2)),
    }
    return {k: float(np.real(v)) for k, v in out.items()}


def stress_coefficients(r):
    """Coefficients (A, B, C, F) of the particle stress of a dilute suspension of torque-free spheroids,
    sigma_p = 2 eta_s phi [2 A <eeee>:E + 2 B (<ee>.E + E.<ee>) + C E + F D_r <ee>] + isotropic part.
    For a sphere (0, 0, 5/2, 0)."""
    f = resistance_functions(r)
    yf = f["YM"] - 0.6 * f["YH"] ** 2 / f["YC"]          # torque-free particle
    k = 2.5 * r**2                                       # (20/3) pi a^3 / (2 V), V = 4 pi a b^2 / 3
    A = 0.5 * k * (1.5 * (f["XM"] - f["ZM"]) - 2 * (yf - f["ZM"]))
    B = 0.5 * k * (yf - f["ZM"])
    C = k * f["ZM"]
    F = 9 * r**2 * f["YH"]                               # 3 beta zeta / (2 eta V) with zeta = 8 pi eta a^3 Y^C
    return A, B, C, F


def stresslet_free(e, E, r, a=1.0, eta=1.0):
    """Stresslet of one torque-free spheroid with its axis along e in a flow with rate of strain E."""
    f = resistance_functions(r)
    yf = f["YM"] - 0.6 * f["YH"] ** 2 / f["YC"]
    e = np.asarray(e, float) / np.linalg.norm(e)
    E = np.asarray(E, float)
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
        if lmax % 2 or lmax < 2:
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

    def steady(self, L, r):
        """Steady distribution on the quadrature points (normalised to 1 over the sphere)."""
        M = self.operator(L, r)
        c = np.zeros(len(self.l))
        c[0] = 1 / np.sqrt(4 * np.pi)
        c[1:] = np.linalg.solve(M[1:, 1:], -M[1:, 0] * c[0])
        return c @ self.Y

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


def shear_functions(Pe, r, solver=None):
    """Steady simple shear u1 = gamma_dot x2 with Pe = gamma_dot / D_r.  Returns the intrinsic viscosity
    [eta] = (eta - eta_s) / (eta_s phi), the intrinsic normal stress differences N1 / (eta_s phi D_r) and
    N2 / (eta_s phi D_r), and the Brownian part of the intrinsic viscosity."""
    solver = solver or OrientationSolver(24)
    L = np.zeros((3, 3)); L[0, 1] = Pe
    if Pe == 0:
        return low_pe_viscosity(r), 0.0, 0.0, stress_coefficients(r)[3] * shape_factor(r) / 15
    f = solver.steady(L, r)
    A2, A4 = moments(solver.e, solver.w, f)
    s, sb = particle_stress(0.5 * (L + L.T), A2, A4, r)
    return s[0, 1] / Pe, s[0, 0] - s[1, 1], s[1, 1] - s[2, 2], sb[0, 1] / Pe


def low_pe_viscosity(r):
    """Intrinsic viscosity at Pe -> 0: 4A/15 + 4B/3 + C + F beta / 15 (the last term is the Brownian stress)."""
    A, B, C, F = stress_coefficients(r)
    return 4 * A / 15 + 4 * B / 3 + C + F * shape_factor(r) / 15


def dynamic_viscosity(omega, r, D_r=1.0):
    """Complex intrinsic viscosity [eta*] = [eta'] - i [eta''] in small-amplitude oscillation: one relaxation time
    1 / (6 D_r).  Returns ([eta'], [eta''])."""
    A, B, C, F = stress_coefficients(r)
    lam = 1 / (6 * D_r)
    x = np.asarray(omega, float) * lam
    g = F * shape_factor(r) / 15
    return 4 * A / 15 + 4 * B / 3 + C + g / (1 + x**2), g * x / (1 + x**2)


def extension_distribution_moments(Pe, r, n=400):
    """Uniaxial extension along the 1-axis with rate eps_dot = Pe D_r (Pe < 0: compression).  The flow has no
    vorticity and the steady distribution is the Boltzmann form f ~ exp(3 beta Pe e1^2 / 4).  Returns
    (<e1^2>, <e1^4>) by Gauss-Legendre quadrature."""
    mu, w = np.polynomial.legendre.leggauss(n)
    g = 0.75 * shape_factor(r) * Pe * mu**2
    f = np.exp(g - g.max()) * w
    f /= f.sum()
    return float(np.sum(f * mu**2)), float(np.sum(f * mu**4))


def extension_viscosity(Pe, r):
    """Intrinsic viscosity in uniaxial extension, (eta_u - 3 eta_s) / (3 eta_s phi), at Pe = eps_dot / D_r."""
    A, B, C, F = stress_coefficients(r)
    m2, m4 = extension_distribution_moments(Pe, r)
    # axisymmetric moments about the 1-axis; E = Pe diag(1, -1/2, -1/2)
    # (<eeee>:E)_11 - (<eeee>:E)_22 with <e2^2 e..> by symmetry
    q11 = Pe * (m4 - 0.5 * (m2 - m4))                              # sum_k <e1 e1 ek ek> E_kk
    e22 = 0.5 * (m2 - m4)                                          # <e1^2 e2^2>
    e2222 = 3 / 8 * (1 - 2 * m2 + m4)                              # <e2^4>
    e2233 = 1 / 8 * (1 - 2 * m2 + m4)                              # <e2^2 e3^2>
    q22 = Pe * (e22 - 0.5 * (e2222 + e2233))
    a11, a22 = m2, 0.5 * (1 - m2)
    hyd = 2 * (2 * A * (q11 - q22) + 2 * B * (2 * a11 * Pe + a22 * Pe) + C * 1.5 * Pe)
    bro = 2 * F * (a11 - a22)
    if Pe == 0:
        return low_pe_viscosity(r)
    return (hyd + bro) / (3 * Pe)


def aligned_limits_extension(r):
    """Limits of the intrinsic viscosity in uniaxial extension for |Pe| -> infinity when beta > 0 (prolate): axis along
    the stretching direction (Pe -> +infinity), and axes spread evenly in the plane normal to the compression
    direction (Pe -> -infinity).  For beta < 0 the two limits are exchanged."""
    A, B, C, F = stress_coefficients(r)
    along = (2 * (2 * A * 1.0 + 2 * B * 2.0 + 1.5 * C)) / 3        # m2 = m4 = 1
    # m2 = m4 = 0: <e2^4> = 3/8, <e2^2 e3^2> = 1/8
    q22 = -0.5 * (3 / 8 + 1 / 8)
    plane = (2 * (2 * A * (0 - q22) + 2 * B * 0.5 + 1.5 * C)) / 3
    return (along, plane) if r >= 1 else (plane, along)


def rod_viscosity_low_pe(r):
    """Literature formula for long prolate spheroids at Pe -> 0:
    r^2/15 [3/(ln 2r - 1/2) + 1/(ln 2r - 3/2)] + 8/5."""
    return r**2 / 15 * (3 / (np.log(2 * r) - 0.5) + 1 / (np.log(2 * r) - 1.5)) + 1.6


def rod_extension_limits(r):
    """Literature formulas for long prolate spheroids in uniaxial extension at Pe -> +infinity and -infinity,
    r^2 / (3 (ln 2r - 3/2)) - 6 ln(2r) / r^2 and r^2 / (12 (ln 2r - 3/2)) + 5/2 - 6 ln(2r) / r^2."""
    lead = r**2 / (np.log(2 * r) - 1.5)
    tail = 6 * np.log(2 * r) / r**2
    return lead / 3 - tail, lead / 12 + 2.5 - tail
