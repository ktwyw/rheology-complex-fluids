"""Independent checks: Stokes flow about a rigid sphere and a rigid spheroid by the method of fundamental solutions
(Chapters 1, 3 and 4) and about a spherical drop (Chapter 5), the settling of a sphere with inertia, and the forces between plates and spheres by direct numerical solution (Chapter 6).
SciPy is used here and nowhere else in the package."""

import numpy as np

__all__ = [
    "chain_stiffness_numerical",
    "hamaker_spheres_quadrature",
    "lattice_shear_modulus",
    "mfs_drop",
    "mfs_sphere",
    "mfs_spheroid_free",
    "mfs_spheroid_rotation_stresslet",
    "mfs_spheroid_stresslet",
    "mfs_spheroid_torque",
    "mfs_velocity",
    "pb_plates_fd",
    "settling_ode",
    "sphere_points",
    "spheroid_points",
    "stokeslet",
]


def sphere_points(n):
    """n nearly uniform points on the unit sphere (Fibonacci spiral)."""
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]


def stokeslet(x, y, eta=1.0):
    """Oseen tensor G(x - y) of shape (len(x), len(y), 3, 3)."""
    d = x[:, None, :] - y[None, :, :]
    r = np.linalg.norm(d, axis=2)[..., None, None]
    return (np.eye(3) / r + d[..., :, None] * d[..., None, :] / r**3) / (8 * np.pi * eta)


def _cross(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def mfs_sphere(L, n_src=200, n_bdy=400, rs=0.5, a=1.0, eta=1.0):
    """Rigid sphere of radius a, free of torque, in the ambient flow u = L.x, by n_src Stokeslets at radius rs*a.

    The forces F_k and the angular velocity of the sphere are the least-squares solution of the no-slip condition at
    n_bdy surface points and of zero torque.  Returns (F, sources, omega, stresslet, largest residual)."""
    L = np.asarray(L, float)
    xb = a * sphere_points(n_bdy)
    ys = rs * a * sphere_points(n_src)
    A = stokeslet(xb, ys, eta).transpose(0, 2, 1, 3).reshape(3 * n_bdy, 3 * n_src)
    R = np.vstack([-_cross(x) for x in xb])
    T = np.hstack([_cross(y) for y in ys])
    M = np.block([[A, -R], [T, np.zeros((3, 3))]])
    rhs = np.concatenate([-(xb @ L.T).ravel(), np.zeros(3)])
    sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    F = sol[:3 * n_src].reshape(n_src, 3)
    omega = sol[3 * n_src:]
    D = F.T @ ys
    S = -0.5 * (D + D.T)
    S -= np.trace(S) / 3 * np.eye(3)
    return F, ys, omega, S, float(np.abs(M @ sol - rhs).max())


def mfs_velocity(x, F, ys, eta=1.0):
    """Disturbance velocity at the points x of the Stokeslets with forces F at ys."""
    return np.einsum("mnij,nj->mi", stokeslet(np.atleast_2d(x), ys, eta), F)


def settling_ode(a, delta_rho, rho_f, eta, t_end, g=9.81, n=2000):
    """Sphere released from rest in a liquid: m dv/dt = delta_rho V g - 6 pi eta a v - (1/2) rho_f V dv/dt
    (Stokes drag and added mass).  Returns t, v."""
    from scipy.integrate import solve_ivp

    V = 4 / 3 * np.pi * a**3
    rho_p = rho_f + delta_rho
    m_eff = (rho_p + 0.5 * rho_f) * V
    f = lambda t, v: [(delta_rho * V * g - 6 * np.pi * eta * a * v[0]) / m_eff]
    t = np.linspace(0, t_end, n)
    sol = solve_ivp(f, (0, t_end), [0.0], t_eval=t, rtol=1e-10, atol=1e-14)
    return sol.t, sol.y[0]


def spheroid_points(a, b, e, n, s_axis=1.0, s_eq=1.0):
    """n nearly uniform points on a spheroid of semi-axis a along the unit vector e and equatorial semi-axis b, with
    the semi-axes scaled by s_axis and s_eq (a scaled copy lies inside the body and carries the Stokeslets)."""
    z = np.asarray(e, float) / np.linalg.norm(e)
    t = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(t, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    p = sphere_points(n)
    return (s_eq * b * np.outer(p[:, 0], x) + s_eq * b * np.outer(p[:, 1], y) + s_axis * a * np.outer(p[:, 2], z))


def _spheroid_system(a, b, e, n_src, n_bdy, scales):
    if scales is None:
        scales = (0.95, 0.3) if a > b else (0.3, 0.9) if a < b else (0.5, 0.5)
    xb = spheroid_points(a, b, e, n_bdy)
    ys = spheroid_points(a, b, e, n_src, *scales)
    A = stokeslet(xb, ys).transpose(0, 2, 1, 3).reshape(3 * n_bdy, 3 * n_src)
    return xb, ys, A


def mfs_spheroid_free(a, b, e, L, n_src=600, n_bdy=1200, scales=None):
    """Angular velocity of a rigid spheroid free of torque in the ambient flow u = L.x (viscosity 1), by Stokeslets on a
    scaled copy of the body.  Returns (omega, largest residual of the no-slip condition)."""
    L = np.asarray(L, float)
    xb, ys, A = _spheroid_system(a, b, e, n_src, n_bdy, scales)
    R = np.vstack([-_cross(x) for x in xb])
    T = np.hstack([_cross(y) for y in ys])
    M = np.block([[A, -R], [T, np.zeros((3, 3))]])
    rhs = np.concatenate([-(xb @ L.T).ravel(), np.zeros(3)])
    sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return sol[3 * n_src:], float(np.abs(M @ sol - rhs).max())


def mfs_spheroid_torque(a, b, e, omega, n_src=600, n_bdy=1200, scales=None):
    """Torque on a rigid spheroid that rotates with the angular velocity omega in a liquid at rest (viscosity 1).
    Returns (torque, largest residual of the no-slip condition)."""
    xb, ys, A = _spheroid_system(a, b, e, n_src, n_bdy, scales)
    rhs = np.cross(np.asarray(omega, float), xb).ravel()
    sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    F = sol.reshape(-1, 3)
    return -np.cross(ys, F).sum(axis=0), float(np.abs(A @ sol - rhs).max())


def _stresslet(F, ys):
    D = F.T @ ys
    S = -0.5 * (D + D.T)
    return S - np.trace(S) / 3 * np.eye(3)


def mfs_spheroid_stresslet(a, b, e, L, n_src=600, n_bdy=1200, scales=None):
    """Stresslet of a rigid spheroid free of torque in the ambient flow u = L.x (viscosity 1).
    Returns (stresslet, omega, largest residual of the no-slip condition)."""
    L = np.asarray(L, float)
    xb, ys, A = _spheroid_system(a, b, e, n_src, n_bdy, scales)
    R = np.vstack([-_cross(x) for x in xb])
    T = np.hstack([_cross(y) for y in ys])
    M = np.block([[A, -R], [T, np.zeros((3, 3))]])
    rhs = np.concatenate([-(xb @ L.T).ravel(), np.zeros(3)])
    sol = np.linalg.lstsq(M, rhs, rcond=None)[0]
    return _stresslet(sol[:3 * n_src].reshape(n_src, 3), ys), sol[3 * n_src:], float(np.abs(M @ sol - rhs).max())


def mfs_spheroid_rotation_stresslet(a, b, e, omega, n_src=600, n_bdy=1200, scales=None):
    """Stresslet of a rigid spheroid that rotates with the angular velocity omega in a liquid at rest (viscosity 1).
    Returns (stresslet, largest residual of the no-slip condition)."""
    xb, ys, A = _spheroid_system(a, b, e, n_src, n_bdy, scales)
    rhs = np.cross(np.asarray(omega, float), xb).ravel()
    sol = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return _stresslet(sol.reshape(-1, 3), ys), float(np.abs(A @ sol - rhs).max())


def _stokeslet_traction(x, y, n):
    """Traction on the surface element with normal n at x due to unit Stokeslets at y: shape (len(x), len(y), 3, 3),
    t_i = -(3 / 4 pi) r_i r_k (r.n) / r^5 F_k (independent of the viscosity)."""
    d = x[:, None, :] - y[None, :, :]
    r = np.linalg.norm(d, axis=2)
    dn = np.einsum("mnj,mj->mn", d, n)
    return -3 / (4 * np.pi) * d[..., :, None] * d[..., None, :] * (dn / r**5)[..., None, None]


def mfs_drop(E, p, jump=None, steady=True, n_src=300, n_bdy=700, rs_in=0.5, rs_out=2.0):
    """Stokes flow in and around a spherical drop of radius 1 and viscosity p in a liquid of viscosity 1 with the
    ambient flow u = E.x, by Stokeslets inside the drop (outer flow) and outside it (inner flow).

    Conditions at the surface points: continuous velocity and continuous tangential traction, and
    steady=True : no normal velocity (the tension holds the shape); the jump of the normal traction is returned;
    steady=False: the jump of the normal traction (outside minus inside) equals n.jump.n for the given symmetric
                  tensor jump (zero if None); the normal velocity is returned.
    Returns a dictionary with the stresslet of the drop, the surface normals n, and u_n or the normal-traction jump."""
    E = np.asarray(E, float)
    if p <= 0:
        raise ValueError("the viscosity ratio must be positive in this solver")
    n = sphere_points(n_bdy)
    yo, yi = rs_in * sphere_points(n_src), rs_out * sphere_points(n_src)
    Go = stokeslet(n, yo, 1.0)
    Gi = stokeslet(n, yi, p)
    To = _stokeslet_traction(n, yo, n)
    Ti = _stokeslet_traction(n, yi, n)
    P = np.eye(3)[None] - n[:, :, None] * n[:, None, :]                       # tangential projector
    flat = lambda M: M.transpose(0, 2, 1, 3).reshape(3 * n_bdy, 3 * n_src)
    nrow = lambda M: np.einsum("mi,mnij->mnj", n, M).reshape(n_bdy, 3 * n_src)
    tanT = lambda M: flat(np.einsum("mik,mnkj->mnij", P, M))
    t_amb = 2 * n @ E.T                                                       # ambient traction 2 E.n (viscosity 1)
    rows = [np.hstack([flat(Go), -flat(Gi)]), np.hstack([tanT(To), -tanT(Ti)])]
    rhs = [-(n @ E.T).ravel(), -np.einsum("mik,mk->mi", P, t_amb).ravel()]
    if steady:
        rows.append(np.hstack([np.zeros((n_bdy, 3 * n_src)), nrow(Gi)]))
        rhs.append(np.zeros(n_bdy))
    else:
        J = np.zeros((3, 3)) if jump is None else np.asarray(jump, float)
        rows.append(np.hstack([nrow(To), -nrow(Ti)]))
        rhs.append(np.einsum("mi,ij,mj->m", n, J, n) - np.einsum("mi,mi->m", n, t_amb))
    M = np.vstack(rows)
    b = np.concatenate(rhs)
    sol = np.linalg.lstsq(M, b, rcond=None)[0]
    Fo, Fi = sol[:3 * n_src], sol[3 * n_src:]
    out = {"stresslet": _stresslet(Fo.reshape(n_src, 3), yo), "n": n, "residual": float(np.abs(M @ sol - b).max())}
    if steady:
        out["jump"] = np.einsum("mi,mi->m", n, t_amb) + nrow(To) @ Fo - nrow(Ti) @ Fi
    else:
        out["u_n"] = np.einsum("mi,mi->m", n, n @ E.T) + nrow(Go) @ Fo
    return out


def pb_plates_fd(y0, kh, n=2000, tol=1e-12):
    """Poisson-Boltzmann equation y'' = sinh y between two plates at the reduced potential y0 a distance kh apart
    (lengths in 1/kappa), by second-order finite differences on the half gap and Newton's method (banded solver).
    Returns (x, y) on the half gap, x = 0 being the mid-plane."""
    from scipy.linalg import solve_banded
    x = np.linspace(0, 0.5 * kh, n + 1)
    h = x[1]
    y = y0 * (np.exp(x - 0.5 * kh) + np.exp(-x - 0.5 * kh)) / (1.0 + np.exp(-kh))  # linear solution, overflow-free
    for _ in range(80):
        F = np.empty(n)
        F[0] = 2 * (y[1] - y[0]) / h**2 - np.sinh(y[0])            # symmetry at the mid-plane
        F[1:] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2 - np.sinh(y[1:-1])
        ab = np.zeros((3, n))
        ab[1] = -2 / h**2 - np.cosh(y[:-1])
        ab[0, 1:] = 1 / h**2
        ab[0, 1] = 2 / h**2
        ab[2, :-1] = 1 / h**2
        dy = solve_banded((1, 1), ab, -F)
        y[:-1] += dy
        if np.abs(dy).max() < tol:
            break
    return x, y


def hamaker_spheres_quadrature(H, a, A, n=120):
    """Dispersion energy of two equal spheres by direct integration of the pair energy -C/r^6 over both volumes
    (A = pi^2 C rho^2): the integral over the first sphere is done analytically for a point outside it,
    -(4 pi C rho a^3 / 3) / (d^2 - a^2)^3, and the integral over the second sphere by Gauss-Legendre quadrature."""
    r, wr = np.polynomial.legendre.leggauss(n)
    r, wr = 0.5 * a * (r + 1), 0.5 * a * wr
    mu, wm = np.polynomial.legendre.leggauss(n)
    R = 2 * a + H
    d2 = R**2 + r[:, None] ** 2 + 2 * R * r[:, None] * mu[None, :]
    f = 1 / (d2 - a**2) ** 3
    integral = 2 * np.pi * np.sum(wr[:, None] * wm[None, :] * r[:, None] ** 2 * f)
    return -A / np.pi**2 * (4 * np.pi * a**3 / 3) * integral


def lattice_shear_modulus(V, R, n_orient=400, strain=1e-4, seed=0):
    """Shear modulus of a face-centred cubic lattice with nearest-neighbour distance R and a pair energy V(r)
    between nearest neighbours only, from the energy of a small affine simple shear computed numerically and
    averaged over n_orient random orientations of the lattice (Chapter 9).  Returns the modulus in units of
    energy per volume."""
    b = np.array([[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]], float)
    bonds = np.vstack([b, -b]) * R / np.sqrt(2)                  # the 12 nearest neighbours
    n = np.sqrt(2) / R**3                                        # number density of the lattice
    rng = np.random.default_rng(seed)
    G = []
    for _ in range(n_orient):
        Q, Rq = np.linalg.qr(rng.normal(size=(3, 3)))
        diag_sign = np.sign(np.diag(Rq))
        diag_sign[diag_sign == 0] = 1.0
        Q *= diag_sign
        v = bonds @ Q.T

        def energy(g, v_curr=v):
            w = v_curr.copy()
            w[:, 0] += g * v_curr[:, 1]
            return 0.5 * n * np.sum(V(np.linalg.norm(w, axis=1)))        # energy per volume (each bond counted twice)

        G.append((energy(strain) - 2 * energy(0.0) + energy(-strain)) / strain**2)
    return float(np.mean(G))


def chain_stiffness_numerical(points, direction, kappa=1.0, k_stretch=1e6):
    """Spring constant of a planar chain of bonds with angular springs (constant kappa) and stiff stretching
    springs (k_stretch), clamped at its first bond, by solving the linear equations of equilibrium with a
    Hessian formed by finite differences of the energy.  Used to check `flocs.chain_stiffness`."""
    p0 = np.asarray(points, float)
    n = len(p0)
    b0 = np.linalg.norm(np.diff(p0, axis=0), axis=1)
    full = np.vstack([p0[0] - (p0[1] - p0[0]), p0])            # a ghost point fixes the direction of the first bond

    def angles(q):
        v = np.diff(q, axis=0)
        return np.arctan2(v[:-1, 0] * v[1:, 1] - v[:-1, 1] * v[1:, 0], np.sum(v[:-1] * v[1:], axis=1))

    a0 = angles(full)

    def grad(u):
        q = full.copy()
        q[2:] += u.reshape(-1, 2)
        g = np.zeros_like(q)
        v = np.diff(q, axis=0)
        l = np.linalg.norm(v, axis=1)
        f = k_stretch * (l[1:] - b0)[:, None] * v[1:] / l[1:, None]
        g[2:] += f
        g[1:-1] -= f
        da = (angles(q) - a0 + np.pi) % (2 * np.pi) - np.pi
        for j in range(len(da)):                               # joint j sits at point j+1
            v1, v2 = v[j], v[j + 1]
            t1 = np.array([v1[1], -v1[0]]) / (v1 @ v1)
            t2 = np.array([v2[1], -v2[0]]) / (v2 @ v2)
            g[j] += kappa * da[j] * (-t1)
            g[j + 1] += kappa * da[j] * (t1 + t2)
            g[j + 2] += kappa * da[j] * (-t2)
        return g[2:].ravel()

    m = 2 * (n - 1)
    H = np.zeros((m, m))
    h = 1e-8
    for i in range(m):
        e = np.zeros(m)
        e[i] = h
        H[:, i] = (grad(e) - grad(-e)) / (2 * h)
    H = 0.5 * (H + H.T)
    d = np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    F = np.zeros(m)
    F[-2:] = d
    u = np.linalg.solve(H, F)
    return 1.0 / float(u[-2:] @ d)
