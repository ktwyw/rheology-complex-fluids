import numpy as np
import pytest

from rheocomplex import jeffery as jf
from rheocomplex import reference as ref


def test_shape_factor_and_period():
    assert jf.shape_factor(1.0) == 0.0
    assert jf.shape_factor(3.0) == pytest.approx(0.8)
    assert jf.shape_factor(0.1) == pytest.approx(-jf.shape_factor(10.0))
    assert jf.period(3.0, 2.0) == pytest.approx(np.pi * (3 + 1 / 3))
    with pytest.raises(ValueError):
        jf.shape_factor(-1.0)


def test_planar_closed_solution_matches_ode():
    from scipy.integrate import solve_ivp
    r = 5.0
    t = np.linspace(0, 60, 400)
    sol = solve_ivp(lambda tt, p: jf.phidot_planar(p, r, 1.0), (0, 60), [0.0], t_eval=t, rtol=1e-12, atol=1e-13)
    assert np.max(np.abs(sol.y[0] - jf.phi_planar(t, r, 1.0))) < 1e-8


def test_orbit_constant_conserved():
    from scipy.integrate import solve_ivp
    r = 3.0
    L = np.zeros((3, 3))
    L[0, 1] = 1.0
    e0 = np.array([0.6, 0.36, 0.72])
    e0 /= np.linalg.norm(e0)
    sol = solve_ivp(lambda t, e: jf.jeffery_rate(e, L, r), (0, 40), e0, rtol=1e-12, atol=1e-13, dense_output=True)
    C = jf.orbit_constant(sol.sol(np.linspace(0, 40, 200)).T, r)
    assert C.max() - C.min() < 1e-8
    assert np.all(np.abs(np.linalg.norm(sol.sol(np.linspace(0, 40, 50)).T, axis=1) - 1) < 1e-8)


def test_time_fraction_limits():
    assert jf.time_fraction(1.0, 0.0, np.pi) == pytest.approx(1.0)
    assert jf.time_fraction(1.0, 0.0, np.pi / 2) == pytest.approx(0.5)
    r = 10.0
    near_flow = jf.time_fraction(r, np.radians(80), np.radians(100))
    near_grad = 2 * jf.time_fraction(1 / r, 0.0, np.radians(10))
    assert near_flow == pytest.approx(near_grad, rel=1e-9)
    assert near_flow == pytest.approx(0.6716, abs=1e-3)


def test_friction_sphere_and_limits():
    assert jf.rotational_friction(1.0, 1.0, 1.0) == pytest.approx(8 * np.pi)
    assert jf.rotational_friction(1.0 + 1e-6, 1.0, 1.0) == pytest.approx(8 * np.pi, rel=1e-5)
    a, b = 100.0, 1.0
    exact = jf.rotary_diffusion(a, b, 1e-3)
    assert jf.rotary_diffusion_rod(a, a / b, 1e-3) == pytest.approx(exact, rel=1e-4)
    b2 = 100.0
    assert jf.rotary_diffusion_disk(b2, 1e-3) == pytest.approx(jf.rotary_diffusion(1.0, b2, 1e-3), rel=1e-3)
    assert jf.rotary_diffusion_sphere(1e-6, 1e-3) == pytest.approx(jf.rotary_diffusion(1e-6, 1e-6, 1e-3), rel=1e-12)


def test_friction_against_stokes_solution():
    for r in (0.5, 2.0, 3.0):
        torque, _ = ref.mfs_spheroid_torque(r, 1.0, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        assert abs(torque[2]) == pytest.approx(jf.rotational_friction(r, 1.0, 1.0), rel=2e-4)


def test_jeffery_against_stokes_solution():
    L = np.zeros((3, 3))
    L[0, 1] = 1.0
    r = 2.0
    e = np.array([0.6, 0.64, 0.48])
    e /= np.linalg.norm(e)
    omega, _ = ref.mfs_spheroid_free(r, 1.0, e, L)
    assert np.max(np.abs(np.cross(np.asarray(omega), e) - jf.jeffery_rate(e, L, r))) < 1e-4


def test_planar_distribution_normalisation_and_limits():
    r = 5.0
    phi, f = jf.planar_distribution(5.0, r)
    assert np.sum(f) * (phi[1] - phi[0]) == pytest.approx(1.0, abs=1e-9)
    ps, fs = jf.planar_distribution_spectral(5.0, r, n=128)
    assert np.max(np.abs(np.interp(ps, phi, f) - fs)) / f.max() < 1e-4
    b = jf.shape_factor(r)
    p0, f0 = jf.planar_distribution(0.05, r)
    y0 = f0 * np.sin(p0) * np.cos(p0)
    m = np.sum(0.5 * (y0[1:] + y0[:-1]) * np.diff(p0))
    assert m == pytest.approx(b * 0.05 / 16, rel=1e-3)
    assert jf.low_pe_e1e2(r, 0.3) == pytest.approx(b * 0.3 / 30)
