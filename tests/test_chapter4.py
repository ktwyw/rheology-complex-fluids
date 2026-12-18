import numpy as np
import pytest

from rheocomplex import jeffery as jf
from rheocomplex import reference as ref
from rheocomplex import spheroid_stress as ss

SOLVER = ss.OrientationSolver(16)
LSH = np.zeros((3, 3))
LSH[0, 1] = 1.0


def test_sphere_limit_and_continuity():
    assert ss.stress_coefficients(1.0) == pytest.approx((0.0, 0.0, 2.5, 0.0), abs=1e-12)
    assert ss.low_pe_viscosity(1.0) == pytest.approx(2.5)
    for r in (0.994, 1.006):
        assert ss.low_pe_viscosity(r) == pytest.approx(2.5, abs=1e-3)
    with pytest.raises(ValueError):
        ss.resistance_functions(0.0)


def test_resistance_functions_match_chapter3():
    for r in (0.05, 0.5, 3.0, 40.0):
        f = ss.resistance_functions(r)
        assert 8 * np.pi * r**3 * f["YC"] == pytest.approx(jf.rotational_friction(r, 1.0, 1.0), rel=1e-10)
        assert f["YH"] / f["YC"] == pytest.approx(jf.shape_factor(r), rel=1e-10)


def test_slender_coefficients():
    r = 1000.0
    A, B, C, F = ss.stress_coefficients(r)
    assert A == pytest.approx(r**2 / (4 * (np.log(2 * r) - 1.5)), rel=2e-3)
    assert abs(B) < 1.0
    assert F == pytest.approx(3 * r**2 / (np.log(2 * r) - 0.5), rel=2e-3)
    assert C == pytest.approx(2.0, abs=1e-4)


def test_stresslet_against_stokes_solution():
    e = np.array([0.6, 0.64, 0.48])
    e /= np.linalg.norm(e)
    S, _, _ = ref.mfs_spheroid_stresslet(2.0, 1.0, e, LSH)
    S0 = ss.stresslet_free(e, 0.5 * (LSH + LSH.T), 2.0, a=2.0)
    assert np.abs(S - S0).max() / np.abs(S0).max() < 1e-4


def test_harmonics_orthonormal_and_low_pe():
    assert np.abs((SOLVER.Y * SOLVER.w) @ SOLVER.Y.T - np.eye(len(SOLVER.l))).max() < 1e-11
    for r in (0.2, 5.0):
        f = SOLVER.steady(0.02 * LSH, r)
        A2, _ = ss.moments(SOLVER.e, SOLVER.w, f)
        assert A2[0, 1] == pytest.approx(jf.low_pe_e1e2(r, 0.02), rel=1e-3)
        assert ss.shear_functions(0.02, r, SOLVER)[0] == pytest.approx(ss.low_pe_viscosity(r), rel=1e-4)


def test_extension_against_boltzmann():
    for Pe in (-5.0, 3.0):
        Lx = np.diag([Pe, -Pe / 2, -Pe / 2])
        A2, A4 = ss.moments(SOLVER.e, SOLVER.w, SOLVER.steady(Lx, 5.0))
        m2, m4 = ss.extension_distribution_moments(Pe, 5.0)
        assert A2[0, 0] == pytest.approx(m2, abs=1e-8)
        assert A4[0, 0, 0, 0] == pytest.approx(m4, abs=1e-8)
        s, _ = ss.particle_stress(Lx, A2, A4, 5.0)
        assert (s[0, 0] - s[1, 1]) / (3 * Pe) == pytest.approx(ss.extension_viscosity(Pe, 5.0), rel=1e-7)
    lim = ss.aligned_limits_extension(5.0)
    assert ss.extension_viscosity(1e5, 5.0) == pytest.approx(lim[0], rel=1e-3)
    assert ss.extension_viscosity(-1e5, 5.0) == pytest.approx(lim[1], rel=1e-3)


def test_shear_thinning_and_normal_stresses():
    e1, n1, n2, b1 = ss.shear_functions(1.0, 10.0, SOLVER)
    e2, m1, m2, b2 = ss.shear_functions(10.0, 10.0, SOLVER)
    assert e2 < e1 < ss.low_pe_viscosity(10.0)
    assert n1 > 0 and n2 < 0 and m2 < 0 and m1 > n1
    assert e2 == pytest.approx(8.95036, rel=1e-5)
    assert b2 < b1


def test_relaxation_and_dynamic_viscosity():
    f = SOLVER.steady(5.0 * LSH, 5.0)
    f1, f2 = SOLVER.evolve(f, np.zeros((3, 3)), 5.0, [0.0, 0.1])
    a0 = ss.moments(SOLVER.e, SOLVER.w, f1)[0][0, 1]
    a1 = ss.moments(SOLVER.e, SOLVER.w, f2)[0][0, 1]
    assert -np.log(a1 / a0) / 0.1 == pytest.approx(6.0, rel=1e-8)
    ep, epp = ss.dynamic_viscosity(np.array([0.0, 6.0]), 10.0)
    assert ep[0] == pytest.approx(ss.low_pe_viscosity(10.0))
    _, _, _, F = ss.stress_coefficients(10.0)
    assert epp[1] == pytest.approx(F * jf.shape_factor(10.0) / 30)
