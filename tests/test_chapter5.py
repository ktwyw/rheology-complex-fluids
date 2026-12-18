import numpy as np
import pytest

from rheocomplex import drops as dr
from rheocomplex import reference as ref

ESH = np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0.0]])


def test_limits_of_the_coefficients():
    assert dr.taylor_coefficient(0.0) == pytest.approx(1.0)
    assert dr.taylor_coefficient(1e9) == pytest.approx(2.5, rel=1e-8)
    assert dr.high_frequency_coefficient(1.0) == 0.0
    assert dr.taylor_deformation(0.1, 0.0) == pytest.approx(0.1)
    assert dr.relaxation_factor(0.0) == pytest.approx(1.2)
    with pytest.raises(ValueError):
        dr.taylor_coefficient(-1.0)


def test_fields_match_at_the_interface_and_rigid_limit():
    rng = np.random.default_rng(0)
    n = rng.normal(size=(50, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    for p in (0.0, 0.5, 7.0):
        uo, ui = dr.velocity_outside(n, ESH, p), dr.velocity_inside(n, ESH, p)
        assert np.abs(uo - ui).max() < 1e-13
        assert np.abs(np.sum(ui * n, axis=1)).max() < 1e-13
    assert np.abs(dr.velocity_outside(n, ESH, 1e12)).max() < 1e-10          # no slip on a rigid sphere


def test_steady_state_consistency():
    for p in (0.2, 1.0, 8.0):
        # static balance (5.10) equals c1 tau E
        assert dr.strain_coupling(p) * dr.relaxation_factor(p) == pytest.approx((19 * p + 16) / (8 * (p + 1)))
        # stress in a weak steady flow is Taylor's
        total = dr.high_frequency_coefficient(p) + 0.5 * dr.tension_coefficient(p) * dr.strain_coupling(p) * dr.relaxation_factor(p)
        assert total == pytest.approx(dr.taylor_coefficient(p))
        assert dr.normal_stress_jump_coefficient(p) == pytest.approx(4 * dr.strain_coupling(p) * dr.relaxation_factor(p))


def test_steady_shape_and_limits():
    S11, S12 = dr.steady_shape_shear(1e-3, 2.0)
    D, ang = dr.deformation_and_angle(np.array([[S11, S12, 0], [S12, -S11, 0], [0, 0, 0.0]]))
    assert D == pytest.approx(dr.taylor_deformation(1e-3, 2.0), rel=1e-4)
    assert np.degrees(ang) == pytest.approx(45.0, abs=0.2)
    S11, S12 = dr.steady_shape_shear(1e4, 2.0)
    D, ang = dr.deformation_and_angle(np.array([[S11, S12, 0], [S12, -S11, 0], [0, 0, 0.0]]))
    assert D == pytest.approx(dr.limiting_deformation(2.0), rel=1e-6)
    assert abs(np.degrees(ang)) < 0.1
    assert dr.cox_deformation(0.5, 500.0) == pytest.approx(D := 0.5 * dr.strain_coupling(500.0) * (x := 0.5 * dr.relaxation_factor(500.0)) / np.sqrt(1 + x * x), rel=5e-3)


def test_time_integration():
    p, lam = 5.0, 1.0
    L = np.zeros((3, 3))
    L[0, 1] = 1.0
    tau = lam * dr.relaxation_factor(p)
    t = np.linspace(0, 40 * tau, 4001)
    S = dr.evolve_shape(np.zeros((3, 3)), lambda tt: L, p, lam, t)
    S11, S12 = dr.steady_shape_shear(1.0, p)
    assert S[-1][0, 0] == pytest.approx(S11, abs=1e-9) and S[-1][0, 1] == pytest.approx(S12, abs=1e-9)
    tr = np.linspace(0, tau, 101)
    R = dr.evolve_shape(S[-1], lambda tt: np.zeros((3, 3)), p, lam, tr)
    assert R[-1][0, 0] / R[0][0, 0] == pytest.approx(np.exp(-1), rel=1e-7)


def test_psi1_and_dynamic_viscosity():
    p = 1.0
    S11, S12 = dr.steady_shape_shear(1e-3, p)
    s = dr.particle_stress(1e-3 * ESH, np.array([[S11, S12, 0], [S12, -S11, 0], [0, 0, 0.0]]), p)
    assert (s[0, 0] - s[1, 1]) / 1e-6 == pytest.approx(dr.psi1_coefficient(p), rel=1e-4)
    ep, epp = dr.dynamic_viscosity(np.array([0.0, 1e9]), p, 1.0)
    assert ep[0] == pytest.approx(dr.taylor_coefficient(p)) and ep[1] == pytest.approx(dr.high_frequency_coefficient(p), abs=1e-9)
    assert np.allclose(epp, 0.0, atol=1e-6)
    w = 1 / dr.relaxation_factor(p)
    assert dr.dynamic_viscosity(w, p, 1.0)[1] == pytest.approx(0.5 * (dr.taylor_coefficient(p) - dr.high_frequency_coefficient(p)))


def test_two_phase_solution_steady():
    for p in (0.3, 4.0):
        o = ref.mfs_drop(ESH, p, n_src=200, n_bdy=450)
        assert o["stresslet"][0, 1] / (4 * np.pi / 3) == pytest.approx(dr.taylor_coefficient(p), rel=1e-5)
        q = np.einsum("mi,ij,mj->m", o["n"], ESH, o["n"])
        J = np.linalg.lstsq(np.c_[np.ones_like(q), q], o["jump"], rcond=None)[0][1]
        assert J == pytest.approx(dr.normal_stress_jump_coefficient(p), rel=1e-5)


def test_two_phase_solution_relaxation():
    p = 2.0
    S = np.diag([1.0, -0.3, -0.7])
    o = ref.mfs_drop(np.zeros((3, 3)), p, jump=4 * S, steady=False, n_src=200, n_bdy=450)
    qs = np.einsum("mi,ij,mj->m", o["n"], S, o["n"])
    rate = -np.linalg.lstsq(qs[:, None], o["u_n"], rcond=None)[0][0]
    assert rate == pytest.approx(1 / dr.relaxation_factor(p), rel=1e-5)
    assert o["stresslet"][0, 0] / (4 * np.pi / 3) == pytest.approx(dr.tension_coefficient(p), rel=1e-5)
