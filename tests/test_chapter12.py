import numpy as np
import pytest

from rheocomplex import chains as ch


def test_steady_states_satisfy_the_moment_equation():
    for wi in (0.3, 2.0, 7.0):
        c = ch.steady_shear_conformation(wi)
        assert np.allclose(ch.conformation_rate(c, ch.shear(wi), 1.0), 0.0, atol=1e-12)
    for wi in (-0.5, 0.2, 0.45):
        c = ch.steady_extension_conformation(wi)
        assert np.allclose(ch.conformation_rate(c, ch.extension(wi), 1.0), 0.0, atol=1e-12)
        assert (c[0, 0] - c[1, 1]) / wi == pytest.approx(ch.extension_viscosity(wi))
    with pytest.raises(ValueError):
        ch.steady_extension_conformation(0.5)
    with pytest.raises(ValueError):
        ch.extension_viscosity(0.6)


def test_startup_solutions():
    t = np.linspace(0, 5, 201)
    c = ch.evolve_conformation(t, lambda s: ch.shear(1.5), 0.8)
    s12, n1 = ch.shear_startup(t, 1.5 * 0.8, 0.8)
    assert c[:, 0, 1] == pytest.approx(s12, abs=1e-6)
    assert c[:, 0, 0] - c[:, 1, 1] == pytest.approx(n1, abs=1e-6)
    for wi in (0.3, 0.5, 0.9):
        ce = ch.evolve_conformation(t, lambda s, w=wi: ch.extension(w), 1.0)
        c11, c22 = ch.extension_startup(t, wi)
        assert ce[:, 0, 0] == pytest.approx(c11, rel=1e-7)
        assert ce[:, 1, 1] == pytest.approx(c22, rel=1e-7)
    assert ch.extension_startup(3.0, 0.5)[0] == pytest.approx(4.0)
    assert np.allclose(ch.polymer_stress(np.eye(3)), 0.0)


def test_brownian_dumbbells_in_shear():
    rng = np.random.default_rng(0)
    _, c, q = ch.brownian_dumbbells(200000, ch.shear(1.0), 1.0, 0.01, 800, rng, record=800)
    assert q.shape == (200000, 3)
    assert c[0] == pytest.approx(np.eye(3), abs=0.02)                 # starts at equilibrium
    assert c[-1][0, 1] == pytest.approx(1.0, abs=0.03)
    assert c[-1][0, 0] - c[-1][1, 1] == pytest.approx(2.0, abs=0.06)
    assert c[-1][1, 1] - c[-1][2, 2] == pytest.approx(0.0, abs=0.02)


def test_rouse_eigenvalues_and_sum_rules():
    for N in (2, 7, 40):
        num = np.linalg.eigvalsh(ch.rouse_matrix(N))
        assert num[0] == pytest.approx(0.0, abs=1e-12)
        assert num[1:] == pytest.approx(ch.rouse_eigenvalues(N), abs=1e-12)
        assert ch.relaxation_times(ch.rouse_eigenvalues(N), 1.0).sum() == pytest.approx((N**2 - 1) / 3)
    assert ch.relaxation_times(ch.rouse_eigenvalues(2), 3.0)[0] == pytest.approx(3.0)     # the dumbbell
    lam = ch.relaxation_times(ch.rouse_eigenvalues(2000))
    assert lam.sum() / lam[0] == pytest.approx(np.pi**2 / 6, rel=1e-3)
    assert ch.steady_compliance_factor(lam) == pytest.approx(0.4, rel=1e-3)
    assert ch.steady_compliance_factor([2.0]) == 1.0


def test_zimm_chain():
    assert ch.zimm_eigenvalues(30, 0.0) == pytest.approx(ch.rouse_eigenvalues(30), abs=1e-12)
    a = ch.zimm_eigenvalues(800, 0.25)
    assert np.all(a > 0)
    zre = np.array([4.04, 12.79, 24.2, 37.9])
    assert a[1:4] / a[0] == pytest.approx(zre[1:] / zre[0], rel=5e-3)
    assert ch.flory_constant(800, 0.25) == pytest.approx(ch.PHI_ZIMM, rel=0.01)
    Ns = np.array([200, 400, 800])
    sums = [ch.relaxation_times(ch.zimm_eigenvalues(n, 0.25)).sum() for n in Ns]
    assert np.polyfit(np.log(Ns), np.log(sums), 1)[0] == pytest.approx(1.5, abs=0.03)
    with pytest.raises(ValueError):
        ch.zimm_eigenvalues(10, 0.6)


def test_moduli_limits():
    lam = ch.relaxation_times(ch.rouse_eigenvalues(400))
    gp, gpp = ch.dynamic_moduli(np.array([1e-9, 1e9]), lam)
    assert gpp[0] / 1e-9 == pytest.approx(lam.sum(), rel=1e-6)
    assert gp[0] / 1e-18 == pytest.approx(np.sum(lam**2), rel=1e-6)
    assert gp[1] == pytest.approx(len(lam), rel=1e-6)                   # every mode contributes n k T
    w = 300 / lam[0]
    gp, gpp = ch.dynamic_moduli(w, lam)
    assert gp[0] == pytest.approx(np.pi / (2 * np.sqrt(2)) * np.sqrt(300), rel=0.03)
    assert gpp[0] == pytest.approx(gp[0], rel=0.03)
    assert ch.relaxation_modulus(0.0, lam)[0] == pytest.approx(len(lam))
    t = np.linspace(0, 40 * lam[0], 400001)
    g = ch.relaxation_modulus(t, lam[:5])
    assert np.sum(0.5 * (g[1:] + g[:-1]) * np.diff(t)) == pytest.approx(lam[:5].sum(), rel=1e-4)


def test_intrinsic_viscosity_round_trip():
    M, eta_s = 1e3, 1e-3                                   # kg/mol, Pa s
    lam1 = ch.longest_time_from_intrinsic_viscosity(0.077, M, eta_s)
    lam = lam1 * ch.relaxation_times(ch.rouse_eigenvalues(3000)) / ch.relaxation_times(ch.rouse_eigenvalues(3000))[0]
    assert ch.intrinsic_viscosity(lam, M, eta_s) == pytest.approx(0.077, rel=1e-3)
    H = ch.spring_constant(1e-15)
    assert H == pytest.approx(3 * ch.K_BOLTZMANN * 298.15 / 1e-15)
    assert ch.dumbbell_time(2e-9, H) == pytest.approx(2e-9 * 1e-15 / (12 * ch.K_BOLTZMANN * 298.15))


def test_end_vector_correlation_and_chain_dynamics():
    N = 6
    assert ch.end_vector_correlation(0.0, N)[0] == pytest.approx(3 * (N - 1))
    t = np.array([200.0, 220.0])
    c = ch.end_vector_correlation(t, N)
    a1 = ch.rouse_eigenvalues(N)[0]
    assert np.log(c[0] / c[1]) / 20 == pytest.approx(a1 / 4, rel=1e-6)   # slowest mode, time 4 lam / a_1
    rng = np.random.default_rng(1)
    ts, ends = ch.brownian_chain(N, 20000, 1.0, 0.02, 500, rng, record=250)
    corr = np.mean(np.sum(ends[0][None] * ends, axis=2), axis=1)
    assert corr == pytest.approx(ch.end_vector_correlation(ts, N), rel=0.04)
