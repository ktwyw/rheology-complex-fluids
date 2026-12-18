import numpy as np
import pytest

from rheocomplex import blends as bl


def test_averages_of_model_distributions():
    M, w = bl.lognormal_fractions(150.0, 3.0, n=300, width=6.0)
    Mn, Mw, Mz, Mz1 = bl.averages(M, w)
    assert Mw == pytest.approx(150.0, rel=1e-3)
    assert [Mw / Mn, Mz / Mw, Mz1 / Mz] == pytest.approx([3.0, 3.0, 3.0], rel=5e-3)
    M, w = bl.most_probable_fractions(80.0, n=400)
    Mn, Mw, Mz, Mz1 = bl.averages(M, w)
    assert [Mn, Mw / Mn, Mz / Mw, Mz1 / Mz] == pytest.approx([80.0, 2.0, 1.5, 4 / 3], rel=5e-3)
    M, w = bl.lognormal_fractions(100.0, 1.0)
    assert len(M) == 1 and bl.averages(M, w) == pytest.approx((100.0,) * 4)
    assert bl.averages(*bl.binary(10.0, 30.0, 0.5))[1] == pytest.approx(20.0)


def test_rouse_mixture_sum_rules():
    for w2 in (0.0, 0.05, 0.5):
        M, w = bl.binary(10.0, 40.0, w2)
        g, t = bl.rouse_blend_spectrum(M, w, modes=4000)
        assert bl.spectrum_viscosity(g, t) == pytest.approx(np.pi**2 / 6 * bl.averages(M, w)[1], rel=1e-3)
        assert bl.spectrum_compliance(g, t) == pytest.approx(bl.rouse_blend_compliance(M, w), rel=1e-3)
    assert bl.rouse_blend_compliance([25.0], [1.0]) == pytest.approx(10.0)       # (2/5) M for one species


def test_double_reptation_spectrum():
    g, t = bl.double_reptation_spectrum([1.0], [3.0])
    assert g.sum() == pytest.approx(1.0) and t[0] == pytest.approx(3.0)
    w, tau = np.array([0.7, 0.3]), np.array([1.0, 50.0])
    g, t = bl.double_reptation_spectrum(w, tau)
    assert g.sum() == pytest.approx(1.0)
    assert sorted(g) == pytest.approx(sorted([0.49, 0.21, 0.21, 0.09]))
    assert bl.spectrum_viscosity(g, t) == pytest.approx(0.49 * 1 + 0.09 * 50 + 0.42 * 2 * 50 / 51)
    tt = np.array([0.3, 2.0, 40.0])
    direct = (w[0] * np.exp(-tt / 2) + w[1] * np.exp(-tt / 100)) ** 2
    assert (g[None, :] * np.exp(-tt[:, None] / t[None, :])).sum(axis=1) == pytest.approx(direct)
    gl, tl = bl.linear_spectrum(w, tau)
    assert bl.spectrum_viscosity(gl, tl) == pytest.approx(0.7 + 15.0)
    assert bl.spectrum_compliance([1.0], [2.0]) == pytest.approx(1.0)


def test_mixing_rules_against_molar_mass_averages():
    tau = lambda M: (M / 200.0) ** 3.4
    M, w = bl.lognormal_fractions(200.0, 2.0, n=80)
    eta_lin = bl.spectrum_viscosity(*bl.linear_spectrum(w, tau(M)))
    eta_dr = bl.spectrum_viscosity(*bl.double_reptation_spectrum(w, tau(M)))
    assert eta_lin == pytest.approx(2.0 ** (3.4 * 2.4 / 2), rel=0.06)            # <M^3.4>/M_w^3.4 of a log-normal
    assert 0.9 < eta_dr < 1.3 and eta_lin > 10 * eta_dr
    J = [bl.spectrum_compliance(*bl.double_reptation_spectrum(*(lambda Mw: (Mw[1], tau(Mw[0])))(bl.lognormal_fractions(200.0, d, n=80)))) for d in (1.2, 2.0)]
    assert J[1] > 10 * J[0] > 10


def test_moduli_and_cox_merz():
    g, t = np.array([1.0]), np.array([2.0])
    gp, gpp = bl.spectrum_moduli(np.array([0.5]), g, t)
    assert gp[0] == pytest.approx(0.5) and gpp[0] == pytest.approx(0.5)
    assert bl.complex_viscosity(1e-6, g, t)[0] == pytest.approx(2.0, rel=1e-9)
    assert bl.complex_viscosity(0.5, g, t)[0] == pytest.approx(2.0 / np.sqrt(2))
    g, t = bl.double_reptation_spectrum(*(lambda Mw: (Mw[1], (Mw[0] / 200.0) ** 3.4))(bl.most_probable_fractions(100.0)))
    x = np.geomspace(1e-3, 1e3, 200)
    y = bl.complex_viscosity(x, g, t)
    assert np.all(np.diff(y) < 0) and y[0] == pytest.approx(bl.spectrum_viscosity(g, t), rel=1e-3)


def test_series_kernel_limits():
    t = np.geomspace(1e-7, 400, 6000)
    eta, J = bl.integrate_relaxation(t, bl.relaxation_series_kernel(t, [1.0], [1.0], "double"))
    assert eta == pytest.approx(np.pi**2 / 12, rel=1e-3) and J == pytest.approx(1.2, rel=2e-3)
    a = bl.relaxation_series_kernel(t, [0.5, 0.5], [1.0, 1.0], "linear")
    b = bl.relaxation_series_kernel(t, [0.5, 0.5], [1.0, 1.0], "double")
    assert a == pytest.approx(b, abs=1e-12)                              # identical components: the rules agree
    with pytest.raises(ValueError):
        bl.relaxation_series_kernel(t, [1.0], [1.0], "other")


def test_star_size():
    assert bl.star_contraction(2) == pytest.approx(1.0)                   # two arms are a linear chain
    assert bl.star_contraction(3) == pytest.approx(7 / 9) and bl.star_contraction(4) == pytest.approx(5 / 8)
    rng = np.random.default_rng(0)
    n_arm = 60
    for f in (2, 4):
        lin = (f * n_arm) * (f * n_arm + 2) / (6 * (f * n_arm + 1))
        assert bl.star_rg2(f, n_arm, 20000, rng) / lin == pytest.approx(bl.star_contraction(f), rel=0.03)


def test_arm_retraction():
    assert bl.arm_potential(1.0, 8.0) == pytest.approx(15.0)
    assert bl.arm_potential(1.0, 8.0, dilution=True) == pytest.approx(5.0)
    # free diffusion (no potential): first passage to s with a reflecting wall takes s^2/2
    assert bl.first_passage_time(0.6, 0.0)[0] == pytest.approx(0.18, rel=1e-5)
    Za = 12.0
    asym = np.sqrt(np.pi / (4 * 1.875 * Za)) * np.exp(1.875 * Za) / (2 * 1.875 * Za)
    assert bl.first_passage_time(1.0, Za)[0] == pytest.approx(asym, rel=0.04)
    rng = np.random.default_rng(1)
    m, e = bl.first_passage_simulation(0.5, 2.0, 3000, 1e-4, rng)
    assert e > 0 and m == pytest.approx(bl.first_passage_time(0.5, 2.0)[0], rel=0.08)
    eta, J, tmax = bl.star_viscosity(6.0, True)
    assert 0 < eta < tmax and J > 1.2
    assert bl.star_relaxation(0.0, 6.0, True)[0] == pytest.approx(1.0)
    assert np.sum(bl.arm_weight((np.arange(1000) + 0.5) / 1000, True)) / 1000 == pytest.approx(1.0)
    t = np.geomspace(1e-9, 1e4, 20001)
    G = bl.star_relaxation(t, 4.0, True)
    assert np.sum(0.5 * (G[1:] + G[:-1]) * np.diff(t)) == pytest.approx(bl.star_viscosity(4.0, True)[0], rel=1e-3)
