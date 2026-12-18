import numpy as np
import pytest

from rheocomplex import blends as bl
from rheocomplex import reptation as rp
from rheocomplex import sample as sm
from rheocomplex import temperature as tp


def test_chain_time_reproduces_the_monodisperse_viscosity():
    Z = 200.0 / 17.0
    eta = rp.zero_shear_viscosity(2.15e5, rp.disengagement_time(Z, 3e-4)) * rp.fluctuation_factor(Z) ** 1.5
    g, t = sm.melt_spectrum([200.0], [1.0], strand_modes=0)
    assert sm.zero_shear_viscosity(g, t) == pytest.approx(eta, rel=1e-12)
    assert eta == pytest.approx(4.84e4, rel=0.01)
    # Rouse value for short chains, continuous and increasing through the crossover
    assert sm.chain_time(17.0)[0] == pytest.approx(np.pi**2 / 12 * 3e-4)
    M = np.geomspace(10.0, 3000.0, 200)
    assert np.all(np.diff(sm.chain_time(M)) > 0)


def test_spectrum_weights_and_monodisperse_limit():
    M, w = bl.lognormal_fractions(250.0, 2.0, n=30)
    g, t = sm.melt_spectrum(M, w)
    assert len(g) == 30 * 30 + 40
    assert g[:900].sum() == pytest.approx(2.15e5)
    gm, tm = sm.melt_spectrum([250.0], [1.0])
    assert gm[0] == pytest.approx(2.15e5) and tm[0] == pytest.approx(sm.chain_time(250.0)[0])
    # a distribution of the same M_w raises the viscosity moderately and the compliance strongly
    assert 1.1 < sm.zero_shear_viscosity(g, t) / sm.zero_shear_viscosity(gm, tm) < 1.6
    assert sm.steady_compliance(g, t) > 30 * sm.steady_compliance(gm, tm)


def test_moduli_limits_and_crossover():
    g, t = np.array([1.0e5]), np.array([2.0])
    gp, gpp = sm.moduli([1e-4, 0.5, 1e4], g, t)
    assert gpp[0] / 1e-4 == pytest.approx(2.0e5, rel=1e-6) and gp[2] == pytest.approx(1.0e5, rel=1e-6)
    wx, gx = sm.crossover(g, t)
    assert wx == pytest.approx(0.5, rel=1e-3) and gx == pytest.approx(5.0e4, rel=1e-3)
    assert sm.flow_curve(1e-5, g, t)[0] == pytest.approx(2.0e5, rel=1e-6)
    assert np.isnan(sm.crossover(g, t, lo=10.0, hi=100.0)[0])


def test_shift_spectrum_is_time_temperature_superposition():
    M, w = bl.lognormal_fractions(250.0, 2.0, n=20)
    g, t = sm.melt_spectrum(M, w)
    T = 493.15
    gT, tT = sm.shift_spectrum(g, t, T)
    aT, bT = 10 ** tp.wlf_shift(T, 453.15, 5.263, 130.15), tp.vertical_shift(T, 453.15, 6e-4)
    om = np.geomspace(1e-2, 1e3, 7)
    a, b = sm.moduli(om, gT, tT)
    a0, b0 = sm.moduli(om * aT, g, t)
    assert a == pytest.approx(bT * a0) and b == pytest.approx(bT * b0)
    assert sm.zero_shear_viscosity(gT, tT) == pytest.approx(aT * bT * sm.zero_shear_viscosity(g, t))
    assert sm.steady_compliance(gT, tT) == pytest.approx(sm.steady_compliance(g, t) / bT)


def test_viscosity_average():
    M, w = bl.lognormal_fractions(250.0, 2.0)
    Mn, Mw = bl.averages(M, w)[:2]
    assert sm.viscosity_average(M, w, 1.0) == pytest.approx(Mw)
    assert sm.viscosity_average(M, w, -1.0) == pytest.approx(Mn)
    assert Mn < sm.viscosity_average(M, w, 0.5) < sm.viscosity_average(M, w, 0.7) < Mw
    assert sm.viscosity_average([100.0], [1.0], 0.7) == pytest.approx(100.0)


def test_capillary_exact_cases():
    R = 1e-3
    Q, rw = sm.capillary_flow_rate(1.0e4, R, lambda r: 100.0 + 0 * r)
    assert rw == pytest.approx(100.0, rel=1e-6)
    assert Q == pytest.approx(np.pi * R**3 * rw / 4, rel=5e-4)
    n, K = 0.3, 1.0e4
    Q, rw = sm.capillary_flow_rate(1.0e5, R, lambda r: K * r ** (n - 1), rate_min=1e-9)
    assert Q == pytest.approx(np.pi * R**3 * rw * n / (3 * n + 1), rel=5e-4)
    dp, rw2, ra = sm.capillary_pressure_drop(1e-7, R, 0.02, lambda r: 100.0 + 0 * r)
    assert dp == pytest.approx(8 * 100.0 * 0.02 * 1e-7 / (np.pi * R**4), rel=1e-3)
    assert rw2 == pytest.approx(ra, rel=1e-3)
    with pytest.raises(ValueError):
        sm.capillary_flow_rate(1.0e4, R, lambda r: 1.0e3 * r**-1.5)


def test_rabinowitsch_identity_for_the_sample():
    M, w = bl.lognormal_fractions(250.0, 2.0, n=25)
    g, t = sm.shift_spectrum(*sm.melt_spectrum(M, w), 473.15)
    f = lambda r: sm.flow_curve(r, g, t)
    Q = 1e-7
    dp, rw, ra = sm.capillary_pressure_drop(Q, 1e-3, 0.02, f)
    up, dn = sm.capillary_pressure_drop(Q * 1.02, 1e-3, 0.02, f)[0], sm.capillary_pressure_drop(Q / 1.02, 1e-3, 0.02, f)[0]
    n = np.log(up / dn) / np.log(1.02**2)
    assert rw / ra == pytest.approx((3 * n + 1) / (4 * n), rel=2e-3)
    assert dp < 8 * sm.zero_shear_viscosity(g, t) * 0.02 * Q / (np.pi * 1e-12)


def test_sensitivities_of_the_viscosity():
    def eta0(Mw, Me=17.0, taue=3e-4):
        M, w = bl.lognormal_fractions(Mw, 2.0, n=30)
        return sm.zero_shear_viscosity(*sm.melt_spectrum(M, w, M_e=Me, G_N=2.15e5 * 17.0 / Me, tau_e=taue))
    s_M = np.log(eta0(252.5) / eta0(247.5)) / np.log(252.5 / 247.5)
    assert 3.3 < s_M < 3.9
    assert eta0(250.0, taue=6e-4) == pytest.approx(2 * eta0(250.0), rel=1e-12)
    s_e = np.log(eta0(250.0, Me=17.17) / eta0(250.0, Me=16.83)) / np.log(17.17 / 16.83)
    assert s_e == pytest.approx(-(s_M + 1), abs=0.02)
