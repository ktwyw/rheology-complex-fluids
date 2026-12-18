import numpy as np
import pytest

from rheocomplex import temperature as tp


def test_wlf_reference_invariance():
    C1, C2, T0 = 13.7, 50.0, 373.0
    T = np.linspace(380.0, 520.0, 15)
    for Tn in (400.0, 453.15, 500.0):
        c1, c2 = tp.wlf_change_reference(C1, C2, T0, Tn)
        assert c1 * c2 == pytest.approx(C1 * C2) and Tn - c2 == pytest.approx(T0 - C2)
        a = tp.wlf_shift(T, T0, C1, C2) - tp.wlf_shift(Tn, T0, C1, C2)
        assert tp.wlf_shift(T, Tn, c1, c2) == pytest.approx(a, abs=1e-12)
    assert tp.wlf_shift(T0, T0, C1, C2) == 0.0
    assert tp.vogel_temperature(T0, C2) == 323.0
    with pytest.raises(ValueError):
        tp.wlf_shift(320.0, T0, C1, C2)
    with pytest.raises(ValueError):
        tp.wlf_change_reference(C1, C2, T0, 300.0)


def test_universal_constants():
    c1, c2 = tp.wlf_change_reference(17.44, 51.6, 0.0, 50.0)
    assert c1 == pytest.approx(8.86, abs=0.01) and c2 == pytest.approx(101.6)
    f, af = tp.free_volume_from_wlf(17.44, 51.6)
    assert f == pytest.approx(0.0249, abs=1e-4) and af == pytest.approx(4.83e-4, rel=5e-3)


def test_free_volume_gives_wlf():
    f_r, a_f = 0.03, 5e-4
    C1, C2 = tp.wlf_from_free_volume(f_r, a_f)
    assert tp.free_volume_from_wlf(C1, C2) == pytest.approx((f_r, a_f))
    T = np.linspace(350.0, 480.0, 12)
    assert tp.doolittle_shift(T, 370.0, f_r, a_f) == pytest.approx(tp.wlf_shift(T, 370.0, C1, C2), abs=1e-12)
    with pytest.raises(ValueError):
        tp.doolittle_shift(300.0, 370.0, f_r, a_f)


def test_activation_energy():
    T, h = np.array([390.0, 450.0, 520.0]), 1e-3
    num = tp.R_GAS * tp.LN10 * (tp.wlf_shift(T + h, 373.0, 13.7, 50.0) - tp.wlf_shift(T - h, 373.0, 13.7, 50.0)) / (1 / (T + h) - 1 / (T - h))
    assert tp.wlf_activation_energy(T, 373.0, 13.7, 50.0) == pytest.approx(num, rel=1e-8)
    E = 60e3
    Ta = np.linspace(400.0, 500.0, 9)
    la = tp.arrhenius_shift(Ta, 450.0, E)
    assert tp.fit_arrhenius(Ta, la) == pytest.approx(E, rel=1e-10)
    assert tp.arrhenius_shift(450.0, 450.0, E) == 0.0 and la[0] > 0 > la[-1]


def test_vertical_shift_and_fox_flory():
    assert tp.vertical_shift(453.15, 453.15, 6e-4) == pytest.approx(1.0)
    assert tp.vertical_shift(463.15, 453.15, 0.0) == pytest.approx(463.15 / 453.15)
    assert tp.vertical_shift(463.15, 453.15, 6e-4) == pytest.approx((1 - 6e-3) * 463.15 / 453.15)
    assert tp.fox_flory_tg(1e4, 373.0, 1e5) == pytest.approx(363.0)
    assert tp.fox_flory_tg(1e12, 373.0, 1e5) == pytest.approx(373.0)


def test_best_shift_recovers_a_known_shift():
    x = np.linspace(-1, 2, 31)
    f = lambda u: np.tanh(u) + 0.3 * u
    g = lambda u: 0.2 * u**2 - u
    s_true = 0.83
    xb = x.copy()
    s, m = tp.best_shift(x, [f(x), g(x)], xb, [f(xb + s_true), g(xb + s_true)])
    assert s == pytest.approx(s_true, abs=5e-3) and m < 1e-4
    with pytest.raises(ValueError):
        tp.best_shift(x, [f(x)], x, [f(x)], search=(5.0, 6.0))


def test_fit_wlf_exact_data():
    Tr, C1, C2 = 453.15, 5.263, 130.15
    T = np.arange(413.15, 500.0, 10.0)
    c1, c2 = tp.fit_wlf(T, tp.wlf_shift(T, Tr, C1, C2), Tr)
    assert c1 == pytest.approx(C1, rel=1e-8) and c2 == pytest.approx(C2, rel=1e-8)


def test_master_curve_on_synthetic_isotherms():
    rng = np.random.default_rng(0)
    Tr, C1, C2 = 453.15, 5.263, 130.15
    lam = np.geomspace(1e-4, 1.0, 30)
    g = lam**-0.3
    def moduli(w, T):
        a, b = 10 ** tp.wlf_shift(T, Tr, C1, C2), tp.vertical_shift(T, Tr, 6e-4)
        xx = np.outer(w * a, lam)
        return (b * (g * xx**2 / (1 + xx**2)).sum(axis=1) * np.exp(0.02 * rng.normal(size=len(w))),
                b * (g * xx / (1 + xx**2)).sum(axis=1) * np.exp(0.02 * rng.normal(size=len(w))))
    Ts = np.arange(423.15, 484.0, 10.0)
    w = np.geomspace(0.1, 100, 16)
    data = [moduli(w, T) for T in Ts]
    lw = [np.log10(w)] * len(Ts)
    lg = [[np.log10(a), np.log10(b)] for a, b in data]
    ref = int(np.argmin(np.abs(Ts - Tr)))
    s, miss = tp.master_curve(lw, lg, ref, vertical=np.log10(tp.vertical_shift(Ts, Tr, 6e-4)))
    assert s[ref] == 0.0
    assert s == pytest.approx(tp.wlf_shift(Ts, Tr, C1, C2), abs=0.05)
    assert np.sqrt(miss.max()) < 0.03
    c1, c2 = tp.fit_wlf(Ts, s, Tr)
    assert c1 * c2 == pytest.approx(C1 * C2, rel=0.25)
    with pytest.raises(ValueError):
        tp.master_curve([np.log10(np.geomspace(1, 2, 5))] * 2, [lg[0][:1], lg[-1][:1]], 0, min_overlap=2.0)
