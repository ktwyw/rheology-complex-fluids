import numpy as np
import pytest

from rheocomplex import einstein as ein
from rheocomplex import gap


def test_stokes_einstein_and_pe():
    D = gap.stokes_einstein(0.5e-6, 1e-3)
    assert D == pytest.approx(4.368e-13, rel=1e-3)
    ell = gap.sedimentation_length(0.5e-6, 50.0, 1e-3)
    assert ell == pytest.approx(D / ein.stokes_velocity(0.5e-6, 50.0, 1e-3), rel=1e-12)
    assert gap.peclet(1e-3, 0.5e-6, 50.0, 1e-3) == pytest.approx(1e-3 / ell, rel=1e-12)
    a1 = gap.radius_for_peclet(1.0, 1e-3, 50.0, 1e-3)
    assert gap.peclet(1e-3, a1, 50.0, 1e-3) == pytest.approx(1.0, rel=1e-10)


def test_steady_profile_normalised_and_ratio():
    y = np.linspace(0, 1, 20001)
    for pe in (0.1, 1.0, 5.0):
        c = gap.steady_settling_profile(y, 1.0, pe)
        assert np.sum((c[1:] + c[:-1]) / 2 * np.diff(y)) == pytest.approx(1.0, abs=1e-6)
        assert c[0] / c[-1] == pytest.approx(np.exp(pe), rel=1e-9)


def test_diffusing_cosine():
    n = 200
    yc = (np.arange(n) + 0.5) / n
    _, c, _ = gap.solve_transport(1 + np.cos(np.pi * yc), 1.0, 0.0, 1.0, 0.1, 0.0025)
    d = 1 / n
    ex = 1 + np.exp(-np.pi**2 * 0.1) * (np.sin(np.pi * (yc + d / 2)) - np.sin(np.pi * (yc - d / 2))) / (np.pi * d)
    assert np.abs(c - ex).max() < 1e-5


def test_steady_state_second_order():
    pe, errs = 5.0, []
    for n in (50, 100, 200):
        yc = (np.arange(n) + 0.5) / n
        _, c, _ = gap.solve_transport(np.ones(n), 1.0, -pe, 1.0, 3.0, 0.05, theta=1.0)
        ex = (np.exp(-pe * (yc - 0.5 / n)) - np.exp(-pe * (yc + 0.5 / n))) * n / (1 - np.exp(-pe))
        errs.append(np.abs(c - ex).max())
    assert np.log2(errs[0] / errs[1]) > 1.8 and np.log2(errs[1] / errs[2]) > 1.9


def test_relaxation_rate():
    n, pe = 100, 5.0
    _, c_inf, _ = gap.solve_transport(np.ones(n), 1.0, -pe, 1.0, 3.0, 0.05, theta=1.0)
    ts = np.round(np.arange(0.05, 0.6001, 0.05), 4)
    rates = []
    for dt in (1e-3, 5e-4):
        _, _, out = gap.solve_transport(np.ones(n), 1.0, -pe, 1.0, 0.6, dt, theta=1.0, save_times=list(ts))
        dev = np.array([np.abs(c - c_inf).max() for c in out])
        rates.append(-np.polyfit(ts[2:], np.log(dev[2:]), 1)[0])
    extrap = 2 * rates[1] - rates[0]
    assert extrap == pytest.approx(1 / gap.relaxation_time(1.0, 1.0, pe), rel=2e-3)


def test_conservation():
    n = 100
    c0 = 1 + 0.5 * np.cos(2 * np.pi * (np.arange(n) + 0.5) / n)
    for v in (0.0, -5.0, 3.0):
        _, c, _ = gap.solve_transport(c0, 1.0, v, 1.0, 0.5, 0.01, theta=1.0)
        assert abs(c.mean() - 1.0) < 1e-12


def test_gaussian_profile():
    for lam in (0.1, 2.0):
        V = 4 * lam
        y, c = gap.steady_profile_from_drift(lambda y, V=V: -V * (2 * y - 1), 1.0, 1.0)
        assert np.abs(c - gap.gaussian_profile(y, 1.0, lam)).max() < 1e-6


def test_ho_leal_group():
    K = gap.ho_leal_K(1050.0, 0.025, 0.5e-6, 1e-3)
    assert K == pytest.approx(0.00996, rel=2e-3)
    assert gap.ho_leal_K(1050.0, 0.025, 1e-6, 1e-3) == pytest.approx(16 * K, rel=1e-12)
