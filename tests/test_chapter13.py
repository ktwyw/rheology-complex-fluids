import numpy as np
import pytest

from rheocomplex import reptation as rp


def test_plateau_modulus_round_trip():
    G = rp.plateau_modulus(970.0, 17.0, 453.15)
    assert G == pytest.approx(970.0 * 8.314462618 * 453.15 / 17.0)
    assert rp.entanglement_molar_mass(970.0, G, 453.15) == pytest.approx(17.0)
    assert rp.disengagement_time(10.0, 2.0) == pytest.approx(6000.0)
    assert rp.disengagement_time(10.0) / rp.rouse_time(10.0) == pytest.approx(30.0)


def test_tube_survival_series():
    assert rp.tube_survival(0.0, 1.0)[0] == pytest.approx(1.0, abs=2e-4)
    assert rp.tube_survival(0.01, 3.0 / 3)[0] == pytest.approx(1 - 4 / np.pi**1.5 * 0.1, abs=1e-4)
    assert rp.tube_survival(5.0, 1.0)[0] == pytest.approx(8 / np.pi**2 * np.exp(-5.0), rel=1e-8)
    t = np.geomspace(1e-8, 60, 20001)
    G = rp.relaxation_modulus(t, 2.0, 3.0)
    eta = np.sum(0.5 * (G[1:] + G[:-1]) * np.diff(t))
    assert eta == pytest.approx(rp.zero_shear_viscosity(3.0, 2.0), rel=1e-4)
    J = np.sum(0.5 * ((t * G)[1:] + (t * G)[:-1]) * np.diff(t)) / eta**2
    assert J == pytest.approx(rp.steady_compliance(3.0), rel=1e-3)


def test_dynamic_moduli_of_reptation():
    gp, gpp = rp.dynamic_moduli(np.array([1e-4, 1e6]), 1.0, 2.0)
    assert gpp[0] / 1e-4 == pytest.approx(rp.zero_shear_viscosity(2.0, 1.0), rel=1e-6)
    assert gp[1] == pytest.approx(2.0, rel=2e-3)
    w = np.geomspace(0.3, 3, 400)
    gp, gpp = rp.dynamic_moduli(w, 1.0)
    i = np.argmax(gpp)
    assert w[i] == pytest.approx(1.04, abs=0.03) and gpp[i] == pytest.approx(0.417, abs=0.003)
    w = np.array([200.0, 800.0])
    gpp = rp.dynamic_moduli(w, 1.0)[1]
    assert np.log(gpp[1] / gpp[0]) / np.log(4) == pytest.approx(-0.5, abs=0.01)


def test_fluctuation_correction():
    assert rp.fluctuation_factor(1e8) == pytest.approx(1.0, abs=1e-3)
    assert rp.viscosity_exponent(1e10) == pytest.approx(3.0, abs=1e-4)
    Z, h = 40.0, 1e-5
    eta = lambda z: z**3 * (1 - 1.47 / np.sqrt(z)) ** 3
    num = (np.log(eta(Z * (1 + h))) - np.log(eta(Z * (1 - h)))) / (2 * h)
    assert rp.viscosity_exponent(Z) == pytest.approx(num, rel=1e-6)
    with pytest.raises(ValueError):
        rp.fluctuation_factor(2.0)


def test_walkers_reproduce_the_series():
    rng = np.random.default_rng(0)
    Z = 60
    s = rp.survival_by_walkers(Z, 2000, 20000, rng)
    tau = 2 * Z**2 / np.pi**2
    t = np.array([0, 300, 1000, 2000])
    assert s[t] == pytest.approx(rp.tube_survival(t, tau), abs=1.5 / Z)
    assert s[0] == 1.0 and np.all(np.diff(s) <= 1e-12)


def test_repton_model_equilibrium_and_scaling():
    rng = np.random.default_rng(1)
    out = {}
    for N in (8, 16):
        o = rp.repton_chains(N, 400, int(0.7 * N**3), rng, record=max(int(0.7 * N**3) // 100, 1))
        assert o["length"].mean() == pytest.approx((N + 1) / 2, abs=0.2)
        assert o["survival"][0] == 1.0 and np.all(np.diff(o["survival"]) <= 1e-12)
        half = len(o["time"]) // 4
        D = np.polyfit(o["time"][half:], o["msd"][half:], 1)[0] / 2
        S = o["survival"]
        m = (S < 0.3) & (S > 0.03)
        out[N] = (D, -1 / np.polyfit(o["time"][m], np.log(S[m]), 1)[0])
    assert np.log(out[8][0] / out[16][0]) / np.log(2) == pytest.approx(1.0, abs=0.35)
    assert np.log(out[16][1] / out[8][1]) / np.log(2) == pytest.approx(3.0, abs=0.5)


def test_strain_measure_limits():
    q = rp.shear_strain_measure(1e-3)[0]
    assert q[0] / 1e-3 == pytest.approx(1.0, abs=1e-5)
    assert q[2] / q[1] == pytest.approx(-2 / 7, abs=1e-4)
    g = np.array([0.3, 1.0, 4.0, 15.0])
    q = rp.shear_strain_measure(g, n=64)
    assert q[:, 1] == pytest.approx(g * q[:, 0], rel=1e-3)                     # Lodge-Meissner
    for gk, row in zip(g[:3], q[:3]):
        E = np.eye(3)
        E[0, 1] = gk
        Q = rp.orientation_tensor(E, 96)
        assert Q[0, 1] == pytest.approx(row[0], rel=2e-3)
        assert np.trace(Q) == pytest.approx(0.0, abs=1e-10)
    assert np.allclose(rp.orientation_tensor(np.eye(3)), 0.0, atol=1e-12)
    assert rp.extension_strain_measure(1e4)[0] == pytest.approx(5.0, abs=1e-3)
    assert rp.extension_strain_measure(1.001)[0] == pytest.approx(3 * np.log(1.001), rel=2e-3)
    u, w = rp.sphere_points(12)
    assert w.sum() == pytest.approx(1.0) and np.allclose(np.linalg.norm(u, axis=1), 1.0)
    assert rp.damping_function(2.0)[0] == pytest.approx(0.517, abs=0.002)


def test_steady_flow_limits():
    s = rp.steady_shear_stress([1e-2, 1e2, 1e3], points=200)
    assert s[0, 0] / 1e-2 == pytest.approx(np.pi**2 / 12, rel=5e-3)
    assert s[0, 1] / 1e-4 == pytest.approx(np.pi**4 / 60, rel=0.03)
    assert np.log(s[2, 0] / s[1, 0]) / np.log(10) == pytest.approx(-0.5, abs=0.06)   # viscosity ~ rate^(-3/2)
    e = rp.steady_extension_stress([1e-2, 1e3], points=200)
    assert e[0] / 1e-2 == pytest.approx(3 * np.pi**2 / 12, rel=0.01)
    assert 4.7 < e[1] < 5.0
