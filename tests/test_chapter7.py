import numpy as np
import pytest

from rheocomplex import hardspheres as hs


def test_krieger_dougherty_limits():
    assert hs.krieger_dougherty(0.0) == 1.0
    assert hs.krieger_dougherty(1e-4) == pytest.approx(1 + 2.5e-4, rel=1e-6)
    assert hs.krieger_dougherty(0.5) == pytest.approx(12.009, abs=2e-3)
    assert hs.krieger_dougherty(0.5, 0.71) == pytest.approx(8.690, abs=2e-3)
    with pytest.raises(ValueError):
        hs.krieger_dougherty(0.63)


def test_inverse_and_coefficient():
    for phi in (0.1, 0.4, 0.6):
        assert hs.phi_from_viscosity(hs.krieger_dougherty(phi)) == pytest.approx(phi, rel=1e-12)
    h = 1e-4
    c2 = (hs.krieger_dougherty(2 * h) - 2 * hs.krieger_dougherty(h) + 1) / (2 * h * h)
    assert c2 == pytest.approx(hs.kd_quadratic_coefficient(0.63), rel=2e-3)
    assert hs.batchelor(0.1) == pytest.approx(1.312)


def test_flow_curve_consistency():
    e0, ei, sc = 12.0, 8.7, 0.04
    pe = np.geomspace(1e-6, 10, 20)
    er = hs.viscosity_at_rate(pe, e0, ei, sc)
    assert np.allclose(er, hs.viscosity_at_stress(er * pe, e0, ei, sc), rtol=1e-11)
    assert er[0] == pytest.approx(e0, rel=1e-3) and er[-1] == pytest.approx(ei, rel=2e-3)
    assert hs.viscosity_at_stress(sc, e0, ei, sc) == pytest.approx(0.5 * (e0 + ei))
    assert float(hs.viscosity_at_rate(0.0, e0, ei, sc)) == e0
    with pytest.raises(ValueError):
        hs.viscosity_at_stress(1.0, 1.0, 2.0, 0.04)


def test_equation_of_state():
    assert hs.carnahan_starling(0.0) == 1.0
    for phi in (0.1, 0.3, 0.45):
        assert hs.carnahan_starling(phi) == pytest.approx(1 + 4 * phi * hs.contact_value(phi), rel=1e-12)
    assert hs.carnahan_starling(1e-3) == pytest.approx(1 + 4e-3, rel=1e-4)      # second virial coefficient
    assert hs.brownian_viscosity_no_hi(1e-3) == pytest.approx(2.4e-6, rel=5e-3)


def test_reduced_stress():
    assert hs.reduced_stress(4.116, 100e-9) == pytest.approx(1.0, rel=1e-3)


def test_brownian_dynamics_pressure():
    o = hs.brownian_dynamics(N=54, phi=0.2, pe=0.0, dt=5e-4, steps=1500, equil=500, seed=3)
    assert 0.85 * hs.carnahan_starling(0.2) < o["Z"] < 1.1 * hs.carnahan_starling(0.2)
    assert o["samples"] == 1000


def test_brownian_dynamics_shear_stress_positive():
    o = hs.brownian_dynamics(N=54, phi=0.3, pe=30.0, dt=3e-4, steps=1500, equil=500, seed=3)
    assert o["sxy"] > 0 and o["Z"] > hs.carnahan_starling(0.3)


def test_fit_round_trip():
    phi = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.55])
    pm, res = hs.fit_krieger_dougherty(phi, hs.krieger_dougherty(phi, 0.63))
    assert pm == pytest.approx(0.63, abs=2e-4) and res < 1e-3
