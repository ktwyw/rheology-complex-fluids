import numpy as np
import pytest

from rheocomplex import colloids as co
from rheocomplex import forces as fo
from rheocomplex import hardspheres as hs
from rheocomplex import reference as ref

A_, PSI = 100e-9, 0.030
KT = fo.KB * fo.T_ROOM


def test_potential_matches_chapter6_and_derivatives():
    kap = fo.kappa(1e-3)
    r = 2 * A_ + 30e-9
    assert co.screened_coulomb(r, A_, PSI, kap) == pytest.approx(fo.double_layer_thick(30e-9, A_, PSI, kap), rel=1e-12)
    h = 1e-12
    d1 = (co.screened_coulomb(r + h, A_, PSI, kap) - co.screened_coulomb(r - h, A_, PSI, kap)) / (2 * h)
    assert co.screened_coulomb(r, A_, PSI, kap, derivative=1) == pytest.approx(d1, rel=1e-5)
    d2 = (co.screened_coulomb(r + h, A_, PSI, kap, derivative=1) - co.screened_coulomb(r - h, A_, PSI, kap, derivative=1)) / (2 * h)
    assert co.screened_coulomb(r, A_, PSI, kap, derivative=2) == pytest.approx(d2, rel=1e-5)
    with pytest.raises(ValueError):
        co.screened_coulomb(r, A_, PSI, kap, derivative=3)


def test_closest_approach():
    for c in (1e-4, 1e-3, 5e-2):
        kap = fo.kappa(c)
        L = co.closest_approach(A_, PSI, kap)
        assert co.screened_coulomb(L, A_, PSI, kap) / KT == pytest.approx(1.0, rel=1e-9)
    kap = fo.kappa(1e-3)
    assert co.closest_approach(A_, PSI, kap) / (2 * A_) == pytest.approx(1.2101, abs=2e-4)
    assert co.closest_approach_two_step(A_, PSI, kap) == pytest.approx(co.closest_approach(A_, PSI, kap), rel=1e-3)
    assert co.closest_approach(A_, 1e-6, kap) == 2 * A_                     # no repulsion: contact
    assert np.isfinite(co.closest_approach(500e-9, PSI, fo.kappa(0.1)))     # no overflow at large kappa a


def test_barker_henderson():
    kap = fo.kappa(1e-3)
    d = co.barker_henderson_diameter(lambda r: co.screened_coulomb(r, A_, PSI, kap) / KT, 2 * A_, 2 * A_ + 60 / kap)
    L = co.closest_approach(A_, PSI, kap)
    assert 1.0 < d / L < 1.05
    assert co.barker_henderson_diameter(lambda r: 0 * r, 1.0, 2.0) == pytest.approx(1.0)


def test_effective_volume_and_viscosity():
    assert float(co.effective_volume_fraction(0.3, 2 * A_, A_)) == pytest.approx(0.3)
    assert float(co.steric_effective_volume_fraction(0.4, 9e-9, 42e-9)) == pytest.approx(0.4 * (1 + 9 / 42) ** 3)
    assert co.low_shear_viscosity(0.3, 2 * A_, A_) == pytest.approx(hs.krieger_dougherty(0.3))
    assert np.isnan(co.low_shear_viscosity(0.3, 3 * A_, A_))
    assert co.quadratic_coefficient(2.0) == pytest.approx(4.9)


def test_shear_reduces_the_effective_size():
    kap = fo.kappa(1e-3)
    L = co.closest_approach(A_, PSI, kap)
    L5 = co.closest_approach_in_shear(A_, PSI, kap, 1e-3, 1e5)
    assert 2 * A_ < L5 < L
    assert co.closest_approach_in_shear(A_, PSI, kap, 1e-3, 1e9) == 2 * A_


def test_modulus_against_lattice_sum():
    kap = fo.kappa(1e-3)
    dV = lambda r: co.screened_coulomb(r, A_, PSI, kap, derivative=1)
    d2V = lambda r: co.screened_coulomb(r, A_, PSI, kap, derivative=2)
    G = co.high_frequency_modulus(0.3, A_, dV, d2V)
    Gl = ref.lattice_shear_modulus(lambda r: co.screened_coulomb(r, A_, PSI, kap), co.neighbour_distance(0.3, A_), n_orient=3000, seed=2)
    assert Gl == pytest.approx(G, rel=0.02)
    assert G == pytest.approx(4.09, abs=0.02)


def test_modulus_of_a_harmonic_bond():
    # V = k (r - r0)^2 / 2 at r = r0: G = n z R^2 k / 30
    k, a = 2.0, 1.0
    R = co.neighbour_distance(0.5, a)
    G = co.high_frequency_modulus(0.5, a, lambda r: k * (r - R), lambda r: k + 0 * r)
    assert G == pytest.approx(3 * 0.5 / (4 * np.pi) * 12 / 30 * R**2 * k)


def test_neighbour_distance():
    assert co.neighbour_distance(0.7405, 1.0) == pytest.approx(2.0)
