import numpy as np
import pytest

from rheocomplex import hardspheres as hs
from rheocomplex import packing as pk


def test_ideal_binary_packing():
    assert float(pk.ideal_binary_packing(0.0)) == pytest.approx(0.63)
    assert float(pk.ideal_binary_packing(1.0)) == pytest.approx(0.63)
    xs, ps = pk.ideal_binary_optimum()
    assert ps == pytest.approx(1 - 0.37**2) and xs == pytest.approx(0.37 / 1.37)
    grid = np.linspace(0, 1, 20001)
    assert pk.ideal_binary_packing(grid).max() == pytest.approx(ps, abs=1e-4)
    with pytest.raises(ValueError):
        pk.ideal_binary_packing(1.2)


def test_multimodal():
    assert pk.ideal_multimodal_packing(1) == pytest.approx(0.63)
    assert pk.ideal_multimodal_packing(2) == pytest.approx(pk.ideal_binary_optimum()[1])
    assert pk.ideal_multimodal_packing(3) == pytest.approx(0.9493, abs=1e-4)


def test_random_close_packing_equal_spheres():
    o = pk.random_close_packing(N=100, rate=3e-3, seed=4)
    assert 0.60 < o["phi"] < 0.66
    x, rad = o["x"], o["radii"]
    iu = np.triu_indices(100, 1)
    d = x[iu[0]] - x[iu[1]]
    d -= np.round(d)
    gap = np.sqrt((d * d).sum(axis=1)) - (rad[iu[0]] + rad[iu[1]])
    assert gap.min() > -1e-9
    assert 5.0 < pk.coordination(x, rad, tol=0.02) < 8.0


def test_two_sizes_pack_denser():
    mono = pk.random_close_packing(N=150, rate=3e-3, seed=5)["phi"]
    o = pk.random_close_packing(N=300, size_ratio=3.0, xi=0.3, rate=3e-3, seed=5)
    assert o["phi"] > mono and o["n_large"] > 0
    with pytest.raises(ValueError):
        pk.random_close_packing(N=50, size_ratio=2.0, xi=0.0)


def test_bimodal_viscosity_limits():
    assert float(pk.bimodal_viscosity(0.5, 0.0)) == pytest.approx(hs.krieger_dougherty(0.5))
    assert float(pk.bimodal_viscosity(0.5, 0.27)) < hs.krieger_dougherty(0.5)
    assert np.isnan(float(pk.bimodal_viscosity(0.7, 0.0)))


def test_farris_limits_and_optimum():
    assert float(pk.farris_viscosity(0.4, 0.0)) == pytest.approx(hs.krieger_dougherty(0.4))
    assert float(pk.farris_viscosity(0.4, 1.0)) == pytest.approx(hs.krieger_dougherty(0.4))
    phi = 0.6
    xi = np.linspace(0.01, 0.99, 9801)
    e = pk.farris_viscosity(phi, xi)
    st = 1 - np.sqrt(1 - phi)
    assert xi[np.nanargmin(e)] == pytest.approx(np.sqrt(1 - phi) * st / phi, abs=2e-4)
    assert np.nanmin(e) == pytest.approx(hs.krieger_dougherty(st) ** 2, rel=1e-6)


def test_fibres():
    from rheocomplex import spheroid_stress as ss

    assert float(pk.fibre_extensional_viscosity(0.01, 282)) == pytest.approx(187.4, abs=0.2)
    r = 282
    phi_eq = np.pi * np.exp(3.0) / (4 * r**2)
    assert float(pk.fibre_extensional_viscosity(phi_eq, r)) == pytest.approx(
        float(pk.fibre_extensional_viscosity_dilute(phi_eq, r)), rel=1e-12
    )
    # Circular cylinder has 3/2 the volume of an inscribed prolate spheroid of the same semi-axes (a, b),
    # so at equal volume fraction phi its dilute extensional excess is 2/3 that of Chapter 4's prolate spheroid.
    r_big = 2000.0
    phi = 1e-3
    sph_excess = 3.0 * phi * ss.aligned_limits_extension(r_big)[0]
    cyl_excess = float(pk.fibre_extensional_viscosity_dilute(phi, r_big)) - 3.0
    assert cyl_excess / sph_excess == pytest.approx(2.0 / 3.0, rel=5e-4)


def test_history_output():
    o = pk.random_close_packing(N=60, rate=1e-2, seed=1, history=True)
    h = o["history"]
    assert h[0, 2] > 1.0 and h[-1, 1] <= h[-1, 2] * 1.05 and np.all(np.diff(h[:, 2]) < 0)
