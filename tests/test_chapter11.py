import numpy as np
import pytest

from rheocomplex import coils as co


def test_ideal_chain_averages():
    rng = np.random.default_rng(0)
    e = co.freely_jointed_chain(30, 100000, rng, bond=2.0)
    s = np.sum(e**2, axis=1)
    assert s.mean() == pytest.approx(30 * 4.0, rel=0.01)
    assert np.mean(s**2) == pytest.approx(co.r4_freely_jointed(30, 2.0), rel=0.02)
    x = co.freely_jointed_chain(12, 60000, rng, positions=True)
    assert np.allclose(np.linalg.norm(np.diff(x, axis=1), axis=2), 1.0)
    assert co.radius_of_gyration_squared(x).mean() == pytest.approx(co.rg2_freely_jointed(12), rel=0.01)
    assert co.rg2_freely_jointed(1e6) / 1e6 == pytest.approx(1 / 6, rel=1e-5)


def test_fixed_angle_chain_against_exact_formula():
    rng = np.random.default_rng(1)
    x = co.fixed_angle_chain(8, 20000, rng, positions=True)
    b = np.diff(x, axis=1)
    assert np.allclose(np.linalg.norm(b, axis=2), 1.0)
    assert np.allclose(np.sum(b[:, 1:] * b[:, :-1], axis=2), -np.cos(np.radians(109.5)))
    for n in (2, 8, 40):
        e = co.fixed_angle_chain(n, 60000, rng)
        assert np.mean(np.sum(e**2, axis=1)) == pytest.approx(co.r2_fixed_angle(n), rel=0.02)
    assert co.r2_fixed_angle(2) == pytest.approx(2 + 2 * -np.cos(np.radians(109.5)))
    c = np.cos(np.radians(109.5))
    assert co.r2_fixed_angle(1e7) / 1e7 == pytest.approx((1 - c) / (1 + c), rel=1e-6)
    assert co.r2_fixed_angle(25, 90.0) == pytest.approx(25.0)        # right angle: uncorrelated bonds


def test_gaussian_density_is_normalised():
    r = np.linspace(0, 40, 40001)
    p = co.end_distance_density(r, 7.0)
    dr = r[1] - r[0]
    assert np.sum(p) * dr == pytest.approx(1.0, rel=1e-6)
    assert np.sum(p * r**2) * dr == pytest.approx(7.0, rel=1e-6)
    assert np.sum(p * r**4) * dr == pytest.approx(5 / 3 * 49.0, rel=1e-6)


def test_enumeration_of_self_avoiding_walks():
    count, r2 = co.saw_enumerate(8)
    assert tuple(count.astype(int)) == co.SAW_COUNTS[:9]
    assert r2[1] == 1.0 and r2[2] == pytest.approx(2.4) and r2[3] == pytest.approx(3.88)
    with pytest.raises(ValueError):
        co.saw_enumerate(12)


def test_pivot_algorithm_against_enumeration():
    rng = np.random.default_rng(2)
    _, r2 = co.saw_enumerate(7)
    o = co.pivot_saw(7, 30000, rng, stride=4)
    m, e = co.block_error(o["r2"])
    assert abs(m - r2[7]) < 4 * e + 0.02
    w = co.pivot_saw(60, 50, rng)["walk"]
    assert len({tuple(p) for p in w}) == 61                              # self-avoiding
    assert np.all(np.sum(np.abs(np.diff(w, axis=0)), axis=1) == 1)       # unit lattice steps
    free = co.pivot_saw(50, 6000, rng, avoid=False)
    m, e = co.block_error(free["r2"])
    assert abs(m - 50) < 4 * e + 0.5
    assert free["acceptance"] == 1.0
    with pytest.raises(ValueError):
        co.pivot_saw(1, 10, rng)


def test_swelling_exponent():
    rng = np.random.default_rng(3)
    Ns = np.array([50, 200, 800])
    r2 = np.array([co.pivot_saw(N, 1500, rng)["r2"].mean() for N in Ns])
    nu = np.polyfit(np.log(Ns), np.log(r2), 1)[0] / 2
    assert 0.57 < nu < 0.62


def test_flory_equation():
    z = np.geomspace(1e-4, 1e6, 30)
    a = co.flory_expansion(z)
    assert a**5 - a**3 == pytest.approx(z, rel=1e-10)
    assert co.flory_expansion(0.0) == pytest.approx(1.0)
    assert co.flory_expansion(1e15) == pytest.approx(1e3, rel=1e-3)
    h = 1e-5
    num = (np.log(co.flory_expansion(z * (1 + h))) - np.log(co.flory_expansion(z * (1 - h)))) / (2 * np.log(1 + h)) / 2
    assert co.flory_local_exponent(z) == pytest.approx(num, abs=1e-6)
    assert co.flory_local_exponent(1e12) == pytest.approx(0.1, abs=1e-4)
    with pytest.raises(ValueError):
        co.flory_expansion(-0.1)


def test_viscosity_and_scaling_relations():
    # Flory-Fox is the Einstein viscosity of the equivalent sphere
    r, M = 60e-7, 8e5
    Re = co.equivalent_sphere_radius() * r
    assert 2.5 * co.N_AVOGADRO * 4 / 3 * np.pi * Re**3 / M == pytest.approx(co.flory_fox(r**2, M))
    # Martin and Huggins agree to second order when the coefficients are equal
    x = 1e-3
    assert co.martin(x, 1.0, 0.4) - co.huggins(x, 1.0, 0.4) == pytest.approx(0.5 * 0.4**2 * x**3, rel=1e-2)
    assert co.huggins(2.0, 0.5, 0.4, terms=1) == pytest.approx(2.0)
    assert co.mark_houwink(1e5, 0.01, 0.7) == pytest.approx(0.01 * 1e5**0.7)
    ex = co.blob_exponents(0.6)
    assert [ex["overlap_M"], ex["xi_c"], ex["blob_c"], ex["r2_c"], ex["pressure_c"]] == pytest.approx([-0.8, -0.75, -1.25, -0.25, 2.25])
    assert co.theta_crossover(0.01, 1.5) == pytest.approx(0.01 * 1.5**8)
    c = np.array([1e-3, 0.01, 0.01 * 1.5**8, 1.0])
    assert co.semidilute_size(c, 0.01, 1.5) == pytest.approx([2.25, 2.25, 1.0, 1.0])
    assert co.overlap_concentration(1e6, 3e-6) / co.overlap_concentration(1e6, 3e-6, "r") == pytest.approx(3 / (4 * np.pi))
    with pytest.raises(ValueError):
        co.blob_exponents(0.5)
