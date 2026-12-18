import numpy as np
import pytest

from rheocomplex import flocs as fl
from rheocomplex import reference as ref


def test_particle_cluster_aggregate_is_connected_and_fractal():
    x = fl.particle_cluster_aggregate(N=1500, seed=1)
    assert len(x) == 1500 and len({tuple(p) for p in x}) == 1500
    sites = {tuple(p) for p in x}
    assert all(any(tuple(p + s) in sites for s in fl._STEPS) for p in x)
    D = fl.growth_dimension(x)[0]
    assert 2.1 < D < 2.8


def test_cluster_cluster_aggregation_conserves_particles_and_is_connected():
    g = fl.cluster_cluster_aggregation(N=600, phi=0.02, seed=3)
    assert len(g["clusters"]) == 1
    c = g["clusters"][0]
    assert len(c) == 600
    sites = {tuple(p) for p in c}
    assert len(sites) == 600                       # unwrapped coordinates do not overlap
    assert all(any(tuple(p + s) in sites for s in fl._STEPS) for p in c)
    assert len({tuple(p) for p in c % g["box"]}) == 600
    r = g["records"]
    D = fl.power_law_fit(r[r[:, 0] >= 8, 1], r[r[:, 0] >= 8, 0])[0]
    assert 1.4 < D < 2.1


def test_dimension_of_known_objects():
    line = np.c_[np.arange(200.0), np.zeros(200), np.zeros(200)]
    g = np.arange(-12, 13)
    cube = np.array([[i, j, k] for i in g for j in g for k in g], float)
    cube = cube[np.sum(cube**2, axis=1) <= 144]
    assert fl.mass_radius_dimension(line, r_min=5, r_max_fraction=0.9)[0] == pytest.approx(1.0, abs=0.05)
    assert fl.mass_radius_dimension(cube, r_min=3, r_max_fraction=0.9)[0] == pytest.approx(3.0, abs=0.12)
    assert fl.power_law_fit([1, 2, 4], [3, 12, 48]) == pytest.approx((2.0, 3.0))


def test_pair_count_uniform_and_correlation_length():
    rng = np.random.default_rng(0)
    L, N = 30, 2700
    x = np.array(np.unravel_index(rng.choice(L**3, N, replace=False), (L, L, L))).T
    r = np.array([4.0, 8.0, 12.0])
    n = fl.pair_count(x, L, r)
    assert n == pytest.approx(0.1 * 4 / 3 * np.pi * r**3, rel=0.05)
    rr = np.geomspace(1, 100, 40)
    count = 0.01 * 4 / 3 * np.pi * rr**3 * (1 + (rr / 7.0) ** -1.2)      # crosses twice the uniform value at 7
    assert fl.correlation_length(rr, count, 0.01) == pytest.approx(7.0, rel=2e-3)
    with pytest.raises(ValueError):
        fl.correlation_length(rr, 0.01 * 4 / 3 * np.pi * rr**3, 0.01)


def test_gel_scaling_relations():
    assert fl.floc_size_at_gel(0.05, 1.8) == pytest.approx(0.05 ** (-1 / 1.2))
    assert fl.floc_volume_fraction(0.05, fl.floc_size_at_gel(0.05, 1.8), 1.8) == pytest.approx(1.0)
    assert fl.modulus_exponent(1.8, 1.3) == pytest.approx(4.3 / 1.2)
    assert fl.modulus_exponent(2.0, 1.3, "weak") == pytest.approx(1.0)
    # yield stress exponent = modulus + strain limit exponents = 2/(3 - D) in both regimes
    for D in (1.8, 2.1):
        for regime in ("strong", "weak"):
            assert fl.modulus_exponent(D, 1.3, regime) + fl.strain_limit_exponent(D, 1.3, regime) == pytest.approx(2 / (3 - D))
    with pytest.raises(ValueError):
        fl.modulus_exponent(1.8, 1.3, "other")
    with pytest.raises(ValueError):
        fl.floc_size_at_gel(1.2, 1.8)


def test_chain_stiffness_against_numerical_solution_and_cantilever():
    n = 12
    straight = np.c_[np.arange(n + 1.0), np.zeros(n + 1)]
    k = fl.chain_stiffness(straight, [0, 1])
    assert k == pytest.approx(6 / (n * (n + 1) * (2 * n + 1)), rel=1e-12)
    assert ref.chain_stiffness_numerical(straight, [0, 1]) == pytest.approx(k, rel=1e-8)
    long = np.c_[np.arange(2001.0), np.zeros(2001)]
    assert fl.chain_stiffness(long, [0, 1]) * 2000**3 / 3 == pytest.approx(1.0, rel=1e-3)
    rng = np.random.default_rng(5)
    w = fl.random_walk_chain(14, rng)
    assert np.allclose(np.linalg.norm(np.diff(w, axis=0), axis=1), 1.0)
    for d in ([1, 0], [0, 1], [1, 1]):
        assert ref.chain_stiffness_numerical(w, d) == pytest.approx(fl.chain_stiffness(w, d), rel=1e-5)
    assert fl.chain_stiffness(w, [1, 0], kappa=3.0) == pytest.approx(3 * fl.chain_stiffness(w, [1, 0]))


def test_structure_model_steady_state_and_step():
    kb, kd, sy, e_inf, e_l = 0.1, 0.05, 5.0, 0.05, 5.0
    le = fl.structure_equilibrium(10.0, kb, kd)
    assert kb * (1 - le) - kd * 10.0 * le == pytest.approx(0.0, abs=1e-15)
    assert fl.steady_flow_curve(0.0, sy, e_inf, e_l, kb, kd) == pytest.approx(sy)
    big = 1e9
    assert fl.steady_flow_curve(big, sy, e_inf, e_l, kb, kd) - e_inf * big == pytest.approx(e_l * kb / kd, rel=1e-6)
    t = np.linspace(0, 5, 81)
    num = fl.evolve_structure(t, lambda s: 10.0, 0.9, kb, kd)
    assert num == pytest.approx(fl.structure_step(t, 0.9, 10.0, kb, kd), abs=1e-8)
    e1 = abs(fl.evolve_structure(np.linspace(0, 5, 11), lambda s: 10.0, 0.9, kb, kd)[-1] - fl.structure_step(5.0, 0.9, 10.0, kb, kd))
    e2 = abs(fl.evolve_structure(np.linspace(0, 5, 21), lambda s: 10.0, 0.9, kb, kd)[-1] - fl.structure_step(5.0, 0.9, 10.0, kb, kd))
    assert 3.7 < np.log2(e1 / e2) < 4.5


def test_flow_curve_minimum_criterion():
    kb, kd, sy, e_inf = 0.1, 0.05, 5.0, 0.05
    rates = np.geomspace(1e-4, 1e3, 2000)
    for e_l in (0.5, 5.0):
        s = fl.steady_flow_curve(rates, sy, e_inf, e_l, kb, kd)
        has_minimum = bool(np.any(np.diff(s) < 0))
        assert has_minimum == (e_inf + e_l < kd / kb * sy)
    h = 1e-6
    slope0 = (fl.steady_flow_curve(h, sy, e_inf, 5.0, kb, kd) - sy) / h
    assert slope0 == pytest.approx(e_inf + 5.0 - kd / kb * sy, rel=1e-5)
