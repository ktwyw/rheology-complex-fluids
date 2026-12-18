import numpy as np
import pytest

from rheocomplex import einstein as ein
from rheocomplex import reference as ref


def _strain(seed=1):
    rng = np.random.default_rng(seed)
    E = rng.normal(size=(3, 3))
    E = 0.5 * (E + E.T)
    return E - np.trace(E) / 3 * np.eye(3)


def test_no_slip_and_far_field():
    E = _strain()
    assert np.abs(ein.total_velocity(ref.sphere_points(50), E)).max() < 1e-14
    x = np.array([[1e3, 0.0, 0.0], [0.0, 2e3, 1e3]])
    assert np.allclose(ein.total_velocity(x, E), x @ E.T, rtol=1e-5)
    with pytest.raises(ValueError):
        ein.total_velocity(np.array([[0.5, 0, 0]]), E)
    with pytest.raises(ValueError):
        ein.total_velocity(np.array([[2.0, 0, 0]]), np.eye(3))


def test_stokes_equations_by_finite_differences():
    E, h = _strain(), 1e-4
    x = ref.sphere_points(10) * 2.0
    u = lambda y: ein.total_velocity(y, E)
    lap = sum((u(x + h * np.eye(3)[j]) - 2 * u(x) + u(x - h * np.eye(3)[j])) / h**2 for j in range(3))
    gp = np.stack([(ein.disturbance_pressure(x + h * np.eye(3)[j], E) - ein.disturbance_pressure(x - h * np.eye(3)[j], E)) / (2 * h) for j in range(3)], axis=1)
    assert np.abs(lap - gp).max() < 1e-5
    div = sum((u(x + h * np.eye(3)[j])[:, j] - u(x - h * np.eye(3)[j])[:, j]) / (2 * h) for j in range(3))
    assert np.abs(div).max() < 1e-7


def test_stresslet_and_einstein_coefficient():
    E = _strain()
    assert np.allclose(ein.stresslet(E), 20 * np.pi / 3 * E)
    assert 3 / (4 * np.pi) * 20 * np.pi / 3 / 2 == pytest.approx(2.5)
    assert float(ein.relative_viscosity_einstein(0.04)) == pytest.approx(1.1)
    assert float(ein.extensional_viscosity_ratio(0.04)) == pytest.approx(1.1)
    with pytest.raises(ValueError):
        ein.relative_viscosity_einstein(0.9)


def test_second_order_law_and_error():
    assert float(ein.relative_viscosity_batchelor(0.1)) == pytest.approx(1.312)
    assert float(ein.einstein_error(0.05)) == pytest.approx(0.0136, abs=5e-5)
    assert float(ein.einstein_error(0.1, 7.6)) > float(ein.einstein_error(0.1, 6.2))


def test_settling_and_window():
    t = ein.settling_time(0.05, 0.5e-6, 50.0, 1e-3)
    assert t == pytest.approx(0.45 * 1e-3 * 0.05 / (50.0 * ein.G * (0.5e-6) ** 2), rel=1e-12)
    assert t == pytest.approx(1.835e5, rel=1e-3)
    w = ein.dilute_window(50e-6, 1e-3, 0.05, 970.0, 2500.0, 1.0, 10.0, 300.0)
    assert w["settled_ok"] and w["Re_ok"] and not w["gap_ok"] and not w["ok"]
    assert ein.particle_reynolds(1000.0, 1000.0, 1e-5, 1e-3) == pytest.approx(0.1)


def test_intrinsic_viscosity_extrapolation_noise_free():
    phi = np.linspace(0.01, 0.2, 20)
    icpt, slope = ein.intrinsic_viscosity_extrapolation(phi, ein.relative_viscosity_batchelor(phi))
    assert icpt == pytest.approx(2.5, abs=1e-10) and slope == pytest.approx(6.2, abs=1e-10)
    with pytest.raises(ValueError):
        ein.intrinsic_viscosity_extrapolation(phi, ein.relative_viscosity_batchelor(phi), phi_max=0.005)


def test_fundamental_solutions_reproduce_stresslet_and_rotation():
    E = _strain()
    F, ys, om, S, res = ref.mfs_sphere(E, 200, 400)
    assert res < 1e-3 and np.abs(om).max() < 1e-6
    assert np.abs(S - 20 * np.pi / 3 * E).max() / (20 * np.pi / 3 * np.abs(E).max()) < 1e-6
    x = ref.sphere_points(20) * 3.0
    assert np.abs(x @ E.T + ref.mfs_velocity(x, F, ys) - ein.total_velocity(x, E)).max() < 1e-4
    L = np.zeros((3, 3))
    L[0, 1] = 1.0
    _, _, om, S, res = ref.mfs_sphere(L, 200, 400)
    assert res < 1e-3
    assert om[2] == pytest.approx(-0.5, abs=1e-7)
    assert S[0, 1] == pytest.approx(0.5 * 20 * np.pi / 3, rel=1e-6)


def test_settling_ode_approaches_stokes_speed():
    a, drho, rho_f, eta = 50e-6, 1530.0, 970.0, 1.0
    tau = (rho_f + drho + 0.5 * rho_f) * 4 / 3 * np.pi * a**3 / (6 * np.pi * eta * a)
    t, v = ref.settling_ode(a, drho, rho_f, eta, 20 * tau)
    vS = ein.stokes_velocity(a, drho, eta)
    assert v[-1] / vS == pytest.approx(1.0, abs=1e-7)
    assert np.abs(v / vS - (1 - np.exp(-t / tau))).max() < 1e-8
