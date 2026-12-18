import numpy as np
import pytest

from rheocomplex import forces as fo
from rheocomplex import reference as ref

KT = fo.KB * fo.T_ROOM


def test_debye_length():
    assert fo.debye_length(1e-3) * 1e9 == pytest.approx(9.62, abs=0.01)
    assert fo.debye_length(0.1) * 1e9 == pytest.approx(0.962, abs=0.001)
    assert fo.debye_length(1e-3, z=2) == pytest.approx(0.5 * fo.debye_length(1e-3))
    assert fo.thermal_voltage() * 1e3 == pytest.approx(25.69, abs=0.01)
    with pytest.raises(ValueError):
        fo.kappa(0.0)


def test_hamaker_limits_and_quadrature():
    a, A = 100e-9, 1.3e-20
    assert fo.hamaker_spheres(1e-11, a, A) == pytest.approx(fo.hamaker_near(1e-11, a, A), rel=2e-3)
    assert fo.hamaker_spheres(1e-4, a, A) == pytest.approx(fo.hamaker_far(1e-4, a, A), rel=1e-2)
    for H in (0.05 * a, a, 5 * a):
        assert ref.hamaker_spheres_quadrature(H, a, A) == pytest.approx(fo.hamaker_spheres(H, a, A), rel=1e-9)
    assert fo.effective_hamaker(5e-20, 5e-20) == 0.0
    with pytest.raises(ValueError):
        fo.hamaker_spheres(0.0, a, A)


def test_pb_midplane_limits():
    assert fo.pb_midplane(0.05, 2.0) == pytest.approx(0.05 / np.cosh(1.0), rel=1e-3)
    assert fo.pb_midplane(4.0, 12.0) == pytest.approx(8 * np.tanh(1.0) * np.exp(-6.0), rel=1e-3)
    assert fo.pb_gap_from_midplane(4.0, fo.pb_midplane(4.0, 1.7)) == pytest.approx(1.7, rel=1e-9)


def test_pb_against_finite_differences():
    for y0, kh in ((1.0, 2.0), (4.0, 1.0)):
        _, y = ref.pb_plates_fd(y0, kh, n=1000)
        assert y[0] == pytest.approx(fo.pb_midplane(y0, kh), rel=1e-5)


def test_sphere_integral_limits():
    kH = np.array([0.2, 1.0, 3.0])
    I = fo.pb_sphere_integral(0.1, kH)
    assert I == pytest.approx(4 * 0.01 * np.log1p(np.exp(-kH)), rel=2e-3)
    I4 = fo.pb_sphere_integral(4.0, np.array([8.0, 60.0]))
    assert I4 == pytest.approx(64 * np.tanh(1.0) ** 2 * np.exp(-np.array([8.0, 60.0])), rel=3e-3)
    a, psi, kap = 100e-9, 0.002, fo.kappa(0.01)
    assert fo.double_layer_pb(2e-9, a, psi, kap) == pytest.approx(fo.double_layer_thin(2e-9, a, psi, kap), rel=3e-3)


def test_barrier_falls_with_salt_and_ccc():
    a, A, psi = 100e-9, 1.3e-20, 0.030
    b = [fo.barrier(a, A, psi, c, model="pb")[0] / KT for c in (1e-3, 1e-2, 1e-1, 0.3)]
    assert b[0] > b[1] > b[2] > 0 >= b[3]
    assert b[0] == pytest.approx(44.3, abs=0.3)
    c1 = fo.critical_coagulation_concentration(A, 0.3, 1)
    c2 = fo.critical_coagulation_concentration(A, 0.3, 2)
    assert c2 / c1 == pytest.approx(2.0 ** -6, rel=0.05)
    assert fo.critical_coagulation_concentration(A, psi) == pytest.approx(0.1475, rel=2e-3)


def test_stability_ratio():
    a, A, psi = 100e-9, 1.3e-20, 0.030
    assert fo.stability_ratio(a, A, psi, 0.5) == pytest.approx(1.0, abs=1e-3)
    assert fo.stability_ratio(a, A, psi, 0.03, model="pb") > 1e4
    with pytest.raises(ValueError):
        fo.dlvo(1e-9, a, A, psi, 0.01, model="other")


def test_steric_and_groups():
    a, d = 100e-9, 5e-9
    assert fo.steric_mixing(2 * d, a, d, 0.1, 0.45, 3e-29) == 0.0
    assert fo.steric_mixing(d, a, d, 0.1, 0.45, 3e-29) / KT == pytest.approx(137.4, abs=0.2)
    assert fo.steric_mixing(1.5 * d, a, d, 0.1, 0.6, 3e-29) < 0
    assert np.isnan(fo.steric_mixing(0.5 * d, a, d, 0.1, 0.45, 3e-29))
    g = fo.force_groups(a, 1.3e-20, 0.030)
    assert g["dispersion"] == pytest.approx(3.16, abs=0.01) and g["electrostatic"] == pytest.approx(15.2, abs=0.05)
    assert fo.peclet(1.0, a, 1e-3) == pytest.approx(2.43e-4, rel=5e-3)
