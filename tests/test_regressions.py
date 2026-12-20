"""Regression tests for numerical stability, edge cases, pure-NumPy isolation, and full API coverage."""

from __future__ import annotations

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

import rheocomplex
from rheocomplex import blends as bl
from rheocomplex import chains as ch
from rheocomplex import coils as co
from rheocomplex import colloids as cl
from rheocomplex import drops as dr
from rheocomplex import einstein as ein
from rheocomplex import flocs as fl
from rheocomplex import forces as fo
from rheocomplex import gap as gp
from rheocomplex import hardspheres as hs
from rheocomplex import jeffery as jf
from rheocomplex import packing as pk
from rheocomplex import plotting as pl
from rheocomplex import reference as ref
from rheocomplex import reptation as rp
from rheocomplex import sample as sm
from rheocomplex import spheroid_stress as ss
from rheocomplex import temperature as tp


def test_package_lazy_submodules_and_exports():
    assert rheocomplex.__version__ == "1.2.0"
    assert rheocomplex.plotting is pl
    assert rheocomplex.reference is ref
    with pytest.raises(AttributeError):
        _ = rheocomplex.nonexistent_submodule
    assert "chain_stiffness_numerical" in ref.__all__
    assert "capillary_pressure_drop" in sm.__all__


def test_einstein_traction_disturbance_and_negative_shear_reynolds():
    E = np.diag([1.0, -0.5, -0.5])
    pts = ref.sphere_points(80)
    assert np.allclose(ein.disturbance_velocity(pts, E, a=1.0), -pts @ E.T, atol=1e-13)
    # Quadrature of surface traction moment reproduces the exact stresslet (20 pi / 3) E
    mu, wmu = np.polynomial.legendre.leggauss(32)
    ph = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    MU, PH = np.meshgrid(mu, ph, indexing="ij")
    s_th = np.sqrt(1.0 - MU**2)
    n_grid = np.c_[(s_th * np.cos(PH)).ravel(), (s_th * np.sin(PH)).ravel(), MU.ravel()]
    w_grid = (wmu[:, None] * np.full(len(ph), 2.0 * np.pi / len(ph))[None, :]).ravel()
    f = ein.surface_traction(n_grid, E, eta=1.5)
    nf = np.einsum("k,ki,kj->ij", w_grid, n_grid, f)
    S_num = 0.5 * (nf + nf.T) - np.trace(nf) / 3.0 * np.eye(3)
    assert S_num == pytest.approx(ein.stresslet(E, eta=1.5, a=1.0), rel=1e-12)

    # Reversed shear rate must still yield positive particle Reynolds number and flag high inertia
    assert ein.particle_reynolds(1000.0, -1000.0, 1e-5, 1e-3) == pytest.approx(0.1)
    win = ein.dilute_window(50e-6, 1e-2, 0.05, 1000.0, 1000.0, 1e-3, -1e5, 10.0)
    assert win["Re_p"] == pytest.approx(250.0) and not win["Re_ok"] and not win["ok"]
    with pytest.raises(ValueError):
        ein.disturbance_pressure([[0.2, 0.0, 0.0]], E, a=1.0)
    with pytest.raises(ValueError):
        ein.surface_traction([[2.0, 0.0, 0.0]], E)


def test_gap_negative_peclet_creaming_and_t0_save():
    y = np.array([0.0, 0.5, 1.0])
    prof = gp.steady_settling_profile(y, 1.0, -1000.0)
    assert np.all(np.isfinite(prof))
    assert prof[-1] == pytest.approx(1000.0, rel=1e-12) and prof[0] == pytest.approx(0.0, abs=1e-300)

    gprof = gp.gaussian_profile(y, 1.0, -1000.0)
    assert np.all(np.isfinite(gprof)) and gprof[0] == pytest.approx(gprof[-1]) and gprof[1] == pytest.approx(0.0, abs=1e-300)

    c0 = np.linspace(0.5, 1.5, 20)
    _, _, saved = gp.solve_transport(c0, 1.0, 0.0, 1.0, 0.1, 0.01, save_times=[0.0, 0.05, 0.1])
    assert len(saved) == 3 and np.allclose(saved[0], c0)

    with pytest.raises(ValueError):
        gp.radius_for_peclet(-1.0, 1e-3, 50.0, 1e-3)
    with pytest.raises(ValueError):
        gp.radius_for_peclet(1.0, 1e-3, 0.0, 1e-3)


def test_jeffery_continuous_lift_friction_monotonicity_and_sde():
    # Scalar, 2-point array, and dense array must give identical continuous angle after multiple orbits
    dense = jf.phi_planar(np.linspace(0.0, 25.0, 1000), 3.0, 1.0)[-1]
    sparse = jf.phi_planar(np.array([0.0, 25.0]), 3.0, 1.0)[-1]
    scalar = jf.phi_planar(25.0, 3.0, 1.0)
    assert scalar == pytest.approx(dense, abs=1e-12)
    assert sparse == pytest.approx(dense, abs=1e-12)

    # Time fraction across phi = pi (180 deg) must match interval around phi = 0 and never be negative
    f_zero = jf.time_fraction(5.0, np.radians(-10.0), np.radians(10.0))
    f_pi = jf.time_fraction(5.0, np.radians(170.0), np.radians(190.0))
    assert f_pi == pytest.approx(f_zero, rel=1e-12) and f_pi > 0.0
    assert jf.time_fraction(5.0, 0.5 * np.pi, 1.5 * np.pi) == pytest.approx(1.0, rel=1e-12)

    # Perrin rotational friction must increase strictly monotonically across the near-sphere threshold
    a_vals = np.linspace(0.995, 1.005, 101)
    zetas = np.array([jf.rotational_friction(a, 1.0, 1.0) for a in a_vals])
    assert np.all(np.diff(zetas) > 0)
    eps = 1e-4
    slope = (jf.rotational_friction(1.0 + eps, 1.0, 1.0) - jf.rotational_friction(1.0 - eps, 1.0, 1.0)) / (
        2 * eps * 8 * np.pi
    )
    assert slope == pytest.approx(1.2, rel=1e-6)

    # Direct verification of 3D and planar Brownian SDE simulators
    avg_3d, axes_3d = jf.simulate_orientations(3.0, 0.4, n=8000, dt=5e-3, t_end=1.5, t_avg=0.5, planar=False, seed=7)
    assert axes_3d.shape == (8000, 3)
    assert avg_3d[0] == pytest.approx(jf.low_pe_e1e2(3.0, 0.4), abs=0.012)
    avg_2d, phi_2d = jf.simulate_orientations(3.0, 1.0, n=6000, dt=5e-3, t_end=1.5, t_avg=0.5, planar=True, seed=7)
    assert phi_2d.shape == (6000,) and avg_2d[3] == 0.0 and avg_2d[0] > 0.0
    with pytest.raises(ValueError):
        jf.simulate_orientations(3.0, 1.0, t_end=1.0, t_avg=1.0)


def test_spheroid_einstein_minimum_and_extreme_slender_limits():
    # Exact Einstein sphere minimum: [eta]_0(r) > 2.5 for all r != 1, even at r = 1 +/- 1e-6
    for delta in (-1e-5, -1e-6, 1e-6, 1e-5):
        assert ss.low_pe_viscosity(1.0 + delta) > 2.5
    # Extreme slender aspect ratios up to r = 1e9 must never return NaN or lose C -> 2
    for r in (1e5, 1e7, 1e9):
        rf = ss.resistance_functions(r)
        assert all(np.isfinite(v) for v in rf.values())
        A, B, C, F = ss.stress_coefficients(r)
        assert C == pytest.approx(2.0, rel=1e-5)
        assert A == pytest.approx(r**2 / (4.0 * (np.log(2.0 * r) - 1.5)), rel=1e-3)
        assert F == pytest.approx(3.0 * r**2 / (np.log(2.0 * r) - 0.5), rel=1e-3)
        assert abs(B) < 1e-3

    # Slender-rod asymptotic helpers and MFS rotation-stresslet verification
    assert ss.rod_viscosity_low_pe(50.0) == pytest.approx(ss.low_pe_viscosity(50.0), rel=5e-3)
    lim_ext, lim_comp = ss.rod_extension_limits(100.0)
    ex_ext, ex_comp = ss.aligned_limits_extension(100.0)
    assert lim_ext == pytest.approx(ex_ext, rel=5e-3)
    assert lim_comp == pytest.approx(ex_comp, rel=1e-2)
    with pytest.raises(ValueError):
        ss.rod_viscosity_low_pe(1.5)

    S_rot, res = ref.mfs_spheroid_rotation_stresslet(
        2.0, 1.0, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), n_src=300, n_bdy=600
    )
    assert res < 1e-3
    # Kim & Karrila coupling stresslet S_12 for unit rotation omega_3 along e = e_1 equals 4 pi eta a^3 Y^H
    assert abs(S_rot[0, 1]) == pytest.approx(4.0 * np.pi * 8.0 * ss.resistance_functions(2.0)["YH"], rel=1e-4)


def test_drops_pressures_overflow_and_zero_ca():
    E = np.diag([1.0, -0.5, -0.5])
    x_out = np.array([[2.0, 0.5, -0.5]])
    x_in = np.array([[0.3, -0.2, 0.4]])
    h = 1e-5
    p = 2.5
    # Verify Stokes momentum equation nabla^2 u = (1/eta) nabla p inside and outside the drop
    lap_out = sum(
        (dr.velocity_outside(x_out + h * np.eye(3)[j], E, p) - 2 * dr.velocity_outside(x_out, E, p) + dr.velocity_outside(x_out - h * np.eye(3)[j], E, p)) / h**2
        for j in range(3)
    )
    grad_p_out = np.array([
        (dr.pressure_outside(x_out + h * np.eye(3)[j], E, p)[0] - dr.pressure_outside(x_out - h * np.eye(3)[j], E, p)[0]) / (2 * h)
        for j in range(3)
    ])
    assert np.allclose(lap_out[0], grad_p_out, atol=1e-4)

    lap_in = sum(
        (dr.velocity_inside(x_in + h * np.eye(3)[j], E, p) - 2 * dr.velocity_inside(x_in, E, p) + dr.velocity_inside(x_in - h * np.eye(3)[j], E, p)) / h**2
        for j in range(3)
    )
    grad_p_in = np.array([
        (dr.pressure_inside(x_in + h * np.eye(3)[j], E, p)[0] - dr.pressure_inside(x_in - h * np.eye(3)[j], E, p)[0]) / (2 * h)
        for j in range(3)
    ])
    assert np.allclose(p * lap_in[0], grad_p_in, atol=1e-4)

    assert dr.cox_deformation(0.0, 1.0) == 0.0
    assert dr.cox_deformation(0.2, 1e200) == pytest.approx(5.0 / (4.0 * 1e200), rel=1e-6)
    assert dr.psi1_coefficient(1e200) == pytest.approx(361.0 / 40.0, rel=1e-12)
    assert np.isfinite(dr.relaxation_factor(1e200))
    assert dr.taylor_deformation(-0.1, 1.0) == pytest.approx(dr.taylor_deformation(0.1, 1.0))
    assert dr.capillary_number(10.0, 1e-6, 1e-3, 0.02) == pytest.approx(5e-7)
    assert dr.critical_capillary_taylor(0.0) == pytest.approx(0.5)


def test_forces_hamaker_far_sign_pb_large_gap_zero_potential_and_high_barrier():
    # Dispersion energy must remain strictly negative and match -(16/9) A (a/R)^6 even at H/a = 1e5
    H, a, A = 1e-2, 1e-7, 1e-20
    assert fo.hamaker_spheres(H, a, A) == pytest.approx(fo.hamaker_far(H, a, A), rel=1e-4)
    assert fo.hamaker_spheres(H, a, A) < 0.0

    # Zero surface potential must give 0 double-layer energy across all models including nonlinear PB
    assert np.allclose(fo.double_layer_pb([1e-9, 5e-9], 100e-9, 0.0, 1e8), 0.0)
    assert fo.double_layer_weak_overlap(5e-9, 100e-9, 0.0, 1e8) == 0.0

    # PB mid-plane potential and pressure at large and tiny dimensionless gaps
    assert fo.pb_midplane(2.0, 100.0) == pytest.approx(8.0 * np.tanh(0.5) * np.exp(-50.0), rel=1e-12)
    assert fo.pb_midplane(2.0, 1e-9) == pytest.approx(2.0 - 0.125 * 1e-18 * np.sinh(2.0), rel=1e-12)
    assert fo.pb_pressure(1.5, 2.0) == pytest.approx(2.0 * (np.cosh(fo.pb_midplane(1.5, 2.0)) - 1.0))

    # High DLVO barrier (> 710 k_B T) must return +inf cleanly without overflow RuntimeWarning
    W = fo.stability_ratio(1e-6, 1e-21, 0.08, 1e-4)
    assert np.isinf(W) and W > 0


def test_hardspheres_packing_colloids_and_flocs_edge_cases():
    # Citardauq quadratic formula preserves eta0 down to arbitrarily small Pe
    for pe in (1e-12, 1e-16, 1e-20, 1e-30):
        expected_eta = 12.0 - 12.0 * (12.0 - 8.7) * (pe / 0.04)
        assert hs.viscosity_at_rate(pe, 12.0, 8.7, 0.04) == pytest.approx(expected_eta, rel=1e-14)
    with pytest.raises(ValueError):
        hs.viscosity_at_rate(-0.1, 12.0, 8.7, 0.04)
    with pytest.raises(ValueError):
        hs.carnahan_starling(1.0)
    with pytest.raises(ValueError):
        hs.brownian_dynamics(steps=100, equil=100)

    # Bimodal viscosity supports 1D array phi with scalar xi
    etas = pk.bimodal_viscosity(np.array([0.3, 0.5]), 0.27)
    assert etas.shape == (2,) and etas[1] > etas[0] > 1.0

    # Colloids zero-potential and zero-shear limits
    kap = fo.kappa(1e-3)
    assert cl.alpha(100e-9, 0.0, kap) == 0.0
    assert cl.closest_approach(100e-9, 0.0, kap) == pytest.approx(200e-9)
    assert cl.closest_approach_two_step(100e-9, 0.0, kap) == pytest.approx(200e-9)
    assert np.isinf(cl.closest_approach_in_shear(100e-9, 0.03, kap, 1e-3, rate=0.0))
    # Small positive rate whose separation exceeds 2a + 200/kap
    r_low = cl.closest_approach_in_shear(100e-9, 0.03, kap, 1e-3, rate=1e-100)
    assert r_low > 200e-9 + 200.0 / kap

    # Flocs scalar pair_count, collinear chain_stiffness, radius_of_gyration, and RLCA
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    assert fl.radius_of_gyration(pts) == pytest.approx(0.5)
    assert fl.pair_count(pts, 10.0, 1.5) == pytest.approx(1.0)
    straight = np.c_[np.arange(5.0), np.zeros(5)]
    assert np.isinf(fl.chain_stiffness(straight, [1.0, 0.0]))
    assert fl.structure_stress(2.0, 0.5, 10.0, 0.1, 1.0) == pytest.approx(5.0 + 1.2)
    rlca = fl.cluster_cluster_aggregation(N=120, phi=0.04, seed=2, sticking_probability=0.2)
    assert sum(len(c) for c in rlca["clusters"]) == 120


def test_part3_coils_chains_reptation_blends_temperature_and_sample_regressions():
    rng = np.random.default_rng(4)
    # Coils: n = 0, rigid-rod 180 deg, c = 0 semidilute size, block_error validation
    assert co.r2_fixed_angle(0) == 0.0
    assert np.allclose(co.r2_fixed_angle([0, 1, 2], 180.0, bond=1.5), 2.25 * np.array([0.0, 1.0, 4.0]))
    assert co.fixed_angle_chain(0, 5, rng).shape == (5, 3)
    assert co.semidilute_size(0.0, 0.01, 1.5) == pytest.approx(2.25)
    with pytest.raises(ValueError):
        co.block_error(np.ones(10), blocks=20)

    # Chains: compression singularity Wi <= -1 and cancellation-free array startup
    with pytest.raises(ValueError):
        ch.extension_viscosity(-1.0)
    with pytest.raises(ValueError):
        ch.extension_viscosity(-1.5)
    c11, c22 = ch.extension_startup(2.0, np.array([-1.0, 0.5]), lam=1.0)
    assert c22[0] == pytest.approx(3.0, rel=1e-12)
    assert c11[1] == pytest.approx(3.0, rel=1e-12)

    # Reptation: damping_function(0) == 1, uniaxial compression plateau -2.5, exact lambda=10 strain measure, N=2 reptons
    assert rp.damping_function([0.0, 1e-7]) == pytest.approx([1.0, 1.0 - (5.0 / 21.0) * 1e-14], rel=1e-13)
    assert rp.steady_extension_stress([-1e5])[0] == pytest.approx(-2.5, abs=5e-3)
    assert -2.5 < rp.steady_extension_stress([-1000.0])[0] < -2.44
    lam = 10.0
    s3 = np.sqrt(lam**3 - 1.0)
    exact_q = 2.5 * (3.0 * lam**3 / (lam**3 - 1.0) * (1.0 - np.arctan(s3) / s3) - 1.0)
    assert rp.extension_strain_measure([lam], n=32)[0] == pytest.approx(exact_q, rel=1e-11)
    rep2 = rp.repton_chains(2, 50, 20, rng)
    assert rep2["survival"][0] == 1.0
    with pytest.raises(ValueError):
        rp.viscosity_exponent(2.0)

    # Blends: omega = 0 complex viscosity, list integrate_relaxation, dispersity < 1 guard
    assert bl.complex_viscosity([0.0], [1.5, 0.5], [2.0, 4.0])[0] == pytest.approx(5.0, rel=1e-14)
    eta_list, j_list = bl.integrate_relaxation([0.0, 1.0, 2.0], [1.0, np.exp(-1.0), np.exp(-2.0)])
    assert eta_list > 0 and j_list > 0
    with pytest.raises(ValueError):
        bl.lognormal_fractions(100.0, 0.8)

    # Temperature: cumulative shift > 4 decades, Vogel guard in wlf_activation_energy, Python list best_shift
    lw = [np.linspace(-1.0, 2.0, 31) for _ in range(6)]
    true_s = np.array([0.0, -1.0, -2.0, -3.0, -4.0, -5.0])
    f = lambda u: -0.5 * u**2 + u
    lg = [[f(w + s)] for w, s in zip(lw, true_s)]
    shifts, miss = tp.master_curve(lw, lg, ref=0)
    assert shifts == pytest.approx(true_s, abs=5e-3) and np.max(miss) < 1e-4
    s_list, _ = tp.best_shift([0.0, 1.0, 2.0, 3.0], [[0.0, 1.0, 4.0, 9.0]], [-1.0, 0.0, 1.0, 2.0], [[0.0, 1.0, 4.0, 9.0]])
    assert s_list == pytest.approx(1.0, abs=1e-2)
    with pytest.raises(ValueError):
        tp.wlf_activation_energy(300.0, 373.0, 13.7, 50.0)

    # Sample: rate = 0 flow_curve and low-Q / low-wall_stress Hagen-Poiseuille capillary exactness
    assert sm.flow_curve(0.0, [1e5], [2.0])[0] == pytest.approx(2e5, rel=1e-14)
    R, L_cap, eta_const, Q_tiny = 1e-3, 0.02, 100.0, 1e-16
    dp, rw, ra = sm.capillary_pressure_drop(Q_tiny, R, L_cap, lambda r: eta_const)
    assert dp == pytest.approx(8.0 * eta_const * L_cap * Q_tiny / (np.pi * R**4), rel=1e-3)
    assert rw == pytest.approx(ra, rel=1e-3)
    Q_low, rw_low = sm.capillary_flow_rate(1e-6, R, lambda r: eta_const)
    assert rw_low == pytest.approx(1e-8, rel=1e-5)
    assert Q_low == pytest.approx(np.pi * R**3 * rw_low / 4.0, rel=1e-3)


def test_plotting_style_helpers_and_validation():
    assert "josey2024" in matplotlib.colormaps
    assert "josey2024_r" in matplotlib.colormaps
    assert len(pl.palette(5)) == 5 and len(pl.palette(9)) == 9
    with pytest.raises(ValueError):
        pl.palette(0)
    with pytest.raises(ValueError):
        pl.palette(True)

    pl.use_style()
    assert matplotlib.rcParams["figure.dpi"] == 180
    fig, axes = pl.figure(1, 2)
    t_bot = pl.panel_label(axes[0], "(a)", x=0.04, y=0.07)
    t_rt = pl.panel_label(axes[1], "(b)", x=0.95, y=0.95)
    assert t_bot.get_va() == "bottom" and t_bot.get_ha() == "left"
    assert t_rt.get_ha() == "right" and t_rt.get_va() == "top"
    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    pl.slope_triangle(axes[0], 1.0, 1.0, -2.0, label="slope -2")
    with pytest.raises(ValueError):
        pl.slope_triangle(axes[0], -1.0, 1.0, 1.0)
    plt.close(fig)

    with pytest.raises(ValueError):
        pl.figure(1, 3)
    with pytest.raises(ValueError):
        pl.figure(True, 1)


def test_v1_1_1_second_pass_asymptotics_and_isolation():
    """Second-pass regression suite covering pure-NumPy subprocess isolation and extreme asymptotics."""
    import subprocess
    import sys

    # 1. Clean subprocess pure-NumPy core isolation
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, rheocomplex; "
                "assert 'scipy' not in sys.modules, 'scipy loaded eagerly'; "
                "assert 'matplotlib' not in sys.modules, 'matplotlib loaded eagerly'"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0

    # 2. Extreme oblate thin-disk limit: [eta]_0 -> 32 / (15 pi r) as r -> 0
    for r_disk in (1e-4, 1e-6):
        eta0_disk = ss.low_pe_viscosity(r_disk)
        assert eta0_disk == pytest.approx(32.0 / (15.0 * np.pi * r_disk), rel=2e-3)

    # 3. Stiff long-chain r2_fixed_angle (n * (1 - a) ~ O(1) with 1 - a < 1e-8) and array angles
    r2_stiff = co.r2_fixed_angle(1e9, valence_angle_deg=179.995)
    assert r2_stiff > 0.0
    eps = 2.0 * np.cos(0.5 * np.radians(179.995)) ** 2
    r2_expected = 1e9 * (2.0 - eps) / eps - 2.0 * (1.0 - eps) * (-np.expm1(1e9 * np.log1p(-eps))) / eps**2
    assert r2_stiff == pytest.approx(r2_expected, rel=1e-10)
    arr_ang = co.r2_fixed_angle(10, np.array([109.5, 180.0]))
    assert arr_ang.shape == (2,) and arr_ang[1] == pytest.approx(100.0)

    # 4. Large-kappa*a screened_coulomb (2 * kap * a > 1000) without exp overflow
    kap_salt = fo.kappa(0.1)
    a_big = 500e-9
    v0 = cl.screened_coulomb(2 * a_big + 2e-9, a_big, 0.03, kap_salt)
    v2 = cl.screened_coulomb(2 * a_big + 2e-9, a_big, 0.03, kap_salt, derivative=2)
    assert np.isfinite(v0) and v0 > 0 and np.isfinite(v2) and v2 > 0

    # 5. High-Pe planar_distribution convergence to Jeffery orbit density max = r / pi
    _, f_hi = jf.planar_distribution(1e5, 5.0)
    assert float(np.max(f_hi)) == pytest.approx(5.0 / np.pi, rel=1.5e-2)
    with pytest.raises(ValueError):
        jf.planar_distribution_spectral(-1.0, 2.0)

    # 6. Far-field disturbance_velocity without ambient-flow cancellation + near-contact hamaker_spheres
    E_ext = np.diag([1.0, -0.5, -0.5])
    u_far = ein.disturbance_velocity([[1e6, 0.0, 0.0]], E_ext, a=1.0)
    assert u_far[0, 0] == pytest.approx(-2.5 / (1e6) ** 2, rel=1e-9)
    v_near = fo.hamaker_spheres(1e-16, 1.0, 1e-20)
    assert np.isfinite(v_near) and v_near == pytest.approx(fo.hamaker_near(1e-16, 1.0, 1e-20), rel=1e-12)
    assert isinstance(fo.dlvo(2e-9, 100e-9, 1e-20, 0.03, 1e-3, model="pb"), float)

    # 7. Boundary-layer gaussian_profile at strong centre focusing and strong wall migration
    assert gp.gaussian_profile(0.5e-3, 1e-3, 1e7) == pytest.approx(2.0 * np.sqrt(1e7 / np.pi), rel=1e-5)
    assert gp.gaussian_profile(0.0, 1e-3, -1e6) == pytest.approx(2.0e6, rel=1e-4)

    # 8. Capillary tiny-Q bracket, crossover underflow safety, farris_viscosity, MFPT recurrence, and direct helpers
    dp_tiny, rw_tiny, app_tiny = sm.capillary_pressure_drop(1e-40, 1e-3, 0.02, lambda r: np.full_like(r, 1000.0))
    assert rw_tiny == pytest.approx(app_tiny, rel=1e-4) and dp_tiny > 0
    wc, gc = sm.crossover(np.array([1.0]), np.array([1e-30]), lo=1e-6, hi=1e32)
    assert wc == pytest.approx(1e30, rel=2e-2) and gc == pytest.approx(0.5, rel=2e-2)
    assert np.isnan(pk.farris_viscosity(1.0, 0.0))
    with pytest.raises(ValueError):
        pk.farris_viscosity(0.4, 1.2)
    assert float(rp.tube_survival(0.0, 2.0)[0]) == 1.0
    mfpt_big = bl.first_passage_time([0.2], Z_a=500.0, dilution=False)
    assert np.isfinite(mfpt_big[0]) and mfpt_big[0] > 0
    _, y_pb = ref.pb_plates_fd(2.0, 2000.0, n=500)
    assert np.isfinite(y_pb).all() and y_pb[-1] == pytest.approx(2.0)

    # Direct coverage of drops.drop_time / shape_rate and reference.spheroid_points / stokeslet
    assert dr.drop_time(1e-6, 1e-3, 0.02) == pytest.approx(5e-8)
    sr = dr.shape_rate(np.zeros((3, 3)), E_ext, p=1.0, lam_d=1.0)
    assert sr[0, 0] == pytest.approx(1.0)
    pts_s = ref.spheroid_points(2.0, 1.0, [0.0, 0.0, 1.0], 72)
    assert pts_s.shape == (72, 3) and np.allclose((pts_s[:, 0] ** 2 + pts_s[:, 1] ** 2) + (pts_s[:, 2] / 2.0) ** 2, 1.0)
    G_st = ref.stokeslet(np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 0.0, 0.0]]), eta=1.0)
    assert G_st.shape == (1, 1, 3, 3) and G_st[0, 0, 0, 0] == pytest.approx(2.0 / (8.0 * np.pi))


def test_v1_2_0_spheroid_flory_reptation_forces_and_validation():
    """Third-pass v1.2.0 regressions covering small/large Pe spheroids, scale-safe Flory, short-time reptation, and validation."""
    # C-C1 & C-H1: spheroid_stress extension_viscosity and shear_functions across |Pe| from 1e-16 to 1e8
    eta0_r5 = ss.low_pe_viscosity(5.0)
    for pe_tiny in (1e-8, 1e-12, 1e-16, -1e-12):
        assert ss.extension_viscosity(pe_tiny, 5.0) == pytest.approx(eta0_r5, rel=1e-9)
        eta_s, n1_s, n2_s, _ = ss.shear_functions(pe_tiny, 5.0)
        assert eta_s == pytest.approx(eta0_r5, rel=1e-9)
        assert n1_s > 0.0 and n2_s < 0.0
    lim_plus, lim_minus = ss.aligned_limits_extension(10.0)
    assert ss.extension_viscosity(1e7, 10.0) == pytest.approx(lim_plus, rel=1e-4)
    assert ss.extension_viscosity(-1e7, 10.0) == pytest.approx(lim_minus, rel=1e-4)

    # C-C2: coils.flory_expansion & flory_local_exponent across z in [1e-16, 1e300]
    assert co.flory_expansion(1e-16) - 1.0 == pytest.approx(0.5e-16, rel=1e-12)
    assert co.flory_local_exponent(1e-16) == pytest.approx(0.25e-16, rel=1e-12)
    assert co.flory_expansion(1e250) == pytest.approx(1e50, rel=1e-12)
    assert co.flory_local_exponent(1e250) == pytest.approx(0.1, rel=1e-12)

    # C-H2..C-M4: chains.shear_startup, forces.pb_sphere_integral, reptation.tube_survival, einstein_error, phi_from_viscosity, drops, star_viscosity
    s12, n1 = ch.shear_startup(1e-9, 2.0, lam=1.0)
    assert s12 == pytest.approx(2e-9, rel=1e-12)
    assert n1 == pytest.approx(4.0e-18, rel=1e-12)
    assert fo.pb_pressure(1e-6, 10.0) > 0.0
    assert float(fo.pb_sphere_integral(1e-5, 5.0)) > 0.0
    s_short = 1e-10
    assert float(rp.tube_survival(s_short, 1.0)[0]) == pytest.approx(1.0 - 4.0 * np.sqrt(s_short) / (np.pi ** 1.5), rel=1e-14)
    assert ein.einstein_error(1e-10, k2=6.2) == pytest.approx(6.2e-20, rel=1e-12)
    assert hs.phi_from_viscosity(1.0 + 1e-15) == pytest.approx(1e-15 / 2.5, rel=1e-12)
    s11_hi, s12_hi = dr.steady_shape_shear(1e200, 1.0)
    assert np.isfinite(s11_hi) and s11_hi == pytest.approx(0.5, rel=1e-12)
    assert s12_hi == pytest.approx(0.5 / (1e200 * dr.relaxation_factor(1.0)), rel=1e-12)
    eta_star, j_star, _ = bl.star_viscosity(100.0, dilution=False)
    assert np.isfinite(eta_star) and np.isfinite(j_star) and j_star > 0.0
    with pytest.raises(ValueError):
        bl.first_passage_time([1.0], Z_a=500.0, dilution=False)
    with pytest.raises(TypeError):
        ss.resistance_functions(True)
    with pytest.raises(ValueError):
        fo.kappa(1e-3, T=-10.0)
    with pytest.raises(ValueError):
        tp.arrhenius_shift(-300.0, 373.0, 5e4)
