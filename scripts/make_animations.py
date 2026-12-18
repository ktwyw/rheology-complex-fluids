"""Generate three synchronized physics animations (GIFs) for the README and book intro,
powered directly by rheocomplex solvers and the Josey et al. (2024) colormap.

Outputs (written to docs/images/):
    tube_reptation_escape.gif   Hero (Part III, Ch. 13-14): entangled polymer chain (Z = 20)
                                slithering out of its confining tube with surviving stress-bearing
                                core mu(t), synchronized with monodisperse reptation vs binary
                                double-reptation stress relaxation G(t)/G_N^0.
    jeffery_orbit_stress.gif    Part I (Ch. 3-4): prolate spheroid (r = 6) tumbling through
                                Jeffery orbits in simple shear vs periodic single-particle stress
                                spikes and 3D Brownian start-up damping (OrientationSolver).
    thixotropic_gel_yield.gif   Part II (Ch. 10): fractal cluster-cluster colloidal gel network
                                rupturing and re-bridging across an up/down shear-rate ramp vs
                                the resulting material thixotropic yield-stress hysteresis loop.

Run from the repository root:
    python scripts/make_animations.py
"""

from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Ellipse
from PIL import Image

from rheocomplex import blends as bl
from rheocomplex import flocs as fl
from rheocomplex import jeffery as jf
from rheocomplex import reptation as rp
from rheocomplex import spheroid_stress as ss
from rheocomplex.plotting import COLORS, JOSEY_CMAP, use_style

OUT_DIR = ROOT / "docs" / "images"


def _fig_to_pil(fig) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(rgba[:, :, :3].copy(), mode="RGB")


def _save_gif(
    frames: list[Image.Image],
    path: pathlib.Path,
    duration_ms: int = 85,
    start_hold: int = 6,
    end_hold: int = 18,
    colors: int = 128,
) -> None:
    """Save crisp, speckle-free scientific GIF with guaranteed pure-white (#ffffff) background."""
    all_frames = [frames[0]] * start_hold + frames + [frames[-1]] * end_hold
    sample_idx = np.linspace(0, len(frames) - 1, min(12, len(frames)), dtype=int)
    w, h = frames[0].size
    strip = Image.new("RGB", (w, h * len(sample_idx)))
    for k, idx in enumerate(sample_idx):
        strip.paste(frames[int(idx)], (0, k * h))
    master_pal = strip.quantize(colors=colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    quantized = [f.quantize(palette=master_pal, dither=Image.Dither.NONE) for f in all_frames]
    # Pin the exact palette index used by pure-white background pixels to #ffffff
    pal = list(quantized[0].getpalette())
    bg_idx = quantized[0].getpixel((0, 0))
    pal[3 * bg_idx : 3 * bg_idx + 3] = [255, 255, 255]
    for q in quantized:
        q.putpalette(pal)
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e3:.0f} kB, {len(all_frames)} frames)")


# ---------------------------------------------------------------------------
# 1. Hero GIF: Tube reptation escape & double-reptation relaxation (Part III, Ch. 13-14)
# ---------------------------------------------------------------------------
def make_tube_reptation_escape() -> None:
    use_style()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.dpi": 130,
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
    })

    tau_d = 1.0
    t_grid = np.geomspace(1.2e-3, 2.6, 360)
    mu_mono = rp.tube_survival(t_grid, tau_d=tau_d, terms=200)
    mu_mode1 = (8.0 / math.pi**2) * np.exp(-t_grid / tau_d)

    # Binary entangled blend (35% long chains tau=1.0, 65% short chains tau=0.06) via Ch. 14
    w_bin = np.array([0.65, 0.35])
    t_bin = np.array([0.06, 1.00])
    mu_double = bl.relaxation_series_kernel(t_grid, w_bin, t_bin, rule="double")
    mu_linear = bl.relaxation_series_kernel(t_grid, w_bin, t_bin, rule="linear")

    # Smooth curvilinear tube centerline in 2D: s in [0, 1]
    s_fine = np.linspace(0.0, 1.0, 240)
    tx = -0.82 + 1.64 * s_fine + 0.08 * np.sin(2.0 * math.pi * s_fine)
    ty = 0.14 + 0.40 * np.sin(1.45 * math.pi * (s_fine - 0.08)) + 0.14 * np.cos(3.1 * math.pi * s_fine)
    # Unit normal along tube centerline for corridor walls
    dx = np.gradient(tx)
    dy = np.gradient(ty)
    dn = np.hypot(dx, dy)
    nx, ny = -dy / dn, dx / dn
    r_tube = 0.085

    # Fixed topological entanglement pins just outside the tube walls
    rng = np.random.default_rng(1314)
    pin_s = np.linspace(0.05, 0.95, 22)
    pin_side = np.where(np.arange(pin_s.size) % 2 == 0, 1.0, -1.0)
    pin_x = np.interp(pin_s, s_fine, tx) + pin_side * (r_tube + 0.042) * np.interp(pin_s, s_fine, nx)
    pin_y = np.interp(pin_s, s_fine, ty) + pin_side * (r_tube + 0.042) * np.interp(pin_s, s_fine, ny)
    # Additional background matrix obstacles in open regions (avoiding lower-left pill box y < -0.40)
    bg_pts = []
    while len(bg_pts) < 34:
        px = rng.uniform(-1.12, 1.12)
        py = rng.uniform(-0.34, 0.84)
        d_min = float(np.min(np.hypot(tx - px, ty - py)))
        if d_min > r_tube + 0.11 and not (px < 0.28 and py > 0.40):
            bg_pts.append((px, py))
    bg_pts_arr = np.array(bg_pts)

    # Pre-generate smooth escaped coil tails emerging from left (s=0) and right (s=1) tube ends
    n_tail = 65
    ang_l = math.atan2(ty[0] - ty[3], tx[0] - tx[3]) + np.cumsum(rng.normal(0.03, 0.36, size=n_tail))
    ang_r = math.atan2(ty[-1] - ty[-4], tx[-1] - tx[-4]) + np.cumsum(rng.normal(-0.04, 0.36, size=n_tail))
    step_len = 0.017
    tail_lx = tx[0] + np.cumsum(step_len * np.cos(ang_l))
    tail_ly = np.clip(ty[0] + np.cumsum(step_len * np.sin(ang_l)), -0.32, 0.80)
    tail_rx = tx[-1] + np.cumsum(step_len * np.cos(ang_r))
    tail_ry = np.clip(ty[-1] + np.cumsum(step_len * np.sin(ang_r)), -0.32, 0.80)

    n_frames = 60
    f_indices = np.unique(np.round(np.linspace(0, t_grid.size - 1, n_frames)).astype(int))

    frames: list[Image.Image] = []
    for k_f, idx in enumerate(f_indices):
        ti = float(t_grid[idx])
        mu_i = float(mu_mono[idx])
        mu_d = float(mu_double[idx])

        # Surviving tube interval [s_lo, s_hi] of width mu_i with gentle curvilinear back-and-forth drift
        esc = 1.0 - mu_i
        drift = 0.16 * esc * math.sin(0.26 * k_f)
        s_lo = float(np.clip(0.5 * esc + drift, 0.0, 1.0))
        s_hi = float(np.clip(s_lo + mu_i, s_lo, 1.0))

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[1.05, 1.08], wspace=0.25, left=0.06, right=0.97, top=0.84, bottom=0.15)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: Confining tube, surviving core, and escaped chain ends
        poly_x = np.concatenate([tx + r_tube * nx, (tx - r_tube * nx)[::-1]])
        poly_y = np.concatenate([ty + r_tube * ny, (ty - r_tube * ny)[::-1]])
        ax.fill(poly_x, poly_y, color=COLORS["ice"], alpha=0.85, zorder=1)
        ax.plot(tx + r_tube * nx, ty + r_tube * ny, "--", color=COLORS["cerulean"], lw=1.0, alpha=0.75, zorder=2)
        ax.plot(tx - r_tube * ny * 0 - r_tube * nx, ty - r_tube * ny, "--", color=COLORS["cerulean"], lw=1.0, alpha=0.75, zorder=2)

        # Entanglement obstacles
        ax.scatter(bg_pts_arr[:, 0], bg_pts_arr[:, 1], s=14, color=COLORS["sky"], alpha=0.65, zorder=2)
        ax.scatter(pin_x, pin_y, s=22, color=COLORS["plum"], edgecolor="white", lw=0.4, zorder=3, label="entanglement obstacles")

        # Surviving tube core [s_lo, s_hi]
        core_mask = (s_fine >= s_lo) & (s_fine <= s_hi)
        if np.count_nonzero(core_mask) >= 2:
            cx_core = tx[core_mask]
            cy_core = ty[core_mask]
            nx_core = nx[core_mask]
            ny_core = ny[core_mask]
            core_px = np.concatenate([cx_core + 0.72 * r_tube * nx_core, (cx_core - 0.72 * r_tube * nx_core)[::-1]])
            core_py = np.concatenate([cy_core + 0.72 * r_tube * ny_core, (cy_core - 0.72 * r_tube * ny_core)[::-1]])
            ax.fill(core_px, core_py, color=COLORS["peach"], alpha=0.85, zorder=3)
            # Wiggling reptating chain inside surviving core
            wiggle = 0.024 * np.sin(24.0 * math.pi * s_fine[core_mask] + 0.55 * k_f)
            ax.plot(
                cx_core + wiggle * nx_core,
                cy_core + wiggle * ny_core,
                "-",
                color=COLORS["crimson"],
                lw=2.6,
                zorder=5,
                label=r"surviving tube core $\mu(t)$",
            )
        else:
            ax.plot([], [], "-", color=COLORS["crimson"], lw=2.6, label=r"surviving tube core $\mu(t)$")

        # Escaped relaxed chain segments (inside vacated tube ends + emerging fresh random coils)
        left_vac = s_fine <= s_lo
        right_vac = s_fine >= s_hi
        wiggle_all = 0.026 * np.sin(22.0 * math.pi * s_fine + 0.55 * k_f)
        if np.count_nonzero(left_vac) >= 2:
            ax.plot(
                tx[left_vac] + wiggle_all[left_vac] * nx[left_vac],
                ty[left_vac] + wiggle_all[left_vac] * ny[left_vac],
                "-",
                color=COLORS["cobalt"],
                lw=1.9,
                zorder=4,
            )
        if np.count_nonzero(right_vac) >= 2:
            ax.plot(
                tx[right_vac] + wiggle_all[right_vac] * nx[right_vac],
                ty[right_vac] + wiggle_all[right_vac] * ny[right_vac],
                "-",
                color=COLORS["cobalt"],
                lw=1.9,
                zorder=4,
            )

        n_l = int(round(min(1.0, s_lo * 1.35) * (n_tail - 1)))
        n_r = int(round(min(1.0, (1.0 - s_hi) * 1.35) * (n_tail - 1)))
        if n_l >= 1:
            ax.plot(
                np.concatenate(([tx[0]], tail_lx[:n_l])),
                np.concatenate(([ty[0]], tail_ly[:n_l])),
                "-",
                color=COLORS["cobalt"],
                lw=1.9,
                zorder=5,
                label="escaped relaxed ends",
            )
        elif n_r >= 1:
            ax.plot([], [], "-", color=COLORS["cobalt"], lw=1.9, label="escaped relaxed ends")
        else:
            ax.plot([], [], "-", color=COLORS["cobalt"], lw=1.9, label="escaped relaxed ends")
        if n_r >= 1:
            ax.plot(
                np.concatenate(([tx[-1]], tail_rx[:n_r])),
                np.concatenate(([ty[-1]], tail_ry[:n_r])),
                "-",
                color=COLORS["cobalt"],
                lw=1.9,
                zorder=5,
            )

        pill_c = COLORS["crimson"] if mu_i > 0.25 else COLORS["cobalt"]
        ax.text(
            0.03,
            0.04,
            f"$t / \\tau_d = {ti:5.3f}$  |  unvisited core $\\mu(t) = {100.0 * mu_i:4.1f}\\%$",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.6,
            color=pill_c,
            bbox={"boxstyle": "round,pad=0.28", "facecolor": "white", "edgecolor": pill_c, "alpha": 0.94, "lw": 0.9},
        )
        ax.set(
            title="Reptation out of the confining tube (Ch. 13)",
            xlim=(-1.18, 1.18),
            ylim=(-0.56, 0.92),
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=7.3, framealpha=0.92)
        ax.text(0.96, 0.95, "(a)", transform=ax.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        # ---- Right panel: Stress relaxation modulus G(t) / G_N^0
        bx.semilogx(t_grid, mu_mode1, ":", color="0.55", lw=1.1, label=r"first mode $(8/\pi^2)e^{-t/\tau_d}$")
        bx.semilogx(t_grid, mu_linear, "--", color=COLORS["plum"], lw=1.1, alpha=0.75, label="35/65 blend, linear rule")
        bx.semilogx(t_grid, mu_mono, "-", color=COLORS["crimson"], lw=0.7, alpha=0.20)
        bx.semilogx(t_grid, mu_double, "-", color=COLORS["cobalt"], lw=0.7, alpha=0.20)

        bx.semilogx(t_grid[: idx + 1], mu_mono[: idx + 1], "-", color=COLORS["crimson"], lw=2.1, label=r"monodisperse $\mu(t)$ (Ch. 13)")
        bx.semilogx(t_grid[: idx + 1], mu_double[: idx + 1], "-", color=COLORS["cobalt"], lw=2.1, label=r"35/65 blend, double reptation (Ch. 14)")
        bx.fill_between(t_grid[: idx + 1], mu_double[: idx + 1], mu_mono[: idx + 1], color=COLORS["sky"], alpha=0.32)

        bx.plot(ti, mu_i, "o", color=COLORS["crimson"], ms=6.0, zorder=6)
        bx.plot(ti, mu_d, "s", color=COLORS["cobalt"], ms=5.5, mfc="white", mew=1.6, zorder=6)

        bx.text(
            0.03,
            0.05,
            f"mono $G/G_N^0 = {mu_i:.2f}$\ndouble rept. $= {mu_d:.2f}$",
            transform=bx.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.5,
            color=COLORS["indigo"],
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": COLORS["indigo"], "alpha": 0.94, "lw": 0.9},
        )
        bx.set(
            title="Tube survival & constraint release (Ch. 13–14)",
            xlabel=r"reduced time $t / \tau_d$",
            ylabel=r"relaxation modulus $G(t) / G_N^0$",
            xlim=(1.2e-3, 2.6),
            ylim=(-0.04, 1.15),
        )
        bx.legend(loc="upper right", fontsize=7.1)
        bx.text(0.04, 0.96, "(b)", transform=bx.transAxes, ha="left", va="top", fontweight="bold", fontsize=9.5)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "tube_reptation_escape.gif", duration_ms=82, start_hold=6, end_hold=20, colors=128)


# ---------------------------------------------------------------------------
# 2. Motion GIF 1: Jeffery orbit tumbling & Brownian stress damping (Part I, Ch. 3-4)
# ---------------------------------------------------------------------------
def make_jeffery_orbit_stress() -> None:
    use_style()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.dpi": 130,
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
    })

    r_asp = 6.0
    Pe_rot = 15.0
    T_strain = float(jf.period(r_asp, 1.0))  # ~38.75 strain units per full turn
    gamma_end = 1.5 * T_strain
    gamma_grid = np.linspace(0.0, gamma_end, 361)

    # Exact planar Jeffery orbit starting along gradient axis (phi = 0)
    phi_orb = jf.phi_planar(gamma_grid, r_asp, 1.0, phi0=0.0)
    A_c, B_c, C_c, _F_c = ss.stress_coefficients(r_asp)
    # Hydrodynamic intrinsic viscosity contribution of a single planar rod at angle phi from y-axis:
    # e = (sin phi, cos phi, 0), E_12 = 1/2 -> [eta]_hyd(phi) = 4 A sin^2(phi) cos^2(phi) + 2 B + C
    eta_orb = 4.0 * A_c * (np.sin(phi_orb) ** 2) * (np.cos(phi_orb) ** 2) + 2.0 * B_c + C_c

    # 3D Brownian start-up from isotropic distribution at Pe_r = 15 via Ch. 4 OrientationSolver
    solver = ss.OrientationSolver(lmax=18)
    L_sh = np.zeros((3, 3))
    L_sh[0, 1] = Pe_rot
    E_sh = 0.5 * (L_sh + L_sh.T)
    t_rot = gamma_grid / Pe_rot  # time in units of 1 / D_r
    f_iso = np.full(solver.w.size, 1.0 / (4.0 * math.pi))
    f_hist = solver.evolve(f_iso, L_sh, r_asp, t_rot)
    eta_brown = np.empty_like(gamma_grid)
    for k in range(gamma_grid.size):
        m2, m4 = ss.moments(solver.e, solver.w, f_hist[k])
        sig_p, _ = ss.particle_stress(E_sh, m2, m4, r_asp)
        eta_brown[k] = sig_p[0, 1] / Pe_rot

    # Steady planar Brownian orientation lobe for visual background overlay in (a)
    p_dist, f_dist = jf.planar_distribution(Pe_rot, r_asp, n=360)
    p_full = np.concatenate([p_dist, p_dist + math.pi])
    f_full = np.concatenate([f_dist, f_dist])
    r_lobe = 0.22 + 0.55 * (f_full / f_full.max())
    lobe_x = r_lobe * np.sin(p_full)
    lobe_y = r_lobe * np.cos(p_full)

    eta_min, eta_max = float(eta_orb.min()), float(eta_orb.max())

    n_frames = 60
    f_indices = np.linspace(0, gamma_grid.size - 1, n_frames, dtype=int)

    frames: list[Image.Image] = []
    y_arrows = np.array([-0.78, -0.42, 0.42, 0.78])

    for idx in f_indices:
        gam = float(gamma_grid[idx])
        ph = float(phi_orb[idx])
        eo = float(eta_orb[idx])
        eb = float(eta_brown[idx])

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[0.95, 1.22], wspace=0.25, left=0.06, right=0.97, top=0.84, bottom=0.15)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: Tumbling spheroid & Brownian orientation lobe
        ax.axhline(0.0, color="0.82", lw=0.8, zorder=1)
        ax.axvline(0.0, color="0.82", lw=0.8, zorder=1)
        for ya in y_arrows:
            u_len = 0.75 * ya
            ax.annotate(
                "",
                xy=(0.5 * u_len, ya),
                xytext=(-0.5 * u_len, ya),
                arrowprops={"arrowstyle": "->", "color": COLORS["cerulean"], "lw": 1.1, "alpha": 0.65},
            )

        # Steady Brownian orientation lobe (phi measured from y-axis clockwise toward +x)
        ax.fill(lobe_x, lobe_y, color=COLORS["ice"], alpha=0.75, zorder=2)
        ax.plot(lobe_x, lobe_y, "--", color=COLORS["cobalt"], lw=1.1, zorder=3, label=r"Brownian lobe ($\mathrm{Pe}=15$)")

        # Unit tip trajectory circle
        th_c = np.linspace(0.0, 2.0 * math.pi, 200)
        ax.plot(0.76 * np.cos(th_c), 0.76 * np.sin(th_c), ":", color="0.70", lw=0.8, zorder=2)

        # Spheroid colored by normalized instantaneous stresslet
        stress_norm = 0.52 + 0.46 * (eo - eta_min) / max(eta_max - eta_min, 1e-9)
        rod_rgba = JOSEY_CMAP(stress_norm)
        # Angle from +x axis in degrees: e = (sin ph, cos ph) -> atan2(cos ph, sin ph) = 90 - deg(ph)
        ang_deg = 90.0 - math.degrees(ph)
        ell = Ellipse(
            (0.0, 0.0),
            width=1.52,
            height=1.52 / r_asp,
            angle=ang_deg,
            facecolor=rod_rgba,
            edgecolor="#221824",
            lw=1.4,
            zorder=5,
            label=f"spheroid ($r = {r_asp:g}$)",
        )
        ax.add_patch(ell)
        # Axis director dots at ends so 180-deg flip is unmistakable
        tip_x, tip_y = 0.76 * math.sin(ph), 0.76 * math.cos(ph)
        ax.plot([tip_x], [tip_y], "o", color=COLORS["crimson"], ms=5.0, mec="white", mew=0.7, zorder=6)
        ax.plot([-tip_x], [-tip_y], "o", color=COLORS["indigo"], ms=4.2, mec="white", mew=0.6, zorder=6)

        deg_mod = math.degrees(ph) % 180.0
        if 68.0 <= deg_mod <= 112.0:
            state_lbl = "flow-aligned dwell"
            pill_c = COLORS["cobalt"]
        elif deg_mod < 22.0 or deg_mod > 158.0:
            state_lbl = "cross-stream flip"
            pill_c = COLORS["plum"]
        else:
            state_lbl = "45°/135° peak stress"
            pill_c = COLORS["crimson"]
        ax.text(
            0.50,
            0.03,
            f"$\\phi = {deg_mod:5.1f}^\\circ$ — {state_lbl}",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.4,
            color=pill_c,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": pill_c, "alpha": 0.94, "lw": 0.9},
        )
        ax.set(
            title=r"Jeffery tumbling in simple shear ($r = 6$)",
            xlim=(-1.12, 1.12),
            ylim=(-1.15, 1.15),
            aspect="equal",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
        ax.text(0.96, 0.96, "(a)", transform=ax.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        # ---- Right panel: Periodic Jeffery stress spikes vs Brownian damped overshoot
        bx.axhline(2.5, color="0.55", ls=":", lw=1.0, label="Einstein sphere ($2.5$)")
        bx.plot(gamma_grid / T_strain, eta_orb, "-", color=COLORS["crimson"], lw=0.7, alpha=0.20)
        bx.plot(gamma_grid / T_strain, eta_brown, "-", color=COLORS["cobalt"], lw=0.7, alpha=0.20)

        bx.plot(
            gamma_grid[: idx + 1] / T_strain,
            eta_orb[: idx + 1],
            "-",
            color=COLORS["crimson"],
            lw=1.8,
            label=r"non-Brownian orbit ($\mathrm{Pe}\to\infty$)",
        )
        bx.plot(
            gamma_grid[: idx + 1] / T_strain,
            eta_brown[: idx + 1],
            "-",
            color=COLORS["cobalt"],
            lw=2.2,
            label=r"3D Brownian ensemble ($\mathrm{Pe}=15$)",
        )
        bx.plot(gam / T_strain, eo, "o", color=COLORS["crimson"], ms=5.8, zorder=6)
        bx.plot(gam / T_strain, eb, "s", color=COLORS["cobalt"], ms=5.5, mfc="white", mew=1.6, zorder=6)

        bx.text(
            0.97,
            0.04,
            f"strain $\\gamma = {gam:4.1f}$ ($t/T = {gam / T_strain:.2f}$)\n"
            f"orbit $[\\eta] = {eo:5.2f}$ | 3D $[\\eta]^+ = {eb:4.2f}$",
            transform=bx.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.3,
            color=COLORS["indigo"],
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": COLORS["indigo"], "alpha": 0.94, "lw": 0.9},
        )
        bx.set(
            title="Orbit flip spikes vs Brownian phase damping (Ch. 3–4)",
            xlabel=r"elapsed Jeffery periods $t / T$ ($\gamma / 38.7$)",
            ylabel=r"intrinsic viscosity $[\eta]$",
            xlim=(0.0, 1.5),
            ylim=(-0.3, 12.6),
        )
        bx.legend(loc="upper right", fontsize=7.2)
        bx.text(0.04, 0.95, "(b)", transform=bx.transAxes, ha="left", va="top", fontweight="bold", fontsize=9.5)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "jeffery_orbit_stress.gif", duration_ms=82, start_hold=6, end_hold=20, colors=128)


# ---------------------------------------------------------------------------
# 3. Motion GIF 2: Thixotropic fractal gel rupture & yield loop (Part II, Ch. 10)
# ---------------------------------------------------------------------------
def make_thixotropic_gel_yield() -> None:
    use_style()
    plt.rcParams.update({
        "figure.constrained_layout.use": False,
        "figure.dpi": 130,
        "font.size": 8.8,
        "axes.labelsize": 9.3,
        "axes.titlesize": 9.5,
    })

    # Real 3D cluster-cluster fractal network from Ch. 10 (flocs.cluster_cluster_aggregation)
    rng = np.random.default_rng(1010)
    cca = fl.cluster_cluster_aggregation(N=200, phi=0.04, seed=1010, stop_clusters=1)
    pts3 = cca["clusters"][0].astype(float)
    pts3 = pts3 - np.mean(pts3, axis=0)
    pts2 = pts3[:, :2]
    span = max(np.ptp(pts2[:, 0]), np.ptp(pts2[:, 1]), 1.0)
    pts2 = 1.72 * (pts2 - 0.5 * (pts2.max(axis=0) + pts2.min(axis=0))) / span

    # Nearest-neighbor bonds from 3D lattice coordinates (Manhattan/Euclidean <= 1.75 lattice units)
    diff3 = pts3[:, None, :] - pts3[None, :, :]
    dist3 = np.linalg.norm(diff3, axis=-1)
    i_b, j_b = np.where((np.triu(dist3, 1) > 0.1) & (np.triu(dist3, 1) <= 1.85))
    n_bonds = i_b.size
    # Assign deterministic bond strength threshold in [0.06, 0.98] (inter-floc bridges break first)
    bond_center = 0.5 * (pts2[i_b] + pts2[j_b])
    radial_rank = np.argsort(np.argsort(np.linalg.norm(bond_center, axis=1))) / max(n_bonds - 1, 1)
    bond_thresh = 0.10 + 0.86 * (0.65 * radial_rank + 0.35 * rng.random(n_bonds))

    # Up-and-down logarithmic shear-rate sweep through Ch. 10 structure-kinetics ODE
    sy, eta_inf, eta_l = 10.0, 0.12, 22.0
    kb, kd = 0.055, 0.22
    t_half = 24.0
    t_grid = np.linspace(0.0, 2.0 * t_half, 481)
    r_min, r_max = 0.03, 120.0

    def rate_fn(t: float) -> float:
        u = 1.0 - abs(t - t_half) / t_half
        return r_min * ((r_max / r_min) ** max(0.0, min(1.0, u)))

    rates_t = np.array([rate_fn(float(ti)) for ti in t_grid])
    lam_t = fl.evolve_structure(t_grid, rate_fn, lam0=1.0, k_build=kb, k_break=kd)
    sig_t = fl.structure_stress(rates_t, lam_t, sy, eta_inf, eta_l)
    rate_eq = np.geomspace(r_min, r_max, 240)
    sig_eq = fl.steady_flow_curve(rate_eq, sy, eta_inf, eta_l, kb, kd)

    i_mid = t_grid.size // 2
    n_frames = 62
    f_indices = np.linspace(0, t_grid.size - 1, n_frames, dtype=int)

    frames: list[Image.Image] = []
    for f_k, idx in enumerate(f_indices):
        lam_i = float(lam_t[idx])
        rate_i = float(rates_t[idx])
        sig_i = float(sig_t[idx])

        fig = plt.figure(figsize=(8.4, 3.65))
        gs = GridSpec(1, 2, width_ratios=[0.96, 1.18], wspace=0.25, left=0.06, right=0.97, top=0.84, bottom=0.15)
        ax = fig.add_subplot(gs[0])
        bx = fig.add_subplot(gs[1])

        # ---- Left panel: Percolated fractal network vs shear-ruptured flocs
        # Subtle affine shear displacement when fluidized (1 - lam_i)
        shear_disp = 0.24 * (1.0 - lam_i) * math.sin(0.22 * f_k)
        cur_pts = pts2.copy()
        cur_pts[:, 0] = pts2[:, 0] + shear_disp * pts2[:, 1]

        intact = bond_thresh <= lam_i
        if np.any(~intact):
            seg_broken = np.stack([cur_pts[i_b[~intact]], cur_pts[j_b[~intact]]], axis=1)
            ax.add_collection(LineCollection(seg_broken, colors=COLORS["sky"], linewidths=0.7, linestyles=":", alpha=0.55, zorder=2))
        if np.any(intact):
            seg_intact = np.stack([cur_pts[i_b[intact]], cur_pts[j_b[intact]]], axis=1)
            ax.add_collection(LineCollection(seg_intact, colors=COLORS["crimson"], linewidths=1.55, alpha=0.90, zorder=3))

        # Color particles by whether they participate in at least one intact bond
        deg_intact = np.zeros(pts2.shape[0], dtype=int)
        np.add.at(deg_intact, i_b[intact], 1)
        np.add.at(deg_intact, j_b[intact], 1)
        bonded_mask = deg_intact > 0

        if np.any(~bonded_mask):
            ax.scatter(
                cur_pts[~bonded_mask, 0],
                cur_pts[~bonded_mask, 1],
                s=20,
                color=COLORS["cobalt"],
                edgecolor="white",
                lw=0.35,
                zorder=4,
                label="fluidized flocs",
            )
        else:
            ax.scatter([], [], s=20, color=COLORS["cobalt"], label="fluidized flocs")

        if np.any(bonded_mask):
            ax.scatter(
                cur_pts[bonded_mask, 0],
                cur_pts[bonded_mask, 1],
                s=23,
                color=COLORS["crimson"],
                edgecolor="white",
                lw=0.35,
                zorder=5,
                label="load-bearing gel",
            )
        else:
            ax.scatter([], [], s=23, color=COLORS["crimson"], label="load-bearing gel")

        phase_txt = "shear breakdown" if idx <= i_mid else "restoration"
        pill_c = COLORS["crimson"] if lam_i >= 0.5 else COLORS["cobalt"]
        ax.text(
            0.50,
            0.03,
            f"structure $\\lambda = {lam_i:.2f}$ ({phase_txt})",
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            fontsize=7.5,
            color=pill_c,
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": pill_c, "alpha": 0.94, "lw": 0.9},
        )
        ax.set(
            title="Cluster–cluster fractal gel ($D \\approx 1.8$, Ch. 10)",
            xlim=(-1.22, 1.22),
            ylim=(-1.25, 1.18),
            aspect="equal",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        ax.legend(loc="upper left", fontsize=7.2, framealpha=0.92)
        ax.text(0.96, 0.96, "(a)", transform=ax.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        # ---- Right panel: Thixotropic yield-stress hysteresis loop
        bx.loglog(rate_eq, sig_eq, ":", color="0.50", lw=1.2, label=r"steady curve $\sigma_e(\dot\gamma)$")
        bx.axhline(sy, color=COLORS["plum"], ls="--", lw=0.9, alpha=0.65, label=rf"static yield $\sigma_y = {sy:g}$ Pa")
        bx.loglog(rates_t, sig_t, "-", color=COLORS["crimson"], lw=0.7, alpha=0.18)

        if idx <= i_mid:
            bx.loglog(rates_t[: idx + 1], sig_t[: idx + 1], "-", color=COLORS["crimson"], lw=2.1, label="up-ramp (gel rupture)")
            bx.loglog([], [], "--", color=COLORS["cobalt"], lw=2.1, label="down-ramp (re-bridging)")
        else:
            bx.loglog(rates_t[: i_mid + 1], sig_t[: i_mid + 1], "-", color=COLORS["crimson"], lw=2.1, label="up-ramp (gel rupture)")
            bx.loglog(rates_t[i_mid : idx + 1], sig_t[i_mid : idx + 1], "--", color=COLORS["cobalt"], lw=2.1, label="down-ramp (re-bridging)")
            r_dn = rates_t[i_mid : idx + 1][::-1]
            s_dn = sig_t[i_mid : idx + 1][::-1]
            s_up = np.interp(np.log(r_dn), np.log(rates_t[: i_mid + 1]), sig_t[: i_mid + 1])
            bx.fill_between(r_dn, s_dn, s_up, color=COLORS["peach"], alpha=0.55, zorder=1)

        mk_col = COLORS["crimson"] if idx <= i_mid else COLORS["cobalt"]
        bx.plot(rate_i, sig_i, "o", color=mk_col, ms=6.0, mfc="white" if idx > i_mid else mk_col, mew=1.6, zorder=6)

        bx.text(
            0.97,
            0.05,
            f"$\\dot\\gamma = {rate_i:6.2f}$ s$^{{-1}}$\n$\\sigma = {sig_i:5.2f}$ Pa  |  $\\lambda = {lam_i:.2f}$",
            transform=bx.transAxes,
            ha="right",
            va="bottom",
            fontsize=7.4,
            color=mk_col,
            bbox={"boxstyle": "round,pad=0.26", "facecolor": "white", "edgecolor": mk_col, "alpha": 0.94, "lw": 0.9},
        )
        bx.set(
            title="Thixotropic breakdown & yield hysteresis (Ch. 10)",
            xlabel=r"shear rate $\dot\gamma$ (s$^{-1}$)",
            ylabel=r"shear stress $\sigma$ (Pa)",
            xlim=(r_min, r_max * 1.15),
            ylim=(1.5, 55.0),
        )
        bx.legend(loc="upper left", fontsize=7.1)
        bx.text(0.96, 0.95, "(b)", transform=bx.transAxes, ha="right", va="top", fontweight="bold", fontsize=9.5)

        frames.append(_fig_to_pil(fig))
        plt.close(fig)

    _save_gif(frames, OUT_DIR / "thixotropic_gel_yield.gif", duration_ms=82, start_hold=6, end_hold=20, colors=128)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    make_tube_reptation_escape()
    make_jeffery_orbit_stress()
    make_thixotropic_gel_yield()


if __name__ == "__main__":
    main()
