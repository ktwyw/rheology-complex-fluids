# Changelog

## 1.2.0 (2026-12-20)

Third-pass numerical precision, visual typography, MyST equation/sidebar layout, and Macosko Companion trilogy alignment release.

- **Core numerical stability & domain validation (`rheocomplex`):**
  - *Spheroid orientation & stress (`spheroid_stress`):* separated odd and even low $\mathrm{Pe}$ Galerkin perturbation modes and subtracted the isotropic $\tfrac13\mathbf I$ analytically so $[\eta]$ and $[N_1], [N_2]$ suffer zero quadrature cancellation down to $\lvert\mathrm{Pe}\rvert = 10^{-150}$, and added a 9-term small $\mathrm{Pe}$ series plus boundary-layer Gauss–Legendre mappings in `extension_distribution_moments` / `extension_viscosity` so high $\lvert\mathrm{Pe}\rvert$ extension converges monotonically to `aligned_limits_extension(r)`.
  - *Polymer coils, chains, reptation & stars (`coils`, `chains`, `reptation`, `blends`):* introduced scale-safe Newton iterations (using $\delta = \alpha - 1$ for $z \le 1$ and $u = \alpha z^{-1/5}$ for $z > 1$ ) and subtraction-free `flory_local_exponent` up to $z = 10^{300}$; cancellation- and overflow-free `chains.shear_startup` and `_phi1`; exact short-time Poisson image limit $1 - 4\sqrt{t/\tau_d}/\pi^{3/2}$ for $t/\tau_d \le 0.05$ in `reptation.tube_survival`; and normalized moment accumulation + 700 $k_BT$ barrier guard in `blends.star_viscosity` / `first_passage_time`.
  - *Suspensions, drops, forces & shared validation (`_validation`, `einstein`, `forces`, `hardspheres`, `colloids`, `drops`, `temperature`, `sample`, `plotting`):* added `rheocomplex._validation` (`as_real_float`, `as_int_param`, `as_real_array`), rewrote `forces.pb_pressure` / `pb_sphere_integral` via $4\sinh^2(y_m/2)$, eliminated small $\phi$ / near-unity cancellation in `einstein.einstein_error`, `hardspheres.phi_from_viscosity`, and `colloids.barker_henderson_diameter`, routed `drops.steady_shape_shear` through `_maxwell_kernels`, accelerated `sample.moduli` and `capillary_pressure_drop`, and pinned pure-white Matplotlib canvas facecolors in `plotting`.
- **Figures, notebooks, GFM math & live MyST layout:**
  - Eliminated all panel-label collisions (`ch09_fig1(b)`, `ch09_fig2(a)`, `ch10_fig1(b)`, `ch10_fig2(b)`, `ch11_fig2(b)`, `ch14_fig2(a)`), smoothed the capillary die-pressure curve in `ch16_fig2(b)`, and added explicit linestyle keys in `ch04_fig2(d)`, `ch05_fig2(a)`, `ch06_fig1(b)`, `ch08_fig2(a)`, and `ch15_fig2(c)`.
  - Wrapped 14 wide single-line display equations into `\begin{aligned}` blocks, resolved all GitHub GFM inline-math edge cases (`-$`, `%`, `<letter`, `${G'}_\infty$`) across docs and all 32 notebooks, shortened all `myst.yml` TOC titles to single-line Title Case ( $\le 27$ chars), fixed the Zimm & Stockmayer (1949) page range in `docs/references.md`, and standardized author metadata (`wangyanwei@gmail.com`) across the Macosko Companion trilogy.

## 1.1.1 (2026-12-18)

Second-pass physics, asymptotic, and documentation polish release.

- **Physics & asymptotic precision (`rheocomplex`):**
  - *Dilute aligned fibre extension (`packing.fibre_extensional_viscosity_dilute`):* updated prefactor to Batchelor's (1971) circular-cylinder result $3 + 2\phi r^2 / [3(\ln 2r - 3/2)]$, matching the circular-cylinder geometry of semi-dilute Eq. (8.6) $3 + 4\phi r^2 / [3\ln(\pi/\phi)]$ via $\ln(\pi/\phi) = 2\ln(h/b)$ and crossing smoothly at the physical hydrodynamic screening onset $\phi = \pi e^3 / (4 r^2) \propto r^{-2}$ (noting the $3/2$ cylinder-to-prolate-spheroid volume factor relative to Chapter 4).
  - *Stiff-chain moments (`coils.r2_fixed_angle`):* switched rod Taylor expansion on the dimensionless contour-to-persistence parameter $n(1 - a) < 10^{-3}$ with cancellation-free $1 - a = 2\cos^2(\theta/2)$ and full broadcasting over array `valence_angle_deg`.
  - *Large $\kappa a$ & near-contact potentials (`colloids.screened_coulomb`, `forces.hamaker_spheres`, `forces.pb_sphere_integral`, `forces.barrier`, `reference.pb_plates_fd`):* combined $\exp(-\kappa(r - 2a))$ in `screened_coulomb` to eliminate $\exp(2\kappa a)$ overflow, computed $1 - s = H(4a + H)/(2a + H)^2$ directly in `hamaker_spheres`, preserved scalar return type in `dlvo(..., model="pb")`, selected interior DLVO barrier peaks in `barrier`, and made the linear starting profile in `pb_plates_fd` overflow-free for $\kappa h > 1420$.
  - *High $\mathrm{Pe}$ & boundary-layer quadratures (`jeffery.planar_distribution`, `gap.gaussian_profile`, `einstein.disturbance_velocity`):* added sinh-clustered quadrature near $s = 0$ in `planar_distribution` for $\mathrm{Pe} \ge 10^4$, mapped Gauss–Legendre boundary-layer quadrature in `gaussian_profile` for large $\lvert\lambda\rvert$, and evaluated `disturbance_velocity` directly without far-field ambient-flow cancellation.
  - *Polymer viscoelasticity & capillary solvers (`chains`, `reptation`, `blends`, `temperature`, `sample`, `flocs`):* added overflow-safe Maxwell kernels across dynamic moduli solvers, $\mu = 1 - u^2$ short-time memory clustering in `reptation.steady_shear_stress`, exact $\mu(0) = 1$ in `tube_survival`, overflow-free step recurrence in `blends.first_passage_time`, refined parabolic mismatch in `temperature.best_shift`, underflow-safe `sample.crossover` and tiny $Q$ bracket validation in `sample.capillary_pressure_drop`, and expanded domain validation.
- **Documentation, visuals & regression tests:**
  - Corrected the Josey et al. (*Nature* 636, 635–639, 2024) bibliographic entry in `docs/references.md`, escaped $\lvert\dot\gamma\rvert$ inside the `docs/notation.md` Markdown table, made `docs/*.md` GFM inline-math clean on GitHub, wrapped the remaining 5 wide single-row tensor equations in MyST, cleared obstacle dots from the `tube_reptation_escape.gif` legend box, and expanded `tests/test_regressions.py` and `tests/test_notebooks.py` (including subprocess pure-NumPy core isolation and extreme oblate thin-disk tests).

## 1.1.0 (2026-12-18)

Flagship upgrade aligning numerical precision, visual design, interactive notebook pedagogy, packaging, and CI verification with the *Rheology & Polymer Fluid Mechanics Series* (`computational-rheology-fundamentals`, `computational-rheology-applied`, `computational-rheology-advanced`, and `rheometry-by-computing`).

- **Core physics & numerical robustness across all 18 `rheocomplex` modules:**
  - *Spheroid hydrodynamics & orientation (`jeffery`, `spheroid_stress`):* continuous analytical lift in `phi_planar` and `time_fraction` (eliminating multi-orbit $2\pi$ discontinuities), exact 4-term Perrin near-sphere series in `rotational_friction`, 18-term convergent near-sphere power series preserving the exact Einstein minimum $[\eta]_0(r) > 2.5$ for $r \neq 1$, and cancellation-free high-aspect-ratio resistance coefficients up to $r = 10^9$.
  - *Colloidal forces & effective hard spheres (`forces`, `colloids`, `hardspheres`, `packing`):* positive-term asymptotic series for `hamaker_spheres` at large separations, wide-range `pb_midplane` solver across arbitrary $\kappa h$ and $\psi_0 = 0$, log-shifted overflow-safe Fuchs `stability_ratio`, rationalized Citardauq root in `hardspheres.viscosity_at_rate`, dynamic log-force bracket expansion in `closest_approach_in_shear`, broadcasted `bimodal_viscosity`, and NumPy 1.24–2.x trapezoid compatibility.
  - *Deformable drops, flocs & transport (`einstein`, `gap`, `drops`, `flocs`, `reference`):* overflow-safe high viscosity-ratio $p$ emulsion asymptotics in `drops`, exact `save_times` preservation and negative $\mathrm{Pe}$ creaming stability in `gap`, scalar `pair_count` and collinear axial-stiffness handling in `flocs`, lazy SciPy import in `reference.settling_ode`, and Mezzadri Haar-measure sign fix in `reference.lattice_shear_modulus`.
  - *Polymer coils, chains, reptation, blends, TTS & capillary flow (`coils`, `chains`, `reptation`, `blends`, `temperature`, `sample`):* exact $n = 0$ and $\theta = 180^\circ$ limits in `coils`, array-safe limits at $\mathrm{Wi} = 1/2$ and $\mathrm{Wi} = -1$ in `chains.extension_startup`, small-strain series in `reptation.damping_function`, 14-digit sinh-mapped quadrature in `reptation.extension_strain_measure`, two-sided exponent clipping for biaxial/compressive flows in `reptation.steady_extension_stress`, $\omega = 0$ support in `blends.complex_viscosity` and `sample.flow_curve`, unshifted neighbor accumulation for wide-range `temperature.master_curve`, and relative lower-limit quadrature + dynamic bracket expansion in `sample.capillary_flow_rate` and `sample.capillary_pressure_drop`.
- **Visuals, animations & 32 executed notebooks (180 DPI):**
  - Added `scripts/make_animations.py` generating three pure-white (`#ffffff`) Josey et al. (2024) animations: `tube_reptation_escape.gif`, `jeffery_orbit_stress.gif`, and `thixotropic_gel_yield.gif`.
  - Upgraded `rheocomplex.plotting` to 180 DPI with `JOSEY_CMAP_R`, boundary-aware `panel_label`, and `palette` curves across multi-temperature figures; moved slope indicators snug to their target asymptotes, resolved legend/curve collisions, eliminated `-0.00` formatting leaks, and re-executed all 32 notebooks cleanly.
  - Added Google Colab badges, `@main` `[notebooks]` self-bootstrapping cells, chapter **Learning objectives**, `Scope and validity` diagnostic sections, `[Back to Chapter X]` solution footers, multiline display-equation alignment, and explicit `[doi:...]` links for clean MyST rendering (`numbering.equation: false` and `docs/custom.css`).
- **Tests, PEP 639 packaging & 6-job CI:**
  - Added `tests/test_regressions.py` and `tests/test_notebooks.py` alongside `tests/test_chapter1.py`..`test_chapter16.py` (all passing under `pytest -W error`).
  - Upgraded `pyproject.toml` (PEP 639 license metadata, `[notebooks]`, `[test]`, `[book]`, `[dev]` extras), `MANIFEST.in`, `.gitattributes`, `CONTRIBUTING.md`, `.github/workflows/tests.yml` (lint, 3-OS $\times$ Python 3.10–3.14 matrix, pure-NumPy wheel isolation, unpacked sdist, notebook hygiene), and `.github/workflows/book.yml` (`verify -> build -> deploy` on Node 22).

## 1.0.0 (2026-12-18)

First public release: 16 chapters, each with a worked-solutions notebook, and the package `rheocomplex`. The project is based primarily on Professor C. W. Macosko's *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, 1994), following Chapter 10 on suspensions (J. Mewis and C. W. Macosko) and Chapter 11 on polymeric liquids (M. Tirrell).

- **Part I, dilute suspensions (Chapters 1 to 5).** The Einstein viscosity and what a dilute test needs; settling,
  diffusion and migration in a gap; Jeffery orbits and rotary diffusion; the stress of spheroids in shear,
  extension and oscillation; emulsions and drops.
- **Part II, concentrated and colloidal suspensions (Chapters 6 to 10).** Dispersion, double-layer and polymer
  forces; Brownian hard spheres and the approach to maximum packing; size distribution and packing; stable
  colloids as effective hard spheres; fractal flocs, gels, yield and thixotropy.
- **Part III, polymeric liquids (Chapters 11 to 16).** Coil size, excluded volume and the intrinsic viscosity; the
  elastic dumbbell and the Rouse and Zimm chains; the tube and reptation; molecular weight distribution and
  branching; shift factors and time–temperature superposition; a closing project from a sample to its moduli,
  flow curve and the pressure in a die.
- **Package.** One module per chapter, with NumPy as the only dependency of the core; `reference` holds the
  numerical solutions used in the checks (it needs SciPy) and `plotting` the figure style.
- **Checks.** 128 chapter tests; every chapter compares its model with an independent solution and prints the difference.
- **Statements checked.** `docs/errata_check.md` lists the textbook statements that were re-derived or tested
  numerically, with the outcome of each.
