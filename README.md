<div align="center">

# Rheology of Complex Fluids by Computing

**Where the viscosity and viscoelasticity of suspensions, emulsions, and polymeric liquids come from, and the physical regimes over which each law applies — learned by computing in 32 executed Jupyter notebooks.**

[![tests](https://github.com/ktwyw/rheology-complex-fluids/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/rheology-complex-fluids/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/rheology-complex-fluids/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/rheology-complex-fluids/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue)](pyproject.toml)
[![executed notebooks](https://img.shields.io/badge/executed%20notebooks-32-orange)](#whats-inside)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<a href="docs/images/tube_reptation_escape.gif"><img src="docs/images/tube_reptation_escape.gif" width="820" alt="Entangled polymer chain reptating out of its confining tube alongside monodisperse and double-reptation stress relaxation"></a>

<p><em>Part III in motion (Chapters 13–14): an entangled polymer chain slides by curvilinear Brownian diffusion out of the confining tube formed by surrounding chains, relaxing stress from its escaped ends (left, cobalt) while the unvisited core μ(t) (crimson) sets the stress relaxation modulus G(t)/G<sub>N</sub><sup>0</sup> — contrasting monodisperse Doi–Edwards reptation against Tsenoglou–des Cloizeaux double reptation in a binary melt blend (right) (<code>scripts/make_animations.py</code>).</em></p>

</div>

Suspensions, emulsions, and polymer solutions and melts are the complex fluids of everyday engineering, and their rheology emerges directly from what particles, deformable drops, colloidal networks, and macromolecules do in a flow. This book teaches that physics by deriving each model, computing it with **`rheocomplex`** (a compact Python package whose 16-module physics core requires **NumPy alone**), and checking every single prediction against an independent reference solution. All **16 chapters** and **16 worked-solution notebooks** (64 exercises) are stored executed at 180 DPI with the Josey et al. (2024) scientific palette, paired with [Notation](docs/notation.md), [Independent checks of textbook statements](docs/errata_check.md), and [References](docs/references.md).

> **Based on.** This project is based primarily on Professor Christopher W. Macosko's classic textbook *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994; ISBN 978-0-471-18575-8; [author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)). The 16 chapters follow its Chapter 10 on suspension rheology (by Professor Jan Mewis and Professor C. W. Macosko) and its Chapter 11 on polymeric liquids (by Professor Matthew Tirrell), and are meant to be read alongside the textbook. No text, figure, or table of the book is reproduced; all derivations, code, and figures were written independently for this repository, which is not affiliated with or endorsed by the authors or the publisher.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/rheology-complex-fluids.git
cd rheology-complex-fluids
pip install -e ".[notebooks]"
jupyter lab notebooks/part1_dilute_suspensions/01_einstein.ipynb
```

Or browse all 32 executed notebooks directly on the [live Jupyter Book site](https://ktwyw.github.io/rheology-complex-fluids/), or launch any chapter in Google Colab via its top-of-page badge.

## Status

Complete (release `1.2.0`): all 16 chapter notebooks and 16 worked-solution notebooks (64 exercises) are executed in fresh kernels at 180 DPI and verified against independent analytical, boundary-element Stokes (MFS), finite-difference, finite-volume, Brownian dynamics, and Monte Carlo checks.

## What the checks show

[<img src="docs/images/ch01_fig3.png" width="720" alt="Chapter 1 verification suite: Stokes MFS convergence in pure strain and simple shear, settling start-up with added mass, and intrinsic-viscosity extrapolation">](docs/images/ch01_fig3.png)

*Chapter 1 verification suite: exponential convergence of the Stokeslet fundamental-solutions solver for the sphere stresslet, velocity field, and torque-free rotation in simple shear, added-mass settling start-up, and finite-concentration bias when extracting intrinsic viscosity.*

| Check | Model | Independent Reference | Agreement |
|---|---|---|---|
| Stresslet of a sphere in strain (Ch. 1) | closed Stokes solution, $\tfrac{20\pi}{3}\eta a^3\mathbf E$ | method of fundamental solutions (50 to 400 Stokeslets) | $4\times10^{-3}$ to $6\times10^{-10}$ |
| Rotation of a sphere in simple shear (Ch. 1) | half the vorticity; same stresslet as pure strain | method of fundamental solutions with zero torque | $2\times10^{-11}$ (400 Stokeslets) |
| Einstein coefficient 5/2 (Ch. 1) | $\tfrac{3}{4\pi}\cdot\tfrac{20\pi}{3}\cdot\tfrac12$ | quadrature of the surface traction | $4\times10^{-14}$ |
| Settling and start-up (Ch. 1) | Stokes speed, relaxation time 1.7 μs for the glass beads | equation of motion with added mass | $3\times10^{-10}$ |
| Steady settling profile (Ch. 2) | exponential profile, Eq. (2.4) | finite-volume solution, 25 to 400 cells | second order, $6\times10^{-5}$ on 400 cells |
| Relaxation to the steady profile (Ch. 2) | $\tau = (h^2/D)/(\mathrm{Pe}^2/4+\pi^2)$ | decay rate of the finite-volume solution | $6\times10^{-4}$ |
| Drift towards the centre (Ch. 2) | Gaussian profile, $\Lambda = Vh/(4D)$ (assumed drift) | trapezoidal rule and finite volumes | $1\times10^{-7}$ and $3\times10^{-5}$ |
| Rotation of a spheroid (Ch. 3) | Jeffery's equation (3.1) | torque-free Stokes solution by fundamental solutions, $r$ from 0.5 to 5 | $2\times10^{-5}$ (and $7\times10^{-4}$ at $r=0.3$ ) |
| Rotary diffusion (Ch. 3) | exact friction of Perrin, Eq. (3.9) | torque on a rotating spheroid by fundamental solutions | $3\times10^{-4}$ or better |
| Orbits (Ch. 3) | closed solution (3.4), constant $C$ (3.8) | integration of the equation of motion | $1.5\times10^{-11}$ and $7\times10^{-12}$ |
| Brownian orientation (Ch. 3) | closed planar solution (3.14); $\beta~\mathrm{Pe}/30$ in three dimensions | Fourier collocation; Brownian simulation | $1.8\times10^{-6}$; agreement to $\mathrm{Pe}\approx0.5$ |
| Stresslet of a spheroid (Ch. 4) | closed resistance functions, Eq. (4.5) | torque-free Stokes solution by fundamental solutions, $r$ from 0.5 to 5 | $2\times10^{-6}$ to $4\times10^{-4}$ |
| Orientation in extension (Ch. 4) | spherical harmonics, Eq. (4.11) | exact Boltzmann distribution, Eq. (4.13) | $10^{-15}$ to $7\times10^{-11}$ |
| Orientation in shear (Ch. 4) | spherical harmonics, $l_{\max}=32$ | $l_{\max}=48$; Brownian simulation of Chapter 3 | $10^{-9}$ at $\mathrm{Pe}=100$; within simulation error |
| Stress relaxation (Ch. 4) | $\lambda = 1/(6D_r)$ | time-dependent solution | decay rate 6.000000 |
| Viscosity of a dilute emulsion (Ch. 5) | Taylor's law from the closed two-phase Stokes field | two-phase Stokes solution by fundamental solutions, $p$ from 0.05 to 20 | $3\times10^{-9}$ |
| Drop deformation (Ch. 5) | normal-stress jump $\tfrac{19p+16}{2(p+1)}\eta_s~\mathbf n\cdot\mathbf E\cdot\mathbf n$ | the same two-phase solution | $4\times10^{-9}$ |
| Shape relaxation and stress (Ch. 5) | $\tau$, $c_1$ and the two coefficients of Eq. (5.14) | free and relaxing drop by fundamental solutions | $4\times10^{-9}$ |
| Shape dynamics (Ch. 5) | closed steady state, Eq. (5.12) | Runge–Kutta integration; formula of Cox (1969) | order 4, ten figures; 4% for $p=30$ |
| Dispersion energy of two spheres (Ch. 6) | Hamaker's closed form, Eq. (6.1) | numerical integration of the pair energy over the second sphere | $10^{-13}$ (and $3\times10^{-9}$ at $H/a=0.01$ ) |
| Double layer between plates (Ch. 6) | quadrature of the first integral, Eq. (6.9) | finite differences and Newton's method | $10^{-10}$ to $4\times10^{-7}$; second order |
| Double-layer energy of two spheres (Ch. 6) | Derjaguin integral of the Poisson–Boltzmann pressure | small-potential and weak-overlap closed forms in their limits | $3\times10^{-4}$ and $10^{-3}$ |
| Coagulation concentration (Ch. 6) | Eq. (6.13) | numerical search for the vanishing barrier | five figures (15% with the full potential) |
| Viscosity of hard spheres (Ch. 7) | Krieger–Dougherty relation, Eq. (7.1) | numerical integration of $d\eta/\eta=2.5~d\phi/(1-\phi/\phi_{\max})$; exact expansion to $\phi^2$ | fourth order, $4\times10^{-7}$; 0.12% up to $\phi=0.10$ |
| Hard-sphere fluid at rest (Ch. 7) | Brownian dynamics of 108 hard spheres | Carnahan–Starling equation of state | 1 to 10% low; scatter 2% |
| Brownian stress in shear (Ch. 7) | the same simulation, $\phi=0.3$ | low-shear estimate $\tfrac{12}{5}\phi^2g(2a)$; 54 spheres | same size (0.32 to 0.37 against 0.54); no size effect |
| Maximum packing from data (Ch. 7) | fit of Eq. (7.1) | synthetic data with 3% noise, 200 sets | $0.6300\pm0.0022$ (true 0.63) |
| Random close packing of equal spheres (Ch. 8) | contraction algorithm, 300 spheres | laboratory range 0.60 to 0.64; six contacts per sphere | 0.637; 5.9 to 6.8 neighbours |
| Packing of two sizes (Ch. 8) | ideal limit, Eq. (8.1) | simulated packings, size ratios 2 and 4 | gain 0.025 and 0.042 against 0.233: an upper bound |
| Viscosity of bimodal suspensions (Ch. 8) | Eq. (7.1) with the ideal maximum packing | two-stage argument of Farris, Eq. (8.5) | within 20 to 45% near the optimum |
| Best split by the two-stage argument (Ch. 8) | closed form $\phi_l=\phi_s'=1-\sqrt{1-\phi}$ | numerical minimisation | all printed figures |
| Distance of closest approach (Ch. 9) | bisection of $V(L)=k_BT$, Eq. (9.2) | substitution; explicit two-step formula | $4\times10^{-14}$; formula within $2\times10^{-4}$ at 1 mM |
| Effective hard-sphere size (Ch. 9) | $L$ from Eq. (9.2) | Barker–Henderson diameter; Poisson–Boltzmann potential of Chapter 6 | diameters within 0.3 to 9%; 42.0 against 43.2 nm |
| High-frequency modulus (Ch. 9) | $G=\tfrac{nz}{30}[R^2V''+4RV']$, Eq. (9.7) | numerical lattice sum under shear, 20 000 orientations | $7\times10^{-5}$ |
| Fractal dimension of flocs (Ch. 10) | particle–cluster and cluster–cluster aggregation on a lattice | published dimensions 2.5 and 1.75 to 1.8; four independent runs each | $2.40\pm0.12$ and $1.69\pm0.02$ |
| Floc size at the gel point (Ch. 10) | $\xi\propto\phi^{-1/(3-D)}$, Eq. (10.2) | correlation length of simulated gels at four concentrations | exponent $-0.84$ against $-0.76$ to $-0.83$ |
| Stiffness of a chain of bonds (Ch. 10) | $k=\kappa_b/\sum s_i^2$, Eq. (10.7) | numerical equilibrium of the chain; cantilever beam; random walks | $8\times10^{-13}$ (straight), $1\times10^{-6}$ (walks); compliance $\propto \mathrm{size}^{4.01}$ |
| Structure kinetics (Ch. 10) | Runge–Kutta solution of Eq. (10.5) | exact step response, Eq. (10.11) | order 4.05; $1.9\times10^{-9}$ with 80 steps |
| Size of ideal chains (Ch. 11) | Monte Carlo sampling of chains with free joints and fixed valence angle | exact $\langle r^2\rangle$ in Eq. (11.7), $\langle R_g^2\rangle$ and $\langle r^4\rangle$ | 0.4% (statistical error); fourth-moment ratio to three decimals |
| Self-avoiding walks (Ch. 11) | exact enumeration and the pivot algorithm on the cubic lattice | published numbers of walks; exact $\langle r^2\rangle$; published exponent 0.5876 | counts equal to 10 steps; $16.87\pm0.07$ against 16.82; $\nu=0.595\pm0.002$ for 100 to 1600 steps |
| Expansion factor (Ch. 11) | Newton solution of the Flory equation, local exponent in Eq. (11.12) | substitution, limits, numerical derivative | $10^{-13}$; $5\times10^{-6}$ |
| Hookean dumbbells in shear (Ch. 12) | Brownian dynamics of 200 000 dumbbells | closed second-moment solution (upper-convected Maxwell) | 0.5% at time step $0.02\lambda$; first-order error in time step shown |
| Zimm chain (Ch. 12) | numerical eigenvalues with pre-averaged hydrodynamic interaction | published eigenvalue ratios (Zimm, Roe and Epstein 1956) and Flory constant $2.84\times10^{23}$ mol⁻¹ | ratios within 0.2%; $\Phi$ extrapolates to 2.86 |
| Rouse chain (Ch. 12) | relaxation spectrum from $4\sin^2(i\pi/2N)$ | numerical eigenvalues; sum rule with radius of gyration of sampled chains | $10^{-15}$; 299.62 against 299.67 |
| Escape from the tube (Ch. 13) | series $\mu(t)=\sum_{\mathrm{odd}}(8/p^2\pi^2)e^{-p^2t/\tau_d}$ | 20 000 chains moved step by step along their tubes; numerical integrals of $G(t)$ | 0.011 (one tube segment in 100); $\pi^2/12$ and 6/5 to five digits |
| Scaling of reptation (Ch. 13) | repton model, 400 chains of 6 to 32 reptons | $\tau\propto N^3$, $D_c\propto N^{-1}$, mean length $(N+1)/2$ | exponents 3.08 and $-1.09$; length within 0.01 |
| Strain measure of the tube model (Ch. 13) | mapped Gauss quadrature of Eq. (13.8) | Monte Carlo over 400 000 directions; exact limits; Lodge–Meissner relation | within sampling error; $2\times10^{-5}$ |
| Compliance of a Rouse mixture (Ch. 14) | $J_e^0=\tfrac25M_zM_{z+1}/(M_w\rho RT)$ | sum over the full spectrum of both components | $4\times10^{-4}$ |
| Double reptation (Ch. 14) | spectrum of Eq. (14.8) | Monte Carlo of 400 000 entanglement points | 0.0012 (statistical error) |
| Star polymers (Ch. 14) | contraction factor $(3f-2)/f^2$; first-passage time of arm retraction | sampled star conformations; Brownian simulation extrapolated in time step | 1 to 1.5% (finite arms); 1.67 against 1.72 |
| Shift factors from isotherms (Ch. 15) | model-free shifting of nine synthetic isotherms onto a master curve | shift factors and WLF constants put in; 40 repetitions | 0.015 decade; $C_1=5.22\pm0.06$ against 5.26 |
| WLF identities (Ch. 15) | change of reference, free-volume form, apparent activation energy | direct evaluation and numerical derivative | $10^{-15}$; $10^{-10}$ |
| A melt from its molecular data (Ch. 16) | double reptation spectrum, Cox–Merz flow curve, WLF shift, capillary integral | synthetic isotherms reduced by model-free shifting; reptation kernel; exact capillary results; Monte Carlo | shifts 0.03 decade; $\eta_0$ 1.4%; capillary 0.02%; uncertainties within 6% of linear propagation |

Independent derivations and numerical checks of selected statements from Chapters 10 and 11 of Macosko (1994) are catalogued in [docs/errata_check.md](docs/errata_check.md).

## Physics in motion

<p align="center">
<a href="docs/images/jeffery_orbit_stress.gif"><img src="docs/images/jeffery_orbit_stress.gif" width="820" alt="Prolate spheroid tumbling in simple shear comparing periodic non-Brownian stress spikes against Brownian orientation damping"></a>
</p>

<p align="center"><em>Part I (Chapters 3–4): a prolate spheroid (r = 6) tumbles through Jeffery orbits in simple shear, dwelling near flow alignment and firing sharp stresslet spikes during each rapid flip (<code>jf.phi_planar</code>, crimson), whereas rotary Brownian motion at Pe = 15 (<code>ss.OrientationSolver</code>, cobalt) phase-mixes the orientation lobe into a damped start-up overshoot and steady shear-thinned plateau (<code>scripts/make_animations.py</code>).</em></p>

<p align="center">
<a href="docs/images/thixotropic_gel_yield.gif"><img src="docs/images/thixotropic_gel_yield.gif" width="820" alt="Cluster-cluster fractal colloidal gel rupturing and re-bridging under cyclic shear alongside its thixotropic yield-stress hysteresis loop"></a>
</p>

<p align="center"><em>Part II (Chapter 10): a percolated cluster–cluster fractal colloidal gel (D ≈ 1.8, <code>fl.cluster_cluster_aggregation</code>) ruptures into fluidized flocs along an upward shear-rate sweep and re-bridges during the downward sweep (<code>fl.evolve_structure</code>), tracing a genuine material thixotropic hysteresis loop around the steady yield-stress curve σ<sub>e</sub>(γ̇) (<code>scripts/make_animations.py</code>).</em></p>

## Gallery

All 32 gallery panels are extracted directly from the executed 180-DPI chapter notebooks (`scripts/make_gallery.py`, two figures per chapter; all 33 exported PNGs live in [`docs/images/`](docs/images)).

<table align="center">
<tbody>
<tr>
  <td align="center"><a href="docs/images/ch01_fig1.png"><img src="docs/images/ch01_fig1.png" width="400" alt="Chapter 1, Figure 1.1"></a><br><sub>Ch. 1: flow about a sphere in extension</sub></td>
  <td align="center"><a href="docs/images/ch01_fig2.png"><img src="docs/images/ch01_fig2.png" width="400" alt="Chapter 1, Figure 1.2"></a><br><sub>Ch. 1: the Einstein law and its quadratic departure</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch02_fig1.png"><img src="docs/images/ch02_fig1.png" width="400" alt="Chapter 2, Figure 2.1"></a><br><sub>Ch. 2: settling profiles and their transient formation</sub></td>
  <td align="center"><a href="docs/images/ch02_fig2.png"><img src="docs/images/ch02_fig2.png" width="400" alt="Chapter 2, Figure 2.2"></a><br><sub>Ch. 2: settling Péclet number and migration limits</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch03_fig1.png"><img src="docs/images/ch03_fig1.png" width="400" alt="Chapter 3, Figure 3.1"></a><br><sub>Ch. 3: Jeffery orbits of a spheroid</sub></td>
  <td align="center"><a href="docs/images/ch03_fig2.png"><img src="docs/images/ch03_fig2.png" width="400" alt="Chapter 3, Figure 3.2"></a><br><sub>Ch. 3: rotary diffusion and Brownian orientation</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch04_fig1.png"><img src="docs/images/ch04_fig1.png" width="400" alt="Chapter 4, Figure 4.1"></a><br><sub>Ch. 4: stress coefficients and viscosity along an orbit</sub></td>
  <td align="center"><a href="docs/images/ch04_fig2.png"><img src="docs/images/ch04_fig2.png" width="400" alt="Chapter 4, Figure 4.2"></a><br><sub>Ch. 4: material functions of Brownian spheroids</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch05_fig1.png"><img src="docs/images/ch05_fig1.png" width="400" alt="Chapter 5, Figure 5.1"></a><br><sub>Ch. 5: flow in and around a drop, and Taylor coefficients</sub></td>
  <td align="center"><a href="docs/images/ch05_fig2.png"><img src="docs/images/ch05_fig2.png" width="400" alt="Chapter 5, Figure 5.2"></a><br><sub>Ch. 5: drop deformation and dynamic moduli of a blend</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch06_fig1.png"><img src="docs/images/ch06_fig1.png" width="400" alt="Chapter 6, Figure 6.1"></a><br><sub>Ch. 6: dispersion attraction and double-layer pressure</sub></td>
  <td align="center"><a href="docs/images/ch06_fig2.png"><img src="docs/images/ch06_fig2.png" width="400" alt="Chapter 6, Figure 6.2"></a><br><sub>Ch. 6: DLVO potential, barrier, and stability ratio</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch07_fig1.png"><img src="docs/images/ch07_fig1.png" width="400" alt="Chapter 7, Figure 7.1"></a><br><sub>Ch. 7: plateau viscosities and flow curves of hard spheres</sub></td>
  <td align="center"><a href="docs/images/ch07_fig2.png"><img src="docs/images/ch07_fig2.png" width="400" alt="Chapter 7, Figure 7.2"></a><br><sub>Ch. 7: Brownian dynamics pressure and Brownian viscosity</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch08_fig1.png"><img src="docs/images/ch08_fig1.png" width="400" alt="Chapter 8, Figure 8.1"></a><br><sub>Ch. 8: maximum packing of binary mixtures and contraction</sub></td>
  <td align="center"><a href="docs/images/ch08_fig2.png"><img src="docs/images/ch08_fig2.png" width="400" alt="Chapter 8, Figure 8.2"></a><br><sub>Ch. 8: viscosity reduction in bimodal suspensions</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch09_fig1.png"><img src="docs/images/ch09_fig1.png" width="400" alt="Chapter 9, Figure 9.1"></a><br><sub>Ch. 9: repulsion, closest approach, and effective volume</sub></td>
  <td align="center"><a href="docs/images/ch09_fig2.png"><img src="docs/images/ch09_fig2.png" width="400" alt="Chapter 9, Figure 9.2"></a><br><sub>Ch. 9: second electroviscous effect and salt dependence</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch10_fig1.png"><img src="docs/images/ch10_fig1.png" width="400" alt="Chapter 10, Figure 10.1"></a><br><sub>Ch. 10: fractal aggregates grown by two kinetic rules</sub></td>
  <td align="center"><a href="docs/images/ch10_fig2.png"><img src="docs/images/ch10_fig2.png" width="400" alt="Chapter 10, Figure 10.2"></a><br><sub>Ch. 10: scaling of flocs, gel correlation length, and modulus</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch11_fig1.png"><img src="docs/images/ch11_fig1.png" width="400" alt="Chapter 11, Figure 11.1"></a><br><sub>Ch. 11: ideal vs self-avoiding walks and valence-angle stiffness</sub></td>
  <td align="center"><a href="docs/images/ch11_fig2.png"><img src="docs/images/ch11_fig2.png" width="400" alt="Chapter 11, Figure 11.2"></a><br><sub>Ch. 11: coil swelling, intrinsic viscosity, and concentration regimes</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch12_fig1.png"><img src="docs/images/ch12_fig1.png" width="400" alt="Chapter 12, Figure 12.1"></a><br><sub>Ch. 12: dumbbells at rest and in shear, and shear start-up</sub></td>
  <td align="center"><a href="docs/images/ch12_fig2.png"><img src="docs/images/ch12_fig2.png" width="400" alt="Chapter 12, Figure 12.2"></a><br><sub>Ch. 12: extension, mode spectra, and moduli of Rouse &amp; Zimm chains</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch13_fig1.png"><img src="docs/images/ch13_fig1.png" width="400" alt="Chapter 13, Figure 13.1"></a><br><sub>Ch. 13: tube survival function and discrete repton scaling</sub></td>
  <td align="center"><a href="docs/images/ch13_fig2.png"><img src="docs/images/ch13_fig2.png" width="400" alt="Chapter 13, Figure 13.2"></a><br><sub>Ch. 13: dynamic moduli, 3.4-power crossover, damping, and steady stress</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch14_fig1.png"><img src="docs/images/ch14_fig1.png" width="400" alt="Chapter 14, Figure 14.1"></a><br><sub>Ch. 14: molar-mass distributions and binary-blend loss modulus</sub></td>
  <td align="center"><a href="docs/images/ch14_fig2.png"><img src="docs/images/ch14_fig2.png" width="400" alt="Chapter 14, Figure 14.2"></a><br><sub>Ch. 14: blend viscosity, compliance, flow curves, and star relaxation</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch15_fig1.png"><img src="docs/images/ch15_fig1.png" width="400" alt="Chapter 15, Figure 15.1"></a><br><sub>Ch. 15: isothermal frequency sweeps and superposed master curve</sub></td>
  <td align="center"><a href="docs/images/ch15_fig2.png"><img src="docs/images/ch15_fig2.png" width="400" alt="Chapter 15, Figure 15.2"></a><br><sub>Ch. 15: WLF shift factors, apparent activation energy, and linear fit</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch16_fig1.png"><img src="docs/images/ch16_fig1.png" width="400" alt="Chapter 16, Figure 16.1"></a><br><sub>Ch. 16: polymer sample MWD and double-reptation dynamic moduli</sub></td>
  <td align="center"><a href="docs/images/ch16_fig2.png"><img src="docs/images/ch16_fig2.png" width="400" alt="Chapter 16, Figure 16.2"></a><br><sub>Ch. 16: shifted flow curves, capillary die pressure, and uncertainty shares</sub></td>
</tr>
</tbody>
</table>

## Installation

Requires Python 3.10 or later.

```bash
pip install -e .               # pure-NumPy core package only
pip install -e ".[notebooks]"  # plus SciPy, Matplotlib, Pillow, and JupyterLab execution tools
pip install -e ".[dev]"        # plus pytest, ruff, and notebook validation tools
pip install -e ".[book]"       # plus Jupyter Book 2 (MyST)
pytest -q
```

## Quick start

```python
from rheocomplex import einstein as ein, reptation as rp

# Dilute sphere relative viscosity at phi = 0.03 and 10% settling time for 1 um latex in water
eta_r = ein.relative_viscosity_einstein(0.03)
t_settle = ein.settling_time(0.05, 0.5e-6, 50.0, 1e-3)

# Doi-Edwards tube survival fraction at t = 0.5 * tau_d
mu_half = float(rp.tube_survival(0.5, tau_d=1.0))
print(f"eta_r = {eta_r:.3f} | t_0.1 = {t_settle / 3600:.1f} h | mu(0.5 tau_d) = {mu_half:.3f}")
```

## What's inside

**Part I — Dilute Suspensions**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [01. The Einstein viscosity and what a dilute test needs](notebooks/part1_dilute_suspensions/01_einstein.ipynb) | Stokes flow about a sphere in strain, stresslet, Einstein law, second-order term, intrinsic viscosity, settling, inertia and gap limits | method of fundamental solutions, surface-traction quadrature, settling ODE with added mass |
| [02. Where the particles go in a gap](notebooks/part1_dilute_suspensions/02_gap.ipynb) | conservation equation with drift and diffusion, settling Péclet number, steady profile, relaxation time, Ho–Leal migration number, linear drift | exact cosine mode, closed-form steady profile (second order), relaxation eigenvalue, Gaussian profile |
| [03. Jeffery orbits and the orientation of spheroids](notebooks/part1_dilute_suspensions/03_jeffery.ipynb) | Jeffery's equation, orbits in and out of the shear plane, exact Perrin rotary diffusion, rotational Péclet number, planar and 3D Brownian orientation | torque-free Stokes MFS, Perrin friction, closed planar quadrature, Fourier collocation, Brownian simulation |
| [04. The stress of spheroids](notebooks/part1_dilute_suspensions/04_spheroid_stress.ipynb) | hydrodynamic and Brownian stresslets, spherical-harmonic orientation solver, shear viscosity & normal stresses, extensional & oscillatory rheology | Stokes MFS stresslet, exact Boltzmann distribution in extension, harmonic convergence, Brownian simulation |
| [05. Emulsions and drops](notebooks/part1_dilute_suspensions/05_drops.ipynb) | viscosity ratio and capillary number, two-phase Stokes field, Taylor viscosity, drop shape kinetics, $N_1$, dynamic moduli, and breakup | two-phase Stokes MFS (all six coupling coefficients), finite-difference field check, RK4 order, Cox formula |

**Part II — Concentrated and Colloidal Suspensions**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [06. Forces between particles](notebooks/part2_concentrated_suspensions/06_forces.ipynb) | Hamaker sphere attraction, Debye length, nonlinear Poisson–Boltzmann plates, Derjaguin DLVO potential, Fuchs stability ratio, CCC, steric layers | 6D numerical integration over spheres, Newton FD Poisson–Boltzmann solver, asymptotic limits, root search |
| [07. Brownian hard spheres](notebooks/part2_concentrated_suspensions/07_hardspheres.ipynb) | Krieger–Dougherty relation, low- and high-shear plateaus, reduced-stress flow curve, Carnahan–Starling EOS, periodic hard-sphere Brownian dynamics | RK4 integration of differential viscosity law, exact $\phi^2$ limit, Carnahan–Starling pressure, noisy parameter fit |
| [08. Size distribution and maximum packing](notebooks/part2_concentrated_suspensions/08_packing.ipynb) | Furnas ideal binary/multimodal packing, 3D random close-packing contraction simulation, bimodal Krieger–Dougherty vs Farris viscosity, aligned fibres | experimental RCP fraction & coordination number, contraction-rate & finite-size tests, Farris two-stage comparison |
| [09. Stable colloidal suspensions](notebooks/part2_concentrated_suspensions/09_colloids.ipynb) | thermal closest approach & Barker–Henderson effective diameter, second electroviscous $\phi^2$ term, salt-dependent arrest, shear thinning, ${G'}_\infty$ | exact root vs two-step iteration, Barker–Henderson quadrature, full PB comparison, 20 000-orientation lattice shear sum |
| [10. Flocculated suspensions](notebooks/part2_concentrated_suspensions/10_flocs.ipynb) | particle–cluster & cluster–cluster lattice aggregation, fractal dimension, gelation overlap, strong/weak-link exponents, thixotropic structure kinetics | published fractal dimensions across runs, simulated gel correlation lengths, numerical bond-chain equilibrium, exact step ODE |

**Part III — Polymeric Liquids**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [11. Polymer coils](notebooks/part3_polymeric_liquids/11_coils.ipynb) | freely jointed & fixed-valence-angle chains, characteristic ratio, Gaussian end-to-end density, pivot self-avoiding walks, Flory swelling, $[\eta]$, $c^{\ast}$, blobs | exact finite $n$ moments, exact SAW enumeration to 10 steps, Clisby universal exponent $0.5876$, Flory limits |
| [12. Dilute solutions: dumbbells, Rouse & Zimm](notebooks/part3_polymeric_liquids/12_chains.ipynb) | Hookean dumbbell Langevin & UCM conformation tensor, shear/extensional start-up, Rouse normal modes, preaveraged Zimm hydrodynamic interaction, Flory $\Phi$ | 200 000-dumbbell Brownian dynamics, RK4 convergence, exact Rouse & Zimm–Roe–Epstein eigenvalues, $R_g^2$ sum rules |
| [13. Entangled polymers: tube & reptation](notebooks/part3_polymeric_liquids/13_reptation.ipynb) | plateau modulus $G_N^0$, 1D tube survival $\mu(t)$, contour-length fluctuations & 3.4-power law, discrete Rubinstein reptons, Doi–Edwards damping $h(\gamma)$ | 20 000-walker tube escape simulation, viscosity/compliance sum rules, repton scaling exponents, 400 000-ray Monte Carlo |
| [14. Molecular weight distribution & branching](notebooks/part3_polymeric_liquids/14_blends.ipynb) | MWD moments, log-normal & Flory distributions, Rouse mixtures, linear vs double reptation, blend compliance & Cox–Merz curves, star arm retraction & dilution | closed moment identities, exact Rouse compliance sum rule, 400 000-pair entanglement MC, Kramers first-passage BD |
| [15. Temperature & time–temperature superposition](notebooks/part3_polymeric_liquids/15_temperature.ipynb) | Doolittle free volume & WLF derivation, reference-temperature invariants, apparent activation energy, $b_T$, model-free master-curve shifting, Van Gurp–Palmen test | machine-precision WLF/Doolittle identities, 40-run noisy master-curve recovery, thermorheologically complex blend test |
| [16. Project: from a polymer sample to its flow curve](notebooks/part3_polymeric_liquids/16_project.ipynb) | $M_v$, fluctuation-corrected double-reptation + Rouse strand spectrum, shifted flow curves, Weissenberg–Rabinowitsch capillary die pressure, uncertainty propagation | synthetic noisy isotherms reduced via Ch. 15, full reptation series kernel, tube steady shear vs Cox–Merz, MC vs linear sensitivities |

Executed worked solutions (64 exercises): [01](solutions/part1_dilute_suspensions/01_solutions.ipynb) · [02](solutions/part1_dilute_suspensions/02_solutions.ipynb) · [03](solutions/part1_dilute_suspensions/03_solutions.ipynb) · [04](solutions/part1_dilute_suspensions/04_solutions.ipynb) · [05](solutions/part1_dilute_suspensions/05_solutions.ipynb) · [06](solutions/part2_concentrated_suspensions/06_solutions.ipynb) · [07](solutions/part2_concentrated_suspensions/07_solutions.ipynb) · [08](solutions/part2_concentrated_suspensions/08_solutions.ipynb) · [09](solutions/part2_concentrated_suspensions/09_solutions.ipynb) · [10](solutions/part2_concentrated_suspensions/10_solutions.ipynb) · [11](solutions/part3_polymeric_liquids/11_solutions.ipynb) · [12](solutions/part3_polymeric_liquids/12_solutions.ipynb) · [13](solutions/part3_polymeric_liquids/13_solutions.ipynb) · [14](solutions/part3_polymeric_liquids/14_solutions.ipynb) · [15](solutions/part3_polymeric_liquids/15_solutions.ipynb) · [16](solutions/part3_polymeric_liquids/16_solutions.ipynb).

## The package (`rheocomplex`)

All 16 chapter modules depend on **NumPy alone** (verified in CI by an isolated pure-NumPy wheel job); SciPy is imported lazily only inside `rheocomplex.reference.settling_ode`, and Matplotlib only by `rheocomplex.plotting`.

| Module | Chapter | Purpose |
|---|---|---|
| `rheocomplex.einstein` | 1 | closed Stokes field of a sphere in strain, surface traction, stresslet, Einstein and Batchelor laws, settling time, particle Reynolds number, dilute test window, intrinsic-viscosity extrapolation |
| `rheocomplex.gap` | 2 | Stokes–Einstein diffusivity, sedimentation length, settling Péclet number, steady exponential and Gaussian profiles, relaxation rate, Ho–Leal migration number, mass-conserving finite-volume transport solver |
| `rheocomplex.jeffery` | 3 | Jeffery's equation, continuous planar trajectory, orbit period, constant $C$, flip/dwell time fractions, exact Perrin rotational friction & rotary diffusion, planar steady distributions (quadrature & spectral), small $\mathrm{Pe}$ limit, Brownian orientation dynamics |
| `rheocomplex.spheroid_stress` | 4 | exact spheroid resistance functions & stress coefficients for $r \in (0, 10^9]$, spherical-harmonic Galerkin orientation solver (steady & transient), shear viscosity & normal stresses, exact Boltzmann extensional viscosity, oscillatory dynamic viscosity |
| `rheocomplex.drops` | 5 | Taylor emulsion viscosity, closed interior/exterior two-phase Stokes velocity & pressure fields, small-deformation shape ODE & steady shear state, particle stress, $\psi_1$, dynamic moduli, Cox deformation, breakup estimate |
| `rheocomplex.forces` | 6 | Debye length, Hamaker two-sphere attraction, nonlinear Poisson–Boltzmann midplane potential & disjoining pressure, Derjaguin sphere integral, analytical PB limits, DLVO barrier, Fuchs stability ratio, CCC, steric mixing potential |
| `rheocomplex.hardspheres` | 7 | Krieger–Dougherty relation & inverse, quadratic pair coefficients, stress- and rate-controlled flow curves, Carnahan–Starling EOS & contact value, periodic hard-sphere Brownian dynamics with collision stress, $\phi_{\max}$ fitting |
| `rheocomplex.packing` | 8 | Furnas ideal binary & multimodal packing, 3D random close-packing contraction simulator & contact numbers, bimodal Krieger–Dougherty and Farris viscosity models, aligned-fibre extensional viscosity |
| `rheocomplex.colloids` | 9 | screened Coulomb potential, thermal closest approach & two-step iteration, Barker–Henderson effective diameter, effective volume fractions, Russel $\phi^2$ electroviscous coefficient, rate-dependent closest approach, lattice ${G'}_\infty$ |
| `rheocomplex.flocs` | 10 | 3D particle–cluster and cluster–cluster lattice aggregation, radius-of-gyration & growth fractal dimensions, pair correlation & gel correlation length, strong/weak-link scaling exponents, bond-chain bending stiffness, thixotropic structure-kinetics ODE |
| `rheocomplex.coils` | 11 | freely jointed & fixed-valence-angle chain sampling and exact moments, exact cubic-lattice SAW enumeration & pivot Monte Carlo, Flory expansion factor, Flory–Fox, Huggins & Martin equations, overlap concentration & semidilute blob scaling |
| `rheocomplex.chains` | 12 | Hookean dumbbell conformation ODE, closed steady/start-up shear & extension material functions, ensemble Brownian dynamics, Rouse & preaveraged Zimm normal modes, dynamic moduli, Zimm–Flory constant $\Phi$ |
| `rheocomplex.reptation` | 13 | plateau modulus $G_N^0$, Doi–Edwards tube survival series & dynamic moduli, contour-length fluctuation factor, 1D tube-walker & Rubinstein repton simulations, independent-alignment strain measure, damping function $h(\gamma)$, steady shear & extension stresses |
| `rheocomplex.blends` | 14 | MWD averages $M_n, M_w, M_z, M_{z+1}$, log-normal & Flory distributions, linear & double-reptation spectra, blend viscosity, compliance & Cox–Merz flow curves, Rouse blend compliance, star contraction, arm-retraction potential & Kramers first-passage times |
| `rheocomplex.temperature` | 15 | Arrhenius, WLF & Doolittle free-volume shift factors, reference-temperature transformation, apparent activation energy, density-temperature vertical shift $b_T$, Fox–Flory $T_g(M)$, automated pairwise master-curve shifting, WLF/Arrhenius regression |
| `rheocomplex.sample` | 16 | viscosity-average molar mass, fluctuation-corrected chain disengagement times, double-reptation + Rouse strand melt spectrum, dynamic moduli & crossover, Cox–Merz flow curves, temperature shifting, Weissenberg–Rabinowitsch capillary flow rate & pressure drop |
| `rheocomplex.reference` | all | independent verification solvers: 3D Stokes MFS for rigid spheres, spheroids, and two-phase deformable drops; added-mass settling ODE (SciPy); 6D Hamaker sphere quadrature; Newton FD Poisson–Boltzmann solver; Haar-averaged FCC lattice shear modulus; exact 2D bond-chain equilibrium |
| `rheocomplex.plotting` | all | 180-DPI publication figure style, boxed 1.0 pt axes, 4-side inward ticks, boundary-aware `panel_label`, `slope_triangle`, `figure`, and the 14-stop `josey2024` / `josey2024_r` colormap (Josey et al., *Nature* 636, 635–639, 2024) |

## Repository layout

```text
rheocomplex/          16 pure-NumPy physics modules + reference.py + plotting.py (Matplotlib)
notebooks/part1..3/   16 executed chapter notebooks (180 DPI, Colab-ready)
solutions/part1..3/   16 executed worked-solution notebooks (64 exercises)
tests/                pytest chapter, regression, pure-NumPy isolation, and notebook hygiene suites
scripts/              180-DPI gallery extractor (make_gallery.py) & 3-GIF generator (make_animations.py)
docs/                 MyST intro, notation dictionary, independent checks of Macosko (1994), verified references, images
.github/workflows/    3-OS x Python 3.10-3.14 CI, pure-NumPy wheel/sdist gates, lint, notebooks & Pages
myst.yml              Jupyter Book 2 configuration
```

## Companion books

**Rheology & Polymer Fluid Mechanics Series**

| Repository | Focus |
|---|---|
| [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) | *Computational Rheology Trilogy, Vol. I* — constitutive laws, channel flows, linear viscoelastic memory, Prony identifiability, and inverse checks |
| [computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied) | *Computational Rheology Trilogy, Vol. II* — frame-indifferent tensor models, Brownian dynamics, shear banding, yield-stress ADMM, log-conformation viscoelastic flow, and suspensions |
| [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced) | *Computational Rheology Trilogy, Vol. III* — viscoelastic PDEs, mixed & spectral elements, curvilinear benchmarks, and mesoscopic melts |
| [rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws) | Stress, finite deformation, elastic solids, viscous & yield-stress liquids, and linear & nonlinear viscoelastic constitutive laws across 16 chapters (following Macosko, 1994, Ch. 1–4) |
| [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing) | Rheological measurement, working equations, corrections, instrument dynamics, and signal analysis across 18 chapters (following Macosko, 1994, Ch. 5–8) |
| **rheology-complex-fluids** *(this repo)* | Microstructural rheology of dilute & concentrated suspensions, emulsions, colloids, fractal gels, polymer solutions, and entangled melts across 16 chapters (following Macosko, 1994, Ch. 10–11) |

**Polymer processing & scientific computing companions**

- [sheet-die-design](https://github.com/ktwyw/sheet-die-design) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [melt-printing](https://github.com/ktwyw/melt-printing): learning polymer extrusion and filament printing by computing.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods in soft matter.
- [engbayesopt](https://github.com/ktwyw/engbayesopt): Bayesian optimization for engineering design and scientific discovery.

## Scope and limitations

- **Part I (Dilute suspensions & emulsions, Ch. 1–5):** Creeping Newtonian suspending liquids with $\mathrm{Re}_p \ll 1$ in the dilute non-interacting regime where $\phi \ll 1$ for spheres and $\phi \lesssim \pi/(6r^2)$ for slender rods, uniform gaps without hindered settling or wall-mobility corrections, axisymmetric rigid spheroids rather than blunt cylinders, and clean-interface small-deformation drops with $D \lesssim 0.2$ (without Marangoni surfactant stresses or coalescence).
- **Part II (Concentrated & colloidal suspensions, Ch. 6–10):** Pairwise unretarded Hamaker, symmetric-electrolyte constant-potential Derjaguin with $\kappa a \gg 1$, and slight-overlap steric potentials; empirical Krieger–Dougherty plateaus with $\phi_{\max}=0.63$ and $0.71$ (without hydrocluster shear thickening or colloidal glass dynamics); frictionless sphere packings; effective hard-sphere mappings below arrest; and rigid lattice aggregation plus single-parameter scalar structure kinetics for thixotropic gels.
- **Part III (Polymeric liquids & melts, Ch. 11–16):** Long flexible chains with $n \gtrsim 50$, lattice excluded-volume scaling, and Flory interpolation; Hookean bead–spring chains with preaveraged Zimm hydrodynamic interaction (theta conditions, unbounded stretch for $\mathrm{Wi} \ge 1/2$, discrete bead cut-off at high frequency); Doi–Edwards independent-alignment reptation without convective constraint release or chain stretch; double reptation for entangled components of comparable length with empirical Cox–Merz shear thinning; thermorheologically simple amorphous melts above $T_g$; and isothermal developed capillary die flow without entrance loss or wall slip (covered in `rheometry-by-computing` and the *Computational Rheology Trilogy*).

## Roadmap

The 16-chapter core book and its 64 worked solutions are complete, and together with [rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws), [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing), and the [Computational Rheology Trilogy](https://github.com/ktwyw/computational-rheology-fundamentals) (Volumes I–III) form a unified computational curriculum across constitutive laws, rheological measurement, complex-fluid microstructure, and viscoelastic continuum mechanics. Possible future additions to `rheology-complex-fluids` include:

- Stokesian Dynamics pair-lubrication benchmarks extending Chapter 7's hard-sphere Brownian dynamics into hydrocluster shear thickening.
- Convective constraint release (CCR) and chain-stretch tube equations (Marrucci–Ianniruberto / Rolie-Poly) extending Chapter 13's basic Doi–Edwards tube model to fast extensional flows.
- Experimental SEC + SAOS benchmark datasets on narrow and bimodal polystyrenes and polybutadienes run through the Chapter 14–16 double-reptation pipeline.

Corrections, additional textbook checks, and suggestions are welcome through the [issue tracker](https://github.com/ktwyw/rheology-complex-fluids/issues).

## Author

Yanwei Wang · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan  
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

## Citing

If you use this book or `rheocomplex` in teaching or research, please cite it using [CITATION.cff](CITATION.cff):

```bibtex
@software{wang2026rheocomplex,
  author  = {Wang, Yanwei},
  title   = {Rheology of Complex Fluids by Computing},
  version = {1.2.0},
  year    = {2026},
  url     = {https://github.com/ktwyw/rheology-complex-fluids}
}
```

## License

- **Code (`rheocomplex/`, `tests/`, `scripts/`, notebook code cells):** [MIT License](LICENSE).
- **Text, figures, animations, and notebook outputs:** [CC BY 4.0](DATA_LICENSE.md). See [DATA_LICENSE.md](DATA_LICENSE.md) for third-party attribution (including the colormap adapted from Josey et al., *Nature* 636, 635–639, 2024).
