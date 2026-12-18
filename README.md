<div align="center">

# Rheology of Complex Fluids by Computing

**Where the viscosity of a suspension or a polymer solution comes from, and how far the simple laws can be trusted: learned by computing.**

[![tests](https://github.com/ktwyw/rheology-complex-fluids/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/rheology-complex-fluids/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/rheology-complex-fluids/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/rheology-complex-fluids/)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-32%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<img src="docs/images/ch01_fig1.png" width="640" alt="Flow about a rigid sphere in extension and decay of the disturbance">

*Chapter 1: streamlines about a rigid sphere in uniaxial extension (left) and the decay of the disturbance velocity with the distance from the sphere (right).*

</div>

Suspensions, emulsions and polymer solutions are the complex fluids of everyday engineering, and their rheology is
explained by what the particles or the molecules do in a flow. This repository teaches that explanation by computing it.
Each chapter derives one result, computes it and checks it against something independent. It contains
**Part I: 5 chapters on dilute suspensions** (the Einstein viscosity, where particles go in a gap, Jeffery
orbits, the stress of spheroids, emulsions and drops), **Part II: 5 chapters on concentrated and colloidal
suspensions** (forces between particles, Brownian hard spheres, mixtures of sizes and maximum packing, stable
colloids, flocculated gels), **Part III: 6 chapters on polymeric liquids** (the size of coils and the intrinsic
viscosity, the dumbbell and the Rouse and Zimm chains, the tube and reptation, molecular weight distribution
and branching, temperature and time–temperature superposition, and a closing project that carries one sample
from its distribution to its flow curve), **worked solutions to all 64 exercises** in
[`solutions/`](solutions), a small tested Python package (**`rheocomplex`**, with NumPy as the only
dependency of its core), a [list of textbook statements that were re-derived or tested](docs/errata_check.md),
and a list of **[suggested references](docs/references.md)**. All 32 notebooks are stored executed.

> **Based on.** This project is based primarily on the textbook by Professor Christopher W. Macosko,
> *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994;
> ISBN 978-0-471-18575-8): see the [author's page on the book](https://macosko.cems.umn.edu/macosko-textbooks) and the
> [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758).
> The chapters here follow the book's Chapter 10 on the rheology of suspensions (by Professor Jan Mewis and
> Professor C. W. Macosko) and its Chapter 11 on the rheology of polymeric liquids (by Professor Matthew Tirrell),
> and are meant to be read with the book at hand. No text, figure or table of the book is reproduced; the
> derivations, the code and the figures were made for this repository, and any errors in them are its own. The project is independent
> and is not affiliated with or endorsed by the authors of the book or the publisher.

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/rheology-complex-fluids
cd rheology-complex-fluids
pip install -e ".[book]"
jupyter lab notebooks/part1_dilute_suspensions/01_einstein.ipynb
```

## Status

Version 1.0.0 is the complete book: 16 chapters with their solutions. Part I covers dilute suspensions and emulsions, Part II concentrated and colloidal suspensions, and Part III polymeric liquids, from the single coil to the flow curve of a melt.

## Why this book?

The textbook laws of complex fluids are short formulas with long assumptions. Here every result is derived, computed and compared with an independent solution: a closed form, a numerical solution of the flow, a convergence study or a simulation. Statements that were tested are logged in [docs/errata_check.md](docs/errata_check.md).

## What the checks show

![checks](docs/images/ch01_fig3.png)

| Check | Model | Reference | Agreement |
|---|---|---|---|
| Stresslet of a sphere in strain (Ch. 1) | closed Stokes solution, $\tfrac{20\pi}{3}\eta a^3\mathbf E$ | method of fundamental solutions (50 to 400 Stokeslets) | $4\times10^{-3}$ to $6\times10^{-10}$ |
| Rotation of a sphere in simple shear (Ch. 1) | half the vorticity; same stresslet as the pure strain | method of fundamental solutions with zero torque | $2\times10^{-11}$ (400 Stokeslets) |
| Einstein coefficient 5/2 (Ch. 1) | $\tfrac{3}{4\pi}\cdot\tfrac{20\pi}{3}\cdot\tfrac12$ | quadrature of the surface traction | $4\times10^{-14}$ |
| Settling and start-up (Ch. 1) | Stokes speed, relaxation time $1.7\ \mu$s for the glass beads | equation of motion with added mass | $3\times10^{-10}$ |
| Steady settling profile (Ch. 2) | exponential profile, Eq. (2.4) | finite-volume solution, 25 to 400 cells | second order, $6\times10^{-5}$ on 400 cells |
| Relaxation to the steady profile (Ch. 2) | $\tau = (h^2/D)/(\mathrm{Pe}^2/4+\pi^2)$ | decay rate of the finite-volume solution | $6\times10^{-4}$ |
| Drift towards the centre (Ch. 2) | Gaussian profile, $\Lambda = Vh/4D$ (assumed drift) | trapezoidal rule and finite volumes | $1\times10^{-7}$ and $3\times10^{-5}$ |
| Rotation of a spheroid (Ch. 3) | Jeffery's equation (3.1) | torque-free Stokes solution by fundamental solutions, $r$ from 0.5 to 5 | $2\times10^{-5}$ ($7\times10^{-4}$ at $r=0.3$) |
| Rotary diffusion (Ch. 3) | exact friction of Perrin, Eq. (3.9) | torque on a rotating spheroid by fundamental solutions | $3\times10^{-4}$ or better |
| Orbits (Ch. 3) | closed solution (3.4), constant $C$ (3.8) | integration of the equation of motion | $1.5\times10^{-11}$ and $7\times10^{-12}$ |
| Brownian orientation (Ch. 3) | closed planar solution (3.14); $\beta\,\mathrm{Pe}/30$ in three dimensions | Fourier collocation; Brownian simulation | $1.8\times10^{-6}$; agreement to $\mathrm{Pe}\approx0.5$ |
| Stresslet of a spheroid (Ch. 4) | closed resistance functions, Eq. (4.5) | torque-free Stokes solution by fundamental solutions, $r$ from 0.5 to 5 | $2\times10^{-6}$ to $4\times10^{-4}$ |
| Orientation in extension (Ch. 4) | spherical harmonics, Eq. (4.11) | exact Boltzmann distribution, Eq. (4.13) | $10^{-15}$ to $7\times10^{-11}$ |
| Orientation in shear (Ch. 4) | spherical harmonics, $l_{\max}=32$ | $l_{\max}=48$; Brownian simulation of Chapter 3 | $10^{-9}$ at $\mathrm{Pe}=100$; within the simulation error |
| Stress relaxation (Ch. 4) | $\lambda = 1/(6D_r)$ | time-dependent solution | decay rate 6.000000 |
| Viscosity of a dilute emulsion (Ch. 5) | Taylor's law from the closed two-phase Stokes field | two-phase Stokes solution by fundamental solutions, $p$ from 0.05 to 20 | $3\times10^{-9}$ |
| Drop deformation (Ch. 5) | normal-stress jump $\tfrac{19p+16}{2(p+1)}\eta_s\,\mathbf n\cdot\mathbf E\cdot\mathbf n$ | the same two-phase solution | $4\times10^{-9}$ |
| Shape relaxation and stress (Ch. 5) | $\tau$, $c_1$ and the two coefficients of Eq. (5.14) | free and relaxing drop by fundamental solutions | $4\times10^{-9}$ |
| Shape dynamics (Ch. 5) | closed steady state, Eq. (5.12) | Runge–Kutta integration; formula of Cox (1969) | order 4, ten figures; 4% for $p=30$ |
| Dispersion energy of two spheres (Ch. 6) | Hamaker's closed form, Eq. (6.1) | numerical integration of the pair energy over the second sphere | $10^{-13}$ ($3\times10^{-9}$ at $H/a=0.01$) |
| Double layer between plates (Ch. 6) | quadrature of the first integral, Eq. (6.9) | finite differences and Newton's method | $10^{-10}$ to $4\times10^{-7}$; second order |
| Double-layer energy of two spheres (Ch. 6) | Derjaguin integral of the Poisson–Boltzmann pressure | small-potential and weak-overlap closed forms in their limits | $3\times10^{-4}$ and $10^{-3}$ |
| Coagulation concentration (Ch. 6) | Eq. (6.13) | numerical search for the vanishing barrier | five figures (15% with the full potential) |
| Viscosity of hard spheres (Ch. 7) | Krieger–Dougherty relation, Eq. (7.1) | numerical integration of $d\eta/\eta=2.5\,d\phi/(1-\phi/\phi_{\max})$; exact expansion to $\phi^2$ | fourth order, $4\times10^{-7}$; 0.12% up to $\phi=0.10$ |
| Hard-sphere fluid at rest (Ch. 7) | Brownian dynamics of 108 hard spheres | Carnahan–Starling equation of state | 1 to 10% low; scatter 2% |
| Brownian stress in shear (Ch. 7) | the same simulation, $\phi=0.3$ | low-shear estimate $\tfrac{12}{5}\phi^2g(2a)$; 54 spheres | same size (0.32 to 0.37 against 0.54); no size effect |
| Maximum packing from data (Ch. 7) | fit of Eq. (7.1) | synthetic data with 3% noise, 200 sets | $0.6300\pm0.0022$ (true 0.63) |
| Random close packing of equal spheres (Ch. 8) | contraction algorithm, 300 spheres | laboratory range 0.60 to 0.64; six contacts per sphere | 0.637; 5.9 to 6.8 neighbours |
| Packing of two sizes (Ch. 8) | ideal limit, Eq. (8.1) | simulated packings, size ratios 2 and 4 | gain 0.025 and 0.042 against 0.233: an upper bound |
| Viscosity of bimodal suspensions (Ch. 8) | Eq. (7.1) with the ideal maximum packing | two-stage argument of Farris, Eq. (8.5) | within 20 to 45% near the optimum |
| Best split by the two-stage argument (Ch. 8) | closed form $\phi_l=\phi_s'=1-\sqrt{1-\phi}$ | numerical minimisation | all printed figures |
| Distance of closest approach (Ch. 9) | bisection of $V(L)=k_BT$, Eq. (9.2) | substitution; explicit two-step formula | $4\times10^{-14}$; formula within $2\times10^{-4}$ at 1 mM |
| Effective hard-sphere size (Ch. 9) | $L$ from Eq. (9.2) | Barker–Henderson diameter; Poisson–Boltzmann potential of Chapter 6 | diameters within 0.3 to 9%; 42.0 against 43.2 nm |
| High-frequency modulus (Ch. 9) | $G=\tfrac{nz}{30}[R^2V''+4RV']$, Eq. (9.7) | numerical lattice sum under shear, 20000 orientations | $7\times10^{-5}$ |
| Fractal dimension of flocs (Ch. 10) | particle–cluster and cluster–cluster aggregation on a lattice | published dimensions 2.5 and 1.75 to 1.8; four independent runs each | $2.40\pm0.12$ and $1.69\pm0.02$ |
| Floc size at the gel point (Ch. 10) | $\xi\propto\phi^{-1/(3-D)}$, Eq. (10.2) | correlation length of simulated gels at four concentrations | exponent $-0.84$ against $-0.76$ to $-0.83$ |
| Stiffness of a chain of bonds (Ch. 10) | $k=\kappa_b/\sum s_i^2$, Eq. (10.7) | numerical equilibrium of the chain; cantilever beam; random walks | $8\times10^{-13}$ (straight), $1\times10^{-6}$ (walks); compliance $\propto$ size$^{4.01}$ |
| Structure kinetics (Ch. 10) | Runge–Kutta solution of Eq. (10.5) | exact step response, Eq. (10.11) | order 4.05; $1.9\times10^{-9}$ with 80 steps |
| Size of ideal chains (Ch. 11) | Monte Carlo sampling of chains with free joints and with a fixed valence angle | exact $\langle r^2\rangle$ (Eq. 11.7), $\langle R_g^2\rangle$ and $\langle r^4\rangle$ | 0.4% (statistical error); fourth-moment ratio to three decimals |
| Self-avoiding walks (Ch. 11) | exact enumeration and the pivot algorithm on the cubic lattice | published numbers of walks; exact $\langle r^2\rangle$; published exponent 0.5876 | counts equal to 10 steps; $16.87\pm0.07$ against 16.82; $\nu=0.595\pm0.002$ for 100 to 1600 steps |
| Expansion factor (Ch. 11) | Newton solution of the Flory equation, local exponent (Eq. 11.12) | substitution, limits, numerical derivative | $10^{-13}$; $5\times10^{-6}$ |
| Hookean dumbbells in shear (Ch. 12) | Brownian dynamics of 200 000 dumbbells | closed second-moment solution (upper-convected Maxwell) | 0.5% at a time step of $0.02\lambda$; first-order error in the time step shown |
| Zimm chain (Ch. 12) | numerical eigenvalues with pre-averaged hydrodynamic interaction | published eigenvalue ratios (Zimm, Roe and Epstein 1956) and Flory constant $2.84\times10^{23}$ mol⁻¹ | ratios within 0.2%; $\Phi$ extrapolates to 2.86 |
| Rouse chain (Ch. 12) | relaxation spectrum from $4\sin^2(i\pi/2N)$ | numerical eigenvalues; sum rule with the radius of gyration of sampled chains | $10^{-15}$; 299.62 against 299.67 |
| Escape from the tube (Ch. 13) | series $\mu(t)=\sum_{\rm odd}(8/p^2\pi^2)e^{-p^2t/\tau_d}$ | 20 000 chains moved step by step along their tubes; numerical integrals of $G(t)$ | 0.011 (one tube segment in 100); $\pi^2/12$ and 6/5 to five digits |
| Scaling of reptation (Ch. 13) | repton model, 400 chains of 6 to 32 reptons | $\tau\propto N^3$, $D_c\propto N^{-1}$, mean length $(N+1)/2$ | exponents 3.08 and $-1.09$; length within 0.01 |
| Strain measure of the tube model (Ch. 13) | mapped Gauss quadrature of Eq. (13.8) | Monte Carlo over 400 000 directions; exact limits; Lodge–Meissner relation | within sampling error; $2\times10^{-5}$ |
| Compliance of a Rouse mixture (Ch. 14) | $J_e^0=\tfrac25M_zM_{z+1}/(M_w\rho RT)$ | sum over the full spectrum of both components | $4\times10^{-4}$ |
| Double reptation (Ch. 14) | spectrum of Eq. (14.8) | Monte Carlo of 400 000 entanglement points | 0.0012 (statistical error) |
| Star polymers (Ch. 14) | contraction factor $(3f-2)/f^2$; first-passage time of arm retraction | sampled star conformations; Brownian simulation extrapolated in the time step | 1 to 1.5% (finite arms); 1.67 against 1.72 |
| Shift factors from isotherms (Ch. 15) | model-free shifting of nine synthetic isotherms onto a master curve | the shift factors and WLF constants put in; 40 repetitions | 0.015 decade; $C_1=5.22\pm0.06$ against 5.26 |
| WLF identities (Ch. 15) | change of reference, free-volume form, apparent activation energy | direct evaluation and numerical derivative | $10^{-15}$; $10^{-10}$ |
| A melt from its molecular data (Ch. 16) | double reptation spectrum, Cox–Merz flow curve, WLF shift, capillary integral | synthetic isotherms reduced by model-free shifting; reptation kernel; exact capillary results; Monte Carlo | shifts 0.03 decade; $\eta_0$ 1.4%; capillary 0.02%; uncertainties within 6% of linear propagation |

## Gallery

<table>
<tr>
<td><img src="docs/images/ch01_fig1.png" alt="Chapter 1, Figure 1.1"></td>
<td><img src="docs/images/ch01_fig2.png" alt="Chapter 1, Figure 1.2"></td>
</tr>
<tr>
<td align="center">Ch. 1: flow about a sphere in extension</td>
<td align="center">Ch. 1: the Einstein law and its limit</td>
</tr>
<tr>
<td><img src="docs/images/ch02_fig1.png" alt="Chapter 2, Figure 2.1"></td>
<td><img src="docs/images/ch02_fig2.png" alt="Chapter 2, Figure 2.2"></td>
</tr>
<tr>
<td align="center">Ch. 2: settling profiles and their formation</td>
<td align="center">Ch. 2: Péclet number and migration limits</td>
</tr>
<tr>
<td><img src="docs/images/ch03_fig1.png" alt="Chapter 3, Figure 3.1"></td>
<td><img src="docs/images/ch03_fig2.png" alt="Chapter 3, Figure 3.2"></td>
</tr>
<tr>
<td align="center">Ch. 3: Jeffery orbits of a spheroid</td>
<td align="center">Ch. 3: rotary diffusion and Brownian orientation</td>
</tr>
<tr>
<td><img src="docs/images/ch04_fig1.png" alt="Chapter 4, Figure 4.1"></td>
<td><img src="docs/images/ch04_fig2.png" alt="Chapter 4, Figure 4.2"></td>
</tr>
<tr>
<td align="center">Ch. 4: stress coefficients and the viscosity along an orbit</td>
<td align="center">Ch. 4: material functions of Brownian spheroids</td>
</tr>
<tr>
<td><img src="docs/images/ch05_fig1.png" alt="Chapter 5, Figure 5.1"></td>
<td><img src="docs/images/ch05_fig2.png" alt="Chapter 5, Figure 5.2"></td>
</tr>
<tr>
<td align="center">Ch. 5: flow in and around a drop, and the coefficients</td>
<td align="center">Ch. 5: drop deformation and the moduli of a blend</td>
</tr>
<tr>
<td><img src="docs/images/ch06_fig1.png" alt="Chapter 6, Figure 6.1"></td>
<td><img src="docs/images/ch06_fig2.png" alt="Chapter 6, Figure 6.2"></td>
</tr>
<tr>
<td align="center">Ch. 6: dispersion attraction and double-layer pressure</td>
<td align="center">Ch. 6: DLVO potential, barrier and stability ratio</td>
</tr>
<tr>
<td><img src="docs/images/ch07_fig1.png" alt="Chapter 7, Figure 7.1"></td>
<td><img src="docs/images/ch07_fig2.png" alt="Chapter 7, Figure 7.2"></td>
</tr>
<tr>
<td align="center">Ch. 7: plateau viscosities and flow curves of hard spheres</td>
<td align="center">Ch. 7: Brownian dynamics: pressure and Brownian viscosity</td>
</tr>
<tr>
<td><img src="docs/images/ch08_fig1.png" alt="Chapter 8, Figure 8.1"></td>
<td><img src="docs/images/ch08_fig2.png" alt="Chapter 8, Figure 8.2"></td>
</tr>
<tr>
<td align="center">Ch. 8: maximum packing of two sizes and a simulated packing</td>
<td align="center">Ch. 8: viscosity of bimodal suspensions</td>
</tr>
<tr>
<td><img src="docs/images/ch09_fig1.png" alt="Chapter 9, Figure 9.1"></td>
<td><img src="docs/images/ch09_fig2.png" alt="Chapter 9, Figure 9.2"></td>
</tr>
<tr>
<td align="center">Ch. 9: repulsion, closest approach and effective volume</td>
<td align="center">Ch. 9: second electroviscous effect and viscosity against salt</td>
</tr>
<tr>
<td><img src="docs/images/ch10_fig1.png" alt="Chapter 10, Figure 10.1"></td>
<td><img src="docs/images/ch10_fig2.png" alt="Chapter 10, Figure 10.2"></td>
</tr>
<tr>
<td align="center">Ch. 10: aggregates grown by two rules</td>
<td align="center">Ch. 10: scaling of flocs, gels and their modulus</td>
</tr>
<tr>
<td><img src="docs/images/ch11_fig1.png" alt="Chapter 11, Figure 11.1"></td>
<td><img src="docs/images/ch11_fig2.png" alt="Chapter 11, Figure 11.2"></td>
</tr>
<tr>
<td align="center">Ch. 11: a random walk, a self-avoiding walk and the effect of the valence angle</td>
<td align="center">Ch. 11: swelling, intrinsic viscosity and concentration regimes</td>
</tr>
<tr>
<td><img src="docs/images/ch12_fig1.png" alt="Chapter 12, Figure 12.1"></td>
<td><img src="docs/images/ch12_fig2.png" alt="Chapter 12, Figure 12.2"></td>
</tr>
<tr>
<td align="center">Ch. 12: dumbbells at rest and in shear, and start-up of shear</td>
<td align="center">Ch. 12: extension, relaxation spectra and moduli of Rouse and Zimm chains</td>
</tr>
<tr>
<td><img src="docs/images/ch13_fig1.png" alt="Chapter 13, Figure 13.1"></td>
<td><img src="docs/images/ch13_fig2.png" alt="Chapter 13, Figure 13.2"></td>
</tr>
<tr>
<td align="center">Ch. 13: survival of the tube and the repton simulation</td>
<td align="center">Ch. 13: moduli, viscosity, damping function and steady stresses of the tube model</td>
</tr>
<tr>
<td><img src="docs/images/ch14_fig1.png" alt="Chapter 14, Figure 14.1"></td>
<td><img src="docs/images/ch14_fig2.png" alt="Chapter 14, Figure 14.2"></td>
</tr>
<tr>
<td align="center">Ch. 14: two distributions with the same averages, and the loss modulus of a binary mixture</td>
<td align="center">Ch. 14: viscosity, compliance, flow curve and star relaxation</td>
</tr>
<tr>
<td><img src="docs/images/ch15_fig1.png" alt="Chapter 15, Figure 15.1"></td>
<td><img src="docs/images/ch15_fig2.png" alt="Chapter 15, Figure 15.2"></td>
</tr>
<tr>
<td align="center">Ch. 15: isotherms and their master curve</td>
<td align="center">Ch. 15: shift factors, activation energy and the WLF fit</td>
</tr>
<tr>
<td><img src="docs/images/ch16_fig1.png" alt="Chapter 16, Figure 16.1"></td>
<td><img src="docs/images/ch16_fig2.png" alt="Chapter 16, Figure 16.2"></td>
</tr>
<tr>
<td align="center">Ch. 16: a sample, its moduli and its flow curves</td>
<td align="center">Ch. 16: pressure in a die and the uncertainty of the answer</td>
</tr>
</table>

## Installation

```bash
pip install -e ".[book]"      # notebooks and book build
pip install -e ".[test]"      # tests only
```

## Quick start

```python
from rheocomplex import einstein as ein

print(ein.relative_viscosity_einstein(0.03))                 # 1.075
# assumed 1 micrometre latex in water, sample height 50 mm
print(ein.settling_time(0.05, 0.5e-6, 50.0, 1e-3))           # seconds to settle through 10% of the height
```

## What's inside

### Part I. Dilute suspensions

| Chapter | Topics | Checked against |
|---|---|---|
| [1. The Einstein viscosity and what a dilute test needs](notebooks/part1_dilute_suspensions/01_einstein.ipynb) | Stokes flow about a sphere in strain, stresslet, Einstein law, second-order term, intrinsic viscosity, settling, inertia and gap limits | method of fundamental solutions, quadrature, equation of motion with added mass |
| [2. Where the particles go in a gap](notebooks/part1_dilute_suspensions/02_gap.ipynb) | conservation equation with drift and diffusion, settling Péclet number, steady profile, relaxation time, migration number of Ho and Leal, assumed linear drift | exact cosine mode, closed-form steady profile (second order), eigenvalue, Gaussian profile |
| [3. Jeffery orbits and the orientation of spheroids](notebooks/part1_dilute_suspensions/03_jeffery.ipynb) | Jeffery's equation, orbits in and out of the plane of shear, exact rotary diffusion of a spheroid, rotational Péclet number, planar and three-dimensional Brownian orientation | torque-free Stokes solutions, Perrin's friction, closed planar solution, Fourier collocation, Brownian simulation |
| [4. The stress of spheroids: viscosity, normal stresses, extension and oscillation](notebooks/part1_dilute_suspensions/04_spheroid_stress.ipynb) | stresslet of a spheroid, Brownian stress, orientation distribution by spherical harmonics, intrinsic viscosity and normal stresses in shear, extension and compression, dynamic viscosity | Stokes solutions by fundamental solutions, exact Boltzmann distribution in extension, convergence in the harmonics, Brownian simulation, formulas for long rods |
| [5. Emulsions and drops: viscosity, deformation, relaxation and breakup](notebooks/part1_dilute_suspensions/05_drops.ipynb) | viscosity ratio and capillary number, flow in and around a spherical drop, Taylor's viscosity, deformation, small-deformation dynamics of the shape, interfacial stress, first normal stress difference, dynamic moduli, breakup estimate | two-phase Stokes solution by fundamental solutions (six coefficients), finite-difference test of the closed fields, order of the time integration, formula of Cox |

Solutions: [Chapter 1](solutions/part1_dilute_suspensions/01_solutions.ipynb) · [Chapter 2](solutions/part1_dilute_suspensions/02_solutions.ipynb) · [Chapter 3](solutions/part1_dilute_suspensions/03_solutions.ipynb) · [Chapter 4](solutions/part1_dilute_suspensions/04_solutions.ipynb) · [Chapter 5](solutions/part1_dilute_suspensions/05_solutions.ipynb)

### Part II. Concentrated and colloidal suspensions

| Chapter | Topics | Checked against |
|---|---|---|
| [6. Forces between particles: dispersion, double layer, polymer layers and DLVO](notebooks/part2_concentrated_suspensions/06_forces.ipynb) | Hamaker attraction of spheres, Debye length, Poisson–Boltzmann equation between plates, Derjaguin approximation, DLVO potential, barrier and secondary minimum, stability ratio, critical coagulation concentration, mixing model of steric repulsion, force groups | numerical integration over the spheres, finite-difference Poisson–Boltzmann solution, closed limits of the sphere energy, numerical search for coagulation |
| [7. Brownian hard spheres: two plateaus and the approach to maximum packing](notebooks/part2_concentrated_suspensions/07_hardspheres.ipynb) | Krieger–Dougherty relation and its origin, low- and high-shear plateaus, reduced stress and the flow curve, hard-sphere equation of state and contact value, Brownian stress, Brownian dynamics of hard spheres in shear, sensitivity to the volume fraction | numerical integration, exact second-order expansion, Carnahan–Starling equation of state, system-size test, recovery of the parameters from synthetic data |
| [8. Size distribution and maximum packing: how to make a concentrated suspension flow](notebooks/part2_concentrated_suspensions/08_packing.ipynb) | ideal packing of two and more sizes, simulated random close packings of one and two sizes, viscosity of bimodal suspensions through the maximum packing and by the two-stage argument, maximum packing of fibres, extensional viscosity of aligned fibres | laboratory packing fractions and contact numbers, dependence on the parameters of the simulation, closed limits, agreement of two routes to the viscosity |
| [9. Stable colloidal suspensions: the effective volume of particles that repel](notebooks/part2_concentrated_suspensions/09_colloids.ipynb) | effective hard-sphere size from a soft repulsion, second electroviscous effect, viscosity and arrest through the effective volume fraction, shear thinning of charged suspensions, steric layers, high-frequency modulus from the pair potential | exact solution and explicit formula for the closest approach, Barker–Henderson diameter, Poisson–Boltzmann potential, numerical modulus of a lattice |
| [10. Flocculated suspensions: fractal flocs, gels and yield](notebooks/part2_concentrated_suspensions/10_flocs.ipynb) | fractal flocs by particle–cluster and cluster–cluster aggregation, floc size at the gel point, stiffness of a floc, concentration laws of modulus, limit of linearity and yield stress, structure kinetics, flow curves with a minimum, thixotropy | published fractal dimensions with run-to-run scatter, correlation length of simulated gels, numerical chain equilibrium and the cantilever beam, exact step response |

Solutions: [Chapter 6](solutions/part2_concentrated_suspensions/06_solutions.ipynb) · [Chapter 7](solutions/part2_concentrated_suspensions/07_solutions.ipynb) · [Chapter 8](solutions/part2_concentrated_suspensions/08_solutions.ipynb) · [Chapter 9](solutions/part2_concentrated_suspensions/09_solutions.ipynb) · [Chapter 10](solutions/part2_concentrated_suspensions/10_solutions.ipynb)

### Part III. Polymeric liquids

| Chapter | Topics | Checked against |
|---|---|---|
| [11. Polymer coils: their size, their overlap and the intrinsic viscosity](notebooks/part3_polymeric_liquids/11_coils.ipynb) | freely jointed and fixed-angle chains, characteristic ratio and statistical segment, Gaussian distribution, self-avoiding walks, Flory expansion factor, Flory–Fox relation and Mark–Houwink exponent, Huggins and Martin equations, overlap concentration, blobs and the semidilute solution | exact chain averages, published counts of self-avoiding walks and the published swelling exponent, limits of the Flory equation |
| [12. Dilute solutions: the elastic dumbbell and the Rouse and Zimm chains](notebooks/part3_polymeric_liquids/12_chains.ipynb) | Langevin equation of the elastic dumbbell, second-moment equation and the upper-convected Maxwell model, shear, extension and start-up, Brownian dynamics, Rouse normal modes, pre-averaged hydrodynamic interaction (Zimm), intrinsic viscosity and the Flory constant, relaxation time from intrinsic viscosity | closed dumbbell results, exact and published eigenvalues, published Flory constant, sum rules |
| [13. Entangled polymers: the tube and reptation](notebooks/part3_polymeric_liquids/13_reptation.ipynb) | plateau modulus and entanglement spacing, the tube, reptation as one-dimensional diffusion, relaxation modulus, viscosity and self-diffusion with their molar-mass dependence, contour length fluctuations and the exponent 3.4, repton simulation, strain measure and damping function, steady shear and extension | direct simulation of the escape from the tube, sum rules, exponents of the repton model, Monte Carlo orientation averages and exact limits |
| [14. Molecular weight distribution and branching](notebooks/part3_polymeric_liquids/14_blends.ipynb) | averages of a distribution, log-normal and most probable distributions, Rouse mixtures, linear and double reptation mixing rules, viscosity and compliance of blends, Cox–Merz flow curves, star polymers: size, arm retraction, dynamic dilution | exact averages, exact Rouse sum rule, Monte Carlo of the mixing rule, sampled stars, Brownian first-passage simulation |
| [15. Temperature: shift factors and time–temperature superposition](notebooks/part3_polymeric_liquids/15_temperature.ipynb) | why superposition follows from the molecular models, free volume and the WLF equation, change of reference temperature, apparent activation energy, vertical shift, Fox–Flory relation, master curves by shifting, fits of shift factors, thermorheological complexity | exact identities, recovery of known shifts and constants from noisy data, a material with two temperature dependences |
| [16. Project: from a polymer sample to its moduli and flow curve](notebooks/part3_polymeric_liquids/16_project.ipynb) | viscosity-average molar mass, the time of each chain, the spectrum of a mixture, moduli, flow curve and its temperature dependence, pressure drop in a capillary die, propagation of the uncertainty of the molecular inputs | a simulated set of isothermal measurements, the reptation kernel, the steady shear stress of the tube model, exact capillary results, Monte Carlo against linear propagation |

Solutions: [Chapter 11](solutions/part3_polymeric_liquids/11_solutions.ipynb) · [Chapter 12](solutions/part3_polymeric_liquids/12_solutions.ipynb) · [Chapter 13](solutions/part3_polymeric_liquids/13_solutions.ipynb) · [Chapter 14](solutions/part3_polymeric_liquids/14_solutions.ipynb) · [Chapter 15](solutions/part3_polymeric_liquids/15_solutions.ipynb) · [Chapter 16](solutions/part3_polymeric_liquids/16_solutions.ipynb)

## The package

The core modules need NumPy alone.

| Module | Chapter | Purpose |
|---|---|---|
| `rheocomplex.einstein` | 1 | closed Stokes field of a sphere in strain, surface traction, stresslet, Einstein and second-order laws, settling time, particle Reynolds number, window of a dilute test, intrinsic-viscosity extrapolation |
| `rheocomplex.gap` | 2 | Stokes–Einstein coefficient, sedimentation length, settling Péclet number, steady and Gaussian profiles, relaxation time, migration number, finite-volume solver of the transport equation across a gap |
| `rheocomplex.jeffery` | 3 | Jeffery's equation, planar closed solution, period, orbit constant, time fractions, exact rotational friction and rotary diffusion of a spheroid, planar steady distribution (quadrature and Fourier collocation), small-$\mathrm{Pe}$ limit, Brownian simulation of the orientation |
| `rheocomplex.spheroid_stress` | 4 | resistance functions of a spheroid, coefficients of the particle stress, Galerkin solver for the orientation distribution in any linear flow (steady and time-dependent), intrinsic viscosity and normal stresses in shear, extensional viscosity from the Boltzmann distribution, dynamic viscosity |
| `rheocomplex.drops` | 5 | Taylor viscosity, closed velocity and pressure fields in and around a drop, deformation, small-deformation shape equation and its steady state in shear, Runge–Kutta integration, particle stress to first order, first normal stress coefficient, dynamic viscosity, breakup estimate |
| `rheocomplex.forces` | 6 | Debye length, Hamaker energy of two spheres and its limits, Poisson–Boltzmann mid-plane potential and pressure between plates, Derjaguin integral for spheres, closed double-layer formulas, DLVO sum, barrier, stability ratio, coagulation concentration, steric mixing energy, force groups |
| `rheocomplex.hardspheres` | 7 | Krieger–Dougherty relation and its inverse, second-order coefficients, flow curve at given stress or rate, Carnahan–Starling equation of state and contact value, Brownian dynamics of hard spheres in shear with the collision stress, fit of the maximum packing |
| `rheocomplex.packing` | 8 | ideal binary and multimodal packing, random close packing of one or two sizes by contraction, contact numbers, viscosity of bimodal suspensions (packing route and Farris), extensional viscosity of aligned fibres |
| `rheocomplex.colloids` | 9 | screened Coulomb repulsion, distance of closest approach, Barker–Henderson diameter, effective volume fractions, coefficient of $\phi^2$ for charged spheres, low-shear viscosity, closest approach in shear, high-frequency modulus |
| `rheocomplex.flocs` | 10 | particle–cluster and cluster–cluster aggregation on a lattice, fractal dimension, pair counts and correlation length, floc size at the gel point, exponents of modulus and limit of linearity, stiffness of a chain of bonds, structure-kinetics model of yield and thixotropy |
| `rheocomplex.coils` | 11 | Monte Carlo sampling of ideal chains with exact averages, enumeration and pivot sampling of self-avoiding walks, Flory expansion factor, Flory–Fox, Huggins and Martin relations, overlap concentration and blob exponents |
| `rheocomplex.chains` | 12 | Hookean dumbbell (moment equation, closed material functions, Brownian dynamics), Rouse and Zimm spectra, moduli, Flory constant, relaxation time from intrinsic viscosity, Brownian dynamics of a free-draining chain |
| `rheocomplex.reptation` | 13 | plateau modulus, tube survival and linear viscoelastic functions of reptation, fluctuation correction, walker and repton simulations, strain measure with independent alignment, steady shear and extension integrals |
| `rheocomplex.blends` | 14 | averages and model distributions, linear and double reptation spectra, viscosity, compliance and Cox–Merz flow curve of mixtures, Rouse mixtures, star contraction factor, arm retraction potential, first-passage times and star relaxation |
| `rheocomplex.temperature` | 15 | Arrhenius and WLF shift factors, free-volume relations, change of reference, apparent activation energy, vertical shift, Fox–Flory relation, shifting of isotherms to a master curve, fits of shift factors |
| `rheocomplex.sample` | 16 | from weight fractions to the melt spectrum (chain times, double reptation, strand modes), moduli, crossover, Cox–Merz flow curve, temperature shift of a spectrum, viscosity-average molar mass, flow rate and pressure drop in a capillary |
| `rheocomplex.reference` | all | reference solutions used in the checks: Stokes flow about a sphere and about a spheroid by fundamental solutions (angular velocity, torque, stresslet), two-phase Stokes flow in and around a drop, settling with added mass, finite-difference Poisson–Boltzmann solution between plates, Hamaker energy by quadrature, shear modulus of a lattice by direct summation, stiffness of a chain of bonds from its equations of equilibrium (needs SciPy) |
| `rheocomplex.plotting` | all | figure style and helpers (the only module that imports Matplotlib) |

## Repository layout

```
rheocomplex/    package          notebooks/    executed chapters
solutions/      executed solutions        tests/        pytest
docs/           intro, notation, references, errata check, images
scripts/        gallery script            .github/      workflows
```

## Suggested references

The book on which this project is based: Macosko, C. W. (1994). *Rheology: Principles, Measurements, and Applications.* Wiley-VCH, New York ([author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)).

The original papers and the other books are listed in [docs/references.md](docs/references.md).

## Companion books

- [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing): the measurement of rheological properties and the correction of instrument formulas.
- [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals):
  Volume I of the Computational Rheology trilogy: constitutive laws, channel flows, viscoelastic memory
  and inverse checks.
- [computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied): Volume II: constitutive
  models, Brownian dynamics, log-conformation solvers, yield-stress flow, suspensions and microrheology.
- [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced): Volume III: viscoelastic
  partial differential equations, mixed and spectral elements, benchmarks and mesoscopic melts.
- [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods): variational methods
  in soft matter.

## Scope and limitations

- **Chapter 1.** Rigid spheres in a Newtonian liquid at zero Reynolds number, without Brownian motion or interactions for the Einstein law; the coefficients 6.2 and 7.6 of the $\phi^2$ term are literature values and not recomputed; the inertial correction is not computed, and the limits of the dilute window are rules of thumb, partly assumed; the suspensions of the application are assumed, and the data synthetic.
- **Chapter 2.** Non-interacting spheres with the Stokes–Einstein coefficient at 298.15 K (assumed) in a uniform gap; no hindered settling, no wall effect on mobility; the migration number of Ho and Leal is quoted, not derived, and the drift toward the centre is an assumed linear form; the cell, the latex and the glass beads are assumed.
- **Chapter 3.** Rigid spheroids in a Newtonian liquid at zero Reynolds number, without interactions or walls; the planar model is an idealisation and the three-dimensional distribution is computed by simulation only up to $\mathrm{Pe}=10$ (the large-$\mathrm{Pe}$ drift between orbits is not analysed); real rods and fibres are cylinders, not spheroids; the rod, the fibre and the liquids of the application are assumed.
- **Chapter 4.** Rigid spheroids in a Newtonian liquid, dilute in the sense that rods do not meet (roughly $\phi<\pi/6r^2$, assumed); real rods and platelets are not spheroids; results at $\mathrm{Pe}>100$ need more harmonics than the default; flexible particles, polydispersity and non-Brownian steady states are not treated; the rod, the platelets and their liquids are assumed.
- **Chapter 5.** Dilute emulsion of two Newtonian liquids with a clean interface and small deformation (quantitative for $D$ below about 0.2); no surfactant effects, coalescence, or second-order terms (second normal stress difference, rate dependence in extension); the breakup criterion is an order-of-magnitude estimate; the emulsion, the blend and the bubbly syrup are assumed.
- **Chapter 6.** Pair potentials of equal spheres: unretarded Hamaker attraction, constant-potential double layers in a symmetric electrolyte with the Derjaguin approximation ($\kappa a\gg1$), and a mixing model of polymer layers at slight overlap; no hydrodynamic resistance, depletion, charge regulation or specific ion effects; Hamaker constants, potentials and layer properties are assumed, and predictions of stability are estimates.
- **Chapter 7.** Equal hard spheres with Brownian motion; Eq. (7.1) and the flow curve are empirical, with $\phi_{\max}=0.63$ and 0.71 and an assumed critical reduced stress of 0.04; no shear thickening, crystallisation, glass transition or normal stresses; the simulation has no hydrodynamic interactions and only 108 spheres; the latex is assumed.
- **Chapter 8.** Frictionless spheres of one or two sizes without colloidal forces; the ideal packing formula is an upper bound for finite size ratios; the simulated packings depend on the contraction rate and contain few large spheres; the viscosity carries the sensitivity of Eq. (7.1) near $\phi_{\max}$; the fibre results rest on two reported packing fractions and on aligned straight fibres; the target viscosity of the application is assumed.
- **Chapter 9.** Effective hard-sphere description of repulsive particles (reliable for $\kappa a$ above about 5 and below the arrest concentration); weak-overlap potential with an assumed constant surface potential; Eq. (9.4) is quoted and contains far-field hydrodynamics only; the shear-thinning estimate has an assumed numerical factor; the modulus assumes affine deformation of twelve neighbours; no primary electroviscous effect, no deformable layers, no colloidal-crystal dynamics.
- **Chapter 10.** Scaling relations for gels of fractal flocs: exponents only, with assumed $D$ and $x$, valid while the flocs are much larger than a particle (below about 10% by volume); lattice simulations with rigid irreversible bonds, without rotation, restructuring, sedimentation or hydrodynamics (dimensions within 6% of published values); the yield-stress exponent rests on $\sigma_y\approx G\gamma_c$; the structure-kinetics model has one structural variable, assumed parameters and no elasticity below yield.
- **Chapter 11.** Flexible chains only, long enough for the random-walk limit (above about 50 bonds); excluded volume on a lattice (universal exponent, non-universal prefactors); the Flory equation is a one-constant interpolation; the intrinsic viscosity treats the coil as an impermeable sphere with an empirical $\Phi$; overlap and semidilute relations are scaling laws without prefactors; all parameters of the polystyrene-like example are assumed.
- **Chapter 12.** Hookean springs: viscosity and $\Psi_1$ independent of shear rate, $\Psi_2=0$, unbounded stretching in extension for $Wi\ge1/2$ (valid for $Wi$ below about one in shear); pre-averaged hydrodynamic interaction without excluded volume (theta conditions); independent chains ($c[\eta]\ll1$); the high-frequency end of bead–spring spectra is an artefact of the number of beads.
- **Chapter 13.** Monodisperse linear chains with more than about ten entanglements; pure reptation overestimates times and viscosities (fluctuation correction is a one-term estimate that overcorrects below $Z\approx10$); fixed tube (no constraint release); independent alignment and no chain stretch, so the steady-shear maximum, the slope $-3/2$ and the bounded tensile stress are artefacts; $M_e$ without the factor 4/5; all material values assumed.
- **Chapter 14.** From a known distribution to rheology only. Double reptation needs all components entangled and not too far apart in length (no constraint release beyond the rule); computed compliances of broad samples are trends; the flow curve rests on the empirical Cox–Merz rule; the star model uses one diffusion coefficient for the arm end and underestimates the exponential coefficient for short arms; combs, trees and nonlinear effects of branching are not treated.
- **Chapter 15.** Thermorheologically simple materials only (one friction coefficient): not blends with different glass temperatures, block copolymers, structured or crystallising systems, or data close to $T_g$; WLF constants are correlated, tied to a reference temperature and reliable from $T_g$ to about $T_g+100$ K; free-volume values assume $B=1$; synthetic data with constant relative noise and no instrument artefacts.
- **Chapter 16.** A consistent estimate from assumed molecular data, not a prediction: linear chains with one friction coefficient, an assumed log-normal distribution, a simple crossover to Rouse behaviour below four entanglements, the Cox–Merz rule (the tube model itself gives up to 60% less at high rates), no entrance loss, pressure dependence or viscous heating in the die, and wall stresses near the plateau modulus are outside the model.

## Roadmap

The book is complete with Chapter 16. A further book in the same form, on constitutive laws, is in preparation. Corrections and suggestions are welcome through the issue tracker.

## Author

Yanwei Wang, yanwei.wang@nu.edu.kz, ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833).

## Citing

See `CITATION.cff`.

## License

Code: MIT (`LICENSE`). Text, figures and notebook outputs: CC BY 4.0 (`DATA_LICENSE.md`).
