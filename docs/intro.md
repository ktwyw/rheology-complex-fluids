# Rheology of Complex Fluids by Computing

**Where the viscosity and viscoelasticity of suspensions, emulsions, and polymeric liquids come from, and the physical regimes over which each law applies — learned by computing in 32 executed Jupyter notebooks.**

```{figure} images/tube_reptation_escape.gif
:name: fig-intro-hero
:width: 96%
:alt: Entangled polymer chain reptating out of its confining tube alongside monodisperse and double-reptation stress relaxation

**Part III in motion (Chapters 13–14):** an entangled polymer chain slides by curvilinear Brownian diffusion out of the tube formed by surrounding chains, shedding stress from its escaped ends (cobalt) while the unvisited tube core $\mu(t)$ (crimson) governs stress relaxation $G(t)/G_N^0$ — contrasting monodisperse Doi–Edwards reptation against Tsenoglou–des Cloizeaux double reptation in a binary melt blend.
```

Suspensions, emulsions, and polymer solutions and melts are the complex fluids of everyday engineering, and their macroscopic rheology emerges directly from what suspended particles, deformable drops, colloidal networks, and entangled macromolecules do in flow. Each chapter asks one physical question, derives and computes the governing model using **`rheocomplex`** (whose 16-module physics core requires **NumPy alone**), and checks every prediction against an independent reference solution.

```{note}
**Relationship to Macosko (1994).** This book follows Chapter 10 on suspension rheology (by Professor Jan Mewis and Professor Christopher W. Macosko) and Chapter 11 on polymeric liquids (by Professor Matthew Tirrell) of Professor Macosko's classic textbook *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, New York, 1994; ISBN 978-0-471-18575-8; [author's page](https://macosko.cems.umn.edu/macosko-textbooks), [publisher's page](https://www.wiley.com/en-us/shop/polymer-science-technology-general/rheology-principles-measurements-and-applications-p-9780471185758)). No text, figure, or table of the textbook is reproduced; statements that were re-derived or checked numerically are catalogued in [Independent checks](errata_check.md).
```

## Where to start

- **Dilute suspensions & emulsions (Part I):** start with [Chapter 1 (Einstein viscosity)](../notebooks/part1_dilute_suspensions/01_einstein.ipynb) and [Chapter 2 (Settling & migration in a gap)](../notebooks/part1_dilute_suspensions/02_gap.ipynb), then follow nonspherical particles in [Chapters 3–4 (Jeffery orbits & spheroid stress)](../notebooks/part1_dilute_suspensions/03_jeffery.ipynb) and deformable interfaces in [Chapter 5 (Emulsions & drops)](../notebooks/part1_dilute_suspensions/05_drops.ipynb).
- **Concentrated & colloidal suspensions (Part II):** start with [Chapter 6 (DLVO & steric forces)](../notebooks/part2_concentrated_suspensions/06_forces.ipynb) and [Chapter 7 (Brownian hard spheres)](../notebooks/part2_concentrated_suspensions/07_hardspheres.ipynb), then explore multimodal formulation in [Chapter 8 (Maximum packing)](../notebooks/part2_concentrated_suspensions/08_packing.ipynb), repulsive effective volume in [Chapter 9 (Stable colloids)](../notebooks/part2_concentrated_suspensions/09_colloids.ipynb), and fractal gel yield in [Chapter 10 (Flocculated suspensions)](../notebooks/part2_concentrated_suspensions/10_flocs.ipynb).
- **Polymeric liquids & melts (Part III):** start with [Chapter 11 (Polymer coils)](../notebooks/part3_polymeric_liquids/11_coils.ipynb) and [Chapter 12 (Dumbbells, Rouse & Zimm chains)](../notebooks/part3_polymeric_liquids/12_chains.ipynb), move to [Chapter 13 (Tube & reptation)](../notebooks/part3_polymeric_liquids/13_reptation.ipynb), [Chapter 14 (Polydispersity & star branching)](../notebooks/part3_polymeric_liquids/14_blends.ipynb), and [Chapter 15 (Time–temperature superposition)](../notebooks/part3_polymeric_liquids/15_temperature.ipynb), and finish with the end-to-end molecular-to-die-flow synthesis in [Chapter 16](../notebooks/part3_polymeric_liquids/16_project.ipynb).
- **Reference pages:** [Notation](notation.md) · [Independent checks](errata_check.md) · [References](references.md).
- **Run interactively:** launch any chapter or worked-solution notebook in Google Colab via its top-of-page badge, or browse the source repository on [GitHub](https://github.com/ktwyw/rheology-complex-fluids).

## Physics in motion

```{figure} images/jeffery_orbit_stress.gif
:name: fig-intro-jeffery
:width: 96%
:alt: Prolate spheroid tumbling in simple shear comparing periodic non-Brownian stress spikes against Brownian orientation damping

**Part I (Chapters 3–4):** a prolate spheroid ($r = 6$) tumbles through Jeffery orbits in simple shear, spending most of its period aligned near the flow axis and generating sharp stresslet spikes during each rapid flip (`jf.phi_planar`), whereas rotary Brownian motion ($\mathrm{Pe} = 15$, `ss.OrientationSolver`) phase-mixes the ensemble into a damped start-up overshoot and steady shear-thinned plateau.
```

```{figure} images/thixotropic_gel_yield.gif
:name: fig-intro-flocs
:width: 96%
:alt: Cluster-cluster fractal colloidal gel rupturing and re-bridging under cyclic shear alongside its thixotropic yield-stress hysteresis loop

**Part II (Chapter 10):** a percolated cluster–cluster fractal colloidal gel ($D \approx 1.8$, `fl.cluster_cluster_aggregation`) ruptures into fluidized flocs during an upward shear-rate sweep and re-bridges during the downward sweep (`fl.evolve_structure`), tracing a genuine structural thixotropic hysteresis loop around the steady yield-stress flow curve.
```

## Chapters & worked solutions

### Part I — Dilute suspensions

| Chapter | Worked Solutions |
|---|---|
| [01. The Einstein viscosity and what a dilute test needs](../notebooks/part1_dilute_suspensions/01_einstein.ipynb) | [Solutions 01](../solutions/part1_dilute_suspensions/01_solutions.ipynb) |
| [02. Where the particles go in a gap: settling, diffusion and migration](../notebooks/part1_dilute_suspensions/02_gap.ipynb) | [Solutions 02](../solutions/part1_dilute_suspensions/02_solutions.ipynb) |
| [03. Jeffery orbits and the orientation of spheroids](../notebooks/part1_dilute_suspensions/03_jeffery.ipynb) | [Solutions 03](../solutions/part1_dilute_suspensions/03_solutions.ipynb) |
| [04. The stress of spheroids: viscosity, normal stresses, extension and oscillation](../notebooks/part1_dilute_suspensions/04_spheroid_stress.ipynb) | [Solutions 04](../solutions/part1_dilute_suspensions/04_solutions.ipynb) |
| [05. Emulsions and drops: viscosity, deformation, relaxation and breakup](../notebooks/part1_dilute_suspensions/05_drops.ipynb) | [Solutions 05](../solutions/part1_dilute_suspensions/05_solutions.ipynb) |

### Part II — Concentrated and colloidal suspensions

| Chapter | Worked Solutions |
|---|---|
| [06. Forces between particles: dispersion, double layer, polymer layers and DLVO](../notebooks/part2_concentrated_suspensions/06_forces.ipynb) | [Solutions 06](../solutions/part2_concentrated_suspensions/06_solutions.ipynb) |
| [07. Brownian hard spheres: two plateaus and the approach to maximum packing](../notebooks/part2_concentrated_suspensions/07_hardspheres.ipynb) | [Solutions 07](../solutions/part2_concentrated_suspensions/07_solutions.ipynb) |
| [08. Size distribution and maximum packing: how to make a concentrated suspension flow](../notebooks/part2_concentrated_suspensions/08_packing.ipynb) | [Solutions 08](../solutions/part2_concentrated_suspensions/08_solutions.ipynb) |
| [09. Stable colloidal suspensions: the effective volume of particles that repel](../notebooks/part2_concentrated_suspensions/09_colloids.ipynb) | [Solutions 09](../solutions/part2_concentrated_suspensions/09_solutions.ipynb) |
| [10. Flocculated suspensions: fractal flocs, gels and yield](../notebooks/part2_concentrated_suspensions/10_flocs.ipynb) | [Solutions 10](../solutions/part2_concentrated_suspensions/10_solutions.ipynb) |

### Part III — Polymeric liquids

| Chapter | Worked Solutions |
|---|---|
| [11. Polymer coils: their size, their overlap and the intrinsic viscosity](../notebooks/part3_polymeric_liquids/11_coils.ipynb) | [Solutions 11](../solutions/part3_polymeric_liquids/11_solutions.ipynb) |
| [12. Dilute solutions: the elastic dumbbell and the Rouse and Zimm chains](../notebooks/part3_polymeric_liquids/12_chains.ipynb) | [Solutions 12](../solutions/part3_polymeric_liquids/12_solutions.ipynb) |
| [13. Entangled polymers: the tube and reptation](../notebooks/part3_polymeric_liquids/13_reptation.ipynb) | [Solutions 13](../solutions/part3_polymeric_liquids/13_solutions.ipynb) |
| [14. Molecular weight distribution and branching](../notebooks/part3_polymeric_liquids/14_blends.ipynb) | [Solutions 14](../solutions/part3_polymeric_liquids/14_solutions.ipynb) |
| [15. Temperature: shift factors and time–temperature superposition](../notebooks/part3_polymeric_liquids/15_temperature.ipynb) | [Solutions 15](../solutions/part3_polymeric_liquids/15_solutions.ipynb) |
| [16. Project: from a polymer sample to its moduli and flow curve](../notebooks/part3_polymeric_liquids/16_project.ipynb) | [Solutions 16](../solutions/part3_polymeric_liquids/16_solutions.ipynb) |

## Companion books

- **The Computational Rheology Trilogy:** [Volume I — Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) · [Volume II — Applied](https://github.com/ktwyw/computational-rheology-applied) · [Volume III — Advanced](https://github.com/ktwyw/computational-rheology-advanced)
- **Constitutive laws & measurement companions:** [rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws) (stress, finite deformation, viscous/plastic liquids, and linear & nonlinear viscoelasticity, following Macosko Ch. 1–4) · [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing) (drag flows, pressure-driven & extensional rheometry, instrument dynamics, and signals, following Macosko Ch. 5–8)
- **Polymer processing & soft matter:** [sheet-die-design](https://github.com/ktwyw/sheet-die-design) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [melt-printing](https://github.com/ktwyw/melt-printing) · [onsager-variational-methods](https://github.com/ktwyw/onsager-variational-methods) · [engbayesopt](https://github.com/ktwyw/engbayesopt)

## Author & license

**Yanwei Wang** · Department of Chemical and Materials Engineering, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [yanwei.wang@nu.edu.kz](mailto:yanwei.wang@nu.edu.kz) · [NU Research Portal](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · GitHub [@ktwyw](https://github.com/ktwyw)

Source repository: [github.com/ktwyw/rheology-complex-fluids](https://github.com/ktwyw/rheology-complex-fluids). Code is licensed under the [MIT License](https://github.com/ktwyw/rheology-complex-fluids/blob/main/LICENSE); text, figures, animations, and notebook outputs are licensed under [CC BY 4.0](https://github.com/ktwyw/rheology-complex-fluids/blob/main/DATA_LICENSE.md).
