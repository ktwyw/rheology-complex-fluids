# Changelog

## 1.0.0 (2026-12-18)

First public release: 16 chapters, each with a solutions notebook, and the package `rheocomplex`. The project is based primarily on C. W. Macosko, *Rheology: Principles, Measurements, and Applications* (Wiley-VCH, 1994), and follows its Chapter 10 on suspensions (J. Mewis and C. W. Macosko) and its Chapter 11 on polymeric liquids (M. Tirrell).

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
- **Checks.** 128 tests; every chapter compares its model with an independent solution and prints the difference.
- **Statements checked.** `docs/errata_check.md` lists the textbook statements that were re-derived or tested
  numerically, with the outcome of each.
