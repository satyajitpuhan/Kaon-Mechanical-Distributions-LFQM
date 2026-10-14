# Mechanical Distributions of the Charged Kaon in the Light-Front Quark Model

Satyajit Puhan · Institute of Physics, Academia Sinica, Taipei

*I am doing this for fun.*

> **Please note.** If you use any of the figures or the code, please cite this repository. If you follow research ethics, I will be happy to work with you and to share the code along with the notes. Contact: puhansatyajit@gmail.com · WhatsApp +886-919 479 591

The energy-momentum tensor of the charged kaon in the self-consistent light-front quark model, with the Bakamjian–Thomas
construction used throughout. From the quark and antiquark gravitational form factors A(Q²) and D(Q²) come the two-dimensional
light-front densities: energy, longitudinal momentum, pressure, shear force and normal force.

Three parameter sets are compared: the linear and harmonic-oscillator sets of the Choi–Ji model, and an optimised set fitted to the
chiral perturbation theory D-term D_K(0) = −0.76 (NLO ChPT, arXiv:2507.05375), f_K = 155.7 MeV and r_K = 0.560 fm. The pion is
computed alongside as a check.

## Results

| set | m_u [GeV] | m_s̄ [GeV] | β [GeV] | f_K [MeV] | D(0) | charge radius [fm] | r_A [fm] | r_D [fm] |
|---|---|---|---|---|---|---|---|---|
| linear | 0.220 | 0.450 | 0.389 | 161.5 | −1.59 | 0.600 | 0.412 | 0.745 |
| harmonic oscillator | 0.250 | 0.480 | 0.342 | 154.6 | −1.22 | 0.620 | 0.448 | 0.737 |
| optimised | 0.376 | 0.472 | 0.317 | 155.7 | −0.76 | 0.560 | 0.462 | 0.609 |

## Layout

| file / folder | content |
|---|---|
| `model.py` | the light-front quark model with unequal quark masses (frame Δ⁺ = 0) and the parameter sets |
| `mass.py` | Choi–Ji variational masses (1S Gaussian) |
| `fit.py` | fit of the optimised set to D_K(0), f_K and r_K |
| `gff.py` | A, D, c̄ and the charge form factor from the EMT matrix element |
| `densities.py` | 2D light-front densities: energy, momentum, pressure, shear and normal force |
| `plots.py` | the figures |
| `checks.py` | sum rules and consistency checks |
| `run.py` | runs everything |
| `emff_compare.py` | charge form factor against data, lattice and the JLab 12 GeV projection |
| `radii_compare.py` | charge and flavour radii against the literature |
| `data/` | results (`formfactors.npz`, `summary.json`, …), experimental and lattice form factors (`data/emff/`), literature radii |
| `figures/` | every figure, PDF and PNG |
| `data_D0751/`, `figures_D0751/` | the same for the earlier fit with D_K(0) = −0.751 |

## Rerun

```
python run.py all        # fit, form factors, tables, densities, figures, checks (about 17 min)
python emff_compare.py
python radii_compare.py
```

Each step of `run.py` also runs on its own: `fit`, `compute`, `tables`, `lf`, `figures`, `check`. Needs numpy, scipy and matplotlib.

The manuscript and third-party papers are not included.

---

© 2026 Satyajit Puhan. All rights reserved.
