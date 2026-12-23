# Molecular Properties

[Learning guide](LEARNING.md) · [Theory](THEORY.md) · [Source code](src/molprops/core.py) · [References](REFERENCES.md) · [Reproduce the results](VALIDATION.md)

**How does a set of molecular orbitals become a number an experiment can test?** Work through the operators, indices, units and numerical approximations in Python. Derive a formula, implement it with NumPy, then see where it holds and where it fails on a molecule.

[![Open Chapter 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/01-measuring-properties.ipynb) [![Validation](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml/badge.svg)](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml)

## Choose an experiment

Start with [Chapter 01](chapters/01-foundations/01-measuring-properties.md) for the conventions. If you already know Hartree–Fock, try [Chapter 07](chapters/02-electrostatics/07-permanent-dipoles.md) and recover the same dipole from atomic orbitals, grid samples and energy derivatives. For a question about correlation, start with [Chapter 03](chapters/01-foundations/03-reduced-densities.md).

![Energy and occupations during H₂ dissociation in a minimal basis](chapters/01-foundations/figures/03-reduced-densities-1.png)

*In minimal-basis H₂ the restricted determinant keeps two electrons in one orbital. The exact finite-basis singlet develops two comparable occupations as the bond stretches. [Move the bond length in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/03-reduced-densities.ipynb).*

## Read or run Chapters 01–08

Chapter links open the full derivations, Python cells, numerical results, figures, exercises and source references on GitHub. Notebook links open the executed files. In Colab use a fresh CPU runtime and **Run all** to enable the controls. Each notebook includes its own functions and molecular inputs.

| Chapter | Experiment | Notebook | Run |
|:---|:---|:---:|:---:|
| [01 · What does a molecular property measure?](chapters/01-foundations/01-measuring-properties.md) | Rotate CO and H₂O and read a detector projection | [ipynb](notebooks/01-measuring-properties.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/01-measuring-properties.ipynb) |
| [02 · From orbital coefficients to charge and spin](chapters/01-foundations/02-orbital-density.md) | Slice the spin density of triplet O₂ | [ipynb](notebooks/02-orbital-density.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/02-orbital-density.ipynb) |
| [03 · One electron, two electrons and the energy of a pair](chapters/01-foundations/03-reduced-densities.md) | Stretch H₂ and track its two natural occupations | [ipynb](notebooks/03-reduced-densities.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/03-reduced-densities.ipynb) |
| [04 · Rotate the molecule or move the origin?](chapters/01-foundations/04-frames-and-origins.md) | Move the origin in NH₃, NH₄⁺ and CO₂ | [ipynb](notebooks/04-frames-and-origins.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/04-frames-and-origins.ipynb) |
| [05 · How a virtual state polarizes a molecule](chapters/01-foundations/05-perturbation-theory.md) | Truncate the H₂⁺ response and relax LiH | [ipynb](notebooks/05-perturbation-theory.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/05-perturbation-theory.ipynb) |
| [06 · What survives at stationarity?](chapters/01-foundations/06-stationarity.md) | Switch off the moving-basis correction in H₂⁺ | [ipynb](notebooks/06-stationarity.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/06-stationarity.ipynb) |
| [07 · A dipole from three independent routes](chapters/02-electrostatics/07-permanent-dipoles.md) | Bend H₂O and audit the small residual in CO | [ipynb](notebooks/07-permanent-dipoles.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/07-permanent-dipoles.ipynb) |
| [08 · Quadrupoles and the origin of higher moments](chapters/02-electrostatics/08-higher-moments.md) | Move a multipole center while holding a probe fixed | [ipynb](notebooks/08-higher-moments.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/08-higher-moments.ipynb) |

## Where the calculations come from

PySCF supplies Gaussian integrals, SCF orbitals and reference solvers. You assemble quantities such as the spin density, two-electron configuration Hamiltonian, reduced resolvent and Cartesian moments. The [numerical kernels](src/molprops/core.py) are also available for reuse. A test checks their definitions against the standalone notebooks.

- [Learning guide and 60-chapter roadmap](LEARNING.md) covers prerequisites, checkpoints and the planned sections. Chapters 09–60 are future work.
- [Theory and conventions](THEORY.md) connects the equations to array shapes and implementation choices.
- [Geometry records](molecules/README.md) and [numerical checkpoints](benchmarks/README.md) specify what to reproduce.
- [Research exercises](RESEARCH.md) propose controlled extensions with diagnostic tests.
- [References](REFERENCES.md) and [BibTeX](REFERENCES.bib) collect papers, data tables and source readings.

## Run locally

Use Python 3.12. The minimum local workflow from the repository root is

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c environments/reference.txt
python -m pip install -e .
jupyter lab notebooks
```

The [validation guide](VALIDATION.md) explains clean-kernel replay, figure generation and equation checks. The examples use clamped nuclei and finite basis sets. Numerical agreement across routes checks the specified model. Experimental accuracy is a separate question.
