# Molecular Properties

[Learning guide](LEARNING.md) · [Theory](THEORY.md) · [Source code](src/molprops/core.py) · [References](REFERENCES.md) · [Reproduce the results](VALIDATION.md)

**How does a set of molecular orbitals become a number an experiment can test?** Work through the operators, indices, units and numerical approximations in Python. Derive a formula, implement it with NumPy, then see where it holds and where it fails on a molecule.

[![Open Chapter 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/01-measuring-properties.ipynb) [![Validation](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml/badge.svg)](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml)

**18 complete chapters** · [01–06 Foundations](chapters/01-foundations) · [07–12 Electrostatics and induction](chapters/02-electrostatics) · [13–18 Response and derivatives](chapters/03-response-and-derivatives)

## What do molecular properties tell us?

Consider a water molecule. Its dipole describes how its positive and negative charges are separated. Its polarizability tells us how the electron cloud changes when a field is applied. Its forces tell us which way the atoms tend to move. Its Hessian tells us how those forces change when a bond stretches or an angle bends. Each question uses the same nuclei and electrons, with a different measurement or perturbation.

### What is already present in the molecule?

| Quantity | Physical question | How to calculate and interpret it |
|---|---|---|
| [Electron and spin densities](chapters/01-foundations/02-orbital-density.md) | Where are the electrons and where is there excess spin? | Square occupied orbital amplitudes and weight by occupation. In triplet O₂ the total density integrates to 16 electrons and the alpha minus beta density integrates to two. A slice shows spatial structure, while a count requires the full volume. |
| [One- and two-electron density matrices](chapters/01-foundations/03-reduced-densities.md) | What information is needed to calculate an operator average? | A one-electron operator contracts with a one-particle matrix. Electron repulsion depends on electron pairs. Stretching H₂ exposes the difference between a correct electron count and a correct pair energy. |
| [Permanent dipole](chapters/02-electrostatics/07-permanent-dipoles.md) | How strongly does a uniform field favor one orientation? | Sum the nuclear and electronic first moments. Report a signed component with an axis or a magnitude in debye. An ion also needs a specified origin. A small total can result from cancellation of two large terms. |
| [Quadrupole and octupole](chapters/02-electrostatics/08-higher-moments.md) | What does a distant charge detect beyond the dipole? | Form second and third charge moments and remove traces in a stated convention. CO₂ has no permanent dipole, yet the potential along its axis differs from the potential to its side. |
| [Potential and electric field](chapters/02-electrostatics/09-potential-and-field.md) | What energy and force would a passive positive probe experience here? | Multiply potential by charge to get energy and field by charge to get force. The field is the negative spatial gradient of the potential. An extremum along one path says nothing about transverse components. |
| [Distributed moments](chapters/02-electrostatics/10-distributed-multipoles.md) | Can a handful of atomic sites represent an entire density? | Partition the density and test the model on exterior points. Atomic charges depend on the partition. Matching the molecular dipole alone does not guarantee an accurate potential. |

### What changes when the molecule is perturbed?

Let E be the total electronic ground-state energy including nuclear repulsion, F a uniform electric field, and R the nuclear coordinates. Each derivative below holds the other independent variable fixed. Indices i, j, α and β label Cartesian directions. A and B label atoms.

```math
\mu_i=-\frac{\partial E}{\partial F_i},\qquad
\alpha_{ij}=-\frac{\partial^2E}{\partial F_i\partial F_j},\qquad
f_{A\alpha}=-\frac{\partial E}{\partial R_{A\alpha}},\qquad
K_{A\alpha,B\beta}=\frac{\partial^2 E}{\partial R_{A\alpha}\partial R_{B\beta}} .
```

| Quantity | Physical interpretation | Example to try |
|---|---|---|
| [Static polarizability](chapters/02-electrostatics/11-static-polarizability.md) | The induced dipole per weak applied field, with nuclei clamped. One tensor column records the three dipole changes caused by a field along one axis. The trace divided by three gives the orientational average. | Tilt N₂ and recover transverse terms. Then add diffuse basis functions to see why representing the density tail matters. |
| [Induction energy](chapters/02-electrostatics/12-induction.md) | The energy gained when a field deforms an electronic distribution, including the work required to create the induced dipole. It is one part of the intermolecular interaction. | Compare a polarizable water dimer with a calculation on both molecules together. Look for loss of stability as the model sites approach. |
| [Electronic size and its sensitivity](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) | The variance of the projected electron position measures the spread along a chosen direction in bohr squared. Its derivative tells us whether that distribution widens or narrows under a specified perturbation. | Compare LiH and CO. Keep the measurement axis fixed, then rotate it to isolate the explicit derivative of the observable. |
| [Molecular forces](chapters/03-response-and-derivatives/17-analytical-forces.md) | Each force is the downhill energy slope in hartree per bohr. A molecule can have zero net force while its individual atoms still move toward equilibrium. | Remove the overlap contribution in ammonia. Check each atom against displaced energies and compare the residual with the net force. |
| [Cartesian Hessian](chapters/03-response-and-derivatives/18-cartesian-hessians.md) | Curvature in hartree per bohr squared describes local stiffness and coupling between displacements. At a stationary geometry a negative internal curvature indicates a downhill direction. Vibrational frequencies require mass weighting. | Select an O–H block in water and compare it with a C–O block in CO₂. Count rotational and translational directions before interpreting the internal spectrum. |

**Try two independent routes.** For water at RHF/cc-pVDZ, [finite fields](chapters/02-electrostatics/11-static-polarizability.md) and [coupled orbital response](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) both give about 5.0854 atomic units for the polarizability along the H–O–H bisector. Adding diffuse functions raises the finite-field value to about 8.0485. Algorithm agreement checks the implementation. Changing the basis tests a different source of error.

## Choose an experiment

Start with [Chapter 01](chapters/01-foundations/01-measuring-properties.md) for the conventions. If you already know Hartree–Fock, try [Chapter 07](chapters/02-electrostatics/07-permanent-dipoles.md) and recover the same dipole from atomic orbitals, grid samples and energy derivatives. For a question about correlation, start with [Chapter 03](chapters/01-foundations/03-reduced-densities.md).

![Energy and occupations during H₂ dissociation in a minimal basis](chapters/01-foundations/figures/03-reduced-densities-1.png)

*In minimal-basis H₂ the restricted determinant keeps two electrons in one orbital. The exact finite-basis singlet develops two comparable occupations as the bond stretches. [Move the bond length in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/03-reduced-densities.ipynb).*

## Read or run Chapters 01–18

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
| [09 · Electrostatic potential and electric field](chapters/02-electrostatics/09-potential-and-field.md) | Trace the field and potential along HF and formaldehyde | [ipynb](notebooks/09-potential-and-field.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/09-potential-and-field.ipynb) |
| [10 · Distributed multipoles](chapters/02-electrostatics/10-distributed-multipoles.md) | Partition water and benzene, then test 64 exterior probes | [ipynb](notebooks/10-distributed-multipoles.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/10-distributed-multipoles.ipynb) |
| [11 · Static polarizability from finite fields](chapters/02-electrostatics/11-static-polarizability.md) | Rotate the applied field in H₂O and N₂ | [ipynb](notebooks/11-static-polarizability.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/11-static-polarizability.ipynb) |
| [12 · Induction and the limits of a point model](chapters/02-electrostatics/12-induction.md) | Change the separation in a water dimer and HF with Ne | [ipynb](notebooks/12-induction.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/12-induction.ipynb) |
| [13 · Stable numerical differentiation](chapters/03-response-and-derivatives/13-numerical-differentiation.md) | Find a reliable field step for CO and HF | [ipynb](notebooks/13-numerical-differentiation.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/13-numerical-differentiation.ipynb) |
| [14 · Coupled-perturbed Hartree–Fock](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) | Turn orbital feedback on and off in H₂O | [ipynb](notebooks/14-coupled-perturbed-hf.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/14-coupled-perturbed-hf.ipynb) |
| [15 · Coupled-perturbed Kohn–Sham](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) | Change the integration grid and exact exchange in CO and H₂O | [ipynb](notebooks/15-coupled-perturbed-ks.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/15-coupled-perturbed-ks.ipynb) |
| [16 · Adjoints, Lagrangians and Z-vectors](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) | Check nine derivatives of electronic size in LiH and CO | [ipynb](notebooks/16-adjoints-and-z-vectors.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/16-adjoints-and-z-vectors.ipynb) |
| [17 · Analytical molecular forces](chapters/03-response-and-derivatives/17-analytical-forces.md) | Remove one force term in H₂O or NH₃ | [ipynb](notebooks/17-analytical-forces.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/17-analytical-forces.ipynb) |
| [18 · Nuclear response and Cartesian Hessians](chapters/03-response-and-derivatives/18-cartesian-hessians.md) | Inspect atom-pair curvatures in H₂O and CO₂ | [ipynb](notebooks/18-cartesian-hessians.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/18-cartesian-hessians.ipynb) |

## Follow the electrostatics experiments

[09](chapters/02-electrostatics/09-potential-and-field.md) starts from a density and moves a passive charge around it. [10](chapters/02-electrostatics/10-distributed-multipoles.md) replaces the density with atomic moments and tests what is lost. [11](chapters/02-electrostatics/11-static-polarizability.md) lets the density relax in an electric field. [12](chapters/02-electrostatics/12-induction.md) couples two polarizable molecules and asks when the model fails.

![Water response ellipsoid and the change in directional response on adding diffuse functions](chapters/02-electrostatics/figures/11-static-polarizability-1.png)

*The arrow shows the induced dipole per unit field amplitude. [Change the field direction in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/11-static-polarizability.ipynb) and compare the vector length with the component along the field.*

## How do response calculations work?

[Chapter 13](chapters/03-response-and-derivatives/13-numerical-differentiation.md) changes the field by a small amount and repeats the calculation. A large step mixes in higher-order response. A very small step magnifies numerical noise. [Chapter 14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) instead differentiates the Hartree–Fock equations and solves for the induced changes in occupied orbitals. [Chapter 15](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) adds the change in the exchange–correlation potential required by Kohn–Sham theory. These are different computational routes to the same type of observable.

[Chapter 16](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) shows how an adjoint or Z-vector can give many derivatives of one scalar target. [Chapter 17](chapters/03-response-and-derivatives/17-analytical-forces.md) follows a moving nucleus, including its basis functions and integration grid. [Chapter 18](chapters/03-response-and-derivatives/18-cartesian-hessians.md) combines nuclear orbital response with explicit integral curvature and checks each Hessian column by displacing the geometry.

![Water Hessian and the selected central oxygen to hydrogen block](chapters/03-response-and-derivatives/figures/18-cartesian-hessians-1.png)

*Rows and columns each label a displacement of an atom along an axis. [Select a different atom pair in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/18-cartesian-hessians.ipynb).*

## Where the calculations come from

PySCF supplies Gaussian integrals, SCF orbitals and reference solvers. Libxc supplies local functional derivatives. Chapter 17 uses PySCF’s grid-weight derivatives. Chapter 18 uses its explicit Fock derivatives and partial electronic Hessian. You assemble quantities such as the spin density, two-electron configuration Hamiltonian, reduced resolvent and Cartesian moments. The [numerical kernels](src/molprops/core.py) are also available for reuse. A test checks their definitions against the standalone notebooks.

- [Learning guide and 60-chapter roadmap](LEARNING.md) covers prerequisites, checkpoints and the planned sections. Chapters 19–60 are future work.
- [Theory and conventions](THEORY.md) connects the equations to array shapes and implementation choices.
- [Geometry records](molecules/README.md) and [numerical checkpoints](benchmarks/README.md) specify what to reproduce.
- [Research exercises](RESEARCH.md) propose controlled extensions with diagnostic tests.
- [References](REFERENCES.md) and [BibTeX](REFERENCES.bib) collect papers, data tables and source readings.

## Run locally

Use Python 3.12. From the repository root run the following commands.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c environments/reference.txt
python -m pip install -e .
jupyter lab notebooks
```

The [validation guide](VALIDATION.md) explains clean-kernel replay, figure generation and equation checks. The examples use clamped nuclei and finite basis sets. Numerical agreement across routes checks the specified model. Experimental accuracy is a separate question.
