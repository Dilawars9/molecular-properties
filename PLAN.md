# Advanced molecular properties · Plan for Chapters 61–72

[Home](README.md) · [Published chapters](INDEX.md) · [Theory](THEORY.md) · [Validation](VALIDATION.md)

**Status — deferred.** Chapters 01–60 are available. The twelve chapter numbers below are provisional. Resume with 61–63 as one group. Keep existing chapter paths, Colab links and public Python imports stable.

## Where we stopped

- **Phase 1 · Correctness and reproducibility.** The [release report](CHANGELOG.md) records the fixes. Retain the [regression cases](tests/test_audit.py) and [two CPU environments](environments/README.md).
- **Phase 2 · Research tools.** Reuse the [function map](src/molprops/README.md), [conventions](CONVENTIONS.md), [source records](data/README.md) and [signed PySCF–Psi4 comparison](benchmarks/tensors/README.md). Preserve the original lithium basis mismatch as a diagnostic.
- **Phase 3 · Advanced experiments.** Each proposed chapter below has a specific result to reproduce and a way to challenge it. The linked implementations are starting points for source reading. Confirm support for the chosen operator, reference and basis when work resumes.

## 61–63 · Extend the response equations

Start with [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md), [15](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) and [34](chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md). Use one perturbation at a time. Test the induced potential before testing the response solver, then test the resulting property. This order helps locate the first discrepancy.

### 61 · Range-separated response

**Question.** Which part of the induced Fock matrix changes when a global hybrid is replaced by CAM-B3LYP?

- Use CO and water at fixed geometries, then a donor–acceptor pair. Derive the short- and long-range exchange terms and implement their contractions separately.
- Compare occupied–virtual projections for the same trial density against [PySCF response](https://pyscf.org/_modules/pyscf/scf/_response_functions.html). Recover the global-hybrid limit and compare the static polarizability to signed field slopes.
- Plot the residual against range parameter with and without the long-range correction. Preserve Chapter 15's explicit rejection of unsupported models.

### 62 · Meta-GGA response

**Question.** What does a functional that depends on kinetic energy density add to the kernel?

- On water and ammonia, derive the variation of the orbital-gradient contribution and trace it through quadrature to the AO matrix. Identify the supported functional variables explicitly.
- Check the kernel action against displaced Fock matrices on a fixed grid. Repeat with finer grids and several physical field steps. Plot both errors so grid noise and finite-difference error can be distinguished.
- Remove the kinetic-density contribution deliberately and record which check detects it.

### 63 · Open-shell response

**Question.** How do alpha and beta density changes couple in a radical?

- Build the four spin blocks for unrestricted HF and KS. Use OH and triplet O₂, with closed-shell water as the limiting case.
- Check the spin expectation, orbital stability and occupied-subspace continuity at both field signs. Compare the signed OH response with the [archived field samples](benchmarks/tensors/psi4.json) at matched UHF settings.
- Plot spin-resolved contributions. Flag changes of electronic state before fitting slopes.

## 64–66 · Excited states and correlation

### 64 · Full TDDFT and charge transfer

Build on [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md), [43](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) and [45](chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md). Construct the forward and backward response blocks for formaldehyde and a donor–acceptor separation scan. Compare TDA and full TDDFT against [PySCF TDDFT](https://pyscf.org/user/tddft.html). Track excitation energy, oscillator strength and electron–hole separation by state character. Show where energy ordering alone switches the selected state.

### 65 · Correlated linear response

Build on [16](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) and [56](chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md). Derive CCSD Jacobian products and validate them against an explicit small Jacobian before using an iterative solve for water and CO. Compare the static limit with total-energy curvature and investigate [Psi4 coupled-cluster response](https://psicode.org/psi4manual/master/cc.html) at matched settings. Plot the residual against field step and solver tolerance. Record orbital relaxation and frozen-core conventions.

### 66 · Multireference properties

Build on [03](chapters/01-foundations/03-reduced-densities.md) and [46](chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md). Follow LiH through an avoided crossing, then stretch N₂. Compare state-specific and state-averaged orbitals, natural occupations and state-resolved dipoles or other symmetry-allowed observables. Check LiH against small-space FCI. Plot active-orbital overlaps to expose discontinuities from changing the active space.

## 67–69 · Intermolecular interactions and chirality

### 67 · Dispersion from imaginary frequencies

Build on [11](chapters/02-electrostatics/11-static-polarizability.md) and [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md). Evaluate the imaginary-frequency polarizability and integrate it for the isotropic C₆ coefficient of He, Ne, water and methane pairs. Verify a one-pole analytic limit, double the quadrature order and compare with a second integration scheme. Use [VeloxChem's weak-interaction notes](https://veloxchem.org/docs/weak-interactions/) for source reading. Show the contribution of the high-frequency tail.

### 68 · Intermolecular energy components

Build on [10](chapters/02-electrostatics/10-distributed-multipoles.md), [12](chapters/02-electrostatics/12-induction.md) and the proposed Chapter 67. Scan water and methane dimers. Derive the component grouping at one stated SAPT level and reconstruct electrostatics, exchange, induction and dispersion from documented terms. Compare every contribution and the sum with [Psi4 SAPT](https://psicode.org/psi4manual/master/sapt.html). Test the long-range trend and identify where the asymptotic approximation fails.

### 69 · Vibrational circular dichroism

Build on [20](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md), [21](chapters/04-vibrations-and-spectra/21-infrared-intensities.md), [25](chapters/05-magnetic-response/25-magnetic-gauge.md) and [36](chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md). Introduce atomic polar and axial tensors, project them onto matched modes and compare both methyloxirane enantiomers with an achiral control. Check sign reversal of the chiral signal, unchanged ordinary IR strengths, mode-phase invariance and origin treatment. Evaluate [MagPy](https://github.com/CrawfordGroup/MagPy) as a reference for a tractable case.

## 70–72 · Relativity, ensembles and predictive studies

### 70 · Spin–orbit and magnetic response

Build on [27](chapters/05-magnetic-response/27-nuclear-shielding.md), [30](chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) and [57](chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md). Compare scalar and spin–orbit treatments for HBr and HI before extending to a small radical. Match the operator, nuclear model, basis, gauge and picture transformation. Plot component differences. Keep the interpretation provisional until a specialist calculation with the same conventions is available.

### 71 · Thermal ensembles and dynamical spectra

Build on [23](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md), [49](chapters/09-thermochemistry-and-environment/49-partition-functions.md) and [50](chapters/09-thermochemistry-and-environment/50-thermochemistry.md). Derive the dipole time-correlation route to IR spectra. Start with gas-phase water or methanol and compare with a liquid trajectory. Check the transform against a known oscillation, then vary time step, window length and quantum correction. Plot uncertainty from independent trajectories or sufficiently separated time blocks. Archive short input traces and their provenance.

### 72 · Predictive validation in solution

Build on [47](chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md), [52](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md), [59](chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) and [60](chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md). Choose a new family of solvatochromic molecules. Separate fast and slow polarization, conformer averaging and electronic-method effects. Use [PySCF solvent models](https://pyscf.org/user/solvent.html) as a baseline where supported. Freeze signed predictions, chemical-family splits and a failure policy before opening the evaluation data. Compare with condition-matched spectra and report uncertainty and failures by family. Keep public regression cases out of the blind evaluation.

## How to resume

1. Reproduce the published water and CO controls. For Chapter 61, record a failing CAM-B3LYP projection with the long-range term intentionally omitted and a passing PBE0 control. Keep both in the test suite.
2. Add each derivation, array shapes, contractions and source links beside the executable steps. Include a real molecule, one interactive sensitivity plot, a static figure, an independent check where available and a deliberate failure case.
3. Write a standalone CPU Colab notebook. Generate Markdown from the executed notebook following the [editing guide](CONTRIBUTING.md). Archive expensive reference outputs separately with input files, versions, units, tolerances, regeneration scripts and citations.
4. Extend the chapter count and subject mapping in [the catalog](tools/catalog.py), [export rules](tools/chapters.py), [replay cases](tools/replay.py) and [navigation tests](tests/test_research.py) as chapters ship. Keep planned entries out of the live chapter index until they run.
5. Check clean-kernel execution, alternate controls, rendered equations, references and existing links. Publish a short comparison of what passed, what failed and what remains unverified.
