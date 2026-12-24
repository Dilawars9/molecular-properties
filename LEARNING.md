# Learning guide

[Find a system or method](INDEX.md) · [Signs and frames](CONVENTIONS.md) · [Function map](src/molprops/README.md) · [Reuse an XYZ file](examples/README.md)

**Follow one number.** Start with the water dipole in 07, recover its derivative by fields in 11, solve the orbital response in 14, then rotate the molecule in the [worked example](examples/README.md). Predict the sign of the xz component before reading the [cross-program results](benchmarks/tensors/README.md).

**Plan a study.** Use 58 to vary basis completeness, 59 to decide which observations are independent and 60 to compare implementations. The [study protocol](research/README.md) explains how to keep a new evaluation set separate.

[Home](README.md) · [Theory](THEORY.md) · [Molecular inputs](molecules/README.md) · [Benchmarks](benchmarks/README.md) · [Research exercises](RESEARCH.md)

## Start here

Bring basic matrix algebra, a working knowledge of orbital coefficients and the ability to read a Python loop. The first two chapters establish the metric and sign conventions. Write down a prediction before running each plot, then explain the residual in physical units.

- **Density to dipole** · 01 → 02 → 04 → 06 → 07. Check the sign, electron count, frame and energy derivative.
- **Wavefunction to response** · 02 → 03 → 05 → 06. Compare an expectation value with a sum over virtual orbitals and a variational derivative.
- **Electrostatics** · 01 → 04 → 07 → 08 → 09 → 10. Predict which moments change before touching the origin control.
- **Induction** · 05 → 07 → 09 → 11 → 12. Distinguish an isolated field, a single-site response and mutual polarization. Check the stability of the energy before interpreting a converged solve.
- **Analytic response** · 11 → 13 → 14 → 15 → 16. Compare finite fields with orbital response and decide when the adjoint saves work.
- **Forces and curvature** · 06 → 14 → 17 → 18. Trace the moving overlap, the grid and the external null space.
- **Vibrational spectroscopy** · 18 → 19 → 20, then 07 → 21 and 14 → 22. Compare what IR and Raman measure before combining line strengths with profiles in 23 and nuclear levels in 24.
- **Magnetic response** · 04 → 14 → 25. Follow 26 for the molecular response, 27 → 28 for NMR assignments, 29 for coupling mechanisms and 30 for open-shell spectroscopy.
- **Optical properties** · 05 → 14 → 31. Choose 32 for gas measurements, 13 → 33 → 34 for harmonic generation or 25 → 35 → 36 for optical activity.
- **Charge and bonding** · 02 → 37 → 38 for populations, 09 → 39 for potential fits and 37 → 40 for bond indices. Continue through 41 → 42 to compare localization with density topology.
- **Excited states** · 05 → 14 → 43 → 44 → 45 for optical lines and density maps. Add 16 → 46 for field derivatives, then 19 → 20 → 47 → 48 for the two energy surfaces and vibronic structure.
- **Thermochemistry and environment** · 19 → 20 → 49 → 50 for ideal gases. Add 51 for torsional entropy and 52 for solution cycles. Continue to 53 for electron transfer or 54 for proton transfer. Review 02 for spin and density conventions.
- **Correlated properties** · 07 → 14 → 16 → 55 → 56. Compare orbital and amplitude response, then change the representation of the operator in 57.
- **Research validation** · 11 → 33 → 58 for basis selection. Add 49 → 50 → 59 for experimental comparisons. Use 60 to design a numerical panel and audit an independent implementation.

## Published chapters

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
| [19 · Harmonic normal modes](chapters/04-vibrations-and-spectra/19-harmonic-modes.md) | Play the signed bends and stretches of water and CO₂ | [ipynb](notebooks/19-harmonic-modes.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/19-harmonic-modes.ipynb) |
| [20 · Isotopes, rotations and mode tracking](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) | Substitute H or D and follow the stretch pair | [ipynb](notebooks/20-isotopes-and-mode-tracking.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/20-isotopes-and-mode-tracking.ipynb) |
| [21 · Infrared intensities](chapters/04-vibrations-and-spectra/21-infrared-intensities.md) | Link an IR band to its dipole derivative | [ipynb](notebooks/21-infrared-intensities.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/21-infrared-intensities.ipynb) |
| [22 · Raman activities and polarization](chapters/04-vibrations-and-spectra/22-raman-activities.md) | Rotate a Raman analyzer and change the laser | [ipynb](notebooks/22-raman-activities.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/22-raman-activities.ipynb) |
| [23 · From sticks to measured spectra](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) | Broaden water and acetone bands at fixed integrated intensity | [ipynb](notebooks/23-spectral-lineshapes.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/23-spectral-lineshapes.ipynb) |
| [24 · Anharmonicity and resonances](chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) | Tune a Fermi resonance and follow the borrowed intensity | [ipynb](notebooks/24-anharmonicity-and-resonances.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/24-anharmonicity-and-resonances.ipynb) |
| [25 · Magnetic perturbations and gauge origin](chapters/05-magnetic-response/25-magnetic-gauge.md) | Translate water and benzene and move the gauge origin | [ipynb](notebooks/25-magnetic-gauge.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/25-magnetic-gauge.ipynb) |
| [26 · Magnetizability tensors](chapters/05-magnetic-response/26-magnetizability.md) | Rotate a magnetic field around N₂ and benzene | [ipynb](notebooks/26-magnetizability.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/26-magnetizability.ipynb) |
| [27 · Absolute nuclear shielding](chapters/05-magnetic-response/27-nuclear-shielding.md) | Select a nucleus in H₂O, CH₄ or NH₃ | [ipynb](notebooks/27-nuclear-shielding.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/27-nuclear-shielding.ipynb) |
| [28 · From shielding to chemical shift](chapters/05-magnetic-response/28-chemical-shifts.md) | Predict ethanol carbon shifts with a TMS reference | [ipynb](notebooks/28-chemical-shifts.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/28-chemical-shifts.ipynb) |
| [29 · Indirect nuclear spin couplings](chapters/05-magnetic-response/29-spin-spin-couplings.md) | Resolve the four Ramsey terms for HF and CH₃F | [ipynb](notebooks/29-spin-spin-couplings.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/29-spin-spin-couplings.ipynb) |
| [30 · Electron paramagnetic resonance](chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) | Rotate the field in spectra of methyl and trapped NO | [ipynb](notebooks/30-electron-paramagnetic-resonance.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/30-electron-paramagnetic-resonance.ipynb) |
| [31 · Frequency-dependent polarizability](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) | Scan through the absorption onset of H₂O and ethylene | [ipynb](notebooks/31-dynamic-polarizability.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/31-dynamic-polarizability.ipynb) |
| [32 · From molecular response to refractive index](chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) | Count interference fringes in Ne, Ar and N₂ | [ipynb](notebooks/32-refractive-index.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/32-refractive-index.ipynb) |
| [33 · First hyperpolarizability and second-harmonic generation](chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) | Rotate the polarization for water, CO₂ and urea | [ipynb](notebooks/33-second-harmonic-generation.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/33-second-harmonic-generation.ipynb) |
| [34 · Second hyperpolarizability and nonlinear optics](chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) | Find a reliable field window for H₂ and ethylene | [ipynb](notebooks/34-second-hyperpolarizability.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/34-second-hyperpolarizability.ipynb) |
| [35 · Optical rotation and dispersion](chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) | Move the origin in both enantiomers of methyloxirane | [ipynb](notebooks/35-optical-rotation.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/35-optical-rotation.ipynb) |
| [36 · Circular dichroism](chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) | Compare mirror spectra and two neutral alanine conformers | [ipynb](notebooks/36-circular-dichroism.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/36-circular-dichroism.ipynb) |
| [37 · Mulliken and Löwdin populations](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) | Compare charge assignments in H₂O, OH and stretched LiF | [ipynb](notebooks/37-mulliken-and-lowdin.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/37-mulliken-and-lowdin.ipynb) |
| [38 · Stockholder atoms and Hirshfeld-I](chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md) | Iterate the atomic weights in formaldehyde and NH₄⁺ | [ipynb](notebooks/38-stockholder-atoms.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/38-stockholder-atoms.ipynb) |
| [39 · ESP fits and restrained charges](chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) | Fit methanol and benzene and test on a second surface | [ipynb](notebooks/39-restrained-esp-charges.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/39-restrained-esp-charges.ipynb) |
| [40 · Mayer and Wiberg bond indices](chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) | Stretch N₂, ethane and ethylene and inspect pair matrices | [ipynb](notebooks/40-bond-indices.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/40-bond-indices.ipynb) |
| [41 · Electron localization function](chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) | Rotate a slice through three C–C bonds | [ipynb](notebooks/41-electron-localization.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/41-electron-localization.ipynb) |
| [42 · Quantum theory of atoms in molecules](chapters/07-real-space-analysis-and-bonding/42-density-topology.md) | Trace a water-dimer path and audit H₂ and CO basin populations | [ipynb](notebooks/42-density-topology.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/42-density-topology.ipynb) |
| [43 · Transition moments and oscillator strengths](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) | Resolve dark and polarized lines in H₂O and formaldehyde | [ipynb](notebooks/43-transition-moments.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/43-transition-moments.ipynb) |
| [44 · Transition and difference densities](chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) | Integrate and slice transition, hole and particle densities | [ipynb](notebooks/44-transition-and-difference-densities.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/44-transition-and-difference-densities.ipynb) |
| [45 · Natural transition orbitals](chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) | Truncate the orbital pairs of pyridine and formaldehyde | [ipynb](notebooks/45-natural-transition-orbitals.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/45-natural-transition-orbitals.ipynb) |
| [46 · Excited-state permanent dipoles](chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) | Track formaldehyde and acrolein singlets through finite fields | [ipynb](notebooks/46-excited-state-dipoles.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/46-excited-state-dipoles.ipynb) |
| [47 · Absorption, emission and excited-state absorption](chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) | Close the energy cycle for formaldehyde and coumarin | [ipynb](notebooks/47-absorption-and-emission.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/47-absorption-and-emission.ipynb) |
| [48 · Franck–Condon envelopes and Duschinsky mixing](chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) | Build CO progressions and six-mode formaldehyde envelopes | [ipynb](notebooks/48-franck-condon-and-duschinsky.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/48-franck-condon-and-duschinsky.ipynb) |
| [49 · Molecular partition functions](chapters/09-thermochemistry-and-environment/49-partition-functions.md) | Count rotations and vibrational levels in N₂ and H₂O | [ipynb](notebooks/49-partition-functions.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/49-partition-functions.ipynb) |
| [50 · Enthalpy, entropy, heat capacity and free energy](chapters/09-thermochemistry-and-environment/50-thermochemistry.md) | Follow water–ammonia association from energy to equilibrium | [ipynb](notebooks/50-thermochemistry.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/50-thermochemistry.ipynb) |
| [51 · Conformers, low modes and hindered rotors](chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) | Quantize the torsions of n-butane and ethanol | [ipynb](notebooks/51-hindered-rotors.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/51-hindered-rotors.ipynb) |
| [52 · Solvation and standard states](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) | Move methanol and acetone into water and reweight ethanol | [ipynb](notebooks/52-solvation-and-standard-states.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/52-solvation-and-standard-states.ipynb) |
| [53 · Redox potentials](chapters/09-thermochemistry-and-environment/53-redox-potentials.md) | Reference two quinone reductions to ferrocene in acetonitrile | [ipynb](notebooks/53-redox-potentials.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/53-redox-potentials.ipynb) |
| [54 · Acidity and microscopic protonation states](chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md) | Transfer a proton and titrate hydroquinone | [ipynb](notebooks/54-acidity-and-microstates.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/54-acidity-and-microstates.ipynb) |
| [55 · When an MP2 density gives the wrong dipole](chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) | Resolve the sign of the MP2 dipole in CO and compare HF | [ipynb](notebooks/55-mp2-dipoles.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/55-mp2-dipoles.ipynb) |
| [56 · Coupled-cluster properties and lambda equations](chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) | Build the CCSD Jacobian and Lambda equations for HF and H₂O | [ipynb](notebooks/56-coupled-cluster-response.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/56-coupled-cluster-response.ipynb) |
| [57 · Relativistic operators and picture change](chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md) | Transform the dipole operator for HCl, HBr and HI | [ipynb](notebooks/57-relativistic-picture-change.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/57-relativistic-picture-change.ipynb) |
| [58 · Basis and model convergence by property](chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) | Test diffuse, polarization and core functions for CO, water and F⁻ | [ipynb](notebooks/58-basis-and-model-convergence.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/58-basis-and-model-convergence.ipynb) |
| [59 · Experimental data and uncertainty](chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) | Hold out entire gas heat-capacity curves and resample by molecule | [ipynb](notebooks/59-experimental-uncertainty.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/59-experimental-uncertainty.ipynb) |
| [60 · A reproducible property benchmark](chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) | Audit dipoles and polarizabilities against an independent Psi4 panel | [ipynb](notebooks/60-property-benchmark.ipynb) | [Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/60-property-benchmark.ipynb) |

## Check your understanding

### [01 · What does a molecular property measure?](chapters/01-foundations/01-measuring-properties.md)

H₂O, CO · No earlier chapter

Specify geometry, orientation, isotope, state and units. Convert a signed dipole vector from atomic units to debye. Round trip units and reverse the CO axis. The magnitude must survive.

### [02 · From orbital coefficients to charge and spin](chapters/01-foundations/02-orbital-density.md)

H₂O, triplet O₂ · [01](chapters/01-foundations/01-measuring-properties.md)

Build spin-resolved AO densities from occupied columns. Evaluate electron counts with the overlap and recover the density on a grid. Compare Tr(DS), spin counts and quadrature. Rotate equally occupied orbitals.

### [03 · One electron, two electrons and the energy of a pair](chapters/01-foundations/03-reduced-densities.md)

He, stretched H₂ · [02](chapters/01-foundations/02-orbital-density.md)

Contract a one-body operator with the 1-RDM. Evaluate pair repulsion from a tiny full-CI 2-RDM with explicit index conventions. Recover the electronic energy and trace the 2-RDM to the 1-RDM. Include a swapped-index counterexample.

### [04 · Rotate the molecule or move the origin?](chapters/01-foundations/04-frames-and-origins.md)

NH₃, CO₂, NH₄⁺ · [01](chapters/01-foundations/01-measuring-properties.md) · [02](chapters/01-foundations/02-orbital-density.md)

Rotate vectors and rank-two tensors. Translate the multipole origin for a charged molecule and derive the charge term. Compare with a fresh calculation in the transformed frame. Test symmetry zeros and invariant eigenvalues.

### [05 · How a virtual state polarizes a molecule](chapters/01-foundations/05-perturbation-theory.md)

H₂⁺, LiH · [03](chapters/01-foundations/03-reduced-densities.md) · [04](chapters/01-foundations/04-frames-and-origins.md)

Build a one-electron sum over states with a field perturbation. Derive the reduced resolvent and isolate the role of small denominators. Compare the complete finite-basis sum to energy curvature. Vary the virtual cutoff away from degeneracies.

### [06 · What survives at stationarity?](chapters/01-foundations/06-stationarity.md)

CO, H₂⁺ · [03](chapters/01-foundations/03-reduced-densities.md) · [05](chapters/01-foundations/05-perturbation-theory.md)

Separate explicit field derivatives, orbital response and the moving AO metric. Evaluate a fixed-basis field derivative and a bond derivative. Compare displaced energies with and without overlap response. Show which term survives stationarity.

### [07 · A dipole from three independent routes](chapters/02-electrostatics/07-permanent-dipoles.md)

H₂O, CO · [02](chapters/01-foundations/02-orbital-density.md) · [04](chapters/01-foundations/04-frames-and-origins.md) · [06](chapters/01-foundations/06-stationarity.md)

Combine nuclear and electronic terms, integrate the grid density and differentiate field-dependent total energies with signed axes. Compare PySCF and the three paths. Use the equilibrium experimental dipole only at the interpretation stage.

### [08 · Quadrupoles and the origin of higher moments](chapters/02-electrostatics/08-higher-moments.md)

CO₂, H₂O · [04](chapters/01-foundations/04-frames-and-origins.md) · [07](chapters/02-electrostatics/07-permanent-dipoles.md)

Construct raw second moments and the traceless Buckingham tensor with its one-half factor. Derive the octupole translation rule. Compare the quadrupole with PySCF. Check axial degeneracy and trace, then translate polar water.

### [09 · Electrostatic potential and electric field](chapters/02-electrostatics/09-potential-and-field.md)

HF, formaldehyde · [02](chapters/01-foundations/02-orbital-density.md) · [07](chapters/02-electrostatics/07-permanent-dipoles.md)

Evaluate nuclear and AO Coulomb potentials on accessible points. Differentiate to obtain the electric field. Compare against grid integration away from singularities. Check far-field decay and finite-difference sign.

### [10 · Distributed multipoles](chapters/02-electrostatics/10-distributed-multipoles.md)

H₂O, benzene · [08](chapters/02-electrostatics/08-higher-moments.md) · [09](chapters/02-electrostatics/09-potential-and-field.md)

Integrate atomic monopoles and dipoles with explicit smooth weights. Translate and recombine into molecular moments. Require charge and dipole closure, then test on unseen exterior points. Distinguish this partition from Stone DMA.

### [11 · Static polarizability from finite fields](chapters/02-electrostatics/11-static-polarizability.md)

H₂O, N₂ · [05](chapters/01-foundations/05-perturbation-theory.md) · [07](chapters/02-electrostatics/07-permanent-dipoles.md)

Calculate all nine dipole derivatives and selected energy curvatures at fixed geometry. Extract isotropic and anisotropic invariants. Check tensor symmetry, step convergence, diffuse functions and rotational covariance. Compare with the analytic response in Chapter 14.

### [12 · Induction and the limits of a point model](chapters/02-electrostatics/12-induction.md)

H₂O dimer, Ne near HF · [09](chapters/02-electrostatics/09-potential-and-field.md) · [11](chapters/02-electrostatics/11-static-polarizability.md)

Build the leading induced dipole and its energy with the work-of-polarization factor. Iterate two coupled sites. Recover the one-site limit and compare with a direct block solve. Separate induction from the total binding energy.

### [13 · Stable numerical differentiation](chapters/03-response-and-derivatives/13-numerical-differentiation.md)

CO, HF · [05](chapters/01-foundations/05-perturbation-theory.md) · [11](chapters/02-electrostatics/11-static-polarizability.md)

Generate stencil weights from polynomial moments. Implement central derivatives and Richardson extrapolation for real SCF energies. Show a convergence window across step sizes and SCF tolerances. Test the occupied-space overlap before differencing.

### [14 · Coupled-perturbed Hartree–Fock](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

H₂O · [05](chapters/01-foundations/05-perturbation-theory.md) · [11](chapters/02-electrostatics/11-static-polarizability.md) · [13](chapters/03-response-and-derivatives/13-numerical-differentiation.md)

Transform four-index integrals and assemble the closed-shell singlet orbital Hessian. Solve three right-hand sides and recover α. Test A and B against get_ab, then compare dipole differences, residuals and an iterative solver.

### [15 · Coupled-perturbed Kohn–Sham](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md)

CO, H₂O · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

Implement induced Coulomb and grid XC kernel actions for LDA, extend to GGA and hybrid exchange. Compare dense and iterative solves. Test directional changes of the Fock matrix and relaxed field derivatives. Inspect the sensitivity to grid resolution and solver tolerances.

### [16 · Adjoints, Lagrangians and Z-vectors](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md)

LiH, CO · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [15](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md)

Derive an adjoint for a nonstationary orbital-dependent target. Solve the transposed linear system once for several perturbations. Compare direct and adjoint contractions with numerical differentiation of the same target.

### [17 · Analytical molecular forces](chapters/03-response-and-derivatives/17-analytical-forces.md)

H₂O, NH₃ · [06](chapters/01-foundations/06-stationarity.md) · [15](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [16](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md)

Assemble every RHF force term from derivative integrals. Add the GGA density and moving-grid terms as an extended example. Check all Cartesian components against displaced energies, PySCF gradients, net force and torque.

### [18 · Nuclear response and Cartesian Hessians](chapters/03-response-and-derivatives/18-cartesian-hessians.md)

H₂O, CO₂ · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [17](chapters/03-response-and-derivatives/17-analytical-forces.md)

Reconstruct selected RHF Hessian blocks using first-order orbitals. Compute the full matrix by differencing gradients and compare the assembled result with PySCF. Compare to PySCF Hessians and test symmetry. At a stationary geometry check the external-mode null space.

### [19 · Harmonic normal modes](chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

H₂O, CO₂ · [18](chapters/03-response-and-derivatives/18-cartesian-hessians.md)

Remove mass-weighted translations and rotations by SVD. Check mode normalization, the full eigen-residual and frequency-cluster projectors against PySCF. Explain why the two CO₂ bends need a subspace comparison.

### [20 · Isotopes, rotations and mode tracking](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md)

H₂O, HDO, D₂O · [19](chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

Predict small isotope shifts by differentiating the generalized eigenproblem. Recompute the principal moments and rotational constants. Register two frames and match individual vibrations in one metric, then rotate an entire degenerate pair.

### [21 · Infrared intensities](chapters/04-vibrations-and-spectra/21-infrared-intensities.md)

H₂O, CO₂ · [07](chapters/02-electrostatics/07-permanent-dipoles.md) · [19](chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

Construct the atomic polar tensor from nuclei, orbital response and moving basis terms. Check every component at displaced geometries and derive the km/mol factor. Find the CO₂ stretch with zero intensity.

### [22 · Raman activities and polarization](chapters/04-vibrations-and-spectra/22-raman-activities.md)

H₂O, CO₂ · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [19](chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

Differentiate a three-direction coupled response solve and cross-check one element with finite fields. Derive the isotropic and anisotropic contributions, then predict how the analyzer angle and laser affect the measured power.

### [23 · From sticks to measured spectra](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md)

H₂O, acetone · [21](chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [22](chapters/04-vibrations-and-spectra/22-raman-activities.md)

Optimize acetone and assign the carbonyl stretch from the bond length derivative. Convolve normalized profiles with an instrument function. Account for missing tails, stimulated emission and the wavelength Jacobian.

### [24 · Anharmonicity and resonances](chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md)

HF, CO₂, water dimer · [19](chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [23](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md)

Fit a hydrogen fluoride potential and compare perturbative corrections with a grid solution. Calculate a CO₂ cubic interaction and independently reconstruct a published doublet. Diagnose the limitations of a constrained dimer curvature.

### [25 · Magnetic perturbations and gauge origin](chapters/05-magnetic-response/25-magnetic-gauge.md)

H₂O, benzene · [04](chapters/01-foundations/04-frames-and-origins.md) · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

Derive the phase of a London orbital and solve the imaginary response problem. Compare translation with a change of gauge at several water basis sizes and check a benzene carbon.

### [26 · Magnetizability tensors](chapters/05-magnetic-response/26-magnetizability.md)

N₂, benzene · [25](chapters/05-magnetic-response/25-magnetic-gauge.md)

Rebuild explicit and relaxed magnetic energy derivatives. Check a common-gauge curvature with a complex finite-field calculation, then convert GIAO tensors to molar susceptibility.

### [27 · Absolute nuclear shielding](chapters/05-magnetic-response/27-nuclear-shielding.md)

H₂O, CH₄, NH₃ · [25](chapters/05-magnetic-response/25-magnetic-gauge.md)

Reuse one field solution for all nuclei. Recover a trace from the inverse-distance potential, compare symmetry-related protons and separate basis sensitivity from origin invariance.

### [28 · From shielding to chemical shift](chapters/05-magnetic-response/28-chemical-shifts.md)

Ethanol, acetone, TMS · [27](chapters/05-magnetic-response/27-nuclear-shielding.md)

Build TMS, calculate isotope-specific references and fit four training sites. Predict ethanol CH₃ and CH₂ as a held-out molecule and vary a model gauche free energy.

### [29 · Indirect nuclear spin couplings](chapters/05-magnetic-response/29-spin-spin-couplings.md)

HF, CH₃F · [25](chapters/05-magnetic-response/25-magnetic-gauge.md) · [27](chapters/05-magnetic-response/27-nuclear-shielding.md)

Use separate orbital and spin response matrices and a numerical DSO integral. Test reversed pairs, compare with the PySCF extension, change hydrogen contraction and inspect gas-phase signs.

### [30 · Electron paramagnetic resonance](chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md)

CH₃ radical, NO · [25](chapters/05-magnetic-response/25-magnetic-gauge.md) · [27](chapters/05-magnetic-response/27-nuclear-shielding.md)

Calculate methyl contact densities from UHF. Construct spin matrices, import specialist g values and a trapped-NO hyperfine model, and simulate field sweeps in two planes. Check the free-spin and spectator-spin limits.

### [31 · Frequency-dependent polarizability](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

H₂O, ethylene · [05](chapters/01-foundations/05-perturbation-theory.md) · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

Build both singlet response blocks from transformed electron repulsion integrals. Solve at a complex frequency and recover the same tensor from paired modes. How much oscillator strength is missing when the two agree?

### [32 · From molecular response to refractive index](chapters/06-optical-and-nonlinear-properties/32-refractive-index.md)

Ne, Ar, dilute N₂ · [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

Start from the molecular tensor, perform the orientational average and derive the local field. Convert atomic units to a fringe count. Match pressure, temperature and vacuum wavelength before calculating a percentage error.

### [33 · First hyperpolarizability and second-harmonic generation](chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md)

H₂O, CO₂, urea · [13](chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

Differentiate every static polarizability component and check index permutations before averaging. Use idempotency to obtain the diagonal second-order density blocks. Drive the remaining blocks at twice the input frequency and test the inversion zero.

### [34 · Second hyperpolarizability and nonlinear optics](chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md)

H₂, ethylene · [13](chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [33](chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md)

Reconstruct a fourth energy derivative three ways. Explain the sign change after rounding, then compute the third harmonic. Identify which part of a published isotope effect a fixed-nuclei calculation cannot predict.

### [35 · Optical rotation and dispersion](chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md)

Propylene oxide enantiomers · [25](chapters/05-magnetic-response/25-magnetic-gauge.md) · [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

Contract the sum and difference of excitation amplitudes with electric and magnetic integrals. Derive the specific rotation conversion. Compare reflected samples at corresponding origins, then change the origin alone.

### [36 · Circular dichroism](chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md)

Methyloxirane, alanine · [31](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [35](chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md)

Build ordinary and differential absorption from the same states. Check eigenvalues, operator conventions, arbitrary phases and spectral integrals. Compare the effect of changing a conformer with the effect of changing handedness.

### [37 · Mulliken and Löwdin populations](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

H₂O, OH, LiF · [02](chapters/01-foundations/02-orbital-density.md) · [04](chapters/01-foundations/04-frames-and-origins.md)

Start from the metric trace, split one O–H overlap contribution and resolve the oxygen population by contracted shell. Test the OH spin sum. For LiF, explain why a dipole-matched charge differs from either orbital population.

### [38 · Stockholder atoms and Hirshfeld-I](chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md)

Formaldehyde, NH₄⁺ · [02](chapters/01-foundations/02-orbital-density.md) · [37](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

Derive the local weight by constrained minimization. Generate integer ion densities and iterate fractional references. Reconcile the nitrogen sign change with total charge conservation. Compare against a matched HORTON-Part calculation.

### [39 · ESP fits and restrained charges](chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md)

Methanol, benzene · [09](chapters/02-electrostatics/09-potential-and-field.md) · [37](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

Sample exposed molecular surfaces, evaluate the potential and impose charge and equivalence constraints in the null space. Derive the hyperbolic restraint update. Use the least visible singular direction to predict how much charges move.

### [40 · Mayer and Wiberg bond indices](chapters/07-real-space-analysis-and-bonding/40-bond-indices.md)

N₂, ethane, ethylene, H₂⁺ · [02](chapters/01-foundations/02-orbital-density.md) · [37](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

Use idempotency to derive the row sum rule. Test a one-electron ion and an atom permutation before comparing the mixed and orthogonalized matrices. Explain why the two ethane slopes can have opposite signs.

### [41 · Electron localization function](chapters/07-real-space-analysis-and-bonding/41-electron-localization.md)

Ethane, ethylene, acetylene · [02](chapters/01-foundations/02-orbital-density.md) · [38](chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md)

Expand the same-spin conditional density near coincidence. Test the coefficient using direct orbital projections, check the kinetic energy integral and compare ELF with ChemTools. Rotate the cut through the π system.

### [42 · Quantum theory of atoms in molecules](chapters/07-real-space-analysis-and-bonding/42-density-topology.md)

H₂, ethene, water dimer, CO · [02](chapters/01-foundations/02-orbital-density.md) · [41](chapters/07-real-space-analysis-and-bonding/41-electron-localization.md)

Build the spatial density Hessian, find a saddle and integrate two ascending branches. Compare against Critic2. Integrate half of H₂ independently, then inspect the individual CO populations and their integrated Laplacians.

### [43 · Transition moments and oscillator strengths](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md)

H₂O, formaldehyde · [05](chapters/01-foundations/05-perturbation-theory.md) · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

Construct A and B from orbital integrals. Account for spin normalization, compare four iterative roots and contract the paired amplitudes. Explain which zeros depend on polarization and which follow from symmetry.

### [44 · Transition and difference densities](chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md)

Formaldehyde, ethylene · [03](chapters/01-foundations/03-reduced-densities.md) · [43](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md)

Connect an AO kernel to a transition moment by direct quadrature. Derive the signs of the particle and hole terms. Measure the overlap lost by separating positive and negative lobes of the difference.

### [45 · Natural transition orbitals](chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md)

Formaldehyde, pyridine · [44](chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md)

Derive the singular weights, reconstruct the kernel and compare subspaces with PySCF. Find a rank that captures 99% of the weight, then test whether the transition dipole meets your own tolerance.

### [46 · Excited-state permanent dipoles](chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md)

Formaldehyde, acrolein · [16](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [44](chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45](chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md)

Build many-electron overlaps from occupied minors and verify an element by replacing columns. Track a root through two field scales. Separate ground response, the excitation derivative and nuclear relaxation.

### [47 · Absorption, emission and excited-state absorption](chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md)

Formaldehyde, coumarin · [43](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [46](chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md)

Recompute vertical gaps at both endpoints, sample a connecting path and check cross-geometry overlaps. Compare upward transitions from two initial states and preserve area when changing the spectral coordinate.

### [48 · Franck–Condon envelopes and Duschinsky mixing](chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md)

CO, formaldehyde · [19](chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [20](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [47](chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md)

Start from the Poisson progression. Align the two Cartesian mode frames, quantify the orthogonality correction, then derive the multivariate recurrence. Compare 28 final states with Psience and check the missing tail.

### [49 · Molecular partition functions](chapters/09-thermochemistry-and-environment/49-partition-functions.md)

N₂, H₂O · [19](chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [20](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md)

Recompute the Hessians of N₂ and water. Derive the volume per molecule, remove the missing rotor axis and explain the symmetry number. Verify two temperatures with ASE.

### [50 · Enthalpy, entropy, heat capacity and free energy](chapters/09-thermochemistry-and-environment/50-thermochemistry.md)

H₂O, NH₃ · [49](chapters/09-thermochemistry-and-environment/49-partition-functions.md)

Build H, S, Cp and G from log derivatives. Compare to PySCF using the correct frequency units. Explain how association can be electronically favorable but unfavorable at the chosen standard pressure.

### [51 · Conformers, low modes and hindered rotors](chapters/09-thermochemistry-and-environment/51-hindered-rotors.md)

n-Butane, ethanol · [49](chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [50](chapters/09-thermochemistry-and-environment/50-thermochemistry.md)

Evaluate trans and gauche weights with and without explicit multiplicities. Use the relaxed 72-point scans to build a periodic Hamiltonian. Compare the trans population with a sum of separate minima.

### [52 · Solvation and standard states](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md)

Methanol, acetone · [50](chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [51](chapters/09-thermochemistry-and-environment/51-hindered-rotors.md)

Reconstruct the C-PCM charges and decompose the total shift. Translate both the FreeSolv and model endpoints, then check whether changing the cavity or only refining the surface changes the residual. Reweight three ethanol wells.

### [53 · Redox potentials](chapters/09-thermochemistry-and-environment/53-redox-potentials.md)

Quinone and semiquinone, ferrocene reference · [02](chapters/01-foundations/02-orbital-density.md) · [52](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md)

Rebuild BQ and its semiquinone radical. Subtract the corresponding ferrocenium reduction term by term. Report the methyl shift separately from absolute errors versus Fc and check its basis dependence.

### [54 · Acidity and microscopic protonation states](chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md)

Acetic acid, substituted phenols · [51](chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) · [52](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md)

Verify the electron count of acetate. Predict two held-out para-substituted phenols, then derive the multiplicity correction and the full hydroquinone titration curve. Explain why simply changing the reference cannot fix a spacing error.

### [55 · When an MP2 density gives the wrong dipole](chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md)

CO, hydrogen fluoride · [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [16](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md)

Trace the denominator derivative into the occupied and virtual density blocks. Rotate each subspace and test invariance. Identify the contribution that reverses the sign of the CO dipole and close the budget against a field slope.

### [56 · Coupled-cluster properties and lambda equations](chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md)

Hydrogen fluoride, water · [16](chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [55](chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md)

Project the similarity-transformed Hamiltonian onto signed substitutions. Recover the left state and compare with PySCF. Explain why the normalized expectation is sufficient for HF in this space and fails for water.

### [57 · Relativistic operators and picture change](chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md)

HCl, HBr, HI · [03](chapters/01-foundations/03-reduced-densities.md) · [25](chapters/05-magnetic-response/25-magnetic-gauge.md) · [56](chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md)

Derive the small-component metric and renormalizer. Translate the two blocks of the dipole together. Keep the scalar density fixed when isolating the operator correction and test the effect of releasing contractions in HI.

### [58 · Basis and model convergence by property](chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md)

CO, water, F⁻ · [07](chapters/02-electrostatics/07-permanent-dipoles.md) · [11](chapters/02-electrostatics/11-static-polarizability.md) · [33](chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [55](chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md)

Build a response matrix at each basis. Inspect odd and even combinations of the field-dependent dipoles. Use an explicit neutral calculation to decide when the anion is bound within the model. Measure the interaction between method and basis in CO.

### [59 · Experimental data and uncertainty](chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md)

Water, ammonia, acetone · [23](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) · [28](chapters/05-magnetic-response/28-chemical-shifts.md) · [50](chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [58](chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md)

Match phase, units, averaging, temperature and molecular identity. Fit on two species and predict the third. Distinguish missing table uncertainties from empirical resampling ranges and check all 27 resamples.

### [60 · A reproducible property benchmark](chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md)

Water, CO₂, formaldehyde, HF, NH₃, HCN, N₂ · [22](chapters/04-vibrations-and-spectra/22-raman-activities.md) · [43](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [52](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) · [59](chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md)

Freeze a split by molecule, reproduce two properties by two routes and compare with independent archived results. Keep signed residuals, test complete coverage and rerun the largest held-out discrepancy. Explain the difference between reproducing a calculation and predicting a measurement.

## From the last chapter to a research project

Pick a new molecule. Write down the frame, target observable and tolerance before running an electronic calculation. Extend the [panel](benchmarks/panel) with both a successful case and a controlled failure. Record what would make the comparison invalid. The [research exercises](RESEARCH.md) suggest projects for each section.
