# Molecular Properties

**[Find a property, molecule or method](INDEX.md)** · [Conventions](CONVENTIONS.md) · [Python functions](src/molprops/README.md) · [Use your own XYZ](examples/README.md) · [Changes](CHANGELOG.md) · [Planned Chapters 61–72](PLAN.md)

**Try an independent check.** Rotate water by 31° and predict the x dipole induced by a z field. Then inspect the [PySCF and Psi4 comparison](benchmarks/tensors/README.md) to see why two calculations with the same basis name initially disagreed for LiH. The [coverage table](INDEX.md#checks-and-theory) shows what each lesson checks and links to its derivation.

[Learning guide](LEARNING.md) · [Theory](THEORY.md) · [Source code](src/molprops/core.py) · [References](REFERENCES.md) · [Reproduce the results](VALIDATION.md)

**How does a set of molecular orbitals become a number an experiment can test?** Work through the operators, indices, units and numerical approximations in Python. Derive a formula, implement it with NumPy, then see where it holds and where it fails on a molecule.

[![Open Chapter 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/01-measuring-properties.ipynb) [![Validation](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml/badge.svg)](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml)

**60 complete chapters** · [01–06 Foundations](chapters/01-foundations) · [07–12 Electrostatics and induction](chapters/02-electrostatics) · [13–18 Response and derivatives](chapters/03-response-and-derivatives) · [19–24 Vibrations and spectra](chapters/04-vibrations-and-spectra) · [25–30 Magnetic response](chapters/05-magnetic-response) · [31–36 Optical and nonlinear properties](chapters/06-optical-and-nonlinear-properties) · [37–42 Real-space analysis and bonding](chapters/07-real-space-analysis-and-bonding) · [43–48 Electronic transitions and vibronic structure](chapters/08-electronic-transitions-and-vibronic-structure) · [49–54 Thermochemistry and environment](chapters/09-thermochemistry-and-environment) · [55–60 Correlated properties and research validation](chapters/10-correlated-properties-and-research-validation)

**Choose a starting point.** [Derive a dipole from molecular orbitals](chapters/01-foundations/02-orbital-density.md) · [Solve for orbital response](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [Check a correlated property](chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [Run the final benchmark in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/60-property-benchmark.ipynb)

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

## How does a molecular vibration become a spectral line?

Take CO₂. A symmetric stretch moves the two oxygens away from the carbon together. Inversion symmetry survives, so the molecular dipole stays zero. The stretch changes how readily the electrons respond to light. That distinction puts the same vibration in the Raman spectrum and leaves it absent from the electric-dipole IR spectrum.

| Property | What you calculate | What to look for |
|---|---|---|
| [Normal modes](chapters/04-vibrations-and-spectra/19-harmonic-modes.md) | A collective direction of atomic motion and its harmonic wavenumber in cm⁻¹. The Hessian supplies the restoring forces and the masses set the inertia. | Play both transverse CO₂ bends. They have equal frequencies and span a plane. |
| [Isotope shifts and rotational constants](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) | A change in vibration frequency at fixed electronic curvature, and the energy scale for rotation about each principal axis. | Deuterate one site. Watch the water stretches mix and the center of mass move. |
| [Integrated infrared intensity](chapters/04-vibrations-and-spectra/21-infrared-intensities.md) | How strongly an electric field excites a vibration, from the squared change of dipole per normal coordinate. The area in km/mol survives a change in linewidth. | The antisymmetric stretch of CO₂ changes the dipole along the molecular axis. Both bends contribute to the same unresolved band. |
| [Raman activity and depolarization](chapters/04-vibrations-and-spectra/22-raman-activities.md) | The change in the polarizability tensor, averaged over orientations. The ratio of crossed to parallel signal reveals how anisotropic that change is. | Change the incident wavelength. The power changes even with the static molecular activity held fixed. |
| [Spectral density](chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) | Integrated strength distributed over a spectral coordinate. A finite instrument width changes heights. Wavelength and wavenumber densities require different units. | Assign the acetone carbonyl band by its atomic motion, then integrate it in two coordinates. |
| [Anharmonic bands and resonances](chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) | Energy differences between quantized nuclear levels. A fundamental and a nearby overtone of compatible symmetry can repel and share intensity. | Compare two nuclear solvers for HF. Change the CO₂ coupling and inspect a soft water dimer motion. |

![Calculated CO₂ Raman analyzer response and Stokes spectrum](chapters/04-vibrations-and-spectra/figures/22-raman-activities-1.png)

**Try the same molecule in two experiments.** Open [IR in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/21-infrared-intensities.ipynb) and select CO₂ mode 2. At RHF/6-31G its harmonic wavenumber is about 1407 cm⁻¹ and its IR intensity vanishes. In [Raman in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/22-raman-activities.ipynb) that mode has an activity near 12.01 Å⁴/u. The two numbers describe different observables. [Chapter 24](chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) explains the extra structure that appears when the symmetric stretch interacts with the bend overtone.

**What is calculated here?** PySCF supplies the stationary electronic states, derivative integrals and response building blocks. The notebooks implement mass projection, mode matching, IR and Raman contractions, spectral profiles and nuclear solvers in readable Python. Chapter 24 uses published energies for one explicitly labeled reconstruction alongside a separately calculated coupling. Each notebook includes a static figure for GitHub, live controls, numerical checks and readings.

## What changes in a magnetic field?

A field can drive an orbital current, change the field at a nucleus or separate electron spin levels. The new experiments follow those effects to three different measurements. Magnetic susceptibility describes the sample's response. Nuclear magnetic resonance (NMR) resolves local environments and interactions between nuclei. Electron paramagnetic resonance (EPR) probes unpaired electrons.

| Concept or property | What it means | Experiment to run |
|---|---|---|
| [Gauge origin and London orbitals](chapters/05-magnetic-response/25-magnetic-gauge.md) | Different vector potentials can describe the same uniform field. A finite orbital basis may introduce a dependence on the arbitrary origin. A phase on each basis function restores the required transformation. | Move the origin and the nuclei separately. Watch the oxygen shielding in water or a benzene carbon. |
| [Magnetizability](chapters/05-magnetic-response/26-magnetizability.md) | The induced molecular magnetic moment per applied field. Negative components mean the induced moment opposes the field along that axis. Molar susceptibility also includes the magnetic constant and Avogadro's number. | Turn the field from the benzene plane to its normal. Check the sign with a separate energy curvature in nitrogen. |
| [Absolute shielding](chapters/05-magnetic-response/27-nuclear-shielding.md) | A local tensor describes how electronic response changes the field at one nucleus. Its orientational mean is one third of the trace. | Compare methane's nearly isotropic carbon with a proton, then switch to ammonia and water. |
| [Chemical shift](chapters/05-magnetic-response/28-chemical-shifts.md) | The resonance frequency relative to a standard for the same isotope, expressed in ppm. Conformations, environment and calibration all influence predictions. | Compute tetramethylsilane (TMS), fit three training molecules and test both ethanol carbon sites. |
| [Indirect spin coupling](chapters/05-magnetic-response/29-spin-spin-couplings.md) | An electron-mediated interaction between nuclear spins, usually reported as an isotropic coupling in Hz. Contact, spin dipole and two orbital terms can reinforce or cancel. | Compare the signs of C–F and C–H in fluoromethane. Replace a proton by deuterium at fixed geometry. |
| [Electron paramagnetic resonance](chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) | The g tensor sets the field scale for the transition. Hyperfine interactions split the resonance according to nearby nuclear spins. | Resolve four methyl features and rotate the field between two planes for trapped nitric oxide. |

![Origin dependence of a common-gauge water shielding and the origin-independent London value](chapters/05-magnetic-response/figures/25-magnetic-gauge-1.png)

**Start with the puzzle.** [Move the gauge origin in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/25-magnetic-gauge.ipynb). The oxygen stays fixed. Its common-gauge prediction changes while the London value stays constant. Then [select a nucleus](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/27-nuclear-shielding.ipynb) to see a genuine directional dependence as the applied field rotates.

**What is calculated and what is supplied?** Chapters 25–29 implement the response matrices, contractions and post-processing with PySCF integrals. An [optional reference script](tools/magnetic_references.py) checks selected results against a pinned PySCF Properties implementation. Chapter 30 calculates methyl contact density and diagonalizes the spin Hamiltonian. It uses published g values and trapped-NO hyperfine parameters. The [molecular inputs](molecules/README.md) and [numerical checkpoints](benchmarks/README.md) distinguish model calculations from experimental comparisons.

## What can light tell us about a molecule?

Send light through two pure samples of opposite handedness. An ordinary absorption measurement in an isotropic medium can give identical spectra. Measure the difference between absorption of left and right circularly polarized light and the two traces reverse sign. [Reproduce this experiment in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/36-circular-dichroism.ipynb), then switch from methyloxirane to alanine and change the conformation while keeping the same stereocenter.

![Methyloxirane enantiomers have overlapping absorption curves above and opposite electronic circular dichroism below](chapters/06-optical-and-nonlinear-properties/figures/36-circular-dichroism-1.png)

| Question | Molecular property | What to try |
|:---|:---|:---|
| [How quickly can the electrons follow a field?](chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) | Dynamic polarizability relates the induced dipole to an oscillating field. Its real and imaginary parts describe dispersion and absorption. | Change the linewidth. Compare a direct linear solve with a sum over excitations near a resonance. |
| [How much does a gas delay light?](chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) | Refractive index connects molecular response to phase accumulation at a specified number density. | Predict the fringe shift in a 10 cm cell. Check argon and nitrogen against dispersion measurements. |
| [Can a molecule double the frequency?](chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) | The first hyperpolarizability couples two input fields to an output dipole. | Rotate a 1064 nm field and inspect the 532 nm projection. Explain the zero in CO₂. |
| [What survives inversion symmetry?](chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) | The second hyperpolarizability permits a cubic response even in H₂. | Compare a fourth energy derivative with a direct density calculation. Drive the molecule at a finite frequency to compute the third harmonic. |
| [How far does linear polarization rotate?](chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) | Optical rotation arises from different phase velocities of the two circular polarizations. | Change the wavelength, move the origin and compare length and velocity gauges. |
| [Which circular polarization is absorbed more strongly?](chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) | Electronic circular dichroism (ECD) measures a signed absorption difference. | Broaden the sticks, compare conformers and test whether a change of orbital phase can reverse the spectrum. |

**What you implement** · PySCF provides the restricted Hartree–Fock orbitals and integrals. The notebooks build the time-dependent Hartree–Fock matrices, solve for the response, and turn it into observables. Chapters 33–34 implement the density expansion through the second and third harmonics. Chapters 35–36 use electric and magnetic transition moments. These are fixed-geometry electronic calculations. [Check the basis sets, numerical limits and experimental comparisons](benchmarks/README.md) before using the numbers.

## How much charge belongs to an atom?

Start with LiF at 1.564 Å. From **one RHF/cc-pVDZ density**, Mulliken analysis assigns lithium +0.623 e and symmetric Löwdin analysis gives +0.349 e. Two point charges that reproduce the molecular dipole require +0.862 e on lithium. All three models conserve the molecular charge. [Change the distance and basis in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/37-mulliken-and-lowdin.ipynb) and watch which numbers move together.

| Question | Method | Experiment |
|:---|:---|:---|
| [How do we divide overlapping orbitals?](chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) | Assign overlap contributions to AO rows or symmetrically orthogonalize first. | Resolve the oxygen shells of water and the signed spin populations of OH. |
| [Can a nitrogen charge change sign?](chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md) | Stockholder weights partition the density point by point. Hirshfeld-I updates the free-atom references. | Follow NH₄⁺ through the iterations and check the quadrature error separately. |
| [Which charges reproduce the field outside a molecule?](chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) | Constrained least squares fits a molecular electrostatic potential. Hyperbolic restraints penalize large site charges. | Move the fitting surface in methanol and benzene. Measure the error on a surface excluded from the fit. |
| [Is a bond index an integer?](chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) | Mayer and Wiberg indices contract different representations of the one-particle density. | Stretch N₂, ethane and ethylene. Compare changes of basis and verify the spin factor with H₂⁺. |
| [Where do like-spin electrons avoid one another?](chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) | The electron localization function (ELF) compares short-range pair probability with a uniform gas. | Rotate the viewing plane and compare the C–C midpoint with off-axis regions. |
| [Where does one atom end?](chapters/07-real-space-analysis-and-bonding/42-density-topology.md) | QTAIM defines atomic basins through the gradient of the electron density. | Find the water-dimer saddle, trace both paths and check an independent H₂ integral against Critic2. |

![Ethylene ELF map through the molecular plane and a profile across the C–C midpoint](chapters/07-real-space-analysis-and-bonding/figures/41-electron-localization-1.png)

*The midpoint density rises from ethane to ethylene to acetylene. At the same time the midpoint ELF falls from 0.965 to 0.932 to 0.828. [Rotate the plane in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/41-electron-localization.ipynb) to see where the localized regions lie.*

**How to check the calculations** · The chapters derive the partitions and solvers in NumPy and SciPy using PySCF orbitals and integrals. The [validation guide](VALIDATION.md) describes the comparisons with HORTON-Part, ChemTools and Critic2. The [reference wavefunctions and basin tables](benchmarks/critic2) let you repeat the topology analysis independently.

## Why can a molecule have an excited state but no absorption line?

Follow **formaldehyde** from its electronic wavefunction to a vibrational envelope. The first singlet in the planar model has a finite excitation energy and a vanishing electric transition dipole. [Move a slice above the molecule](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/44-transition-and-difference-densities.ipynb) to see a local transition density whose contributions cancel. Then change the nuclear geometry and ask which selection rules survive.

| Question | What you calculate | What to check |
|:---|:---|:---|
| [Which transitions absorb polarized light?](chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) | Build singlet CIS and TDHF response matrices from two-electron integrals. | Compare water with formaldehyde. Rotate the polarizer and test partial oscillator-strength sums. |
| [Where did the charge move?](chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) | Evaluate a transition density and an excited-minus-ground density on the same grid. | Recover ethylene’s transition dipole by quadrature. Explain why the positive part of the difference integrates to less than one. |
| [Can one orbital pair explain a spectrum?](chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) | Decompose the transition matrix into natural transition orbitals. | In pyridine, watch the partial dipole overshoot while the matrix error decreases. |
| [What dipole would an electric field measure?](chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) | Follow an excited state with determinant overlaps and differentiate the total energy. | Separate orbital response from the frozen CIS density. Inspect a projected avoided crossing in acrolein. |
| [Which state did the photon start from?](chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) | Compute absorption, emission and excited-state absorption at matched geometries. | Close the energy cycle for formaldehyde and coumarin. Check the area of a spectrum in eV and nm. |
| [How do the vibrations share intensity?](chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) | Generate displaced CO overlaps and a coupled six-mode progression for formaldehyde. | Turn off mode mixing, increase the quantum cutoff and compare with Psience. |

[Open the Franck–Condon experiment in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/48-franck-condon-and-duschinsky.ipynb) · [Inspect the surface data and regeneration scripts](molecules/excited) · [Check numerical targets](benchmarks/README.md)

![Formaldehyde overlap progression and squared Duschinsky matrix](chapters/08-electronic-transitions-and-vibronic-structure/figures/48-franck-condon-and-duschinsky-1.png)

The figure shows nuclear overlaps. For a symmetry-forbidden electronic transition, the observed intensity depends on how vibration changes the transition moment. The notebooks distinguish that question from convergence of the overlap calculation.

## Will a bound complex form in a gas?

At the RHF/cc-pVDZ level, a water molecule donating a hydrogen bond to ammonia lowers the electronic energy by **26.76 kJ/mol**. Include zero-point motion, thermal excitation and entropy at 298.15 K and a one-bar standard pressure. The calculated standard Gibbs energy becomes **+2.05 kJ/mol**. [Change the temperature and reference pressure in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/50-thermochemistry.ipynb) and inspect which contribution changes the conclusion.

![Enthalpy and entropy contributions to water–ammonia association and a comparison of low-frequency treatments](chapters/09-thermochemistry-and-environment/figures/50-thermochemistry-1.png)

| Physical question | Calculation | Numerical or experimental check |
|:---|:---|:---|
| [How many molecular states contribute?](chapters/09-thermochemistry-and-environment/49-partition-functions.md) | Construct ideal-gas partition functions for nitrogen and water. | Compare the discrete rotor sum with its integral and reproduce ASE free-energy corrections. |
| [How does temperature change binding?](chapters/09-thermochemistry-and-environment/50-thermochemistry.md) | Differentiate log partition functions for water, ammonia and their complex. | Differentiate enthalpy again to check heat capacity. Change the pressure convention without changing the physical mixture. |
| [When does a vibration become a rotation?](chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) | Solve a periodic quantum Hamiltonian for n-butane and ethanol. | Compare quantum populations with separate trans and gauche wells. Recover the free-rotor limit. |
| [How does water stabilize a solute?](chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) | Rebuild the surface charges for methanol and acetone. Reweight ethanol conformers in water. | Compare with FreeSolv and separate cavity-size effects from a change of concentration standard. |
| [What is a voltage measured against?](chapters/09-thermochemistry-and-environment/53-redox-potentials.md) | Pair quinone reduction with ferrocene oxidation in acetonitrile. | Change the reference and compare the methyl shift with published voltammetry. Inspect spin and diffuse-basis sensitivity. |
| [How many ways can a molecule lose a proton?](chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md) | Construct a relative proton-transfer cycle and group hydroquinone microstates. | Compare two held-out phenols with aqueous measurements. Change the reference acid and plot charge fractions against pH. |

**A useful failure to investigate.** The fixed-geometry continuum model predicts a pKa of 2.97 for 4-nitrophenol using phenol as its reference. The [aqueous value at 25 °C](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624718/) is 7.156. The cycle still closes numerically. [Explore the discrepancy](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/54-acidity-and-microstates.ipynb) and decide which additional calculations could distinguish a geometry error from a solvent-model error.

[Inspect the molecular data](molecules/thermochemistry) · [Check numerical targets](benchmarks/README.md) · [Try the research exercises](RESEARCH.md)

## Can a correct density give the wrong sign?

Place carbon at the origin and oxygen along positive z. RHF/cc-pVDZ gives **−0.233 D**. Contract the unrelaxed MP2 density with the dipole operator and the result is still negative, **−0.088 D**. Let the occupied orbitals respond to the field and the MP2 energy derivative gives **+0.381 D**. [Rebuild the missing term in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/55-mp2-dipoles.ipynb) and switch to hydrogen fluoride to see which parts of the explanation transfer.

![CO dipole starting at the RHF value and changing sign after orbital relaxation](chapters/10-correlated-properties-and-research-validation/figures/55-mp2-dipoles-1.png)

| Question | Build | Check |
|:---|:---|:---|
| [55 · What does an MP2 density contain?](chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) | Differentiate pair amplitudes and rotate orbitals with coupled HF response. | Compare the density with PySCF and the full derivative with four field energies. |
| [56 · Why solve a left-state equation?](chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) | Construct a 441-determinant Hamiltonian for water and solve the projected CCSD adjoint. | Test the exact limit in minimal-basis HF and resolve two distinct corrections in water. |
| [57 · Which operator belongs to a relativistic state?](chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md) | Build scalar X2C and transform position in three hydrogen halides. | Shift the origin and release the contractions in HI. |
| [58 · Which basis change matters?](chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) | Compare dipoles, linear and nonlinear response in five basis choices. | Test the electron detachment energy of F⁻ and the method dependence of a CO basis correction. |
| [59 · Does a fitted correction transfer?](chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) | Build gas heat capacities from molecular vibrations and compare to NIST evaluations. | Withhold every temperature of one molecule and enumerate the paired resamples. |
| [60 · Can another program reproduce the result?](chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) | Compare orbital response and energy derivatives for seven molecules in two basis sets. | Audit all 28 targets against [independent Psi4 records](benchmarks/panel) and replay the largest test residual. |

**Two different tests of reliability.** The numerical panel uses the same physical model in both programs. The thermochemistry experiment compares a model with evaluated gas data. In that experiment a frequency correction fitted to water and ammonia increases acetone’s mean absolute error from 0.31 to 12.33 J mol⁻¹ K⁻¹. [Explore the held-out curves](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/59-experimental-uncertainty.ipynb) and [read the validation limits](VALIDATION.md).

## Choose an experiment

Start with [Chapter 01](chapters/01-foundations/01-measuring-properties.md) for the conventions. If you already know Hartree–Fock, try [Chapter 07](chapters/02-electrostatics/07-permanent-dipoles.md) and recover the same dipole from atomic orbitals, grid samples and energy derivatives. For a question about correlation, start with [Chapter 03](chapters/01-foundations/03-reduced-densities.md).

![Energy and occupations during H₂ dissociation in a minimal basis](chapters/01-foundations/figures/03-reduced-densities-1.png)

*In minimal-basis H₂ the restricted determinant keeps two electrons in one orbital. The exact finite-basis singlet develops two comparable occupations as the bond stretches. [Move the bond length in Colab](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/03-reduced-densities.ipynb).*

## Read or run Chapters 01–60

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

- [Learning guide and 60-chapter roadmap](LEARNING.md) connects all ten sections with prerequisites and checkpoints.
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

The [validation guide](VALIDATION.md) explains clean-kernel replay, figure generation and equation checks. Electronic calculations use clamped nuclei and finite basis sets. Chapters 19–24 use these surfaces to model nuclear motion. Numerical agreement across routes checks the specified model. Experimental accuracy is a separate question.

## Reuse and attribution

Original code uses MIT. Original teaching text and figures use CC BY 4.0. See [scope, attribution and third-party material](LICENSE.md).
