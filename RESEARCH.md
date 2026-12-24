# Research exercises

[Study design and evaluation](research/README.md) · [Signed response comparison](benchmarks/tensors/README.md) · [Reference records](data/README.md)

[Chapters](chapters/README.md) · [Theory](THEORY.md) · [References](REFERENCES.md)

Start each study with a copy of the linked notebook. Reproduce its baseline first. Preserve the geometry, basis, SCF threshold, state, units, program versions and any failed calculations with each data table.

## How much correlation can a dipole miss?

Use [Chapter 03](chapters/01-foundations/03-reduced-densities.md). For H₂ at 0.75, 1.5 and 2.4 Å compare RHF with singlet FCI in STO-3G and cc-pVDZ. Transform the correlated one-body matrix to the AO basis with U D Uᵀ. Plot the first two occupations, their missing trace, correlation energy and signed dipole.

**Control.** Inversion forces the centered dipole to vanish in both models. Compare the second moment and pair repulsion to see what the dipole cannot distinguish. Keep all occupation numbers when increasing the basis. Record any near degeneracy before assigning the state.

## Can a good count hide a bad dipole?

Use [Chapter 07](chapters/02-electrostatics/07-permanent-dipoles.md). Keep the CO density fixed. For grid levels 0–4 integrate the count and the z moment, then evaluate both at an origin displaced by five bohr. Keep the same quadrature nodes in absolute coordinates.

**Control.** Write the approximate net charge as Z − Ngrid. The difference of the two numerical dipoles should equal minus five times this charge along z. If it does, the observed origin drift is explained by quadrature. A more accurate count need not imply a more accurate first moment at the original point.

## Does the lowest excited state dominate at every separation?

Use [Chapter 05](chapters/01-foundations/05-perturbation-theory.md). Repeat the H₂⁺ calculation at 1.5, 2, 3 and 4 bohr with cc-pVDZ and aug-cc-pVDZ. Tabulate the gap, transition matrix elements, accumulated parallel fraction and curvature error for four decreasing field strengths.

**Control.** Group degenerate levels. Verify that the product of field strength and transition length is small compared with the gap. A fixed field step that works at equilibrium may leave the linear regime when the gap shrinks.

## Does including another multipole always help?

Use [Chapter 08](chapters/02-electrostatics/08-higher-moments.md). Place probes on a sphere of radius 6, 12 and 24 bohr around water and CO₂. Sample uniformly in azimuth and cosine of polar angle. For each origin and truncation report RMS and maximum absolute errors against the direct Coulomb potential.

**Control.** Fix the probe in the laboratory when translating the expansion center. Plot the error distribution and mark the axial value. A small axial error can come from cancellation. Explain why relative errors become unstable near a nodal direction.

## How transferable is a distributed electrostatic model?

Start with [Chapter 10](chapters/02-electrostatics/10-distributed-multipoles.md). Choose the site weights on one shell. Freeze the parameters, rotate the direction sample and evaluate on two larger shells. Compare the RMS and maximum error with a single-center multipole expansion through rank two. Also assess electric-field errors using [Chapter 09](chapters/02-electrostatics/09-potential-and-field.md).

**Control.** Preserve the same electronic density, geometry and Cartesian origin. Report charge and dipole closure before interpreting the external errors. Distinguish a failure of the partition from a truncation error by adding local second moments.

## Where does the water-dimer model break down?

Repeat [Chapter 12](chapters/02-electrostatics/12-induction.md) at O–O separations of 2.8, 3.0, 3.5 and 4.0 Å. Keep the orientations fixed. Repeat the monomer-in-dimer-basis calculations at every geometry. Record spectral radius, least stiffness, residual, point electrostatics, mutual induction and counterpoise-corrected RHF interaction separately.

**Control.** Replace only the permanent dipole fields with direct monomer density fields at the partner sites. Preserve the same polarizabilities. Compare the two induction curves. An improvement in the total interaction can arise from compensating errors, so report the field errors independently.

## Which approximation controls a polarizability error?

Use [13](chapters/03-response-and-derivatives/13-numerical-differentiation.md), [14](chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) and [15](chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md). Freeze the water geometry and compare finite-field and analytical response at the **same** basis and electronic method. Vary the field step and solver tolerance independently, then add diffuse functions. For PBE repeat at fixed grid levels before comparing across grids.

**Control.** Store the unsymmetrized tensor, maximum antisymmetric component, solver residual and discrepancy from the field derivative. A well-solved linear system can still be a poor physical model.

## Can you identify a missing derivative from its symmetry?

Using [17](chapters/03-response-and-derivatives/17-analytical-forces.md), suppress a single contribution and measure the net force, torque and maximum individual gradient error. For [18](chapters/03-response-and-derivatives/18-cartesian-hessians.md), compare raw translational and rotational residuals at the stationary structure and after bending the molecule.

**Control.** Always compare the full component arrays before applying a symmetry projector. Report which implementation defects would have escaped an aggregate check.

## Vibrational spectroscopy

- **Track a labeled stretch.** Starting from [20](chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md), compare matching directly from H₂O to HDO with matching through 40 intermediate masses. Report the overlap margin between the two best assignments. Use the [21](chapters/04-vibrations-and-spectra/21-infrared-intensities.md) tensor to follow IR intensity along the same path.
- **Separate basis error from differentiation error.** Repeat the [Raman bend check](chapters/04-vibrations-and-spectra/22-raman-activities.md) with diffuse functions at the same geometry. Halve both field and displacement steps independently. Repeat at the new stationary point and report the geometry change separately.
- **Test the resonance model.** Use the [CO₂ cubic projection](chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) with ¹³C. Rebuild modes and oscillator lengths. Predict the splitting before looking up isotopologue data. Keep fitted and predicted couplings in separate columns.

## Magnetic response

- **Gauge and basis convergence.** Repeat [Chapter 25](chapters/05-magnetic-response/25-magnetic-gauge.md) at the same coordinates with progressively more flexible water bases. Plot the common-origin slope separately from the change in absolute GIAO shielding.
- **Chemical shift validation.** Expand the [ethanol experiment](chapters/05-magnetic-response/28-chemical-shifts.md) with additional alcohols. Hold out whole molecules. Keep a record of solvent, temperature, atom equivalence and reference. Compare a calibration excluding all alcohols against one including methanol.
- **Coupling basis design.** Starting with [Chapter 29](chapters/05-magnetic-response/29-spin-spin-couplings.md), vary tight s functions on each nucleus separately. Record the smallest triplet response eigenvalue alongside the four isotropic terms.
- **EPR parameter sensitivity.** For [trapped NO](chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) sweep the unresolved hyperfine magnitude within the published bound and compare it with a variable linewidth. Report which angular data distinguish those effects.

## Optical response · 31–36

1. **Which observable converges first?** For water add diffuse functions one shell at a time. Tabulate the first excitation, oscillator sum, static trace and 589.3 nm trace. Compare the spectral expansion with the driven solve at each basis. Decide whether agreement between solvers predicts convergence with basis size.
2. **Can a gas cell separate density and dispersion errors?** Fit one effective density at 632.8 nm using Chapter 32. Freeze it and predict refractivity at 500 and 800 nm. Compare with the original ideal-gas results at the same temperature. Explain why calibrating away an amplitude error can hide a polarizability error.
3. **Which derivative is trustworthy?** Generate a map of the H₂ static γ error versus maximum field and SCF tolerance. Hold geometry and basis fixed. Use the response recursion as the reference. Repeat at a second bond length and report the range of fields that passes on both geometries.
4. **Does handedness explain a band assignment?** Compare the alanine ECD curves using a common linewidth and gauge. Form a population-weighted spectrum at fixed enantiomer and find a photon energy where the populations matter most. Test a reflected mixture at the same weights. Explain what additional free energies and spectral data would be needed for an experimental assignment.

## Real-space analysis and bonding · 37–42

1. **Which charge predicts the dipole?** At five LiF distances compute the Mulliken, Löwdin and dipole-matched charges. Report the error of the first two charge pairs in dipole units. Repeat with diffuse functions and distinguish changes of the density from changes of the assignment rule.
2. **How much of Hirshfeld-I comes from the ion library?** Freeze the NH₄⁺ orbitals, replace just the N⁻ radial density and check its integral before iterating. Record the final nitrogen charge, convergence history and sensitivity to the reference tail. Compare with changing the molecular basis alone.
3. **Does a restraint transfer?** Fit methanol on a family of training surfaces and reserve one torsion angle for final testing. Select the restraint on a validation surface first. Compare the frozen model with and without equivalent methyl hydrogens.
4. **Can one number describe a C–C bond?** Across the same ethylene stretches, record the Wiberg and Mayer indices, midpoint ELF, transverse ELF maximum and density Hessian eigenvalues. Test which trends survive a change of basis and which depend on how the viewing plane cuts the π density.
5. **Which numerical error matters at a weak contact?** Vary the O···O distance in the water dimer. Use continuation and an independent seed at each step. Check both path endpoints and inspect small Hessian eigenvalues. Distinguish disappearance of a stationary point from failure of a local solver.

## Electronic transitions and vibronic structure · 43–48

**Track one state across basis sets.** Repeat the formaldehyde scan in 6-31G*, aug-cc-pVDZ and a larger diffuse basis. Match states by a rectangular AO overlap and determinant minors. For a near-degenerate cluster compare the singular values of the subspace overlap. Report irreducible representations, the NTO participation ratio and component-resolved oscillator strengths. Explain any change of rank.

**An excited dipole error budget.** In s-trans acrolein, vary the field step and SCF tolerance independently. Compare total-energy derivatives with a density expectation. Resolve the difference into an orbital response and a numerical residual. To compare with a correlated calculation use the same geometry and orientation.

**Can vibration activate a dark electronic line?** At the formaldehyde ground structure displace along each normal coordinate in both directions. Track the electronic phase by signed overlaps before differentiating transition moments. Use symmetry to predict which components may change. Compare a first-order Herzberg–Teller model with the Condon limit. Keep the two equivalent excited wells and the missing tunneling treatment explicit.

## Thermochemistry and environment · 49–54

**Association entropy.** Reoptimize the water–ammonia complex at a second level of theory. Match normal modes before changing the low-frequency treatment. Report separately the effects of geometry, electronic energy, basis sharing and the softest vibrational coordinate. Convert the dimensionless equilibrium constant to a predicted complex abundance for specified partial pressures.

**Thermal averaging versus a solvent calculation on one structure.** Repeat the ethanol scan from the opposite direction. Determine whether the same basins appear, calculate a continuum shift along the whole path and build gas and solution rotor Hamiltonians. Compare the exact ratio of the two rotor sums with the three-minimum approximation. Avoid including the same torsion twice.

**Reference cancellation.** Design a held-out series of quinones or substituted phenols. Freeze the reference, basis and solvent protocol before calculating the test molecules. Compare the effect of relaxing ions and adding explicit first-shell solvent structures. Report absolute residuals, pairwise spacing errors and sensitivity to the reference. Keep electrochemical medium, protonation and the measured quantity explicit.

## Correlated properties and research validation · 55–60

[Read the section](chapters/10-correlated-properties-and-research-validation) · [Independent numerical panel](benchmarks/panel)

1. **Track the CO sign reversal.** Scan five bond lengths around 1.128 Å. Plot the HF, fixed MP2 and orbital terms separately. Confirm the total by field differences at each geometry and compare the basis dependence of the crossing.
2. **Test the adjoint beyond the minimal space.** For a two-electron system enlarge the virtual space while retaining the complete singles and doubles limit. Compare the left derivative with a normalized right-state expectation and an independent full CI value. Monitor the Jacobian condition number.
3. **Separate contraction and picture change.** Repeat the HI calculation in a larger basis and compare contracted and uncontracted results with the same nuclear model. Document any direction in which the overlap becomes poorly conditioned.
4. **Predict a new family.** Add gas heat-capacity curves for at least three related species. Reserve the entire family before fitting. Report paired residuals and sensitivity to low-frequency treatment. Distinguish fitted table values from individual measurements.
5. **Run a blind extension.** Exchange only geometries and conventions with a second group. Archive your predictions before receiving their field series. Report per-property errors, resource use and all failed cases. Keep solvent or NMR challenges in their own tables.
