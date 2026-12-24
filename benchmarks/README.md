# Numerical checkpoints

[Signed vectors and field samples](tensors/README.md) · [Saved evidence](../data/README.md) · [Coverage](../INDEX.md#checks-and-theory)

[Geometry and model definitions](../molecules/README.md) · [Replay instructions](../VALIDATION.md)

These are rounded values from the executed examples. Test the full-precision identities in the notebooks. Rounding, BLAS libraries and equivalent choices within degenerate subspaces may change individual coefficients. An experimental measurement is never used as the acceptance threshold for an SCF implementation.

| Chapter | Reproduce | Approximate result | Independent check or diagnostic |
|---|---|---:|---|
| 01 | CO dipole along C → O in D | −0.233600 | Rotate by 180° and recover +0.233600 on fixed z |
| 02 | O₂ alpha and beta counts on level 3 | 9 and 7 | Overlap traces, tolerance 0.00002 electrons for the grid |
| 03 | He total FCI energy in hartree | −2.88759483 | Direct solver and contracted density matrices |
| 03 | H₂ at 2.4 Å, total FCI energy in hartree | −0.93725495 | Swapping the middle pair indices spoils the energy by about −0.214 hartree |
| 04 | NH₄⁺ dipole change in e bohr | (−0.3, 0.7, −0.6) | Recompute integrals about the displaced origin |
| 05 | H₂⁺ transverse and parallel polarizabilities in au | 1.708313 and 5.061712 | Curvature at field step 0.0001 |
| 05 | LiH parallel response in au | 12.5371 frozen, 20.7880 relaxed | Halve the field step for the relaxed result |
| 06 | H₂⁺ slope at 2.4 bohr in hartree per bohr | 0.02918204 | Analytic gradient and displaced energies, 0.24032237 if the metric term is omitted |
| 07 | Water dipole along +z in e bohr | 0.80909051 | Grid within 0.000005 and field extrapolation within 0.0000002 |
| 08 | CO₂ axial Buckingham quadrupole in e bohr² | −3.9598374 | PySCF tensor and two equal transverse components |
| 08 | CO₂ potential at z = 12 bohr in au | −0.0023187584 | Compare the monopole through octupole partial sums |

Revisit [the research exercises](../RESEARCH.md) to test whether apparent agreement survives a change of basis, geometry or probe direction.

## Field and induction checkpoints

| Chapter | Reproduce | Approximate result | Diagnostic |
|---|---|---:|---|
| 09 | Formaldehyde potential at (2.4, 3.3, 4.1) bohr | −0.02341648 au | Differentiate along all three axes and compare with the electronic integral derivative |
| 10 | Water, decay 1.5 per bohr, 64 probes at 6 bohr | RMS 0.00646929 au | With amplitudes proportional to nuclear charge, RMS falls to 0.00232925 au with the same first moment |
| 11 | Water mean polarizability, cc-pVDZ to aug-cc-pVDZ | 5.01059 to 8.13432 au | Separate basis effects from field-step errors |
| 11 | Tilted N₂, xz response | 1.14796 au | Four mixed field energies, a dipole derivative and a rotated tensor |
| 12 | Ne at 6 bohr from F, permanent HF dipole only | −45.3116 microhartree | Doubling the separation divides the magnitude by 64 |
| 12 | Water dimer at 3 Å, point induction and CP-corrected RHF interaction | −0.46823 and −4.73046 millihartree | Distinct observables. Check the induction solver against the variational energy, and the RHF interaction against calculations with ghost atoms. |

## Response and nuclear derivatives

| Chapter | Reference calculation | Checkpoint from the saved run |
|---|---|---|
| 13 | CO, RHF/cc-pVDZ | Signed z dipole near −0.09191 au and axial response near 12.1733 au. The best step can vary by platform. |
| 14 | H₂O, RHF/cc-pVDZ | A 95 by 95 static response matrix gives a diagonal polarizability of approximately (6.90605, 3.04035, 5.08539) au. Compare with Chapter 11. |
| 15 | PBE0/6-31G, grid level 2 | Axial response near 12.62788 au for CO and 4.71811 au for water. Reference grid, basis and geometry are essential. |
| 16 | LiH width under x field and simultaneous rotation of the measurement axis | The orbital term is approximately −0.95353 and the explicit term −0.82020 in the chapter's parameter convention. |
| 17 | RHF water and ammonia, PBE water | All 30 gradient components are checked. The largest change from dropping node and weight derivatives in this water example is about 0.0001065 hartree per bohr. |
| 18 | RHF/6-31G stationary water and carbon dioxide | Water has six independent external directions. CO₂ has five, with a repeated internal bending curvature near 0.21355 hartree per bohr squared. |

The tests use tolerances on physical quantities, matrix entries and residuals. A solver iteration count, an arbitrary MO phase or a particular basis within a degenerate eigenspace is not a reference value.

## Vibrational checkpoints

| Chapter | Numerical result | What limits the comparison |
|---|---|---|
| 19 | Water modes at 1737.01, 3988.50 and 4145.43 cm⁻¹. The CO₂ bend occurs twice at 656.57 cm⁻¹. | Compare PySCF projectors with the same isotope masses. |
| 20 | HDO modes at 1524.60, 2950.88 and 4071.73 cm⁻¹ | Either site yields the same frequencies. The signed displacement vectors depend on labeling. |
| 21 | CO₂ asymmetric stretch about 918.78 km/mol. Each bend about 67.16 km/mol. | Check the complete Cartesian tensor before squaring. |
| 22 | CO₂ symmetric stretch activity 12.014 Å⁴/u and depolarization ratio 0.2040 | Static RHF/6-31G. The other vibrations have negligible Raman activity in this approximation. |
| 23 | Acetone carbonyl mode around 2130 cm⁻¹. Water stick sum 180.32 km/mol. | Minimal basis for acetone. Compare areas over identical windows after transformation. |
| 24 | HF fundamental 4266.77 cm⁻¹ from PT2 and 4271.50 cm⁻¹ on a grid. CO₂ cubic coupling magnitude 55.94 cm⁻¹. | The effective 53.31 cm⁻¹ coupling inferred from the published doublet is a separate reconstruction. |

## Magnetic response checkpoints

| Chapter | Result | Validation boundary |
|---|---|---|
| 25 | Water oxygen at RHF/cc-pVDZ, common origin on O 293.703 ppm, London 347.960 ppm | Translating molecule and common origin together leaves their relative coordinates unchanged. |
| 26 | N₂ perpendicular and parallel −1.80381 and −3.76974 au. Benzene in-plane and normal −7.32742 and −24.93145 au. | Matched GIAO calculations with the iterative extension. The separate N₂ finite-field comparison uses ordinary AOs. |
| 27 | Isotropic proton shielding in water, methane and ammonia 31.382, 31.614 and 32.123 ppm | Compare every equivalent site and check the full water tensor after translation. |
| 28 | Two-site ethanol MAE about 4.50 ppm directly and 2.83 ppm calibrated | Reference scenario at 297.15 K and a gauche gap of 1 kJ/mol. This small holdout cannot establish transferable accuracy. |
| 29 | HF 524.585 Hz. CH₃F C–F −66.130, C–H 163.450 and F–H 57.700 Hz | The independent comparison is for traces. The ordered DSO dyad uses a transpose relative to the extension on non-collinear pairs. |
| 30 | Methyl proton contact about −113.26 MHz. Four model resonances near 332.90, 336.95, 341.00 and 345.05 mT. | UHF contact-only model with supplied g, 9.5 GHz and field along z. These are simulated lines. |

## Optical and nonlinear properties · 31–36

These are rounded **reproduction targets** at the [specified geometries and bases](../molecules/README.md). Use the notebook assertions to check residuals and symmetries. Raw orbital phases and individual vectors in degenerate subspaces can differ between eigensolvers.

| Chapter | Quantity to reproduce | Independent check or limitation |
|:---|:---|:---|
| 31 | Lowest singlet roots of water and ethylene near 8.6390 and 8.1216 eV. Oscillator sums near 8.204 and 9.740. | Compare a complex driven solve with all paired modes. Compare the sums with 10 and 16 electrons to expose basis incompleteness. |
| 32 | At 632.8 nm, 101325 Pa, refractivity in ppm is 241.61 for Ar at 273.15 K and 271.19 for N₂ at 288.15 K. | The experimental fits give 281.17 and 282.20 ppm. Check the pressure derivative at zero density separately. |
| 33 | Water βzzz in atomic units is −5.01315 at zero frequency and −5.32005 for SHG at input energy 0.0428 hartree. | Verify static permutation symmetry before averaging. The published HF comparison gives −7.30 and −7.81 with a different calculation. CO₂ remains zero by inversion. |
| 34 | Longitudinal H₂ γ in atomic units is 570.1254 from response, 570.1211 from the extrapolated second derivative of α and about 570.1252 from a degree-six fit at maximum field 0.006 au. | Third harmonic generation at 1064 nm gives about 657.27. The change to aug-cc-pVTZ shifts the static value to about 603.98. |
| 35 | S-methyloxirane at 589.3 nm gives specific rotations of −40.09 and −48.39 in length and velocity forms, in degrees per dm per g/mL at the coordinate origin. | At (2, −3, 1) bohr the length result becomes −109.90 while the velocity result remains −48.39. Use corresponding origins for the mirror comparison. |
| 36 | First four methyloxirane singlet energies in eV are 9.67341, 10.26146, 10.68821 and 11.22648. The two alanine first roots are 5.25734 and 5.32658. | Check a separate generalized eigenproblem for the epoxide, compare transition operators and integrate broadened sticks. The conformer differences depend on the small basis. |

For 35–36 the reflected molecule should reverse signed quantities and preserve ordinary absorption. Agreement with that identity alone cannot validate the absolute sign convention or the location of an experimental band.

## Real-space analysis and bonding · 37–42

These are numerical checkpoints for the [listed structures](../molecules/README.md). Partial charges, localization and pair indices depend on the chosen definition. No experimental atomic charges are assumed.

| Chapter | Reproduction target | Diagnostic |
|:---|:---|:---|
| 37 | RHF/cc-pVDZ water has an AO density trace near 6.5243 and a metric trace of 10. In OH the Mulliken hydrogen spin population is about −0.04856. | The two atomic spin populations add to one. For LiF at 1.564 Å the cc-pVDZ lithium charges are +0.62274 and +0.34933 e. |
| 38 | The formaldehyde oxygen charge changes from −0.27003 to −0.47092 e. Ammonium nitrogen changes from +0.08603 to −0.96095 e. | On the fine grid, the total NH₄⁺ charge differs from +1 by under 0.000001 e. Check the original and converged weights with the same ionic library. |
| 39 | Methanol at a training scale of 1.6 with tied methyl protons has a held-out RMS error near 1.016 thousandths of an atomic unit without restraint. | At strength 0.00001 the error is about 1.034 in the same units. The held-out surface is fixed at scale 2.2. Stronger restraints can worsen prediction. |
| 40 | At the starting geometries, cc-pVDZ Mayer and Wiberg values are 2.9280 and 3.5167 in N₂, 1.0699 and 1.0969 in ethane, 2.0584 and 2.1105 in ethylene. | Both give 0.5 on the minimal-basis one-electron test by symmetry. Compare atom orders and verify an independent triangular loop. |
| 41 | Zero-angle ELF at the C–C midpoint is 0.96479 in ethane, 0.93177 in ethylene and 0.82795 in acetylene. | The analytic kinetic energy of ethylene is about 77.87537 hartree. Check the numerical integral as well as the dimensionless ratios. |
| 42 | The water-dimer H···O critical point is near (0.025707, 0, 0.169449) Å. Its density is 0.022821 and its Laplacian is +0.094942 in atomic units. | Compare the same stationary point on [the exported density](critic2/saddles.csv). Inspect both [basin populations and integrated Laplacians](critic2/basins.csv). |

H₂ has a symmetry-enforced population of one per atom. An independent cylindrical quadrature recovers that value. Critic2's final polar grid gives 0.999997 on each site. In CO the carbon population ranges from 4.632016 to 4.632255 across the three grids, and oxygen stays near 9.368014. These data support reporting populations to about 0.001 electron. The electron residual alone would understate the uncertainty in an individual basin.

## Electronic transitions and vibronic structure · 43–48

[Read the chapters](../chapters/08-electronic-transitions-and-vibronic-structure) · [Surface records](../molecules/excited) · [Independent reference procedure](../VALIDATION.md)

| Calculation | Numerical checkpoint | Interpretation |
|:---|:---|:---|
| 43 · CIS/aug-cc-pVDZ | H₂O first line 8.68154 eV, f = 0.050852. H₂CO first line 4.55637 eV, f below 10⁻¹⁵. | Check the axis convention and the spin factor. |
| 44 · CIS/6-31G* | Ethylene first moment magnitude 1.70757 au. Level-3 grid positive difference integrates to about 0.306 electrons. | Each attachment and hole integral is one. |
| 45 · CIS/6-31G | Pyridine root 6 near 8.900 eV, effective pair count 2.327. Two pairs retain 92.43% of the weight. | Compare weights and subspaces independently of phase. |
| 46 · CIS/6-31G* | Formaldehyde first excited magnitude 0.730 D from fixed orbitals, 1.519 D from the total derivative. | These are computed at a common ground-like geometry, without nuclear relaxation. |
| 47 · Formaldehyde | Vertical absorption 4.78814 eV, vertical emission 3.97184 eV, adiabatic gap 4.54073 eV and local harmonic origin 4.43823 eV. | The excited and ground relaxation energies sum to 0.81629 eV. |
| 47 · Coumarin | Vertical absorption 4.93697 eV, vertical emission 3.82441 eV, adiabatic gap 4.36915 eV. | The lowest singlet has an absolute overlap above 0.96 between successive structures. No zero-point correction is included. |
| 48 · Carbon monoxide | 2442.29 and 1651.09 inverse centimetres. The equal-curvature Huang–Rhys factor is 3.22012. | Use the ground curvature for the Poisson check. |
| 48 · Formaldehyde | Vacuum probability 0.090753. Through 4, 7 and 9 quanta the sums are 0.94575, 0.99701 and 0.99952. | The tail is measurable because the truncated probability is left unscaled. |

## Thermochemistry and environment · 49–54

[Read the chapters](../chapters/09-thermochemistry-and-environment) · [Regenerate the data](../molecules/thermochemistry)

| Experiment | Checkpoint | Use |
|:---|:---|:---|
| 49 · N₂ and H₂O at 298.15 K, 1 bar | Gibbs corrections to the electronic energy of −31.850 and +14.180 kJ/mol | Compare with ASE including unscaled ZPE and identical isotope-averaged masses. |
| 50 · Water–ammonia association | Electronic −26.758, zero point +9.046, thermal enthalpy −1.561 and entropy contribution +21.323 kJ/mol | The one-bar reaction Gibbs energy is +2.050 kJ/mol. A 100 inverse centimetre floor raises it to +6.209. |
| 51 · Three-minimum gas weights at 298.15 K | Trans fractions of 0.65190 for butane and 0.40398 for ethanol | The full periodic calculation has a different partition sum. The reduced moments are 18.7521 and 0.85167 u Å². |
| 52 · C-PCM, radius scale 1.2 | Electronic shifts of −6.062 and −7.727 kcal/mol for methanol and acetone | FreeSolv gives −5.10 and −3.80 kcal/mol. The reversal survives a common standard-state conversion. |
| 53 · Quinones versus Fc in MeCN | Plus-basis potentials of −1.0411 and −1.1403 V for BQ and MeBQ. The methyl shift is −99.21 mV. | The experimental midpoint shift is −81.5 mV. The model omits ion pairing and geometry relaxation. |
| 54 · Aqueous phenol reference | Predicted 4-chloro and 4-nitro values of 8.831 and 2.968 | The measured values are 9.418 and 7.156. A constant reference shift cannot fix the 3.60-unit spacing error. |

The first three rows test statistical assembly and the stated approximations. The last three include experimental comparisons to expose model errors. See [sources](../REFERENCES.md) and [validation scope](../VALIDATION.md) before interpreting agreement.

## Correlated properties and research validation

| Chapter | Reproduce | Diagnostic |
|:---|:---|:---|
| 55 | CO/cc-pVDZ MP2 dipole +0.3812 D | Orbital correction +0.4689 D. The unrelaxed sum has the opposite sign. |
| 56 | Water/STO-3G CCSD dipole 0.636182 au | Fixed-orbital adjoint 0.635260 au, normalized expectation 0.634004 au. |
| 57 | Contracted HI scalar dipole 0.56838 D | Hold the density fixed. The operator adds about 10.64 microdebye. |
| 58 | F⁻ axial response 0.8771 → 5.6183 au | Augmenting cc-pVDZ also reverses the predicted sign of the detachment energy. |
| 59 | Held-out acetone heat capacity MAE 12.33 J mol⁻¹ K⁻¹ | Compare with 0.31 unscaled. Enumerate the 27 paired group draws for the fixed models. |
| 60 | H₂O/aug-cc-pVDZ axial polarizability 8.04848 au | Inspect all [18 independent records](panel), including two extra species for Chapter 58. |
