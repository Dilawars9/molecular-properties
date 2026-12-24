# Molecular inputs

[Learning guide](../LEARNING.md) · [Numerical checkpoints](../benchmarks/README.md)

The executable definitions live in each notebook so the initial geometry and units travel with it. These are fixed test geometries. The scans change only the listed coordinates. The calculations use no isotope masses, vibrational averaging, solvent or applied magnetic field.

| System | Charge | 2S input | Geometry in ångström unless marked | Model | Chapters |
|---|---:|---:|---|---|---|
| CO | 0 | 0 | C at origin, O on +z at 1.1282 | RHF/cc-pVDZ | 01, 06, 07 |
| H₂O | 0 | 0 | O at origin, xz plane, both H toward +z, O–H 0.9572, angle 104.5° | RHF/cc-pVDZ | 01, 02, 07, 08 |
| O₂ | 0 | 2 | z = ±0.60376 | UHF/cc-pVDZ | 02 |
| He | 0 | 0 | Origin | FCI/cc-pVDZ | 03 |
| H₂ | 0 | 0 | Origin to +z, 0.6–3.2, pair example at 2.4 | RHF and FCI/STO-3G | 03 |
| NH₃ | 0 | 0 | N at origin, H at azimuths 0°, 120°, 240° with radius 0.94 and z = −0.38 | RHF/cc-pVDZ | 04 |
| NH₄⁺ | +1 | 0 | N at origin, H on four alternating cube corners with positive sign product, N–H 1.03 | RHF/cc-pVDZ | 04 |
| CO₂ | 0 | 0 | C at origin, O on z at ±1.16 | RHF/cc-pVDZ | 04, 08 |
| H₂⁺ | +1 | 1 | z = ±1 **bohr** | One electron/aug-cc-pVDZ | 05 |
| LiH | 0 | 0 | Li at origin, H on +z at 1.595 | RHF/aug-cc-pVDZ | 05 |
| H₂⁺ | +1 | 1 | First H at origin, second along +z at 1.4–3.8 **bohr** | One electron/cc-pVDZ | 06 |

PySCF's spin input is the alpha minus beta electron count for these highest-weight states. The unrestricted determinant can have spin contamination. Chapter 02 prints its spin diagnostic. The charged H₂⁺ calculations have different origins **and** bases. A shift of origin changes a permanent ionic dipole while the clamped-nuclei polarizability is unchanged at fixed basis and geometry.

## Additional systems for Chapters 09–12

All are neutral closed-shell RHF models. Coordinates below are in ångström. Probe displacements, tensor calculations and point-site separations in the notebooks use bohr.

| System | Geometry | Basis | Chapters |
|---|---|---|---|
| Hydrogen fluoride | F at origin, H at z = 0.9168 | cc-pVDZ in 09, aug-cc-pVDZ in 12 | 09, 12 |
| Formaldehyde | C at origin, O at z = 1.208, H at (±0.943, 0, −0.587) | cc-pVDZ | 09 |
| Benzene | Regular xy hexagon, C radius 1.397, H radius 2.477 | 6-31G | 10 |
| Water | Chapter 01 geometry | cc-pVDZ in 10 and 11, aug-cc-pVDZ in 11 and 12 | 10–12 |
| N₂ | At ±0.54885 on z, also aligned along normalized (1, 2, 3) | cc-pVDZ and aug-cc-pVDZ, augmented for tilted case | 11 |
| HF with Ne | Ne on the positive z ray from F beyond H for the one-site examples | Isolated aug-cc-pVDZ inputs | 12 |
| Water dimer | Rotate the donor by −52.25° and acceptor by +25° around y. Translate acceptor by +3.00 along z. | aug-cc-pVDZ, including ghost calculations | 12 |

The dimer is a fixed hydrogen-bond geometry. The stability scan changes point-site separations at fixed monomer tensors, extending deliberately into the unphysical short-range regime.

## Response and derivative calculations

Positions in this table refer to the geometry definitions above unless a stationary geometry is specified. Cartesian displacements in the code are in bohr. All models are neutral restricted singlets.

| Chapter | Systems and methods | What varies |
|---|---|---|
| 13 | CO and HF, RHF/cc-pVDZ | Field along +z and −z, SCF tolerance and stencil |
| 14 | H₂O, RHF/cc-pVDZ | Three static fields at the same geometry as Chapter 11 |
| 15 | CO and H₂O, RKS/6-31G | Local control on CO. PBE with 0%, 25% or 50% HF exchange at PySCF grid levels 0–2 for both species |
| 16 | LiH and CO, RHF/cc-pVDZ | Three linear and six quadratic one-electron perturbations, projected width along normalized (1, 2, 3) |
| 17 | H₂O and NH₃, RHF/6-31G. Also H₂O, PBE/6-31G | All Cartesian coordinates, displaced by 0.0002 bohr for verification. PBE uses level 1 and full grid response |
| 18 | H₂O and CO₂, RHF/6-31G | Solve symmetry-reduced stationarity equations. Initial water H positions are (±1.43, 0, 1.10) bohr and initial CO₂ oxygen positions are (0, 0, ±2.18) bohr. The central atom is at the origin. |

Chapter 18 displaces each stationary geometry along all nine Cartesian coordinates. Do not reuse the original unoptimized coordinates to check for rotational zero modes.

## Isotopes and vibrational surfaces

| Chapter | System | Construction |
|---|---|---|
| 19–22 | H₂O, CO₂ | Re-solve Chapter 18 stationarity conditions at RHF/6-31G. Coordinates in bohr, water in xz, CO₂ along z, central atom first. Use ¹H, ¹²C and ¹⁶O masses. |
| 20 | HDO, D₂O | Replace hydrogen masses by 2.01410177812 u at the positive and/or negative x sites. Keep electronic charges and Cartesian force constants. |
| 23 | Water and acetone | Water as above. In acetone place oxygen first, the carbonyl carbon second and build two methyl groups from tetrahedral directions. Optimize all ten atoms at RHF/STO-3G. |
| 24 | ¹H¹⁹F, CO₂, (H₂O)₂ | Minimize the HF bond at RHF/cc-pVDZ. Sample from 0.65 bohr inward to 1.15 bohr outward. Use RHF/6-31G for CO₂ and two rigid waters. Point a donor O–H along +z and rotate the acceptor by 25° about y. Vary only O···O separation. |

## Magnetic response and spin systems

The notebooks generate the coordinates from the following parameters. Geometry inputs are in ångström and magnetic gauge origins are in bohr. All sites use the stated basis unless a sensitivity experiment changes it.

| Chapter | Molecular input | Model and interpretation |
|---|---|---|
| 25 | H₂O, O–H 0.9572 and angle 104.5°. Benzene in xy with C and H radii 1.397 and 2.483. | RHF. Water STO-3G, 6-31G and cc-pVDZ. Benzene STO-3G. The common origin scan follows (0.8, 0, 0.6). |
| 26 | N₂ centered on z with bond length 1.09770. Same benzene as 25. | RHF/cc-pVDZ for nitrogen. London tensors and a separate common-origin finite-field N₂ check. |
| 27 | Water as in 25, tetrahedral CH₄ with C–H 1.087 and pyramidal NH₃ with N–H 1.012 and angle 106.7°. | RHF/cc-pVDZ comparison with a four-basis survey on water. Central atom first. |
| 28 | Idealized TMS (Si–C 1.87), methanol, acetonitrile, acetone and ethanol. C–H 1.09, ethanol C–C 1.51 and C–O 1.43. | Gas-phase RHF/STO-3G. Compare with carbon shifts in CDCl₃. Ethanol torsions 180°, +60°, −60°. The adjustable per-member free energy gap is a scenario input. |
| 29 | HF 0.917 and CH₃F with C–F 1.382, C–H 1.09, ideal tetrahedral directions. | RHF/cc-pVDZ including a second HF solve with uncontracted H. The isotope test holds the electronic model fixed. |
| 30 | Planar ¹²CH₃ with C–H 1.079, spin doublet. Trapped ¹⁴N¹⁶O is a separate spin model with no gas-phase geometry. | UHF/cc-pVDZ contact estimate for methyl. Both examples use published g values. NO uses reported hyperfine magnitudes with the unresolved first component set to zero, coaxial tensors and no quadrupole term. |

## Optical response · 31–36

All geometries are neutral singlets with coordinates in ångström. The notebooks include the exact inputs and can run without this directory. All runs start from RHF.

| System | Geometry and frame | Orbital basis |
|:---|:---|:---|
| H₂O | O at zero, O–H 0.9572, angle 104.5°, xz plane with both H at positive z | aug-cc-pVDZ |
| Ethylene | C at z = ±0.669, H at x = ±0.923 and z = ±1.236 in the same plane | 6-31G |
| Ne, Ar, N₂ | Atoms at zero, N–N 1.0977 along z centered at zero | aug-cc-pVDZ |
| CO₂, urea | O–C–O on z with C–O 1.16. Idealized planar urea with C=O 1.22 along positive z. See `urea()` in Chapter 33 for each N and H. | 6-31G |
| H₂ | H–H 0.740 along z | aug-cc-pVDZ and basis scan in Chapter 34 |
| [S-methyloxirane](S-methyloxirane.xyz) | Propylene oxide, the same structure for rotation and absorption | 6-31G |
| [S-alanine A](S-alanine-A.xyz), [S-alanine B](S-alanine-B.xyz) | Two neutral gas-phase conformers. The N–Cα–C–O carbonyl torsions are approximately −159.1° and −144.6°. | STO-3G |

The XYZ files preserve the coordinates used for the spectra to eight decimal places. To generate candidates, start from `C[C@H]1CO1` or `N[C@@H](C)C(=O)O` in RDKit 2026.09.3, add explicit hydrogens and embed 24 structures with ETKDGv3, seed 338, one thread. Minimize with MMFF94 for up to 600 iterations. Sort converged structures by energy and skip candidates within 0.001 kcal/mol of any retained energy. The selected conformer IDs in this run were 22 for methyloxirane and 8 and 22 for alanine. This selection supplies distinct examples without specifying equilibrium populations.

Generate the opposite enantiomer by negating every x coordinate. Reflect a displaced origin as well when testing parity. A new geometry optimization could change the conformation and obscure the symmetry test.

## Real-space analysis and bonding · 37–42

All inputs are fixed geometries in ångström. Each notebook contains its own coordinates. The gas-phase models below are controlled examples for comparing partitions at a common geometry. The neutral closed-shell species use RHF. Free atoms and OH use explicit spin populations.

| Chapter | Molecular inputs | Basis and coordinate choices |
|:---|:---|:---|
| 37 | H₂O, OH, LiF | Water as in 31, OH doublet at 0.970 Å, both cc-pVDZ. Li at zero, F on z from 1.564 to 2.500 Å in STO-3G, 6-31G, cc-pVDZ and aug-cc-pVDZ. |
| 38 | CH₂O, NH₄⁺ | 6-31++G for molecules and pro-atoms. C at zero, O at z = 1.208, H at x = ±0.940 and z = −0.584. Tetrahedral ammonium uses four N–H distances of 1.030. H⁺ has an empty density. |
| 39 | Methanol and benzene | RHF/6-31G* with spherical d functions. C–O 1.43, methyl C–H 1.09, hydroxyl H at (0.907, 0, 0.315) relative to O. The two hexagons in benzene have radii 1.397 and 2.483. |
| 40 | N₂, ethane, ethylene, H₂⁺ | Heavy nuclei on z. Starting distances 1.098, 1.535 and 1.338 in 6-31G and cc-pVDZ. Stretch by translating intact groups in opposite directions. H₂⁺ at 1.060 uses a single occupied spin orbital in STO-3G. |
| 41 | Ethane, ethylene, acetylene and H₂ | RHF/cc-pVDZ. Staggered ethane and planar ethylene use Chapter 40 geometries. Acetylene has C–C 1.203 and C–H 1.061. H₂ at 0.740 checks the single-orbital limit. |
| 42 | H₂, ethene, water dimer and CO | RHF/cc-pVDZ. H₂ and ethene as above. O···O 2.910 along z, O–H 0.9572, H–O–H 104.5°. The donor O–H points at the acceptor, whose bisector is tilted 55° toward x from positive z. CO is centered on the bond midpoint with C at z = −0.564 and O at +0.564. |

For a direct topology comparison use the [exported orbital files](../benchmarks/critic2). The coordinates in the WFN files are in bohr. Keep the accompanying atom order when comparing critical points and basin integrals.

## Electronic transitions and vibronic structure · 43–48

- Chapters 43–45 use water with a 104.5° angle and 0.9572 Å bonds, planar formaldehyde with a 1.208 Å carbonyl and planar ethylene with a 1.338 Å carbon backbone. The molecules lie in the xz plane. Each notebook lists its own basis.
- The pyridine (45) and s-trans acrolein (46) examples use RDKit 2026.09.3, ETKDGv3 seed 338, MMFF94 relaxation and a planar projection in the xy frame. The starting SMILES were `n1ccccc1` and `C=CC=O`. The four heavy atoms of acrolein were set to a trans dihedral before the last minimization. Reuse the six-decimal notebook coordinates for the stated axes.
- [Two-surface archive](excited) · Formaldehyde and coumarin geometries in bohr, electronic energies, gradients, formaldehyde Hessians and normal modes, plus reference probabilities. The optimized formaldehyde geometries differ from the earlier illustrative geometry.
- [CO surface calculation](../tools/co_surfaces.py) · Isotopic masses, bond-length optimization and the five-point curvature used in Chapter 48.

## Thermochemistry and environment · 49–54

The [thermochemistry archive](thermochemistry) contains optimized RHF gas structures, unscaled frequencies, two periodic torsion scans, the inputs to 23 pairs of vacuum and continuum calculations and explicit regeneration commands. Gas geometries are in bohr. Torsion and solution structures are in Å. Each notebook embeds its own required inputs.

## Correlated properties and research validation

[Chapters 55–60](../chapters/10-correlated-properties-and-research-validation) share these inputs.

- The [panel geometries](../benchmarks/panel/inputs.json) are in bohr. Keep the axes fixed. CO places oxygen toward positive z. Hydrogen fluoride places H toward positive z. Water has both H atoms on the positive z side.
- Chapter 57 places Cl, Br or I at the origin and H on positive z at 1.275, 1.414 or 1.609 Å respectively. Use point nuclei and the same x2c-svpall basis for both Hamiltonians. The HI control releases all contractions.
- Chapter 59 uses water and ammonia from [the gas archive](thermochemistry/gas.json) and [acetone](validation/acetone.json). Recreate the latter with `PYTHONPATH=src python tools/acetone_modes.py /tmp/acetone-replay.json` from the root. The [starting conformer](thermochemistry/structures.json) is the first neutral acetone entry in Å. The output holds bohr, u, hartree, hartree/bohr and cm⁻¹. The optimizer flagged precision loss. The final gradient norm was 5.23 × 10⁻⁷ hartree/bohr and the 24 projected modes were positive, meeting the same acceptance criteria as the earlier gas calculations.
