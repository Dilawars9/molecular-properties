# Numerical checkpoints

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
