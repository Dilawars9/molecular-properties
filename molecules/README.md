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
