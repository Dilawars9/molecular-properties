# Independent RHF reference panel

[Chapter 58](../../chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [Chapter 60](../../chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) · [Validation](../../VALIDATION.md)

[inputs.json](inputs.json) specifies nuclear charges implicitly by element, Cartesian coordinates in bohr, molecular charge and group. Use singlets, no reorientation or center-of-mass shift, spherical cc-pVDZ and aug-cc-pVDZ, all electrons and conventional RHF integrals. The geometries are fixed teaching inputs. No geometry optimization is part of this comparison.

| Group | Systems | Use |
|:---|:---|:---|
| Development | H₂O, CO₂, H₂CO | Check signs, symmetry and numerical settings |
| Holdout | HF, NH₃, HCN, N₂ | Score both bases and both properties per identity |
| Basis check | CO, F⁻ | Additional checks in Chapter 58, excluded from Chapter 60 |

The public split permits repeatable testing. All targets are visible. For a blind prediction exercise, reserve additional species and withhold their references.

## Regenerate in an independent environment

From the repository root with Psi4 1.11 and NumPy available, run the [driver](../../tools/panel_psi4.py) in a separate environment. Psi4 is optional for the notebooks. It can create a timer file in the working directory. The following uses a temporary directory.

```bash
driver="$PWD/tools/panel_psi4.py"
work=$(mktemp -d)
(cd "$work" && python "$driver" replay.json)
echo "$work"
```

[psi4.json](psi4.json) contains 18 records. The driver uses one thread, a 1 GiB memory setting, the PK algorithm and no density fitting. Each record contains elapsed wall seconds for five SCF runs on the generating host, total energies in hartree and axial dipoles in atomic units. Timing is contextual. Recompute physical quantities within tolerance and retain the new timing separately.

Field parameters appear in order zero, positive full step, negative full step, positive half step and negative half step. Psi4's positive perturbation parameter here corresponds to a negative physical field. Swap each nonzero pair before applying `molprops.axial_stencil`. Compare with the recorded zero-field dipole and the extrapolated derivative of the dipole. [Regression tests](../../tests/test_validation.py) make these checks on every record without importing Psi4.

## Score and diagnose

Chapter 60 uses absolute tolerances of 0.000002 au for the signed axial dipole and 0.00002 au for the longitudinal polarizability. It recomputes both with analytic RHF response and energy differences. Timings, iteration counts, approximate matrix storage and the worst residual appear in the executed notebook. Missing cases prevent scoring. To investigate discrepancies preserve the coordinate frame, check the physical field sign and nuclear term, then inspect both step sizes before changing a tolerance.
