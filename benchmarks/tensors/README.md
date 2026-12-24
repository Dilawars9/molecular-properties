# Signed dipoles and polarizability columns

[Chapter 14](../../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [Conventions](../../CONVENTIONS.md) · [Driver](../../tools/tensor_panel.py) · [Residuals](residuals.json)

## What does the test distinguish?

A correct dipole norm can hide a reversed bond axis. A correct trace can hide a transposed frame. Compare **three signed dipole components and three components of the static response to a z field** in exactly the same axes. The off-diagonal xz component for rotated water is about −0.804 au. Comparing only the diagonal would miss its sign.

The [12 inputs](inputs.json) and [predictions](pyscf.json) were frozen in [2915afa](https://github.com/Dilawars9/molecular-properties/commit/2915afa0ea05210aed856576bd60268ea972c980) before generating the [reference](psi4.json). Development uses H₂O, CO, formaldehyde and ammonia. Rotate the first two by +31° about y. Add the Chapter 12 water dimer, OH doublet and the Chapter 35 methyloxirane geometry with its mirror through the yz plane. Reserve LiH and H₂S for the final comparison. LiH uses a 1.60 Å bond rotated −39° from +z about y. In H₂S the two H positions relative to sulfur are (±0.96, 0, 0.93) Å. These are fixed inputs. Both reserves are now public and the same project produced both runs. Use new families for a blind predictive test.

## Numerical contract

- Keep the supplied bohr coordinates, zero origin, charge and spin. Use conventional all-electron HF, spherical cc-pVDZ and one thread. Use RHF except for OH, which uses UHF with a recorded spin expectation of about 0.7546. This does not establish electronic stability for every solution.
- PySCF 2.15.0 uses energy and gradient tolerances of 10⁻¹² and 10⁻⁸ and up to 150 cycles. Use the relaxed static response in [rhf_response](../../src/molprops/response.py) for closed shells. For OH both programs differentiate dipoles, so the implementation comparison shares a stencil.
- Psi4 1.11 uses C1, fixed axes, PK integrals, a SAD guess and energy and density thresholds of 10⁻¹² and 10⁻¹⁰. Set the perturbation parameter to the negative of the physical field. In physical order use 0, +h, −h, +h/2, −h/2 with h = 0.001 au. Save energies and dipoles. If D(h) is the centered dipole slope, use (4D(h/2) − D(h))/3. Check μz and αzz again from total energy differences.
- The signed residual is PySCF minus Psi4. Test each component against an absolute threshold to handle near-zero values. Records require successful completion, matched input digests and all cases. The memory estimate is eight bytes per element of **one dense response matrix**, excluding integrals and workspace. Seconds are single runs, including both basis variants for the Psi4 LiH case. Compare convergence and accuracy before timing.

| Quantity | Maximum absolute difference (au) | Limit (au) | Largest case |
|:---|---:|---:|:---|
| μx, μy, μz | 3.994 × 10⁻⁹ or less | 2 × 10⁻⁶ | CO |
| αxz, αyz, αzz | 1.309 × 10⁻⁶ or less | 3 × 10⁻⁵ | OH |

## Why LiH initially failed

| Calculation | Lithium d exponent | μz (au) | αzz (au) |
|:---|---:|---:|---:|
| PySCF cc-pVDZ | 0.1239 | −1.81808968 | 20.18930491 |
| Psi4 cc-pVDZ | 0.1144 | −1.82165505 | 20.35469092 |
| Psi4 cc-pVDZ-canonical | 0.1239 | −1.81808969 | 20.18930365 |

Both bases have 19 functions on this molecule. Selecting the matching exponent resolves the discrepancy at the frozen thresholds. Inspect `records.LiH.name_only` in the reference for the original five energies and dipoles. The [reverse regression](../../tests/test_research.py) replaces just the PySCF Li d exponent with 0.1144 and recovers the original Psi4 values. This illustrates a basis definition error that checking the method name or function count alone misses.

## Replay

```bash
python tools/tensor_panel.py check
python -m unittest discover -s tests -p test_research.py
```

For a new calculation use the [reference environment](../../environments/README.md) and a separate Psi4 1.11 environment with NumPy. Substitute its actual interpreter below. Running in a temporary directory keeps Psi4 timer files outside the repository.

```bash
driver="$PWD/tools/tensor_panel.py"
work=$(mktemp -d)
PYTHONPATH=src python "$driver" pyscf --out "$work/py.json"
(cd "$work" && /path/to/psi4-env/bin/python "$driver" psi4 --out "$work/ref.json")
python "$driver" check --prediction "$work/py.json" --reference "$work/ref.json"
```

The script refuses to overwrite result files. Inspect the failures field on an incomplete run. Pin the basis data and program versions when comparing a new run to this archive.
