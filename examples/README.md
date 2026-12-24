# Compute a response for your geometry

[Conventions](../CONVENTIONS.md) · [Response derivation](../chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [Source](response.py)

Use the [local environment](../README.md#run-locally) from the repository root.

```bash
PYTHONPATH=src python examples/response.py
PYTHONPATH=src python examples/response.py examples/water.xyz --angle 0 --field 0 0 0.001
PYTHONPATH=src python examples/response.py my.xyz --charge 0 --basis cc-pvdz --angle 45 --field 0.001 0 0
```

Supply a single XYZ frame in ångström with a count and comment line. Choose a small closed-shell singlet with a stable RHF solution. The example builds dense singlet response matrices. The storage for just one matrix in bytes scales as eight times the square of the occupied–virtual pair count.

For [water](water.xyz), the unrotated zz response is 5.08539 au. Rotate the nuclei 31° about y and solve again. The xz element becomes −0.80377 au. A lab field of 0.001 au along z therefore induces an x dipole of −0.000804 e bohr to first order. The script verifies the whole vector and matrix, then applies the field in linear response. It performs no finite-field relaxation. For a nonlinear check use [the field panel](../benchmarks/tensors/README.md).
