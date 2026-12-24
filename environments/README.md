# CPU environments

[Installation](../README.md#run-locally) · [Checks](../VALIDATION.md) · [Workflow](../.github/workflows/validation.yml)

Use Python 3.12 in a fresh environment for each column. Both constrain PySCF 2.15.0 and Basis Set Exchange 0.12. The files constrain key packages. Retain a complete installation snapshot with each study.

| Use | Constraints | Numerical libraries | When |
|:---|:---|:---|:---|
| Baseline | [reference.txt](reference.txt) | NumPy 2.5.5, SciPy 1.18.1 | Pushes, pull requests and scheduled runs |
| Compatibility | [compatibility.txt](compatibility.txt) | NumPy 2.2.6, SciPy 1.15.3 | Mondays at 05:23 UTC and manual workflow dispatch |

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c environments/compatibility.txt
python -m pip check
python -m pip freeze > /tmp/molecular-properties-versions.txt
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s tests
python tools/replay.py
```

On a macOS run the older stack emitted floating-point warnings in matrix products while passing the numerical tests. Keep warnings visible, inspect any nonfinite output and repeat with the reference stack before interpreting a result.

**Colab.** Start a fresh CPU runtime, run the setup cell first and then run all cells. Keep the runtime's own Jupyter packages. Check one figure interaction and an asserted value against the [checkpoints](../benchmarks/README.md). Record the date, Python and library versions. A launch-page check alone establishes no runtime result.

**Optional calculations.** Regenerating Psi4 references, external magnetic response calculations, full vibrational surfaces and Critic2 integration use separate programs. Refer to the [validation guide](../VALIDATION.md) before rebuilding these archives. Ordinary notebook execution uses the included records.
