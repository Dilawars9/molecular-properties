# Release report · Correctness and research tools

[Validation](VALIDATION.md) · [Comparison inputs](benchmarks/tensors/README.md) · [Search](INDEX.md) · [Citation](CITATION.cff)

This revision keeps the 60 chapter names, learning order, notebooks and figure paths from [the previous baseline](https://github.com/Dilawars9/molecular-properties/tree/ca875bcb00f538fd8e979e52a6635db6d7192447). The default molecular examples retain their numerical checks. The following cases deliberately change behavior.

| Chapters | Previous risk | New result |
|:---|:---|:---|
| 02, 51 | Nonfinite orbital coefficients or energy levels entered a calculation | Reject invalid arrays before contraction or thermal weighting. |
| 15 | An unsupported functional could reach an incomplete response calculation | Check the functional before SCF. Keep the derivation to the supported local, semilocal and global hybrid cases. |
| 20, 48 | Matching mode sets of unequal size could silently discard row indices | Require equal counts, finite nonzero real modes and positive masses. |
| 24 | At zero detuning and coupling two arbitrary eigenvectors could carry apparent branch intensities | Show one line carrying the summed strength. |
| 34 | A slightly unpaired grid could fold the permanent dipole into a fourth derivative | Reject missing zero, duplicates or broken field pairs. Compare a symmetric water fit with the static third-order response. |
| 43–47 | Multiplying real CIS amplitudes by i could turn both population traces negative | Reject complex inputs to the real CIS algorithms. Check that sign inversion preserves both populations. |

The [regression tests](tests/test_audit.py) exercise these numerical limits alongside the assertions inside the chapters. Removed unused SCF helper definitions in 48, 50, 51, 53, 54 and 59. The 113 public functions now have [subject modules](src/molprops/README.md). Old import paths remain supported.

## Validation boundary

Local CPU replay covered all 60 chapters with alternate controls. The [independent comparison](benchmarks/tensors/README.md) covers 72 signed components after matching basis definitions. Its original LiH failure is archived. The [evidence table](INDEX.md#checks-and-theory) distinguishes implementation tests from empirical comparisons. Refer to [workflow runs](https://github.com/Dilawars9/molecular-properties/actions/workflows/validation.yml) for status by revision. Colab execution depends on the hosted runtime.
