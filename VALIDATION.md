# Reproducing and maintaining the chapters

[Home](README.md) · [Numerical checkpoints](benchmarks/README.md) · [Validation workflow](.github/workflows/validation.yml)

## Reproduce the notebooks

Use the Python 3.12 setup in the README. [Constraints](environments/reference.txt) pin key packages including PySCF 2.15.0. They are not a full transitive environment lock. Colab uses its provided scientific stack and the setup cell checks the PySCF version. Restart the runtime if replacing an already imported package.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest discover -s tests -v
python tools/chapters.py --check
python tools/validate_links.py
python tools/replay.py
```

- The unit suite exercises numerical kernels including complex orbitals, charged translations and a molecular CO₂ regression. It also compares syntax trees of the reusable definitions with the copies embedded in the notebooks.
- The export check rebuilds Markdown and figure bytes in memory from saved outputs. The link check resolves local paths and the repository targets behind Colab links. It does not sign into Google.
- Replay starts a fresh Jupyter kernel per notebook with cleared outputs. It runs the scientific assertions and requires a live widget representation. It calls the figure function at a second setting and checks for a changed PNG. It leaves tracked files untouched. Browser layout and the hosted Colab environment need separate inspection. Chapters 13 and 15–29 repeat many small SCF calculations. Let the numerical cells finish before using their controls.
- Floating-point differences are tested using explicit tolerances in the cells. Replay does not require pixel identity across platforms.

## Edit a chapter

The notebook is the source. Edit it and update matching shared functions under [src/molprops](src/molprops/core.py). Use one cell tagged `interactive` for the live control and call the plotting function once in a separate cell for the static figure. Keep the numerical assertions outside widget callbacks. For a new notebook, register an alternate callback in [replay.py](tools/replay.py) and add a caption and destination in [chapters.py](tools/chapters.py).

```bash
python tools/chapters.py --run --only 07
python tools/chapters.py --check
```

The first command overwrites the selected notebook, Markdown and figure. It removes transient widget outputs. The renderer protects TeX from Markdown escaping while leaving the notebook equations in standard dollar delimiters.

## Test equation rendering

With Node.js and npm installed, use a temporary dependency directory. The final command is an optional network check after the current commit is public. It compares GitHub's actual math inputs with the source expressions at that commit.

```bash
tmpdir=$(mktemp -d)
npm install --ignore-scripts --no-save --prefix "$tmpdir" mathjax-full@3.2.2
python tools/check_math.py > "$tmpdir/math.json"
NODE_PATH="$tmpdir/node_modules" node tools/mathjax.cjs < "$tmpdir/math.json"
python tools/check_published_math.py README.md THEORY.md chapters/*/[0-9][0-9]-*.md
```

## SCF extrapolation on different LAPACK builds

During a small-field scan, SciPy's default symmetric eigensolver can signal an internal LAPACK error while PySCF diagonalizes the small DIIS history matrix. Chapters 13–36 use a local subclass of PySCF's SCF DIIS accelerator. It runs PySCF's usual implementation first. Only an internal linear algebra error in that extrapolation selects the alternate `evd` driver for the history matrix. The fallback retains PySCF's linear-dependence cutoff, SCF settings and electronic model. Unrelated failures propagate. The regression test exercises the fallback for regular and linearly dependent histories.

The helper uses the history layout of the pinned PySCF version. Review [PySCF's DIIS implementation](https://github.com/pyscf/pyscf/blob/v2.15.0/pyscf/lib/diis.py) before changing versions.

## Optional comparison with PySCF Properties

The six magnetic notebooks run without the external properties extension. To regenerate the comparison values for Chapters 26, 27 and 29, use the reference environment and a separate temporary checkout of the extension. Run these commands from the repository root.

```bash
tempdir=$(mktemp -d)
git clone https://github.com/pyscf/properties.git "$tempdir/properties"
git -C "$tempdir/properties" checkout --detach 4eee5a430fb47eca5962f36fdcaf75c2b87e7ede
PYSCF_EXT_PATH="$tempdir/properties" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python tools/magnetic_references.py
```

The script runs the extension's iterative solvers on the matched structures. The extension labels several modules under testing. The reference calculations share the integral backend with the chapters. Separate tests include a complex finite-field curvature, a local inverse-distance trace, isotope scaling and the zero-coupling limit. Automated replay uses the saved reference values and does not fetch the extension.

The dense response matrices and four-index derivative integrals are designed for the listed molecules. Storage for a three-component AO derivative alone is about 24 times the fourth power of the AO count in bytes. Increasing basis size on TMS or benzene can exceed notebook memory. Keep the original sizes for the first run.

## Optical calculations

Run `python -m unittest discover -s tests -p 'test_optics.py' -v` for the short checks. These include the exact static response of an occupied two-level system, a molecular comparison of driven and spectral solves with the first step of the harmonic recursion, and Gaussian area and phase tests. The notebooks add full molecular comparisons and alternate widget settings through `tools/replay.py`.

Chapter 36 checks the lowest epoxide roots with a dense generalized eigenproblem built from PySCF's response blocks. Its transition-operator checks use the chapter's own excitation vectors with PySCF's restricted normalization. This comparison isolates operator signs and factors of two. It does not provide a second electronic structure model. No external excitation files, geometry packages or online spectral data are needed during replay.
