# Reproducing and maintaining the chapters

[Home](README.md) · [Numerical checkpoints](benchmarks/README.md) · [Validation workflow](.github/workflows/validation.yml)

## Reproduce the notebooks

Use the Python 3.12 setup in the README. [Constraints](environments/reference.txt) pin key packages including PySCF 2.15.0. They are not a full transitive environment lock. Chapter 57 also requires Basis Set Exchange 0.12 for x2c-svpall. The requirements and its Colab cell install this package. Colab uses its provided scientific stack and the setup cell checks the PySCF version. Restart the runtime if replacing an already imported package.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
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

The notebook is the source. Edit it and update matching shared functions under [src/molprops](src/molprops) and keep the [original API](src/molprops/core.py) available. Use one cell tagged `interactive` for the live control and call the plotting function once in a separate cell for the static figure. Keep the numerical assertions outside widget callbacks. For a new notebook, register an alternate callback in [replay.py](tools/replay.py) and add a caption and destination in [chapters.py](tools/chapters.py).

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
python tools/check_published_math.py README.md THEORY.md CONVENTIONS.md chapters/*/[0-9][0-9]-*.md
```

## SCF extrapolation on different LAPACK builds

During a small-field scan, SciPy's default symmetric eigensolver can signal an internal LAPACK error while PySCF diagonalizes the small DIIS history matrix. Chapters 13–47, 49, 52, 55–58 and 60 use a local subclass of PySCF's SCF DIIS accelerator. It runs PySCF's usual implementation first. Only an internal linear algebra error in that extrapolation selects the alternate `evd` driver for the history matrix. The fallback retains PySCF's linear-dependence cutoff, SCF settings and electronic model. Unrelated failures propagate. The regression test exercises the fallback for regular and linearly dependent histories.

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

## Real-space calculations

Run `python -m unittest discover -s tests -p 'test_real_space.py' -v` for analytic checks and a small molecular regression. These include a negative Mulliken population, a one-electron bond, charge feasibility, a restrained fit with a known optimum, the single-orbital localization limit, H₂ density derivatives and consistency of the embedded Critic2 tables. On macOS with Accelerate, setting `VECLIB_MAXIMUM_THREADS=1` before starting Jupyter can help when replaying several notebooks.

### Optional independent software checks

Each chapter contains the input geometries and the numerical targets for offline replay. Use separate environments for the following programs. Their dependency constraints can differ from the main environment.

| Chapter | Independent calculation | Scope of comparison |
|:---|:---|:---|
| 38 | HORTON-Part 1.2.0, SciPy 1.16.3 and PySCF 2.15.0 | Use the `horton_check` adapter with the fine molecular grid. Keep the atomic UHF density samples, ion order, interpolation and tail floor fixed. The subclass changes only the convergence metric to the maximum charge update because the default on-grid change calculation receives radial arrays. |
| 40 | Psi4 1.11 | Run `psi4_indices` with `geometry` and `length` in a Psi4 Python session. RHF, conventional PK integrals, spherical functions, C1 and fixed orientation match the PySCF examples. Both complete pair matrices at the starting geometry were compared for each molecule and both bases. Default notebook assertions cover the twelve central-pair values. |
| 41 | [ChemTools revision 47c9fe2](https://github.com/theochem/chemtools/tree/47c9fe255848b8dbc6f589beb738421f76401885) with qc-grid 0.0.9.post1, SciPy 1.16.3 and Matplotlib | Pass the three input fields to `ELF` as shown in the notebook. Match the zero convention for masked points before comparing all 41,211 points per zero-angle plane. Default assertions use four profile samples per molecule. |
| 42 | [Critic2 inputs and instructions](benchmarks/critic2) | The independent executable computes critical points from the WFN files and performs basin integration for H₂ and CO. The reference runner regenerates both CSVs. The notebook computes its own Hessians, selected roots and paths and integrates an H₂ half-space independently. |

For HORTON-Part or ChemTools, use the matching stack when preparing the molecular fields or transfer the arrays to the reference environment. The routines are optional. Automated validation uses the embedded comparison values without downloading third-party programs.

## Electronic transitions and vibronic structure

The six notebooks include their own functions, inputs and numerical checks. `tests/test_excited_states.py` checks occupied and virtual rotations, all 36 elements of a small cross-frame determinant overlap, the two formaldehyde Hessians, the embedded geometry and mode arrays, harmonic limits and reference probabilities.

| Chapters | Independent comparison | What it establishes |
|:---|:---|:---|
| 43 | Dense integral transformation against PySCF `get_ab`, four iterative TDA energies and strengths per molecule | The TDHF contraction uses supplied reconstructed amplitudes. The two paired equations and metric normalization test the eigenvectors separately. |
| 44 | Direct grid integration against AO matrix elements | A finite dipole in ethylene tests the sign and magnitude. A symmetry zero alone is insufficient. |
| 45 | PySCF `get_nto` with copies of the same single-spin amplitudes | Compare weights and principal angles of separated subspaces. A joint rotation within a degenerate block is invisible to the kernel. |
| 46 | Direct determinant replacements, two field scales and the RHF expectation value | Compare with correlated formaldehyde values only as a scale check. The basis and geometry differ. |
| 47 | Independent endpoint gaps against sums of relaxation energies, determinant overlaps between adjacent structures and numerical integration per eV and nm | The imported CC3 line is an external example. A correspondence between individual CIS and CC3 roots is not assumed. |
| 48 | Identical wells, equal-curvature Poisson limit, swapped vacuum overlap, explicit Psience probabilities | These test harmonic overlaps at specified coordinates. A transition moment model is required for intensities. |

[Regenerate the structures and reference data](molecules/excited). The distributed arrays keep gradient optimizations outside routine notebook replay. The full matrix solvers intentionally favor inspection over scaling. On larger systems the occupied–virtual response matrix alone requires storage quadratic in the product of occupied and virtual dimensions.

## Thermochemistry and environment

The [input archive and regeneration guide](molecules/thermochemistry) gives calculation settings, optional dependency versions and run commands. RDKit and ASE are needed only to reproduce the scan preparation and independent ASE values. Notebook execution uses PySCF and the normal reference environment.

| Chapters | What is computed during replay | What is supplied |
|:---|:---|:---|
| 49–50 | N₂ and water Hessians, statistical factors, species and reaction functions, finite differences and PySCF thermochemistry | Optimized structures, energies, modes and four ASE checkpoints with the same inputs. |
| 51 | Reduced inertias, periodic Hamiltonians, eigenvectors, partition sums and basin populations | Relaxed MMFF94 scans. Grid convergence tests the rotor solver at fixed input resolution. |
| 52 | Eleven solution calculations for methanol, acetone and three ethanol structures, explicit surface solves and population changes | Molecular geometries, approximate ethanol well energies and two FreeSolv records. |
| 53 | Neutral BQ and its semiquinone with diffuse functions, plus all reference cycles, spin diagnostics and basis differences | An archive of gas and solution results for three couples in two basis variants and the experimental peaks. |
| 54 | Both acetic acid states, reference cycles, explicit and grouped microstates and normalized population curves | Eleven electronic records and four aqueous reference values. The two substituted phenols are reserved for comparison. |

The single-point electronic records use the same nuclei within a redox pair. Acidity calculations delete only the specified protons. These are approximations to Gibbs energies. Measured residuals are reported openly and are never used as passing tolerances for the model. The tests instead check independent identities, numerical limits and agreement between embedded arrays and archived records. See [test_thermochemistry.py](tests/test_thermochemistry.py).

## Correlated properties and research validation

[Chapter files](chapters/10-correlated-properties-and-research-validation) · [Independent calculations](benchmarks/panel) · [Numerical and archive tests](tests/test_validation.py)

| Chapter | Recomputed in a clean notebook | External input or limit |
|:---|:---|:---|
| 55 | MP2 pairs, density, subspace rotations, orbital response and total field slopes | PySCF integrals and MP2 implementation for comparison |
| 56 | Signed substitutions, similarity transform, residual Jacobian, adjoint and orbital derivative | PySCF RHF, CCSD amplitudes, determinant integrals and Lambda comparison in STO-3G |
| 57 | Scalar decoupling, metric, translated operator, density contractions and decontracted HI | One-electron spin-free approximation with ordinary two-electron integrals |
| 58 | Fifteen basis cases, finite fields, coupled response, neutral atom controls and a two-method CO grid | Six Psi4 comparisons cover the first two response orders. No independent hyperpolarizability target. |
| 59 | Thermodynamic functions, temperature matching, three grouped fits and exact resampling check | Stored positive-mode Hessian results and evaluated NIST data. Quoted uncertainties are kept separate. |
| 60 | All 14 molecule–basis cases, two routes, 28 targets, timing and worst-case replay | Independent Psi4 field series and static moments. The educational holdout is public. |

To replay just this section, use `python tools/chapters.py --run --only 55 56 57 58 59 60`. This rewrites the executed notebooks and Markdown. Use `python tools/replay.py` for an in-memory check of all chapters with alternate figure controls. The independent Psi4 reference generation runs separately from continuous integration.

## Regression and research checks

[Release report](CHANGELOG.md) · [Coverage by chapter](INDEX.md#checks-and-theory) · [Reference provenance](data/README.md) · [CPU environments](environments/README.md)

```bash
export PYTHONPATH=src
python tools/catalog.py --check
python tools/evidence.py
python tools/tensor_panel.py check
python examples/response.py
python -m unittest discover -s tests -v
```

The [signed comparison](benchmarks/tensors/README.md) checks archived inputs and results. The unit suite also recalculates LiH with an alternate exponent, recomputes reference derivatives from raw field samples, checks rotation and reflection, and rejects missing cases, altered input digests and sign errors. A separate Psi4 installation is needed only to generate fresh reference records.

The workflow splits the full list into four disjoint groups after validating all chapter numbers. For example, `python tools/replay.py --shard 1 4` runs 01, 05 and every fourth chapter through 57. Omit the flag for all chapters. The scheduled compatibility job uses its own dependency constraints and runs every notebook. The [editing guide](CONTRIBUTING.md) describes changes to generated files.
