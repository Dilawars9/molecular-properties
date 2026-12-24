# Two electronic surfaces

[Chapter 47](../../chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) evaluates both potentials at both structures. [Chapter 48](../../chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) uses the formaldehyde mode columns from these same structures. Rounded arrays are embedded in the notebooks for offline use.

| Molecule | Starting point | Ground | Excited | Model |
|:---|:---|:---|:---|:---|
| Formaldehyde | [Planar structure](form.xyz) | [Ground surface](form0.json) | [Puckered well](form1.json) | RHF and lowest singlet CIS, 6-31G* |
| Coumarin | [Planar structure](coumarin.xyz) | [Ground surface](coumarin0.json) | [Excited structure](coumarin1.json) | RHF and lowest singlet CIS, STO-3G |

## Units and conventions

XYZ files use Å. JSON `R` arrays are atom-by-Cartesian in bohr in `symbols` order. `energy` includes nuclear repulsion in hartree. `g` is the flattened total energy gradient in hartree per bohr. The raw formaldehyde `K` stores one row per displaced Cartesian coordinate and one column per gradient component in hartree per bohr squared. Chapter 48 uses the letter K separately for its vibrational displacement.

Symmetrize the raw Hessian after measuring its antisymmetric part. The largest absolute discrepancies between transposed elements were 2.61 × 10⁻⁷ and 1.93 × 10⁻⁶ in ground and excited order. Central differences use a 0.001 bohr step. `freq` lists signed projected harmonic wavenumbers in inverse centimetres. `L` gives Cartesian columns in inverse square root u with masses 12, 15.99491461957 and 1.00782503223 u for carbon, oxygen and hydrogen. The mode sign is arbitrary. There are six positive vibrations on each formaldehyde surface.

## Preparation and limits

The electronic gradient comes from PySCF 2.15.0. The singlet vector is the lowest eigenvector of the full restricted TDA matrix divided by √2 for PySCF’s single-spin convention. Electronic response iterations sometimes stopped on a Krylov subspace criterion with residuals up to about 3.1 × 10⁻⁸ despite a requested 10⁻¹⁰. The geometry and Hessian checks address numerical reproducibility. Additional step, basis and electronic method studies are required for spectroscopic accuracy.

- Start the excited formaldehyde relaxation by moving both hydrogens +0.6 bohr along y from the ground structure. This chooses one of two equivalent local wells.
- Parent coumarin started from `O=c1ccc2ccccc2o1` using RDKit 2026.09.3, ETKDGv3 seed 338 and MMFF94 followed by planar projection. The [excited starting geometry](seed.json) is in bohr. An initial iterative calculation selected a higher state. At that geometry full diagonalization exposed another state about 0.53 eV lower. Only the coordinates of that first trial are used to initialize the dense calculation. A small gradient on a selected root cannot certify its energy rank.
- The dense coumarin calculation switched from BFGS to gradient extrapolation when the gradient norm fell below 2.8 × 10⁻⁵ hartree per bohr. At this point changes in energy were too small for a reliable line search. The code fits a linear combination of the last 20 gradients with coefficients summing to one, applies it to the coordinates and evaluates a new energy and gradient. The stored excited geometry has gradient norm 8.15 × 10⁻⁶ hartree per bohr.
- Coumarin remains planar to numerical precision. No vibrational stability or zero-point energy is claimed for coumarin. The small basis permits all-root diagonalization in the notebooks.

## Regenerate

Run from the project root in the reference environment. Use separate output directories and allow several minutes for the repeated gradients. For the CO bond search, symmetry-related transverse transition moments may rotate within the degenerate pair. The script uses the pair mean and checks the degeneracy.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python tools/co_surfaces.py
python tools/excited_surfaces.py form /tmp/rebuild-form
python tools/excited_surfaces.py coumarin /tmp/rebuild-coumarin
```

[CO curvature code](../../tools/co_surfaces.py) · [Surface code](../../tools/excited_surfaces.py) · [Independent overlap code](../../tools/vibronic_reference.py)

For an independent harmonic integral check use a separate Python 3.12 environment with `mccoygroup-psience==1.6.3` and `mccoygroup-mcutils==1.8.2` plus NumPy and SciPy. Run `PYTHONPATH=src python tools/vibronic_reference.py` from the root. The script computes probabilities for all [28 occupation vectors](psience.json) with total excitation at most two. Psience and the recurrence use the same frequencies, orthogonalized mixing and displacement. This tests integration at fixed inputs. The default notebooks and test suite require no Psience installation.
