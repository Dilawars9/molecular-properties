# Thermochemistry and environment data

[Read 49–54](../../chapters/09-thermochemistry-and-environment) · [Numerical checkpoints](../../benchmarks/README.md) · [Validation](../../VALIDATION.md)

The notebooks contain the required inputs directly. This directory keeps higher-precision source records and details needed to regenerate them. The numerical data are calculations made for these chapters. Literature measurements appear with citations in the lessons.

## Files and conventions

| File | Contents | Units and assumptions |
|:---|:---|:---|
| [gas.json](gas.json) | N₂, H₂O, NH₃ and the hydrogen-bonded water–ammonia complex | `atoms` in bohr, `masses` in u, `energy` in hartree, `gradient` in hartree per bohr and `freq` in inverse centimetres. |
| [butane.json](butane.json) and [ethanol.json](ethanol.json) | 72 relaxed MMFF94 points per turn for each molecule | Zero-based dihedral indices. Each row contains target and achieved angle in degrees, unrestrained energy in kcal/mol and explicit-atom coordinates in Å. The target −180° also represents +180°. |
| [structures.json](structures.json) | Neutral hydration structures, three redox couples and five acid families | Each state lists atoms in Å, total charge and twice the spin. `ox` and `red` are defined in the reduction direction. The digit in each acid state counts protons removed. |
| [electronic.json](electronic.json) | 12 redox and 11 acidity state calculations | `gas` and `solution` are total energies in hartree at fixed nuclei. `polarization` is already included in `solution`. `s2` gives vacuum and solution spin-square expectations. `nao` counts spatial atomic orbital functions. |

### From stationary points to populations

[Gas structures](../../tools/gas_structures.py) use BFGS with analytic RHF/cc-pVDZ gradients followed by Cartesian Hessians. All gradient norms were below 3 × 10⁻⁷ hartree per bohr. The complex optimizer reported precision loss. The lowest projected wavenumber is positive at 18.85 inverse centimetres. Its entropy is sensitive to the low-frequency model. Neither counterpoise nor frequency scaling is applied.

[Organic structures](../../tools/thermal_structures.py) use RDKit 2026.09.3, ETKDGv3 seed 5401 and MMFF94 relaxation. Each torsion point starts from the same embedded minimum, with a dihedral set to its target before restrained minimization. The final angles are within 0.01° of the targets. The two-fragment reduced inertia is evaluated at the trans geometry. Chapter 52 takes rows 0, 24 and 48 of ethanol. The ethanol population example combines gas force-field energies with RHF solvent shifts.

### Electronic calculations

[Solution energy generator](../../tools/solution_energies.py) uses PySCF 2.15.0 with density-fitted PBE, def2-universal-jfit auxiliary basis, level-1 DFT grids, spin-restricted singlets and unrestricted doublets. C-PCM uses modified Bondi radii scaled by 1.2 and Lebedev order 17. The fixed relative dielectric constants are 35.94 for acetonitrile and 78.36 for water. The base orbital basis is 6-31G*. The plus variant replaces it with 6-31+G* on C, N and O only. Chapter 52 uses a separate RHF procedure in the notebook to vary the cavity and grid.

- BQ and MeBQ use the same neutral structure in both charge states. Fc is an idealized eclipsed sandwich with planes at ±1.65 Å and C and H ring radii of 1.21 and 2.29 Å. Ferrocenium uses the same coordinates. Spin expectation checks do not establish the global ground state.
- Acetic acid, phenol, 4-chlorophenol, 4-nitrophenol and hydroquinone use neutral MMFF94 coordinates. Remove successive hydroxyl protons without relaxing the residual structure. For hydroquinone a symmetry-related monoanion is represented by a multiplicity of two. These calculations omit structural and vibrational reorganization. They illustrate the signed cycles and their errors.

## Regeneration

Run from the repository root in the reference scientific environment. ASE and RDKit are optional and needed only for the indicated independent checks and input generation. The redox batch includes large unrestricted open-shell calculations. A full rebuild can take many minutes. Use a fresh output directory because the electronic script resumes by skipping existing state files.

```bash
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python tools/gas_structures.py "$work"
python tools/solution_energies.py "$work/points" BQ MeBQ Fc acetate phenol chloro nitro hydroquinone
python -m pip install ase==3.30.0 rdkit==2026.9.3
python tools/thermal_structures.py "$work"
python tools/ase_reference.py
```

The electronic script reads the **archived** structures. It writes one JSON per state, keyed by filename stem in the combined archive. The [ASE comparison](../../tools/ase_reference.py) likewise uses the archived gas data. Compare relative energies, internal coordinates and frequencies with tolerances across platforms. Axis rotations can affect discretized grids. Run `python -m unittest discover -s tests -p test_thermochemistry.py` to check the embedded arrays against the archive.
