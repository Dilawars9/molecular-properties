# Searching and interpreting the records

[Browse all 60 chapters](../INDEX.md) · [Conventions](../CONVENTIONS.md) · [Source reading](../REFERENCES.md) · [Validation](../VALIDATION.md)

## Search from the repository root

```bash
python tools/catalog.py --molecule water --method PBE0
python tools/catalog.py --molecule O2 --multiplicity 3
python tools/catalog.py --charge -1 --multiplicity 2
python tools/catalog.py polarizability --level Response
python tools/catalog.py "cm⁻¹"
```

The first three searches select Chapters 15, 02 and 53. Molecule filters distinguish CO from CO₂. An unqualified query searches the title, quantity, units, systems, named functions and other tags. Use the method names in the [method table](../INDEX.md#methods). No scientific packages are required.

[chapters.csv](chapters.csv) has one row per lesson. Semicolons separate the state groups in molecule order. Each group lists charge/multiplicity pairs separated by spaces. These are the main species and electronic reference states. A chapter may discuss an experimental reference, model or additional fragment. A method tag applies to the lesson and need not apply to every system. Use the notebook for the actual combination of basis, geometry and operator.

## What counts as evidence?

The [coverage table](../INDEX.md#checks-and-theory) highlights one check in each lesson. The categories describe the scope of that check.

| Code | Evidence | What could still go wrong? |
|:---|:---|:---|
| A | Algebraic invariant, limiting case or alternate contraction | An incorrect common prefactor can survive a symmetry test. |
| D | Numerical derivative or independent perturbation of inputs | Both calculations may follow the same wrong electronic root. |
| L | Library or extension using the same electronic backend | The integrals and SCF reference can be shared. |
| I | Separate implementation of a stated step | Critic2 checks topology given a density, Psience checks overlaps given modes, ASE checks a thermochemical expression. The upstream electronic model remains shared. |
| E | Measured quantities or published evaluations | Fit range, phase, isotope and calibration matter. Agreement cannot isolate implementation errors. |

Count the Psi4 data used by 58 and 60 as one reference panel. A rotated geometry, a second basis and a repeated temperature do not increase the count of independent chemical families.

## Three kinds of records

1. [Computed examples](evidence.json) retain a raw printed cell and a named value for each of the ten sections. Cell indices start at zero. The SHA-256 of the joined code cells tracks the complete executable input, including geometry construction. This hash also changes on edits unrelated to geometry. A null denotes an inapplicable or unreported field. Printed digits alone carry no statistical uncertainty.
2. [Evaluated gas data](gas.json) give Chapter 59 source keys, intervals and units. For water and ammonia set t = T/1000 with T in kelvin and evaluate A + Bt + Ct² + Dt³ + E/t². Use the supplied acetone rows directly. The data share evaluations across temperatures. The [computed acetone input](../molecules/validation/acetone.json) has a different role.
3. [Fixed teaching geometries](../benchmarks/tensors/inputs.json) define the signed comparison. Each [residual record](../benchmarks/tensors/residuals.json) includes a separate geometry digest, computed from compact JSON of the ordered element and bohr-coordinate pairs. The [protocol](../benchmarks/tensors/README.md) gives reference settings and exceptions.

Run `python tools/evidence.py` to check the saved records. Regenerate them only after reviewing the changed inputs and numerical output.
