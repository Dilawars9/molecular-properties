# References and source reading

[Learning guide](LEARNING.md) · [BibTeX](REFERENCES.bib) · [Computational conventions](THEORY.md)

## From a wavefunction to a measurement

- **01–03** · [Helgaker, Jørgensen and Olsen, Molecular Electronic-Structure Theory](https://doi.org/10.1002/9781119019572) for overlap, configuration interaction and density operators. [Löwdin, 1950](https://doi.org/10.1063/1.1747632) provides the basis for symmetric orthogonalization. Why do the occupation numbers of an AO density require a metric?
- **03, 05–07** · [Helgaker et al., Chemical Reviews, 2012](https://doi.org/10.1021/cr2002239) connects expectation values, response and energy derivatives. Identify which orbital and amplitude derivatives are removed by stationarity.
- **04, 08** · [Buckingham, Advances in Chemical Physics, 1967](https://doi.org/10.1002/9780470143582.ch2) for permanent moments and long-range fields. Track the factor of two in a reported quadrupole.
- **05** · [Mitroy, Safronova and Clark, 2010](https://doi.org/10.1088/0953-4075/43/20/202001) for sum-over-states reasoning. Compare the finite-basis sums here with the role of continuum states.
- **06** · [Pulay, Molecular Physics, 1969](https://doi.org/10.1080/00268976900100941) for forces in an atom-centered basis. Mark every occurrence of a derivative of an AO.
- **05, 07** · The two studies by Hait and Head-Gordon cover [132 polarizabilities](https://doi.org/10.1039/C8CP03569E) and [200 dipole moments](https://doi.org/10.1021/acs.jctc.7b01252). These are correlated electronic references. Our small-basis teaching calculations do not reproduce the full datasets.

## Read the implementation

Consult the [PySCF methods paper](https://doi.org/10.1063/5.0006074) for the architecture. The online source below may track a newer version. Inspect the installed function with `inspect.getsource` for the exact calculation.

| Chapters | Follow this code | What to compare |
|---|---|---|
| 01, 02, 07 | [scf.hf](https://pyscf.org/_modules/pyscf/scf/hf.html) | Occupation weighting, signs and units in `make_rdm1` and `dip_moment` |
| 02, 07 | [numint](https://pyscf.org/_modules/pyscf/dft/numint.html) and [gen_grid](https://pyscf.org/_modules/pyscf/dft/gen_grid.html) | AO axes, weights, blocks and density evaluation |
| 03 | [AO transformations](https://pyscf.org/contributor/ao2mo_developer.html) and [direct_spin1](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html) | Packed integrals, CI vector layout and reordered RDMs |
| 04, 08 | [Molecule API](https://pyscf.org/pyscf_api_docs/pyscf.gto.html) and [quad_moment](https://pyscf.org/_modules/pyscf/scf/hf.html#quad_moment) | Two different origin contexts and the trace subtraction |
| 05 | [cphf](https://pyscf.org/_modules/pyscf/scf/cphf.html) | Where the induced potential enters a coupled solve |
| 06 | [grad.rhf](https://pyscf.org/_modules/pyscf/grad/rhf.html) | Bra-only derivatives, total core derivatives and energy weighting |

## Experimental context

The NIST Computational Chemistry Comparison and Benchmark Database provides [dipole magnitudes and measurement labels](https://cccbdb.nist.gov/diplistx.asp), a [quadrupole tutorial](https://cccbdb.nist.gov/quadrupolex.asp) and [experimental quadrupole data](https://cccbdb.nist.gov/quadlistx.asp). Record the species, electronic and vibrational state, origin and component before comparing. Benchmarks in this repository test computational reproducibility separately.

## Electrostatics and induction

| Chapter | Sources | Question for the reader |
|---|---|---|
| 09 | [Psi4 electrostatic probes](https://psicode.org/psi4manual/master/oeprop.html) and [PySCF point-charge derivatives](https://pyscf.org/pyscf_api_docs/pyscf.qmmm.html) | Which center is displaced, and does the reported vector represent a potential gradient or an electric field? |
| 10 | [Hirshfeld, 1977](https://doi.org/10.1007/BF00549096), [Stone, 2005](https://doi.org/10.1021/ct050190%2B) and [HORTON-PART](https://github.com/LISA-partitioning-method/horton-part) | How are sites defined and how much of the atomic density is retained? The chapter's geometric weights are an independent teaching model. |
| 11 | [Hait and Head-Gordon, 2018](https://doi.org/10.1039/C8CP03569E), [NIST polarizabilities](https://cccbdb.nist.gov/Pollistx.Asp) and [PySCF CPHF](https://pyscf.org/_modules/pyscf/scf/cphf.html) | Is the comparison at fixed nuclei and zero frequency? Is the quoted quantity a tensor component, average or volume? |
| 12 | [Thole, 1981](https://doi.org/10.1016/0301-0104%2881%2985176-2), [Tinker polarization theory](https://tinkerdoc.readthedocs.io/en/latest/text/forcefield/polarize.html) and [Boys and Bernardi, 1970](https://doi.org/10.1080/00268977000101561) | What does short-range damping change? Which energy is corrected by adding ghost basis functions? |
