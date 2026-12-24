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

## Response and analytic derivatives

| Chapters | Literature | Compare with the implementation |
|---|---|---|
| 13 | [Fornberg, 1988](https://doi.org/10.1090/S0025-5718-1988-0935077-0) | How does the recursive algorithm avoid a large Vandermonde solve? Inspect [SCF convergence](https://pyscf.org/_modules/pyscf/scf/hf.html) before shrinking a perturbation. |
| 14 and 18 | [Pople, Krishnan, Schlegel and Binkley, 1979](https://doi.org/10.1002/qua.560160825) | Locate the [A and B blocks](https://pyscf.org/_modules/pyscf/tdscf/rhf.html#get_ab), [CPHF solver](https://pyscf.org/_modules/pyscf/scf/cphf.html) and [nuclear Hessian assembly](https://pyscf.org/_modules/pyscf/hessian/rhf.html). Which perturbation has an overlap derivative? |
| 15 | [Perdew, Burke and Ernzerhof, 1996](https://doi.org/10.1103/PhysRevLett.77.3865) | Follow [density variables](https://pyscf.org/contributor/dft_developer.html), [kernel integration](https://pyscf.org/_modules/pyscf/dft/numint.html) and [induced potentials](https://pyscf.org/_modules/pyscf/scf/_response_functions.html). Which derivative contains the transverse gradient term? |
| 16 | [Handy and Schaefer, 1984](https://doi.org/10.1063/1.447489) and [Helgaker et al., 2012](https://doi.org/10.1021/cr2002239) | Identify the orbital stationarity constraint in the teaching example. Which additional variables would a correlated target require? |
| 17 | [Pulay, 1969](https://doi.org/10.1080/00268976900100941) and [Becke, 1988](https://doi.org/10.1063/1.454033) | Compare [RHF](https://pyscf.org/_modules/pyscf/grad/rhf.html) with [RKS](https://pyscf.org/_modules/pyscf/grad/rks.html). Separate the moving AO, grid center and weight derivatives. |

## Vibrations and spectra

Start with E. B. Wilson, J. C. Decius and P. C. Cross, *Molecular Vibrations* (1955). Keep the mass convention beside the force constant definition as you compare sources.

| Chapter | Read | Reproduce or question |
|---|---|---|
| 19 | [PySCF harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) and [NIST water](https://cccbdb.nist.gov/exp2x.asp?casno=7732185&charge=0) | Which masses are passed to the reference routine? Compare the harmonic and fundamental columns separately. |
| 20 | [Kabsch, 1976](https://doi.org/10.1107/S0567739476001873) and [NIST isotope masses](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ascii=ascii&ele=) | Align coordinates in a common frame. Identify the remaining rotational freedom for a linear system. |
| 21 | [Andersen et al., 2026](https://doi.org/10.1021/acs.jpca.5c04510) and [PySCF occupied response](https://pyscf.org/_modules/pyscf/hessian/rhf.html) | Reproduce the SI conversion in Eq. 19. Compare the derivative organization in the DFT paper with the RHF treatment here. |
| 22 | [Pikulová and Neese, 2026](https://doi.org/10.1063/5.0314723) and [scattering geometries](https://www.s-a-s.org/assets/docs/0470027320_Raman_Spectroscopy_Theory.pdf) | Which numerical displacements could be avoided with analytic Raman derivatives? Which polarization geometry defines the ratio? |
| 23 | [Acetone assignments](https://cccbdb.nist.gov/exp2x.asp?casno=67641&charge=0) and [Voigt function](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.voigt_profile.html) | Match the carbonyl motion. Distinguish the Gaussian standard deviation from the Lorentzian half-width. |
| 24 | [HF data](https://cccbdb.nist.gov/exp2x.asp?casno=7664393&charge=0), [Mendolicchio, Bloino and Barone, 2021](https://doi.org/10.1021/acs.jctc.1c00240) and [Hoja and Boese, 2024](https://doi.org/10.1063/5.0238491) | Use the B2D3/JnTZ rows of Table 2 for the CO₂ symmetric stretch and zero-angular-momentum overtone. Compare the rigid water dimer scan with the scope of V30. |

## Magnetic response and spin spectroscopy

| Chapter | Literature | Calculation to examine |
|---|---|---|
| 25 | [Wolinski, Hinton and Pulay, 1990](https://doi.org/10.1021/ja00179a005) | Follow the field phase into the [GIAO Fock and overlap derivatives](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/nmr/rhf.py). |
| 26 | [Lehtola et al., 2021](https://doi.org/10.1021/acs.jctc.0c01190) | Compare the [PySCF extension](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/magnetizability/rhf.py) with a finite-field result using the same origin convention. |
| 27 | [Ramsey, 1950](https://doi.org/10.1103/PhysRev.78.699) and [ORCA NMR](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/nmr.html) | Separate the nuclear probe from the common field response. Compare anisotropy definitions before using a table. |
| 28 | [IUPAC recommendations](https://doi.org/10.1351/pac200173111795) and [Gottlieb et al., 1997](https://doi.org/10.1021/jo971176v) | Table 2 supplies six selected carbon assignments in CDCl₃, including both ethanol sites reserved for testing. |
| 29 | [Ramsey, 1953](https://doi.org/10.1103/PhysRev.91.303) and [Jackowski and Słowiński, 2023](https://doi.org/10.3390/molecules28031499) | Compare Table 3 with [PySCF spin couplings](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/ssc/rhf.py). Compare experimental signs independently of implementation checks. |
| 30 | [Benetis et al., 2015](https://doi.org/10.1021/acs.jpca.5b05648) and [Gorman et al., 2021](https://doi.org/10.3390/catal11111305) | Use the calculated vacuum methyl g values and section 3.2's trapped NO parameters for their respective examples. The [hyperfine implementation](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/hfc/uhf.py) gives the spin-density normalization. |

The [optional reproduction script](tools/magnetic_references.py) uses the [pinned PySCF Properties revision](https://github.com/pyscf/properties/tree/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede). It shares Libcint integrals with the teaching implementations. See [validation instructions](VALIDATION.md) for the scope of the comparison.

## Optical response, harmonic generation and chirality

| Chapter | Reading | What to check |
|:---|:---|:---|
| 31 | [PySCF RHF excitation code](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) and [VeloxChem polarizability](https://veloxchem.org/docs/polarizability/) | Trace occupied–virtual ordering in `get_ab`. Match the normalization of the paired amplitudes before comparing oscillator strengths. |
| 32 | [Peck and Fisher on argon](https://doi.org/10.1364/JOSA.54.001362), [Peck and Khanna on nitrogen](https://doi.org/10.1364/JOSA.56.001059) and [Polyanskiy's optical constants database](https://doi.org/10.1038/s41597-023-02898-2) | Which temperature does each dispersion formula assume? The fit uses vacuum wavelengths in micrometres. |
| 33 | [Jensen, van Duijnen and Snijders, Table I](https://doi.org/10.1063/1.1627760) and [nonlinear response theory](https://veloxchem.org/docs/nlo/) | Select the vacuum HF column. Compare the static component and its relative dispersion with the same axis orientation and Taylor convention. |
| 34 | [Shelton on homonuclear molecules](https://doi.org/10.1080/00268978700100051) | Track the frequency arguments and the vibrational contribution in Table 4 before comparing hydrogen isotopes. |
| 35 | [Parsons, Balduf and Caricato](https://doi.org/10.1002/chir.23575) and [Summa and colleagues](https://doi.org/10.1039/D3CP01814H) | What changes when the common origin moves? Distinguish the molecular position operator from an origin-independent description of currents. |
| 36 | [Optical activity theory](https://veloxchem.org/docs/opt-act/), [gas-phase amino acid spectra](https://doi.org/10.1038/s41467-022-28184-0) and [vibrational circular dichroism](https://pubmed.ncbi.nlm.nih.gov/41870167/) | Identify the sign convention for differential absorption, the conformer ensemble and the extra magnetic derivatives needed for vibrations. |

## Real-space analysis and bonding

| Chapter | Reading and source code | How to use the reference |
|:---|:---|:---|
| 37 | [Mulliken, 1955](https://doi.org/10.1063/1.1740588), [Löwdin, 1950](https://doi.org/10.1063/1.1747632) and [PySCF SCF properties](https://pyscf.org/_modules/pyscf/scf/hf.html) | Compare AO populations before summing over sites. Identify where symmetric orthogonalization differs from meta-Löwdin. |
| 38 | [Hirshfeld, 1977](https://doi.org/10.1007/BF00549096), [Bultinck et al., 2007](https://doi.org/10.1063/1.2715563) and [HORTON-Part](https://github.com/LISA-partitioning-method/horton-part) | Check the electron count of every ionic reference and match interpolation, tails and quadrature before comparing iterations. |
| 39 | [Bayly et al., 1993](https://doi.org/10.1021/j100142a004) and [the RESP implementation](https://github.com/cdsgroup/resp) | Identify which atoms are restrained, how the surface is sampled and whether the loss sums or averages squared errors. |
| 40 | [Mayer, 1983](https://doi.org/10.1016/0009-2614%2883%2980005-0), [Wiberg, 1968](https://doi.org/10.1016/0040-4020%2868%2988057-3) and [Psi4 implementation](https://github.com/psi4/psi4/blob/45f4a4c9b057223a8fdf38fa19b18ae0a74b4fe7/psi4/src/psi4/libmints/oeprop.cc#L2307-L2506) | Trace the spin factor and the two reversed AO indices. Identify the basis used for Wiberg indices. |
| 41 | [Becke and Edgecombe, 1990](https://doi.org/10.1063/1.458517), [PySCF grid evaluation](https://pyscf.org/_modules/pyscf/dft/numint.html) and [ChemTools ELF](https://github.com/theochem/chemtools/blob/47c9fe255848b8dbc6f589beb738421f76401885/chemtools/toolbox/interactions.py#L259-L331) | Follow the kinetic energy normalization from the orbital gradient to the uniform-gas ratio. Check the excluded points separately. |
| 42 | [Bader, 1991](https://doi.org/10.1021/cr00005a013), [Otero-de-la-Roza et al., 2014](https://doi.org/10.1016/j.cpc.2013.10.026), [Critic2 search](https://aoterodelaroza.github.io/critic2/manual/cpsearch/) and [integration](https://aoterodelaroza.github.io/critic2/manual/integrate/) | Match positions in ångström and field derivatives in atomic units. Track quadrature errors even after the topology has stabilized. |

## Electronic transitions and vibronic structure

| Chapters | Source | What to verify |
|:---|:---|:---|
| 43–46 | [PySCF response guide](https://pyscf.org/user/tddft.html) and [restricted implementation](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) | Track the spin factor through `get_ab`, `get_nto` and `oscillator_strength`. |
| 43, 46 | [Chrayteh et al., JCTC 17, 416 (2021)](https://doi.org/10.1021/acs.jctc.0c01111) | Compare formaldehyde permanent moments at fixed and relaxed geometries in Section 3.7. |
| 44 | [Head-Gordon et al., J. Phys. Chem. 99, 14261 (1995)](https://doi.org/10.1021/j100039a012) | Distinguish spatial cancellation from attachment and detachment defined by a density matrix. |
| 45 | [Martin, JCP 118, 4775 (2003)](https://doi.org/10.1063/1.1558471) | Why do hole and particle orbitals come in pairs? |
| 47 | [Širůček et al., JCTC 21, 4688 (2025)](https://doi.org/10.1021/acs.jctc.5c00159) and [Table 5](https://arxiv.org/pdf/2501.17114#page=7) | Read the initial state, final state and gauge before comparing an ESA line. |
| 47–48 | [PySCF excited gradients](https://pyscf.org/_modules/pyscf/grad/tdrhf.html) | Inspect the response and density contributions behind the supplied excited Hessian. |
| 48 | [Ruhoff, Chem. Phys. 186, 355 (1994)](https://doi.org/10.1016/0301-0104%2894%2900173-1) and [Psience FranckCondonModel](https://mccoygroup.github.io/Psience/Psience/Vibronic/FCFs/FranckCondonModel.html) | Compare harmonic recurrences and specify the direction of the coordinate transformation. |

## Thermochemistry and environment

| Chapter | Source | Use in the calculation |
|:---|:---|:---|
| 49–50 | [ASE](https://doi.org/10.1088/1361-648X/aa680e), [IdealGasThermo source](https://docs.ase-lib.org/_modules/ase/thermochemistry.html), [PySCF harmonic analysis and thermochemistry](https://pyscf.org/_modules/pyscf/hessian/thermo.html) | Verify symmetry numbers, molar units, pressure and inclusion of ZPE. |
| 51 | [Marston and Balint-Kurti (1989)](https://doi.org/10.1063/1.456888), [Grimme (2012)](https://doi.org/10.1002/chem.201200497) and [RDKit constraints](https://www.rdkit.org/docs/source/rdkit.ForceField.rdForceField.html) | Compare a periodic coordinate with an entropy interpolation. Remove the numerical restraint before using a force-field energy. |
| 52 | [FreeSolv paper](https://doi.org/10.1007/s10822-014-9747-x), [experimental records](https://github.com/MobleyLab/FreeSolv/blob/master/database.txt), [PySCF PCM source](https://pyscf.org/_modules/pyscf/solvent/pcm.html) and [Wittmann et al. (2025)](https://doi.org/10.1039/D5SC06406F) | Compare methanol and acetone on one convention. Distinguish a continuum energy from a transfer free energy over conformers. |
| 53 | [Huynh et al. (2016)](https://doi.org/10.1021/jacs.6b05797), [SI Tables S1 and S3, Figures S2 and S12](https://doi.org/10.1021/jacs.6b05797.s001), [Hymel et al. (2025)](https://doi.org/10.1021/acs.jpcb.4c08321) | Read the one-electron peaks of compounds 1 and 3 in acetonitrile. Check how electrolyte affects the ferrocene reference. |
| 54 | [Acetic acid](https://nvlpubs.nist.gov/nistpubs/jres/30/jresv30n5p347_A1b.pdf), [phenol and chlorophenols](https://doi.org/10.6028/jres.071A.028), [nitrophenols](https://doi.org/10.6028/jres.071A.044) and [Fraczkiewicz (2025)](https://doi.org/10.1039/D5CP00165J) | Separate aqueous reference values at 25 °C from two held-out observations and distinguish microscopic and apparent acidities. |

## Correlated properties and research validation · 55–60

- **55–56** · [Helgaker et al., molecular response and properties](https://pubmed.ncbi.nlm.nih.gov/22236047/) connects stationarity and response. Trace the actual [MP2 density](https://pyscf.org/_modules/pyscf/mp/mp2.html), [CCSD left equations](https://pyscf.org/_modules/pyscf/cc/ccsd_lambda.html) and [CCSD density](https://pyscf.org/_modules/pyscf/cc/ccsd_rdm.html).
- **57** · [Cheng and Gauss, spin-free X2C derivatives](https://doi.org/10.1063/1.3624397) and [Pollak and Weigend, X2C basis design](https://doi.org/10.1021/acs.jctc.7b00593). Compare [PySCF's implementation](https://pyscf.org/_modules/pyscf/x2c/sfx2c1e.html) to the projected position operator.
- **58** · Hait and Head-Gordon examine [permanent dipoles](https://doi.org/10.1021/acs.jctc.7b01252) and [static polarizabilities](https://doi.org/10.1039/C8CP03569E). Read the target definitions separately before comparing rankings.
- **59** · NIST Chemistry WebBook, SRD 69, gas sections for [water](https://webbook.nist.gov/cgi/cbook.cgi?Name=water&cTG=on&cTP=on), [ammonia](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7664417&Units=SI&Mask=1) and [acetone](https://webbook.nist.gov/cgi/cbook.cgi?ID=C67641&Units=SI&Mask=1). The first two use Chase’s 1998 Shomate coefficients and Cox, Wagman et al. for standard entropies. The acetone heat capacities use Chao’s 1986 recommendations.
- **59–60** · [Pernot and Savin, paired comparisons and ranking uncertainty](https://doi.org/10.1063/5.0006202). [Smith et al., Psi4](https://doi.org/10.1063/5.0006002) describes the software. The [archived numerical panel](benchmarks/panel) uses version 1.11.

## Trace a reference to a value

- For Chapter 53 use the [Huynh et al. supporting information](https://doi.org/10.1021/jacs.6b05797.s001), Table S3. Keep the peak midpoint and separation distinct. Table S1 identifies the reference. Figures S2 and S12 give the acetonitrile conditions, 0.1 M tetrabutylammonium hexafluorophosphate and 50 mV/s.
- For Chapter 59 the [three source records](data/gas.json) distinguish the two Chase Shomate fits from Chao's recommended acetone rows. Cite the source evaluation and temperature interval.
- For Chapter 15 compare the implemented kernel with [PySCF's response construction](https://pyscf.org/_modules/pyscf/scf/_response_functions.html) and track the additional exchange term for range separation.
- For numerical comparisons cite the [archived inputs and raw outputs](benchmarks/tensors/README.md), software versions and your commit. The [section records](data/evidence.json) locate the relevant output cell. Use [CITATION.cff](CITATION.cff) for the project and [BibTeX](REFERENCES.bib) for the source literature.
