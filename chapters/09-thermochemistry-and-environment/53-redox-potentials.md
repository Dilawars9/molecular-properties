# 53 · Redox potentials

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/53-redox-potentials.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/53-redox-potentials.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/53-redox-potentials.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [52 · Solvation and standard states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md)

How many volts does adding one methyl group shift a quinone reduction? Use 1,4-benzoquinone (BQ), 2-methyl-1,4-benzoquinone (MeBQ) and ferrocenium/ferrocene (Fc). Construct three one-electron couples and compare every pair. The experiment in this chapter is the **first** reduction in acetonitrile without an added proton donor.

## 1 · Eliminate the free electron

Write both half-reactions as reductions,

```math
\mathrm{Q}+e^-\rightleftharpoons\mathrm{Q}^{\bullet-},\qquad
\mathrm{Fc}^++e^-\rightleftharpoons\mathrm{Fc}.
```

Reverse the second and add. This leaves $`\mathrm{Q}+\mathrm{Fc}\to\mathrm{Q}^{\bullet-}+\mathrm{Fc}^+`$. At equal standard activities define $`D_X=G(X_{\rm red})-G(X_{\rm ox})`$. Whatever convention we adopt for the free electron occurs twice with opposite signs.

```math
\Delta G_{\rm cell}=D_Q-D_{\rm Fc},\qquad
E_Q-E_{\rm Fc}=-\frac{D_Q-D_{\rm Fc}}{F},\qquad F=N_A e .
```

Use J/mol and C/mol to get volts. A more favorable target reduction means a more positive potential. A negative result means electron transfer **from neutral ferrocene** is uphill under the stated standard conditions. Adding a second electron or two protons changes the chemical reaction.

## 2 · Assemble each half of the cycle

Let $`g_i`$ and $`s_i`$ denote the gas and continuum electronic energies of a species at the same geometry. Define $`d_i=s_i-g_i`$. Our limited free-energy model for one reduction is

```math
D_X\simeq (g_r-g_o)+(d_r-d_o)-RT\ln\frac{2S_r+1}{2S_o+1}.
```

Convert both electronic differences to molar units first. The last term assumes a single spin multiplet with degenerate projections. For Q, a singlet becomes a doublet. For Fc, a doublet becomes a singlet. Their spin terms reinforce in the cell. Each reduction preserves the number of solute molecules so the uniform pressure-to-concentration correction cancels. The spin term is an explicit approximation, especially for a transition-metal ion with nearby electronic levels.

**Calculation record.** Use PBE with density-fitted Coulomb integrals, level-1 numerical grids and C-PCM with dielectric 35.94, sphere scale 1.2 and Lebedev order 17. The base calculation uses 6-31G*. The plus variant adds diffuse functions on carbon and oxygen, including the ligand carbons of ferrocene. Fe and H keep their original basis. Both states of a pair use one fixed geometry. Thus nuclear reorganization, vibrational corrections, ion pairing and specific interactions are omitted. The solvent polarization is equilibrated independently at each charge.

Each record below gives vacuum and solution totals in hartree, charge, twice the spin and the two computed spin-square expectations. The [full archive](https://github.com/Dilawars9/molecular-properties/tree/main/molecules/thermochemistry) adds coordinates, electron counts, basis sizes and polarization terms.

**Run the experiment.** Use a fresh CPU session and Run all. The first cell installs the tested PySCF version on Colab if needed. Each notebook is self-contained. The static figure remains visible on GitHub. Run the control cell in a live kernel to explore it.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault("OMP_NUM_THREADS","1")
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    try:
        installed = version("pyscf")
    except PackageNotFoundError:
        installed = None
    if installed != "2.15.0":
        subprocess.check_call([sys.executable,"-m","pip","install","-q","pyscf==2.15.0"])
import numpy as np
import scipy
from scipy.linalg import eigh
from numpy.testing import assert_allclose
from pyscf import gto, scf, lib
if lib.num_threads() != 1:
    lib.num_threads(1)
np.set_printoptions(precision=7, suppress=True)
def check(a, b, tol=1e-8):
    assert_allclose(a, b, atol=tol, rtol=0)
print("PySCF",version("pyscf"),"NumPy",np.__version__,"SciPy",scipy.__version__)

# Keep standard PySCF DIIS except on a LAPACK internal failure in its small solve.
class PortableDIIS(scf.diis.CDIIS):
    def extrapolate(self, nd=None):
        try:
            return super().extrapolate(nd)
        except np.linalg.LinAlgError as err:
            if "internal error" not in str(err).lower():
                raise
        n = self.get_num_vec() if nd is None else nd
        H = self._H[:n+1,:n+1]
        values,U = scipy.linalg.eigh(H,driver="evd")
        keep = abs(values)>1e-14
        if keep.all():
            coeff = np.linalg.solve(H,np.eye(n+1)[0])
        else:
            coeff = U[:,keep]@(U[0,keep].conj()/values[keep])
        return sum(c*self.get_vec(i) for i,c in enumerate(coeff[1:]))

def portable(mf):
    mf.DIIS = PortableDIIS
    return mf
```

```text
PySCF 2.15.0 NumPy 2.5.5 SciPy 1.18.1
```

```python
entries = {
    "BQ-ox-base": (-381.001477965643, -381.010555498654, 0, 0, 0.0, 0.0),
    "BQ-red-base": (-381.048199630369, -381.133184327086, -1, 1, 0.751820506906, 0.751653223095),
    "BQ-ox-plus": (-381.021064863292, -381.032636822247, 0, 0, 0.0, 0.0),
    "BQ-red-plus": (-381.08888624927, -381.173290786992, -1, 1, 0.751868566371, 0.7516419847),
    "MeBQ-ox-base": (-420.266132396067, -420.275151725953, 0, 0, 0.0, 0.0),
    "MeBQ-red-base": (-420.310387846731, -420.394629053398, -1, 1, 0.751784258692, 0.751624606502),
    "MeBQ-ox-plus": (-420.286237371905, -420.297705792024, 0, 0, 0.0, 0.0),
    "MeBQ-red-plus": (-420.350795112367, -420.43471369032, -1, 1, 0.751814835465, 0.751625767699),
    "Fc-ox-base": (-1649.727603041517, -1649.803938599103, 1, 1, 0.762311088629, 0.762325417156),
    "Fc-red-base": (-1649.97211514616, -1649.977758174926, 0, 0, 0.0, 0.0),
    "Fc-ox-plus": (-1649.734882653621, -1649.81178077816, 1, 1, 0.762519444081, 0.762584594958),
    "Fc-red-plus": (-1649.986214875126, -1649.992002314944, 0, 0, 0.0, 0.0),
}


from scipy import constants as c
T = 298.15
for key,(g,s,q,spin,sg,ss) in entries.items():
    exact = (spin/2)*(spin/2+1)
    assert abs(sg-exact)<.03 and abs(ss-exact)<.03
    print(key,"q",q,"2S",spin,"spin-square deviations",np.round([sg-exact,ss-exact],6))
```

```text
BQ-ox-base q 0 2S 0 spin-square deviations [0. 0.]
BQ-red-base q -1 2S 1 spin-square deviations [0.001821 0.001653]
BQ-ox-plus q 0 2S 0 spin-square deviations [0. 0.]
BQ-red-plus q -1 2S 1 spin-square deviations [0.001869 0.001642]
MeBQ-ox-base q 0 2S 0 spin-square deviations [0. 0.]
MeBQ-red-base q -1 2S 1 spin-square deviations [0.001784 0.001625]
MeBQ-ox-plus q 0 2S 0 spin-square deviations [0. 0.]
MeBQ-red-plus q -1 2S 1 spin-square deviations [0.001815 0.001626]
Fc-ox-base q 1 2S 1 spin-square deviations [0.012311 0.012325]
Fc-red-base q 0 2S 0 spin-square deviations [0. 0.]
Fc-ox-plus q 1 2S 1 spin-square deviations [0.012519 0.012585]
Fc-red-plus q 0 2S 0 spin-square deviations [0. 0.]
```

## 3 · Recompute the neutral molecule and radical

The geometry below comes from a neutral MMFF94 optimization. Hold it fixed during attachment. For the doublet PySCF's `spin=1` requests one more alpha than beta electron. The unrestricted density is a pair of matrices. Its trace against the AO overlap gives separate electron counts. The exact doublet target for $`\langle S^2\rangle`$ is 0.75. A small deviation is useful evidence, though it cannot certify SCF stability or correct state identity.

The same solver generated the twelve records. [Inspect the batch calculation](https://github.com/Dilawars9/molecular-properties/blob/main/tools/solution_energies.py). The two cells below rerun the BQ plus pair. The expensive metal reference remains supplied. Comparing state energies before subtraction catches a wrong charge that might be obscured in a relative potential.

```python
rebuild = {
    "ox": ([
        ("O",[0.81950558, -2.52760662, 0.08588374]),
        ("C",[0.44244032, -1.36462196, 0.04636295]),
        ("C",[1.40603503, -0.24697124, 0.00018575]),
        ("C",[0.99406179, 1.02368138, -0.04297581]),
        ("C",[-0.44244033, 1.36462195, -0.04636318]),
        ("O",[-0.8195056, 2.52760661, -0.08588351]),
        ("C",[-1.40603507, 0.2469711, -0.00018981]),
        ("C",[-0.99406177, -1.02368125, 0.0429793]),
        ("H",[2.45585444, -0.51416551, 0.00330053]),
        ("H",[1.68769225, 1.8550842, -0.07717271]),
        ("H",[-2.45585452, 0.51416523, -0.00331015]),
        ("H",[-1.68769213, -1.85508389, 0.0771829]),
    ],0,0),
    "red": ([
        ("O",[0.81950558, -2.52760662, 0.08588374]),
        ("C",[0.44244032, -1.36462196, 0.04636295]),
        ("C",[1.40603503, -0.24697124, 0.00018575]),
        ("C",[0.99406179, 1.02368138, -0.04297581]),
        ("C",[-0.44244033, 1.36462195, -0.04636318]),
        ("O",[-0.8195056, 2.52760661, -0.08588351]),
        ("C",[-1.40603507, 0.2469711, -0.00018981]),
        ("C",[-0.99406177, -1.02368125, 0.0429793]),
        ("H",[2.45585444, -0.51416551, 0.00330053]),
        ("H",[1.68769225, 1.8550842, -0.07717271]),
        ("H",[-2.45585452, 0.51416523, -0.00331015]),
        ("H",[-1.68769213, -1.85508389, 0.0771829]),
    ],-1,1),
}


from pyscf import dft, solvent
def solve_point(atoms,charge,spin,eps,diffuse):
    basis = {s:("6-31+g*" if diffuse and s in ("C","O","N") else "6-31g*")
             for s,_ in atoms}
    mol = gto.M(atom=atoms,charge=charge,spin=spin,basis=basis,unit="Angstrom",verbose=0)
    def build():
        f = (dft.UKS(mol) if spin else dft.RKS(mol)).density_fit(auxbasis="def2-universal-jfit")
        f.xc = "PBE"
        f.grids.level = 1
        f.conv_tol = 1.e-9
        f.max_cycle = 100
        return f
    vacuum = build()
    vacuum.kernel()
    assert vacuum.converged
    pcm = solvent.PCM(mol)
    pcm.method,pcm.eps,pcm.lebedev_order,pcm.vdw_scale = "C-PCM",eps,17,1.2
    liquid = build().PCM(pcm)
    liquid.kernel(dm0=vacuum.make_rdm1())
    assert liquid.converged
    return dict(gas=float(vacuum.e_tot),solution=float(liquid.e_tot),
                polarization=float(liquid.with_solvent.e),eps=eps,diffuse=diffuse,
                charge=charge,spin=spin,nao=mol.nao_nr(),electrons=mol.nelectron,
                s2=[float(f.spin_square()[0]) for f in (vacuum,liquid)])


def recompute(label):
    record = solve_point(*rebuild[label],35.94,True)
    row = entries["BQ-"+label+"-plus"]
    check([record["gas"],record["solution"]],row[:2],3.e-6)
    check(record["s2"],row[4:],2.e-4)
    print(label,"electrons",record["electrons"],"energies / Eh",row[:2])
    return record
neutral = recompute("ox")
```

```text
ox electrons 56 energies / Eh (-381.021064863292, -381.032636822247)
```

Use a separate open-shell calculation for the radical. Verify the stoichiometry before taking an energy difference.

```python
radical = recompute("red")
assert radical["electrons"]-neutral["electrons"]==1
print("gas electron affinity at fixed nuclei / eV",
      (neutral["gas"]-radical["gas"])*c.physical_constants["Hartree energy in eV"][0])
```

```text
red electrons 57 energies / Eh (-381.08888624927, -381.173290786992)
gas electron affinity at fixed nuclei / eV 1.8455139295833816
```

## 4 · Reference cancellation and basis sensitivity

Return a vector of signed contributions so that the net difference can be audited term by term. The first and second entries can each be several volts. Check them against direct subtraction of solution totals, which bypasses the gas cycle. Changing the reference from Fc to BQ subtracts a common voltage from every line.

```python
def redox_terms(oxidized,reduced,T):
    """One-electron reduction components in J/mol excluding a common electron."""
    from scipy import constants as c
    go,so,qo,spin_o = oxidized[:4]
    gr,sr,qr,spin_r = reduced[:4]
    if qo-qr!=1 or abs(spin_o-spin_r)!=1 or T<=0:
        raise ValueError("Check one-electron charge, spin and temperature")
    factor = c.physical_constants["Hartree energy"][0]*c.N_A
    return np.array([factor*(gr-go),factor*((sr-gr)-(so-go)),
                     -c.R*T*np.log((spin_r+1)/(spin_o+1))])

def relative_voltage(target,reference):
    """Signed contributions in V, with J/mol terms for each reduction."""
    from scipy import constants as c
    return -(np.asarray(target)-np.asarray(reference))/(c.e*c.N_A)

couples = ["BQ","MeBQ","Fc"]
def pieces(key,basis):
    return redox_terms(entries[f"{key}-ox-{basis}"],entries[f"{key}-red-{basis}"],T)
def voltage(target,reference,basis):
    return relative_voltage(pieces(target,basis),pieces(reference,basis))
for basis in ["base","plus"]:
    for key in couples:
        parts = pieces(key,basis)
        ox,red = [entries[f"{key}-{i}-{basis}"] for i in ["ox","red"]]
        check(parts[:2].sum(),(red[1]-ox[1])*c.N_A*c.physical_constants["Hartree energy"][0],1.e-6)
        check(voltage(key,key,basis),0.)
        check(voltage(key,"BQ",basis)+voltage("BQ","Fc",basis),voltage(key,"Fc",basis))
        check(voltage(key,"Fc",basis),-voltage("Fc",key,basis))
        v = voltage(key,"Fc",basis)
        print(key,basis,"vacuum, medium, spin / V",v,"sum",v.sum())
```

```text
BQ base vacuum, medium, spin / V [-5.3821521  3.9891809  0.0356175] sum -1.3573537219200422
MeBQ base vacuum, medium, spin / V [-5.4492612  3.9705332  0.0356175] sum -1.4431104325311708
Fc base vacuum, medium, spin / V [-0. -0. -0.] sum 0.0
BQ plus vacuum, medium, spin / V [-4.9935842  3.9168957  0.0356175] sum -1.0410710080123957
MeBQ plus vacuum, medium, spin / V [-5.0823925  3.9064895  0.0356175] sum -1.1402855304344746
Fc plus vacuum, medium, spin / V [-0. -0. -0.] sum 0.0
```

## 5 · Compare like experimental quantities

[Huynh and co-workers, supporting information](https://doi.org/10.1021/jacs.6b05797.s001) report cathodic and anodic peaks in Table S3. Figures S2 and S12 identify acetonitrile with 0.1 M tetrabutylammonium hexafluorophosphate at 50 mV/s. Table S1 distinguishes the Fc-referenced one-electron data from the aqueous proton-coupled data. Use the peak midpoint as the reported formal-potential estimate. The peak separation is a diagnostic, separate from the midpoint.

We use 298.15 K for the calculated spin entropy. The peak table does not specify temperature. The experimental medium also contains electrolyte absent from our continuum. These comparisons test the scale and direction of the substituent shift. They cannot establish an accurately matched thermodynamic standard potential.

```python
peaks_mV = {"BQ":(-923.,-840.),"MeBQ":(-987.,-939.)}
measured = {name:np.mean(pair)/1000 for name,pair in peaks_mV.items()}
measured["Fc"] = 0.
for name,(a,b) in peaks_mV.items():
    print(name,"midpoint / V",measured[name],"separation / mV",b-a)
check(measured["BQ"],-.8815)
check(measured["MeBQ"],-.963)
observed_shift = measured["MeBQ"]-measured["BQ"]
for basis in ["base","plus"]:
    shift = voltage("MeBQ","BQ",basis).sum()
    print(basis,"methyl shift / mV",1000*shift,"residual / mV",1000*(shift-observed_shift))
    check(voltage("MeBQ","BQ",basis)[2],0.)
```

```text
BQ midpoint / V -0.8815 separation / mV 83.0
MeBQ midpoint / V -0.963 separation / mV 48.0
base methyl shift / mV -85.75671061112888 residual / mV -4.256710611128867
plus methyl shift / mV -99.21452242207994 residual / mV -17.714522422079924
```

For both quinones the spin correction is the same, so it cancels from the methyl shift. The metal reference cancels as well. Predicting a trend within a chemical family can therefore be easier than predicting an individual potential versus Fc. Compare the change in each quantity on adding diffuse functions. A favorable cancellation in the smaller basis does not imply convergence.

## 6 · Move the voltage zero

Choose the target and reference independently. The left panel accumulates contributions from zero. On the right the measured points are transformed to the **same** reference before subtraction. Select the same couple twice to test the zero.

```python
import matplotlib.pyplot as plt
import ipywidgets as widgets
from io import BytesIO
from IPython.display import Image, display
teal, coral, ink, gold = "#007e75", "#c84d35", "#17324b", "#c98810"
plt.rcParams.update({"figure.dpi":110, "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.titleweight":"bold",
                     "axes.titlecolor":ink, "axes.labelcolor":ink})
def show(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    display(Image(data=buffer.getvalue()))

def redox_view(target="BQ",reference="Fc",diffuse=True):
    basis = "plus" if diffuse else "base"
    terms = voltage(target,reference,basis)
    positions = np.r_[0.,np.cumsum(terms)]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.5,3.6),layout="constrained")
    a.bar(range(3),terms,bottom=positions[:-1],color=[ink,teal,gold])
    a.bar(3,positions[-1],color=coral)
    a.set_xticks(range(4),["Gas","Solvent","Spin","Total"])
    a.set(title=f"{target} vs {reference} · {terms.sum():+.3f} V",ylabel="Cumulative potential / V")
    x = np.arange(3)
    b.scatter(x,[voltage(i,reference,basis).sum() for i in couples],s=60,color=teal,label="Model")
    b.scatter(x,[measured[i]-measured[reference] for i in couples],marker="x",s=60,color=coral,label="CV")
    b.set_xticks(x,couples)
    b.set(title=f"{basis.capitalize()} basis · reference {reference}",ylabel="Relative potential / V",xlim=(-.5,2.5))
    b.legend(frameon=False)
    for ax in (a,b):
        ax.axhline(0,color="#8395a0",lw=.8,zorder=0)
    show(fig)
redox_view()
```

![Contributions to a one-electron potential and the effect of changing reference](figures/53-redox-potentials-1.png)

Compare MeBQ relative to Fc and relative to BQ. Explain why the individual gas and solvent terms change so strongly.

```python
_ = widgets.interact(redox_view,target=couples,reference=["Fc","BQ","MeBQ"],diffuse=True)
```

**Research exercise.** Relax both charge states independently and calculate frequencies at stationary geometries. Repeat for the reference. Tabulate the change in each reduction and the net change in the cell. For ferrocenium test multiple initial orbital occupations before assigning the lowest state.

- [Huynh et al., JACS (2016)](https://doi.org/10.1021/jacs.6b05797) · How electron transfer and proton-coupled reduction trends differ.
- [Hymel et al., JPCB (2025)](https://doi.org/10.1021/acs.jpcb.4c08321) · Electrolyte and solvent effects on ferrocene reference potentials.
- [PySCF UKS source](https://pyscf.org/_modules/pyscf/dft/uks.html) · Inspect the separate spin densities and common Coulomb term.

[52 · Solvation and standard states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [54 · Acidity and microscopic protonation states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md)
