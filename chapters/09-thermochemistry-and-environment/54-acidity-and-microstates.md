# 54 · Acidity and microscopic protonation states

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/54-acidity-and-microstates.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/54-acidity-and-microstates.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [51 · Conformers, low modes and hindered rotors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) · [52 · Solvation and standard states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md)

How does a calculation on individual molecules become a pH-dependent population? Start with acetic acid and phenol, predict two substituted phenols without fitting to them, then count the distinguishable ways to deprotonate hydroquinone. The same standard-state convention must survive every step.

## 1 · Remove the difficult proton reference

For $`\mathrm{HA}\rightleftharpoons\mathrm{A}^-+\mathrm{H}^+`$ define $`K_a=a_{\rm A^-}a_{\rm H^+}/a_{\rm HA}`$ using dimensionless activities. Then

```math
\mathrm{p}K_a=-\log_{10}K_a
=\frac{G_{\rm A^-}^\circ+G_{\rm H^+}^\circ-G_{\rm HA}^\circ}{RT\ln 10}.
```

Subtract the same equation for a reference acid HB. Total charge is conserved at $-1$ on each side of the transfer reaction,

```math
\mathrm{HA}+\mathrm{B}^-\rightleftharpoons\mathrm{A}^-+\mathrm{HB},
\qquad
\mathrm{p}K_a(\mathrm{HA})=\mathrm{p}K_a(\mathrm{HB})+
\frac{D_A-D_B}{RT\ln 10},\qquad D_A=G_{\rm A^-}^\circ-G_{\rm HA}^\circ .
```

A negative transfer energy makes HA the stronger acid. Both the free proton convention and common molecular standard-state offsets cancel. At room temperature even a few kJ/mol matter. A single thermodynamic unit of acidity requires just $`RT\ln10`$.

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
from scipy import constants as c
T = 298.15
kJ = c.physical_constants["Hartree energy"][0]*c.N_A/1000
unit = c.R*T*np.log(10)/1000
print("kJ/mol per pKa",unit,"pKa units per kcal/mol",4.184/unit)
entries = {
    "acetate-0-plus": (-228.832832622797, -228.843692051589, 0, 32),
    "acetate-1-plus": (-228.266695765929, -228.377263613108, -1, 32),
    "phenol-0-plus": (-307.091176359543, -307.101809305938, 0, 50),
    "phenol-1-plus": (-306.526292279658, -306.624224939471, -1, 50),
    "chloro-0-plus": (-766.489926925552, -766.501078426681, 0, 66),
    "chloro-1-plus": (-765.93376624113, -766.026031989833, -1, 66),
    "nitro-0-plus": (-511.428828938508, -511.446646322659, 0, 72),
    "nitro-1-plus": (-510.900492085098, -510.984346332691, -1, 72),
    "hydroquinone-0-plus": (-382.239505912433, -382.256366102671, 0, 58),
    "hydroquinone-1-plus": (-381.6707751086, -381.775793855462, -1, 58),
    "hydroquinone-2-plus": (-380.964985881394, -381.284623062026, -2, 58),
}
```

```text
kJ/mol per pKa 5.708009502535258 pKa units per kcal/mol 0.733005086649145
```

## 2 · What does removing a proton do to the calculation?

The four columns above give gas and aqueous electronic energies in hartree, total charge and electron count. The suffix identifies the diffuse basis. The integer in the middle counts protons removed. For each successive state, remove a hydrogen nucleus and lower the molecular charge by one. Since $`N_e=\sum_A Z_A-q`$, the electron count stays fixed. Removing a neutral H atom would instead create a different spin and redox problem.

All calculations use closed-shell PBE with density fitting, 6-31+G* on C, N and O, 6-31G* on H and Cl, and C-PCM with water dielectric 78.36. These are single points on MMFF94 neutral geometries with the indicated protons deleted. No remaining nuclei were moved after deletion. The [archive](https://github.com/Dilawars9/molecular-properties/tree/main/molecules/thermochemistry) lists all coordinates and solver settings. The resulting electronic differences **approximate** solution free-energy differences. In particular, the two C–O bonds of acetate cannot equilibrate in this fixed neutral geometry.

Rebuild acetic acid and its conjugate base from the stored atoms. The key `acetate` names the whole family. Atom coordinates use Å. Confirm that the hydrogen disappears and both calculations still contain 32 electrons.

```python
rebuild = {
    "0": ([
        ("O",[1.3103577, -0.58307949, -0.47057898]),
        ("C",[0.46503762, 0.32325319, 0.05386917]),
        ("O",[0.86622763, 1.40866311, 0.43636257]),
        ("C",[-0.94392842, -0.16846163, 0.09381572]),
        ("H",[2.18424279, -0.14030457, -0.43794177]),
        ("H",[-1.29094841, -0.38129687, -0.9202819]),
        ("H",[-1.58457689, 0.60476544, 0.52720133]),
        ("H",[-1.00641202, -1.06353918, 0.71755386]),
    ],0,0),
    "1": ([
        ("O",[1.3103577, -0.58307949, -0.47057898]),
        ("C",[0.46503762, 0.32325319, 0.05386917]),
        ("O",[0.86622763, 1.40866311, 0.43636257]),
        ("C",[-0.94392842, -0.16846163, 0.09381572]),
        ("H",[-1.29094841, -0.38129687, -0.9202819]),
        ("H",[-1.58457689, 0.60476544, 0.52720133]),
        ("H",[-1.00641202, -1.06353918, 0.71755386]),
    ],-1,0),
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


assert len(rebuild["0"][0])==len(rebuild["1"][0])+1
for label,(atoms,q,spin) in rebuild.items():
    result = solve_point(atoms,q,spin,78.36,True)
    ref = entries["acetate-"+label+"-plus"]
    check([result["gas"],result["solution"]],ref[:2],3.e-6)
    assert result["electrons"]==ref[3]==32
    print(label,"charge",q,"electrons",result["electrons"],"aqueous / Eh",result["solution"])
```

```text
0 charge 0 electrons 32 aqueous / Eh -228.84369205158868
```

```text
1 charge -1 electrons 32 aqueous / Eh -228.37726361310817
```

## 3 · A relative calculation with a held-out comparison

For each family form the pair of terms $`D^{\rm gas}=g_1-g_0`$ and $`D^{\rm medium}=(s_1-g_1)-(s_0-g_0)`$. Large contributions with opposite signs are common. A stronger electron-withdrawing group can stabilize a gas-phase anion and simultaneously reduce the magnitude of its aqueous stabilization.

Use the following aqueous thermodynamic values at 25 °C. The anchors are [acetic acid, 4.756](https://nvlpubs.nist.gov/nistpubs/jres/30/jresv30n5p347_A1b.pdf) and [phenol, 9.998](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624723/). Reserve [4-chlorophenol, 9.418](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624723/) and [4-nitrophenol, 7.156](https://pmc.ncbi.nlm.nih.gov/articles/PMC6624718/) for checking the prediction. The two para-substituted examples have one modeled acid site each. Their macroscopic values provide the experimental comparison. We do not assign experimental microscopic constants to individual oxygens.

```python
anchors = {"Phenol":("phenol",9.998),"Acetic acid":("acetate",4.756)}
held = {"chloro":9.418,"nitro":7.156}
def entries_for(name,n):
    return entries[f"{name}-{n}-plus"]
def terms(name):
    gas0,sol0,q0,e0 = entries_for(name,0)
    gas1,sol1,q1,e1 = entries_for(name,1)
    assert q1==q0-1 and e1==e0
    return kJ*np.array([gas1-gas0,(sol1-gas1)-(sol0-gas0)])
def relative(a,b):
    return (terms(a)-terms(b))/unit
def predict(a,anchor):
    b,p = anchors[anchor]
    return p+relative(a,b).sum()
for anchor,(key,value) in anchors.items():
    check(predict(key,anchor),value)
    for name,obs in held.items():
        est = predict(name,anchor)
        print(anchor,name,"gas, medium shifts",relative(name,key),
              "estimate",round(est,3),"residual",round(est-obs,3))
check(relative("nitro","phenol")+relative("phenol","acetate"),relative("nitro","acetate"))
check(relative("nitro","chloro"),-relative("chloro","nitro"))
```

```text
Phenol chloro gas, medium shifts [-4.0124796  2.8451141] estimate 8.831 residual -0.587
Phenol nitro gas, medium shifts [-16.8105414   9.7802228] estimate 2.968 residual -4.188
Acetic acid chloro gas, medium shifts [-4.5887165  8.5527168] estimate 8.72 residual -0.698
Acetic acid nitro gas, medium shifts [-17.3867782  15.4878255] estimate 2.857 residual -4.299
```

Cycle closure checks the signs and indexing. It holds even with poor input energies. In this example the nitro substituent is predicted to lower the value too strongly. Changing the anchor moves all predictions together. Test the anchor-independent chloro–nitro spacing before attributing that error to the reference.

## 4 · A charge state can contain several microstates

Hydroquinone has two phenolic sites. Removing the first proton at either end gives two labeled possibilities. We use one representative with multiplicity two and assume symmetry-related sites. Removing the second proton leaves one doubly deprotonated pattern. A full molecular treatment would also account for hydroxyl rotamers, permutation symmetry and solvent configurations. Our equal-site assumption is a model for the three supplied geometries.

For state $i$ let $`n_i`$ be the number removed, $`m_i`$ its multiplicity and $`G_i`$ its standard free energy without an explicit proton. Sum states at fixed charge **before** taking differences,

```math
A_n=-RT\ln\sum_{i:n_i=n}m_i e^{-G_i/(RT)},\qquad
\mathrm{p}K_{a,n}=\mathrm{p}K_a(\mathrm{HB})+
\frac{A_n-A_{n-1}-D_B}{RT\ln 10}.
```

The factor two lowers $`A_1`$ by $`RT\ln2`$. It lowers the first macroscopic acidity constant on the pKa scale by $`\log_{10}2`$ and raises the second by the same amount. The extra separation is $`\log_{10}4`$ even for two independent equivalent sites. If you list both labeled monoanions, use unit weights for each.

```python
def proton_groups(cost,removed,weights,T):
    """Group microstates by protons removed. Energies in kJ/mol, no proton term."""
    from scipy.constants import R
    from scipy.special import logsumexp
    g,n,m = map(np.asarray,(cost,removed,weights))
    if T<=0 or g.ndim!=1 or not g.size or n.shape!=g.shape or m.shape!=g.shape or np.any(m<=0):
        raise ValueError("Match state records and use positive multiplicities and temperature")
    keys = np.unique(n)
    if not np.array_equal(keys,np.arange(len(keys))):
        raise ValueError("Provide each consecutive proton count starting at zero")
    rt = .001*R*T
    a = np.log(m)-g/rt
    return -rt*np.array([logsumexp(a[n==k]) for k in keys])

raw = np.array([entries_for("hydroquinone",i)[1] for i in range(3)])
energy = kJ*(raw-raw[0])
group = proton_groups(energy,[0,1,2],[1,2,1],T)
explicit = proton_groups(energy[[0,1,1,2]],[0,1,1,2],[1,1,1,1],T)
check(group,explicit)
check((np.diff(group)-np.diff(energy))/unit,[-np.log10(2),np.log10(2)])
def successive(anchor):
    key,pk = anchors[anchor]
    return pk+(np.diff(group)-terms(key).sum())/unit
for anchor in anchors:
    print("hydroquinone with",anchor,"reference",successive(anchor))
check(np.diff(successive("Phenol")),np.diff(successive("Acetic acid")))
print("distance error for held-out pair",
      relative("chloro","nitro").sum()-(held["chloro"]-held["nitro"]))
```

```text
hydroquinone with Phenol reference [11.0712984 16.5483467]
hydroquinone with Acetic acid reference [10.9606643 16.4377125]
distance error for held-out pair 3.600953044048196
```

## 5 · From successive constants to a titration curve

Use the proton activity definition $`\mathrm{pH}=-\log_{10}a_{\rm H^+}`$. At ideal dilution the adjacent population ratio follows the mass-action equation,

```math
\frac{P_n}{P_{n-1}}=10^{\mathrm{pH}-\mathrm{p}K_{a,n}},\qquad
\ln w_n=\ln 10\left(n\,\mathrm{pH}-\sum_{j=1}^n\mathrm{p}K_{a,j}\right).
```

Set $`w_0=1`$. Subtract the log of the sum of weights and exponentiate. This prevents overflow even in a stress test far outside aqueous conditions. For one site the conjugate-base fraction reduces to $`1/(1+10^{\mathrm{p}K_a-\mathrm{pH}})`$. For two sites the first crossing means equal **adjacent** fractions. A third state may keep both below one half.

```python
def proton_fractions(pka,pH):
    """Charge-group probabilities in order of increasing protons removed."""
    from scipy.special import logsumexp
    k = np.asarray(pka)
    if k.ndim!=1:
        raise ValueError("Provide a list of successive macroscopic pKa values")
    a = np.log(10)*(np.asarray(pH)[...,None]*np.arange(len(k)+1)-np.r_[0.,np.cumsum(k)])
    return np.exp(a-logsumexp(a,axis=-1,keepdims=True))

pH = np.linspace(0.,20.,401)
check(proton_fractions([4.756],pH)[:,1],1/(1+10**(4.756-pH)))
check(proton_fractions([4.756],4.756),[.5,.5])
macros = successive("Phenol")
check(proton_fractions(macros,[-1000.,1000.]),[[1.,0.,0.],[0.,0.,1.]])
for i,pk in enumerate(macros):
    fractions = proton_fractions(macros,pk)
    check(fractions[i],fractions[i+1])
    print("adjacent crossing",pk,fractions)
prob = proton_fractions(macros,pH)
check(prob.sum(axis=1),1.)
assert np.all(np.diff(prob@np.arange(3))>=-1.e-12)
```

```text
adjacent crossing 11.071298447110085 [0.4999992 0.4999992 0.0000017]
adjacent crossing 16.54834669581986 [0.0000017 0.4999992 0.4999992]
```

## 6 · Separate a change in reference from a change in pH

The left panel extends past ordinary dilute aqueous conditions so both predicted crossings are visible. The high-pH extrapolation is a diagnostic of the model. The right panel uses independent experimental values. The ordinate is in pKa units, so a gap of one corresponds to a factor of ten in the equilibrium constant.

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

def acid_view(acidity=11.,anchor="Phenol"):
    pk = successive(anchor)
    pop = proton_fractions(pk,pH)
    mean = -proton_fractions(pk,acidity)@np.arange(3)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.7),layout="constrained")
    for y,label,col in zip(pop.T,["Neutral","Monoanion","Dianion"],[ink,teal,coral]):
        a.plot(pH,y,color=col,label=label)
    a.axvline(acidity,color=gold,ls=":")
    a.set(title=f"Hydroquinone · mean charge {mean:.2f} e",xlabel="pH",ylabel="Fraction",xlim=(0,20))
    a.legend(frameon=False,fontsize=8)
    x = np.arange(len(held))
    b.scatter(x,list(held.values()),color=ink,s=65,marker="x",label="Measured")
    b.scatter(x,[predict(key,anchor) for key in held],color=teal,s=55,label="Estimated")
    b.set_xticks(x,["4-Chlorophenol","4-Nitrophenol"])
    b.set(xlim=(-.5,1.5),ylim=(0,12),title=f"Reference · {anchor}",ylabel="pKa")
    b.legend(frameon=False,loc="lower left")
    show(fig)
acid_view()
```

![Hydroquinone charge-state fractions and predictions for substituted phenols](figures/54-acidity-and-microstates-1.png)

Move between the two references. Does the order of the two held-out acids change? At fixed reference, vary the pH and identify the dominant hydroquinone charge group.

```python
_ = widgets.interact(acid_view,acidity=(0.,20.,.1),anchor=list(anchors))
```

**Research exercise.** Optimize each charge separately, check for unbound anion orbitals and include vibrational and conformer terms. For an unsymmetrical diol calculate both monoanions explicitly and use the full log sum. Compare predictions at specified ionic strength only after including an activity model. A common anchor shift cannot repair a wrong state ordering.

- [Robinson (1967), chlorophenol data](https://doi.org/10.6028/jres.071A.028) and [nitrophenol data](https://doi.org/10.6028/jres.071A.044) · Aqueous measurements and substituent comparisons.
- [Fraczkiewicz et al. (2025)](https://doi.org/10.1039/D5CP00165J) · Thermodynamic constraints and apparent acidity prediction in a blind challenge.
- [PySCF solvent implementation](https://pyscf.org/_modules/pyscf/solvent/pcm.html) · Inspect the molecular cavity and the charge-dependent response.

[53 · Redox potentials](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/53-redox-potentials.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [55 · When an MP2 density gives the wrong dipole](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
