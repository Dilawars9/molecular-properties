# 52 · Solvation and standard states

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/52-solvation-and-standard-states.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/52-solvation-and-standard-states.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [50 · Enthalpy, entropy, heat capacity and free energy](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [51 · Conformers, low modes and hindered rotors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/51-hindered-rotors.md)

If a hydration calculation misses experiment by about two kcal/mol, should we add a standard-state correction? The sign depends on the two endpoints. Compute the continuum contribution for methanol and acetone, reconstruct its surface charges, compare under a shared convention and let the solvent redistribute ethanol conformers.

## 1 · Put a concentration on each endpoint

For a dilute solute, $`\mu_g(p)=\mu_g^\circ(p^\circ)+RT\ln(p/p^\circ)`$. Use $p=cRT$ with $c$ in mol per cubic metre. The work to change the ideal-gas reference from pressure $`p^\circ`$ to concentration $`c^\circ`$ is

```math
\delta=\mu_g^\circ(c^\circ)-\mu_g^\circ(p^\circ)
=RT\ln\frac{1000c^\circ RT}{p^\circ}
```

when the input concentration is in mol/L and pressure is in Pa. Define $`\Delta G_{cc}=\mu_s^\circ(c^\circ)-\mu_g^\circ(c^\circ)`$. Add and subtract the gas chemical potential at the matched concentration,

```math
\Delta G_{pc}=\mu_s^\circ(c^\circ)-\mu_g^\circ(p^\circ)
=\Delta G_{cc}+\delta .
```

For a reaction involving several species transferred in this direction, the net correction is $`\sum_i\nu_i\delta_i`$. If the number of solutes does not change and all share the same reference, the conversion cancels.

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
def standard_shift(T,pressure,concentration=1.):
    """Ideal gas from Pa to mol/L at fixed kelvin. Return J/mol."""
    from scipy.constants import R
    if min(T,pressure,concentration)<=0:
        raise ValueError("Temperature, pressure and concentration must be positive")
    return R*T*np.log(1000*concentration*R*T/pressure)

from scipy import constants as c
T = 298.15
for p in (101325.,100000.,1000*c.R*T):
    print(p,"Pa to 1 M / kcal mol⁻¹",standard_shift(T,p)/4184)
check(standard_shift(T,1000*c.R*T),0.)
check(standard_shift(T,101325.,2.)-standard_shift(T,101325.),c.R*T*np.log(2))
delta = standard_shift(T,101325.)/4184
assert 1.89<delta<1.90
```

```text
101325.0 Pa to 1 M / kcal mol⁻¹ 1.8943284454941451
100000.0 Pa to 1 M / kcal mol⁻¹ 1.9021273169042516
2478957.0296023884 Pa to 1 M / kcal mol⁻¹ 0.0
```

## 2 · Where the electronic stabilization comes from

Construct a cavity from atom-centered spheres. On its discretized surface let $v$ be the electrostatic potential of the solute nuclei and electron density, $S$ the Coulomb matrix of surface charge functions, and $q$ the induced charges. Here $S$ labels a surface matrix, distinct from the AO overlap of Chapter 02. PySCF's conductor-like PCM uses $`f=1-1/\epsilon`$.

For positive $f$ the quadratic electrostatic functional for a prescribed solute potential is

```math
W(q)=v^\mathsf{T}q+\frac{1}{2f}q^\mathsf{T}S q.
```

Setting the charge derivative to zero gives $S q=-fv$. Substituting that solution gives $`W=q^\mathsf{T}v/2`$. The factor one half accounts for charging the dielectric progressively. At $`\epsilon=1`$ the response vanishes. Solve a linear system directly and compare to PySCF's symmetrized surface charges.

A second issue is density relaxation. If $`D_g,D_s`$ are the two self-consistent densities, the shift is

```math
\Delta E=E_{\rm vac}[D_s]-E_{\rm vac}[D_g]+W[D_s].
```

The first difference is the cost of distorting the electronic state. Adding the printed PCM term again to the solvated total would count the work twice. The chapter keeps the nuclear geometry fixed, using MMFF94 structures in Å and RHF/6-31+G* electrons.

```python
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


def closed(atoms,basis="6-31g",charge=0):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,charge=charge,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f



structures = {
    "Methanol": [
        ("C",[-0.37060525, -0.01816338, -0.01123216]),
        ("O",[0.94559612, -0.17856919, -0.50740394]),
        ("H",[-0.55357016, 1.03736972, 0.20439568]),
        ("H",[-0.49366194, -0.61329453, 0.89695179]),
        ("H",[-1.07993948, -0.36140514, -0.76796931]),
        ("H",[1.5521807, 0.13406251, 0.18525794]),
    ],
    "Acetone": [
        ("C",[-1.28448518, -0.05175051, -0.1304353]),
        ("C",[0.01389262, 0.16113581, 0.59977996]),
        ("O",[0.04140188, 0.48020506, 1.78742172]),
        ("C",[1.27696693, -0.03545002, -0.19414539]),
        ("H",[-1.35580001, 0.65182154, -0.9635136]),
        ("H",[-2.12292259, 0.11997955, 0.55024228]),
        ("H",[-1.33322672, -1.07934025, -0.49894837]),
        ("H",[1.3203929, -1.06245297, -0.56495314]),
        ("H",[2.14595339, 0.14714056, 0.44406575]),
        ("H",[1.29782678, 0.66871123, -1.02951392]),
    ],
}


def cpcm_charge(S,v,epsilon):
    """C-PCM surface charges and polarization work for a symmetric Coulomb matrix."""
    if epsilon<1 or not np.allclose(S,S.T,atol=1.e-10,rtol=0):
        raise ValueError("Check the dielectric and surface Coulomb matrix")
    q = np.linalg.solve(S,-(1.-1./epsilon)*v)
    return q,.5*(q@v)

from pyscf import solvent
from scipy import constants as c
hartree_kcal = c.physical_constants["Hartree energy"][0]*c.N_A/4184
def hydration(atoms,scales,order=17):
    f = closed(atoms,"6-31+g*")
    output = {}
    for scale in scales:
        pcm = solvent.PCM(f.mol)
        pcm.method,pcm.eps = "C-PCM",78.36
        pcm.lebedev_order,pcm.vdw_scale = order,scale
        trial = portable(scf.RHF(f.mol)).PCM(pcm)
        trial.conv_tol,trial.conv_tol_grad = 1.e-11,1.e-7
        trial.kernel(dm0=f.make_rdm1())
        assert trial.converged
        surface = trial.with_solvent._intermediates
        q,work = cpcm_charge(surface["S"],surface["v_grids"],pcm.eps)
        check(q,surface["q_sym"],2.e-7)
        check(work,float(trial.with_solvent.e),2.e-8)
        if scale==1.2 and order==17:
            check(cpcm_charge(surface["S"],surface["v_grids"],1.)[0],0.)
        shift = (trial.e_tot-f.e_tot)*hartree_kcal
        polarization = float(trial.with_solvent.e)*hartree_kcal
        cost = shift-polarization
        assert cost>-.0001
        output[scale] = [shift,polarization,cost]
    return output
```

## 3 · Separate cavity sensitivity from numerical precision

Multiply PySCF's default modified Bondi radii by 1.1, 1.2 and 1.3. Repeat the central scale with a finer angular quadrature. The first perturbation changes the dielectric boundary. The second examines its discretization. The `_intermediates` entries used above are implementation details of the pinned PySCF version.

The experimental comparison uses the equal-concentration convention for neutral hydration. [FreeSolv](https://github.com/MobleyLab/FreeSolv/blob/master/database.txt) lists methanol as `mobley_1636752` and acetone as `mobley_3867265`. Both entries carry the database's assigned default uncertainty of 0.60 kcal/mol. We keep the measured central values and do not use that default as a measured error bar.

```python
observed = {"Methanol":-5.10,"Acetone":-3.80}
scales = [1.1,1.2,1.3]
results = {}
for name,atoms in structures.items():
    values = hydration(atoms,scales)
    results[name] = values
    fine = hydration(atoms,[1.2],order=29)[1.2][0]
    shift = values[1.2][0]
    print(name,"scale, shift, dielectric work, density cost / kcal mol⁻¹")
    print(np.array([[s]+values[s] for s in scales]))
    print("fine minus default",fine-shift,"central shift minus FreeSolv",shift-observed[name])
    check((shift+delta)-(observed[name]+delta),shift-observed[name])
    assert abs(fine-shift)<.3
```

```text
Methanol scale, shift, dielectric work, density cost / kcal mol⁻¹
[[ 1.1       -7.9570251 -9.1383993  1.1813742]
 [ 1.2       -6.0618212 -6.8206102  0.7587889]
 [ 1.3       -4.6708941 -5.1630993  0.4922052]]
fine minus default -0.0483017128262917 central shift minus FreeSolv -0.9618212146244494
```

```text
Acetone scale, shift, dielectric work, density cost / kcal mol⁻¹
[[  1.1       -10.0244815 -12.7672321   2.7427507]
 [  1.2        -7.7272567  -9.5668543   1.8395976]
 [  1.3        -6.0651026  -7.3195034   1.2544008]]
fine minus default -0.06679804103313103 central shift minus FreeSolv -3.9272566880478648
```

At scale 1.2 the electronic model favors acetone more strongly than methanol. The two observed values have the opposite ordering. A common additive shift cannot reverse an ordering. The electrostatic calculation omits explicit solvent hydrogen-bond structure, cavity creation and dispersion terms, and does not include the change of solute vibrational free energy. The residual includes those limitations along with electronic and structural errors. This two-solute example gives no transferable radius fit.

## 4 · A solvent changes populations

For each basin $i$ write $`G_{s,i}=G_{g,i}+d_i`$. Take the ratio of the summed partition functions,

```math
\Delta G_{\rm ens}=-RT\ln\sum_i p_{g,i}e^{-d_i/(RT)},\qquad
p_{s,i}=p_{g,i}e^{-(d_i-\Delta G_{\rm ens})/(RT)} .
```

This assumes a common basin definition in both phases. Jensen's inequality gives $`\Delta G_{\rm ens}\leq\sum_i p_{g,i}d_i`$. The difference measures redistribution. Use the three MMFF94 ethanol minima from Chapter 51 for approximate gas weights. We treat the two gauche structures explicitly. Each has multiplicity one.

The gas population estimate and RHF solvent shifts form a mixed-level illustration. The three sampled wells neglect the width of each basin. A production conformer ensemble would use consistent intrabasin free energies and verify conformer coverage in both environments.

```python
def conformer_populations(energies,multiplicity,T):
    """Per-family probabilities from relative free energies in kJ/mol."""
    from scipy.constants import R
    G,m = map(lambda v: np.asarray(v,dtype=float),(energies,multiplicity))
    if G.ndim!=1 or G.shape!=m.shape or T<=0 or np.any(m<=0) or not G.size:
        raise ValueError("Use one positive weight per energy and positive kelvin")
    logw = np.log(m)-1000*(G-G.min())/(R*T)
    w = np.exp(logw-logw.max())
    return w/w.sum()

def transfer_ensemble(weights,transfer,T):
    """Gas probabilities and matched transfer energies in kJ/mol to solution ensemble."""
    from scipy.constants import R
    from scipy.special import logsumexp
    p,g = np.asarray(weights),np.asarray(transfer)
    if T<=0 or p.shape!=g.shape or p.ndim!=1 or np.any(p<=0) or not np.isclose(p.sum(),1.):
        raise ValueError("Use paired vectors with normalized positive probabilities")
    rt = R*T/1000
    a = np.log(p)-g/rt
    total = logsumexp(a)
    return -rt*total,np.exp(a-total)

ethanol = [
    [
        ("C",[-0.99578475, -0.11537603, 0.21328006]),
        ("C",[0.3987404, 0.29866587, -0.20533753]),
        ("O",[1.31076416, -0.73322418, 0.13973091]),
        ("H",[-1.28600177, -1.04839223, -0.28104024]),
        ("H",[-1.72532335, 0.65933413, -0.03864977]),
        ("H",[-1.03571541, -0.30126079, 1.29168207]),
        ("H",[0.69644763, 1.21815446, 0.30747013]),
        ("H",[0.4427952, 0.46095729, -1.28644035]),
        ("H",[2.19407986, -0.43885262, -0.14068284]),
    ],
    [
        ("C",[-1.00269338, -0.11365973, 0.2134662]),
        ("C",[0.39635588, 0.29636902, -0.19706886]),
        ("O",[1.31968385, -0.73068403, 0.1338768]),
        ("H",[-1.28938133, -1.04968979, -0.27701222]),
        ("H",[-1.72890712, 0.66042108, -0.04975131]),
        ("H",[-1.05289894, -0.29143888, 1.29274188]),
        ("H",[0.699772, 1.21791167, 0.30888376]),
        ("H",[0.44484564, 0.463656, -1.27698112]),
        ("H",[1.27772667, -0.86357457, 1.09626216]),
    ],
    [
        ("C",[-1.00266567, -0.11358485, 0.21363342]),
        ("C",[0.39462445, 0.29120631, -0.20794203]),
        ("O",[1.32050686, -0.72823262, 0.13902135]),
        ("H",[-1.30394497, -1.04084339, -0.28474836]),
        ("H",[-1.72606972, 0.66889132, -0.03190389]),
        ("H",[-1.03981558, -0.30473864, 1.29112656]),
        ("H",[0.69568759, 1.21244907, 0.29922602]),
        ("H",[0.44563928, 0.4593255, -1.28795299]),
        ("H",[1.05145605, -1.53901916, -0.32556743]),
    ],
]


gas_energies = np.array([0.,.18025778,.18025778])*4.184
p_gas = conformer_populations(gas_energies,[1,1,1],T)
d = 4.184*np.array([hydration(m,[1.2])[1.2][0] for m in ethanol])
dG,p_sol = transfer_ensemble(p_gas,d,T)
check(p_sol,conformer_populations(gas_energies+d,[1,1,1],T))
check(transfer_ensemble(p_gas,d+4.184*delta,T)[0],dG+4.184*delta)
check(transfer_ensemble(p_gas,np.ones(3),T)[1],p_gas)
assert dG<=p_gas@d+1.e-8
print("trans, gauche minus, gauche plus")
print("shifts / kJ mol⁻¹",d)
print("gas and solution",p_gas,p_sol)
print("ensemble and arithmetic mean / kJ mol⁻¹",dG,p_gas@d)
```

```text
trans, gauche minus, gauche plus
shifts / kJ mol⁻¹ [-24.4671193 -25.3464026 -25.3387285]
gas and solution [0.4039805 0.2980098 0.2980098] [0.322554  0.3392473 0.3381987]
ensemble and arithmetic mean / kJ mol⁻¹ -25.025122306814495 -24.988902373954655
```

Check the small difference between the mirror-related gauche shifts. The atom-centered surface grid has finite angular resolution. Repeat with a finer grid or a rotation before attributing such differences to chemistry in an achiral solvent.

## 5 · Change one convention at a time

Choose the gas endpoint. The solution endpoint remains 1 M. The left panel translates both the electronic estimate and the measured reference. The right panel separates the contribution of the wavefunction, dielectric and ideal-gas conversion.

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

def solvation_view(system="Acetone",scale=1.2,gas_reference="1 M"):
    offset = delta if gas_reference=="1 atm" else 0.
    values = results[system]
    shift,work,cost = values[scale]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.5,3.6),layout="constrained")
    a.plot(scales,[values[s][0]+offset for s in scales],"o-",label="Electronic model",color=teal)
    a.axhline(observed[system]+offset,ls="--",color=ink,label="FreeSolv, converted")
    a.scatter(scale,shift+offset,color=coral,zorder=4)
    a.set(title=f"{system} · {gas_reference} gas to 1 M",xlabel="Radius scale",ylabel="kcal mol⁻¹")
    a.legend(frameon=False)
    b.bar(["Density","PCM","Standard","Total"],[cost,work,offset,shift+offset],
          color=[teal,teal,gold,ink])
    b.axhline(0,color=ink,lw=.7)
    b.set(title=f"Model minus data = {shift-observed[system]:+.2f}",ylabel="kcal mol⁻¹")
    show(fig)
solvation_view()
```

![Cavity sensitivity of continuum solvation and the pressure-to-concentration correction](figures/52-solvation-and-standard-states-1.png)

Change the standard state twice. The residual must remain fixed. Change the cavity next. Which effect is larger than the quadrature change printed earlier?

```python
_ = widgets.interact(solvation_view,system=list(observed),scale=scales,gas_reference=["1 M","1 atm"])
```

**Research exercise.** Add an alcohol and a ketone from FreeSolv. Freeze the cavity choice before evaluating either. Report both signed errors, the change in ordering and the numerical error from the surface discretization. Record whether an alternative solvent implementation already includes the standard-state contribution.

- [PySCF PCM source](https://pyscf.org/_modules/pyscf/solvent/pcm.html) · Inspect `build` and `_get_vind` for surface matrices, dielectric factors and energy.
- [Mobley and Guthrie, FreeSolv (2014)](https://doi.org/10.1007/s10822-014-9747-x) · Experimental provenance and limitations of hydration data.
- [Flexible-molecule solvation study (2025)](https://doi.org/10.1039/D5SC06406F) · Compare conformer sampling and the free energy of transfer.

[51 · Conformers, low modes and hindered rotors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [53 · Redox potentials](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/53-redox-potentials.md)
