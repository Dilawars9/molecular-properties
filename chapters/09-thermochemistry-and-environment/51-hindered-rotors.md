# 51 · Conformers, low modes and hindered rotors

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/51-hindered-rotors.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/51-hindered-rotors.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/51-hindered-rotors.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [49 · Molecular partition functions](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [50 · Enthalpy, entropy, heat capacity and free energy](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/50-thermochemistry.md)

A torsion can look like three conformers, one soft vibration or a particle moving around a circle. How much entropy do we assign in each description? Use the central carbon bond of n-butane and the hydroxyl rotation of ethanol. Work through a local harmonic model and a periodic quantum calculation using the **same** potential.

## 1 · Reconstruct a real torsion scan

The [scan generator](https://github.com/Dilawars9/molecular-properties/blob/main/tools/thermal_structures.py) starts from an explicit-hydrogen structure, changes one dihedral, constrains it with a steep restraint and relaxes the remaining coordinates with MMFF94. It then evaluates the unrestrained energy on that geometry. The [scan archive](https://github.com/Dilawars9/molecular-properties/tree/main/molecules/thermochemistry) contains all optimized structures and achieved angles. The 72 target angles cover one turn without repeating the endpoint.

The measured coordinate is C–C–C–C in butane and C–C–O–H in ethanol. Use a uniform angle grid for the Hamiltonian. Energies here are force-field values in kcal/mol. Subtract a common minimum before converting to kJ/mol. The first geometry in each scan is the trans structure in Å.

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
scans = {
    "n-Butane": np.array([
        -5.0759733, -5.0104034, -4.8176231, -4.5092593, -4.1041643, -3.6276635,
        -3.1105388, -2.587706, -2.096453, -1.6740168, -1.354312, -1.1639335,
        -1.1181944, -1.2185055, -1.4521346, -1.7942476, -2.211158, -2.66386,
        -3.1118803, -3.5180101, -3.8533057, -4.0996345, -4.2478105, -4.2935802,
        -4.2351767, -4.0732618, -3.8119489, -3.4597779, -3.0302427, -2.5418796,
        -2.0180514, -1.4865514, -0.9790242, -0.5299617, -0.1746965, 0.0543921,
        0.1336823, 0.0543921, -0.1746965, -0.5299617, -0.9790242, -1.4865514,
        -2.0180514, -2.5418796, -3.0302427, -3.4597779, -3.8119489, -4.0732618,
        -4.2351767, -4.2935802, -4.2478105, -4.0996345, -3.8533057, -3.5180101,
        -3.1118803, -2.66386, -2.211158, -1.7942476, -1.4521346, -1.2185055,
        -1.1181944, -1.1639335, -1.354312, -1.6740168, -2.096453, -2.587706,
        -3.1105388, -3.6276635, -4.1041643, -4.5092593, -4.8176231, -5.0104034,
    ]),
    "Ethanol": np.array([
        -1.5170976, -1.4949034, -1.431704, -1.3297714, -1.1958307, -1.0381602,
        -0.8666876, -0.6924303, -0.5268083, -0.3808581, -0.2644035, -0.1852614,
        -0.1485801, -0.1564014, -0.2075056, -0.2975576, -0.4195152, -0.5642293,
        -0.7211531, -0.8790905, -1.026937, -1.1543895, -1.2526121, -1.3148342,
        -1.3368398, -1.3172866, -1.2577996, -1.162813, -1.0391843, -0.8956397,
        -0.7421237, -0.589113, -0.4469357, -0.3251208, -0.2318017, -0.1732002,
        -0.1532224, -0.1732002, -0.2318017, -0.3251208, -0.4469357, -0.589113,
        -0.7421237, -0.8956397, -1.0391843, -1.162813, -1.2577996, -1.3172866,
        -1.3368398, -1.3148342, -1.2526121, -1.1543895, -1.026937, -0.8790905,
        -0.7211531, -0.5642293, -0.4195152, -0.2975576, -0.2075056, -0.1564014,
        -0.1485801, -0.1852614, -0.2644035, -0.3808581, -0.5268083, -0.6924303,
        -0.8666876, -1.0381602, -1.1958307, -1.3297714, -1.431704, -1.4949029,
    ]),
}
minimum = {
    "n-Butane": [
        ("C",[1.91116745, -0.2582709, 0.11199172]),
        ("C",[0.58952436, 0.48361169, -0.0076536]),
        ("C",[-0.58952413, -0.48361233, -0.0920829]),
        ("C",[-1.91116693, 0.25827093, -0.21172821]),
        ("H",[2.74104838, 0.45288109, 0.17100527]),
        ("H",[2.07840941, -0.90427702, -0.7557953]),
        ("H",[1.93190206, -0.88006464, 1.01270868]),
        ("H",[0.46817273, 1.14425847, 0.85871794]),
        ("H",[0.61385218, 1.12017845, -0.89982575]),
        ("H",[-0.46817218, -1.1442594, -0.95845431]),
        ("H",[-0.61385274, -1.12017883, 0.80008949]),
        ("H",[-1.9319024, 0.88006301, -1.11244589]),
        ("H",[-2.74104849, -0.45288032, -0.27073793]),
        ("H",[-2.07840676, 0.90427932, 0.65605778]),
    ],
    "Ethanol": [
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
}


from scipy import constants as c
angles = np.arange(-180,180,5)
profiles = {n:4.184*(v-v.min()) for n,v in scans.items()}
def wells(v):
    return np.flatnonzero((v<np.roll(v,1))&(v<np.roll(v,-1)))
for name,v in profiles.items():
    idx = wells(v)
    check(v,np.roll(v[::-1],1),.0001)
    assert len(idx)==3 and idx[0]==0
    print(name,"minima / degrees",angles[idx],"relative energies / kJ mol⁻¹",v[idx])
```

```text
n-Butane minima / degrees [-180  -65   65] relative energies / kJ mol⁻¹ [0.        3.2735327 3.2735327]
Ethanol minima / degrees [-180  -60   60] relative energies / kJ mol⁻¹ [0.        0.7541986 0.7541986]
```

## 2 · Count the two gauche wells exactly once

For an equilibrium collection of distinct basins let $`G_i`$ include the intrabasin free energy of **one** representative. If $`g_i`$ equivalent copies exist, then

```math
Z=\sum_i g_i e^{-G_i/(RT)},\qquad
p_i=\frac{g_i e^{-G_i/(RT)}}{Z},\qquad
G=-RT\ln Z .
```

Subtract the lowest energy before exponentiating. The normalized weights are unchanged. For a first estimate suppose all intrabasin free energy corrections are equal. The trans family then has weight one, the combined gauche family weight two. Check the grouped calculation against three explicitly listed minima. We can also average an observable such as the central carbon dihedral cosine. For butane compare the terminal carbon distance in trans and gauche structures by reading the archived coordinates.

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

for name,v in profiles.items():
    idx = wells(v)
    explicit = conformer_populations(v[idx],[1,1,1],298.15)
    grouped = conformer_populations([0,v[idx[1:]].mean()],[1,2],298.15)
    check(grouped,[explicit[0],explicit[1:].sum()],1e-6)
    print(name,"trans, combined gauche",grouped,
          "mean cosine",explicit@np.cos(np.deg2rad(angles[idx])))
```

```text
n-Butane trans, combined gauche [0.6518954 0.3481046] mean cosine -0.5047800183404156
Ethanol trans, combined gauche [0.4039805 0.5960195] mean cosine -0.10597071264361468
```

## 3 · Estimate the inertia of a relative rotation

Let the two rigid fragments rotate by angles $`\phi_A,\phi_B`$ about a fixed common axis. The coordinate is $`\phi=\phi_A-\phi_B`$. With no net angular momentum about that axis, $`I_A\dot\phi_A+I_B\dot\phi_B=0`$. Eliminate the two velocities from the kinetic energy,

```math
T_{\rm kin}=\frac{I_A\dot\phi_A^2+I_B\dot\phi_B^2}{2}
=\frac{I_{\rm red}\dot\phi^2}{2},\qquad
I_{\rm red}=\frac{I_AI_B}{I_A+I_B}.
```

Compute $`I_A`$ by projecting the position of each atom perpendicular to the bond. An atom on the axis contributes zero whichever fragment receives it. The hydrogens have explicit indices in the stored data. Use the trans inertia for all angles. Full rovibrational coupling and a coordinate-dependent kinetic metric are beyond this approximation.

```python
left = {"n-Butane":[0,1,4,5,6,7,8],"Ethanol":[0,1,3,4,5,6,7]}
def reduced(name):
    names,xyz = zip(*minimum[name])
    r = np.array(xyz)-xyz[1]
    z = r[2]/np.linalg.norm(r[2])
    perp = r-np.outer(r@z,z)
    m = np.array([{"C":12.011,"O":15.999,"H":1.008}[s] for s in names])
    contributions = m*np.sum(perp**2,axis=1)
    a = contributions[left[name]].sum()
    b = contributions.sum()-a
    return a*b/(a+b)
inertias = {name:reduced(name) for name in scans}
print("reduced moments / u Å²",inertias)
```

```text
reduced moments / u Å² {'n-Butane': np.float64(18.752062224704005), 'Ethanol': np.float64(0.8516661969371807)}
```

## 4 · Quantize a periodic coordinate

The wavefunction and its derivative must be periodic. In the free basis $`\exp(im\phi)/\sqrt{2\pi}`$ with integer $m$, the kinetic energy is $`\hbar^2m^2/(2I_{\rm red})`$. In a grid basis with $N$ points,

```math
H_{jk}=\frac{1}{N}\sum_m \frac{\hbar^2m^2}{2I_{\rm red}}
e^{2\pi i m(j-k)/N}+V_j\delta_{jk}.
```

An inverse FFT gives the first column. Each column is a cyclic shift. Use an odd grid so every nonzero angular momentum has a partner. Interpolate the potential by periodic Fourier resampling. A denser grid improves the kinetic representation but cannot recover physical features absent from the original scan.

For levels $`E_n`$ relative to the potential minimum, $`F=-RT\ln\sum_n e^{-E_n/(RT)}`$ and $`S=(\sum_n p_n E_n-F)/T`$. These eigenvalues already contain torsional zero-point energy. Column-normalized grid eigenvectors give probabilities $`P_j=\sum_n p_n|U_{jn}|^2`$ with $`\sum_j P_j=1`$.

```python
def rotor_levels(scan,inertia,points=181):
    """Periodic Fourier grid. Uniform input energies in kJ/mol, inertia in u Å²."""
    from scipy import constants as c
    from scipy.signal import resample
    from scipy.linalg import eigh
    V = np.asarray(scan,dtype=float)
    if V.ndim!=1 or points<len(V) or points%2!=1 or inertia<=0:
        raise ValueError("Use a positive inertia and an odd grid covering the scan")
    m = np.rint(np.fft.fftfreq(points)*points)
    factor = c.hbar**2*c.N_A/(2*inertia*c.atomic_mass*1.e-20*1000)
    column = np.fft.ifft(factor*m**2).real
    j = np.arange(points)
    kinetic = column[(j[:,None]-j)%points]
    potential = resample(V,points)
    return eigh(kinetic+np.diag(potential),driver="evd")

def thermal_levels(levels,T):
    """Periodic energy spectrum in kJ/mol to free energy, entropy and occupations."""
    from scipy.constants import R
    from scipy.special import logsumexp
    e = np.asarray(levels)
    if T<=0 or e.ndim!=1 or e.size==0:
        raise ValueError("Use positive kelvin and a list of levels")
    rt = .001*R*T
    logq = logsumexp(-e/rt)
    prob = np.exp(-e/rt-logq)
    return -rt*logq,1000*(prob@e+rt*logq)/T,prob

for name,v in profiles.items():
    I = inertias[name]
    free,_ = rotor_levels(v*0,I)
    unit = c.hbar**2*c.N_A/(2*I*c.atomic_mass*1e-20*1000)
    check(free[:7],unit*np.array([0.,1,1,4,4,9,9]))
    coarse,_ = rotor_levels(v,I)
    fine,_ = rotor_levels(v,I,271)
    check(coarse[:8],fine[:8],1e-6)
    check(thermal_levels(coarse,600.)[0],thermal_levels(fine,600.)[0],1e-5)
    print(name,"lowest six periodic levels / kJ mol⁻¹",fine[:6])
```

```text
n-Butane lowest six periodic levels / kJ mol⁻¹ [0.6186225 1.8449003 3.0488361 3.8258001 3.8258001 4.2295624]
Ethanol lowest six periodic levels / kJ mol⁻¹ [1.5524419 2.2370112 2.2609962 4.2734092 4.6795748 5.0634562]
```

## 5 · Compare the harmonic and rotor entropy

Approximate each well by $`V_i+\kappa_i(\phi-\phi_i)^2/2`$. Take a periodic three-point curvature in **radians**. With $`\omega_i=\sqrt{\kappa_i/I_{\rm red}}`$ in SI and $`x_i=\hbar\omega_i/(k_BT)`$ the harmonic free energy in that well is

```math
F_i=V_i+RT[x_i/2+\ln(1-e^{-x_i})].
```

Combine three local partition functions by a log sum. The harmonic functions have infinite tails and eventually overlap. A one-well frequency floor of 150 inverse centimetres is a separate sensitivity estimate. The full-turn rotor counts the two gauche wells automatically. When replacing a harmonic coordinate in a molecular calculation remove its original free energy, including ZPE, before adding the rotor contribution.

```python
from scipy.special import logsumexp
def local_models(v,I,T):
    idx = wells(v)
    k = (np.roll(v,1)+np.roll(v,-1)-2*v)[idx]/np.deg2rad(5.)**2
    omega = np.sqrt(k*1000/c.N_A/(I*c.atomic_mass*1.e-20))
    wn = omega/(2*np.pi*c.c*100)
    rt = c.R*T/1000
    def harmonic(freq):
        x = c.h*c.c*100*freq/(c.k*T)
        return rt*(x/2+np.log(-np.expm1(-x)))
    local = v[idx]+harmonic(wn)
    return wn,local[0],harmonic(max(150.,wn[0])),-rt*logsumexp(-local/rt)
for name,v in profiles.items():
    I = inertias[name]
    E,U = rotor_levels(v,I)
    F,S,p = thermal_levels(E,298.15)
    check((U**2@p).sum(),1.)
    print(name,"local wavenumbers, trans, floor, three wells",local_models(v,I,298.15))
    print("rotor F / kJ mol⁻¹ and S / J mol⁻¹ K⁻¹",F,S)
    # Raising a barrier localizes the lowest state near its minimum.
    high,_ = rotor_levels(8*v,I,271)
    assert high[0]>E[0]>0 and thermal_levels(high,298.15)[0]>F
```

```text
n-Butane local wavenumbers, trans, floor, three wells (array([104.0616326,  92.7473222,  92.7473222]), np.float64(-1.6815628049455742), np.float64(-0.7472341232131247), np.float64(-2.8473339740786585))
rotor F / kJ mol⁻¹ and S / J mol⁻¹ K⁻¹ -2.937755274406909 22.8269629227975
Ethanol local wavenumbers, trans, floor, three wells (array([284.0863591, 274.880979 , 274.880979 ]), np.float64(0.9732185761879882), np.float64(0.9732185761879882), np.float64(-1.329936717538765))
rotor F / kJ mol⁻¹ and S / J mol⁻¹ K⁻¹ -1.8069498356235256 17.15778334834041
```

## 6 · A population is a choice of region

Define the trans sector by the two potential maxima on either side of the trans minimum. Keep that sector fixed when scaling the barrier to zero. For a free rotor the probability becomes uniform, so its sector probability equals the fraction of grid points in that sector. The colored band on the left is the thermal angular density per radian. Compare the quantum trans fraction with an energy-only discrete sum.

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

def rotor_view(system="n-Butane",temperature=300,barrier=1.):
    v,I = profiles[system],inertias[system]
    E,U = rotor_levels(barrier*v,I)
    phi = np.linspace(-180,180,len(E),endpoint=False)
    edge = angles[wells(-v)].max()
    region = abs(phi)>edge
    def population(t):
        F,S,p = thermal_levels(E,t)
        return U**2@p
    prob = population(temperature)
    if barrier==0:
        check(prob,1/len(E))
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    a.plot(np.r_[angles,180],barrier*np.r_[v,v[0]],color=ink)
    for level in E[:6]:
        a.axhline(level,color=gold,alpha=.55,lw=.8)
    a.set(title=f"{system} · first six levels",xlabel="Dihedral / degrees",ylabel="kJ mol⁻¹")
    twin = a.twinx()
    twin.fill_between(phi,0,prob*len(E)/(2*np.pi),color=teal,alpha=.22)
    twin.set_ylabel("Density / rad⁻¹",color=teal)
    grid = np.arange(100,601,10)
    b.plot(grid,[population(t)[region].sum() for t in grid],label="Periodic",color=teal)
    b.plot(grid,[conformer_populations(barrier*v[wells(v)],[1,1,1],t)[0] for t in grid],
           "--",color=coral,label="Three minima")
    b.scatter(temperature,prob[region].sum(),color=ink)
    b.set(title=f"Trans sector beyond ±{edge}°",xlabel="Temperature / K",ylabel="Fraction",ylim=(0,1))
    b.legend(frameon=False)
    show(fig)
rotor_view()
```

![Torsion scan, quantum levels and conformer populations at a selected temperature](figures/51-hindered-rotors-1.png)

At zero barrier a three-minimum model has lost its physical basis. Its result of one third simply reflects the number of labels.

```python
_ = widgets.interact(rotor_view,system=list(scans),temperature=(100,600,10),barrier=(0.,2.,.1))
```

**Extension.** Double the torsional grid resolution in the structure generator and change the initial conformer. Inspect hysteresis and curvature before refining the Fourier grid. To combine a separate conformer search with this coordinate, group structures connected by the included torsion first.

- [Marston and Balint-Kurti (1989)](https://doi.org/10.1063/1.456888) · Fourier grid Hamiltonian.
- [RDKit force-field API](https://www.rdkit.org/docs/source/rdkit.ForceField.rdForceField.html) · Inspect torsion constraints and energy evaluations.
- [PySCF thermochemistry](https://pyscf.org/_modules/pyscf/hessian/thermo.html) · Compare the alternative quasi-RRHO interpolation with replacing one explicit periodic coordinate.

[50 · Enthalpy, entropy, heat capacity and free energy](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [52 · Solvation and standard states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md)
