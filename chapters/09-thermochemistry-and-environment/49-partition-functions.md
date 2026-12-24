# 49 · Molecular partition functions

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/49-partition-functions.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/49-partition-functions.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [20 · Isotopes, rotations and mode tracking](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md)

A quantum calculation gives one electronic energy. A gas sample occupies many translational, rotational and vibrational levels. How does the second description emerge from the first? Build the molecular partition function of nitrogen and water at the same temperature and pressure. Identify the energy zero and the role of indistinguishable orientations before taking a derivative.

## 1 · Count states and choose an energy zero

For a dilute gas with separable motions write the energy of a molecule as $`E_{\rm el}+E_{\rm ZP}+\epsilon_t+\epsilon_r+\epsilon_v+\epsilon_e`$. The four small epsilons count excitation **above** the chosen ground level. The Boltzmann exponential turns sums of energies into products. Summing independently over the quantum labels gives

```math
q=e^{-\beta(E_{\rm el}+E_{\rm ZP})}q_t q_r q_v q_e,
\qquad \beta=1/(k_BT).
```

The displayed energies are per molecule. A constant shift affects the chemical potential but cancels in normalized populations. Separate out the two large constants and work in logarithms. A very negative electronic energy in a direct exponential can overflow.

Use RHF/cc-pVDZ stationary structures, unscaled harmonic frequencies and isotope-averaged masses. The [preparation script](https://github.com/Dilawars9/molecular-properties/blob/main/tools/gas_structures.py) minimizes the energy, builds a Cartesian Hessian and projects out translations and rotations. Coordinates below are bohr, masses are u, electronic energies are hartree and frequencies are inverse centimetres. We will recompute both Hessians to check that the supplied modes belong to these structures.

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
gas = {
    "N2": dict(sigma=2,energy=-108.955558787300,
        atoms=[
            ("N",[-0.0, 0.0, 0.02144753477]),
            ("N",[0.0, -0.0, 2.05725120225]),
        ],masses=[14.007, 14.007],
        freq=[2757.897799]),
    "H2O": dict(sigma=2,energy=-76.027053512765,
        atoms=[
            ("O",[-0.00080461849, -0.0001149455, 5.58805953463]),
            ("H",[0.01139377607, 0.0016276823, 3.79988065845]),
            ("H",[1.70906161577, 0.2441516594, 6.05112224462]),
        ],masses=[15.999, 1.008, 1.008],
        freq=[1775.6547961, 4113.4084081, 4211.7238804]),
}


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


def normal_modes(K, coords, masses, rtol=1e-9):
    """Return signed cm^-1, mass-normalized Cartesian columns and rigid basis."""
    from scipy import constants as c
    R,m,H = map(np.asarray,(coords,masses,K))
    if R.shape!=(m.size,3) or m.ndim!=1 or H.shape!=(R.size,R.size):
        raise ValueError("Use one mass per atom and a Cartesian square Hessian")
    if np.any(m<=0) or not np.isfinite(m).all() or not 0<rtol<1:
        raise ValueError("Positive finite masses and a relative rank threshold required")
    if not np.allclose(H,H.T,atol=1e-7,rtol=0):
        raise ValueError("Inspect the raw Cartesian asymmetry")
    r = R-np.average(R,axis=0,weights=m)
    trans = np.tile(np.eye(3),(len(m),1))
    rot = np.column_stack([np.cross(axis,r).ravel() for axis in np.eye(3)])
    root = np.repeat(np.sqrt(m),3)
    L = root[:,None]*np.column_stack((trans,rot))
    U,s,_ = np.linalg.svd(L,full_matrices=True)
    k = np.count_nonzero(s>rtol*s[0])
    Q,B = U[:,:k],U[:,k:]
    F = (.5*(H+H.T))/root[:,None]/root[None,:]
    values,V = np.linalg.eigh(B.T@F@B)
    modes = (B@V)/root[:,None]
    Eh = c.physical_constants["Hartree energy"][0]
    a0 = c.physical_constants["Bohr radius"][0]
    scale = np.sqrt(Eh/(c.atomic_mass*a0**2))/(2*np.pi*c.c*100)
    freq = np.sign(values)*np.sqrt(abs(values))*scale
    return freq,modes,Q

from scipy import constants as c
for name,item in gas.items():
    m = gto.M(atom=item["atoms"],unit="Bohr",basis="cc-pvdz",verbose=0)
    f = portable(scf.RHF(m)).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
    assert f.converged
    check(f.e_tot,item["energy"])
    H = f.Hessian().kernel().transpose(0,2,1,3).reshape(3*m.natm,-1)
    nu,L,Q = normal_modes(H,m.atom_coords(),item["masses"])
    check(nu,item["freq"],.002)
    print(name,"rigid directions",Q.shape[1],"vibrations / cm⁻¹",nu)
```

```text
N2 rigid directions 5 vibrations / cm⁻¹ [2757.8977991]
```

```text
H2O rigid directions 6 vibrations / cm⁻¹ [1775.6547961 4113.4084081 4211.7238804]
```

## 2 · Translation and the pressure convention

For a particle of mass $m$ in a rectangular box the dense momentum spectrum permits a phase-space integral. Each component contributes $`\int e^{-\beta p_x^2/(2m)}dp_x=\sqrt{2\pi m k_BT}`$. A phase-space cell has volume $h^3$. Thus

```math
q_t=\frac{V}{h^3}(2\pi m k_BT)^{3/2}=\frac{V}{\Lambda^3},
\qquad \Lambda=\frac{h}{\sqrt{2\pi m k_BT}} .
```

For $N$ indistinguishable molecules the canonical sum is $q^N/N!$. Apply Stirling's formula to $`-k_BT\ln Q_N`$ and differentiate with respect to $N$ at fixed $T,V$. The resulting chemical potential contains $V/N$, which for the ideal gas equals $`k_BT/p`$. This is the volume used in the code. Substituting a molar volume here would introduce an extra Avogadro factor.

## 3 · The missing rotational axis

Form the inertia tensor about the center of mass. If $`r_A`$ is a centered coordinate,

```math
I=\sum_A m_A[(r_A^\mathsf{T}r_A)1-r_A r_A^\mathsf{T}],
\qquad B_i=\frac{h}{8\pi^2 I_i},\qquad \theta_i=\frac{hB_i}{k_B}.
```

$`B_i`$ here is a frequency in Hz before conversion to GHz. In a linear molecule the moment along its axis vanishes. There is no independent rotation about that axis in the rigid model. For nitrogen the remaining moments coincide. The rotor levels are $hB J(J+1)$ with space degeneracy $2J+1$. Approximating the sum by an integral and changing variables to $J(J+1)$ gives $`T/\theta`$. Divide by two because interchanging the identical ends gives the same orientation.

Water has three finite moments. Integrating over all orientations gives $`8\pi^2`$. Integrating the three angular momenta gives $`\prod_i\sqrt{2\pi I_i k_BT}`$. Division by $h^3$ and the proper rotational symmetry number $`\sigma`$ yields the second expression,

```math
q_r^{\rm linear}=\frac{T}{\sigma\theta},\qquad
q_r^{\rm nonlinear}=\frac{\sqrt{\pi}}{\sigma}
\sqrt{\frac{T^3}{\theta_1\theta_2\theta_3}} .
```

For water a proper half-turn exchanges its hydrogens. Reflections do not increase $`\sigma`$. Both molecules have $`\sigma=2`$ for different geometric reasons.

```python
def inertia_constants(coords,masses):
    """Principal moments in u bohr² and finite-axis rotational constants in GHz."""
    from scipy import constants as c
    m = np.asarray(masses)
    R = np.asarray(coords)-np.average(coords,axis=0,weights=m)
    second = R.T@(m[:,None]*R)
    moments = np.linalg.eigvalsh(np.trace(second)*np.eye(3)-second)
    valid = moments>max(moments)*1e-10
    factor = c.h/(8*np.pi**2*c.atomic_mass*c.physical_constants["Bohr radius"][0]**2)
    B = np.full(3,np.nan)
    B[valid] = factor/moments[valid]*1e-9
    return moments,B

def parameters(item):
    mass = np.array(item["masses"])
    R = np.array([x for _,x in item["atoms"]])
    moments,B = inertia_constants(R,mass)
    return mass,B,np.array(item["freq"]),item["sigma"]


for name,item in gas.items():
    mass,B,wn,sigma = parameters(item)
    print(name,"B / GHz",B,"theta / K",c.h*B*1e9/c.k,"symmetry",sigma)
mass,B,wn,sigma = parameters(gas["N2"])
theta = c.h*B[1]*1e9/c.k
j = np.arange(501)
for T in [10.,100.,300.,1000.]:
    discrete = ((2*j+1)*np.exp(-theta*j*(j+1)/T)).sum()/sigma
    print(T,"discrete rotor, integral, relative error",discrete,T/(sigma*theta),
          T/(sigma*theta*discrete)-1)
```

```text
N2 B / GHz [       nan 62.1767498 62.1767498] theta / K [      nan 2.9840134 2.9840134] symmetry 2
H2O B / GHz [843.1792063 447.1024444 292.1745682] theta / K [40.4662197 21.4575331 14.0221677] symmetry 2
10.0 discrete rotor, integral, relative error 1.8528220271985587 1.6755957175561709 -0.09565209558219234
100.0 discrete rotor, integral, relative error 16.923624209533536 16.755957175561708 -0.009907277064056697
300.0 discrete rotor, integral, relative error 50.43487038013089 50.26787152668513 -0.0033111784007190392
1000.0 discrete rotor, integral, relative error 167.72633794597328 167.5595717556171 -0.0009942755109212387
```

The discrete sum uses the same classical symmetry divisor to isolate the integral approximation. A true low-temperature homonuclear partition requires nuclear-spin statistical weights and permitted rotational parities. Do not infer a cryogenic nitrogen entropy from this comparison.

## 4 · A geometric series per normal mode

The spacing $`hc\tilde\nu_i`$ gives $`x_i=100hc\tilde\nu_i/(k_BT)`$ for a numerical wavenumber in inverse centimetres and SI constants. Summing $`1+e^{-x_i}+e^{-2x_i}+\cdots`$ gives

```math
\ln q_v=-\sum_i\ln(1-e^{-x_i}),\qquad
E_{\rm ZP}=\frac12\sum_i 100hc\tilde\nu_i .
```

Use `expm1` when $`x_i`$ is small. For a very stiff oscillator $`q_i`$ approaches one. Its zero-point contribution survives. The electronic factor is $`\sum_j g_j\exp[-\beta(E_j-E_0)]`$. Keep just the nondegenerate singlet for both molecules. This assumes excited electronic levels are thermally inaccessible and omits nuclear-spin entropy.

```python
def gas_logs(masses,B,wn,sigma,T,p,degeneracy=1):
    """Single-particle log factors, excluding electronic energy and ZPE. SI, u, GHz and cm^-1."""
    from scipy import constants as c
    masses,B,wn = map(np.asarray,(masses,B,wn))
    if min(T,p,sigma,degeneracy)<=0 or np.any(masses<=0) or np.any(wn<=0):
        raise ValueError("Use positive T, pressure, masses, counts and frequencies")
    active = B[np.isfinite(B)]
    axes = len(active)
    if axes not in (2,3) or len(wn)!=3*len(masses)-3-axes or np.any(active<=0):
        raise ValueError("Check rotational axes and vibrational mode count")
    length = c.h/np.sqrt(2*np.pi*masses.sum()*c.atomic_mass*c.k*T)
    translation = np.log(c.k*T/(p*length**3))
    theta = c.h*active*1.e9/c.k
    rotation = .5*np.log(T/theta).sum()-np.log(sigma)
    if axes==3:
        rotation += .5*np.log(np.pi)
    x = c.h*c.c*100*wn/(c.k*T)
    vibration = -np.log(-np.expm1(-x)).sum()
    return np.array([translation,rotation,vibration,np.log(degeneracy)])

for name,item in gas.items():
    args = parameters(item)
    logs = gas_logs(*args,298.15,1.e5)
    print(name,"log factors t, r, v, e",logs)
    check(gas_logs(*args,298.15,2.e5)-logs,[-np.log(2),0.,0.,0.])
    doubled = gas_logs(*args,298.15,1.e5,degeneracy=2)
    check(doubled[-1]-logs[-1],np.log(2))
    axes = np.isfinite(args[1]).sum()
    change = gas_logs(*args,600.,1.e5)-gas_logs(*args,300.,1.e5)
    check(change[:2],np.log(2)*np.array([2.5,axes/2]))
    high = gas_logs(*args,2.e9,1.e5)-gas_logs(*args,1.e9,1.e5)
    check(high[2]/np.log(2),len(args[2]),1.e-5)
```

```text
N2 log factors t, r, v, e [15.5913408  3.9111804  0.0000017  0.       ]
H2O log factors t, r, v, e [14.9290914  3.7220214  0.00019    0.       ]
```

The billion-kelvin evaluation is a mathematical asymptote test. Real molecules dissociate long before this point. The translational slope at fixed pressure is $5/2$. At fixed volume the slope is $3/2$.

## 5 · Compare independently with ASE

Relative to the electronic minimum the molar Gibbs correction is $`E_{\rm ZP,m}-RT\sum_i\ln q_i`$ with the per-particle volume above. ASE's [IdealGasThermo](https://docs.ase-lib.org/_modules/ase/thermochemistry.html) instead assembles enthalpy and entropy. The [reference script](https://github.com/Dilawars9/molecular-properties/blob/main/tools/ase_reference.py) sets the potential energy to zero, specifies linearity and symmetry, and transfers our masses explicitly. Small differences reflect the physical constants used by the packages.

```python
ase_G = {"N2":[-31.85000512,-114.41710781],"H2O":[14.18036396,-68.16070819]}
for name,item in gas.items():
    args = parameters(item)
    zpe = .5*c.N_A*c.h*c.c*100*sum(item["freq"])
    for T,ref in zip((298.15,700.),ase_G[name]):
        pred = (zpe-c.R*T*gas_logs(*args,T,1.e5).sum())/1000
        check(pred,ref,.0005)
        print(name,T,"ZPE, calculated and ASE corrections / kJ mol⁻¹",zpe/1000,pred,ref)
```

```text
N2 298.15 ZPE, calculated and ASE corrections / kJ mol⁻¹ 16.49589210384457 -31.850024056286852 -31.85000512
N2 700.0 ZPE, calculated and ASE corrections / kJ mol⁻¹ 16.49589210384457 -114.41715809723983 -114.41710781
H2O 298.15 ZPE, calculated and ASE corrections / kJ mol⁻¹ 60.41612345892025 14.180345332166137 14.18036396
H2O 700.0 ZPE, calculated and ASE corrections / kJ mol⁻¹ 60.41612345892025 -68.16075880685929 -68.16070819
```

## 6 · Which motions are active?

The left panel gives contributions to the thermal free energy excluding ZPE. The right panel shows the probability of at least one quantum in each mode. Dividing the sum over positive occupations by the full geometric sum gives $`P(n_i\geq1)=e^{-x_i}`$.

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

def partition_view(system="H2O",temperature=400,bar=1.):
    args = parameters(gas[system])
    grid = np.linspace(100,1800,201)
    values = np.array([-c.R*t*gas_logs(*args,t,bar*1.e5)/1000 for t in grid])
    fig,(a,b) = plt.subplots(1,2,figsize=(9.2,3.6),layout="constrained")
    for y,label,col in zip(values.T,["Translation","Rotation","Vibration","Electronic"],[ink,teal,coral,gold]):
        a.plot(grid,y,label=label,color=col)
    theta = c.h*c.c*100*args[2]/c.k
    for z,v,col in zip(theta,args[2],[coral,teal,ink]):
        b.plot(grid,np.exp(-z/grid),label=f"{v:.0f} cm⁻¹",color=col)
    a.set(title=f"{system} at {bar:g} bar",ylabel="−RT ln q / kJ mol⁻¹")
    b.set(title="Excited vibrational fraction",ylabel="Probability")
    for ax in [a,b]:
        ax.axvline(temperature,ls=":",color=gold)
        ax.set_xlabel("Temperature / K")
        ax.legend(frameon=False,fontsize=8)
    show(fig)
partition_view()
```

![Ideal-gas partition contributions and vibrational activation with temperature](figures/49-partition-functions-1.png)

Move from one to ten bar. Explain why the vibrational panel stays fixed. Estimate which water mode first reaches a 10% excited fraction.

```python
_ = widgets.interact(partition_view,system=["H2O","N2"],temperature=(100,1800,50),bar=(.5,10.,.5))
```

**Extension.** Replace one nitrogen mass with an isotope. The symmetry number becomes one. Re-diagonalize the same electronic Hessian with the changed masses before comparing free energies. Separate the symmetry contribution from the inertia and ZPE changes.

- [PySCF harmonic analysis and thermochemistry](https://pyscf.org/_modules/pyscf/hessian/thermo.html) · Compare rotational classification and units of frequency.
- [ASE thermochemistry](https://docs.ase-lib.org/ase/thermochemistry/thermochemistry.html) · Inspect the required molecular geometry and electronic spin.
- [NIST computational thermochemistry](https://cccbdb.nist.gov/thermo.asp) · Review the statistical factors entering standard gas functions.

[48 · Franck–Condon envelopes and Duschinsky mixing](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [50 · Enthalpy, entropy, heat capacity and free energy](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/50-thermochemistry.md)
