# 32 · From molecular response to refractive index

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/32-refractive-index.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/32-refractive-index.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

**How can an isolated-molecule calculation predict what happens to a beam in a gas cell?** Compute atomic and molecular response at the beam wavelength. Then add the information the electronic structure calculation cannot supply by itself, namely how many particles occupy a cubic metre and how those particles see one another's polarization.

## 1 · Start with the dynamic molecular tensor

Use isolated Ne, Ar and N₂ with clamped nuclei. The electric field oscillates at angular frequency $`\omega=2\pi c/\lambda_0`$, where $`\lambda_0`$ is the vacuum wavelength. The photon energy used by Chapter 31 in atomic units is $`hc/(\lambda_0 E_h)`$. Using the in-medium wavelength here would insert the unknown index into the input.

For a randomly oriented gas with negligible alignment, averaging a unit lab direction $u$ gives $`\langle u_i u_j\rangle=\delta_{ij}/3`$. Thus the response along the field is $`\bar\alpha=\mathrm{Tr}(\alpha)/3`$. For a linear molecule the two perpendicular components enter twice. An atom in a closed spherical shell gives the same result along all three axes.

Reconstruct the complete TDHF spectrum with the two integral blocks of Chapter 31. Check the static inverse-energy sum, symmetry and separation from the lowest pole. Diffuse functions matter when the electronic distribution must extend beyond the valence region.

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
def closed(atoms,basis="6-31g"):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f

from scipy import constants as const
Eh = const.physical_constants["Hartree energy"][0]
eV = Eh/const.e
hc = const.h*const.c*1e9/Eh  # hartree nm

def ethylene():
    atoms = []
    for s in (-1.,1.):
        atoms.append(("C",[0.,0.,s*.669]))
        for t in (-1.,1.):
            atoms.append(("H",[t*.923,0.,s*1.236]))
    return atoms


def orbital_space(mf):
    """Occupied and virtual columns with positive gaps in occupied-major order."""
    occ = mf.mo_occ == 2
    vir = mf.mo_occ == 0
    if not np.all(occ | vir) or not occ.any() or not vir.any() or np.iscomplexobj(mf.mo_coeff):
        raise ValueError("Require real closed-shell orbitals and empty virtuals")
    gaps = mf.mo_energy[vir][None,:]-mf.mo_energy[occ][:,None]
    if np.min(gaps) <= 1e-9:
        raise ValueError("Check orbital ordering or degeneracy")
    return mf.mo_coeff[:,occ],mf.mo_coeff[:,vir],gaps

def pair_vectors(occupied, virtual, operators):
    """One column per real AO operator, flattened in i,a order."""
    block = np.einsum("pi,xpq,qa->iax",occupied,operators,virtual,optimize=True)
    return block.reshape(-1,len(operators))

def optical_blocks(mf):
    """All-electron real singlet TDHF matrices and position pairs, index i*nv+a."""
    from pyscf import ao2mo, scf
    if not isinstance(mf,scf.hf.RHF) or hasattr(mf,"xc") or mf.mol.has_ecp():
        raise ValueError("Use a real all-electron RHF reference")
    O,V,gaps = orbital_space(mf)
    no,nv = gaps.shape
    J = ao2mo.general(mf.mol,(O,V,O,V),compact=False).reshape(no,nv,no,nv)
    K = ao2mo.general(mf.mol,(O,O,V,V),compact=False).reshape(no,no,nv,nv)
    n = gaps.size
    A = np.diag(gaps.ravel())+(2*J-K.transpose(0,2,1,3)).reshape(n,n)
    B = (2*J-J.transpose(2,1,0,3)).reshape(n,n)
    return A,B,pair_vectors(O,V,mf.mol.intor("int1e_r",comp=3))

def paired_modes(A,B):
    """Positive TDHF frequencies and columns P=X+Y, Q=X-Y with P.T@Q=I."""
    from scipy.linalg import eigh
    if not (np.allclose(A,A.T) and np.allclose(B,B.T)):
        raise ValueError("Expected symmetric real singlet blocks")
    L = np.linalg.cholesky(A-B)
    w2,Z = eigh(L.T@(A+B)@L,driver="evd")
    if w2[0]<=1e-12:
        raise ValueError("Inspect the stability of this reference")
    w = np.sqrt(w2)
    P = (L@Z)/np.sqrt(w)
    Q = ((A+B)@P)/w
    return w,P,Q

def spectral_alpha(w,dipoles,z):
    """Sum over positive roots including each negative-frequency partner."""
    z = np.asarray(z)
    if np.any(np.isclose(abs(z.real[...,None]),w,atol=1e-10,rtol=0)
              & (z.imag[...,None]==0)):
        raise ValueError("Undamped pole. Change frequency or supply physical damping")
    weights = 2*w/(w**2-z[...,None]**2)
    return np.einsum("...n,ni,nj->...ij",weights,dipoles,dipoles.conj(),optimize=True)

def mode_table(f):
    A,B,d = optical_blocks(f)
    w,P,Q = paired_modes(A,B)
    return w,np.sqrt(2)*P.T@d


geometries = {"Ne":"Ne 0 0 0","Ar":"Ar 0 0 0","N₂":"N 0 0 -.54885; N 0 0 .54885"}
tables = {}
for name,atoms in geometries.items():
    f = closed(atoms,"aug-cc-pvdz")
    w,t = mode_table(f)
    assert hc/470<w[0]
    T = spectral_alpha(w,t,hc/632.8)
    check(T,T.T)
    check(T,np.diag(T.diagonal()),1e-6)
    check(T[0,0],T[1,1],1e-6)
    if name!="N₂":
        check(T[1,1],T[2,2],1e-6)
    A,B,d = optical_blocks(f)
    check(spectral_alpha(w,t,0.),4*d.T@np.linalg.solve(A+B,d))
    tables[name] = w,t
    print(name,"first excitation / eV",w[0]*eV,"632.8 nm diagonal / au",T.diagonal())

def mean_alpha(name,nm):
    w,t = tables[name]
    omega = hc/np.asarray(nm)
    if np.any(omega>=min(w)):
        raise ValueError("Use the transparent region below the first root")
    return np.trace(spectral_alpha(w,t,omega),axis1=-2,axis2=-1)/3
```

```text
Ne first excitation / eV 20.76821649686826 632.8 nm diagonal / au [1.8384292 1.8384292 1.8384292]
Ar first excitation / eV 13.361477887628455 632.8 nm diagonal / au [9.6577479 9.6577479 9.6577479]
```

```text
N₂ first excitation / eV 7.965754867655158 632.8 nm diagonal / au [ 9.6099137  9.6099137 15.0873395]
```

## 2 · Obtain the local field and solve for the index

Imagine a spherical cavity centered on the molecule, cut out of a homogeneous medium polarized along z. Its inner surface has bound charge density $`-P\cos\theta`$. The z component of the Coulomb field at the center supplies another factor $`-\cos\theta`$. Radius cancels between surface area and inverse-square field. Since $`\int\cos^2\theta\,d\Omega=4\pi/3`$, the cavity adds $`P/(3\epsilon_0)`$ to the macroscopic electric field. Treat discrete neighbors as having no further average contribution in this dilute isotropic model.

Let $N$ be number density and $P$ the dipole per unit volume. Linear response implies

```math
P=N\bar\alpha_\mathrm{SI}\left(E+\frac{P}{3\epsilon_0}\right),\qquad
P=\epsilon_0(\epsilon_r-1)E.
```

Eliminate $P/E$. For a transparent nonmagnetic gas $`n^2\simeq\epsilon_r`$ and the Lorentz–Lorenz relation becomes

```math
x=\frac{n^2-1}{n^2+2}=\frac{N\bar\alpha_\mathrm{SI}}{3\epsilon_0},
\qquad n=\sqrt{\frac{1+2x}{1-x}}.
```

## 3 · Track the factors of four pi

One atomic unit of SI polarizability is $`e^2a_0^2/E_h=4\pi\epsilon_0 a_0^3`$. A tabulated polarizability **volume** divides the SI coefficient by $`4\pi\epsilon_0`$. Thus

```math
\alpha_\mathrm{vol}=a_0^3\bar\alpha_\mathrm{au},\qquad
x=\frac{4\pi}{3}N\alpha_\mathrm{vol},\qquad N=\frac{p}{k_B T}.
```

The last equality assumes ideal-gas behavior. Pressure is absolute in Pa and temperature is in kelvin. Compute through both unit conventions. Expand the square root to obtain $n-1=3x/2+3x^2/8+O(x^3)$. At low pressure the leading term is $`2\pi N\alpha_\mathrm{vol}`$.

```python
def gas_index(alpha_au,pressure_pa,temperature):
    """Ideal number density and Lorentz local field, real transparent branch."""
    from scipy import constants as c
    a0 = c.physical_constants["Bohr radius"][0]
    p,a = np.asarray(pressure_pa),np.asarray(alpha_au)
    if np.iscomplexobj(a) or np.any(p<0) or temperature<=0:
        raise ValueError("Require real response, nonnegative Pa and positive K")
    x = 4*np.pi*a0**3*p*a/(3*c.k*temperature)
    if np.any((x>=1)|(x<=-.5)):
        raise ValueError("Outside the transparent branch")
    return np.sqrt((1+2*x)/(1-x))

a0 = const.physical_constants["Bohr radius"][0]
atm = const.atm
T0 = 288.15
for name in tables:
    a = mean_alpha(name,632.8)
    vol = a*a0**3
    SI = a*const.e**2*a0**2/Eh
    check(SI/(4*np.pi*const.epsilon_0*vol),1.,1e-8)
    check(gas_index(a,0,T0),1.)
    index = gas_index(a,atm,T0)
    recovered = (index**2-1)/(index**2+2)*3*const.epsilon_0*const.k*T0/atm
    check(recovered/SI,1.,1e-8)
    p = atm*.01
    dilute = 2*np.pi*p*vol/(const.k*T0)
    check((gas_index(a,p,T0)-1)/dilute,1.,1e-6)
    print(name,"volume / Å³",vol*1e30,"n",index,"refractivity / ppm",1e6*(index-1))
```

```text
Ne volume / Å³ 0.2724271029588852 n 1.0000435961403469 refractivity / ppm 43.596140346879864
Ar volume / Å³ 1.4311305898179185 n 1.0002290289710254 refractivity / ppm 229.02897102539123
N₂ volume / Å³ 1.6945992043894484 n 1.0002711947073815 refractivity / ppm 271.19470738146134
```

## 4 · A comparison requires a thermodynamic state

Use dispersion fits from [Peck and Fisher for Ar](https://refractiveindex.info/?book=Ar&page=Peck-0C&shelf=main) at 273.15 K and [Peck and Khanna for N₂](https://refractiveindex.info/?book=N2&page=Peck-15C&shelf=main) at 288.15 K. Both reference pressures are 101325 Pa. In these fits wavelength is in **micrometres**. Restrict the comparison to 500–800 nm. The [Cuthbertson neon entry](https://refractiveindex.info/?book=Ne&page=Cuthbertson&shelf=main) flags incomplete original state information, so neon stays a prediction here.

Report residuals in parts per million of index and as a fraction of the small refractivity. Relative errors using the entire index can hide a poor microscopic model. Gas nonideality, neglected correlation, basis size and thermal nuclear motion remain even with matched nominal conditions.

```python
fits = {"Ar":(273.15,6.7867e-5,.030182943),
        "N₂":(288.15,6.497378e-5,.030738649)}
def matched(name,nm):
    T,a,b = fits[name]
    actual = a+b/(144.-(np.asarray(nm)*.001)**-2)
    prediction = gas_index(mean_alpha(name,nm),atm,T)-1
    return prediction,actual
for name in fits:
    nm = np.array([500.,589.3,632.8,800.])
    pred,obs = matched(name,nm)
    print(name,"nm, model and fit in ppm, relative error in %")
    print(np.c_[nm,pred*1e6,obs*1e6,100*(pred/obs-1)].round(4))
```

```text
Ar nm, model and fit in ppm, relative error in %
[[500.     243.03   283.4594 -14.2629]
 [589.3    241.9663 281.7477 -14.1195]
 [632.8    241.6066 281.1699 -14.071 ]
 [800.     240.7336 279.7701 -13.9531]]
N₂ nm, model and fit in ppm, relative error in %
[[500.     273.1723 284.5356  -3.9936]
 [589.3    271.6942 282.7923  -3.9245]
 [632.8    271.1947 282.2039  -3.9011]
 [800.     269.9836 280.7782  -3.8446]]
```

## 5 · Translate the difference into an interferometer signal

Replacing vacuum by a uniform gas over path length $L$ changes the phase by $`2\pi(n-1)L/\lambda_0`$. The corresponding fringe count is that phase divided by $`2\pi`$. Use a 10 cm single pass. The plot uses the same 288.15 K for all three predicted curves. The separate table above retains the experimental temperatures.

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

def index_view(gas="Ar",nm=633,pressure=1.):
    grid = np.linspace(500.,800.,181)
    pr = np.linspace(0.,1.5,120)
    y = gas_index(mean_alpha(gas,grid),pressure*atm,T0)-1
    fixed = mean_alpha(gas,nm)
    fringe = (gas_index(fixed,pr*atm,T0)-1)*.1/(nm*1e-9)
    n = gas_index(fixed,pressure*atm,T0)
    k = (n-1)*.1/(nm*1e-9)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.6),layout="constrained")
    a.plot(grid,y*1e6,color=ink)
    a.scatter(nm,(n-1)*1e6,color=coral,s=55,zorder=3)
    a.ticklabel_format(useOffset=False,axis="y")
    a.set(xlabel="Vacuum wavelength / nm",ylabel="(n − 1) × 10⁶",title=f"{gas}   ·   {pressure:.2f} atm")
    b.plot(pr,fringe,color=teal)
    b.scatter(pressure,k,color=coral,s=55,zorder=3)
    b.set(xlabel="Pressure / atm",ylabel="Fringes over 10 cm",title=f"{nm} nm   ·   {k:.2f} cycles")
    show(fig)
index_view()
```

![Gas refractivity as a function of wavelength and pressure](figures/32-refractive-index-1.png)

Take pressure to zero. All three gases must meet the vacuum limit even though their molecular polarizabilities remain finite.

```python
_ = widgets.interact(index_view,gas=["Ar","Ne","N₂"],nm=(500,800,1),pressure=(0.,1.5,.05))
```

**Exercise.** Replace $`\bar\alpha(\omega)`$ by its static limit while keeping pressure fixed. Compare the resulting fringe error with a 1 K temperature change. Which approximation dominates for each gas? If you extend the pressure sweep, investigate a compressibility factor and refractivity virial coefficients before interpreting the change.

**Sources.** [Peck and Fisher, dispersion of argon](https://doi.org/10.1364/JOSA.54.001362), [Peck and Khanna, dispersion of nitrogen](https://doi.org/10.1364/JOSA.56.001059), [NIST experimental polarizabilities](https://cccbdb.nist.gov/pollistx.asp) and the [refractiveindex.info database](https://doi.org/10.1038/s41597-023-02898-2). Distinguish a static tabulated polarizability from an optical dispersion measurement.

[31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [33 · First hyperpolarizability and second-harmonic generation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md)
