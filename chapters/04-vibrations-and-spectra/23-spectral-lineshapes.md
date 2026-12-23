# 23 · From sticks to measured spectra

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/23-spectral-lineshapes.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/23-spectral-lineshapes.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [21 · Infrared intensities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [22 · Raman activities and polarization](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/22-raman-activities.md)

**Can a peak become half as high without losing any intensity?** Start with calculated integrated intensities, choose an instrumental response, and change the horizontal coordinate. Each operation changes what a point on a plot means. Use an area budget to catch errors that a visually plausible spectrum can hide.

## 1 · Generate two stick spectra

We model isolated molecules at their own electronic minima. Use RHF/6-31G for water. To keep the full ten-atom acetone Hessian and response inexpensive use RHF/STO-3G there. This minimal basis makes the danger of assigning a vibration from frequency alone especially clear.

The acetone builder places trigonal neighbors around the carbonyl carbon. Each methyl hydrogen points one third of the way along the outward methyl axis with transverse magnitude $`\sqrt{8}/3`$, giving tetrahedral angles. BFGS relaxes all Cartesian components using analytic gradients. Check the final force and the signs of **all** internal curvatures, since symmetric starting structures can trap a stationary saddle. Reuse the mass projection and atomic polar tensor from Chapters 19 and 21.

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
from scipy.optimize import root
from pyscf.hessian import thermo
from scipy import constants as const
def electronic(labels,R,basis="6-31g"):
    m = gto.M(atom=list(zip(labels,R)),unit="Bohr",basis=basis,verbose=0)
    mf = portable(scf.RHF(m))
    mf.conv_tol,mf.conv_tol_grad,mf.conv_tol_cpscf = 1e-12,1e-8,1e-10
    mf.kernel()
    assert mf.converged
    return mf

def equilibrium(name):
    water_case = name=="H₂O"
    labels = ["O","H","H"] if water_case else ["C","O","O"]
    def build(p):
        z = p[-1]
        x = p[0] if water_case else 0.
        return electronic(labels,[[0.,0.,0.],[x,0.,z],[-x,0.,z if water_case else -z]])
    def residual(p):
        g = build(p).nuc_grad_method().kernel()
        return g[1,[0,2]] if water_case else g[1,[2]]
    start = [1.48375,1.00939] if water_case else [2.19399]
    sol = root(residual,start,options={"eps":1e-9,"xtol":1e-8})
    mf = build(sol.x)
    check(mf.nuc_grad_method().kernel(),0,2e-6)
    return mf

mass_table = {"H":1.00782503223,"D":2.01410177812,"C":12.,"O":15.99491461957}
def unpack(mf):
    m = mf.mol
    symbols = [m.atom_symbol(a) for a in range(m.natm)]
    masses = np.array([mass_table[s] for s in symbols])
    raw = mf.Hessian().kernel()
    K = raw.transpose(0,2,1,3).reshape(3*m.natm,-1)
    return symbols,m.atom_coords(),masses,K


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

def atomic_polar_tensor(mf):
    m = mf.mol
    C,occ,eps = mf.mo_coeff,mf.mo_occ,mf.mo_energy
    O = C[:,occ>0]
    D = mf.make_rdm1()
    r = m.intor("int1e_r",comp=3)
    ket = m.intor("int1e_irp",comp=9).reshape(3,3,m.nao,m.nao)
    h = mf.Hessian()
    dO,_ = h.solve_mo1(eps,C,occ,h.make_h1(C,occ))
    nuclei = np.einsum("A,ik->iAk",m.atom_charges(),np.eye(3))
    orbitals,basis = np.zeros_like(nuclei),np.zeros_like(nuclei)
    for A,(_,_,p,q) in enumerate(m.aoslice_by_atom()):
        half = dO[A]@O.T
        dD = 2*(half+half.swapaxes(1,2))
        orbitals[:,A] = -np.einsum("ipq,kqp->ik",r,dD)
        basis[:,A] = 2*np.einsum("ikpq,pq->ik",ket[:,:,:,p:q],D[:,p:q])
    return nuclei,orbitals,basis


def ir_strengths(apt,modes):
    """Cartesian dipole gradients in e and modes in u^-1/2, output km/mol."""
    from scipy import constants as c
    slope = np.asarray(apt).reshape(3,-1)@modes
    factor = c.Avogadro*c.e**2/(12*c.epsilon_0*c.c**2*c.atomic_mass*1000)
    return slope,factor*np.sum(slope**2,axis=0)

from scipy.optimize import minimize
from pyscf.data.nist import BOHR
def acetone():
    labels = ["O","C"]
    xyz = [[0.,0.,1.21],[0.,0.,0.]]
    for side in (1.,-1.):
        axis = np.array([side*np.sin(np.pi/3),0.,-.5])
        carbon = 1.51*axis
        transverse = np.array([side*.5,0.,np.sin(np.pi/3)])
        xyz.append(carbon)
        labels.append("C")
        for t in np.arange(3)*2*np.pi/3:
            ring = np.cos(t)*transverse+np.sin(t)*np.array([0.,1.,0.])
            xyz.append(carbon+1.09*(axis+np.sqrt(8)*ring)/3)
            labels.append("H")
    def energy_gradient(x):
        f = electronic(labels,x.reshape(-1,3),"sto-3g")
        return f.e_tot,f.nuc_grad_method().kernel().ravel()
    opt = minimize(energy_gradient,np.ravel(xyz)/BOHR,jac=True,method="BFGS",
                   options={"gtol":2e-6,"maxiter":80})
    print("Acetone steps and maximum gradient",opt.nit,max(abs(opt.jac)))
    assert max(abs(opt.jac))<5e-6
    return electronic(labels,opt.x.reshape(-1,3),"sto-3g")


sticks = {}
for name,mf in [("Water",equilibrium("H₂O")),("Acetone",acetone())]:
    labels,R,m,K = unpack(mf)
    nu,D,_ = normal_modes(K,R,m)
    assert len(nu)==R.size-6 and min(nu)>0
    T = sum(atomic_polar_tensor(mf))
    check(T.sum(axis=1),0.,1e-5)
    slopes,areas = ir_strengths(T,D)
    sticks[name] = nu,areas
    print(name,"mode, cm⁻¹, km/mol")
    print(np.column_stack([np.arange(len(nu)),nu,areas]).round(3))
```

```text
Acetone steps and maximum gradient 22 1.5147880535471003e-06
Water mode, cm⁻¹, km/mol
[[   0.    1737.009  123.055]
 [   1.    3988.502    2.955]
 [   2.    4145.433   54.307]]
```

```text
Acetone mode, cm⁻¹, km/mol
[[   0.     117.251    0.   ]
 [   1.     163.239    0.016]
 [   2.     394.659    0.469]
 [   3.     531.26     0.487]
 [   4.     557.495   14.413]
 [   5.     905.886    0.106]
 [   6.    1100.999    0.   ]
 [   7.    1103.404    0.002]
 [   8.    1264.137    1.309]
 [   9.    1300.155    4.176]
 [  10.    1432.826   78.527]
 [  11.    1706.267    7.103]
 [  12.    1706.443    0.265]
 [  13.    1806.386    0.   ]
 [  14.    1810.782    7.7  ]
 [  15.    1810.895    0.001]
 [  16.    1814.501    8.025]
 [  17.    2130.145   32.109]
 [  18.    3565.063    0.552]
 [  19.    3566.453    0.051]
 [  20.    3741.307    0.   ]
 [  21.    3743.3      0.045]
 [  22.    3762.156    0.   ]
 [  23.    3763.818    0.06 ]]
```

## 2 · Assign a band from the motion

Differentiate the C=O length $`r=|\mathbf R_O-\mathbf R_C|`$ along each mode. With the unit bond vector pointing from C to O,

```math
\frac{\partial r}{\partial q_s}=\hat r\cdot(D_{O,s}-D_{C,s}).
```

A uniform translation cancels. The largest absolute slope identifies the mode with the largest carbonyl length response per mass-normalized amplitude. This local diagnostic is useful even when a normal mode contains other motions. It does not partition its energy.

```python
axis = R[0]-R[1]
axis /= np.linalg.norm(axis)
stretch = axis@(D[:3]-D[3:6])
idx = np.argmax(abs(stretch))
for j in np.argsort(abs(stretch))[-3:][::-1]:
    print("mode, cm⁻¹, absolute slope, km/mol",j,nu[j],abs(stretch[j]),areas[j])
print("raw harmonic minus gas fundamental / cm⁻¹",nu[idx]-1731)
```

```text
mode, cm⁻¹, absolute slope, km/mol 17 2130.1450431571857 0.37360784094868615 32.10948807136287
mode, cm⁻¹, absolute slope, km/mol 8 1264.1368854221455 0.061440448294800096 1.3091996935075199
mode, cm⁻¹, absolute slope, km/mol 14 1810.78195915504 0.03944018511523478 7.69992836528237
raw harmonic minus gas fundamental / cm⁻¹ 399.1450431571857
```

The [NIST acetone gas-phase table](https://cccbdb.nist.gov/exp2x.asp?casno=67641&charge=0) places the fundamental near 1731 cm⁻¹. The raw calculation puts the stretch around 2130 cm⁻¹. The profiles below retain **scale factor 1**. A narrower instrument cannot repair an inadequate electronic model or recover missing anharmonicity.

## 3 · Normalize the kernels

For sticks of area $`A_s`$ at $`\tilde\nu_s`$, write $`y(x)=\sum_s A_s L(x-\tilde\nu_s)`$. With $`z=x-\tilde\nu_s`$, the Gaussian and Lorentzian choices are

```math
G(z)=\frac{\exp[-z^2/(2\sigma^2)]}{\sigma\sqrt{2\pi}},\qquad
L(z)=\frac{\gamma}{\pi(z^2+\gamma^2)}.
```

The Gaussian integral and the limits of $`\arctan(z/\gamma)/\pi`$ both give unit area over the real line. Solving for half maximum gives full widths $`w_G=\sqrt{8\ln 2}\sigma`$ and $`w_L=2\gamma`$. Thus doubling the intrinsic width alone halves the central height for an isolated peak.

A normalized Gaussian instrument with FWHM $`w_I`$ convolves each line. Completing the square in the product of two Gaussians adds their variances, giving an effective FWHM $`\sqrt{w_G^2+w_I^2}`$. A Lorentzian convolved with a Gaussian yields a Voigt function. We use SciPy's special function for that convolution and test it against direct quadrature. These are illustrative widths in cm⁻¹. Pressure, rotational structure, solvent, baseline and specific instrument optics require additional inputs.

```python
def band_profile(grid,centers,areas,shape,width,resolution=0.):
    """Area density. Intrinsic and instrument widths are FWHM in cm^-1."""
    from scipy.special import voigt_profile
    x,nu,A = map(np.asarray,(grid,centers,areas))
    if nu.ndim!=1 or x.ndim!=1 or nu.shape!=A.shape or width<=0 or resolution<0:
        raise ValueError("Check dimensions and FWHM")
    d = x[:,None]-nu
    f = np.sqrt(8*np.log(2))
    if shape=="Gaussian":
        sigma = np.hypot(width,resolution)/f
        profiles = np.exp(-.5*(d/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    elif shape=="Lorentzian":
        gamma = width/2
        if resolution==0:
            profiles = gamma/(np.pi*(d*d+gamma**2))
        else:
            profiles = voigt_profile(d,resolution/f,gamma)
    else:
        raise ValueError("Choose Gaussian or Lorentzian")
    return profiles@A

def wavelength_density(wavenumber,density):
    """Increasing inverse cm to increasing micrometres, conserving area."""
    nu,y = map(np.asarray,(wavenumber,density))
    if nu.ndim!=1 or y.shape!=nu.shape or np.any(nu<=0) or np.any(np.diff(nu)<=0):
        raise ValueError("Require increasing positive wavenumbers and matched samples")
    return (1e4/nu)[::-1],(y*nu**2/1e4)[::-1]

from scipy.integrate import trapezoid, quad
x = np.arange(30.,6000.01,.25)
def broaden(x,shape,w,r):
    return band_profile(x,[0.],[1.],shape,w,r)
for kind in ("Gaussian","Lorentzian"):
    y = broaden(np.array([0.,6.]),kind,12.,0.)
    check(y[1],y[0]/2)
    check(broaden(np.zeros(1),kind,24.,0.)[0],y[0]/2)
def integrand(t):
    z = np.array([t])
    return (broaden(z,"Gaussian",8.,0.)*broaden(5-z,"Lorentzian",12.,0.))[0]
check(quad(integrand,-np.inf,np.inf)[0],broaden(np.array([5.]),"Lorentzian",12.,8.)[0])
for name,(nu,A) in sticks.items():
    for kind in ("Gaussian","Lorentzian"):
        y = band_profile(x,nu,A,kind,18,8)
        area = trapezoid(y,x)
        lam,yl = wavelength_density(x,y)
        print(name,kind,"sticks, window, transformed window",A.sum(),area,trapezoid(yl,lam))
        check(trapezoid(yl,lam)/area,1.,2e-5)
        if kind=="Gaussian":
            check(area/A.sum(),1.,1e-7)
        else:
            assert area<A.sum()
```

```text
Water Gaussian sticks, window, transformed window 180.31749089417352 180.31749089417355 180.3174936525114
Water Lorentzian sticks, window, transformed window 180.31749089417352 179.900239750087 179.90024266648342
Acetone Gaussian sticks, window, transformed window 155.41644220142368 155.4164422014237 155.41644894304386
Acetone Lorentzian sticks, window, transformed window 155.41644220142368 154.97492933493848 154.97493648996107
```

## 4 · Two ways to lose area

The long tails of a Lorentzian extend beyond our finite window. For a line centered at $`x_0`$, integrating between $a,b$ retains a fraction

```math
f=\frac{\arctan((b-x_0)/\gamma)-\arctan((a-x_0)/\gamma)}{\pi}.
```

A different loss occurs when relabeling sample points without transforming the **density of area**. In micrometres $`\lambda=10^4/x`$, and $`|dx/d\lambda|=x^2/10^4`$. The area element is $`y_x|dx|=y_\lambda|d\lambda|`$. Reverse both arrays to integrate along increasing wavelength, keeping their nonuniform spacing. Simply plotting a dimensionless transmittance against a different coordinate would not require this amplitude transformation.

```python
nu,A = sticks["Acetone"]
frac = (np.arctan((x[-1]-nu)/9)-np.arctan((x[0]-nu)/9))/np.pi
raw = band_profile(x,nu,A,"Lorentzian",18,0)
check(trapezoid(raw,x)/np.dot(frac,A),1.,1e-6)
lam,correct = wavelength_density(x,raw)
print("finite-window loss / km mol⁻¹",A.sum()-frac@A)
print("naively relabeled integral",trapezoid(raw[::-1],lam))
print("with Jacobian",trapezoid(correct,lam))
```

```text
finite-window loss / km mol⁻¹ 0.4415075925587928
naively relabeled integral 1.2003398419488651
with Jacobian 154.97494175862587
```

## 5 · Which population belongs in an absorption spectrum?

For a harmonic ladder let $`r=\exp[-hc\tilde\nu/(k_BT)]`$ and $`p_v=(1-r)r^v`$. Net absorption subtracts stimulated emission. The squared matrix element grows as $v+1$, giving the weight

```math
w_v=(v+1)(p_v-p_{v+1})=(v+1)(1-r)^2r^v.
```

Differentiating the geometric series gives $`\sum_v w_v=1`$. All transitions coincide for a harmonic oscillator with a linear dipole. Only the contribution originating at $v=0$, namely $(1-r)^2$, falls with temperature. Contrast the creation factor in Chapter 22. Anharmonicity can separate the hot bands. The orange overlay isolates the ground-level contribution **for each mode**, with all spectator populations summed.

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

def ground(nu,T):
    return (-np.expm1(-const.h*const.c*100*nu/(const.k*T)))**2
v = np.arange(250)
r = np.exp(-const.h*const.c*100*min(nu)/(const.k*450))
check(np.sum((v+1)*(1-r)**2*r**v),1.)

def spectrum_view(molecule="Water",shape="Gaussian",width=12,resolution=6,T=298):
    nu,A = sticks[molecule]
    y,y0 = [band_profile(x,nu,weights,shape,width,resolution)
            for weights in (A,A*ground(nu,T))]
    lam,yl = wavelength_density(x,y)
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    a.plot(x,y,color=teal,lw=2.8,label="All levels")
    a.plot(x,y0,color=coral,ls="--",lw=1.1,label="From v = 0")
    a.set(xlim=(4500,30),xlabel="Wavenumber / cm⁻¹",ylabel="Area per cm⁻¹",
          title=f"{molecule}   ·   {shape}")
    a.legend(frameon=False,loc="upper left",fontsize=8)
    b.plot(lam,yl,color=ink)
    b.set(xscale="log",xlim=(2,120),xlabel="Wavelength / μm",ylabel="Area per μm",
          title=f"Full window   ·   {trapezoid(yl,lam):.2f} km/mol")
    b.set_xticks([2,5,10,20,50,100],labels=["2","5","10","20","50","100"])
    show(fig)
spectrum_view()
```

![Broadened spectrum and integrated band areas in two spectral coordinates](figures/23-spectral-lineshapes-1.png)

The title integrates the entire 30–6000 cm⁻¹ window. Both panels zoom for visibility. Compare acetone at 100 and 700 K, then turn resolution to zero and double the intrinsic width.

```python
_ = widgets.interact(spectrum_view,molecule=list(sticks),shape=["Gaussian","Lorentzian"],
                     width=(4,60,2),resolution=(0,40,2),T=(100,700,1))
```

**Exercise.** Using a single acetone stick, find the maximum on both coordinate grids. Explain why the wavelength maximum can move slightly away from the reciprocal of the original maximum. Repeat with half the grid spacing before attributing a small shift to the Jacobian.

**Sources.** [NIST acetone](https://cccbdb.nist.gov/exp2x.asp?casno=67641&charge=0), [NIST water](https://cccbdb.nist.gov/exp2x.asp?casno=7732185&charge=0), [SciPy Voigt conventions](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.voigt_profile.html) and [IR spectrum construction in VeloxChem](https://pmc.ncbi.nlm.nih.gov/articles/PMC12814550/).

[22 · Raman activities and polarization](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/22-raman-activities.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [24 · Anharmonicity and resonances](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md)
