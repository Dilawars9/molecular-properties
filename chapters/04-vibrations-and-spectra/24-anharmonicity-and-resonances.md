# 24 · Anharmonicity and resonances

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/24-anharmonicity-and-resonances.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/24-anharmonicity-and-resonances.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [23 · From sticks to measured spectra](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md)

**What fails first when a vibration stops looking harmonic?** Hydrogen fluoride tests the local potential. Carbon dioxide tests a small energy denominator. The water dimer tests whether one displacement is a sensible description at all. Keep three kinds of evidence separate throughout this chapter.

- Calculate a hydrogen fluoride potential and a CO₂ cubic coupling from electronic structure.
- Reconstruct a two-state block using published CO₂ energies as inputs. This part is calibrated.
- Diagnose a soft intermolecular coordinate with a constrained water dimer scan.

## 1 · Fit derivatives in physical coordinates

Separate the center of mass of HF and write $`x=r-r_e`$ in bohr. At zero rotational angular momentum the radial equation for the reduced wavefunction has kinetic energy $`-\partial_x^2/(2\mu)`$ in atomic units, with $`\mu=m_H m_F/(m_H+m_F)`$ in electron masses. Near the minimum

```math
V(x)=V_0+\frac{k_2}{2}x^2+\frac{k_3}{6}x^3+\frac{k_4}{24}x^4+\cdots.
```

Fit a polynomial in the scaled coordinate $t=x/b$. Its coefficient $`c_j`$ gives $`k_j=j!c_j/b^j`$. Keep a linear term as a stationarity check. Subtract the minimum energy before fitting. Tiny windows amplify energy noise as $b^{-4}$ in the quartic term, while wide windows admit higher derivatives. Compare two windows.

**At the crossing.** Set both controls to zero. The Hamiltonian is proportional to the identity. Arbitrary rotations of the eigenvectors redistribute intensity between its two columns, while the sum of the squared amplitudes is invariant. The code returns one line with that summed strength. The plot leaves a gap in the individual branch fractions and marks the sum with a diamond.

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


from scipy.optimize import minimize_scalar
from math import factorial
from functools import lru_cache
cm = const.physical_constants["Hartree energy"][0]/(const.h*const.c*100)
u = const.atomic_mass/const.m_e
H,F = mass_table["H"],18.99840316273
mu = u*H*F/(H+F)
@lru_cache(None)
def energy(r):
    return electronic(["H","F"],[[0,0,0],[0,0,r]],"cc-pvdz").e_tot
opt = minimize_scalar(energy,bounds=(1.45,2.2),method="bounded",options={"xatol":1e-7})
re = opt.x
assert opt.success and 1.46<re<2.19
def fit(b):
    t = np.linspace(-1,1,13)
    e = [energy(re+b*i)-opt.fun for i in t]
    coeff = np.polynomial.polynomial.polyfit(t,e,6)
    return np.array([factorial(j)*coeff[j]/b**j for j in range(1,5)])
print("RHF/cc-pVDZ equilibrium / bohr",re,"reduced mass / me",mu)
wide,narrow = fit(.14),fit(.09)
print("k1 through k4 in Eh / bohr^j\n",wide,"\n",narrow)
check(narrow[0],0,2e-6)
check(wide[1:]/narrow[1:],1.,.01)
_,k2,k3,k4 = narrow
```

```text
RHF/cc-pVDZ equilibrium / bohr 1.7035611664012305 reduced mass / me 1744.6050463588863
```

```text
k1 through k4 in Eh / bohr^j
 [-0.0000002  0.7142607 -2.7724972 10.0319854]
 [-0.0000001  0.7142604 -2.7726969 10.032953 ]
```

## 2 · Two routes to the fundamental

Set $`\omega=\sqrt{k_2/\mu}`$ and use $`x=(a+a^\dagger)/\sqrt{2\mu\omega}`$, with $`\langle n-1|a|n\rangle=\sqrt n`$. Parity kills the first-order cubic shift. Count the cubic as first order and the quartic as second order in the anharmonic expansion. The leading energy through second order is

```math
E_n=(n+\tfrac12)\omega+\frac{k_4}{24}\langle n|x^4|n\rangle
+\sum_{m\ne n}\frac{|(k_3/6)\langle m|x^3|n\rangle|^2}{(n-m)\omega}.
```

The cubic connects $n$ to $`n\pm1`$ and $`n\pm3`$. Four extra levels keep the finite matrix boundary out of the products. Subtract the ground correction from the excited correction to obtain a band shift. The quartic and cubic terms can be individually large and of opposite signs.

Independently sample a **wider** potential and interpolate it with a cubic spline inside the scan. With zero values at the endpoints, the centered second derivative gives diagonal $`V_i+1/(\mu\Delta x^2)`$ and off-diagonal $`-1/(2\mu\Delta x^2)`$. Diagonalizing the tridiagonal matrix treats the sampled one-dimensional potential beyond perturbation theory. Never extend a truncated local quartic blindly toward dissociation.

```python
def stretch_pt2(mass,k2,k3,k4,count=3):
    """1D harmonic, first-order quartic and second-order cubic energies in Eh."""
    if mass<=0 or k2<=0 or count<1:
        raise ValueError("Use a bound reference oscillator")
    omega = np.sqrt(k2/mass)
    n = np.arange(count+4)
    a = np.diag(np.sqrt(n[1:]),1)
    x = (a+a.T)/np.sqrt(2*mass*omega)
    E = omega*(n+.5)
    V3 = k3*np.linalg.matrix_power(x,3)/6
    V4 = k4*np.linalg.matrix_power(x,4)/24
    gap = E[:,None]-E[None,:]
    np.fill_diagonal(gap,np.inf)
    return E[:count],V4.diagonal()[:count],(V3**2/gap).sum(axis=1)[:count]

def grid_levels(x,potential,mass,count=3):
    """Dirichlet box. Full uniform grid including walls, all in atomic units."""
    from scipy.linalg import eigh_tridiagonal
    x,V = np.asarray(x),np.asarray(potential)
    dx = np.diff(x)
    if x.ndim!=1 or V.shape!=x.shape or not 1<=count<=len(x)-2 or mass<=0:
        raise ValueError("Invalid potential, mass or level count")
    if dx[0]<=0 or not np.allclose(dx,dx[0],rtol=1e-9,atol=0):
        raise ValueError("Expected uniform increasing grid")
    b = .5/(mass*dx[0]**2)
    return eigh_tridiagonal(V[1:-1]+2*b,np.full(len(x)-3,-b),select="i",
                            select_range=(0,count-1),eigvals_only=True)

from scipy.interpolate import CubicSpline
zero,quartic,cubic = stretch_pt2(mu,k2,k3,k4)
pt = zero+quartic+cubic
print("harmonic, quartic, cubic and combined terms / cm⁻¹")
print(cm*np.column_stack([zero,quartic,cubic,pt]))
x = np.linspace(-.65,1.15,61)
V = np.array([energy(re+t)-opt.fun for t in x])
def solve(points,stride=1,trim=0.):
    grid = np.linspace(x[0]+trim,x[-1]-trim,points)
    spline = CubicSpline(x[::stride],V[::stride])
    return cm*grid_levels(grid,spline(grid),mu)
levels = solve(2401)
def bands(E):
    return E[1:]-E[0]
for tag,other in [("grid",solve(1201)),("sampling",solve(2401,2)),("walls",solve(2401,1,.05))]:
    delta = bands(other)-bands(levels)
    print(tag,"fundamental and overtone sensitivity / cm⁻¹",delta)
    check(delta,0.,.6)
assert min(V[0],V[-1])*cm>levels[-1]
for label,E in [("harmonic",cm*zero),("PT2",cm*pt),("grid",levels)]:
    print(label,"0→1 and 0→2 / cm⁻¹",bands(E))
print("Grid minus gas fundamental / cm⁻¹",bands(levels)[0]-3961)
```

```text
harmonic, quartic, cubic and combined terms / cm⁻¹
[[ 2220.4145435    55.2216549   -72.4067454  2203.229453 ]
 [ 6661.2436305   276.1082743  -467.3526291  6469.9992756]
 [11102.0727175   717.8815132 -1257.2443967 10562.709834 ]]
```

```text
grid fundamental and overtone sensitivity / cm⁻¹ [-0.0297271 -0.0839049]
sampling fundamental and overtone sensitivity / cm⁻¹ [0.0002705 0.0003704]
walls fundamental and overtone sensitivity / cm⁻¹ [0.003348  0.0183337]
harmonic 0→1 and 0→2 / cm⁻¹ [4440.829087 8881.658174]
PT2 0→1 and 0→2 / cm⁻¹ [4266.7698226 8359.480381 ]
grid 0→1 and 0→2 / cm⁻¹ [4271.5019989 8381.6406916]
Grid minus gas fundamental / cm⁻¹ 310.5019989437642
```

The [HF experimental entry](https://cccbdb.nist.gov/exp2x.asp?casno=7664393&charge=0) gives a fundamental near 3961 cm⁻¹. Compare the three numerical sensitivities with the PT2–grid difference and then with experiment. Agreement between nuclear solvers tests the same RHF surface. Missing electron correlation remains common to both.

## 3 · Calculate one CO₂ coupling

Use normal coordinates from Chapter 19. Call the symmetric stretch $s$ and the two bends $`b_x,b_y`$. The Taylor term involving one stretch and two identical bends has three permutations, giving a factor $3/3!=1/2$.

```math
V_3\supset\tfrac12\Phi_{sbb}q_s(q_{b_x}^2+q_{b_y}^2),\qquad
\Phi_{sbb}\simeq D_b^T\frac{K(R+hD_s)-K(R-hD_s)}{2h}D_b.
```

Keep all columns at the reference geometry. Rediagonalizing after displacement would introduce changes of frame. For $q$ in bohr $`\sqrt{\mathrm u}`$ the zero-point amplitude is $`z_i=1/\sqrt{2u\omega_i}`$, where $u$ is the atomic mass constant in electron masses and $`\omega_i`$ is the harmonic quantum in hartree with $`\hbar=1`$.

Each Cartesian overtone contributes $`\langle 2|q_b^2|0\rangle=\sqrt2 z_b^2`$. The normalized sum $`(|20\rangle+|02\rangle)/\sqrt2`$ adds a second factor of $`\sqrt2`$, canceling the Taylor half. Only that combination couples to the symmetric stretch here. The magnitude of the matrix element is $`|\Phi_{sbb}z_s z_b^2|`$.

```python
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

def vibrations(name):
    mf = equilibrium(name)
    labels,R,m,K = unpack(mf)
    freq,D,Q = normal_modes(K,R,m)
    assert np.all(freq>0)
    return mf,labels,R,m,freq,D



def fermi_pair(stretch,overtone,coupling,amplitudes=(1.,0.)):
    """Resolved energies and strengths. An exact degeneracy gives one summed line."""
    H = np.array([[stretch,coupling],[coupling,overtone]],float)
    a = np.asarray(amplitudes)
    if a.shape!=(2,) or not np.isfinite(a).all() or not np.isfinite(H).all():
        raise ValueError("Use two finite amplitudes and a finite Hamiltonian")
    if stretch==overtone and coupling==0:
        return np.array([stretch],float),np.array([np.vdot(a,a).real])
    E,U = np.linalg.eigh(H)
    return E,abs(a@U)**2

_,labels,R,m,nu,D = vibrations("CO₂")
def projected_cubic(h):
    shift = h*D[:,2].reshape(R.shape)
    plus = unpack(electronic(labels,R+shift))[-1]
    minus = unpack(electronic(labels,R-shift))[-1]
    B = D[:,:2]
    return B.T@(plus-minus)@B/(2*h)
phi = projected_cubic(.02)
check(phi,projected_cubic(.04),2e-5)
check(phi,np.eye(2)*np.trace(phi)/2,2e-6)
z = 1/np.sqrt(2*u*nu/cm)
Vcalc = abs(phi[0,0]*z[2]*z[0]**2)*cm
print("RHF/6-31G cubic block / Eh (bohr √u)⁻³\n",phi)
print("coupling magnitude / cm⁻¹",Vcalc)
print("harmonic origins",nu[2],2*nu[0])
print("coupling alone on harmonic origins",fermi_pair(nu[2],2*nu[0],Vcalc)[0])
for amps in ([1.,0.],[.6,.8]):
    line,total = fermi_pair(1300.,1300.,0.,amps)
    check(line,[1300.])
    check(total,[1.])
```

```text
RHF/6-31G cubic block / Eh (bohr √u)⁻³
 [[-0.0134405 -0.       ]
 [-0.        -0.0134405]]
coupling magnitude / cm⁻¹ 55.93602040620535
harmonic origins 1407.4418971917246 1313.1463808409762
coupling alone on harmonic origins [1287.1384866 1433.4497914]
```

## 4 · Resolve a small denominator

Use a two-level Hamiltonian with stretch and overtone energies $`E_s,E_b`$ and real coupling $W$. Solving its quadratic characteristic equation gives

```math
E_\pm=\frac{E_s+E_b}{2}\pm\frac12\sqrt{\Delta^2+4W^2},\qquad \Delta=E_s-E_b.
```

For large separation the stretch shift approaches $`W^2/\Delta`$. For small separation this perturbative expression diverges while the exact splitting tends to $2|W|$. If $U$ contains normalized mixed eigenvectors, the transition amplitudes transform as $U^T a$. Squaring after summation includes interference. Orthogonality conserves the sum of squared amplitudes. This simplified strength model omits wavelength and population factors.

**Literature reconstruction.** Use the B2D3/JnTZ columns in [Table 2 of the perturb-then-diagonalize study](https://doi.org/10.1021/acs.jctc.1c00240) for the symmetric fundamental and the zero-angular-momentum bend overtone. All entries below are rounded cm⁻¹. DVPT2 removes selected resonant contributions. GVPT2 handles the interacting states variationally. Infer an **effective** magnitude from the published splitting and the DVPT2 gap. Two eigenvalues cannot determine its sign. This inversion is a consistency check, separate from the RHF cubic prediction above.

```python
plain = np.array([1646.,1005.])
deperturbed = np.array([1321.,1330.])
target = np.array([1272.,1379.])
experiment = np.array([1285.,1388.])
gap = deperturbed[0]-deperturbed[1]
W = .5*np.sqrt(np.ptp(target)**2-gap**2)
levels2,strength = fermi_pair(*deperturbed,W)
check(levels2,target)
check(strength.sum(),1.)
print("effective coupling",W,"vs RHF estimate",Vcalc)
print("formal second-order stretch shift",W**2/gap)
print("bright-state fractions",strength)
for method,pair in [("VPT2",plain),("DVPT2",deperturbed),("GVPT2",target)]:
    print(method,"ordered energy errors vs experiment",np.sort(pair)-experiment)
```

```text
effective coupling 53.31041174104736 vs RHF estimate 55.93602040620535
formal second-order stretch shift -315.7777777777778
bright-state fractions [0.5420561 0.4579439]
VPT2 ordered energy errors vs experiment [-280.  258.]
DVPT2 ordered energy errors vs experiment [ 36. -58.]
GVPT2 ordered energy errors vs experiment [-13.  -9.]
```

## 5 · A soft coordinate needs a different test

Take two rigid water monomers and point one donor O–H at the acceptor oxygen. Freeze their orientations and minimize only the oxygen separation $r$. For two equal masses with their common center fixed, each moves by half the relative displacement, so the effective mass is half the monomer mass. Compare $[E(r+h)-2E(r)+E(r-h)]/h^2$ at two steps with the thermal wavenumber $`k_BT/(hc)`$. This is a constrained curvature. Rotations, other intermolecular motions, basis set superposition, dispersion and tunneling can all affect a dimer band.

```python
def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

_,monomer,mw,_ = unpack(equilibrium("H₂O"))
angle = np.rad2deg(np.arctan2(monomer[1,0],monomer[1,2]))
donor = monomer@rotate_y(-angle).T
acceptor = monomer@rotate_y(25).T
def dimer(r):
    coords = np.vstack([donor,acceptor+[0.,0.,r]])
    return electronic(["O","H","H"]*2,coords).e_tot
best = minimize_scalar(dimer,bounds=(4.6,7.5),method="bounded")
assert best.success and 4.61<best.x<7.49
thermal = const.k*298.15/(const.h*const.c*100)
for h in (.05,.15):
    k = (dimer(best.x+h)-2*best.fun+dimer(best.x-h))/h**2
    assert k>0
    soft = cm*np.sqrt(k/(u*mw.sum()/2))
    print("separation, step / bohr",best.x,h,"constrained cm⁻¹",soft)
    print("thermal scale / cm⁻¹",thermal,"mean harmonic occupation",1/np.expm1(soft/thermal))
```

```text
separation, step / bohr 5.452687197620589 0.05 constrained cm⁻¹ 190.65794284145463
thermal scale / cm⁻¹ 207.2246257649389 mean harmonic occupation 0.6625030250663432
separation, step / bohr 5.452687197620589 0.15 constrained cm⁻¹ 191.56854514956308
thermal scale / cm⁻¹ 207.2246257649389 mean harmonic occupation 0.6576877166092312
```

A thermal occupation of order unity flags sampled excited levels. It cannot by itself prove anharmonicity. To decide whether a local expansion suffices, examine the potential over those states' turning points and allow coupled angular motion. See the [V30 dimer benchmark](https://doi.org/10.1063/5.0238491).

## 6 · Follow character through an avoided crossing

Fix the midpoint at the published deperturbed average. Assume only the unmixed stretch has transition amplitude in the selected Raman channel. Track the colored branches by energy and compare their stretch fractions. At exact degeneracy with zero coupling the individual eigenvectors are arbitrary.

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

def fermi_view(detuning=-9,coupling=53):
    center = deperturbed.mean()
    grid = np.linspace(-180,180,361)
    def block(d):
        return fermi_pair(center+d/2,center-d/2,coupling)
    def branches(d):
        energy,weight = block(d)
        if len(energy)==1:
            return np.repeat(energy,2),np.full(2,np.nan)
        return energy,weight
    E,I = map(np.array,zip(*(branches(d) for d in grid)))
    e,w = block(detuning)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    for sign in (1,-1):
        a.plot(grid,center+sign*grid/2,"--",color="0.75")
    for j,col in enumerate([ink,coral]):
        a.plot(grid,E[:,j],color=col,lw=2)
        if len(e)==2:
            a.scatter(detuning,e[j],color=col,s=60)
        b.plot(grid,I[:,j],color=col,lw=2,label=["Lower","Upper"][j])
        if len(w)==2:
            b.scatter(detuning,w[j],color=col,s=60)
    if coupling==0:
        b.scatter(0,block(0)[1][0],marker="D",color=teal,s=60,label="Combined")
        if len(e)==1:
            a.scatter(0,e[0],marker="D",color=teal,s=60)
    for ax in (a,b):
        ax.axvline(detuning,color="0.55",ls=":")
        ax.set_xlabel("Stretch minus overtone / cm⁻¹")
    a.set(ylabel="Energy / cm⁻¹",title=f"Splitting   ·   {np.ptp(e):.1f} cm⁻¹")
    b.set(ylabel="Stretch fraction",title="Intensity borrowing",ylim=(-.05,1.05))
    b.legend(frameon=False)
    show(fig)
fermi_view()
```

![Avoided crossing and redistribution of intensity in a carbon dioxide Fermi doublet](figures/24-anharmonicity-and-resonances-1.png)

Start at zero detuning with finite coupling. Sweep across the crossing and compare the branch carrying most of the intensity with the lower eigenvalue.

```python
_ = widgets.interact(fermi_view,detuning=(-180,180,1),coupling=(0,90,1))
```

**Exercise.** Set both amplitudes to $`1/\sqrt2`$ and reverse the coupling sign. Energies stay fixed while interference moves intensity between levels. Rephase one basis state consistently in both the amplitudes and coupling and recover the same spectrum.

**Scope and references.** This is a one-dimensional PT2 implementation plus a selected resonant block. A full multimode GVPT2 calculation also needs coupled force constants, resonance selection, deperturbed diagonals, additional interacting states and property derivatives. Consult the [original table and state labels](https://ricerca.sns.it/retrieve/e3aacdfe-66f5-4c98-e053-3705fe0acb7e/JCTC_2021_VPT2_unified_post.pdf#page=26), the [ORCA VPT2 theory and implementation notes](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/vpt2.html) and [NIST experimental HF data](https://cccbdb.nist.gov/exp2x.asp?casno=7664393&charge=0).

[23 · From sticks to measured spectra](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
