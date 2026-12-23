# 22 · Raman activities and polarization

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/22-raman-activities.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/22-raman-activities.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/22-raman-activities.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

**What makes a vibration scatter light?** In Chapter 21 the CO₂ symmetric stretch preserved zero dipole. It still changes the ease with which an external field distorts the electrons. We will calculate that change, resolve its polarization and separate intrinsic activity from laser-dependent signal.

## 1 · Where the shifted light comes from

Take an off-resonant incident field $`\mathbf E_0\cos(\omega_L t)`$ and one vibration $`q=q_0\cos(\omega_s t)`$. Expand $`\boldsymbol\alpha(q)=\boldsymbol\alpha_0+qR_s+\cdots`$. The induced dipole contains the terms

```math
\boldsymbol\mu_\mathrm{ind}=\boldsymbol\alpha_0\mathbf E_0\cos(\omega_L t)
+\frac{q_0}{2}R_s\mathbf E_0
[\cos((\omega_L-\omega_s)t)+\cos((\omega_L+\omega_s)t)].
```

The first term gives the elastic line. The other frequencies are Stokes and anti-Stokes. The relevant tensor is $`R_{s,ij}=\partial\alpha_{ij}/\partial q_s`$. For a molecule in a fixed orientation and specified polarizations the scattering amplitude contains $`e_\mathrm{out}^T R_s e_\mathrm{in}`$. Here we use the static, nonresonant Placzek approximation for a randomly oriented sample.

## 2 · Three field responses at each geometry

Use occupied $i,j$ and virtual $a,b$ indices. Transform the position operator to obtain $`d_{ia,k}=\langle i|r_k|a\rangle`$. For a real RHF determinant the singlet orbital response from Chapter 14 obeys $HX=-d$. In chemists' integral notation

```math
H_{ia,jb}=(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
+4(ia|jb)-(ij|ab)-(ib|ja).
```

The density response contributes two occupied electrons and two equivalent sides of the projector. Contracting with the negative electronic dipole gives $`\alpha=-4d^TX=4d^TH^{-1}d`$. Nuclear positions are fixed in each **field** derivative. Solve three right-hand sides together. Materializing the full transformed integral tensor costs fourth-power storage and is intended for small systems.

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

def vibrations(name):
    mf = equilibrium(name)
    labels,R,m,K = unpack(mf)
    freq,D,Q = normal_modes(K,R,m)
    assert np.all(freq>0)
    return mf,labels,R,m,freq,D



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

def singlet_blocks(eri, gaps, exchange=1.):
    """A and B without a local XC kernel, in chemists' MO integral order."""
    no,nv = gaps.shape
    if eri.shape != (no+nv,)*4:
        raise ValueError("Require full MO integrals, occupied columns first")
    o,v = slice(None,no),slice(no,None)
    coul = eri[o,v,o,v]
    ex_a = eri[o,o,v,v].transpose(0,2,1,3)
    ex_b = coul.transpose(2,1,0,3)
    diagonal = np.diag(gaps.ravel()).reshape(no,nv,no,nv)
    return diagonal+2*coul-exchange*ex_a, 2*coul-exchange*ex_b

def pair_vectors(occupied, virtual, operators):
    """One column per real AO operator, flattened in i,a order."""
    block = np.einsum("pi,xpq,qa->iax",occupied,operators,virtual,optimize=True)
    return block.reshape(-1,len(operators))

from pyscf import ao2mo
def polarizability(mf):
    O,V,gaps = orbital_space(mf)
    C = np.column_stack([O,V])
    eri = ao2mo.kernel(mf.mol,C,compact=False).reshape((C.shape[1],)*4)
    A,B = singlet_blocks(eri,gaps)
    H = (A+B).reshape(gaps.size,gaps.size)
    d = pair_vectors(O,V,mf.mol.intor("int1e_r"))
    return 4*d.T@np.linalg.solve(H,d)

def polar_slopes(labels,R,D,h):
    tensors = []
    for col in D.T:
        shift = h*col.reshape(R.shape)
        plus = polarizability(electronic(labels,R+shift))
        minus = polarizability(electronic(labels,R-shift))
        tensors.append((plus-minus)/(2*h))
    bohr_A = const.physical_constants["Bohr radius"][0]*1e10
    return np.array(tensors)*bohr_A**2


models = {name:vibrations(name) for name in ("H₂O","CO₂")}
for name,(mf,labels,R,m,nu,D) in models.items():
    print(name,"static polarizability / au\n",polarizability(mf))
```

```text
H₂O static polarizability / au
 [[ 6.6342257 -0.         0.       ]
 [-0.         1.4136796  0.       ]
 [ 0.         0.         3.8426041]]
CO₂ static polarizability / au
 [[ 5.639197  0.        0.      ]
 [ 0.        5.639197 -0.      ]
 [ 0.       -0.       22.033231]]
```

## 3 · Differentiate along a normalized vibration

At $`R_0\pm hD_s`$ rebuild orbitals and electronic response in **the same laboratory axes**. Reorienting each geometry to its own principal axes can create discontinuities. Keep the reference tangent fixed. With $h$ in bohr $`\sqrt{\mathrm u}`$,

```math
R_s(h)=\frac{\alpha(R_0+hD_s)-\alpha(R_0-hD_s)}{2h}
=R_s(0)+\frac{h^2}{6}\alpha_s^{(3)}+O(h^4).
```

Polarizability is reported as a volume in $`a_0^3`$ after division by $`4\pi\epsilon_0`$ in SI. The derivative therefore carries $`a_0^2/\sqrt{\mathrm u}`$. Convert the two remaining powers of length to ångström in `polar_slopes`. Extrapolate away the leading step error. As a separate check obtain the water bend's $zz$ derivative by reversing the differentiation order numerically. Compute the field slope of the dipole at two geometries without building $H$.

```python
tensors = {}
for name,(mf,labels,R,m,nu,D) in models.items():
    coarse = polar_slopes(labels,R,D,.008)
    fine = polar_slopes(labels,R,D,.004)
    print(name,"largest step change",abs(fine-coarse).max())
    check(coarse,fine,5e-4)
    tensors[name] = (4*fine-coarse)/3
    print("tensor for mode",len(nu)-2,"\n",tensors[name][-2])

def field_zz(labels,R,f=.001):
    base = electronic(labels,R)
    z = base.mol.intor("int1e_r")[2]
    def mu(sign):
        trial = portable(scf.RHF(base.mol))
        trial.get_hcore = lambda *args: base.get_hcore()+sign*f*z
        trial.conv_tol,trial.conv_tol_grad = 1e-13,1e-9
        trial.kernel(dm0=base.make_rdm1())
        assert trial.converged
        return -np.sum(trial.make_rdm1()*z)
    return (mu(1)-mu(-1))/(2*f)

_,labels,R,m,nu,D = models["H₂O"]
step = .008*D[:,0].reshape(-1,3)
fd = (field_zz(labels,R+step)-field_zz(labels,R-step))/.016
fd *= (const.physical_constants["Bohr radius"][0]*1e10)**2
print("Field difference vs response",fd,tensors["H₂O"][0,2,2])
check(fd,tensors["H₂O"][0,2,2],3e-4)
```

```text
H₂O largest step change 1.8182370027819417e-05
tensor for mode 1
 [[-2.4855486 -0.         0.       ]
 [-0.         0.1789479 -0.       ]
 [ 0.        -0.        -0.9346942]]
```

```text
CO₂ largest step change 1.6483506259934444e-07
tensor for mode 2
 [[-0.1271781  0.         0.       ]
 [ 0.        -0.1271781 -0.       ]
 [ 0.        -0.        -0.9509354]]
Field difference vs response -0.9503491793549901 -0.9503411936404488
```

## 4 · Derive the orientational average

Write $R=aI+T$, where $`a=\mathrm{Tr}(R)/3`$ and $T$ is traceless. Define $`\gamma^2=3\,\mathrm{Tr}(T^TT)/2`$. Expansion gives half the sum of the three squared diagonal differences plus three times the sum of squared independent off-diagonal entries.

For a random unit vector $n$, isotropy gives $`\langle n_i n_j\rangle=\delta_{ij}/3`$. The fourth moment must be proportional to the sum of the three pairings of Kronecker deltas. Contracting twice gives unity on the left and 15 times the coefficient on the right. Thus

```math
\langle(n^TRn)^2\rangle=\frac{(\mathrm{Tr}R)^2+2\mathrm{Tr}(R^2)}{15}
=a^2+\frac{4\gamma^2}{45}.
```

The sum over three orthogonal output polarizations as a mathematical basis equals $`\langle n^TR^2n\rangle=\mathrm{Tr}(R^2)/3`$. Subtract the parallel part and divide equally between two perpendicular directions. For one parallel and one perpendicular analyzer channel, multiplying by 45 gives

```math
P=45a^2+4\gamma^2,\quad C=3\gamma^2,\quad S=P+C,\qquad \rho=C/P.
```

$S$ is the activity in Å⁴/u. A pure anisotropy gives $`\rho=3/4`$. A dark line has no meaningful ratio. Mask tiny residuals before interpreting them.

```python
def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

def raman_measures(tensors):
    """Isotropic derivative, anisotropy squared, Placzek activity and rho."""
    t = np.asarray(tensors,dtype=float)
    if t.shape[-2:]!=(3,3) or not np.allclose(t,t.swapaxes(-1,-2),atol=1e-7):
        raise ValueError("Static tensor derivatives must be symmetric")
    a = np.trace(t,axis1=-2,axis2=-1)/3
    gamma2 = 1.5*np.sum((t-a[...,None,None]*np.eye(3))**2,axis=(-1,-2))
    activity = 45*a**2+7*gamma2
    parallel = 45*a**2+4*gamma2
    rho = np.divide(3*gamma2,parallel,out=np.full_like(parallel,np.nan),where=parallel>1e-14)
    return a,gamma2,activity,rho

def stokes_weights(freq,activities,laser_nm,temperature):
    """Relative nonresonant Stokes areas with one common scale left unspecified."""
    from scipy import constants as c
    nu = np.asarray(freq,dtype=float)
    if laser_nm<=0 or temperature<=0 or np.any(nu<=0) or np.any(nu>=1e7/laser_nm):
        raise ValueError("Require positive temperature and physical Stokes shifts")
    x = c.h*c.c*100*nu/(c.k*temperature)
    return np.asarray(activities)*(1e7/laser_nm-nu)**4/(nu*(-np.expm1(-x)))

data = {}
for name,t in tensors.items():
    a,g2,S,rho = raman_measures(t)
    turn = rotate_y(39)
    check(raman_measures(-turn@t@turn.T)[2],S)
    visible = S>1e-7
    assert np.all(rho[visible]<=.750001)
    print(name,"cm⁻¹, mean slope, anisotropy², activity, ratio")
    print(np.column_stack([models[name][4],a,g2,S,np.where(visible,rho,np.nan)]))
    data[name] = np.where(visible,45*a*a+4*g2,0),np.where(visible,3*g2,0)
    if name=="CO₂":
        assert visible.tolist()==[False,False,True,False]
```

```text
H₂O cm⁻¹, mean slope, anisotropy², activity, ratio
[[1737.008996    -0.2825827    1.0049586   10.6280942    0.3960054]
 [3988.5022455   -1.0804316    5.3724446   90.1370732    0.2177437]
 [4145.4332632    0.           5.7269841   40.0888886    0.75     ]]
CO₂ cm⁻¹, mean slope, anisotropy², activity, ratio
[[ 656.5731904   -0.           0.           0.                 nan]
 [ 656.5731904   -0.           0.           0.                 nan]
 [1407.4418972   -0.4017639    0.678576    12.0136721    0.2040228]
 [2374.4635683   -0.           0.           0.                 nan]]
```

## 5 · Change the laser while keeping the same molecule

The scattered power carries the fourth power of emitted frequency. The oscillator matrix element squared supplies $`1/\tilde\nu_s`$ and the thermally averaged creation factor is $`\bar n+1=1/(1-e^{-x_s})`$, where $`x_s=hc\tilde\nu_s/(k_BT)`$ with compatible length units. Consequently the relative integrated Stokes power for an analyzer angle $`\theta`$ from parallel is

```math
I_s\propto\frac{(\tilde\nu_L-\tilde\nu_s)^4}{\tilde\nu_s(1-e^{-x_s})}
(P_s\cos^2\theta+C_s\sin^2\theta).
```

The cross term averages to zero by reflection symmetry. We use 298.15 K and one fixed scale per molecule referenced to the strongest parallel line at 532 nm. Changing wavelength here changes only the kinematic factor. Near electronic resonance one must revisit the polarizability itself.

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

def raman_view(species="CO₂",laser=532,angle=30):
    P,C = data[species]
    nu = models[species][4]
    grid = np.arange(91)
    def signal(deg):
        return P*np.cos(np.deg2rad(deg))**2+C*np.sin(np.deg2rad(deg))**2
    scale = max(stokes_weights(nu,P,532,298.15))
    y = stokes_weights(nu,signal(angle),laser,298.15)/scale
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.6),layout="constrained")
    for i,col in enumerate([teal,ink,coral,gold][:len(P)]):
        if P[i]>0:
            a.plot(grid,signal(grid[:,None])[:,i],color=col,label=f"{nu[i]:.0f} cm⁻¹")
            b.vlines(nu[i],0,y[i],color=col,lw=4)
            b.scatter(nu[i],y[i],color=col)
    a.axvline(angle,color="0.5",ls="--")
    a.set(xlabel="Analyzer angle / degrees",ylabel="Channel weight / Å⁴ u⁻¹",title=species+"   ·   polarization",ylim=(0,max(P)*1.12))
    a.legend(frameon=False)
    b.set(xlim=(0,nu.max()*1.13),ylim=(0,max(1.1,max(y)*1.1)),title=f"Stokes   ·   {laser} nm",
          ylabel="Power / 532 nm reference",xlabel="Raman shift / cm⁻¹")
    show(fig)
raman_view()
```

![Raman polarization dependence and relative Stokes weights of carbon dioxide](figures/22-raman-activities-1.png)

Try water at 90 degrees. Which stretch survives most strongly relative to its parallel signal?

```python
_ = widgets.interact(raman_view,species=list(models)[::-1],laser=[532,488,633,785],angle=(0,90,5))
```

**Exercise.** At fixed geometry average squared amplitudes for random molecular orientations and recover $P/45$ and $C/45$. Compare the scatter of that numerical average with the step error above. CO₂ illustrates mutual exclusion for centrosymmetric molecules. Water has no inversion center and can display the same vibration in both experiments.

**Sources.** [Raman spectroscopy theory and scattering geometries](https://www.s-a-s.org/assets/docs/0470027320_Raman_Spectroscopy_Theory.pdf), [VeloxChem vibrational spectroscopy](https://veloxchem.org/docs/vib-spect/), [PySCF singlet matrices](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) and [recent analytic Raman work](https://pubmed.ncbi.nlm.nih.gov/41891818/). The numerical check here uses finite fields at displaced geometries. It does not require an analytic third-derivative package.

[21 · Infrared intensities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [23 · From sticks to measured spectra](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md)
