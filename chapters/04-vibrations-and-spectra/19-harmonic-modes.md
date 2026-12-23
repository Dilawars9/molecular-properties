# 19 · Harmonic normal modes

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/19-harmonic-modes.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/19-harmonic-modes.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [18 · Nuclear response and Cartesian Hessians](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/18-cartesian-hessians.md)

**When is a small eigenvalue a bend, and when is it a rigid rotation?** Take the Cartesian force constants from Chapter 18 all the way to a motion you can play. Linear CO₂ is a useful trap. Removing six eigenvectors by position would throw away a physical vibration.

## 1 · Make the kinetic energy explicit

Let $`x_{3A+i}`$ be a Cartesian displacement in bohr, in atom-major order. Take the electronic ground state plus nuclear repulsion at fixed nuclei. At a stationary point the linear term vanishes. Write $M$ for a diagonal matrix containing each atomic mass three times. In consistent mechanical units

```math
T=\tfrac12\dot x^T M\dot x,\qquad V=E_0+\tfrac12 x^T Kx+O(\|x\|^3).
```

Euler–Lagrange gives $`M\ddot x=-Kx`$. Substitution of $`x=d\cos(\omega t)`$ gives a generalized eigenproblem. With $y=M^{1/2}x$ the kinetic term is Euclidean. Thus

```math
Kd=\omega^2Md,\qquad F=M^{-1/2}KM^{-1/2},\qquad Fu=\omega^2u,\quad d=M^{-1/2}u.
```

Multiplying both sides of $K$ by inverse square roots preserves symmetry. Dividing rows alone loses the guarantee required by `eigh`. The molecular inputs below use RHF/6-31G. We solve for the independent bond coordinates by zeroing their gradients and check **all** components. PySCF stores its Hessian as $`K_{ABij}`$. Swap axes 1 and 2 before collapsing the atom and component indices.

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


systems = {}
for species in ("H₂O","CO₂"):
    mf = equilibrium(species)
    labels,R,m,K = unpack(mf)
    print(species,labels,"bohr\n",R,"\nmasses / u",m)
    print("max |gradient|",np.max(abs(mf.nuc_grad_method().kernel())))
    print("first on-site block\n",K[:3,:3])
    systems[species] = mf,labels,R,m,K
```

```text
H₂O ['O', 'H', 'H'] bohr
 [[ 0.         0.         0.       ]
 [ 1.4837497  0.         1.0093896]
 [-1.4837497  0.         1.0093896]]
masses / u [15.9949146  1.007825   1.007825 ]
max |gradient| 2.249311847890567e-12
first on-site block
 [[ 0.8250331  0.        -0.       ]
 [ 0.         0.         0.       ]
 [-0.         0.         0.4390323]]
```

```text
CO₂ ['C', 'O', 'O'] bohr
 [[ 0.         0.         0.       ]
 [ 0.         0.         2.1939915]
 [ 0.         0.        -2.1939915]]
masses / u [12.        15.9949146 15.9949146]
max |gradient| 1.9697225012395834e-14
first on-site block
 [[ 0.1423635 -0.         0.       ]
 [-0.         0.1423635  0.       ]
 [ 0.         0.         1.86193  ]]
```

## 2 · Construct a rigid basis from the geometry

Center $`r_A=R_A-\sum_B m_B R_B/\sum_B m_B`$. Translation along unit vector $`e_i`$ and infinitesimal rotation around it have mass-weighted blocks

```math
L^{t_i}_A=\sqrt{m_A}e_i,\qquad L^{r_i}_A=\sqrt{m_A}(e_i\times r_A).
```

Centering makes their dot product zero after summing over atoms. Rotation around the axis of CO₂ moves no atom. A full singular value decomposition $`L=U\Sigma V^T`$ separates the nonzero left singular vectors $Q$ from the complementary columns $B$. An economy SVD would omit most of $B$. At a nearly linear geometry inspect the singular values and decide whether the geometry is truly linear before choosing a rank cutoff. Coordinates here are in bohr.

```math
B^TFBv_k=\lambda_k v_k,\qquad D=M^{-1/2}BV,\qquad x=Dq.
```

It follows that $D^TMD=I$ and $`D^TKD=\mathrm{diag}(\lambda_k)`$. Each $`q_k`$ has units of bohr times $`\sqrt{\mathrm u}`$. The conversion to spectroscopic wavenumbers uses the atomic mass constant $`m_u`$ in kg and $c$ in m/s

```math
\tilde\nu_k=\frac{1}{2\pi\,100c}\sqrt{\frac{E_h}{m_u a_0^2}}\sqrt{\lambda_k}.
```

For a negative eigenvalue we print the negative magnitude of the imaginary frequency. Taking an absolute value without a sign would hide a saddle.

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

modes = {}
for species,(mf,labels,R,m,K) in systems.items():
    nu,D,Q = normal_modes(K,R,m)
    w = np.repeat(m,3)
    Y = np.sqrt(w)[:,None]*D
    k = len(nu)
    assert k==(3 if species=="H₂O" else 4) and min(nu)>0
    check(Y.T@Y,np.eye(k))
    check(Q.T@Y,0.)
    H = D.T@K@D
    check(H,np.diag(np.diag(H)))
    error = K@D-(w[:,None]*D)@H
    print(species,"rigid rank",Q.shape[1],"cm⁻¹",nu)
    print("curvatures",H.diagonal(),"max eigen-residual",abs(error).max())
    check(error,0.,3e-6)
    modes[species] = nu,D,H.diagonal()
```

```text
H₂O rigid rank 6 cm⁻¹ [1737.008996  3988.5022455 4145.4332632]
curvatures [0.1141815 0.6020203 0.6503263] max eigen-residual 6.807801544717051e-10
CO₂ rigid rank 5 cm⁻¹ [ 656.5731904  656.5731904 1407.4418972 2374.4635683]
curvatures [0.0163139 0.0163139 0.0749639 0.2133646] max eigen-residual 3.06534797545055e-11
```

## 3 · Compare motions as well as numbers

PySCF accepts explicit isotope masses. Its mode array is indexed by mode, atom, component. Compare **projectors** $YY^T$ for each frequency cluster, using mass-weighted columns $Y$. A solver may return either sign for one vector or any orthonormal rotation of the two degenerate bends. The projector removes both ambiguities. The frequency tolerance allows small differences between sets of physical constants.

```python
for species,(mf,labels,R,m,K) in systems.items():
    nu,D,_ = modes[species]
    raw = K.reshape(3,3,3,3).transpose(0,2,1,3)
    ref = thermo.harmonic_analysis(mf.mol,raw,mass=m)
    check(nu,ref["freq_wavenumber"],.03)
    W = np.repeat(np.sqrt(m),3)[:,None]
    Y,Z = W*D,W*ref["norm_mode"].reshape(len(nu),-1).T
    groups = np.split(np.arange(len(nu)),np.where(np.diff(nu)>.01)[0]+1)
    for ix in groups:
        check(Y[:,ix]@Y[:,ix].T,Z[:,ix]@Z[:,ix].T,2e-6)
    print(species,"multiplicities",[len(ix) for ix in groups])
print("Water errors vs NIST harmonic estimates / cm⁻¹",
      modes["H₂O"][0]-[1649,3832,3943])
```

```text
H₂O multiplicities [1, 1, 1]
CO₂ multiplicities [2, 1, 1]
Water errors vs NIST harmonic estimates / cm⁻¹ [ 88.008996  156.5022455 202.4332632]
```

Water bends first, then stretches in and out of phase. Compare with the [CCCBDB water table](https://cccbdb.nist.gov/exp2x.asp?casno=7732185&charge=0) in that order. Its gas fundamentals are about 1595, 3657 and 3756 cm⁻¹. Subtracting those from an RHF harmonic calculation mixes electronic structure error with anharmonicity. Even the comparison to harmonic estimates above retains electronic and basis errors.

## 4 · Watch the displacement reverse

The display fixes the largest atomic excursion at 0.36 bohr for visibility, then computes the corresponding $`q_\mathrm{max}`$ for the selected mode. The right panel evaluates the quadratic energy along this same path. Phase runs in fractions of a cycle. For CO₂ we choose the transverse projection that shows the selected bend.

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

def mode_view(species="H₂O",mode=0,frame=6):
    _,labels,R,m,K = systems[species]
    nu,D,lam = modes[species]
    d = D[:,mode].reshape(-1,3)
    axis = np.argmax(np.linalg.norm(d[:,:2],axis=0))
    amp = .36/np.linalg.norm(d,axis=1).max()
    q = amp*np.sin(2*np.pi*frame/24)
    P = R+q*d
    fig,(a,b) = plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained")
    for X,col,style in [(R,"0.72","--"),(P,teal,"-")]:
        a.plot(*X[[1,0,2]][:,[axis,2]].T,style+"o",color=col,lw=2,ms=9)
    for label,r in zip(labels,P):
        a.annotate(label,(r[axis],r[2]),xytext=(8,3),textcoords="offset points")
    a.set(aspect="equal",xlim=(-2.3,2.3),ylim=(-2.9,2.9) if species=="CO₂" else (-1,2),
          xlabel="xy"[axis]+" / bohr",ylabel="z / bohr",title=f"{species}   ·   {nu[mode]:.1f} cm⁻¹")
    grid = np.linspace(-amp,amp,101)
    b.plot(grid,500*lam[mode]*grid**2,color=ink)
    b.scatter(q,500*lam[mode]*q*q,color=coral,s=70,zorder=3)
    b.set(xlabel="Normal coordinate / bohr √u",ylabel="ΔV / mEh",title="Harmonic potential")
    show(fig)
mode_view()
```

![Water equilibrium and signed bending displacement with a harmonic energy profile](figures/19-harmonic-modes-1.png)

Indices begin at zero. Play a cycle and find two frames with equal energy and opposite displacements.

```python
species_box = widgets.Dropdown(options=["H₂O","CO₂"])
mode_box = widgets.IntSlider(min=0,max=2,value=0)
def sync_range(change):
    mode_box.max = 3 if change["new"]=="CO₂" else 2
species_box.observe(sync_range,names="value")


play = widgets.Play(min=0,max=24,interval=150)
frame = widgets.IntSlider(min=0,max=24,value=6)
link = widgets.jslink((play,"value"),(frame,"value"))
display(play)
_ = widgets.interact(mode_view,species=species_box,mode=mode_box,frame=frame)
```

**Try a failure.** Negate $K$ and confirm that every internal wavenumber changes sign. Next stretch one O–H bond, recompute the Hessian and inspect the projected eigen-residual. Rotational invariance away from stationarity includes a gradient term. A projected positive spectrum alone cannot certify a minimum.

**Sources and code.** Inspect the translation and rotation construction in [PySCF harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) and the [RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html). Isotope masses follow [NIST](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ascii=ascii&ele=). For the classical derivation see Wilson, Decius and Cross, *Molecular Vibrations* (1955), chapters 2–4.

[18 · Nuclear response and Cartesian Hessians](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/18-cartesian-hessians.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [20 · Isotopes, rotations and mode tracking](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md)
