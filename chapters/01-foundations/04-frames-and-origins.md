# 04 · Rotate the molecule or move the origin?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/04-frames-and-origins.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/04-frames-and-origins.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [01 · What does a molecular property measure?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/01-measuring-properties.md) · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md)

**If a charged molecule has a dipole of zero, where was the origin?** Use pyramidal NH₃, linear CO₂ and tetrahedral NH₄⁺ to separate symmetry, rotation and translation. We will predict all tensor components before rerunning the calculation in the new coordinates.

## 1 · Fix the geometry and the origin

Take the central atom as the initial origin. Use a triangle in the plane $z=-0.38$ Å for the ammonia hydrogens. In ammonium use the four alternating corners of a cube. Every N–H distance there is 1.03 Å. These are specified geometries for testing exact symmetry laws, without an optimization step.

Define the signed distribution $dQ$ to include positive point nuclei and negative electronic charge. It can be integrated against any polynomial in coordinates relative to our origin.

```math
q=\int dQ,\qquad \mu_i=\int x_i\,dQ,\qquad
M_{ij}=\int x_i x_j\,dQ,\qquad
Q=\frac{3M-I\,\mathrm{Tr}(M)}2 .
```

The final map removes the spherical part. Chapter 08 derives its normalization from the potential. Keep $M$ until after translating. It is also useful for catching a missing electronic sign.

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
```

```text
PySCF 2.15.0 NumPy 2.5.5 SciPy 1.18.1
```

```python
def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

def density(C, occ):
    """AO density for one set of orbital columns, including complex phases."""
    C, occ = np.asarray(C), np.asarray(occ)
    if C.ndim != 2 or occ.shape != (C.shape[1],) or np.iscomplexobj(occ):
        raise ValueError("Use one real occupation per orbital column")
    if not (np.isfinite(C).all() and np.isfinite(occ).all() and np.all((0 <= occ) & (occ <= 2))):
        raise ValueError("Use finite coefficients and spatial occupations in [0, 2]")
    return (C * occ) @ C.conj().T

def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)

def dipole(mol, D, origin=(0., 0., 0.)):
    """Return nuclear and electronic vectors separately in e bohr."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("An origin has three Cartesian coordinates in bohr")
    with mol.with_common_orig(origin):
        r = mol.intor("int1e_r", comp=3)
    return mol.atom_charges() @ (mol.atom_coords()-origin), -expectation(D, r)

def quadrupole(M):
    """Buckingham traceless Cartesian convention."""
    M = np.asarray(M)
    if M.shape != (3,3):
        raise ValueError("Expected one 3 by 3 raw second moment")
    return (3*M-np.eye(3)*np.trace(M))/2

def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

pyramid = [("N",(0,0,0))]+[("H",(.94*np.cos(t),.94*np.sin(t),-.38))
                             for t in 2*np.pi*np.arange(3)/3]
tetra = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])*1.03/np.sqrt(3)
cases = {"NH₃":(pyramid,0), "NH₄⁺":([("N",(0,0,0))]+[("H",v) for v in tetra],1),
         "CO₂":([("C",(0,0,0)),("O",(0,0,1.16)),("O",(0,0,-1.16))],0)}

def observe(mf, origin=np.zeros(3)):
    mol = mf.mol
    D = density(mf.mo_coeff,mf.mo_occ)
    mu = sum(dipole(mol,D,origin))
    R = mol.atom_coords()-origin
    with mol.with_common_orig(origin):
        rr = mol.intor("int1e_rr",comp=9)
    M = R.T @ (mol.atom_charges()[:,None]*R)-expectation(D,rr).reshape(3,3)
    check(M,M.T)
    return mu,M

models = {label:closed(atoms,charge=q) for label,(atoms,q) in cases.items()}
data = {k:observe(mf) for k,mf in models.items()}
for label,(mu,M) in data.items():
    print(label,"dipole",mu,"\nQ\n",quadrupole(M))
```

```text
NH₃ dipole [ 0.         0.        -0.6629913]
Q
 [[ 0.8113721 -0.        -0.       ]
 [-0.         0.8113721 -0.       ]
 [-0.        -0.        -1.6227441]]
NH₄⁺ dipole [-0. -0. -0.]
Q
 [[-0. -0. -0.]
 [-0.  0. -0.]
 [-0. -0.  0.]]
CO₂ dipole [-0.  0. -0.]
Q
 [[ 1.9799187 -0.        -0.       ]
 [-0.         1.9799187 -0.       ]
 [-0.        -0.        -3.9598374]]
```

## 2 · Let the symmetry predict zeros

For every symmetry operation $U$ leaving the charge distribution invariant we must have $`\mu=U\mu`$ and $`M=UMU^{\mathsf T}`$. Inverting CO₂ changes the sign of every odd moment. The even moments survive. Rotation around the molecular axis makes the two transverse eigenvalues equal. In NH₃ a threefold rotation already eliminates any transverse dipole. In NH₄⁺ the equivalent axes force $M$ proportional to the identity, so $Q$ vanishes although $M$ can be large.

```python
for label,(mu,M) in data.items():
    check(mu[:2],0,2e-7)
    check(M,np.diag(np.diag(M)),2e-7)
    check(M[0,0],M[1,1],2e-7)
    if label != "NH₃":
        check(mu,0,2e-7)
check(quadrupole(data["NH₄⁺"][1]),0,2e-7)
print("raw ammonium trace",np.trace(data["NH₄⁺"][1]))
```

```text
raw ammonium trace -9.539290982567572
```

## 3 · Rotate a molecule while holding the detector fixed

For an active rotation $x'=Ux$, insert the rotated vector twice in $`xx^{\mathsf T}`$. The constant matrices can be pulled outside the integral. Orthogonality preserves the trace, hence

```math
\mu'=U\mu,\qquad Q'=UQU^{\mathsf T},\qquad
\det(Q'-\lambda I)=\det(Q-\lambda I).
```

Rotating the **axes** by the same angle instead uses $`U^{\mathsf T}`$ on a fixed physical vector. Coordinates stored as rows require another transpose. A test of the eigenvalues alone cannot detect rotating in the wrong direction. Compare each component after rotating the nuclei and solving RHF again.

```python
U = rotate_y(31)
check(U.T@U,np.eye(3))
check(np.linalg.det(U),1)
for label,(atoms,q) in cases.items():
    moved = [(a,U@np.asarray(r)) for a,r in atoms]
    ur,mr = observe(closed(moved,charge=q))
    mu,M = data[label]
    Q,Qr = quadrupole(M),quadrupole(mr)
    print(label,"rotated μx",ur[0],"rotated Qxz",Qr[0,2])
    check(ur,U@mu,3e-7)
    check(Qr,U@Q@U.T,3e-7)
    check(np.linalg.eigvalsh(Q),np.linalg.eigvalsh(Qr),3e-7)
```

```text
NH₃ rotated μx -0.3414657661078262 rotated Qxz -1.0745985026751415
NH₄⁺ rotated μx -2.2748173508155345e-15 rotated Qxz -8.922732103268394e-15
CO₂ rotated μx -3.2760163854949886e-14 rotated Qxz -2.6222466903730854
```

## 4 · Change the expansion point without moving the nuclei

Move the origin by $a$ in bohr. Every coordinate decreases by $a$. Expanding $`(x-a)(x-a)^{\mathsf T}`$ gives two different cross terms, even for a symmetric moment.

```math
\mu'=\mu-qa,\qquad M'=M-a\mu^{\mathsf T}-\mu a^{\mathsf T}+qaa^{\mathsf T}.
```

The dipole of a neutral system survives any origin shift. Its quadrupole generally changes if the dipole is nonzero. Translating the whole molecule by $+a$ at a fixed origin would give the opposite sign in the linear terms. Here we verify the origin convention by recomputing the integrals with a nonaxial displacement.

```python
def shift(q,mu,M,a):
    return mu-q*a, M-np.outer(a,mu)-np.outer(mu,a)+q*np.outer(a,a)

a = np.array([.3,-.7,.6])
for label,mf in models.items():
    mu,M = data[label]
    predicted = shift(mf.mol.charge,mu,M,a)
    direct = observe(mf,a)
    for left,right in zip(predicted,direct):
        check(left,right)
    print(label,"Δμ",direct[0]-mu,"ΔQzz",quadrupole(direct[1]-M)[2,2])
```

```text
NH₃ Δμ [-0.  0. -0.] ΔQzz 0.7955895676274802
NH₄⁺ Δμ [-0.3  0.7 -0.6] ΔQzz 0.07000000000002515
CO₂ Δμ [ 0. -0.  0.] ΔQzz 1.580957587066223e-13
```

## 5 · Combine the two operations

Rotate first, then move the origin along laboratory z. At fixed angle the resulting dipole component is linear and the quadrupole component is at most quadratic in the displacement $s$.

```math
\mu_z(s)=\mu_z(0)-qs,\qquad Q_{zz}(s)=Q_{zz}(0)-2s\mu_z(0)+qs^2 .
```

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

def origin_view(species="NH₃",angle=20,offset=.7):
    mu,M = data[species]
    U = rotate_y(angle)
    m,B = U@mu,U@M@U.T
    q = cases[species][1]
    def values(s):
        u,v = shift(q,m,B,np.array([0.,0.,s]))
        return u[2],quadrupole(v)[2,2]
    s = np.linspace(-2,2,101)
    curves = np.array([values(k) for k in s]).T
    fig,axs = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,y,v,title,unit in zip(axs,curves,values(offset),["μz","Qzz"],["e bohr","e bohr²"]):
        ax.axhline(0,color=ink,lw=.7)
        ax.plot(s,y,color=teal,lw=2)
        ax.scatter(offset,v,s=60,color=coral,zorder=3)
        ax.set(title=f"{species}   {title} = {v:+.3f}",xlabel="New origin along z / bohr",ylabel=unit)
        if np.ptp(y)<1e-7:
            ax.set_ylim(v-1,v+1)
    show(fig)
origin_view()
```

![Dipole and quadrupole as the expansion centre moves](figures/04-frames-and-origins-1.png)

Try NH₄⁺ at zero displacement and at one bohr. Rotate NH₃ by 90° and test the predicted disappearance of the linear term.

```python
_ = widgets.interact(origin_view,species=list(cases),
                     angle=widgets.IntSlider(value=20,min=0,max=180,continuous_update=False),
                     offset=widgets.FloatSlider(value=.7,min=-2,max=2,step=.1,continuous_update=False))
```

## 6 · Diagnose a misleading agreement

**Exercise.** A colleague rotates CO₂ through 180° about y and obtains identical components. Does this test the rotation code? Both ends are equivalent and the tensor is unchanged, so even an identity implementation would pass. Use a 31° turn with a nonzero predicted cross component and a polar molecule for the vector test. Degenerate eigenvectors can change within their subspace. Compare the projector onto that subspace if eigenvectors matter.

**Read further.** [Buckingham on molecular moments](https://doi.org/10.1002/9780470143582.ch2) develops the multipole convention. Inspect [PySCF’s quadrupole routine](https://pyscf.org/_modules/pyscf/scf/hf.html#quad_moment) for the component ordering and [the molecular integral interface](https://pyscf.org/pyscf_api_docs/pyscf.gto.html) for the origin context manager.

[03 · One electron, two electrons and the energy of a pair](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md)
