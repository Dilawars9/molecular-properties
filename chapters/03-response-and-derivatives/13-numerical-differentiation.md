# 13 · Stable numerical differentiation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/13-numerical-differentiation.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/13-numerical-differentiation.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [11 · Static polarizability from finite fields](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md)

**How small should a finite electric field be?** Recover the signed dipole and polarizability of CO and hydrogen fluoride from the same energy samples. Generate the formulas from polynomial moments, detect changes of electronic state and find where reducing the step loses information.

## 1 · Choose the derivative before the stencil

Clamp both molecules along +z. Take C and F as their respective origins. Use RHF/cc-pVDZ so that the signed dipole can be checked independently by contracting the unperturbed density. At a smooth stationary solution,

```math
E(F)=E_0-\mu_z F-\frac{\alpha_{zz}}{2}F^2
-\frac{\beta_{zzz}}{6}F^3-\frac{\gamma_{zzzz}}{24}F^4+\cdots .
```

Both requested properties require a minus sign when differentiating the total energy. The second derivative is more sensitive to noise. An energy uncertainty of $10^{-11}$ hartree divided by a squared step of $10^{-10}$ already corresponds to 0.1 atomic units of response, before stencil factors.

## 2 · Generate coefficients instead of memorizing them

Let $`x_j`$ be distinct dimensionless offsets. Expand $`E(hx_j)`$ and take a linear combination with weights $`w_j`$.

```math
h^{-m}\sum_j w_j E(hx_j)
=\sum_{k=0}^{\infty} h^{k-m}\frac{E^{(k)}(0)}{k!}
\sum_j w_j x_j^k .
```

Exactness through polynomial degree $n-1$ requires $`\sum_j w_j x_j^k=m!\delta_{km}`$ for $`0\le k\lt n`$. Each power occupies one row and each node one column. A small Vandermonde solve is transparent for three or five nodes. Long stencils need better-conditioned algorithms.

**Run the experiment.** Use a fresh CPU session and Run all. The first cell installs the tested PySCF version on Colab if needed. Each notebook is self-contained. The static figure remains visible on GitHub. Run the control cell in a live kernel to explore it.

**Numerical note.** If the default eigensolver reports an internal error in the small DIIS extrapolation, the setup retries that step with the divide-and-conquer driver. The SCF tolerances and physical Hamiltonian stay fixed.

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
def stencil(nodes, order):
    """Dimensionless finite-difference weights on a short, distinct stencil."""
    import math
    x = np.asarray(nodes,dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.unique(x).size != x.size:
        raise ValueError("Use distinct finite offsets")
    if not isinstance(order,(int,np.integer)) or not 0 <= order < x.size:
        raise ValueError("Need more nodes than the derivative order")
    target = np.zeros(x.size)
    target[order] = math.factorial(order)
    return np.linalg.solve(np.vander(x,increasing=True).T,target)

for size in (3,5):
    x = np.arange(size)-size//2
    for m in (1,2):
        w = stencil(x,m)
        print(size,"nodes, order",m,"weights",w,"noise multiplier",abs(w).sum())
        for k in range(size):
            check(w@x**k,(1 if m==1 else 2) if k==m else 0.)
        first = next(k for k in range(size,size+5) if abs(w@x**k)>1e-9)
        print("first nonzero neglected power of h",first-m)
check(stencil([-1,0,1],2),[1,-2,1])
check(stencil([0,1,2],1),[-1.5,2.,-.5])
```

```text
3 nodes, order 1 weights [-0.5  0.   0.5] noise multiplier 1.0
first nonzero neglected power of h 2
3 nodes, order 2 weights [ 1. -2.  1.] noise multiplier 4.0
first nonzero neglected power of h 2
5 nodes, order 1 weights [ 0.0833333 -0.6666667  0.         0.6666667 -0.0833333] noise multiplier 1.5000000000000002
first nonzero neglected power of h 4
5 nodes, order 2 weights [-0.0833333  1.3333333 -2.5        1.3333333 -0.0833333] noise multiplier 5.333333333333331
first nonzero neglected power of h 4
```

For symmetric nodes the first-derivative weights are odd and the second-derivative weights even. Three points yield quadratic error in both cases. Doubling the number of off-center points yields fourth-order error. If every energy has bounded error $`\eta`$, the derivative error due to those samples is at most $`\eta\sum_j|w_j|/h^m`$. The printed multiplier is the worst-case factor at unit step.

## 3 · Match electronic states before taking differences

Individual occupied orbitals may change sign or rotate among themselves. For the same AO basis the overlap between two occupied spaces is $`O=C_{\rm old}^{\mathsf T} S C_{\rm new}`$. Its singular values are the cosines of the principal angles. A unitary rotation within the space gives all ones. Replacing a column by an orthogonal virtual orbital gives a zero.

A minimum singular value below 0.9 is a deliberately conservative rejection rule for these weak fields. It is a diagnostic, not a proof of state identity. When the nuclei move the two AO bases differ and a cross-geometry overlap is needed.

```python
def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = portable(scf.RHF(mol))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

def occupied_match(old, new, S, minimum=.9):
    """Reject lost occupied directions in a common fixed AO basis."""
    if old.shape != new.shape or old.shape[1] == 0:
        raise ValueError("Occupied dimensions changed or empty")
    sigma = np.linalg.svd(old.conj().T@S@new,compute_uv=False)
    if sigma[-1] < minimum:
        raise ValueError("Occupied subspaces do not match")
    return sigma[-1]

models = {"CO":closed("C 0 0 0; O 0 0 1.1282"),"HF":closed("F 0 0 0; H 0 0 .9168")}
co = models["CO"]
O = co.mo_coeff[:,co.mo_occ>0]
S = co.get_ovlp()
check(occupied_match(O,-O[:,::-1],S),1.)
wrong = O.copy()
wrong[:,-1] = co.mo_coeff[:,co.mo_occ==0][:,0]
try:
    occupied_match(O,wrong,S)
except ValueError as reason:
    print("Deliberate occupied–virtual swap rejected",reason)
else:
    raise AssertionError("State switch went undetected")
```

```text
Deliberate occupied–virtual swap rejected Occupied subspaces do not match
```

## 4 · Control the electronic error

Apply $+Fz$ to the electronic Hamiltonian and add the nuclear field energy $`-F\mu_z^{\rm nuc}`$ once. Start every calculation from the same reference density. Force both energy and orbital-gradient tolerances explicitly. Cache energies so the two derivative orders and all stencils use the very same SCF solutions.

```python
from functools import lru_cache
def sampler(mf,mode):
    m = mf.mol
    z = m.intor("int1e_r")[2]
    zn = m.atom_charges()@m.atom_coords()[:,2]
    occ = mf.mo_coeff[:,mf.mo_occ>0]
    S = mf.get_ovlp()
    @lru_cache(None)
    def evaluate(F):
        f = portable(scf.RHF(m))
        core = mf.get_hcore()+F*z
        f.get_hcore = lambda *args: core
        f.conv_tol,f.conv_tol_grad = (1e-7,1e-4) if mode=="loose" else (1e-13,1e-9)
        f.kernel(dm0=mf.make_rdm1())
        if not f.converged:
            raise RuntimeError(f"SCF failed at {F}")
        overlap = occupied_match(occ,f.mo_coeff[:,f.mo_occ>0],S)
        mu = zn-np.einsum("ij,ji",f.make_rdm1(),z)
        return f.e_tot-F*zn,mu,overlap
    return evaluate
samples = {(name,mode):sampler(mf,mode) for name,mf in models.items()
           for mode in ("tight","loose")}
for key,f in samples.items():
    print(key,"E, μz, smallest overlap at 0.01 au",f(.01))
```

```text
('CO', 'tight') E, μz, smallest overlap at 0.01 au (np.float64(-112.74898571551877), np.float64(0.030817261606486568), np.float64(0.9999413630061889))
('CO', 'loose') E, μz, smallest overlap at 0.01 au (np.float64(-112.74898571523683), np.float64(0.03080826828302108), np.float64(0.9999413102445759))
('HF', 'tight') E, μz, smallest overlap at 0.01 au (np.float64(-100.02728606025622), np.float64(0.8064005058855663), np.float64(0.9999515028057298))
('HF', 'loose') E, μz, smallest overlap at 0.01 au (np.float64(-100.02728606022905), np.float64(0.8063994300776876), np.float64(0.9999515140236199))
```

## 5 · Richardson extrapolation and a second route

If $`D(h)=D_*+a h^2+b h^4+\cdots`$, eliminate a between $D(h)$ and $D(2h)$.

```math
D_{\rm R}(h)=\frac{4D(h)-D(2h)}{3}=D_*-4b h^4+O(h^6).
```

With centered three-point inputs this produces the same weights as the five-point formula on the same nodes. Agreement between those two expressions checks implementation. For a stronger check obtain $`\mu_z`$ directly and $`\alpha_{zz}`$ from the first derivative of the **dipole**, which divides by one fewer power of h. Chapter 14 will remove the field step entirely for water.

```python
def estimates(f,h,m):
    x = np.arange(-2,3)
    values = np.array([f(k*h)[0] for k in x])
    y = values-values[2]
    w = stencil([-1,0,1],m)
    small = -w@y[1:4]/h**m
    large = -w@y[::2]/(2*h)**m
    rich = (4*small-large)/3
    five = -stencil(x,m)@y/h**m
    check(rich,five,1e-7)
    return small,rich

def reference(f):
    def slope(h):
        return (f(h)[1]-f(-h)[1])/(2*h)
    return np.array([f(0.)[1],(4*slope(.0005)-slope(.001))/3])

targets = {k:reference(samples[k,"tight"]) for k in models}
steps = .01/2**np.arange(16)
errors = {}
for (name,mode),f in samples.items():
    table = np.array([[estimates(f,h,m) for m in (1,2)] for h in steps])
    errors[name,mode] = abs(table-targets[name][None,:,None])
    print(name,mode,"reference μ, α",targets[name])
    print("best sampled h by derivative and stencil\n",steps[errors[name,mode].argmin(axis=0)])
    if mode=="tight":
        check(table[3,0,1],targets[name][0],2e-6)
        check(table[3,1,1],targets[name][1],5e-4)
```

```text
CO tight reference μ, α [-0.0919055 12.1732728]
best sampled h by derivative and stencil
 [[0.0000049 0.00125  ]
 [0.0001563 0.01     ]]
```

```text
CO loose reference μ, α [-0.0919055 12.1732728]
best sampled h by derivative and stencil
 [[0.0000195 0.00125  ]
 [0.005     0.005    ]]
```

```text
HF tight reference μ, α [0.7668647 4.0161658]
best sampled h by derivative and stencil
 [[0.0000098 0.00125  ]
 [0.0000781 0.0025   ]]
HF loose reference μ, α [0.7668647 4.0161658]
best sampled h by derivative and stencil
 [[0.0000098 0.00125  ]
 [0.0025    0.005    ]]
```

Subtracting the central energy first removes the large constant from the weighted sum. It cannot recover digits already lost when storing an SCF energy. Inspect several neighboring steps. A single unusually accurate value may be a cancellation of errors.

## 6 · Explore the convergence window

The horizontal axis increases toward stronger fields. The left side tests floating-point and SCF noise. The right side tests departure from the weak-field limit. Only exact zeros are lifted to a plotting floor.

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

def step_view(species="CO",precision="tight"):
    fig,axes = plt.subplots(1,2,figsize=(9.5,3.8),layout="constrained")
    for m,ax in enumerate(axes):
        for j,color,label in [(0,ink,"Three nodes"),(1,teal,"Richardson")]:
            y = errors[species,precision][:,m,j]
            ax.loglog(steps,np.maximum(y,1e-15),"o-",ms=3,color=color,label=label)
        ax.set(title=species+("   ·   dipole" if m==0 else "   ·   polarizability"),
               xlabel="Field step / au",ylabel="Absolute discrepancy / au")
        ax.grid(alpha=.15)
    axes[0].legend(frameon=False)
    show(fig)
step_view()
```

![Field-step errors in the signed dipole and static polarizability of carbon monoxide](figures/13-numerical-differentiation-1.png)

Change the tolerances without changing the steps. Compare the region where several adjacent estimates agree. Can a higher-order stencil compensate for orbitals that have barely responded to the field?

```python
_ = widgets.interact(step_view,species=list(models),precision=["tight","loose"])
```

**Exercise with a prediction.** Balance truncation $a h^p$ against error $`b\eta/h^m`$ by differentiating their sum. The minimizing scale is $`h_*=(mb\eta/(pa))^{1/(p+m)}`$ for positive a and b. With second-order truncation and a second derivative, reducing the energy noise by a factor of 16 halves this scale. Real SCF errors can be correlated, so test this scaling before using it.

**Source tour.** Compare the small linear solve with [Fornberg's recursive method](https://doi.org/10.1090/S0025-5718-1988-0935077-0). Locate energy and orbital-gradient convergence in [PySCF's SCF driver](https://pyscf.org/_modules/pyscf/scf/hf.html). See [Helgaker et al.](https://doi.org/10.1021/cr2002239) for the connection to analytic response.

[12 · Induction and the limits of a point model](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/12-induction.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)
