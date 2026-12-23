# 14 · Coupled-perturbed Hartree–Fock

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/14-coupled-perturbed-hf.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/14-coupled-perturbed-hf.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [11 · Static polarizability from finite fields](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md) · [13 · Stable numerical differentiation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/13-numerical-differentiation.md)

**How much of water's response comes from the orbitals talking to one another?** Differentiate the restricted Hartree–Fock equations, build the coupled-perturbed Hartree–Fock (CPHF) matrix from four-index integrals and solve three field perturbations at once. Verify the answer by an iterative AO calculation and by finite fields.

## 1 · Choose independent coordinates

Use the water geometry of Chapter 11 with RHF/cc-pVDZ. Let O and V denote matrices of occupied and virtual columns, with spatial orbital indices i,j and a,b respectively. Write the first derivative of occupied orbital i with respect to a field component as

```math
|i'\rangle=\sum_a|a\rangle X_{ia}.
```

At fixed geometry orthonormality permits an arbitrary antisymmetric occupied rotation. It cancels from the projector, so we set it to zero. Real closed-shell orbitals give

```math
D=2OO^{\mathsf T},\qquad
D'=2(VX^{\mathsf T}O^{\mathsf T}+OXV^{\mathsf T}).
```

Store independent variables in occupied-major order. The flat index is $`i n_v+a`$, with the local virtual index starting at zero. There are far fewer unknowns than entries in a density matrix.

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
from pyscf import ao2mo
from pyscf.tdscf import rhf as td
def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = portable(scf.RHF(mol))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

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

mf = closed(water())
O,V,gaps = orbital_space(mf)
no,nv = gaps.shape
n = gaps.size
C = np.column_stack([O,V])
r = mf.mol.intor("int1e_r",comp=3)
d = pair_vectors(O,V,r)
print("O, V, positive gaps, drives",O.shape,V.shape,gaps.shape,d.shape)
print("smallest orbital gap / Eh",gaps.min())
check(d[2*nv+1,2],O[:,2]@r[2]@V[:,1])
```

```text
O, V, positive gaps, drives (24, 5) (24, 19) (5, 19) (95, 3)
smallest orbital gap / Eh 0.6787298675179496
```

## 2 · Differentiate the stationary equations

Project the derivative of $`FC_i=SC_i\epsilon_i`$ on virtual a. The orbital energy derivative multiplies a zero overlap. Since S is fixed,

```math
(\epsilon_a-\epsilon_i)X_{ia}+\langle a|G[D']|i\rangle
=-\langle a|r_k|i\rangle,\qquad
G[D]=J[D]-\tfrac12K[D].
```

Use chemists' integrals $(pq|rs)$ with p,q at the same electron. Differentiating the Coulomb contraction yields two equal terms from the two sides of the density, each weighted by the occupancy two. Differentiating exchange gives two distinct permutations with coefficient minus one.

```math
\begin{aligned}
H_{ia,jb}={}&(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
+4(ia|jb)\\[0pt]
&-(ij|ab)-(ib|ja).
\end{aligned}
```

This H is the static singlet response matrix. The full RHF energy Hessian with respect to these real rotation parameters is $4H$ under our convention. Distinguishing these normalizations matters when comparing libraries.

## 3 · Transform the integrals and separate A and B

For a transparent small-system implementation apply the four coefficient factors directly. Each Greek index is summed once against the corresponding MO column.

```math
(pq|rs)=\sum_{\mu\nu\lambda\sigma}
 C_{\mu p}C_{\nu q}C_{\lambda r}C_{\sigma s}(\mu\nu|\lambda\sigma).
```

For larger systems avoid storing all $`n_{\rm AO}^4`$ elements. Here we deliberately retain them to inspect individual permutations and compare against PySCF's packed transformation.

```python
eri_ao = mf.mol.intor("int2e",aosym="s1")
eri = np.einsum("uvwx,up,vq,wr,xs->pqrs",eri_ao,C,C,C,C,optimize=True)
check(eri,ao2mo.kernel(mf.mol,C,compact=False).reshape(eri.shape))
print("MO tensor",eri.shape,"MiB",eri.nbytes/2**20)
```

```text
MO tensor (24, 24, 24, 24) MiB 2.53125
```

Define the two blocks in the singlet convention used by `get_ab`. Integral symmetry makes $(ia|bj)=(ia|jb)$ in this real basis.

```math
\begin{aligned}
A_{ia,jb}&=\Delta_{ia}\delta_{ij}\delta_{ab}+2(ia|jb)-(ij|ab),\\[0pt]
B_{ia,jb}&=2(ia|jb)-(ib|ja),\qquad H=A+B .
\end{aligned}
```

Check them separately. Errors in the two blocks can cancel when added. Omitting B would change the static equation.

```python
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

A,B = singlet_blocks(eri,gaps)
refA,refB = td.get_ab(mf)
check(A,refA)
check(B,refB)
H = (A+B).reshape(n,n)
check(H,H.T)
print("A, B shapes",A.shape,B.shape,"extreme eigenvalues",np.linalg.eigvalsh(H)[[0,-1]])
assert np.linalg.eigvalsh(H)[0]>0
```

```text
A, B shapes (5, 19, 5, 19) (5, 19, 5, 19) extreme eigenvalues [ 0.3504499 23.8244368]
```

## 4 · Solve for the molecular response

Stack the three driving terms into d. A linear solver can use a single factorization for all three right-hand sides. Contraction of the induced density with the electronic dipole gives another factor four from occupancy and the two equal bra and ket contributions.

```math
HX=-d,\qquad \alpha_{kl}=-4\sum_{ia}d_{ia,k}X_{ia,l},
\qquad \alpha=4d^{\mathsf T}H^{-1}d .
```

The inverse is notation. Compute X by solving the system. Positive H implies nonnegative directional response. Reversing the sign of any orbital changes a row of d and the corresponding response amplitudes, leaving the final property invariant.

```python
X = np.linalg.solve(H,-d)
alpha = -4*d.T@X
independent = 4*d.T@(d/gaps.ravel()[:,None])
check(H@X,-d,1e-11)
check(alpha,alpha.T)
print("independent / au\n",independent,"\nrelaxed / au\n",alpha)
def induced_density(x):
    side = O@x.reshape(no,nv)@V.T
    return 2*(side+side.T)
for k in range(3):
    D1 = induced_density(X[:,k])
    check(np.trace(D1@mf.get_ovlp()),0)
    check(-np.einsum("xpq,qp->x",r,D1),alpha[:,k])
```

```text
independent / au
 [[ 5.6129556 -0.        -0.       ]
 [-0.         2.4912868 -0.       ]
 [-0.        -0.         4.3183207]]
relaxed / au
 [[ 6.9060486  0.        -0.       ]
 [ 0.         3.0403467 -0.       ]
 [-0.        -0.         5.0853895]]
```

## 5 · Apply the matrix without forming it

For a trial x, construct the density derivative, apply the AO Coulomb and exchange contractions and project back. This path never reads the transformed ERIs. Compare on a random direction before solving, since an incorrect operator can accidentally agree on a symmetry-restricted field.

```python
def apply(x):
    D1 = induced_density(x)
    J = np.einsum("pqrs,rs->pq",eri_ao,D1)
    K = np.einsum("prqs,rs->pq",eri_ao,D1)
    return gaps.ravel()*x+(O.T@(J-.5*K)@V).ravel()

trial = np.random.default_rng(14).normal(size=n)
check(apply(trial),H@trial,1e-9)
```

Use preconditioned conjugate gradients. At a current estimate x, let $r=b-Hx$ and $z=M^{-1}r$ with M the diagonal matrix of bare gaps. Starting with $p=z$, minimize the quadratic along p. Update the search direction to be conjugate to its predecessor.

```math
s=\frac{r^{\mathsf T}z}{p^{\mathsf T}Hp},\quad
x'=x+sp,\quad r'=r-sHp,\quad
p'=z'+\frac{r'^{\mathsf T}z'}{r^{\mathsf T}z}p .
```

This algorithm assumes positive curvature. A nonpositive denominator calls for checking stability and the operator implementation.

```python
def cg_response(action, rhs, diagonal, tol=1e-10, limit=250):
    """Diagonal-preconditioned conjugate gradients for real positive curvature."""
    d,b = np.asarray(diagonal),np.asarray(rhs)
    if b.ndim != 1 or b.shape != d.shape or np.any(d<=0) or tol<=0:
        raise ValueError("Use equal-length vectors, positive diagonal and tolerance")
    x = np.zeros_like(b,dtype=float)
    r = b.copy()
    errors = [np.linalg.norm(r)]
    if errors[-1] <= tol:
        return x,np.array(errors)
    p = r/d
    rz = r@p
    for _ in range(limit):
        Ap = action(p)
        if p@Ap <= 0:
            raise ValueError("Nonpositive search curvature")
        step = rz/(p@Ap)
        x += step*p
        r = r-step*Ap
        errors.append(np.linalg.norm(r))
        if errors[-1] <= tol:
            return x,np.array(errors)
        new = r@(r/d)
        p = r/d+(new/rz)*p
        rz = new
    raise RuntimeError("Response did not converge")

for k in range(3):
    x,history = cg_response(apply,-d[:,k],gaps.ravel())
    check(x,X[:,k],2e-8)
    print("axis, iterations, true residual",k,len(history)-1,np.linalg.norm(apply(x)+d[:,k]))
```

```text
axis, iterations, true residual 0 11 5.764180356382888e-11
axis, iterations, true residual 1 11 2.978610926487192e-11
axis, iterations, true residual 2 12 6.85889614488269e-11
```

## 6 · Check against reconverged fields

Chapter 11 used a finite change in the Hamiltonian. Repeat that experiment with identical geometry and basis. The response calculation above used only zero-field orbitals.

```python
def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)

def field_calculator(mf):
    mol = mf.mol
    r = mol.intor("int1e_r",comp=3)
    nuclear = mol.atom_charges()@mol.atom_coords()
    core = mf.get_hcore()
    D0 = mf.make_rdm1()
    cache = {}
    def evaluate(F):
        key = tuple(F)
        if key not in cache:
            shifted = core+np.einsum("i,ipq->pq",F,r)
            trial = portable(scf.RHF(mol))
            trial.get_hcore = lambda *args: shifted
            trial.conv_tol,trial.conv_tol_grad = 1e-13,1e-9
            trial.kernel(dm0=D0)
            if not trial.converged:
                raise RuntimeError(f"Field calculation failed at {key}")
            D = trial.make_rdm1()
            check(expectation(D,mol.intor("int1e_ovlp")),mol.nelectron)
            cache[key] = (trial.e_tot-F@nuclear,nuclear-expectation(D,r))
        return cache[key]
    return evaluate


evaluate = field_calculator(mf)
def central(h):
    return np.column_stack([(evaluate(h*u)[1]-evaluate(-h*u)[1])/(2*h) for u in np.eye(3)])
fd = (4*central(.001)-central(.002))/3
print("finite field minus CPHF / au\n",fd-alpha)
check(fd,alpha,5e-5)
```

```text
finite field minus CPHF / au
 [[-0.0000001 -0.        -0.       ]
 [-0.         0.0000003 -0.       ]
 [ 0.         0.        -0.0000005]]
```

## 7 · Turn on the induced potential

Interpolate $`H(s)=\Delta+s(H-\Delta)`$ while holding the converged orbitals fixed. This is a diagnostic of feedback. Intermediate values are not new self-consistent electronic models. The right panel resolves the selected component into the largest signed pair contributions. These depend on the chosen orbital representation.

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

def coupling_view(strength=1.,axis="z"):
    k = "xyz".index(axis)
    matrix = (1-strength)*np.diag(gaps.ravel())+strength*H
    Y = np.linalg.solve(matrix,-d)
    vals = np.diag(-4*d.T@Y)
    parts = -4*d[:,k]*Y[:,k]
    top = np.argsort(abs(parts))[-7:]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    idx = np.arange(3)
    a.bar(idx-.18,np.diag(independent),.36,color=ink,label="Bare")
    a.bar(idx+.18,vals,.36,color=teal,label="Selected")
    a.set(xticks=idx,xticklabels=list("xyz"),ylabel="Polarizability / au",title=f"Feedback fraction {strength:.2f}")
    a.legend(frameon=False)
    b.barh(range(len(top)),parts[top],color=np.where(parts[top]>0,teal,coral))
    b.set(yticks=range(len(top)),yticklabels=[f"{i//nv} → {no+i%nv}" for i in top],
          xlabel="Contribution / au",title=f"Largest pairs   ·   {axis}{axis}")
    show(fig)
coupling_view()
```

![Relaxation of the water polarizability and contributions of coupled orbital pairs](figures/14-coupled-perturbed-hf-1.png)

Use zero and full coupling for each axis. The pair labels count absolute MO indices from zero. Check that the sum over **all** pairs equals the selected component.

```python
_ = widgets.interact(coupling_view,strength=widgets.FloatSlider(value=1.,min=0,max=1,step=.05,continuous_update=False),axis=["z","x","y"])
```

**Exercise with a prediction.** Replace H by its diagonal. The answer differs from the bare-gap model because each diagonal entry also contains two-electron terms. Compare that approximation with the exact response and explain why the largest single pair need not capture the total.

**Source tour.** See [Pople and co-workers on derivative methods](https://doi.org/10.1002/qua.560160825). Compare the array axes in [PySCF's singlet A and B](https://pyscf.org/_modules/pyscf/tdscf/rhf.html#get_ab) and [CPHF solver](https://pyscf.org/_modules/pyscf/scf/cphf.html). The latter uses virtual-major first-order amplitudes and can include an overlap derivative.

[13 · Stable numerical differentiation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [15 · Coupled-perturbed Kohn–Sham](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md)
