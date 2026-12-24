# 45 · Natural transition orbitals

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/45-natural-transition-orbitals.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/45-natural-transition-orbitals.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [44 · Transition and difference densities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md)

How much of a transition survives in one orbital picture? Use a nearly single-pair excitation of formaldehyde and a mixed excitation of pyridine to compare three criteria. We will measure retained weight, error in the transition kernel and error in the observable dipole.

## 1 · What is being compressed?

A spin-adapted CIS state has a rectangular coefficient matrix $X$ with one row per occupied orbital and one column per virtual orbital. In the notation of Chapter 44 the directed AO transition matrix is $`T=\sqrt{2}\,OXV^\mathsf{T}`$. Its two-point kernel has one coordinate for a hole and one for a particle. Setting those coordinates equal gives the local transition density and loses information. Perform the compression before that step.

Use the same RHF/6-31G model for both systems. Pyridine is planar here. Its coordinates in Å come from an ETKDGv3 start and MMFF94 optimization followed by projection onto the best-fit plane. The second molecule illustrates many competing orbital pairs even at this modest basis size. Diagonalize the entire CIS matrix to avoid selecting states by an iterative solver's starting guesses.

**Scope.** Use real orbitals and real CIS coefficients throughout this implementation. Phase choices for a complex SVD require explicit conjugation conventions in both the reconstruction and the density products. A complex input is rejected here.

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


def closed(atoms,basis="6-31g",charge=0):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,charge=charge,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f



form = [("C",(0.,0.,0.)),("O",(0.,0.,1.208)),
        ("H",(.94,0.,-.584)),("H",(-.94,0.,-.584))]


pyridine = [
    ("N",(-0.000000,1.613299,0.000000)),
    ("C",(-1.149481,0.903642,0.000000)),
    ("C",(-1.200440,-0.481228,0.000000)),
    ("C",(0.000000,-1.183880,0.000000)),
    ("C",(1.200441,-0.481228,0.000000)),
    ("C",(1.149481,0.903642,0.000000)),
    ("H",(-2.059196,1.497049,0.000000)),
    ("H",(-2.152690,-0.999168,0.000000)),
    ("H",(-0.000000,-2.270007,0.000000)),
    ("H",(2.152690,-0.999169,0.000000)),
    ("H",(2.059195,1.497049,0.000000)),
]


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

def singlet_lines(energies,P,pairs):
    """Real singlet transition dipoles and isotropic length oscillator strengths."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (energies,P,pairs)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    mu = -np.sqrt(2)*P.T@pairs
    return mu,(2./3)*np.asarray(energies)*np.sum(mu**2,axis=1)

from scipy.constants import physical_constants
ev = physical_constants["Hartree energy in eV"][0]
def cis(f):
    A,_,d = optical_blocks(f)
    O,V,_ = orbital_space(f)
    w,Z = eigh(A,driver="evd")
    assert w[0]>0
    mu,strength = singlet_lines(w,Z,d)
    return O,V,w,Z.T.reshape(-1,O.shape[1],V.shape[1]),mu,strength


systems = {"Pyridine":pyridine,"Formaldehyde":form}
cases = {}
for name,coords in systems.items():
    f = closed(coords)
    O,V,w,X,mu,s = cis(f)
    # Same comparison rule in both systems. Retain the first six roots.
    count = [1/np.sum(np.linalg.svd(x,compute_uv=False)**4) for x in X[:6]]
    k = int(np.argmax(count)) if name=="Pyridine" else 0
    cases[name] = f,O,V,w[k],X[k],mu[k]
    print(name,"root",k+1,"eV, oscillator strength, effective pairs")
    print(np.c_[w[:6]*ev,s[:6],count])
```

```text
Pyridine root 6 eV, oscillator strength, effective pairs
[[5.9495329 0.0140704 1.0140244]
 [6.5478543 0.0517622 1.7144833]
 [6.8913261 0.0041589 2.1647713]
 [7.5566745 0.        1.0401435]
 [8.8781848 0.948176  1.9141124]
 [8.8997909 1.02088   2.3267035]]
Formaldehyde root 1 eV, oscillator strength, effective pairs
[[ 4.2997273  0.         1.0024117]
 [ 9.4318674  0.0033024  1.0024354]
 [10.2553985  0.2397037  1.3165334]
 [11.660952   0.         1.0115352]
 [11.7480596  0.3899612  1.0103357]
 [13.0652037  0.004623   1.0097614]]
```

## 2 · Derive the paired orbitals

Diagonalize $`XX^\mathsf{T}u_p=s_p^2 u_p`$. For every positive eigenvalue set $`v_p=X^\mathsf{T}u_p/s_p`$. Multiplying through shows $`Xv_p=s_pu_p`$ and $`v_p^\mathsf{T}v_q=\delta_{pq}`$. This is precisely the thin singular value decomposition,

```math
X=U\,\mathrm{diag}(s)\,W^\mathsf{T},\qquad
h=OU,\quad p=VW,\quad w_j=s_j^2 .
```

Both sets are orthonormal in the $S$ metric. The hole matrix becomes $`h\,\mathrm{diag}(w)\,h^\mathsf{T}`$, and the particle matrix uses $p$ with the same weights. The trace condition $`\sum_j w_j=1`$ leads to the participation ratio $`1/\sum_j w_j^2`$. It equals $m$ for $m$ equal nonzero weights. The transition uses **square roots** of the weights.

A direct SVD on the AO coefficients would optimize an arbitrary Euclidean coefficient norm. To see the correct norm, evaluate the squared kernel integrated over both coordinates. Each orbital product produces an overlap integral, giving

```math
\|T\|_S^2=\mathrm{Tr}(T^\mathsf{T} S T S)=2\sum_j w_j .
```

```python
def transition_pairs(O,V,X):
    """Thin SVD. Return normalized hole and particle orbitals and squared weights."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (O,V,X)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    if not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Use a unit CIS amplitude for pair weights")
    U,s,VT = np.linalg.svd(X,full_matrices=False)
    return O@U,V@VT.T,s*s

def cis_densities(O,V,X):
    """Directed singlet transition, hole and particle AO matrices, unit CIS norm."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (O,V,X)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    if X.shape!=(O.shape[1],V.shape[1]) or not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Expected a unit occupied-by-virtual CIS amplitude")
    return np.sqrt(2)*O@X@V.T,O@(X@X.T)@O.T,V@(X.T@X)@V.T

def metric2(T,S):
    return np.trace(T.T@S@T@S)
pairs = {}
for name,(f,O,V,e,x,mu) in cases.items():
    S = f.get_ovlp()
    h,p,w = transition_pairs(O,V,x)
    pairs[name] = h,p,w
    check(w.sum(),1.)
    check(h.T@S@h,np.eye(len(w)))
    check(p.T@S@p,np.eye(len(w)))
    T,H,P = cis_densities(O,V,x)
    check(np.sqrt(2)*(h*np.sqrt(w))@p.T,T)
    check((h*w)@h.T,H)
    check((p*w)@p.T,P)
    check(metric2(T,S),2.)
    print(name,"first four weights",w[:4])
```

```text
Pyridine first four weights [0.4904673 0.4338689 0.022131  0.0136102]
Formaldehyde first four weights [0.9987956 0.0011932 0.0000112 0.       ]
```

## 3 · How many pairs does a spectrum need?

Among all matrices of rank $r$ the truncated SVD minimizes the Frobenius error. To see why, project onto any $r$-dimensional hole subspace with projector $`\Pi`$. The closest matrix there is $`\Pi X`$ by orthogonality. The captured norm is $`\sum_j w_j u_j^\mathsf{T}\Pi u_j`$. Each coefficient lies between zero and one and the total available projector trace is $r$. The largest possible captured norm therefore comes from the leading $r$ columns.

```math
\frac{\|T-T_r\|_S}{\|T\|_S}=\sqrt{\sum_{j>r} w_j},\qquad
\mu_r=-\sqrt{2}\sum_{j=1}^{r}\sqrt{w_j}\,h_j^\mathsf{T}\mathbf r p_j .
```

Dipoles add coherently. The partial moment can overshoot and then decrease. Do not renormalize the retained amplitudes when measuring their contribution. Use an absolute dipole error for dark transitions.

```python
errors = {}
for name,(h,p,w) in pairs.items():
    f,O,V,e,x,mu = cases[name]
    S,r = f.get_ovlp(),f.mol.intor("int1e_r")
    T = np.sqrt(2)*O@x@V.T
    pieces = -np.sqrt(2*w)[:,None]*np.einsum("pj,xpq,qj->jx",h,r,p)
    cumulative = pieces.cumsum(axis=0)
    check(cumulative[-1],mu)
    tail = np.array([w[i+1:].sum() for i in range(len(w))])
    for i in range(1,len(w)+1):
        residue = T-np.sqrt(2)*(h[:,:i]*np.sqrt(w[:i]))@p[:,:i].T
        check(metric2(residue,S),2*tail[i-1])
    errors[name] = np.sqrt(tail),np.linalg.norm(cumulative-mu,axis=1)
    print(name,"minimum pairs for 99% weight",1+np.searchsorted(w.cumsum(),.99))
    print("partial dipoles / au",cumulative[:3])
```

```text
Pyridine minimum pairs for 99% weight 8
partial dipoles / au [[-0.0000332  1.3977795 -0.       ]
 [-0.0000888  2.7245617 -0.       ]
 [-0.0000782  2.5176952 -0.       ]]
Formaldehyde minimum pairs for 99% weight 1
partial dipoles / au [[-0. -0.  0.]
 [-0. -0.  0.]
 [-0. -0.  0.]]
```

## 4 · What should agree with PySCF?

Pass a copy of the chosen vector using the restricted one-spin convention. `get_nto` normalizes the excitation block and can modify its input. Its state index below refers to our one-entry list. Compare the span of the retained holes and particles using the singular values of $`C_1^\mathsf{T}SC_2`$. These are cosines of principal angles. All should be one when both spaces coincide. A column sign has no physical significance, but relative signs between the partners matter for reconstructing $T$.

```python
for name,(h,p,w) in pairs.items():
    f,O,V,e,x,mu = cases[name]
    td = f.TDA()
    td.e,td.xy = np.array([e]),[(x.copy()/np.sqrt(2),0)]
    ref,C = td.get_nto(state=1,verbose=0)
    check(ref,w)
    n = O.shape[1]
    for k in (1,2,3):
        if w[k-1]-w[k]<1e-7:
            continue
        for a,b in [(h,C[:,:n]),(p,C[:,n:])]:
            cross = a[:,:k].T@f.get_ovlp()@b[:,:k]
            check(np.linalg.svd(cross,compute_uv=False),1.)
    print(name,"maximum weight error",abs(w-ref).max())
```

```text
Pyridine maximum weight error 1.7208456881689926e-15
Formaldehyde maximum weight error 8.881784197001252e-16
```

### A controlled degeneracy

Take two molecular pairs but **replace** their amplitudes by equal ones for this test alone. An orthogonal transformation $R$ on both sides gives $`(hR)(pR)^\mathsf{T}=hp^\mathsf{T}`$. Individual pictures rotate. A one-pair cutoff through a tied group has no unique answer.

```python
h,p,w = pairs["Pyridine"]
R = np.array([[.8,-.6],[.6,.8]])
h2,p2 = h[:,:2],p[:,:2]
check((h2@R)@(p2@R).T,h2@p2.T)
check((h2@R)@(h2@R).T,h2@h2.T)
assert np.linalg.norm(h2[:,0]-(h2@R)[:,0])>.01
```

## 5 · Move the cutoff

The right panel uses separate units for the relative kernel error and the absolute dipole error. Their numerical magnitudes are meaningful only on their respective axes.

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

def nto_view(system="Pyridine",retain=2):
    w = pairs[system][2]
    a,b = errors[system]
    n = np.arange(1,len(w)+1)
    fig,(left,right) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    left.bar(n,w,color=np.where(n<=retain,teal,"#ced8df"))
    left.set(title=f"{system} · {100*w[:retain].sum():.2f}% retained",
             xlabel="Orbital pair",ylabel="Squared singular value")
    right.plot(n,a,"o-",color=teal,ms=4)
    right.axvline(retain,ls=":",color=ink)
    right.set(title="Error after truncation",xlabel="Pairs retained",ylabel="Relative kernel error")
    right.yaxis.label.set_color(teal)
    t = right.twinx()
    t.plot(n,b,".-",color=coral)
    t.set_ylabel("Dipole error / au",color=coral)
    t.set_ylim(0,max(.001,b.max()*1.1))
    show(fig)
nto_view()
```

![Natural transition orbital weights and error from truncating a transition matrix](figures/45-natural-transition-orbitals-1.png)

Compare the first eight pairs shared by the two controls. All pairs enter the preceding reconstruction tests.

```python
_ = widgets.interact(nto_view,system=list(cases),retain=(1,8))
```

**Research exercise.** Replace the selected pyridine state by its nearby bright neighbor. Compare the minimum ranks required for 99% weight and for a dipole within 0.01 au. In TDHF, an SVD of normalized $X$ and one of $X+Y$ answer different questions. State the convention before quoting a weight.

- [Martin, JCP (2003)](https://doi.org/10.1063/1.1558471) · Natural transition orbitals and compact representations.
- [PySCF restricted source](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) · Inspect the normalization and orbital sorting in `get_nto`.
- [Head-Gordon and co-workers (1995)](https://doi.org/10.1021/j100039a012) · Compare with decompositions of the density difference.

[44 · Transition and difference densities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [46 · Excited-state permanent dipoles](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md)
