# 46 · Excited-state permanent dipoles

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/46-excited-state-dipoles.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/46-excited-state-dipoles.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [16 · Adjoints, Lagrangians and Z-vectors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [44 · Transition and difference densities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [45 · Natural transition orbitals](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md)

Can we read the permanent dipole of a photoexcited molecule from its CIS density? Compare three calculations on formaldehyde and s-trans acrolein. Keep nuclei fixed, relax the reference orbitals in an applied field and verify that each energy belongs to the intended electronic state.

## 1 · A derivative and an expectation

Define the field coupling as $`-\mathbf F\cdot\hat\mu`$. The electronic one-body matrix gains $`F_u r_u`$ and the nuclear energy loses $`F_u\sum_A Z_A R_{Au}`$. A vertical excited energy is $`E_k=E_0+\omega_k`$. Its dipole therefore obeys

```math
\mu_{k,u}=-\frac{dE_0}{dF_u}-\frac{d\omega_k}{dF_u}
=\mu_{0,u}+\Delta\mu_{k,u}.
```

For normalized eigenvectors of symmetric $A$, differentiation of $`AX_k=\omega_k X_k`$ followed by left multiplication by $`X_k^\mathsf{T}`$ cancels the eigenvector derivative. What remains is $`X_k^\mathsf{T}(dA/dF_u)X_k`$. The derivative of $A$ includes the response of the RHF orbitals. They were optimized for $`E_0`$, so the full excited energy need not be stationary in those variables.

Freeze the orbitals instead. With Chapter 44's hole $H$ and particle $P$, the direct expectation in the CIS wavefunction is

```math
\mu_k^{\rm fixed}=\mu_0-\mathrm{Tr}[(P-H)\mathbf r].
```

We evaluate this expression twice. In the orbital basis the matrix action of a symmetric one-body operator after subtracting its ground scalar is $`Y b_{vv}^\mathsf{T}-b_{oo}^\mathsf{T}Y`$. Contract with a second amplitude for off-diagonal transitions too.

**Domain of the overlap test.** All orbital frames, amplitudes and Cartesian operator blocks in this derivation are finite and real. The determinant products and excited-state contractions below enforce that restriction before using ordinary transposes.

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


acrolein = [
    ("C",(-1.215866,-0.152693,0.000000)),
    ("C",(-0.057615,0.515741,0.000000)),
    ("C",(1.230901,-0.204319,0.000000)),
    ("O",(2.296551,0.398613,0.000000)),
    ("H",(-1.264795,-1.237135,0.000000)),
    ("H",(-2.158372,0.387097,0.000000)),
    ("H",(-0.007792,1.598271,0.000000)),
    ("H",(1.176989,-1.305575,0.000000)),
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


def cis_densities(O,V,X):
    """Directed singlet transition, hole and particle AO matrices, unit CIS norm."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (O,V,X)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    if X.shape!=(O.shape[1],V.shape[1]) or not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Expected a unit occupied-by-virtual CIS amplitude")
    return np.sqrt(2)*O@X@V.T,O@(X@X.T)@O.T,V@(X.T@X)@V.T

def cis_operator(X,Y,oo,vv):
    """Excited-to-excited one-body matrix element minus the ground scalar times overlap."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (X,Y,oo,vv)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    return np.sum(X*(Y@vv.T-oo.T@Y))

debye = 2.54174647
def zero_field(atoms):
    f = closed(atoms,"6-31g*")
    O,V,w,X,_,_ = cis(f)
    r = f.mol.intor("int1e_r")
    nuclear = f.mol.atom_charges()@f.mol.atom_coords()
    ground = nuclear-np.einsum("pq,xqp->x",f.make_rdm1(),r)
    _,H,P = cis_densities(O,V,X[0])
    delta = -np.einsum("pq,xqp->x",P-H,r)
    check(delta,[-cis_operator(X[0],X[0],O.T@a@O,V.T@a@V) for a in r])
    return f,(O,V,X),w,ground,ground+delta

samples = {"Formaldehyde":form,"Acrolein":acrolein}
data = {k:zero_field(a) for k,a in samples.items()}
for name,(f,frame,w,ground,fixed) in data.items():
    print(name,"root 1 / eV",w[0]*ev,"ground and fixed / D",debye*ground,debye*fixed)
```

```text
Formaldehyde root 1 / eV 4.6404006247840845 ground and fixed / D [-0.        -0.        -2.7687059] [-0.         0.        -0.7296663]
Acrolein root 1 / eV 4.644678946341318 ground and fixed / D [-3.4625891 -1.2777336  0.       ] [ 0.0246619 -0.2140322  0.       ]
```

## 2 · Track a wavefunction across orbital frames

Two CIS coefficient arrays live in different MO bases after SCF. Even a sign flip of one column can corrupt their ordinary dot product. Use determinant overlaps. Given left orbitals $(O,V)$ and right $(U,W)$, construct

```math
M=O^\mathsf{T}SU,\quad A=V^\mathsf{T}SU,\quad
B=O^\mathsf{T}SW,\quad C=V^\mathsf{T}SW .
```

Here $A,B$ are overlap blocks local to this derivation. Set $N=M^{-1}$, $L=AN$, $R=NB$, $D=C-LB$. In one spin sector, replace occupied row $i$ by virtual $a$. Multilinearity gives determinant ratio $`L_{ai}`$ relative to $`\det M`$. Replacing only column $j$ gives $`R_{jb}`$. For simultaneous substitution, the row and column replacements contribute their product. The intersection still needs the Schur complement $`D_{ab}`$ times the normalized cofactor $`N_{ji}`$.

For equal substituted spins the other determinant contributes $`\det M`$. For opposite spins the product alone survives. The spin-adapted sum of these two possibilities gives

```math
\langle S_i^a|\widetilde S_j^b\rangle=
(\det M)^2 [N_{ji}D_{ab}+2L_{ai}R_{jb}].
```

At identical frames $L=R=0$ and the result becomes the identity. Check one off-frame element by replacing columns in actual determinants. The formula assumes nonsingular $M$ and fixed atom order.

```python
def cis_overlaps(left,right,S):
    """Exact real closed-shell singlet CIS overlaps across two orbital frames."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (*left,*right,S)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    O,V,X = left
    U,W,Y = right
    M,A,B = O.T@S@U,V.T@S@U,O.T@S@W
    singular = np.linalg.svd(M,compute_uv=False)
    if singular[-1]<1.e-8:
        raise ValueError("Use direct determinant overlaps for singular occupied blocks")
    N = np.linalg.solve(M,np.eye(len(M)))
    L,R = A@N,N@B
    D = V.T@S@W-L@B
    direct = np.einsum("kia,ji,ab,ljb->kl",X,N,D,Y,optimize=True)
    return np.prod(singular)**2*(direct+2*np.outer(np.einsum("kia,ai->k",X,L),
                                                  np.einsum("ljb,jb->l",Y,R)))

def direct_overlap(O,V,U,W,S,i,a,j,b):
    left,right = O.copy(),U.copy()
    left[:,i],right[:,j] = V[:,a],W[:,b]
    det = lambda x,y: np.linalg.det(x.T@S@y)
    return det(left,right)*det(O,U)+det(left,U)*det(O,right)

def tracked(record,F):
    f,(O,V,X),w,ground,fixed = record
    m,S = f.mol,f.get_ovlp()
    trial = portable(scf.RHF(m))
    h = f.get_hcore()+np.einsum("x,xpq->pq",F,m.intor("int1e_r"))
    trial.get_hcore = lambda *args: h
    trial.conv_tol,trial.conv_tol_grad = 1e-12,1e-8
    trial.kernel(dm0=f.make_rdm1())
    assert trial.converged
    U,W,e,Y,_,_ = cis(trial)
    overlap = abs(cis_overlaps((O,V,X[:1]),(U,W,Y[:6]),S)[0])
    k = overlap.argmax()
    assert overlap[k]>.98 and np.partition(overlap,-2)[-2]<.15
    one = np.zeros_like(X[:1])
    one[0,-1,0] = 1.
    check(cis_overlaps((O,V,one),(U,W,one),S)[0,0],direct_overlap(O,V,U,W,S,-1,0,-1,0))
    E0 = trial.e_tot-F@(m.atom_charges()@m.atom_coords())
    return np.array([E0,e[k],E0+e[k]]),overlap[k],k+1
```

## 3 · Measure convergence along all three axes

Take centered differences at two steps. Smooth isolated roots permit an even expansion $`\mu(h)=\mu+c h^2+O(h^4)`$. Eliminate $c$ with $`[4\mu(h/2)-\mu(h)]/3`$. Test the ground derivative against its AO expectation and the excited derivative against the sum of the two pieces. Use absolute overlaps for tracking. A nearly tied match or several strongly mixed roots calls for subspace tracking and closer sampling.

```python
def differentiate(record,h):
    result,quality,indices = [],[],[]
    for axis in np.eye(3):
        plus,a,i = tracked(record,h*axis)
        minus,b,j = tracked(record,-h*axis)
        result.append((minus-plus)/(2*h))
        quality.extend([a,b])
        indices.extend([int(i),int(j)])
    print("step",h,"minimum overlap",min(quality),"roots",sorted(set(indices)))
    return np.array(result).T

relaxed = {}
for name,record in data.items():
    wide = differentiate(record,.001)
    fine = differentiate(record,.0005)
    g,delta,total = (4*fine-wide)/3
    check(g+delta,total,2e-8)
    check(g,record[3],2e-5)
    check(wide,fine,5.e-4)
    relaxed[name] = total
    print(name,"change / D",delta*debye,"total / D",total*debye)
    print("step drift / D",np.linalg.norm(wide[2]-fine[2])*debye,
          "orbital response / D",(total-record[4])*debye)
```

```text
step 0.001 minimum overlap 0.9999906932562991 roots [1]
```

```text
step 0.0005 minimum overlap 0.9999976763008531 roots [1]
Formaldehyde change / D [-0.         0.         1.2494473] total / D [-0.         0.        -1.5192586]
step drift / D 2.888222510051247e-06 orbital response / D [-0.         0.        -0.7895923]
```

```text
step 0.001 minimum overlap 0.9999637465862662 roots [1]
```

```text
step 0.0005 minimum overlap 0.9999909427449842 roots [1]
Acrolein change / D [ 2.5834609  0.6243044 -0.       ] total / D [-0.8791283 -0.6534292 -0.       ]
step drift / D 6.324281767274852e-06 orbital response / D [-0.9037902 -0.4393969 -0.       ]
```

## 4 · Compare the same physical quantity

The formaldehyde benchmarks in section 3.7 of [Chrayteh and co-workers](https://doi.org/10.1021/acs.jctc.0c01111) give magnitudes of 2.41 ± 0.01 D and 1.36 ± 0.02 D at the ground geometry for the ground and first $`n\to\pi^*`$ states. The 1.52 ± 0.01 D excited result at a relaxed structure answers a different question. Our geometry is specified independently. Treat residuals as scale comparisons that include geometry, basis and correlation errors. Orbital relaxation under a field and nuclear relaxation after excitation are separate effects.

```python
record = data["Formaldehyde"]
for label,m,reference in [("Ground",record[3],2.41),("Fixed",record[4],1.36),
                          ("Derivative",relaxed["Formaldehyde"],1.36)]:
    value = debye*np.linalg.norm(m)
    print(label,"magnitude / D",value,"minus vertical benchmark / D",value-reference)
```

```text
Ground magnitude / D 2.7687058676449054 minus vertical benchmark / D 0.3587058676449053
Fixed magnitude / D 0.7296662536058008 minus vertical benchmark / D -0.6303337463941993
Derivative magnitude / D 1.5192585674611363 minus vertical benchmark / D 0.1592585674611362
```

## 5 · Deliberately approach a crossing

Project the **frozen** acrolein operator onto zero-field roots 7 and 8. These two nearby states respond differently to a field along the in-plane $y$ direction. The coordinates came from a planarized MMFF94 s-trans structure. Use the relative matrix $`H(F)=\mathrm{diag}(\omega_7,\omega_8)+F r^{\rm rel}_y`$. Write its diagonals as $a,b$ and coupling as $v$. Its eigenvalues are

```math
E_\pm=\frac{a+b}{2}\pm\sqrt{(a-b)^2/4+v^2}.
```

At equal diagonals the splitting is $2|v|$. Color the lower branch by the squared projection on root 7. Its negative slope measures a differential dipole. This two-state projection omits other roots and orbital response. The first-state derivatives above were obtained by new SCF and CIS solutions at every field.

```python
f,(O,V,X),w,_,_ = data["Acrolein"]
ry = f.mol.intor("int1e_r")[1]
pair = X[6:8]
b = np.array([[cis_operator(x,y,O.T@ry@O,V.T@ry@V) for y in pair] for x in pair])
check(b,b.T)
F = np.linspace(-.002,.010,241)
H = np.diag(w[6:8])+F[:,None,None]*b
E,U = np.linalg.eigh(H)
check(E[:,1]-E[:,0],np.hypot(H[:,0,0]-H[:,1,1],2*H[:,0,1]))
weight = U[:,0,0]**2
slope = -debye*np.einsum("fi,ij,fj->f",U[:,:,0],b,U[:,:,0])
assert weight[0]>.9 and weight[-1]<.1
print("equal diagonals at field / au",(w[7]-w[6])/(b[0,0]-b[1,1]))
```

```text
equal diagonals at field / au 0.004384335360441415
```

Move the marker through the gap. Decide where following the lower eigenvalue and following the original orbital character first give different answers.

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

def crossing_view(field=.0044):
    fig,(a,c) = plt.subplots(1,2,figsize=(9.5,3.5),layout="constrained")
    a.plot(F,ev*H[:,[0,1],[0,1]],"--",color="#a4b4bf")
    a.plot(F,ev*E[:,1],color=ink)
    pts = a.scatter(F,ev*E[:,0],c=weight,cmap="viridis",s=9)
    fig.colorbar(pts,ax=a,label="Root 7 weight")
    a.set(title="Acrolein · projected energies",ylabel="Gap / eV")
    c.plot(F,slope,color=teal)
    c.scatter(field,np.interp(field,F,slope),color=coral,zorder=3)
    c.set(title="Lower branch",ylabel="Dipole change / D")
    for ax in (a,c):
        ax.axvline(field,color=coral,ls=":")
        ax.set_xlabel("Field along y / au")
    show(fig)
crossing_view()
```

![Exchange of electronic character and dipole slopes through an avoided crossing](figures/46-excited-state-dipoles-1.png)

The dashed lines suppress coupling. Change the field direction in the operator cell and recalculate the scan bounds before using the endpoint test.

```python
_ = widgets.interact(crossing_view,field=(-.002,.010,.0001))
```

**Extension.** Compare central differences of the projected lower branch to its analytic slope. Shrink the step near the minimum gap. Repeat the vertical calculation with diffuse functions and tabulate overlap, drift and dipole independently.

- [Chrayteh et al., JCTC (2021)](https://doi.org/10.1021/acs.jctc.0c01111) · Electronic-state dipoles, geometry conventions and correlated benchmarks.
- [PySCF RHF source](https://pyscf.org/_modules/pyscf/scf/hf.html) · Follow `get_hcore` through the SCF cycle.
- [PySCF excited gradients](https://pyscf.org/_modules/pyscf/grad/tdrhf.html) · Locate the orbital-response solve for analytic nuclear derivatives. Here the perturbation is an electric field.

[45 · Natural transition orbitals](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [47 · Absorption, emission and excited-state absorption](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md)
