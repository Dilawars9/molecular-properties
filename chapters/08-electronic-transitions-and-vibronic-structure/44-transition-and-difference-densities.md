# 44 · Transition and difference densities

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/44-transition-and-difference-densities.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/44-transition-and-difference-densities.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [03 · One electron, two electrons and the energy of a pair](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md) · [43 · Transition moments and oscillator strengths](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md)

A spectroscopist wants the transition moment. A chemist wants to know where electrons went. Both ask for a density plot. Which matrix should you send? Compute the first singlet of formaldehyde and ethylene, then integrate each field in three dimensions before choosing a slice.

## 1 · Three matrix elements of the same operator

For real AO values $`\chi(\mathbf r)`$ define $`n_D=\chi^\mathsf{T}D\chi`$. Integration gives $`\mathrm{Tr}(DS)`$ and the first moment gives $`\mathrm{Tr}(D r_u)`$. Let $O,V$ contain occupied and virtual RHF columns, $X$ the rectangular matrix of spin-adapted CIS coefficients with $`\sum X_{ia}^2=1`$. Chapter 43 gives the transition and the ground density,

```math
T=\sqrt{2}\,O X V^\mathsf{T},\qquad D_0=2OO^\mathsf{T}.
```

We store the hole index first. For a local scalar probe, $T$, its transpose and their average have the same contraction. Keep $T$ directed for orbital analysis. Its trace with $S$ vanishes by $`V^\mathsf{T}SO=0`$. Doubling the symmetrized matrix would double the transition dipole.

**Phase and domain.** This implementation accepts finite real orbitals and amplitudes. Changing the sign of an entire CIS vector changes the transition density sign and preserves both population matrices. A complex phase would require a conjugate amplitude in each quadratic product. The code rejects such input explicitly so a complex phase cannot give negative populations through a real transpose.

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


ethylene = [("C",(0.,0.,z)) for z in (-.669,.669)]
ethylene += [("H",(x,0.,z)) for z in (-1.236,1.236) for x in (-.923,.923)]
samples = {"Formaldehyde":form,"Ethylene":ethylene}
states = {}
for name,atoms in samples.items():
    f = closed(atoms,"6-31g*")
    O,V,w,X,mu,s = cis(f)
    x = X[0].copy()
    # Fix a reproducible plotting phase by the largest directed AO entry.
    t = O@x@V.T
    phase = np.sign(t.flat[np.abs(t).argmax()])
    states[name] = f,O,V,x*phase,mu[0]*phase
    print(name,"root 1 / eV",w[0]*ev,"f",s[0],"dipole / au",phase*mu[0])
```

```text
Formaldehyde root 1 / eV 4.6404006247840845 f 3.4585816886849925e-30 dipole / au [-0. -0. -0.]
```

```text
Ethylene root 1 / eV 8.565098102343702 f 0.6118550493433988 dipole / au [-0.        -0.        -1.7075722]
```

## 2 · Why the excited density is quadratic

Insert the singles expansion on **both** sides of a one-electron operator $b$. Subtract the closed-shell expectation $`b_0`$. The Slater–Condon rules give

```math
\langle S_i^a|b|S_j^b\rangle-b_0\delta_{ij}\delta_{ab}
=\delta_{ij}b_{ab}-\delta_{ab}b_{ji}.
```

Here the letter $b$ in a superscript labels the second particle orbital. A common hole permits the operator to connect particles. A common particle leaves a missing occupied contribution, giving the minus sign. On the diagonal the change is one added and one removed electron. Both spins give identical diagonal contributions weighted by $1/2$ each. Contracting with $`X_{ia}X_{jb}`$ therefore gives

```math
H=OXX^\mathsf{T}O^\mathsf{T},\qquad
P=VX^\mathsf{T}XV^\mathsf{T},\qquad
\Delta D=P-H,\qquad D_1=D_0+\Delta D .
```

$H$ and $P$ are positive semidefinite, with disjoint occupied and empty supports in the overlap metric. Thus $`TST^\mathsf{T}=2H`$ and $`T^\mathsf{T}ST=2P`$. These identities rely on a pure normalized singles state with fixed orbitals. Relaxed response densities require a separate analysis.

```python
def cis_densities(O,V,X):
    """Directed singlet transition, hole and particle AO matrices, unit CIS norm."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (O,V,X)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    if X.shape!=(O.shape[1],V.shape[1]) or not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Expected a unit occupied-by-virtual CIS amplitude")
    return np.sqrt(2)*O@X@V.T,O@(X@X.T)@O.T,V@(X.T@X)@V.T

maps = {}
for name,(f,O,V,x,mu) in states.items():
    T,H,P = cis_densities(O,V,x)
    S = f.get_ovlp()
    D0,D1 = 2*O@O.T,2*O@O.T+P-H
    check(T@S@T.T,2*H)
    check(T.T@S@T,2*P)
    check(H@S@P,0.)
    check(np.trace(D1@S),f.mol.nelectron)
    check(np.trace(D0@S@D0@S),2*f.mol.nelectron)
    flip,h,p = cis_densities(O,V,-x)
    check(flip,-T)
    check(p-h,D1-D0)
    maps[name] = {"Transition":T,"Hole":H,"Attachment":P,"Difference":P-H}
    densities = np.stack(list(maps[name].values()))
    check(np.einsum("kpq,qp->k",densities,S),[0.,1.,1.,0.])
    print(name,"Tr(D₁ S D₁ S)",np.trace(D1@S@D1@S))
```

```text
Formaldehyde Tr(D₁ S D₁ S) 29.993048046653524
Ethylene Tr(D₁ S D₁ S) 29.783355576172582
```

## 3 · Recover the dipole without using dipole integrals

For a quadrature point $g$, compute the AO row $`A_{g\mu}`$ once. Multiply each density into these rows, then multiply elementwise by $A$ and sum over orbitals. No grid-by-grid square array is needed. PySCF grid coordinates and weights are in bohr and bohr cubed. Include the electronic minus sign when accumulating

```math
\mu_{01,u}\simeq-\sum_g w_g r_{gu} n_T(\mathbf r_g).
```

The signed volume integrals of $`n_T`$ and $`\Delta n`$ both vanish, for different reasons. Check the two positive integrals individually. A zero matrix could pass a neutrality check.

```python
from pyscf import dft
def fields_at(mol,mats,points):
    A = dft.numint.eval_ao(mol,points)
    return np.array([np.sum((A@D)*A,axis=1) for D in mats])

def integrate(mol,fields,level):
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    count,moment,gain = np.zeros(4),np.zeros(3),0.
    for i in range(0,len(grid.weights),3000):
        sl = slice(i,i+3000)
        xyz,w = grid.coords[sl],grid.weights[sl]
        values = fields_at(mol,fields.values(),xyz)
        count += values@w
        moment -= (values[0]*w)@xyz
        gain += np.maximum(values[-1],0.)@w
    return count,moment,gain
for name,(f,O,V,x,mu) in states.items():
    for level in (1,3):
        totals,m,gain = integrate(f.mol,maps[name],level)
        print(name,level,totals,"dipole error",np.linalg.norm(mu-m),"gain",gain)
    check(totals,[0.,1.,1.,0.],3.e-5)
    check(m,mu,3.e-5)
    assert 0<gain<1
```

```text
Formaldehyde 1 [-0.         1.0000292  1.0000161 -0.0000131] dipole error 1.4471554176220224e-16 gain 0.7479531522901266
Formaldehyde 3 [-0.         0.9999996  0.9999992 -0.0000004] dipole error 2.354393575669932e-16 gain 0.7472556046712316
Ethylene 1 [ 0.         1.0000264  0.999973  -0.0000533] dipole error 2.6062270825022438e-05 gain 0.30532268299759047
```

```text
Ethylene 3 [0.        0.9999955 1.0000004 0.0000048] dipole error 7.170613844920126e-07 gain 0.30586773230501246
```

## 4 · Inspect the cancellation

At a point where both positive densities overlap, $`\max(n_P-n_H,0)=n_P-\min(n_P,n_H)`$. Integrating gives the printed gain, smaller than unity. Cutting positive and negative lobes out of a difference plot loses this overlap.

Use the same slice for the selected field and the difference. The horizontal and vertical axes are $x,z$. We vary $y$ because the plane of the molecule is a node of a $`\pi`$ orbital. Atom marks are projections. Each panel has its own scale in electrons per cubic bohr. The small floor avoids magnifying numerical noise on a node.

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

def map_view(system="Formaldehyde",field="Transition",height=.35):
    f = states[system][0]
    x,z = np.meshgrid(np.linspace(-2.3,2.3,143),np.linspace(-2.3,2.3,143))
    xyz = np.c_[x.ravel(),np.full(x.size,height),z.ravel()]/lib.param.BOHR
    other = "Difference" if field!="Difference" else "Transition"
    keys = [field,other]
    values = fields_at(f.mol,[maps[system][k] for k in keys],xyz)
    fig,axes = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    for a,k,v in zip(axes,keys,values):
        limit = max(1.e-5,abs(v).max())
        pos = k in ("Hole","Attachment")
        im = a.pcolormesh(x,z,v.reshape(x.shape),shading="auto",cmap="viridis" if pos else "RdBu_r",
                          vmin=0 if pos else -limit,vmax=limit)
        for atom,(u,_,w) in samples[system]:
            a.text(u,w,atom,ha="center",va="center",color=ink,bbox=dict(fc="white",ec="none",pad=1))
        a.set(aspect="equal",title=k,xlabel="x / Å",ylabel="z / Å")
        fig.colorbar(im,ax=a,shrink=.78)
    fig.suptitle(f"{system} · y = {height:.2f} Å · densities / bohr³",color=ink)
    show(fig)
map_view()
```

![Transition and difference fields in a slice above the molecular plane](figures/44-transition-and-difference-densities-1.png)

**Experiment.** Reverse the offset. For ethylene compare transition and attachment at zero and nonzero height. In formaldehyde a change of sign across several regions can cancel all three first moments even when the field is locally large.

```python
_ = widgets.interact(map_view,system=list(samples),field=list(maps["Ethylene"]),height=(-.8,.8,.05))
```

## 5 · A diagnostic for another state

Select a different root in both the amplitude and the reference dipole. Predict the integral of each map before running the code. If a norm drifts, inspect the spin convention first. If the integrated moment changes sign while its norm stays fixed, inspect the phase. If both pass but the shape seems empty, move the slice.

- [Head-Gordon and co-workers (1995)](https://doi.org/10.1021/j100039a012) · Attachment and detachment from a difference matrix, including cases beyond the singles identities.
- [PySCF numerical integration source](https://pyscf.org/_modules/pyscf/dft/numint.html) · Compare `eval_ao` and the Hermitian path in `eval_rho` with our explicit contraction.
- [PySCF restricted response](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) · Trace the transition contraction from occupied and virtual columns.

[43 · Transition moments and oscillator strengths](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [45 · Natural transition orbitals](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/45-natural-transition-orbitals.md)
