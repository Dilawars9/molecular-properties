# 43 · Transition moments and oscillator strengths

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/43-transition-moments.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/43-transition-moments.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

Why can the first excited state be missing from an absorption spectrum? Compare water with planar formaldehyde, keeping the basis, operator and numerical conventions fixed. We will construct **every** singlet line in a finite orbital space, interrogate the dark ones and test how the answer changes when de-excitations enter.

## 1 · Start with an electron pair

Work in atomic units with real canonical RHF orbitals. Columns $O$ and $V$ hold occupied and empty orbitals in a nonorthogonal AO basis. The overlap is $S$. One spin-adapted single substitution is

```math
|S_i^a\rangle=\frac{1}{\sqrt{2}}\sum_{\sigma=\alpha,\beta}
a^\dagger_{a\sigma}a_{i\sigma}|0\rangle,\qquad
|k\rangle=\sum_{ia}X_{ia,k}|S_i^a\rangle .
```

The two determinants are orthogonal. Each contributes the same spatial integral to a spin-independent one-body transition, giving $`2/\sqrt{2}`$. The analogous minus combination cancels. Nuclear charges multiply the electronic overlap, which vanishes between different states. With electron charge $-1$,

```math
d_{ia,u}=(O^\mathsf{T}r_uV)_{ia},\qquad
\mu_{0k,u}=-\sqrt{2}\sum_{ia}X_{ia,k}d_{ia,u}.
```

An origin translation subtracts $`c_u S`$ from $`r_u`$. Its occupied–virtual block is zero. This check works even when a very small moment makes relative errors meaningless.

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


def closed(atoms,basis="6-31g",charge=0):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,charge=charge,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f



def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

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

from scipy.constants import physical_constants
ev = physical_constants["Hartree energy in eV"][0]
samples = {"Formaldehyde":form,"Water":water()}
refs = {name:closed(atoms,"aug-cc-pvdz") for name,atoms in samples.items()}
for name,f in refs.items():
    O,V,gaps = orbital_space(f)
    r,S = f.mol.intor("int1e_r"),f.get_ovlp()
    check(O.T@S@V,0.)
    shifted = r-np.array([7.,-3.,2.])[:,None,None]*S
    check(pair_vectors(O,V,r),pair_vectors(O,V,shifted))
    print(name,gaps.shape,"smallest orbital gap / eV",gaps.min()*ev)
```

```text
Formaldehyde (8, 56) smallest orbital gap / eV 12.93252929113501
Water (5, 36) smallest orbital gap / eV 14.827101132563657
```

## 2 · From orbital gaps to collective states

Project $`H-E_0`$ onto the singles. The diagonal Fock terms remove electron $i$ and add $a$. Coulomb coupling survives both spin sums. Exchange requires the same spin, leaving coefficient one. In chemists' spatial integrals $(pq|rs)$ the response blocks are

```math
A_{ia,jb}=(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
+2(ia|jb)-(ij|ab),\qquad B_{ia,jb}=2(ia|jb)-(ib|ja).
```

The first matrix alone gives configuration interaction singles (CIS), equivalent here to the Tamm–Dancoff approximation (TDA). For the exchange part of $A$, transform in order $i,j,a,b$ then swap the middle axes. The exchange part of $B$ follows by exchanging $i,j$ in the Coulomb tensor. Preserve the compound index $`i n_v+a`$ everywhere.

The dimensionless length strength for light polarized along a unit vector $e$ is $`2\omega_k|e^\mathsf{T}\mu_{0k}|^2`$ for excitation energy $`\omega_k`$ in hartree. Averaging over directions replaces $`e_u e_v`$ by $`\delta_{uv}/3`$,

```math
f_k=\frac{2\omega_k}{3}\sum_u|\mu_{0k,u}|^2 .
```

Conversion to eV belongs **after** this calculation. The next cell compares the dense matrix with PySCF's transformed integrals and the first four roots with its separate iterative solver.

```python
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

lines,blocks = {},{}
for name,f in refs.items():
    A,B,d = optical_blocks(f)
    blocks[name] = A,B,d
    w,X = eigh(A,driver="evd")
    check(X.T@X,np.eye(len(w)))
    mu,s = singlet_lines(w,X,d)
    lines[name,"CIS"] = w,mu,s
    td = f.TDA()
    td.nstates,td.max_cycle,td.conv_tol = 4,60,2.e-6
    td.kernel()
    assert all(td.converged) and len(td.e)==4
    for block,ref in zip((A,B),td.get_ab()):
        check(block,ref.reshape(A.shape))
    check(w[:4],td.e,2e-7)
    check(s[:4],td.oscillator_strength(),1e-5)
    check([2*np.vdot(x,x) for x,y in td.xy],1.)
    print(name,"eV, absolute x y z dipoles / au, f")
    print(np.c_[w*ev,abs(mu),s][:4])
assert lines["Formaldehyde","CIS"][2][0]<1e-15
assert lines["Water","CIS"][2][0]>.01
```

```text
Formaldehyde eV, absolute x y z dipoles / au, f
[[4.5563686 0.        0.        0.        0.       ]
 [8.553076  0.3741888 0.        0.        0.0293401]
 [9.4172931 0.4694388 0.        0.        0.0508443]
 [9.5634268 0.        0.        0.870068  0.1773691]]
```

```text
Water eV, absolute x y z dipoles / au, f
[[ 8.6815432  0.         0.4889626  0.         0.0508518]
 [10.3648823  0.         0.         0.         0.       ]
 [11.0065693  0.         0.         0.6341202  0.1084309]
 [12.1419018  0.         0.1315268  0.         0.005146 ]]
```

## 3 · Restore backward amplitudes

The TDHF upper equation is $`AX+BY=X\Omega`$ and the lower one is $`BX+AY=-Y\Omega`$, with diagonal positive $`\Omega`$. Adding and subtracting gives

```math
(A+B)P=Q\Omega,\qquad (A-B)Q=P\Omega,\qquad
P=X+Y,\quad Q=X-Y .
```

For a stable singlet problem write $`A-B=LL^\mathsf{T}`$. Substitute $`P=LZ\Omega^{-1/2}`$ and eliminate $Q$. This gives a symmetric eigenproblem $`L^\mathsf{T}(A+B)LZ=Z\Omega^2`$. With orthonormal $Z$ the first equation yields $`P^\mathsf{T}Q=I`$. A real symmetric position operator contracts with $P$. Using Euclidean normalization on $P$ would change oscillator strengths.

PySCF stores one spin block. Its amplitudes are ours divided by $`\sqrt{2}`$. Feed the reconstructed amplitudes to its property routine to test the contraction independently of iterative convergence. The simultaneous sign of each pair is arbitrary.

```python
def paired_modes(A,B):
    """Positive TDHF frequencies and columns P=X+Y, Q=X-Y with P.T@Q=I."""
    from scipy.linalg import eigh
    if not (np.allclose(A,A.T) and np.allclose(B,B.T)):
        raise ValueError("Expected symmetric real singlet blocks")
    L = np.linalg.cholesky(A-B)
    w2,Z = eigh(L.T@(A+B)@L,driver="evd")
    if w2[0]<=1e-12:
        raise ValueError("Inspect the stability of this reference")
    w = np.sqrt(w2)
    P = (L@Z)/np.sqrt(w)
    Q = ((A+B)@P)/w
    return w,P,Q

for name,f in refs.items():
    A,B,d = blocks[name]
    w,P,Q = paired_modes(A,B)
    check(P.T@Q,np.eye(len(w)))
    check((A-B)@Q,P*w)
    mu,s = singlet_lines(w,P,d)
    lines[name,"TDHF"] = w,mu,s
    shape = orbital_space(f)[2].shape
    td = f.TDHF()
    td.e = w[:6]
    td.xy = [((p+q).reshape(shape)/np.sqrt(8),(p-q).reshape(shape)/np.sqrt(8))
             for p,q in zip(P.T[:6],Q.T[:6])]
    check(td.oscillator_strength(),s[:6])
    for method in ("CIS","TDHF"):
        strengths = lines[name,method][2]
        print(name,method,"sums through 4, 20, all / electrons",
              np.cumsum(strengths)[[3,19,-1]],f.mol.nelectron)
```

```text
Formaldehyde CIS sums through 4, 20, all / electrons [ 0.2575535  0.9174762 16.1705187] 16
Formaldehyde TDHF sums through 4, 20, all / electrons [ 0.2946879  0.8145371 12.7137891] 16
Water CIS sums through 4, 20, all / electrons [ 0.1644288  1.0315326 10.1333007] 10
Water TDHF sums through 4, 20, all / electrons [0.1582844 0.9608966 8.2040015] 10
```

## 4 · Read the missing and the missing-looking lines

Both molecules lie in $xz$, with symmetry axis $z$. In $`C_{2v}`$ the totally symmetric ground state can reach the symmetries of $x,y,z$ by electric dipole absorption. The planar formaldehyde lone-pair to carbonyl $`\pi^*`$ state has $`A_2`$ symmetry. None of those components transforms as $`A_2`$. Water's first line is polarized perpendicular to the molecular plane. Rotate a polarizer in the plane spanned by $y$ and $z$ to extinguish that line. A zero in one direction has a different interpretation from three zeros.

The Thomas–Reiche–Kuhn sum follows by inserting complete states in the expectation of $`[r_u,[H,r_u]]`$, using total electronic position for $`r_u`$. For a nonrelativistic local Hamiltonian it gives $N$ per direction with the factor two above. A few valence lines omit core and continuum strength. Finite bases restrict completeness, and CIS lacks full response coupling. Even summing the entire matrix gives no license to renormalize the plotted window to $N$.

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

def moment_view(system="Formaldehyde",method="CIS",root=1):
    w,m,s = lines[system,method]
    k = root-1
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.3),layout="constrained")
    a.vlines(w[:10]*ev,0,s[:10],color=teal,lw=2)
    a.scatter(w[k]*ev,s[k],color=coral,zorder=3)
    a.set(title=f"{system} · first ten {method} roots",xlabel="Energy / eV",ylabel="Isotropic f")
    t = np.linspace(0,np.pi,181)
    for j,color in [(0,gold),(1,teal)]:
        b.plot(np.degrees(t),2*w[k]*(m[k,2]*np.cos(t)+m[k,j]*np.sin(t))**2,
               label="z toward "+"xy"[j],color=color)
    b.set(title=f"Root {root} · f = {s[k]:.5f}",xlabel="Polarizer angle / degrees",
          ylabel="Directional strength",ylim=(-.002,max(.05,3.2*s[k])))
    b.legend(frameon=False)
    show(fig)
moment_view("Water","CIS",1)
```

![Singlet oscillator strengths and polarization dependence of a selected transition](figures/43-transition-moments-1.png)

**Try it.** Select water root 1, then switch to root 2. Compare formaldehyde roots 3 and 4 across methods. Reordering can defeat a comparison based on root number alone.

```python
_ = widgets.interact(moment_view,system=list(samples),method=["CIS","TDHF"],root=(1,10))
```

## 5 · Extend and verify

Repeat with cc-pVDZ. Report which lines move most when diffuse functions are removed. For close roots, compare the summed strengths and the span of their amplitudes. Basis sensitivity and method sensitivity answer different questions. These are vertical electronic lines at specified geometries, without thermal populations or vibrational borrowing.

- [PySCF restricted response source](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) · Follow `get_ab`, `_contract_multipole` and `oscillator_strength`. Check the factor two before substituting other conventions.
- [Chrayteh and co-workers, JCTC (2021)](https://doi.org/10.1021/acs.jctc.0c01111) · Compare high-order molecular benchmarks and gauge dependence.
- [PySCF excited-state guide](https://pyscf.org/user/tddft.html) · Identify the changes required for a Kohn–Sham kernel.

[42 · Quantum theory of atoms in molecules](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/42-density-topology.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [44 · Transition and difference densities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/44-transition-and-difference-densities.md)
