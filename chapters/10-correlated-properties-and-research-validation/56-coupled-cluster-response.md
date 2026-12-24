# 56 · Coupled-cluster properties and lambda equations

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/56-coupled-cluster-response.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/56-coupled-cluster-response.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [16 · Adjoints, Lagrangians and Z-vectors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [55 · When an MP2 density gives the wrong dipole](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md)

**Which side of a coupled-cluster wavefunction measures a dipole?** A normalized expectation, a derivative at fixed orbitals and a derivative after repeating HF and CCSD can all differ. Build the three numbers and identify the equation that connects each pair.

We use hydrogen fluoride and water with ten electrons in STO-3G. The restricted HF orbitals and CCSD amplitudes come from PySCF. We construct the excitation operators, similarity transformation, projected Jacobian and adjoint explicitly in determinant space. This deliberately small basis lets us inspect every matrix element. It is a poor choice for quantitative polar response.

Coordinates are in bohr. The hydrogens of water are toward positive $z$. All orbitals, including oxygen or fluorine 1s, are active.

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
molecules = {'HF': [['F', [0.0, 0.0, 0.0]], ['H', [0.0, 0.0, 1.73287885623]]],
 'H2O': [['O', [0.0, 0.0, 0.0]],
         ['H', [1.43023555128, 0.0, 1.10740668411]],
         ['H', [-1.43023555128, 0.0, 1.10740668411]]]}

def reference(name,basis):
    m = gto.M(atom=molecules[name],charge=-1 if name=="F-" else 0,
              unit="Bohr",basis=basis,verbose=0)
    f = portable(scf.RHF(m)).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
    if not f.converged:
        raise RuntimeError("Reference SCF failed")
    return f


from scipy import constants as c
debye = c.physical_constants["atomic unit of electric dipole moment"][0]*c.c*1.e21

def field_scf(f,z):
    """Return a new RHF solution and the physical total energy, including nuclei."""
    m = f.mol
    rz = m.intor("int1e_r")[2]
    trial = portable(scf.RHF(m))
    h = f.get_hcore()+z*rz
    trial.get_hcore = lambda *args: h
    trial.conv_tol,trial.conv_tol_grad = 1.e-13,1.e-9
    trial.kernel(dm0=f.make_rdm1())
    if not trial.converged:
        raise RuntimeError("Field SCF failed")
    return trial,trial.e_tot-z*(m.atom_charges()@m.atom_coords()[:,2])


from pyscf import cc,ao2mo,fci
def coupled(f):
    obj = cc.CCSD(f)
    obj.conv_tol,obj.conv_tol_normt = 1.e-12,1.e-10
    obj.max_cycle = 100
    obj.kernel()
    assert obj.converged
    return obj

def determinant_h(f,C,operator=None):
    n = C.shape[1]
    h = C.T@(f.get_hcore() if operator is None else operator)@C
    eri = ao2mo.kernel(f.mol,C) if operator is None else np.zeros((n,)*4)
    idx,H = fci.direct_spin1.pspace(h,eri,n,f.mol.nelectron,np=600)
    check(idx,np.arange(len(idx)))
    return H


water = reference("H2O","sto-3g")
obj = coupled(water)
print("T1 and T2 shapes",obj.t1.shape,obj.t2.shape)
print("Amplitude norms",np.linalg.norm(obj.t1),np.linalg.norm(obj.t2))
```

```text
T1 and T2 shapes (5, 2) (5, 5, 2, 2)
Amplitude norms 0.013665652080622705 0.1609275618130894
```

## 1 · Why the projected equations need a multiplier

Use intermediate normalization $`\langle 0|\Psi_R\rangle=1`$ and the nonunitary ansatz $`|\Psi_R\rangle=e^T|0\rangle`$. Transform the electronic Hamiltonian and project

```math
\bar H=e^{-T}He^T,\qquad E=\bar H_{00},\qquad
r_\mu=\bar H_{\mu 0}=0,\quad \mu\in\{\mathrm{S,D}\}.
```

The usual solver sets the column residual to zero. It places no such constraint on the row $`\bar H_{0\mu}`$. Even a Hermitian $H$ can acquire a large asymmetry because $T$ only excites. With amplitudes $t$ and an external field $s$, implicit differentiation gives

```math
Jt'=-r_s,\qquad E'=E_s+E_t^T t',\qquad J_{\mu\nu}=\partial r_\mu/\partial t_\nu .
```

Instead of one linear solve per perturbation, choose a column $y$ such that $`J^T y=-E_t`$. Then $`E'=E_s+y^T r_s`$. This is also the partial derivative of $`\mathcal L=E+y^T r`$ at stationary $t,y$. The transpose and the sign are both testable.

## 2 · Decode the spin-adapted arrays

Let $`E_{ai}=\sum_\sigma a^\dagger_{a\sigma}a_{i\sigma}`$. For the restricted amplitudes,

```math
T=\sum_{ia}t_i^a E_{ai}+
\frac12\sum_{ijab}t_{ij}^{ab} E_{ai}E_{bj}.
```

Swapping the simultaneous pairs $(i,a)$ and $(j,b)$ leaves a term unchanged. The half removes double counting. On an occupation string, require occupied bit $i$ and empty bit $a$. Clearing $i$ and setting $a$ gives a sign $`(-1)^{n_{\mathrm{between}}}`$ from anticommutation. For example exciting orbital 0 to 3 from occupied positions 0 and 2 crosses one electron and gives a minus sign. An excitation stays within one spin, so on the combined space its two terms are $`e\otimes I+I\otimes e`$.

Use increasing bit strings, with beta running fastest. Five electrons of each spin in seven spatial orbitals give $`\binom75^2=441`$ determinants. The first is the closed-shell reference. Counting occupied bits above the reference boundary gives each excitation rank. A pure excitation always raises rank, so the matrix exponential terminates exactly at the maximum rank.

```python
def cluster_matrix(t1,t2):
    """Small real closed-shell CCSD excitation matrix in alpha-major determinant order."""
    from itertools import combinations
    from scipy.sparse import csr_matrix,kron,eye
    no,nv = t1.shape
    n = no+nv
    strings = sorted(sum(1<<i for i in occ) for occ in combinations(range(n),no))
    index = {s:i for i,s in enumerate(strings)}
    size = len(strings)
    if size**2>600:
        raise ValueError("Use a smaller demonstration space")
    identity = eye(size,format="csr")
    ops = []
    for i in range(no):
        for a in range(no,n):
            M = np.zeros((size,size))
            for j,s in enumerate(strings):
                if s&(1<<i) and not s&(1<<a):
                    between = s&((1<<a)-(1<<(i+1)))
                    M[index[s^(1<<i)^(1<<a)],j] = (-1)**between.bit_count()
            e = csr_matrix(M)
            ops.append(kron(e,identity,format="csr")+kron(identity,e,format="csr"))
    cluster = csr_matrix((size**2,size**2))
    g = t2.transpose(0,2,1,3).reshape(len(ops),-1)
    for p,op in enumerate(ops):
        cluster += t1.ravel()[p]*op
        for q,other in enumerate(ops):
            cluster += .5*g[p,q]*(op@other)
    ranks = np.array([(s>>no).bit_count() for s in strings])
    rank = (ranks[:,None]+ranks).ravel()
    return cluster,np.flatnonzero((rank==1)|(rank==2)),int(rank.max())

def similarity(H,T,degree):
    """Apply the finite exp(-T) H exp(T) polynomial to a determinant matrix."""
    def left(A,operator):
        result = A.copy()
        term = A
        for k in range(1,degree+1):
            term = (operator@term)/k
            result += term
        return result
    return left(left(H.T,T.T).T,-T)

T,idx,k = cluster_matrix(obj.t1,obj.t2)
H = determinant_h(water,water.mo_coeff)
bar = similarity(H,T,k)
check(bar[0,0]+water.energy_nuc(),obj.e_tot)
check(bar[idx,0],0.,1.e-8)
print("Dimension, SD sector, highest rank",H.shape,len(idx),k)
print("Column and row norms",np.linalg.norm(bar[idx,0]),np.linalg.norm(bar[0,idx]))
```

```text
Dimension, SD sector, highest rank (441, 441) 140 4
Column and row norms 2.2968528858451002e-10 0.318144349081597
```

## 3 · Form the Jacobian without displacing 140 parameters

In the determinant projection space choose signed pure excitation operators $`X_\nu`$ such that $`X_\nu|0\rangle=|\nu\rangle`$. The sign is absorbed into this definition. Expand tangent amplitudes independently in the spin-conserving determinant basis. Pure excitations commute here because occupied and virtual labels are disjoint. Differentiate both exponentials to get

```math
\partial_\nu\bar H=[\bar H,X_\nu],\qquad
J_{\mu\nu}=\bar H_{\mu\nu}-E\delta_{\mu\nu},\qquad (E_t)_\nu=\bar H_{0\nu}.
```

Why is the subtraction so simple? At a converged root $`\bar H|0\rangle=E|0\rangle+|r_{\ge 3}\rangle`$. Raising a triple or higher cannot project back onto a single or double. This shortcut would fail at an arbitrary trial vector. Test a Jacobian column with a commutator before solving for $y$.

PySCF stores restricted Lambda amplitudes. Convert them using the same excitation signs as $T$ and take the reference column, equivalent to transposing the de-excitation row for these real amplitudes.

```python
def projected_adjoint(bar,indices):
    """At a converged pure-excitation root solve J^T lambda = -dE/dt."""
    J = bar[np.ix_(indices,indices)]-bar[0,0]*np.eye(len(indices))
    b = bar[0,indices]
    return J,np.linalg.solve(J.T,-b)

J,y = projected_adjoint(bar,idx)
small = np.zeros_like(obj.t1)
small[0,0] = 1
X = cluster_matrix(small,0*obj.t2)[0].toarray()
check(((bar@X-X@bar)[:,0])[idx],J@X[idx,0],1.e-8)
check(J.T@y+bar[0,idx],0.)
print("Condition number and adjoint norm",np.linalg.cond(J),np.linalg.norm(y))
```

```text
Condition number and adjoint norm 110.86726023986205 0.1611477872780774
```

## 4 · Insert the position operator

At fixed orbitals $`\partial_s H=\sum_i z_i=Z_e`$ in electronic space. To form its determinant matrix, replace the one-electron block and set the two-electron tensor to zero. Restore the nuclear dipole $`Z_N`$ outside the electronic transformation. The two prescriptions are

```math
\mu_{\lambda}=Z_N-\bar Z_{00}-y^T\bar Z_{\mathrm{SD},0},
\qquad
\mu_R=Z_N-\frac{v^T Z_e v}{v^Tv},\qquad v=e^T|0\rangle .
```

The first uses the stationary Lagrangian. The second uses the Hermitian conjugate of a truncated right state. Compare the first with the density returned by `make_rdm1` after `solve_lambda`. The density already contains the amplitude response.

## 5 · Supply the missing orbital derivative

The CC Lagrangian remains sensitive to occupied–virtual rotations of the underlying RHF determinant. As in Chapter 55 solve $(A+B)U=-d$ and put $U$ into the lower left block of an antisymmetric generator $G$ with the required transpose. At fixed $T,y$, evaluate the zero-field Lagrangian with integrals transformed using $`C\exp(sG)`$. The chain rule gives

```math
\mu_{\mathrm{rel}}=\mu_\lambda-
\left.\frac{d}{ds}\mathcal L(Ce^{sG},T,y;0)\right|_{s=0}.
```

Holding the adjoint fixed is justified by $r=0$. Holding the amplitudes fixed is justified by the adjoint equation. Reoptimizing both RHF and CCSD in actual fields supplies a separate total slope. PySCF's field-modified core lacks the nuclear field term in `e_tot`, so subtract it explicitly.

```python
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

def rhf_response(mf):
    """First-order occupied orbital rotations per physical field component, ia by xyz."""
    A,B,d = optical_blocks(mf)
    K = A+B
    np.linalg.cholesky(K)
    return np.linalg.solve(K,-d),d

from scipy.linalg import expm
def compare(name,h=.0002):
    f = reference(name,"sto-3g")
    obj = coupled(f)
    obj.solve_lambda()
    assert obj.converged_lambda
    C = f.mo_coeff
    T,idx,k = cluster_matrix(obj.t1,obj.t2)
    bar = similarity(determinant_h(f,C),T,k)
    check(bar[idx,0],0.,1.e-8)
    J,y = projected_adjoint(bar,idx)
    left = cluster_matrix(obj.l1,obj.l2)[0].toarray()[:,0]
    check(y,left[idx],2.e-7)
    r = f.mol.intor("int1e_r")[2]
    z = f.mol.atom_charges()@f.mol.atom_coords()[:,2]
    one = determinant_h(f,C,r)
    R = similarity(one,T,k)
    fixed = z-R[0,0]-y@R[idx,0]
    check(fixed,z-np.sum(obj.make_rdm1(ao_repr=True)*r),2.e-7)
    v = expm(T.toarray())[:,0]
    right = z-v@one@v/(v@v)
    O,V,gaps = orbital_space(f)
    U = rhf_response(f)[0][:,2].reshape(gaps.shape)
    n = O.shape[1]
    G = np.zeros((len(C),len(C)))
    G[n:,:n],G[:n,n:] = U.T,-U
    def paths(t):
        x = similarity(determinant_h(f,C@expm(G*t)),T,k)
        field,_ = field_scf(f,t)
        return np.array([x[0,0]+y@x[idx,0],coupled(field).e_tot-z*t])
    orbital,total = (paths(-h)-paths(h))/(2*h)
    check(fixed+orbital,total,2.e-6)
    print(name,"orbital term / au",orbital,"closure",fixed+orbital-total)
    return np.array([right,fixed,fixed+orbital,total])

answers = {name:compare(name) for name in molecules}
check(answers["HF"],answers["HF"][0],2.e-6)
check(compare("H2O",.0004),answers["H2O"],2.e-6)
print("Right, adjoint, relaxed, field / au",answers)
```

```text
HF orbital term / au 1.2541079286165768e-08 closure 4.4678402699727116e-08
```

```text
H2O orbital term / au 0.000922146732307283 closure 2.9338776186271787e-08
```

```text
H2O orbital term / au 0.0009221629149180899 closure 1.166822419795821e-07
Right, adjoint, relaxed, field / au {'HF': array([0.4537967, 0.4537967, 0.4537967, 0.4537966]), 'H2O': array([0.6340036, 0.63526  , 0.6361821, 0.6361821])}
```

## 6 · Two diagnostic limits

Hydrogen fluoride has just one empty spatial orbital here. Only two electrons can be promoted, so singles and doubles cover the complete determinant space for this spin projection. The exact eigenvalue is invariant to rotations in the full one-particle space. The adjoint recovers the normalized expectation, and the orbital contribution vanishes within differencing error.

Water has two virtual orbitals and can excite four electrons. Its normalized moment is about 0.634004 au. The adjoint moves it to 0.635260 and the orbital term adds 0.000922. Zoom in by subtracting the field slope before plotting. A common zero-based axis for the raw dipoles would hide both effects.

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

def lambda_view(name="H2O"):
    a = debye*answers[name]
    fig,ax = plt.subplots(figsize=(8,3.2))
    errors = (a[:3]-a[3])*1000
    ax.barh(["Normalized right","Adjoint","Adjoint + orbitals"],errors,color=[coral,gold,teal])
    ax.axvline(0,color=ink,lw=1)
    span = max(abs(errors).max(),.001)
    ax.set(xlim=(-1.5*span,1.5*span),xlabel="Difference from field slope / mD",
           title=f"{name}   ·   CCSD/STO-3G   |   field result {a[3]:.6f} D")
    for i,v in enumerate(errors):
        ax.text(v+span*(.05 if v>=0 else -.05),i,f"{v:+.5f}",va="center",
                ha="left" if v>=0 else "right")
    show(fig)
lambda_view()
```

![Right-state, adjoint and relaxed CCSD dipoles and their deviations from field slopes](figures/56-coupled-cluster-response-1.png)

Switch to HF. Check the scale in millidebye before interpreting any remaining bars. Vary $h$ to distinguish field truncation from a nonzero orbital term.

```python
_ = widgets.interact(lambda_view,name=["H2O","HF"])
```

## 7 · Reading the production code

Read the [PySCF CC guide](https://pyscf.org/user/cc.html), [Lambda iterations](https://pyscf.org/_modules/pyscf/cc/ccsd_lambda.html) and [one-particle intermediates](https://pyscf.org/_modules/pyscf/cc/ccsd_rdm.html). Compare the residual-based formulation in [Helgaker et al.](https://pubmed.ncbi.nlm.nih.gov/22236047/) with the [Psi4 coupled-cluster implementation](https://psicode.org/psi4manual/1.10.x/cc.html).

**Research exercise.** Perturb a single amplitude before forming the projected Jacobian. Compare the commutator column with the shortcut, first using singles and then doubles as the perturbing direction. Which nonzero residual can a single excitation now lift into the double sector? For larger molecules use tensor contractions and iterative Jacobian products. The determinant construction here has an explicit size guard.

[55 · When an MP2 density gives the wrong dipole](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [57 · Relativistic operators and picture change](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md)
