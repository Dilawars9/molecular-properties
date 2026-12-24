# 37 · Mulliken and Löwdin populations

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/37-mulliken-and-lowdin.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/37-mulliken-and-lowdin.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md)

One SCF calculation of water, one density matrix, two different oxygen charges. Which number came from the electronic structure and which came from the definition of an atom? Reconstruct the assignment at orbital, shell and atomic resolution. Test it on open-shell OH before stretching lithium fluoride.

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

def density(C, occ):
    """AO density for one set of orbital columns, including complex phases."""
    C, occ = np.asarray(C), np.asarray(occ)
    if C.ndim != 2 or occ.shape != (C.shape[1],) or np.iscomplexobj(occ):
        raise ValueError("Use one real occupation per orbital column")
    if not (np.isfinite(C).all() and np.isfinite(occ).all() and np.all((0 <= occ) & (occ <= 2))):
        raise ValueError("Use finite coefficients and spatial occupations in [0, 2]")
    return (C * occ) @ C.conj().T

f = closed(water(),"cc-pvdz")
m = f.mol
D = density(f.mo_coeff,f.mo_occ)
S = f.get_ovlp()
check(D,f.make_rdm1())
print("AO count, plain trace, metric trace",len(S),np.trace(D),np.trace(D@S))
print("First AO labels",m.ao_labels()[:6])
print("First overlap block\n",S[:4,:4])
```

```text
AO count, plain trace, metric trace 24 6.524303169923635 10.00000000000001
First AO labels ['0 O 1s    ', '0 O 2s    ', '0 O 3s    ', '0 O 2px   ', '0 O 2py   ', '0 O 2pz   ']
First overlap block
 [[ 1.        -0.2140627  0.1943842  0.       ]
 [-0.2140627  1.         0.7086073  0.       ]
 [ 0.1943842  0.7086073  1.         0.       ]
 [ 0.         0.         0.         1.       ]]
```

## 1 · Count electrons before naming atoms

Use real orbitals throughout. If $`C_{\mu i}`$ multiplies atomic orbital $`\chi_\mu`$ in orbital $i$, an independent-particle state with occupations $`n_i`$ gives

```math
\rho(\mathbf r)=\sum_i n_i\left(\sum_\mu C_{\mu i}\chi_\mu\right)^2
=\sum_{\mu\nu}D_{\mu\nu}\chi_\mu\chi_\nu,\qquad
D=C\,\mathrm{diag}(n_i)C^T .
```

Integrating each product inserts $`S_{\nu\mu}=\langle\chi_\nu|\chi_\mu\rangle`$. Cycling the factors in the trace uses $C^TSC=I$ and gives $`\mathrm{Tr}(DS)=\sum_i n_i`$. A plain diagonal sum of $D$ misses the overlaps.

A distinct pair contributes twice, once as $`\mu\nu`$ and once as $`\nu\mu`$. Mulliken gives half to each endpoint. The contribution assigned to row $`\mu`$ therefore includes $`D_{\mu\nu}S_{\nu\mu}`$ from every other column. The row population is $`(DS)_{\mu\mu}`$. The full matrix $DS$ need not be symmetric and an individual row population need not be positive.

```python
mu,nu = np.unravel_index(np.abs((D*S)[:m.aoslice_by_atom()[0,3],m.aoslice_by_atom()[1,2]:]).argmax(),
                         (m.aoslice_by_atom()[0,3],len(D)-m.aoslice_by_atom()[1,2]))
nu += m.aoslice_by_atom()[1,2]
print("O–H pair",m.ao_labels()[mu],m.ao_labels()[nu])
print("pair, each endpoint",2*D[mu,nu]*S[nu,mu],D[mu,nu]*S[nu,mu])
check((D*S.T).sum(axis=1),np.diag(D@S))
```

```text
O–H pair 0 O 2px    2 H 1s
pair, each endpoint 0.14341764049894826 0.07170882024947413
```

## 2 · Move the metric into the density

Write the row of basis functions as $`\chi`$ and diagonalize $S=U s U^T$. Then $`\widetilde\chi=\chi S^{-1/2}`$ has unit overlap. To keep $`\chi C`$ unchanged the new orbital coefficients must be $`\widetilde C=S^{1/2}C`$. Hence

```math
D^\mathrm{L}=\widetilde C n\widetilde C^T=S^{1/2}DS^{1/2},\qquad
N_A=\sum_{\mu\in A}D^\mathrm{L}_{\mu\mu},\qquad q_A=Z_A-N_A .
```

Label the orthogonalized functions by their parent rows. Their tails extend onto other atoms. Positivity of each diagonal follows from a sum of occupied squared coefficients, while the trace remains $`\mathrm{Tr}(DS)`$. This is symmetric Löwdin, distinct from PySCF's default **meta**-Löwdin with atomic pre-orthogonalization. The numerical cutoff below flags a nearly singular metric instead of silently deleting labeled functions.

```python
def population_matrix(D,S,method):
    """One real spin or total density. The diagonal gives AO populations."""
    if method=="Mulliken":
        return D@S
    if method!="Löwdin":
        raise ValueError("Choose Mulliken or Löwdin")
    from scipy.linalg import eigh
    s,U = eigh(S,driver="evd")
    if s[0]<=1e-10*s[-1]:
        raise ValueError("Check linear dependence before assigning AO labels")
    root = (U*np.sqrt(s))@U.T
    return root@D@root

def group_map(labels):
    """Incidence matrix from AO rows to integer labels starting at zero."""
    labels = np.asarray(labels,int)
    if labels.ndim!=1 or labels.min()<0:
        raise ValueError("Expected a vector of nonnegative group labels")
    return np.eye(labels.max()+1)[labels]

methods = ("Mulliken","Löwdin")
def groups(mol):
    # ao_loc_nr holds offsets into the contracted spherical basis.
    shells = np.repeat(np.arange(mol.nbas),np.diff(mol.ao_loc_nr()))
    owners = np.array([mol.bas_atom(i) for i in range(mol.nbas)])
    return shells,owners

def assigned(mol,D,S,method):
    shells,owners = groups(mol)
    ao = population_matrix(D,S,method).diagonal()
    by_shell = group_map(shells).T@ao
    by_atom = group_map(owners).T@by_shell
    check(by_atom.sum(),np.trace(D@S))
    return ao,by_shell,by_atom

for method in methods:
    ao,shells,pop = assigned(m,D,S,method)
    print(method,"atomic charges",m.atom_charges()-pop)
    print("O shell index, angular momentum, population")
    for k,n in enumerate(shells):
        if m.bas_atom(k)==0:
            print(k,m.bas_angular(k),round(n,6))
    check(pop[1],pop[2])
ref_ao,ref_q = scf.hf.mulliken_pop(m,D,S,verbose=0)
check(assigned(m,D,S,"Mulliken")[0],ref_ao)
check(assigned(m,D,S,"Mulliken")[2],m.atom_charges()-ref_q)
s,U = eigh(S)
Ct = ((U*np.sqrt(s))@U.T)@f.mo_coeff
check(Ct.T@Ct,np.eye(len(s)))
check(density(Ct,f.mo_occ),population_matrix(D,S,"Löwdin"))
```

```text
Mulliken atomic charges [-0.3053978  0.1526989  0.1526989]
O shell index, angular momentum, population
0 0 2.834397
1 0 0.822731
2 1 2.821401
3 1 1.814598
4 2 0.012271
Löwdin atomic charges [-0.0942893  0.0471447  0.0471447]
O shell index, angular momentum, population
0 0 2.694264
1 0 0.688858
2 1 2.66705
3 1 2.021283
4 2 0.022834
```

## 3 · A spin population is a signed difference

For the $`M_S=1/2`$ component of the hydroxyl radical form the two UHF density matrices independently. Apply exactly the same linear assignment to $`D^\alpha+D^\beta`$ and $`D^\alpha-D^\beta`$. The respective sums must be nine and one. A negative local spin population can arise from spin polarization even though the total is positive. A sum of one tests electron bookkeeping, while $`\langle S^2\rangle`$ tests spin purity.

```python
oh = gto.M(atom="O 0 0 0; H 0 0 .970",spin=1,basis="cc-pvdz",verbose=0)
u = portable(scf.UHF(oh)).run(conv_tol=1e-11)
assert u.converged
a,b = [density(C,n) for C,n in zip(u.mo_coeff,u.mo_occ)]
for method in methods:
    N,M = [assigned(oh,T,u.get_ovlp(),method)[2] for T in (a+b,a-b)]
    print(method,"OH charges and spin",oh.atom_charges()-N,M)
    check([N.sum(),M.sum()],[9.,1.])
print("UHF spin square",u.spin_square()[0],"pure doublet",.75)
```

```text
Mulliken OH charges and spin [-0.1846569  0.1846569] [ 1.0485611 -0.0485611]
Löwdin OH charges and spin [-0.0372338  0.0372338] [ 1.0065563 -0.0065563]
UHF spin square 0.754603411450292 pure doublet 0.75
```

## 4 · Can a charge pair reproduce a molecular dipole?

Put Li at zero and F at $R$ on z. Neutrality gives $`q_\mathrm F=-q_\mathrm{Li}`$. Matching the molecular moment with two point charges requires $`q_\mathrm{Li}^{(\mu)}=-\mu_z/R`$. Calculate the electronic term directly from the position integrals. Atomic partitioning generally leaves an additional intra-atomic dipole contribution, so the moment-matching and population charges can differ.

Use 1.564 Å as a near-equilibrium starting separation. Follow a restricted singlet through a modest stretch. RHF lacks a correct neutral-fragment dissociation limit for this system. Do not read a long-range ionic fraction or a crossing location from this scan.

```python
bases = ["sto-3g","6-31g","cc-pvdz","aug-cc-pvdz"]
lengths = np.array([1.564,1.75,2.,2.25,2.5])
def lif(R,basis):
    f = closed([("Li",(0.,0.,0.)),("F",(0.,0.,R))],basis)
    m,D,S = f.mol,f.make_rdm1(),f.get_ovlp()
    z = m.atom_coords()[:,2]
    mu = m.atom_charges()@z-np.trace(D@m.intor("int1e_r",comp=3)[2])
    q,parts = [],[]
    for method in methods:
        _,shell,pop = assigned(m,D,S,method)
        charge = m.atom_charges()-pop
        check(charge.sum(),0.)
        q.append(charge[0])
        parts.append(shell[groups(m)[1]==0])
    return np.array(q+[-mu/z[1]]),parts

scan = {basis:[lif(R,basis) for R in lengths] for basis in bases}
print("Li charge in e, Mulliken / Löwdin / dipole, first and last separations")
for basis,rows in scan.items():
    print(basis,rows[0][0],rows[-1][0])
```

```text
Li charge in e, Mulliken / Löwdin / dipole, first and last separations
sto-3g [0.227689  0.0930277 0.4799008] [0.1813271 0.1619686 0.4804745]
6-31g [0.7428041 0.6141201 0.8675016] [0.7477033 0.6992972 0.8617052]
cc-pvdz [0.622738  0.3493305 0.861589 ] [0.6975479 0.6053018 0.8621715]
aug-cc-pvdz [0.7130744 0.5777379 0.8664603] [0.8582414 0.7542972 0.9139321]
```

## 5 · Resolve the discrepancy

The left panel holds geometry fixed within each vertical slice. The right decomposes the selected lithium population into contracted shells in PySCF order. Changing the basis changes both the density and the rows being assigned. Switching method at fixed basis leaves the density unchanged.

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

def charge_view(method="Mulliken",basis="aug-cc-pvdz",step=0):
    fig,(a,b) = plt.subplots(1,2,figsize=(9.8,3.6),layout="constrained")
    rows = scan[basis]
    for y,label,c in zip(np.array([v for v,_ in rows]).T,[*methods,"Dipole"],[teal,ink,coral]):
        a.plot(lengths,y,"o-",label=label,color=c,lw=2.5 if label==method else 1.2)
    a.axvline(lengths[step],color="0.6",ls=":")
    a.set(title="LiF   ·   "+basis,xlabel="Li–F distance / Å",ylabel="Lithium charge / e")
    a.legend(frameon=False)
    n = rows[step][1][methods.index(method)]
    b.bar(np.arange(len(n)),n,color=np.where(n>=0,teal,coral))
    b.axhline(0,color=ink,lw=.7)
    b.set(title=f"{method}   ·   {n.sum():.3f} electrons",xlabel="Li shell index",
          ylabel="Assigned electrons",xticks=np.arange(len(n)))
    show(fig)
charge_view()
```

![LiF charge versus separation and contributions from individual lithium shells](figures/37-mulliken-and-lowdin-1.png)

Compare a diffuse basis with the minimal basis at the same distance. Which charge would you choose to reproduce the dipole of this particular diatomic?

```python
_ = widgets.interact(charge_view,method=list(methods),basis=bases,step=(0,4))
```

**Exercise.** Rescale one AO by a positive factor and inversely rescale the corresponding coefficient row. Transform the overlap too. Predict which assignment stays unchanged by using the diagonal of a similarity transformation. Test your answer before attempting a rotation that mixes two atoms.

**Reading and source.** [Mulliken's population analysis](https://doi.org/10.1063/1.1740588), [Löwdin's symmetric orthogonalization](https://doi.org/10.1063/1.1747632), [PySCF's density construction and Mulliken implementation](https://pyscf.org/_modules/pyscf/scf/hf.html) and [the Psi4 property conventions](https://psicode.org/psi4manual/master/oeprop.html).

[36 · Circular dichroism](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [38 · Stockholder atoms and Hirshfeld-I](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md)
