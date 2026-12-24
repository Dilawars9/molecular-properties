# 02 · From orbital coefficients to charge and spin

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/02-orbital-density.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/02-orbital-density.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [01 · What does a molecular property measure?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/01-measuring-properties.md)

**Which parts of a triplet oxygen molecule carry its two excess alpha electrons?** Start from occupied orbitals, reconstruct the matrices and numerical density for water and O₂, then test what survives a rotation of the occupied space.

All spatial orbitals use a common real AO basis. The density formula also covers complex coefficients. Collinear unrestricted calculations have separate alpha and beta orbital sets.

**Imported orbitals.** Check every coefficient for a finite value before multiplying by occupations. Even an unoccupied column containing a missing value can contaminate the product because zero times NaN is NaN. Complex coefficients are allowed here. Conjugation in the density preserves populations under orbital rephasing.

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
def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

hf = closed(water())
oxygen = gto.M(atom="O 0 0 -.60376; O 0 0 .60376", basis="cc-pvdz",spin=2,verbose=0)
uhf = scf.UHF(oxygen).run(conv_tol=1e-11)
assert uhf.converged
print("water coefficients and occupations",hf.mo_coeff.shape,hf.mo_occ)
print("oxygen Nα, Nβ",oxygen.nelec,"occupation sums",np.sum(uhf.mo_occ,axis=1))
print("UHF spin diagnostics",uhf.spin_square())
```

```text
water coefficients and occupations (24, 24) [2. 2. 2. 2. 2. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
oxygen Nα, Nβ (9, 7) occupation sums [9. 7.]
UHF spin diagnostics (np.float64(2.033052866613967), np.float64(3.02195490807786))
```

## 1 · What the columns store

For $K$ atomic orbitals and $L$ molecular orbitals, $C$ is a $K$ by $L$ matrix. Column i contains the coordinates of one MO. Since the basis functions overlap, their metric is $`S_{\mu\nu}=\langle\chi_\mu|\chi_\nu\rangle`$. Orthonormality means $`C^\dagger S C=I`$.

Expand each occupied orbital at a single point and multiply by its conjugate. The occupation $`f_i`$ multiplies the probability once.

```math
\begin{aligned}
\psi_i(\mathbf r)&=\sum_\mu\chi_\mu(\mathbf r)C_{\mu i},\\[0pt]
n(\mathbf r)&=\sum_i f_i\psi_i(\mathbf r)\psi_i^*(\mathbf r)\\[0pt]
&=\sum_{\mu\nu}\chi_\mu(\mathbf r)
\left(\sum_i C_{\mu i}f_i C_{\nu i}^*\right)\chi_\nu^*(\mathbf r).
\end{aligned}
```

The parenthesis defines $`D_{\mu\nu}`$. In NumPy a length-L vector multiplies columns by broadcasting across the final axis. Writing `(C*occ) @ (C*occ).T` accidentally squares the occupation.

```python
def density(C, occ):
    """AO density for one set of orbital columns, including complex phases."""
    C, occ = np.asarray(C), np.asarray(occ)
    if C.ndim != 2 or occ.shape != (C.shape[1],) or np.iscomplexobj(occ):
        raise ValueError("Use one real occupation per orbital column")
    if not (np.isfinite(C).all() and np.isfinite(occ).all() and np.all((0 <= occ) & (occ <= 2))):
        raise ValueError("Use finite coefficients and spatial occupations in [0, 2]")
    return (C * occ) @ C.conj().T

C, f, S = hf.mo_coeff, hf.mo_occ, hf.get_ovlp()
D = density(C,f)
check(C.T@S@C,np.eye(C.shape[1]))
check(D,hf.make_rdm1())
wrong = (C*f)@(C*f).T
print("Tr(D), Tr(DS), double weighting",np.trace(D),np.trace(D@S),np.trace(wrong@S))
check(np.trace(wrong@S),2*hf.mol.nelectron)
```

```text
Tr(D), Tr(DS), double weighting 6.524303169923635 10.00000000000001 20.00000000000002
```

## 2 · Two invariants and a counterexample

Integrate the expansion over space. The final integral is $`S_{\nu\mu}`$, giving $`N=\mathrm{Tr}(DS)`$. Inserting $`C^\dagger S C`$ between two density matrices gives $`DSD=C f^2 C^\dagger`$ with f understood as a diagonal matrix. For occupations zero and two this is $2D$. In each UHF channel occupations are zero or one so it is $`D^\sigma`$.

For O₂, PySCF's `spin=2` specifies the difference in electron counts. The expected pure triplet value of $`\langle S^2\rangle`$ in units of $`\hbar^2`$ is two. The observed UHF expectation can exceed it. Electron count and spin purity are different checks.

```python
Da, Db = [density(c,n) for c,n in zip(uhf.mo_coeff,uhf.mo_occ)]
So = uhf.get_ovlp()
check(D@S@D,2*D)
for d,n in zip((Da,Db),oxygen.nelec):
    check(d@So@d,d)
    check(np.trace(d@So),n)
check(np.stack([Da,Db]),uhf.make_rdm1())
print("total and signed spin counts",np.trace((Da+Db)@So),np.trace((Da-Db)@So))
print("using closed-shell rule on O2",np.linalg.norm((Da+Db)@So@(Da+Db)-2*(Da+Db)))
```

```text
total and signed spin counts 15.999999999999998 1.9999999999999987
using closed-shell rule on O2 1.24405166085276
```

## 3 · Follow one electron-density value

Let $`A_{g\mu}=\chi_\mu(\mathbf r_g)`$. Then $AC$ is the sampled MO array. The grid contraction needs only the diagonal of $`ADA^\dagger`$. Building its full square would scale quadratically with the point count. Multiply D into the AO rows first, multiply elementwise by the conjugate AO values, then sum the basis index.

```python
from pyscf import dft
ni = dft.numint
def sample(A,d):
    return ((A@d)*A.conj()).sum(axis=1).real

probe = np.array([[0.,0.,0.],[1.,0.,1.],[0.,0.,3.]]) # bohr
A = ni.eval_ao(hf.mol,probe)
by_mo = abs(A@C)**2*f
print("AO shape",A.shape)
print("occupied contributions per bohr³",by_mo[:,f>0])
check(by_mo.sum(axis=1),sample(A,D))
check(sample(A,D),ni.eval_rho(hf.mol,A,D))
print("exact contraction vs diagonal-only",sample(A,D),sample(A,np.diag(np.diag(D))))
```

```text
AO shape (3, 24)
occupied contributions per bohr³ [[283.9356745  11.9168439   0.          1.3355116   0.       ]
 [  0.0000024   0.1086272   0.1619196   0.0749151   0.       ]
 [  0.          0.0006689   0.          0.0029118   0.       ]]
exact contraction vs diagonal-only [297.1880299   0.3454642   0.0035806] [298.2699592   0.1409016   0.0022908]
```

Discarding off-diagonal AO entries removes interference terms. A negative off-diagonal coefficient can reduce the density even though the probability density itself is nonnegative. The spin difference can have either sign.

## 4 · Count electrons by quadrature

PySCF quadrature coordinates are in bohr and weights are volumes in bohr cubed. Keep the converged orbitals fixed across grids. Integrating a two-dimensional cut would have the wrong dimension. The block loop keeps peak storage proportional to block size times basis size.

```python
def count(mol, matrices, level):
    g = dft.gen_grid.Grids(mol)
    g.level = level
    g.build()
    totals = np.zeros(len(matrices))
    for i in range(0,len(g.weights),4096):
        sl = slice(i,i+4096)
        a = ni.eval_ao(mol,g.coords[sl])
        totals += [g.weights[sl]@sample(a,d) for d in matrices]
    return len(g.weights),totals
for level in [0,1,3]:
    points,ab = count(oxygen,[Da,Db],level)
    print(points,"points   Nα,Nβ",ab,"spin error",ab[0]-ab[1]-2)
check(ab,oxygen.nelec,2e-5)
```

```text
2176 points   Nα,Nβ [9.0007129 7.0007327] spin error -1.9846978535298376e-05
10360 points   Nα,Nβ [9.0000092 7.0000026] spin error 6.6305482580020225e-06
28168 points   Nα,Nβ [9.        7.0000002] spin error -2.1740708255890695e-07
```

## 5 · Is an orbital uniquely determined by the density?

For occupied columns $O$ with common occupation f and a unitary transformation U, $`f(OU)(OU)^\dagger=fOO^\dagger`$. Mix a virtual orbital into one occupied column instead. Orthonormality survives and so does the electron count, but the occupied projector moves. That distinction is essential for response theory.

```python
occupied = C[:,f>0]
Q,_ = np.linalg.qr(np.random.default_rng(7).normal(size=(5,5)))
rotated = occupied@Q
check(2*rotated@rotated.T,D)
tilted = occupied.copy()
tilted[:,-1] = occupied[:,-1]*np.cos(.3)+C[:,5]*np.sin(.3)
Dt = 2*tilted@tilted.T
check(np.trace(Dt@S),10.)
print("maximum change at the three points",abs(sample(A,Dt)-sample(A,D)).max())
assert np.linalg.norm(Dt-D)>.01
```

```text
maximum change at the three points 0.14721319555195578
```

## 6 · Explore the oxygen bond

Cut the molecule in an xz plane at a chosen y. Density varies rapidly near the oxygen cores. The total-density view uses a logarithmic scale. The spin view keeps a signed linear scale and shows minority-spin regions in blue. Markers show nuclear projections even for a displaced plane.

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

def spin_view(offset=0., field="Spin"):
    z,x = np.meshgrid(np.linspace(-4,4,161),np.linspace(-3,3,121))
    pts = np.c_[x.ravel(),np.full(x.size,offset),z.ravel()]
    a = ni.eval_ao(oxygen,pts)
    up,down = [sample(a,d).reshape(x.shape) for d in (Da,Db)]
    s = up-down
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    if field=="Spin":
        bound = max(.001,np.max(abs(s)))
        im = ax.pcolormesh(z,x,s,cmap="RdBu_r",vmin=-bound,vmax=bound,shading="auto")
        ax.set_title("Spin density  ·  bohr⁻³")
    else:
        im = ax.pcolormesh(z,x,np.log10(up+down+1e-12),cmap="viridis",shading="auto")
        ax.set_title("log₁₀ total density in atomic units")
    fig.colorbar(im,ax=ax,shrink=.8)
    ax.scatter(oxygen.atom_coords()[:,2],[0,0],s=30,fc="none",ec=ink)
    ax.set(xlabel="z / bohr",ylabel="x / bohr",aspect="equal")
    for i,color in [(60,teal),(80,coral)]:
        bx.plot(z[i],s[i],color=color,label=f"x = {x[i,0]:g}")
    bx.axhline(0,lw=.6,c=ink)
    bx.set(title=f"Spin cuts at y = {offset:.1f} bohr",xlabel="z / bohr",ylabel="Spin density / bohr⁻³")
    bx.legend()
    show(fig)
spin_view()
```

![A density slice and line through triplet oxygen](figures/02-orbital-density-1.png)

Move the plane away from the bond axis and follow the spin density associated with the open π shells.

```python
_ = widgets.interact(spin_view,offset=widgets.FloatSlider(min=0,max=2,step=.1,continuous_update=False),
                     field=["Spin","Total"])
```

## 7 · Further investigation

**Prediction.** Replace the fractional occupation of one alpha orbital by 0.5. Its contribution to the electron count halves, whereas its weight in $DSD$ falls to a quarter. This gives an explicit counterexample to idempotency as a universal test of density quality.

**Source tour.** Inspect [make_rdm1](https://pyscf.org/_modules/pyscf/scf/hf.html#make_rdm1) and [eval_ao and eval_rho](https://pyscf.org/_modules/pyscf/dft/numint.html#eval_rho). Locate the optimized contraction that replaces our dense row product. Compare the assumptions behind the two spin matrices with [PySCF's SCF guide](https://pyscf.org/user/scf.html). For the overlap metric see [Löwdin, 1950](https://doi.org/10.1063/1.1747632).

[01 · What does a molecular property measure?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/01-measuring-properties.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [03 · One electron, two electrons and the energy of a pair](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md)
