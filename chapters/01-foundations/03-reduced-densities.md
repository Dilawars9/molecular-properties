# 03 · One electron, two electrons and the energy of a pair

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/03-reduced-densities.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/03-reduced-densities.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md)

**Why can an excellent electron count conceal a wrong electron repulsion?** Build the two-electron Hamiltonian for helium and H₂, diagonalize it, and recover the energy twice. A deliberately misplaced pair of indices will pass a shape check and fail a physical one.

## 1 · Choose a space small enough to audit

Use real orthonormal spatial orbitals $`\phi_p`$ from restricted Hartree–Fock (RHF). Put one alpha and one beta electron in every possible orbital pair. Label rows by the alpha orbital $p$ and columns by the beta orbital $r$. There are $L^2$ determinants for $L$ orbitals. For the singlet ground state the spatial function is symmetric. Its antisymmetric spin factor has unit norm.

```math
\Psi(1,2)=\sum_{pr} C_{pr}\phi_p(1)\phi_r(2),\qquad
C=C^{\mathsf T},\qquad \sum_{pr} C_{pr}^2=1 .
```

Here $C$ contains **configuration** amplitudes. We call the AO to orbital coefficient matrix $U$ to distinguish them. Unlike the orthonormal orbitals, the atomic basis has metric $S$. The relation $`U^{\mathsf T} S U=I`$ is what lets us use ordinary Kronecker deltas below.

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
from pyscf import ao2mo, fci
def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

def integrals(mf):
    U = mf.mo_coeff
    L = U.shape[1]
    check(U.T @ mf.get_ovlp() @ U, np.eye(L))
    h = U.T @ mf.get_hcore() @ U
    g = ao2mo.kernel(mf.mol, U, compact=False).reshape((L,)*4)
    return h, g

def hydrogen(R):
    return closed([("H",(0,0,0)), ("H",(0,0,R))], "sto-3g")

he = closed("He 0 0 0")
stretch = hydrogen(2.4)
h, g = integrals(stretch)
print("one-body matrix\n", h, "\n(00|11), (01|01)", g[0,0,1,1],g[0,1,0,1])
```

```text
one-body matrix
 [[-0.7129149 -0.       ]
 [-0.        -0.6579366]]
(00|11), (01|01) 0.4975045427957405 0.27812444314879503
```

## 2 · Build the secular matrix one operator at a time

Write $`h_{pq}`$ for kinetic energy plus nuclear attraction. In chemists' order the first two indices in $g$ belong to the **same coordinate**.

```math
g_{pqrs}=\iint \phi_p(1)\phi_q(1)r_{12}^{-1}
                   \phi_r(2)\phi_s(2)\,d^3r_1\,d^3r_2 .
```

In a matrix element between products $pr$ and $qs$, the spectator integrates to $`\delta_{rs}`$ when $h$ acts on electron 1. Applying the same argument to electron 2 gives

```math
H_{pr,qs}=h_{pq}\delta_{rs}+\delta_{pq}h_{rs}+g_{pqrs}.
```

The repulsion appears once because there is one unordered electron pair. The code moves the axes **before** flattening. We diagonalize the whole fixed-spin-projection space and check exchange symmetry of the lowest vector. A unique singlet is assumed here.

```python
def solve_pair(h, g):
    L = len(h)
    I = np.eye(L)
    H = (np.einsum("pq,rs->prqs",h,I) + np.einsum("pq,rs->prqs",I,h)
         + g.transpose(0,2,1,3)).reshape(L*L,L*L)
    check(H, H.T)
    levels, states = eigh(H)
    check(H @ states[:,0], levels[0]*states[:,0])
    C = states[:,0].reshape(L,L)
    check(C, C.T)
    return levels[0], C

energy, C = solve_pair(h,g)
print("electronic energy", energy, "\nconfiguration amplitudes\n",C)
print("weights of doubly occupied configurations", np.diag(C)**2)
```

```text
electronic energy -1.1577454575596295
configuration amplitudes
 [[ 0.7824509  0.       ]
 [ 0.        -0.6227123]]
weights of doubly occupied configurations [0.6122294 0.3877706]
```

## 3 · Integrate out the spectator

For a spin-independent one-body operator, the two equivalent coordinates give the factor two. Integrating over coordinate 2 sets the two spectator indices equal. For a two-body operator keep both coordinates and count ordered pairs. In the following real convention

```math
D_{pq}=2\sum_r C_{pr} C_{qr},\qquad
\Gamma_{pqrs}=2C_{pr}C_{qs}.
```

Contracting the second electron gives $`\sum_r\Gamma_{pqrr}=D_{pq}`$. More generally this contraction returns $(N-1)D$ since each electron has $N-1$ possible partners. The full pair trace counts $N(N-1)$, not the number of distinct pairs. Thus

```math
E_{\mathrm{el}}=\sum_{pq}D_{qp}h_{pq}
       +\frac12\sum_{pqrs}\Gamma_{pqrs}g_{pqrs}.
```

Use PySCF's full configuration interaction (FCI) implementation both as an independent diagonalizer and to check the arrays. Its energy here excludes nuclear repulsion. Do not compare that scalar directly with a printed molecular total.

```python
def singlet_rdms(C):
    """Spin-summed 1- and 2-RDMs of two electrons in real orthonormal orbitals."""
    C = np.asarray(C)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or np.iscomplexobj(C):
        raise ValueError("Supply a square real singlet coefficient matrix")
    if not np.allclose(C, C.T, atol=1e-9, rtol=0) or abs(np.sum(C*C)-1) > 1e-9:
        raise ValueError("Normalize the coefficients and check spin symmetry")
    return 2*C@C.T, 2*np.einsum("pr,qs->pqrs", C, C)

def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)

def audit(mf):
    h,g = integrals(mf)
    E,C = solve_pair(h,g)
    D,G = singlet_rdms(C)
    check(np.trace(D),2)
    check(np.einsum("pqrr->pq",G),D)
    check(np.einsum("pprr->",G),2)
    one = expectation(D,h)
    pair = .5*np.einsum("pqrs,pqrs",g,G)
    check(one+pair,E)
    Eref, ci = fci.direct_spin1.kernel(h,g,len(h),(1,1),tol=1e-13)
    dref,gref = fci.direct_spin1.make_rdm12(ci,len(h),(1,1))
    check(E,Eref)
    check(D,dref,2e-6)
    check(G,gref,2e-6)
    wrong = .5*np.einsum("pqrs,pqrs",g,G.swapaxes(1,2))
    print("one, pair, nuclear, total / Eh", one,pair,mf.energy_nuc(),E+mf.energy_nuc())
    print("swapped-index repulsion error / Eh", wrong-pair)
    assert abs(wrong-pair) > 1e-5
    return D,G

Dhe,Ghe = audit(he)
D,G = audit(stretch)
```

```text
one, pair, nuclear, total / Eh -3.848844462809995 0.9612496317190583 0 -2.8875948310909365
swapped-index repulsion error / Eh -0.21575200923814342
one, pair, nuclear, total / Eh -1.383191830261676 0.22544637270204632 0.22049050455000002 -0.9372549530096295
swapped-index repulsion error / Eh -0.21378230456432895
```

## 4 · What is missing from a one-electron picture?

Flip the relative sign of the two doubly occupied configurations in minimal H₂. By inversion symmetry the mixed configurations vanish. The diagonal occupations therefore depend on the squares of the two amplitudes, while the pair energy also sees their product. Neither the charge density nor even this entire 1-RDM tells these two trial states apart. This example concerns arbitrary wavefunctions at the same density. It does not contradict a ground-state variational principle.

```python
flipped = C.copy()
flipped[1,1] *= -1
D2,G2 = singlet_rdms(flipped)
check(D,D2)
print("max density change", abs(D-D2).max())
print("energy cost / Eh", .5*np.einsum("pqrs,pqrs",g,G2-G))
```

```text
max density change 3.0996852883132345e-15
energy cost / Eh 0.5420554052779412
```

## 5 · Follow dissociation

Natural occupations are eigenvalues of $D$ in an orthonormal basis. For a restricted determinant they are 2 and 0. The dissociated singlet approaches 1 and 1. This is static correlation from two competing configurations. FCI is exact **within** the selected orbital space. Changing the basis changes that limit.

Each marker below comes from a new molecular integral calculation. Cache the sweep so the slider only redraws the plot.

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

def row(R):
    mf = hydrogen(R)
    e,c = solve_pair(*integrals(mf))
    occ = np.linalg.eigvalsh(singlet_rdms(c)[0])[::-1]
    return [mf.e_tot, e+mf.energy_nuc(), *occ]

lengths = np.linspace(.6,3.2,27)
hf, exact, n1,n2 = np.array([row(R) for R in lengths]).T
assert np.all(exact <= hf+1e-10)
check(n1+n2,2)
def bond_view(R=2.4):
    k = np.argmin(abs(lengths-R))
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for ax,y,z,labels in [(a,hf,exact,("RHF","FCI")),(b,n1,n2,("larger","smaller"))]:
        ax.axvline(lengths[k],color=ink,ls=":",lw=1)
        for curve,color,label in zip([y,z],[teal,coral],labels):
            ax.plot(lengths,curve,color=color,label=label)
            ax.scatter(lengths[k],curve[k],color=color)
        ax.set_xlabel("H–H distance / Å")
        ax.legend(frameon=False)
    a.set(title=f"Correlation energy   {exact[k]-hf[k]:.4f} Eh",ylabel="Total energy / Eh")
    b.set(title=f"Natural occupations   {n1[k]:.2f}, {n2[k]:.2f}",ylabel="Electrons")
    show(fig)
bond_view()
```

![H₂ restricted and exact finite-basis energies with natural occupations](figures/03-reduced-densities-1.png)

Move to the shortest and longest distances. Which changes faster near equilibrium, the energy difference or the smaller occupation?

```python
_ = widgets.interact(bond_view,R=widgets.FloatSlider(value=2.4,min=.6,max=3.2,step=.1,description="R / Å",continuous_update=False))
```

## 6 · Extend the experiment

**Exercise.** Replace STO-3G by cc-pVDZ. Why might the smaller plotted occupation now appear to violate the count? The sweep unpacks just two eigenvalues. Sum the tail explicitly and plot it as a third curve. Keep the full trace check. At large separation the singlet and triplet become close, so inspect the gap and exchange symmetry before assigning the state.

**Source tour.** Follow [PySCF's direct spin solver and RDM reordering](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#make_rdm12) and [AO to MO integral transformations](https://pyscf.org/contributor/ao2mo_developer.html). Compare with the discussion of expectation values in [Helgaker et al.](https://doi.org/10.1021/cr2002239).

[02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md)
