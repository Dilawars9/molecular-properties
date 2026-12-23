# 05 · How a virtual state polarizes a molecule

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/05-perturbation-theory.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/05-perturbation-theory.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [03 · One electron, two electrons and the energy of a pair](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md) · [04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md)

**Which excited states let a bond polarize?** For H₂⁺ there is just one electron. We can include every excited state supported by a finite basis and check the answer by diagonalizing in an electric field. Then we will try the same shortcut on LiH and measure what it misses.

## 1 · Build the unperturbed problem

Clamp two protons at $`z=\pm 1`$ bohr and use an augmented basis to allow charge to move away from the nuclei. The electronic Hamiltonian is $`h=T+V_{\rm nuc}`$. The AO coefficients solve $`hC=SC\varepsilon`$. Their columns are orthonormal under $S$.

For a uniform field $F$ along unit vector $u$, the energy of a positive charge is $`-F u\cdot r`$. The electron has the opposite sign. Thus the electronic perturbation is $+Fv$ with $`v=u\cdot r`$ and the nuclear energy acquires $`-F u\cdot\mu_{\rm nuc}`$. A fixed nuclear term is linear in field, so it drops out of the curvature.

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
ion = gto.M(atom="H 0 0 -1; H 0 0 1", unit="Bohr", charge=1, spin=1,
            basis="aug-cc-pvdz",verbose=0)
h = ion.intor("int1e_kin")+ion.intor("int1e_nuc")
S = ion.intor("int1e_ovlp")
r = ion.intor("int1e_r",comp=3)
e,C = eigh(h,S)
check(C.T@S@C,np.eye(len(e)))
print("lowest levels / Eh", e[:6], "metric condition number", np.linalg.cond(S))
```

```text
lowest levels / Eh [-1.1012477 -0.6646762 -0.4171828 -0.4171828 -0.3528657 -0.2486552] metric condition number 2964.6582262920074
```

## 2 · Remove the singular direction

Write $`c(F)=c_0+F c^{(1)}+\cdots`$ and choose a real continuous phase. Differentiating normalization at fixed $S$ gives $`c_0^{\mathsf T} S c^{(1)}=0`$. Collect the first power of the field in the eigenvalue equation.

```math
(h-e_0 S)c^{(1)}=-(v-e^{(1)} S)c_0 .
```

The matrix on the left has a zero eigenvalue. Multiply by $`c_0^{\mathsf T}`$ to recover $`e^{(1)}=c_0^{\mathsf T}v c_0`$. Then multiply by each excited row $`c_a^{\mathsf T}`$. Orthogonality removes the energy derivative, giving

```math
c^{(1)}=-R v c_0,\qquad
R=\sum_{a>0}\frac{c_a c_a^{\mathsf T}}{e_a-e_0},\qquad
(h-e_0S)R=I-S c_0c_0^{\mathsf T}.
```

This positive-denominator reduced resolvent acts on the right-hand side in AO coordinates. Test the projection explicitly. Replacing $S$ by $I$ in the last term is a subtle error in a Gaussian basis.

```python
c0,exc = C[:,0],C[:,1:]
R = (exc/(e[1:]-e[0])) @ exc.T
check(R@S@c0,0)
check((h-e[0]*S)@R,np.eye(len(e))-S@np.outer(c0,c0))
v = r[2]
c1 = -R@v@c0
slope = c0@v@c0
check((h-e[0]*S)@c1,-(v-slope*S)@c0)
print("normalization derivative", 2*c0@S@c1, "electronic slope", slope)
```

```text
normalization derivative 2.6978419498391304e-14 electronic slope 5.551115123125783e-16
```

## 3 · Derive the response tensor

The expansion $`E(F)=E(0)-\mu_u F-\alpha_{uu}F^2/2+\cdots`$ defines a positive polarizability for a concave ground-state energy. Differentiate the expectation of $`r_i`$ with respect to $`F_j`$. Both bra and ket change. For real orbitals their two contributions are equal.

```math
\alpha_{ij}=-\frac{\partial^2 E}{\partial F_i\partial F_j}
=2\sum_{a>0}\frac{d_{ai}d_{aj}}{e_a-e_0},
\qquad d_{ai}=c_0^{\mathsf T} r_i c_a .
```

Each term is a positive semidefinite outer product. A small gap enhances response only if a transition is allowed. Inversion makes even-to-even dipole matrix elements vanish here. The factor two above counts bra and ket, even for **one** electron.

```python
def field_response(energies, vectors, position):
    """Return virtual gaps and per-state static tensors for one real electron."""
    e, C = np.asarray(energies), np.asarray(vectors)
    if e.ndim != 1 or e.size < 2 or C.ndim != 2 or C.shape[1] != e.size:
        raise ValueError("Supply matching eigenvalues and eigenvectors")
    if np.iscomplexobj(C) or position.shape != (3, C.shape[0], C.shape[0]):
        raise ValueError("Use real orbitals and three AO position matrices")
    gap = e[1:]-e[0]
    if not np.all(np.isfinite(gap) & (gap > 1e-10)):
        raise ValueError("Require a nondegenerate ground level")
    r = np.einsum("i,xij,ja->ax", C[:,0], position, C[:,1:])
    return gap, 2*np.einsum("ax,ay,a->axy", r, r, 1/gap)

def curvature(minus, centre, plus, h):
    """Central second derivative on a symmetric grid."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive step")
    return ((plus-centre)+(minus-centre))/h**2

gaps,parts = field_response(e,C,r)
alpha = parts.sum(axis=0)
check(alpha[2,2],-2*c0@v@c1)
check(alpha[0,0],alpha[1,1])
check(alpha,np.diag(np.diag(alpha)))
print("α / atomic units\n",alpha)
print("gap, transverse and longitudinal contributions\n",
      np.c_[gaps,parts[:,0,0],parts[:,2,2]][:7])
```

```text
α / atomic units
 [[ 1.7083127  0.        -0.       ]
 [ 0.         1.7083127  0.       ]
 [-0.         0.         5.0617123]]
gap, transverse and longitudinal contributions
 [[0.4365715 0.        5.0467979]
 [0.684065  1.3604935 0.       ]
 [0.684065  0.2520627 0.       ]
 [0.748382  0.        0.       ]
 [0.8525926 0.        0.009456 ]
 [0.9256694 0.        0.       ]
 [0.9374599 0.        0.       ]]
```

## 4 · Check by direct finite fields

In the symmetric second difference the constant and linear terms cancel. The error starts with $`h_F^2 E^{(4)}(0)/12`$ for a smooth energy. At very small steps cancellation amplifies energy noise by $`1/h_F^2`$. Inspect several scales. Include a tilted field to test projection of a tensor onto a direction.

```python
def direct(F,u):
    nuclear = ion.atom_charges()@ion.atom_coords()
    field_h = h+F*np.einsum("i,ipq->pq",u,r)
    return eigh(field_h,S,eigvals_only=True)[0]+ion.energy_nuc()-F*(u@nuclear)

for u in [np.eye(3)[0],np.eye(3)[2],np.array([1.,0.,1.])/np.sqrt(2)]:
    target = u@alpha@u
    for step in [1e-2,1e-3,1e-4,1e-6]:
        fd = -curvature(direct(-step,u),direct(0,u),direct(step,u),step)
        print(u,step,"α and signed error",fd,fd-target)
        if step == 1e-4:
            check(fd,target,1e-4)
```

```text
[1. 0. 0.] 0.01 α and signed error 1.7086492473472603 0.0003365202183374105
[1. 0. 0.] 0.001 α and signed error 1.7083160868125447 3.359683621750875e-06
[1. 0. 0.] 0.0001 α and signed error 1.7083126468975252 -8.023139774770982e-08
[1. 0. 0.] 1e-06 α and signed error 1.709299368712891 0.0009866415839681064
[0. 0. 1.] 0.01 α and signed error 5.061464678919325 -0.00024760841638027387
[0. 0. 1.] 0.001 α and signed error 5.061709798415137 -2.4889205683109594e-06
[0. 0. 1.] 0.0001 α and signed error 5.061712227139026 -6.019667964096698e-08
[0. 0. 1.] 1e-06 α and signed error 5.0599524570316134 -0.0017598303040919916
[0.7071068 0.        0.7071068] 0.01 α and signed error 3.3855183777675713 0.0005058705352576354
[0.7071068 0.        0.7071068] 0.001 α and signed error 3.3850175604754895 5.0532431759009455e-06
[0.7071068 0.        0.7071068] 0.0001 α and signed error 3.3850125813472687 7.411495506204346e-08
[0.7071068 0.        0.7071068] 1e-06 α and signed error 3.384403868267327 -0.0006086389649864188
```

## 5 · Where does the independent-electron shortcut break?

For a restricted closed shell a frozen Fock operator gives two copies per occupied spatial orbital. Occupied-to-occupied rotations cancel in the density. The uncoupled value for LiH is therefore

```math
\alpha^{(0)}_{zz}=4\sum_{i\ {\rm occ}}\sum_{a\ {\rm vir}}
\frac{|\langle i|z|a\rangle|^2}{\varepsilon_a-\varepsilon_i}.
```

In a self-consistent field the induced density also changes the Coulomb and exchange matrices. Rebuild them by reconverging RHF for each field. Here we differentiate the dipole itself, so there is no need to correct a printed field energy for nuclear coupling.

```python
def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(mol)
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)

def dipole(mol, D, origin=(0., 0., 0.)):
    """Return nuclear and electronic vectors separately in e bohr."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("An origin has three Cartesian coordinates in bohr")
    with mol.with_common_orig(origin):
        r = mol.intor("int1e_r", comp=3)
    return mol.atom_charges() @ (mol.atom_coords()-origin), -expectation(D, r)

lih = closed("Li 0 0 0; H 0 0 1.595","aug-cc-pvdz")
occ = lih.mo_occ>0
z = lih.mol.intor("int1e_r")[2]
d = lih.mo_coeff[:,occ].T@z@lih.mo_coeff[:,~occ]
eps = lih.mo_energy
bare = 4*np.sum(d**2/(eps[~occ][None,:]-eps[occ][:,None]))
def relaxed_dipole(F):
    trial = scf.RHF(lih.mol)
    trial.get_hcore = lambda *args: lih.get_hcore()+F*z
    trial.conv_tol,trial.conv_tol_grad = 1e-13,1e-9
    trial.kernel(dm0=lih.make_rdm1())
    assert trial.converged
    return sum(dipole(lih.mol,trial.make_rdm1()))[2]

def coupled(s):
    return (relaxed_dipole(s)-relaxed_dipole(-s))/(2*s)
relaxed = coupled(.0001)
check(relaxed,coupled(.00005),.002)
print("LiH frozen Fock, relaxed RHF, difference / au",bare,relaxed,relaxed-bare)
```

```text
LiH frozen Fock, relaxed RHF, difference / au 12.537087095193483 20.788041893951004 8.25095479875752
```

## 6 · Inspect the spectral sum

Group degenerate levels before displaying a cutoff. An eigensolver is free to rotate a degenerate pair, changing its separate transverse contributions while preserving the group sum.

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

groups = np.split(np.arange(len(gaps)),np.where(np.diff(gaps)>1e-8)[0]+1)
terms = np.array([parts[idx].sum(axis=0) for idx in groups])
cumulative = np.cumsum(terms,axis=0)
check(cumulative[-1],alpha)
def spectrum_view(levels=3):
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    x = np.arange(1,len(groups)+1)
    for i,color,label in [(2,teal,"parallel"),(0,coral,"transverse")]:
        a.step(x,cumulative[:,i,i],where="mid",color=color,label=label,lw=2)
        a.scatter(levels,cumulative[levels-1,i,i],color=color)
        b.bar(x+(.18 if i else -.18),terms[:,i,i],.36,color=color,alpha=.9)
    b.axvline(levels+.5,ls=":",color=ink)
    a.set(title="Accumulated response",ylabel="Polarizability / au",xlabel="Groups included")
    b.set(title=f"Through gap {gaps[groups[levels-1][0]]:.3f} Eh",ylabel="Contribution / au",xlabel="Group in energy order")
    a.legend(frameon=False)
    show(fig)
spectrum_view()
```

![Directional polarizabilities and contributions from successive excited states](figures/05-perturbation-theory-1.png)

Find the first cutoff giving 95% of the final longitudinal response. Does it also capture 95% in the transverse direction?

```python
_ = widgets.interact(spectrum_view,levels=widgets.IntSlider(value=3,min=1,max=len(groups),continuous_update=False))
```

**Worked check.** Divide the cumulative diagonal by its final value component by component. The first crossing is physically meaningful here because each increment is nonnegative. Off-diagonal components need not be monotone.

```python
for i in (0,2):
    print("axis",i,"groups to 95%",1+np.flatnonzero(cumulative[:,i,i]>=.95*alpha[i,i])[0])
```

```text
axis 0 groups to 95% 10
axis 2 groups to 95% 1
```

**Limits and reading.** The finite Gaussian calculation discretizes the continuum. A weak-field curvature at zero is the goal here. Avoid interpreting a strong-field minimum of a finite matrix as a stable isolated molecule. See [Mitroy, Safronova and Clark](https://doi.org/10.1088/0953-4075/43/20/202001) for sum rules, [Hait and Head-Gordon](https://doi.org/10.1039/C8CP03569E) for molecular benchmarks and [PySCF’s coupled-perturbed HF solver](https://pyscf.org/_modules/pyscf/scf/cphf.html) for density feedback.

[04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [06 · What survives at stationarity?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/06-stationarity.md)
