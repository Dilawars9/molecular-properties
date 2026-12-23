# 06 · What survives at stationarity?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/06-stationarity.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/06-stationarity.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/06-stationarity.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [03 · One electron, two electrons and the energy of a pair](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md) · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md)

**Why is a field derivative simple while a bond derivative still needs an overlap term?** Measure the signed dipole of CO from a fixed-basis perturbation. Then stretch H₂⁺ with atom-centered functions and separate three contributions to its gradient. All derivatives below are energy **slopes**. A force carries the opposite sign.

## 1 · Start with a constrained stationary point

Let $x$ be an external parameter. For a normalized eigenvector of a Hermitian Hamiltonian in a fixed Hilbert space, the two terms involving the wavefunction derivative reduce to the derivative of its norm.

```math
\frac{dE}{dx}=\langle\psi|H'|\psi\rangle+
E\left(\langle\psi'|\psi\rangle+\langle\psi|\psi'\rangle\right)
=\langle\psi|H'|\psi\rangle .
```

RHF instead minimizes over determinants. Write the Lagrangian as $`\mathcal L=E(C,x)-\mathrm{Tr}[\Lambda(C^\dagger S C-I)]`$, with occupied columns and the occupancy factor absorbed into $`\Lambda`$. At the stationary point the chain-rule terms multiplying $C'$ and $`\Lambda'`$ vanish. The partial derivative of the **constraint** survives if $S$ varies. This argument assumes converged stationary orbitals on a smooth state branch. For a nonvariational energy one may need additional multipliers.

## 2 · A field at fixed nuclei

For a field along z only the one-body Hamiltonian and nuclear field energy change explicitly. The basis is field independent, so $S'=0$. With spin-summed $D$ the converged derivative is

```math
\frac{dE}{dF}=\mathrm{Tr}(D z)-\sum_A Z_A R_{Az}=-\mu_z.
```

At zero field use a frozen density for a tangent line. Compare that line with a relaxed field calculation. Their slopes should meet even though the second derivatives differ.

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

co = closed("C 0 0 0; O 0 0 1.1282")
z = co.mol.intor("int1e_r")[2]
D0 = co.make_rdm1()
znuc = co.mol.atom_charges()@co.mol.atom_coords()[:,2]
slope = expectation(D0,z)-znuc
def field_energy(F):
    trial = scf.RHF(co.mol)
    trial.get_hcore = lambda *args: co.get_hcore()+F*z
    trial.conv_tol, trial.conv_tol_grad = 1e-13,1e-9
    trial.kernel(dm0=D0)
    assert trial.converged
    return trial.e_tot-F*znuc

print("electronic slope, nuclear slope, sum",expectation(D0,z),-znuc,slope)
for f in [.002,.001,.0005,.00025]:
    plus,minus = field_energy(f),field_energy(-f)
    fd = (plus-minus)/(2*f)
    tangent = co.e_tot+f*slope
    print("F, slope error, relaxation / F²",f,fd-slope,(plus-tangent)/f**2)
    assert plus < tangent
check(fd,slope,3e-6)
```

```text
electronic slope, nuclear slope, sum 17.14781760306689 -17.055912109874424 0.09190549319246699
F, slope error, relaxation / F² 0.002 -1.3241233641991812e-05 -6.093254338424003
F, slope error, relaxation / F² 0.001 -3.3137579116271354e-06 -6.089949337706457
```

```text
F, slope error, relaxation / F² 0.0005 -8.31803713907675e-07 -6.088299585371715
F, slope error, relaxation / F² 0.00025 -2.1127253191366435e-07 -6.087481096983538
```

The energy gain from relaxation is second order here. A roughly constant last column shows why a frozen-density slope can work even though a frozen-density polarizability would fail. Replacing the Hamiltonian in PySCF does not change its nuclear repulsion routine. The $`-F\mu_{\rm nuc}`$ term above must be included exactly once.

## 3 · Differentiate the metric

Let the second proton move along z by changing the separation $R$ in bohr. The first stays fixed. For H₂⁺ the exact one-electron solution **in this basis** obeys $`hc=\epsilon Sc`$ and $`c^\dagger S c=1`$. Differentiate both sides of the scalar energy and the constraint.

```math
\epsilon'=c^\dagger h'c+
\epsilon(c'^\dagger Sc+c^\dagger Sc'),\qquad
c'^\dagger Sc+c^\dagger Sc'=-c^\dagger S'c .
```

Substitution and differentiation of $1/R$ give

```math
E'=c^\dagger h'c-\epsilon c^\dagger S'c-\frac{1}{R^2}.
```

The overlap term is one part of the moving-basis correction. The AO matrix derivative $h'$ **already contains** derivatives of its basis functions on both sides as well as the derivative of nuclear attraction. Dropping the overlap term alone does not produce a pure electrostatic Hellmann–Feynman force.

```python
def eigen_slope(c, energy, dh, ds):
    """Explicit Hamiltonian and overlap terms for a metric-normalized eigenpair."""
    return np.vdot(c, dh@c).real, -energy*np.vdot(c, ds@c).real

def ion_at(R):
    m = gto.M(atom=[("H",(0,0,0)),("H",(0,0,R))],unit="Bohr",
              basis="cc-pvdz",charge=1,spin=1,verbose=0)
    mf = scf.RHF(m).run()
    assert mf.converged
    return mf

def operators(mf):
    m = mf.mol
    grad = mf.nuc_grad_method()
    dh = grad.hcore_generator(m)(1)[2]
    start,stop = m.aoslice_by_atom()[1,2:]
    rows = np.zeros_like(dh)
    rows[start:stop] = grad.get_ovlp(m)[2,start:stop]
    return dh,rows+rows.T

mf = ion_at(2.4)
print("solver",type(mf).__name__, "occupations",mf.mo_occ)
dh,ds = operators(mf)
print("moving AO indices",mf.mol.aoslice_by_atom()[1,2:],"norms",np.linalg.norm(dh),np.linalg.norm(ds))
```

```text
solver HF1e occupations [1. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
moving AO indices [ 5 10] norms 1.2850141229567322 0.9950892228930313
```

## 4 · Audit the integral derivatives before the energy

In the gradient interface `get_ovlp` supplies the derivative on the bra center. Keep only the rows on atom 1, counting from zero. Transposing supplies the ket contribution. Where both centers move the sum should vanish for overlap because a rigid translation changes no relative distance. The core derivative generator already symmetrizes its result.

Check the two arrays directly by displacing the same center. This localizes a sign or atom-index error that a final scalar contraction might hide.

```python
R0 = 2.4
s = 1e-4
left,right = ion_at(R0-s),ion_at(R0+s)
for exact,A,B in [(dh,left.get_hcore(),right.get_hcore()),(ds,left.get_ovlp(),right.get_ovlp())]:
    diff = (B-A)/(2*s)
    print("largest component error",abs(diff-exact).max())
    check(diff,exact,2e-7)
i,j = mf.mol.aoslice_by_atom()[1,2:]
check(ds[i:j,i:j],0)
```

```text
largest component error 1.4597940634075712e-09
largest component error 2.432886558878522e-09
```

## 5 · Close the energy derivative in three ways

Use the signed derivative along the second atom's z coordinate. Translational invariance predicts equal and opposite gradients. Compare the manual contraction with the complete analytic PySCF gradient and central differences at several spacings.

```python
def pieces(mf,R):
    c = mf.mo_coeff[:,0]
    eps = mf.mo_energy[0]
    check(c@mf.get_ovlp()@c,1)
    check(eps+1/R,mf.e_tot)
    direct,metric = eigen_slope(c,eps,*operators(mf))
    return np.array([direct,metric,-1/R**2])

terms = pieces(mf,R0)
ref = mf.nuc_grad_method().kernel()
print("h derivative, metric, nuclear / Eh per bohr",terms)
print("manual, analytic, overlap omitted",terms.sum(),ref[1,2],terms[[0,2]].sum())
check(terms.sum(),ref[1,2])
check(ref.sum(axis=0),0)
for s in [.02,.01,.005,.001,.0002]:
    fd = (ion_at(R0+s).e_tot-ion_at(R0-s).e_tot)/(2*s)
    print("step, full error, omitted error",s,terms.sum()-fd,terms[[0,2]].sum()-fd)
check(terms.sum(),fd,1e-7)
assert abs(terms[1]) > 1e-4
```

```text
h derivative, metric, nuclear / Eh per bohr [ 0.4139335 -0.2111403 -0.1736111]
manual, analytic, overlap omitted 0.029182039591739484 0.02918203959173951 0.24032236724638573
step, full error, omitted error 0.02 7.291730584668699e-06 0.2111476193852309
step, full error, omitted error 0.01 1.8227473794762972e-06 0.21114215040202572
step, full error, omitted error 0.005 4.5567535722490504e-07 0.21114078333000347
step, full error, omitted error 0.001 1.8227146236782232e-08 0.21114034588179248
step, full error, omitted error 0.0002 7.296983017823777e-10 0.21114032838434454
```

## 6 · Does the zero of the slope coincide with the minimum?

Calculate a curve with independent finite differences. The scatter points are never computed from derivative integrals. The interaction changes only the displayed formula. It cannot change the underlying electronic energy.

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

Rs = np.linspace(1.4,3.8,25)
states = [ion_at(t) for t in Rs]
energies = np.array([w.e_tot for w in states])
Hpart,Sterm,Vpart = np.array([pieces(w,t) for w,t in zip(states,Rs)]).T
slopes = np.array([(ion_at(t+.0002).e_tot-ion_at(t-.0002).e_tot)/.0004 for t in Rs])
check(Hpart+Sterm+Vpart,slopes,2e-7)
def gradient_view(overlap=True,R=2.4):
    curve = Hpart+Vpart+(Sterm if overlap else 0.)
    k = np.argmin(abs(Rs-R))
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    a.plot(Rs,energies,color=ink,lw=2)
    a.scatter(Rs[k],energies[k],color=coral,zorder=3)
    a.set(title="H₂⁺   ·   fixed left proton",ylabel="Total energy / Eh")
    b.axhline(0,color=ink,lw=.7)
    b.plot(Rs,curve,color=teal,lw=2,label="With overlap" if overlap else "Overlap omitted")
    b.scatter(Rs,slopes,color=coral,s=14,label="Displaced energies")
    b.set(title=f"Slope error   {curve[k]-slopes[k]:+.5f}",ylabel="dE/dR  /  Eh per bohr")
    b.legend(frameon=False)
    for ax in (a,b):
        ax.axvline(Rs[k],color=ink,ls=":",lw=1)
        ax.set_xlabel("Proton separation / bohr")
    show(fig)
gradient_view()
```

![Bond energy and slopes with and without the overlap derivative](figures/06-stationarity-1.png)

Turn off the overlap term near the minimum. Would a geometry optimizer move in the correct direction? Inspect the sign of the force on the right proton.

```python
_ = widgets.interact(gradient_view,overlap=True,R=widgets.FloatSlider(value=2.4,min=1.4,max=3.8,step=.1,continuous_update=False))
```

**Exercise with a check.** Put the protons at $-R/2$ and $+R/2$. The derivative becomes $`(g_{2z}-g_{1z})/2=g_{2z}`$ by translation invariance. Differentiating just the second coordinate with its half step loses a factor of two.

**Source tour.** Read [Pulay's 1969 force paper](https://doi.org/10.1080/00268976900100941) and locate `hcore_generator`, `get_ovlp` and the energy-weighted density in [PySCF's gradient implementation](https://pyscf.org/_modules/pyscf/grad/rhf.html). The many-electron formula includes derivatives of two-electron integrals, absent here. For a general Lagrangian treatment see [Helgaker et al.](https://doi.org/10.1021/cr2002239).

[05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md)
