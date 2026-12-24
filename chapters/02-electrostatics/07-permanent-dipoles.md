# 07 · A dipole from three independent routes

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/07-permanent-dipoles.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/07-permanent-dipoles.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md) · [06 · What survives at stationarity?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/06-stationarity.md)

**Can we recover a small dipole three ways when its two ingredients are large?** Use water and carbon monoxide to compare an AO expectation value, a numerical integral of the density and the derivative of a field-dependent energy. Follow the signed z component until the final comparison with measured magnitudes.

## 1 · Put all three calculations in the same frame

For water, O is the origin and z bisects the H–O–H angle toward the protons. For CO the axis points from C to O. Use RHF/cc-pVDZ in both cases. A negative CO result will mean that the calculated vector points toward carbon. A nuclear plus electronic cancellation makes this a sensitive test of the wavefunction.

For a number density $n$ normalized to $N$, the electric dipole at origin $O$ is

```math
\boldsymbol\mu=\sum_A Z_A(\mathbf R_A-\mathbf O)
 -\int(\mathbf r-\mathbf O)n(\mathbf r)\,d^3r .
```

Here $`\int n=N=\sum_A Z_A`$. The origin terms cancel in the total. The separate terms retain their origin dependence. We will keep the origin at zero for the field and grid routes.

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
from pyscf.data.nist import AU2DEBYE
from pyscf import dft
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

def density(C, occ):
    """AO density for one set of orbital columns, including complex phases."""
    C, occ = np.asarray(C), np.asarray(occ)
    if C.ndim != 2 or occ.shape != (C.shape[1],) or np.iscomplexobj(occ):
        raise ValueError("Use one real occupation per orbital column")
    if not (np.isfinite(C).all() and np.isfinite(occ).all() and np.all((0 <= occ) & (occ <= 2))):
        raise ValueError("Use finite coefficients and spatial occupations in [0, 2]")
    return (C * occ) @ C.conj().T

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

systems = {"H₂O":closed(water()),"CO":closed("C 0 0 0; O 0 0 1.1282")}
```

## 2 · Route A from atomic orbitals

For real basis functions $`\chi_p`$, insert $`n(\mathbf r)=\sum_{pq}D_{pq}\chi_p(\mathbf r)\chi_q(\mathbf r)`$ and exchange the finite sum and integral. One position component becomes a matrix.

```math
X^i_{qp}=\int\chi_q(\mathbf r)r_i\chi_p(\mathbf r)\,d^3r,\qquad
\mu_i=\sum_A Z_A R_{Ai}-\sum_{pq}D_{pq}X^i_{qp}.
```

The AO integral already contains the basis functions. No extra overlap is needed. Each occupied RHF column has occupation two, already in $D$. Check a literal double loop against the vectorized contraction and the library routine. The latter shares the integral engine, so this specifically checks assembly.

```python
targets = {}
for name,mf in systems.items():
    D = density(mf.mo_coeff,mf.mo_occ)
    pos = mf.mol.intor("int1e_r")
    nuc,el = dipole(mf.mol,D)
    manual = -sum(D[p,q]*pos[2,q,p] for p in range(len(D)) for q in range(len(D)))
    check(manual,el[2])
    mu = targets[name] = nuc+el
    check(mu,mf.dip_moment(unit="AU",verbose=0))
    check(mu[:2],0,1e-7)
    print(name,"nuclear, electronic, total z / au",nuc[2],el[2],mu[2])
    print("cancellation factor", (abs(nuc[2])+abs(el[2]))/abs(mu[2]))
```

```text
H₂O nuclear, electronic, total z / au 2.214813368210474 -1.405722858854239 0.809090509356235
cancellation factor 4.474822266726929
CO nuclear, electronic, total z / au 17.055912109874424 -17.14781760306689 -0.09190549319246699
cancellation factor 372.161973401442
```

The cancellation factor estimates the worst amplification of equal relative errors in the two terms for this particular origin. It can be made artificially large by moving the origin. It is a numerical diagnostic, not an intrinsic molecular property.

## 3 · Route B from real-space samples

Compute occupied orbital values $`B_{gi}=\sum_p\chi_p(\mathbf r_g)C_{pi}`$ in blocks. The atom-centered quadrature weights $`w_g`$ include the volume and molecular partition. No extra radial Jacobian belongs in this sum.

```math
n_g=\sum_i f_i |B_{gi}|^2,\qquad
N_h=\sum_g w_g n_g,\qquad
\boldsymbol\mu_h=\sum_A Z_A\mathbf R_A-\sum_g w_g n_g\mathbf r_g.
```

A tiny counting error alone cannot certify a first moment. Positive and negative errors on opposite ends may cancel in the integral of the density and add in its first moment. Test both quantities, varying only the analysis grid.

```python
def grid_moment(mf,level):
    mol = mf.mol
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    occ = mf.mo_occ>0
    count,first = 0.,np.zeros(3)
    for start in range(0,len(grid.weights),2048):
        sl = slice(start,start+2048)
        xyz = grid.coords[sl]
        B = dft.numint.eval_ao(mol,xyz)@mf.mo_coeff[:,occ]
        electrons = grid.weights[sl]*(abs(B)**2@mf.mo_occ[occ])
        count += electrons.sum()
        first += electrons@xyz
    return count,mol.atom_charges()@mol.atom_coords()-first

for name,mf in systems.items():
    for level in (0,1,2,3):
        N,mu = grid_moment(mf,level)
        print(name,level,"ΔN, Δμz / au",N-mf.mol.nelectron,mu[2]-targets[name][2])
    check(N,mf.mol.nelectron,3e-6)
    check(mu,targets[name],5e-6)
```

```text
H₂O 0 ΔN, Δμz / au 0.003684515093356211 -0.001628775794569659
H₂O 1 ΔN, Δμz / au -4.945840646009003e-05 -4.951562510568941e-05
H₂O 2 ΔN, Δμz / au -1.1173976623979343e-06 -1.4814769875304279e-06
H₂O 3 ΔN, Δμz / au 1.6895938159677826e-07 -3.4075434030000906e-07
CO 0 ΔN, Δμz / au -0.0016819910231564705 -2.6477924802037478e-05
CO 1 ΔN, Δμz / au 5.082488392815776e-06 -1.1501648497613814e-05
CO 2 ΔN, Δμz / au 2.827706140351438e-07 -4.5763196254711147e-07
```

```text
CO 3 ΔN, Δμz / au 2.2759568807373398e-07 -3.579633123251824e-07
```

## 4 · Route C from total energies

Add $+Fz$ to the one-electron Hamiltonian. Reoptimize the orbitals at each field, using the same zero-field starting density for both signs. Include $`-F\sum_A Z_A R_{Az}`$ separately. The field must enter the one-electron matrix during SCF, not only after convergence.

```math
E(F)=E_0-\mu_z F-\tfrac12\alpha_{zz} F^2-\tfrac16\beta_{zzz}F^3+\cdots .
```

Subtract opposite signs and divide by $2h$. Even powers disappear. If $m(h)=[E(-h)-E(h)]/(2h)$, then

```math
m(h)=\mu_z+\frac{\beta_{zzz}}{6}h^2+O(h^4),\qquad
\mu_z=\frac{4m(h/2)-m(h)}3+O(h^4).
```

Richardson extrapolation assumes smooth convergence on the same state. A small energy error gets divided by $h$. Check a sequence of steps instead of trusting the smallest.

```python
from functools import lru_cache
def finite_field(energy, h):
    """Dipole from total energies at four fields. The callable accepts a scalar."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive field step")
    coarse = (energy(-h)-energy(h))/(2*h)
    fine = (energy(-h/2)-energy(h/2))/h
    return coarse, fine, (4*fine-coarse)/3

def make_energy(mf):
    z = mf.mol.intor("int1e_r")[2]
    znuc = mf.mol.atom_charges()@mf.mol.atom_coords()[:,2]
    @lru_cache(None)
    def energy(F):
        model = scf.RHF(mf.mol)
        core = mf.get_hcore()+F*z
        model.get_hcore = lambda *args: core
        model.conv_tol,model.conv_tol_grad = 1e-13,1e-9
        model.kernel(dm0=mf.make_rdm1())
        assert model.converged
        return model.e_tot-F*znuc
    return energy

for name,mf in systems.items():
    energy = make_energy(mf)
    check(energy(0.),mf.e_tot,1e-10)
    for h in [.004,.002,.001,.0005]:
        estimates = np.array(finite_field(energy,h))
        print(name,h,"coarse, fine, extrapolated errors / au",
              ["%.3e"%x for x in estimates-targets[name][2]])
    check(estimates[-1],targets[name][2],2e-7)
```

```text
H₂O 0.004 coarse, fine, extrapolated errors / au ['-2.838e-05', '-7.097e-06', '-2.118e-09']
H₂O 0.002 coarse, fine, extrapolated errors / au ['-7.097e-06', '-1.776e-06', '-2.381e-09']
```

```text
H₂O 0.001 coarse, fine, extrapolated errors / au ['-1.776e-06', '-4.457e-07', '-2.266e-09']
H₂O 0.0005 coarse, fine, extrapolated errors / au ['-4.457e-07', '-1.135e-07', '-2.768e-09']
```

```text
CO 0.004 coarse, fine, extrapolated errors / au ['5.295e-05', '1.324e-05', '4.979e-09']
```

```text
CO 0.002 coarse, fine, extrapolated errors / au ['1.324e-05', '3.314e-06', '4.599e-09']
```

```text
CO 0.001 coarse, fine, extrapolated errors / au ['3.314e-06', '8.318e-07', '4.486e-09']
CO 0.0005 coarse, fine, extrapolated errors / au ['8.318e-07', '2.113e-07', '4.429e-09']
```

## 5 · Vary one physical coordinate

At constant O–H length $l$ the nuclear contribution in bohr is $`2l\cos(\theta/2)`$. Holding the density fixed as the molecule bends would violate self-consistency. Recompute RHF at each angle. The slope of the full curve includes both geometric projection and redistribution of the electrons. This is a constrained bend, not a relaxed normal coordinate.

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

from pyscf.data.nist import BOHR
def bend(theta):
    mf = closed(water(theta))
    n,e = dipole(mf.mol,mf.make_rdm1())
    check(n[2],2*.9572/BOHR*np.cos(np.deg2rad(theta/2)))
    return np.array([n[2],e[2],n[2]+e[2]])*AU2DEBYE

angles = np.sort(np.r_[np.arange(80,161,5),104.5])
curves = np.array([bend(t) for t in angles])
check(curves[angles==104.5,2][0],targets["H₂O"][2]*AU2DEBYE,1e-7)
def bend_view(angle=104.5):
    i = np.argmin(abs(angles-angle))
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for k,label,color in [(0,"Nuclei",teal),(1,"Electrons",coral),(2,"Total",ink)]:
        ax = a if k<2 else b
        ax.plot(angles,curves[:,k],color=color,label=label,lw=2)
        ax.scatter(angles[i],curves[i,k],color=color,zorder=3)
    a.axhline(0,color=ink,lw=.7)
    a.set_title("Contributions about O")
    a.legend(frameon=False,loc="center left")
    b.set_title(f"At {angles[i]:g}°   μz = {curves[i,2]:.3f} D")
    for ax in (a,b):
        ax.axvline(angles[i],color=ink,ls=":",lw=1)
        ax.set(xlabel="H–O–H angle / degrees",ylabel="Dipole along z / D")
    show(fig)
bend_view()
```

![Opposing nuclear and electronic dipoles as water bends](figures/07-permanent-dipoles-1.png)

Compare the change from 90° to 120° in the two panels. The left panel uses a larger vertical scale so the individual contributions remain visible.

```python
_ = widgets.interact(bend_view,angle=widgets.SelectionSlider(options=angles.tolist(),value=104.5,continuous_update=False))
```

## 6 · What does agreement mean?

Three routes recover the same model value. They share the electronic approximation and basis. Experimental magnitudes answer a different question. The [NIST CCCBDB table](https://cccbdb.nist.gov/diplistx.asp) gives 1.857 D for equilibrium water and 0.112 D for ground-state CO. Keep the measurement labels, compare magnitudes, and retain the separate signed coordinate result.

```python
for name,value in [("H₂O",1.857),("CO",.112)]:
    signed = targets[name][2]*AU2DEBYE
    print(name,"signed model, tabulated magnitude, magnitude error / D",signed,value,abs(signed)-value)
```

```text
H₂O signed model, tabulated magnitude, magnitude error / D 2.0565029021694285 1.857 0.19950290216942856
CO signed model, tabulated magnitude, magnitude error / D -0.23360045790922057 0.112 0.12160045790922057
```

**Exercise with diagnosis.** Omit the nuclear field energy in CO. The finite-field result will be too negative by approximately 17.056 atomic units. If only the grid route fails, repeat with the origin shifted by one bohr. Its residual translation is controlled by the missing electron count. If all routes agree but the magnitude differs from experiment, investigate basis flexibility, correlation and vibrational averaging.

**Source tour.** Trace [dip_moment](https://pyscf.org/_modules/pyscf/scf/hf.html#dip_moment), [grid construction](https://pyscf.org/_modules/pyscf/dft/gen_grid.html) and [AO evaluation](https://pyscf.org/_modules/pyscf/dft/numint.html#eval_ao). For an application to 200 reference dipoles read [Hait and Head-Gordon, JCTC](https://doi.org/10.1021/acs.jctc.7b01252).

[06 · What survives at stationarity?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/06-stationarity.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [08 · Quadrupoles and the origin of higher moments](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/08-higher-moments.md)
