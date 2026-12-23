# 01 · What does a molecular property measure?

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/01-measuring-properties.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/01-measuring-properties.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/01-measuring-properties.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · Start here

**Can two groups report opposite values for the same dipole and both be right?** Put carbon monoxide on a named axis, rotate it and measure its projection on a detector. Then use water to see why a converged calculation can miss an experimental value.

You will construct a vector from the charge distribution, convert units from first principles and distinguish a change of coordinates from a change in chemistry.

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
from scipy import constants as const
from pyscf.data import nist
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

co_atoms = [("C",(0.,0.,0.)), ("O",(0.,0.,1.1282))]
co = closed(co_atoms)
w = closed(water())
for mf in (co,w):
    m = mf.mol
    print(m.atom, "charge",m.charge,"2S input",m.spin,"electrons",m.nelectron)
    print("basis",m.basis,"energy / Eh",mf.e_tot)
```

```text
[('C', (0.0, 0.0, 0.0)), ('O', (0.0, 0.0, 1.1282))] charge 0 2S input 0 electrons 14
basis cc-pvdz energy / Eh -112.74929280424945
[('O', (0.0, 0.0, 0.0)), ('H', (np.float64(0.7568480599876068), 0.0, np.float64(0.5860143804489749))), ('H', (np.float64(-0.7568480599876068), 0.0, np.float64(0.5860143804489749)))] charge 0 2S input 0 electrons 10
basis cc-pvdz energy / Eh -76.02679901302541
```

## 1 · Define the measurement before choosing a method

Here the nuclei are clamped. CO lies along $+z$ from C to O. For water the oxygen sits at the origin and the hydrogens have equal positive z coordinates in the xz plane. We use the closed-shell ground-state model RHF/cc-pVDZ. The input lengths are in ångström. PySCF stores nuclear coordinates in bohr.

A complete record identifies the electronic state, charge, nuclear positions, observable, reference frame, units and electronic model. For an isotope-dependent measurement add the masses. For a solution measurement specify temperature, solvent and averaging. Within this clamped-nuclei electronic calculation replacing H by D without moving the nuclei leaves the Hamiltonian unchanged. The vibrational average can change.

An experimental instrument need not return a Cartesian vector. A freely rotating, isotropic ensemble has zero mean laboratory vector even when every molecule has a permanent body-fixed dipole. Rotational spectroscopy can infer a magnitude from field-dependent levels.

## 2 · Derive the sign and the unit

For point charges the moment about a point $O$ is $`\sum_j q_j(\mathbf r_j-\mathbf O)`$. Replace the electrons by their **positive number density** $n$, with $`\int n\,d^3r=N`$. Using the electron charge $-1$ in atomic units gives

```math
\boldsymbol\mu(O)=\sum_A Z_A(\mathbf R_A-\mathbf O)
-\int (\mathbf r-\mathbf O)n(\mathbf r)\,d^3r.
```

The physics convention points from negative to positive charge. A chemistry polarity arrow often points towards the negative end and marks its tail with a cross. State which symbol you draw. Under a weak uniform field the linear energy change is $`-\mathbf F\cdot\boldsymbol\mu`$. This gives the vector a measurable sign relative to the field once an orientation has been chosen.

One atomic unit equals the elementary charge times the Bohr radius. From the conventional electrostatic definition of the debye, the SI value in C m is $10^{-21}/c$ when $c$ is the numerical speed of light in m/s.

```python
a0 = const.physical_constants["Bohr radius"][0]
debye_SI = 1e-21/const.c
au_to_D = const.e*a0/debye_SI
print("bohr / Å",a0*1e10,"one e bohr / D",au_to_D)
print("PySCF constant",nist.AU2DEBYE)
check(au_to_D,nist.AU2DEBYE,2e-6)
check(np.linalg.norm(co.mol.atom_coords()[1])*nist.BOHR,1.1282)
```

```text
bohr / Å 0.529177210544 one e bohr / D 2.5417464714697275
PySCF constant 2.5417464157449032
```

## 3 · A first contraction

For real atomic orbitals, write $`n(\mathbf r)=\sum_{ij}D_{ij}\chi_i(\mathbf r)\chi_j(\mathbf r)`$. Interchange the finite sum and integral. With $`r^k_{ji}=\int\chi_j r_k\chi_i\,d^3r`$ the electronic term is $`-\sum_{ij}D_{ij}r^k_{ji}`$. One AO matrix is returned for each direction. The object `make_rdm1()` contains both spins here. Chapter 02 opens that step.

In `ij,kji->k`, indices i and j disappear after summation. Index k remains because the answer has three components. There is no extra overlap matrix. The operator integrals already include the basis functions.

```python
def measure(mf):
    m = mf.mol
    D = mf.make_rdm1()
    r = m.intor("int1e_r",comp=3)
    nuclear = m.atom_charges() @ m.atom_coords()
    electronic = -np.einsum("ij,kji->k",D,r)
    total = nuclear+electronic
    print("shapes",D.shape,r.shape,"nuclear",nuclear,"electronic",electronic)
    print("vector / D",total*au_to_D,"magnitude / D",np.linalg.norm(total)*au_to_D)
    check(total,mf.dip_moment(unit="AU",verbose=0))
    check(total*au_to_D/au_to_D,total)
    return total

mu_co, mu_w = measure(co), measure(w)
check(mu_w[:2],0,2e-7)
check(mu_co[:2],0,2e-7)
```

```text
shapes (28, 28) (3, 28, 28) nuclear [ 0.         0.        17.0559121] electronic [ -0.          0.        -17.1478176]
vector / D [-0.         0.        -0.2336005] magnitude / D 0.23360046303063803
shapes (24, 24) (3, 24, 24) nuclear [0.        0.        2.2148134] electronic [ 0.        -0.        -1.4057229]
vector / D [ 0.        -0.         2.0565029] magnitude / D 2.056502947255855
```

## 4 · Separate three different signs

The hydrogen contributions along x cancel by reflection. Reflection through the xz plane forces the y component to zero. The same argument leaves z unconstrained. For CO even the sign of the small residual is sensitive to the electronic model. Read the separate nuclear and electronic terms above. An error of a small fraction of a percent in a large contribution can matter.

A proper active rotation about y transforms $`\mathbf r`$ into $`R\mathbf r`$. Because all charges rotate together, the dipole transforms by exactly the same linear map.

```math
R_y(\theta)=\begin{pmatrix}
\cos\theta & 0 & \sin\theta\\[0pt]
0 & 1 & 0\\[0pt]
-\sin\theta & 0 & \cos\theta
\end{pmatrix},
\qquad \mu'_z=\mu_z\cos\theta-\mu_x\sin\theta.
```

In memory the Cartesian triples are rows. An active rotation therefore uses `xyz @ R.T`. A passive rotation of the measuring axes uses the inverse. At 180° both operations have the same effect. Also test 37° so a mistaken transpose cannot hide.

```python
def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

for theta in [37,90,180]:
    R = rotate_y(theta)
    moved = [(a, R@np.asarray(x)) for a,x in co_atoms]
    again = closed(moved)
    u = again.dip_moment(unit="AU",verbose=0)
    check(u,R@mu_co,3e-7)
    check(again.e_tot,co.e_tot,1e-9)
    print(theta,"degrees   lab z / D",u[2]*au_to_D,"body projection / D",u@R[:,2]*au_to_D)
```

```text
37 degrees   lab z / D -0.18656162499356665 body projection / D -0.233600463098009
90 degrees   lab z / D -2.8646190492263008e-15 body projection / D -0.2336004630980748
```

```text
180 degrees   lab z / D 0.23360046309811996 body projection / D -0.23360046309811996
```

## 5 · Rotate the detector experiment

The arrow in the left panel has fixed display length so the orientation remains readable. The right panel uses the actual computed magnitude. The colored point is the laboratory projection. Predict its value at 90° before moving the slider.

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

def frame_view(degrees=37, species="CO"):
    atoms,vec = (co_atoms,mu_co) if species=="CO" else (water(),mu_w)
    R = rotate_y(degrees)
    points = np.array([x for a,x in atoms]) @ R.T
    points -= points.mean(0)
    v = R@vec*au_to_D
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for p in points[1:]:
        ax.plot([points[0,0],p[0]],[points[0,2],p[2]],lw=5,color="#bccdd3")
    for (a,_),p in zip(atoms,points):
        ax.scatter(*p[[0,2]],s=580,c=ink if a!="O" else coral,zorder=3)
        ax.text(*p[[0,2]],a,ha="center",va="center",color="white",zorder=4)
    tip = 1.18*v[[0,2]]/np.linalg.norm(v)
    ax.annotate("",xy=tip,xytext=.76*tip,arrowprops=dict(arrowstyle="-|>",color=teal,lw=3))
    ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),aspect="equal",xlabel="x / Å",ylabel="z / Å",
           title=species+"  ·  dipole direction")
    t = np.arange(361)
    bx.plot(t,vec[2]*au_to_D*np.cos(np.deg2rad(t)),lw=2.5,color=teal)
    bx.axhline(0,color=ink,lw=.7)
    bx.scatter(degrees,v[2],s=65,color=coral,zorder=4)
    bx.set(xticks=[0,90,180,270,360],xlabel="Rotation / degrees",ylabel="Signed dipole / D",
           title=f"Lab projection   {v[2]:+.3f} D")
    show(fig)
frame_view()
```

![Rotating the molecule changes its projection on the detector](figures/01-measuring-properties-1.png)

Use the second menu to compare the slope near 90° for the two molecules.

```python
_ = widgets.interact(frame_view, degrees=widgets.IntSlider(min=0,max=360,value=37,continuous_update=False),
                     species=["CO","H₂O"])
```

## 6 · Experimental comparison and a reporting exercise

The [NIST CCCBDB dipole table](https://cccbdb.nist.gov/diplistx.asp) lists magnitudes of 0.112 D for ground-state CO and 1.857 D for water with an equilibrium label. The CO row gives a magnitude. It cannot independently settle the sign of our chosen projection. These are reference points with specific measurement conventions. Our rounded geometries, approximate wavefunction and finite basis introduce differences.

```python
for label,vec,reference in [("CO",mu_co,.112),("H2O",mu_w,1.857)]:
    computed = np.linalg.norm(vec)*au_to_D
    print(label,"computed, tabulated, difference / D",np.round([computed,reference,computed-reference],5))
```

```text
CO computed, tabulated, difference / D [0.2336 0.112  0.1216]
H2O computed, tabulated, difference / D [2.0565 1.857  0.1995]
```

**Diagnostic.** If the calculated vector doubles on changing basis, first inspect the occupation factor and nuclear term. If only a component changes sign, print the axis vectors before changing method. For an ion also record the origin. Chapter 04 derives why.

**Try it.** Move every water atom by 1 Å along z. The nuclear term increases by ten elementary charges times this displacement. Predict the equal and opposite electronic change before computing it. A nonzero residual diagnoses either lost charge or inconsistent frames.

**Read the implementation.** In [PySCF’s Hartree–Fock source](https://pyscf.org/_modules/pyscf/scf/hf.html#dip_moment), trace the origin, density and conversion branches. For the broader distinction between expectation values and energy derivatives see [Helgaker and co-workers, Chemical Reviews](https://doi.org/10.1021/cr2002239).

[All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md)
