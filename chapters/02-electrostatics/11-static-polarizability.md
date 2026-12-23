# 11 · Static polarizability from finite fields

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/11-static-polarizability.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/11-static-polarizability.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md)

**Can a field along x induce a dipole along z?** Recover all nine entries of the static polarizability tensor from Cartesian fields. Verify them with energy derivatives, rotate N₂ away from its symmetry axes, then compare water and nitrogen in two bases. The interactive surface represents the set of induced dipoles for fields of unit direction.

## 1 · What is held fixed?

Clamp the nuclei, hold the AO basis fixed and reoptimize the electronic state for every applied field. Work in atomic units. The Taylor expansion on a smooth ground-state branch is

```math
E(F)=E_0-\sum_i\mu_i^0F_i-\frac12\sum_{ij}\alpha_{ij}F_iF_j
-\frac16\sum_{ijk}\beta_{ijk}F_iF_jF_k+\cdots .
```

Differentiating once gives the dipole, twice gives the response. Mixed partials commute, so the exact static tensor for this energy is symmetric.

```math
\mu_i(F)=-\frac{\partial E}{\partial F_i},\qquad
\alpha_{ij}=\left.\frac{\partial\mu_i}{\partial F_j}\right|_0
=-\left.\frac{\partial^2 E}{\partial F_i\partial F_j}\right|_0 .
```

Row i identifies the measured dipole component. Column j identifies the applied field. An off-diagonal element describes transverse response. Symmetry can force it to vanish in a molecular frame. For the clamped ground-state minimum the energy is concave in weak fields and the response should be positive semidefinite.

## 2 · Put a field inside the SCF loop

For a uniform field the perturbation of an electron is $`+F\cdot r`$. The nuclear energy has the opposite sign. With real AOs and a spin-summed density,

```math
h_{pq}(F)=h_{pq}(0)+\sum_i F_i r^i_{pq},\qquad
\mu_i(F)=\mu_i^{\rm nuc}-\sum_{pq}D_{pq}(F)r^i_{qp}.
```

A fixed density would make this dipole independent of the field. Solve a fresh RHF problem starting from the same zero-field density for both signs. PySCF's total includes nuclear repulsion. Our explicit nuclear field correction prevents the linear slope from containing only the electronic moment.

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

def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)

def field_calculator(mf):
    mol = mf.mol
    r = mol.intor("int1e_r",comp=3)
    nuclear = mol.atom_charges()@mol.atom_coords()
    core = mf.get_hcore()
    D0 = mf.make_rdm1()
    cache = {}
    def evaluate(F):
        key = tuple(F)
        if key not in cache:
            shifted = core+np.einsum("i,ipq->pq",F,r)
            trial = scf.RHF(mol)
            trial.get_hcore = lambda *args: shifted
            trial.conv_tol,trial.conv_tol_grad = 1e-13,1e-9
            trial.kernel(dm0=D0)
            if not trial.converged:
                raise RuntimeError(f"Field calculation failed at {key}")
            D = trial.make_rdm1()
            check(expectation(D,mol.intor("int1e_ovlp")),mol.nelectron)
            cache[key] = (trial.e_tot-F@nuclear,nuclear-expectation(D,r))
        return cache[key]
    return evaluate


n2 = [("N",(0,0,-.54885)),("N",(0,0,.54885))]
geometries = {"H₂O":water(),"N₂":n2}
bases = ["cc-pvdz","aug-cc-pvdz"]
runs = {}
for key,atoms in geometries.items():
    for basis in bases:
        mf = closed(atoms,basis)
        f = runs[key,basis] = field_calculator(mf)
        E0,mu0 = f(np.zeros(3))
        check(E0,mf.e_tot,1e-9)
        check(mu0,mf.dip_moment(unit="AU",verbose=0),1e-7)
        print(key,basis,"AOs",mf.mol.nao,"μ(0)",mu0)
```

```text
H₂O cc-pvdz AOs 24 μ(0) [ 0.        -0.         0.8090905]
H₂O aug-cc-pvdz AOs 41 μ(0) [-0.        -0.         0.7863968]
N₂ cc-pvdz AOs 28 μ(0) [-0.  0.  0.]
```

```text
N₂ aug-cc-pvdz AOs 46 μ(0) [-0.  0.  0.]
```

## 3 · Six perturbed states give nine derivatives

Subtract the dipole series at opposite fields. The constant and quadratic terms cancel. For an axis vector $`e_j`$ and field step h,

```math
\alpha_{ij}^{(\mu)}(h)=\frac{\mu_i(he_j)-\mu_i(-he_j)}{2h}
=\alpha_{ij}+\frac{h^2}{6}\frac{\partial^3\mu_i}{\partial F_j^3}(0)+O(h^4).
```

Adding opposite energies instead cancels odd powers. With the unperturbed energy this supplies a second estimate of each diagonal entry.

```math
\alpha_{jj}^{(E)}(h)=-\frac{E(he_j)-2E(0)+E(-he_j)}{h^2}.
```

The negative sign is essential. For a quadratic energy the two estimators agree exactly. Their leading truncation coefficients generally differ. Errors in the dipole scale as $1/h$ after differencing, while energy noise scales as $1/h^2$.

```python
def curvature(minus, centre, plus, h):
    """Central second derivative on a symmetric grid."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive step")
    return ((plus-centre)+(minus-centre))/h**2

def static_tensor(evaluate, step):
    """Differentiate all dipoles and diagonal energy curvatures at fixed geometry."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Use a positive finite field step")
    zero = evaluate(np.zeros(3))[0]
    columns, diagonal = [], []
    for direction in np.eye(3):
        ep, mp = evaluate(step*direction)
        em, mm = evaluate(-step*direction)
        columns.append((mp-mm)/(2*step))
        diagonal.append(-curvature(em,zero,ep,step))
    return np.column_stack(columns), np.array(diagonal)

def invariants(alpha):
    """Isotropic response and nonnegative anisotropy of a real symmetric tensor."""
    A = np.asarray(alpha)
    if A.shape != (3,3) or not np.allclose(A,A.T,rtol=0,atol=1e-10):
        raise ValueError("Check symmetry before computing invariants")
    mean = np.trace(A)/3
    return mean, np.sqrt(1.5)*np.linalg.norm(A-mean*np.eye(3))

def audit(f,h):
    A,B = static_tensor(f,h)
    print(f"h={h:.1e}  max asymmetry={abs(A-A.T).max():.2e}"
          f"  max diagonal disagreement={abs(np.diag(A)-B).max():.2e}")
    return A,B

tensors = {}
for key,f in runs.items():
    print(*key)
    coarse,_ = audit(f,.002)
    fine,curv = audit(f,.001)
    extrap = (4*fine-coarse)/3
    print("raw extrapolated tensor / au\n",extrap)
    check(extrap,extrap.T,3e-5)
    check(extrap,np.diag(np.diag(extrap)),3e-5)
    check(np.diag(extrap),curv,.003)
    check(fine,extrap,.005)
    A = tensors[key] = (extrap+extrap.T)/2
    assert np.linalg.eigvalsh(A)[0]>0
    if key[0]=="N₂":
        check(A[0,0],A[1,1],3e-5)
```

```text
H₂O cc-pvdz
```

```text
h=2.0e-03  max asymmetry=7.01e-10  max diagonal disagreement=6.78e-05
h=1.0e-03  max asymmetry=7.33e-10  max diagonal disagreement=1.68e-05
raw extrapolated tensor / au
 [[ 6.9060485 -0.        -0.       ]
 [-0.         3.0403471 -0.       ]
 [ 0.         0.         5.085389 ]]
H₂O aug-cc-pvdz
```

```text
h=2.0e-03  max asymmetry=1.07e-08  max diagonal disagreement=2.50e-04
```

```text
h=1.0e-03  max asymmetry=3.70e-09  max diagonal disagreement=6.13e-05
raw extrapolated tensor / au
 [[ 9.0320866 -0.         0.       ]
 [-0.         7.3224027  0.       ]
 [ 0.         0.         8.0484765]]
N₂ cc-pvdz
h=2.0e-03  max asymmetry=1.23e-11  max diagonal disagreement=2.57e-05
```

```text
h=1.0e-03  max asymmetry=6.19e-11  max diagonal disagreement=6.64e-06
raw extrapolated tensor / au
 [[ 5.5428116  0.         0.       ]
 [-0.         5.5428116  0.       ]
 [-0.        -0.        13.6263341]]
N₂ aug-cc-pvdz
```

```text
h=2.0e-03  max asymmetry=3.41e-11  max diagonal disagreement=2.17e-04
```

```text
h=1.0e-03  max asymmetry=3.39e-11  max diagonal disagreement=5.38e-05
raw extrapolated tensor / au
 [[ 9.5149292 -0.        -0.       ]
 [-0.         9.5149294 -0.       ]
 [-0.         0.        14.8720156]]
```

For a smooth $A(h)=A(0)+c h^2+O(h^4)$ the combination $[4A(h)-A(2h)]/3$ removes the quadratic error. We inspect the raw antisymmetric part **before** averaging. For these geometries symmetry makes that test easy. A tilted calculation below is much more diagnostic.

## 4 · Find a useful step size

Keep the electronic model fixed. Track one entry of augmented water over several decades in field strength. Compare against the extrapolated value above as an internal reference. It shares some of the same data and therefore cannot establish absolute accuracy.

```python
fw = runs["H₂O",bases[1]]
unit_z = np.eye(3)[2]
base = fw(np.zeros(3))[0]
ref = tensors["H₂O",bases[1]][2,2]
for h in (1e-2,3e-3,1e-3,3e-4,1e-4,1e-5,1e-6):
    ep,mp = fw(h*unit_z)
    em,mm = fw(-h*unit_z)
    response = (mp[2]-mm[2])/(2*h)
    second = -curvature(em,base,ep,h)
    print(f"h={h:.0e}  dipole error {response-ref:+.3e}  energy error {second-ref:+.3e}")
```

```text
h=1e-02  dipole error +9.511e-03  energy error +4.751e-03
h=3e-03  dipole error +8.537e-04  energy error +4.270e-04
h=1e-03  dipole error +9.486e-05  energy error +4.790e-05
```

```text
h=3e-04  dipole error +9.130e-06  energy error +5.606e-06
```

```text
h=1e-04  dipole error +2.046e-06  energy error +3.150e-05
h=1e-05  dipole error -1.108e-05  energy error +2.541e-03
```

```text
h=1e-06  dipole error -3.616e-04  energy error +4.780e-01
```

## 5 · Deliberately generate off-diagonal terms

For linear N₂ let the unit bond vector be $n$. Separate a field into axial and transverse projections. Its parallel piece is $`nn^{\mathsf T}F`$, leaving $`(I-nn^{\mathsf T})F`$. Hence

```math
\alpha(n)=\alpha_\perp I+(\alpha_\parallel-\alpha_\perp)nn^{\mathsf T}.
```

A bond along $`(1,2,3)/\sqrt{14}`$ generates three nonzero cross terms. Recompute the electronic problem at this orientation. For the xz element use a four-corner mixed derivative of the **energy** as a separate check. The signs select the terms odd in both x and z.

```math
\alpha_{xz}\simeq-\frac{E(+h,+h)-E(+h,-h)-E(-h,+h)+E(-h,-h)}{4h^2}.
```

The omitted y field is zero. This check can detect a mistaken extra factor of two when reading a cross term from a quadratic polynomial.

```python
n = np.array([1.,2.,3.])/np.sqrt(14)
tilt = field_calculator(closed([("N",-.54885*n),("N",.54885*n)],bases[1]))
h = .0008
tilted,_ = audit(tilt,h)
principal = tensors["N₂",bases[1]]
prediction = principal[0,0]*np.eye(3)+(principal[2,2]-principal[0,0])*np.outer(n,n)
mixed = -sum(i*j*tilt(h*np.array([i,0.,j]))[0] for i in [-1,1] for j in [-1,1])/(4*h*h)
print("tilted raw α\n",tilted,"\nαxz from four energies",mixed)
check(tilted,prediction,.003)
check(tilted[0,2],mixed,.003)
check(tilted,tilted.T,.001)
```

```text
h=8.0e-04  max asymmetry=4.75e-06  max diagonal disagreement=3.09e-05
```

```text
tilted raw α
 [[ 9.8976152  0.7653019  1.1479504]
 [ 0.7653033 11.0455749  2.2959008]
 [ 1.147955   2.2959056 12.958835 ]]
αxz from four energies 1.1479572514794256
```

## 6 · Separate size from shape

The isotropic response is the orientational average of $`u^{\mathsf T}\alpha u`$ because the spherical average of $`u_i u_j`$ is $`\delta_{ij}/3`$. An anisotropy convention useful for symmetric static tensors is

```math
\bar\alpha=\frac{\mathrm{Tr}(\alpha)}3,\qquad
\Delta\alpha=\sqrt{\frac32\sum_{ij}(\alpha_{ij}-\bar\alpha\delta_{ij})^2}.
```

In the principal frame the squared anisotropy is half the sum of the three squared pairwise eigenvalue differences. For N₂ it reduces to the absolute axial–transverse difference. The quantities below use atomic units. Multiply by the cube of the bohr radius in ångström to report polarizability **volume** in cubic ångström, equivalent to dividing the SI polarizability by $`4\pi\epsilon_0`$ before converting the volume.

```python
from pyscf.data.nist import BOHR
for key,A in tensors.items():
    average,delta = invariants(A)
    vals = np.linalg.eigvalsh(A)
    check(delta,np.sqrt(.5*np.sum((vals-np.roll(vals,1))**2)))
    print(key,"mean / au",average,"anisotropy / au",delta,"mean volume / Å³",average*BOHR**3)
check(invariants((tilted+tilted.T)/2),invariants(principal),.003)
for key in geometries:
    shift = tensors[key,bases[1]]-tensors[key,bases[0]]
    print(key,"diffuse-function change in the three diagonal entries / au",np.diag(shift))
```

```text
('H₂O', 'cc-pvdz') mean / au 5.010594876778465 anisotropy / au 3.3496749956906857 mean volume / Å³ 0.7424935561908728
('H₂O', 'aug-cc-pvdz') mean / au 8.134321957225353 anisotropy / au 1.4862185224388866 mean volume / Å³ 1.2053821523692878
('N₂', 'cc-pvdz') mean / au 8.237319086806467 anisotropy / au 8.083522484990578 mean volume / Å³ 1.220644752300197
('N₂', 'aug-cc-pvdz') mean / au 11.300624732367533 anisotropy / au 5.357086272501121 mean volume / Å³ 1.6745798155824596
H₂O diffuse-function change in the three diagonal entries / au [2.1260381 4.2820557 2.9630875]
N₂ diffuse-function change in the three diagonal entries / au [3.9721177 3.9721178 1.2456815]
```

## 7 · Draw the response ellipsoid

Map every unit direction $u$ to $`p=\alpha u`$. This plots induced dipole **per field amplitude** in the linear limit. It does not require applying a unit-strength laboratory field. For positive eigenvalues the surface satisfies $`p^{\mathsf T}\alpha^{-2}p=1`$. Its semiaxes are the eigenvalues. The length of p and its projection along u generally differ.

The right panel sweeps a meridian at fixed azimuth. Changing the basis changes the ability of the density to move into the tail. A two-basis comparison diagnoses sensitivity and cannot establish the complete-basis limit.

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

def response_view(species="H₂O",polar=50,azimuth=30):
    A = tensors[species,bases[1]]
    t,p = np.meshgrid(np.linspace(0,np.pi,32),np.linspace(0,2*np.pi,55))
    unit = np.stack([np.sin(t)*np.cos(p),np.sin(t)*np.sin(p),np.cos(t)])
    surface = np.einsum("ij,jkl->ikl",A,unit)
    lat = np.deg2rad(np.arange(181))
    phi = np.deg2rad(azimuth)
    dirs = np.c_[np.sin(lat)*np.cos(phi),np.sin(lat)*np.sin(phi),np.cos(lat)]
    u = dirs[polar]
    v = A@u
    fig = plt.figure(figsize=(10,4.6),layout="constrained")
    a = fig.add_subplot(121,projection="3d")
    b = fig.add_subplot(122)
    a.plot_surface(*surface,color=teal,alpha=.25,linewidth=0)
    a.quiver(0,0,0,*v,color=coral,linewidth=2.5,arrow_length_ratio=.13)
    limit = np.linalg.eigvalsh(A)[-1]*1.1
    a.set(xlim=(-limit,limit),ylim=(-limit,limit),zlim=(-limit,limit),
          xlabel="x",ylabel="y",zlabel="z",title=f"{species}   ·   aug-cc-pVDZ")
    a.set_box_aspect((1,1,1))
    a.view_init(elev=19,azim=-56)
    for basis,color in zip(bases,[ink,teal]):
        B = tensors[species,basis]
        b.plot(np.arange(181),np.einsum("ki,ij,kj->k",dirs,B,dirs),label=basis,color=color,lw=2)
    b.axvline(polar,color=coral,ls=":")
    b.scatter(polar,u@v,color=coral,zorder=3)
    b.set(xlabel="Polar angle from +z / degrees",ylabel="Projected response / au",
          title=f"Along field {u@v:.3f}   ·   magnitude {np.linalg.norm(v):.3f}")
    b.legend(frameon=False)
    show(fig)
response_view()
```

![Water response ellipsoid and direction-dependent polarizability in two bases](figures/11-static-polarizability-1.png)

Rotate the azimuth while holding the polar angle at 90°. N₂ has equivalent transverse directions. In water x lies in the molecular plane and y is normal to it.

```python
_ = widgets.interact(response_view,species=list(geometries),
                     polar=widgets.IntSlider(min=0,max=180,value=50,continuous_update=False),
                     azimuth=widgets.IntSlider(min=0,max=360,value=30,continuous_update=False))
```

**Exercise with a check.** Take a field halfway between x and z on the original N₂ geometry. The projected response should be the arithmetic mean of the two principal values. The vector norm should be their root mean square. They coincide only for equal values. A later coupled-perturbed HF calculation can test the zero-step limit with a different algorithm.

**Read further.** [Hait and Head-Gordon](https://doi.org/10.1039/C8CP03569E) discuss reference values for 132 species. Check conventions in [NIST's polarizability data](https://cccbdb.nist.gov/pollistx.asp) before comparing to a vibrationally averaged experiment. Follow [PySCF's RHF implementation](https://pyscf.org/_modules/pyscf/scf/hf.html) and locate induced-potential feedback in [the CPHF solver](https://pyscf.org/_modules/pyscf/scf/cphf.html).

[10 · Distributed multipoles](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/10-distributed-multipoles.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [12 · Induction and the limits of a point model](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/12-induction.md)
