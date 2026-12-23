# 12 · Induction and the limits of a point model

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/12-induction.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/12-induction.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/12-induction.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [09 · Electrostatic potential and electric field](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/09-potential-and-field.md) · [11 · Static polarizability from finite fields](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md)

**When does a pair of polarizable molecules acquire an unbounded response?** Build a one-site model of Ne near HF and a two-site model of a water dimer. Obtain the permanent moments and response tensors from electronic calculations. Derive the energy, compare iteration with a direct solve and locate the instability. Finally compare the model with a supermolecular calculation at the same geometry.

## 1 · Generate the inputs from isolated molecules

Place one polarizable site at O in each water, at F in hydrogen fluoride and at the Ne nucleus. Use RHF/aug-cc-pVDZ throughout. These neutral monomers have origin-independent permanent dipoles. The fields at short range do depend on the chosen locations of the point representations.

For a field $F$ compute $`\mu(F)`$ with fully reconverged orbitals. Estimate each column of $`\alpha`$ by displacing a single field component by $h=0.001$ au in each direction. Here a single central step suffices for the model. Chapter 11 explains the error analysis and extrapolation. We also check the energy curvature.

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


atoms = {"water":water(),"HF":[("F",(0.,0.,0.)),("H",(0.,0.,.9168))],
         "Ne":[("Ne",(0.,0.,0.))]}
basis = "aug-cc-pvdz"
isolated = {label:closed(x,basis) for label,x in atoms.items()}
properties = {}
for name,mf in isolated.items():
    f = field_calculator(mf)
    mu = f(np.zeros(3))[1]
    raw,second = static_tensor(f,.001)
    check(raw,raw.T,5e-5)
    check(np.diag(raw),second,.003)
    alpha = (raw+raw.T)/2
    properties[name] = mu,alpha
    print(name,"μ / au",mu,"principal α / au",np.linalg.eigvalsh(alpha))
mu_ne,a_ne = properties["Ne"]
check(mu_ne,0,1e-7)
check(a_ne,np.eye(3)*np.trace(a_ne)/3,1e-4)
```

```text
water μ / au [-0.        -0.         0.7863968] principal α / au [7.322528  8.0485714 9.0321492]
HF μ / au [0.        0.        0.7596096] principal α / au [3.7890046 3.7890046 5.5854017]
Ne μ / au [-0.  0.  0.] principal α / au [1.8319196 1.8319196 1.8319196]
```

## 2 · Pay the work of polarization

For an induced dipole p in a fixed external field $f$, the isolated molecule resists deformation. In linear response $`p=\alpha f`$. Building the dipole from zero to p along the path $p(t)=tp$ requires an internal restoring field $`\alpha^{-1}tp`$. Integrating that work gives the first term of

```math
U(p)=\int_0^1 p^{\mathsf T}\alpha^{-1}tp\,dt-p^{\mathsf T}f
=\frac12 p^{\mathsf T}\alpha^{-1}p-p^{\mathsf T}f .
```

Stationarity recovers $`p=\alpha f`$. Substitution gives $`U_{\min}=-p^{\mathsf T}f/2`$. Using only the final dipole–field interaction would overestimate the stabilization by a factor of two.

Differentiate the permanent dipole potential $`V(R)=\mu\cdot R/|R|^3`$. With $r=|R|$ and $u=R/r$,

```math
f=-\nabla_R V=T(R)\mu,\qquad
T(R)=\frac{3uu^{\mathsf T}-I}{r^3}.
```

The axial eigenvalue is $2/r^3$ and both transverse values are $-1/r^3$. The tensor is even under reversal of R. For an isotropic Ne atom on the HF axis this gives $`U=-2\alpha_{\rm Ne}\mu_{\rm HF}^2/r^6`$.

```python
def dipole_coupling(vector):
    """Map a source dipole to the electric field at displacement vector in bohr."""
    d = np.asarray(vector,dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-10:
        raise ValueError("Supply one nonzero finite displacement")
    r = np.linalg.norm(d)
    u = d/r
    return (3*np.outer(u,u)-np.eye(3))/r**3

z = np.array([0.,0.,1.])
mu_hf,a_hf = properties["HF"]
def one_site(alpha,field):
    p = alpha@field
    cost = .5*p@np.linalg.solve(alpha,p)
    interaction = -p@field
    check(cost+interaction,.5*interaction,1e-13)
    return p,cost+interaction

single = []
for distance in [6.,9.,12.]:
    T = dipole_coupling(distance*z)
    check(T,dipole_coupling(-distance*z))
    check(np.trace(T),0)
    p,U = one_site(a_ne,T@mu_hf)
    check(U,-2*a_ne[2,2]*mu_hf[2]**2/distance**6,1e-12)
    single.append(U)
    print("F–Ne / bohr",distance,"p_z / au",p[2],"U / microhartree",1e6*U)
check(single[0]/single[-1],64.)
```

```text
F–Ne / bohr 6.0 p_z / au 0.012884664581729146 U / microhartree -45.31164460370557
F–Ne / bohr 9.0 p_z / au 0.0038176783945864136 U / microhartree -3.9779770296806
F–Ne / bohr 12.0 p_z / au 0.0016105830727161433 U / microhartree -0.7079944469328995
```

## 3 · Separate an inaccurate field from an inaccurate response law

Keep the Ne tensor fixed. Replace the dipole field by the exact frozen RHF field of the isolated HF molecule from Chapter 09. This changes the source representation alone. The difference includes neglected higher multipoles and the finite spatial extent of the source density. The responding atom is still a point, and HF is still unpolarized here.

```python
def potential_field(mol, D, point):
    """Frozen all-electron electrostatic potential and field at one point in bohr."""
    P = np.asarray(point, dtype=float)
    if P.shape != (3,) or not np.isfinite(P).all():
        raise ValueError("Supply one finite probe position")
    delta = P - mol.atom_coords()
    distance = np.linalg.norm(delta, axis=1)
    if np.min(distance) < 1e-10:
        raise ValueError("Point-nucleus singularity at probe")
    Z = mol.atom_charges()
    with mol.with_rinv_origin(P):
        v = mol.intor("int1e_rinv")
        bra = mol.intor("int1e_iprinv", comp=3)
    V = Z @ (1/distance) - expectation(D, v)
    field = (Z/distance**3) @ delta + expectation(D, bra + bra.transpose(0,2,1))
    return V, field

source = isolated["HF"]
for distance in [6.,9.,12.,24.]:
    _,field = potential_field(source.mol,source.make_rdm1(),distance*z)
    point = dipole_coupling(distance*z)@mu_hf
    print(distance,"Ez from density, dipole; induction ratio",
          field[2],point[2],one_site(a_ne,field)[1]/one_site(a_ne,point)[1])
```

```text
6.0 Ez from density, dipole; induction ratio 0.013958781453173419 0.007033422456019365 3.9387789484969247
9.0 Ez from density, dipole; induction ratio 0.0032156318842264386 0.002083977024005738 2.380930943771979
12.0 Ez from density, dipole; induction ratio 0.0012098292851739495 0.0008791778070024206 1.8936283734882893
24.0 Ez from density, dipole; induction ratio 0.0001284589752412156 0.00010989722587530257 1.3663295056460811
```

## 4 · Let the induced dipoles interact

Stack both dipoles in a six-vector p. The permanent fields are $`f_A=T\mu_B`$ and $`f_B=T\mu_A`$. A site never sees its own field. Represent the isolated responses and off-diagonal couplings as

```math
A=\begin{pmatrix}\alpha_A&0\\0&\alpha_B\end{pmatrix},
\qquad B=\begin{pmatrix}0&T\\T^{\mathsf T}&0\end{pmatrix},
\qquad K=A^{-1}-B .
```

The mutual interaction appears once because $`p^{\mathsf T}Bp/2=p_A^{\mathsf T}Tp_B`$. The variational energy and its derivative are

```math
U(p)=\tfrac12 p^{\mathsf T}Kp-p^{\mathsf T}f,\qquad
\nabla_p U=Kp-f,\qquad Kp_*=f .
```

If K is positive definite this stationary point is a minimum. Its energy is $`-p_*^{\mathsf T}f/2`$ with the **permanent** field on the right. Including the mutual field again in that formula would double count part of the interaction. The energy between the two permanent dipoles is a separate term $`-\mu_A^{\mathsf T}T\mu_B`$.

```python
def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

def polarization_system(alpha_a, alpha_b, vector):
    """Two-site stiffness, response blocks, coupling and Jacobi spectral radius."""
    A = np.zeros((6,6))
    for i, block in enumerate([alpha_a, alpha_b]):
        a = np.asarray(block)
        if (a.shape != (3,3) or not np.isfinite(a).all()
                or not np.allclose(a,a.T,atol=1e-10,rtol=0) or np.linalg.eigvalsh(a)[0] <= 0):
            raise ValueError("Positive definite symmetric response required")
        A[3*i:3*i+3,3*i:3*i+3] = a
    T = dipole_coupling(vector)
    B = np.zeros_like(A)
    B[:3,3:] = B[3:,:3] = T
    L = np.linalg.cholesky(A)
    radius = np.max(np.abs(np.linalg.eigvalsh(L.T@B@L)))
    return np.linalg.solve(A,np.eye(6))-B, A, B, radius

def mutual_response(system, external, tol=1e-11, limit=500):
    """Jacobi iteration with a stability guard and an absolute field residual."""
    K,A,B,radius = system
    field = np.asarray(external)
    if field.shape != (6,) or not np.isfinite(field).all() or tol <= 0:
        raise ValueError("Use two finite Cartesian fields and a positive tolerance")
    if radius >= 1:
        raise ValueError("Unstable point model")
    p = np.zeros(6)
    residuals = []
    for _ in range(limit):
        p = A@(field+B@p)
        residuals.append(np.linalg.norm(K@p-field))
        if residuals[-1] < tol:
            return p, np.array(residuals)
    raise RuntimeError("No convergence within the iteration budget")

def rotate_property(pair,U):
    mu,a = pair
    return U@mu,U@a@U.T

# Donor OH points along +z. The acceptor H atoms point away from the donor.
donor = rotate_y(-104.5/2)
acceptor = rotate_y(25.)
w = properties["water"]
pairs = {"H₂O · H₂O":(rotate_property(w,donor),rotate_property(w,acceptor)),
         "HF · Ne":(properties["HF"],properties["Ne"])}

def problem(label,d):
    (ma,aa),(mb,ab) = pairs[label]
    T = dipole_coupling(d*z)
    system = polarization_system(aa,ab,d*z)
    external = np.r_[T@mb,T@ma]
    return system,external,-ma@T@mb
```

## 5 · Why a converged linear solve is insufficient

Jacobi iteration applies $p^{(k+1)}=A(f+Bp^{(k)})$. Its error propagates with $AB$. Let $`A=LL^{\mathsf T}`$ be the Cholesky decomposition. The similarity and congruence transformations

```math
L^{-1}(AB)L=L^{\mathsf T}BL,\qquad
L^{\mathsf T}KL=I-L^{\mathsf T}BL
```

give a symmetric matrix C equal to $`L^{\mathsf T}BL`$. For these two sites C has zero diagonal blocks. Reversing the second block of any eigenvector changes the eigenvalue sign, so eigenvalues come in opposite pairs. Thus $`\rho=\max_i|\lambda_i(C)|`$ is also the largest positive eigenvalue. For **this pair** the iteration converges from arbitrary starts and the energy has a unique stable minimum precisely when $`\rho \lt 1`$. In larger systems these tests may differ.

At fixed orientation $`\rho`$ scales as $r^{-3}$. Therefore the critical distance is $`r_c=r\,\rho(r)^{1/3}`$. A formal solve below that distance may have a tiny residual and a negative curvature direction. It is unsafe to interpret that solution as a minimum.

```python
def audit(label,d):
    system,f,permanent = problem(label,d)
    K,A,B,rho = system
    direct = np.linalg.solve(K,f)
    p,history = mutual_response(system,f)
    check(p,direct,1e-9)
    check(K@p,f,1e-10)
    U = .5*p@K@p-p@f
    check(U,-.5*p@f,1e-11)
    first = -.5*f@A@f
    print(label,"separation / bohr",d,"ρ",rho,"iterations",len(history))
    print("permanent, uncoupled induction, mutual induction / Eh",permanent,first,U)
    print("induced vectors\n",p.reshape(2,3))
    return U

for label in pairs:
    audit(label,6.)
    sys6,f,_ = problem(label,6.)
    K,A,B,rho = sys6
    # Disable mutual feedback while retaining both permanent fields.
    uncoupled = (np.linalg.inv(A),A,0*B,0.)
    p0,_ = mutual_response(uncoupled,f)
    check(p0,A@f)
    if label=="HF · Ne":
        check(-.5*p0@f,single[0],1e-12)
    critical = 6*rho**(1/3)
    bad,fb,_ = problem(label,.95*critical)
    formal = np.linalg.solve(bad[0],fb)
    print("critical bohr, formal residual, least stiffness",
          critical,np.linalg.norm(bad[0]@formal-fb),np.linalg.eigvalsh(bad[0])[0])
    assert np.linalg.eigvalsh(bad[0])[0]<0
    try:
        mutual_response(bad,fb)
    except ValueError as reason:
        print("Refused as expected",reason)
    else:
        raise AssertionError("Unstable solution accepted")
```

```text
H₂O · H₂O separation / bohr 6.0 ρ 0.07835968145241072 iterations 9
permanent, uncoupled induction, mutual induction / Eh -0.0041338927218548096 -0.00030735496851409626 -0.00032877839452347785
induced vectors
 [[-0.0105691 -0.         0.0596035]
 [ 0.024041  -0.         0.0400982]]
critical bohr, formal residual, least stiffness 2.567529670310382 6.088854689467823e-17 -0.019562783723038685
Refused as expected Unstable point model
HF · Ne separation / bohr 6.0 ρ 0.02961806341481037 iterations 6
permanent, uncoupled induction, mutual induction / Eh -2.094469262134693e-18 -4.5311644603705564e-05 -4.535142822259294e-05
induced vectors
 [[ 0.         0.         0.0006669]
 [-0.        -0.         0.012896 ]]
critical bohr, formal residual, least stiffness 1.8563939167422534 1.263144947271081e-16 -0.04570396434063913
Refused as expected Unstable point model
```

## 6 · Compare with a calculation on the water dimer

Take a fixed O–O separation of 3.00 Å. Rotate the actual nuclear coordinates with the same matrices as the monomer tensors. Calculate a counterpoise-corrected RHF interaction energy using ghost basis functions. The superscript denotes the basis used and the subscript denotes the real nuclei and electrons.

```math
\Delta E_{\rm CP}=E_{AB}^{AB}-E_A^{AB}-E_B^{AB}.
```

The monomers remain in their dimer geometries. The ghost on the absent partner provides basis functions without nuclear charge or electrons. Compare this number with the induction alone and with the sum of permanent dipole coupling and mutual induction. RHF includes electrostatics of extended densities, exchange and self-consistent orbital relaxation. The difference from the two-site model cannot be assigned to a single physical component. RHF omits correlated dispersion.

```python
from pyscf.data.nist import BOHR
def place(U,shift):
    return [(a,U@np.asarray(x)+shift*z) for a,x in atoms["water"]]
def ghosts(fragment):
    return [("ghost-"+a,x) for a,x in fragment]
left,right = place(donor,0.),place(acceptor,3.)
check(left[1][1],[0.,0.,.9572])
ab = closed(left+right,basis)
a_ghost = closed(left+ghosts(right),basis)
b_ghost = closed(ghosts(left)+right,basis)
assert ab.mol.nao == a_ghost.mol.nao == b_ghost.mol.nao
assert a_ghost.mol.nelectron == b_ghost.mol.nelectron == 10
raw = ab.e_tot-2*isolated["water"].e_tot
cp = ab.e_tot-a_ghost.e_tot-b_ghost.e_tot
d = 3./BOHR
induction = audit("H₂O · H₂O",d)
permanent = problem("H₂O · H₂O",d)[2]
print("mEh   uncorrected RHF, CP RHF, point estimate, induction alone")
print(1000*np.array([raw,cp,permanent+induction,induction]))
assert cp >= raw-1e-8
```

```text
H₂O · H₂O separation / bohr 5.6691783736951855 ρ 0.09289365430556139 iterations 9
permanent, uncoupled induction, mutual induction / Eh -0.004900637602431736 -0.0004319435665106998 -0.0004682255803429247
induced vectors
 [[-0.0126935 -0.         0.0714554]
 [ 0.0285544 -0.         0.048601 ]]
mEh   uncorrected RHF, CP RHF, point estimate, induction alone
[-5.1266963 -4.7304574 -5.3688632 -0.4682256]
```

The variational principle explains the last check. Adding ghost basis functions can only lower the monomer variational minimum for the same state. Subtracting those lower energies makes the corrected interaction less attractive or leaves it unchanged.

## 7 · Move toward the instability

Only the point model is swept here. The electronic dimer calculation above is a single geometry. The shaded interval marks the mathematical instability. Very short distances outside that interval can also be physically unreasonable because a point model ignores density overlap. The energy plot starts well above the singularity. The stability plot includes the unstable region so you can see why the solver refuses it.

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

def induction_view(pair="H₂O · H₂O",distance=6.):
    def values(r):
        (K,A,B,rho),f,_ = problem(pair,r)
        if rho>=1:
            return np.nan,np.nan,rho
        return -.5*f@A@f,-.5*f@np.linalg.solve(K,f),rho
    rr = np.linspace(4.,12.,130)
    first,mutual,_ = np.array([values(r) for r in rr]).T
    e0,e,rho = values(distance)
    rc = distance*rho**(1/3)
    fig,(a,b) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    a.plot(rr,1e6*first,ls="--",color=ink,label="No feedback")
    a.plot(rr,1e6*mutual,color=teal,lw=2,label="Mutual")
    if distance>=4:
        a.scatter(distance,1e6*e,color=coral,zorder=3)
    a.set(title=pair+"   ·   induction",xlabel="Site separation / bohr",ylabel="Energy / microhartree")
    a.legend(frameon=False)
    x = np.linspace(1.2,12.,201)
    b.axvspan(1.2,rc,color=coral,alpha=.15)
    b.plot(x,(rc/x)**3,color=ink,lw=2)
    b.axhline(1,color=coral,ls="--")
    b.scatter(distance,rho,color=coral,zorder=3)
    b.set(yscale="log",xlabel="Site separation / bohr",ylabel="Spectral radius",
          title=f"Critical distance {rc:.2f} bohr   ·   ρ = {rho:.3f}")
    note = "Unstable · no minimum" if rho>=1 else f"Mutual energy {1e6*e:.2f} microhartree"
    b.text(.97,.89,note,transform=b.transAxes,ha="right",color=ink,fontsize=9)
    show(fig)
induction_view()
```

![Mutual induction energy and stability boundary for a water dimer](figures/12-induction-1.png)

Change from the water pair to HF and Ne. Locate the stability boundary for each model. At large separation the mutual energy approaches the uncoupled result. At 1.2 bohr the demonstration is purely mathematical.

```python
_ = widgets.interact(induction_view,pair=list(pairs),
                     distance=widgets.FloatSlider(value=6.,min=1.2,max=12.,step=.1,continuous_update=False))
```

**Exercise with a check.** Replace the response blocks by two equal isotropic tensors with scalar value a. The largest coupling eigenvalue has magnitude $2a/r^3$, so the instability lies at $(2a)^{1/3}$. Verify this analytically and numerically. Linear mixing can slow a growing positive mode but cannot turn a negative stiffness into a stable energy minimum. Short-range damping changes the physical model and needs its own parametrization.

**Read further.** [Thole, 1981](https://doi.org/10.1016/0301-0104%2881%2985176-2) develops a modified dipole interaction. Compare the mutual polarization equations in the [Tinker theory manual](https://tinkerdoc.readthedocs.io/en/latest/text/forcefield/polarize.html), checking the sign convention for the interaction tensor. See [Boys and Bernardi](https://doi.org/10.1080/00268977000101561) for counterpoise and [PySCF's molecular inputs](https://pyscf.org/user/gto.html) for basis and atom specifications.

[11 · Static polarizability from finite fields](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [13 · Stable numerical differentiation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
