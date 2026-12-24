# 08 · Quadrupoles and the origin of higher moments

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/08-higher-moments.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/08-higher-moments.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/08-higher-moments.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md) · [07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md)

**How does CO₂ produce a distant electric potential with no permanent dipole?** Derive the normalization of the quadrupole, build the octupole, move the expansion center, then compare a truncated expansion with a direct Coulomb integral at a fixed point in space. Use water as a polar control.

## 1 · Start from the potential that a probe measures

Let $x$ be a source position and $R$ the probe, both relative to the same origin. Use $r=|R|$ and $u=R/r$. In atomic units the potential is the interaction energy per unit positive test charge, in the absence of polarization by the probe. For a source closer to the origin than the probe, expand $`(1-2u\cdot x/r+x^2/r^2)^{-1/2}/r`$.

```math
\frac1{|R-x|}=\frac1r+\frac{u\cdot x}{r^2}
+\frac{3(u\cdot x)^2-x^2}{2r^3}
+\frac{5(u\cdot x)^3-3x^2(u\cdot x)}{2r^4}+\cdots .
```

Integrate against the signed charge distribution. The raw moments are $q$, $`\mu_i`$, $`M_{ij}`$ and $`T_{ijk}`$. A rank-three element, for example, is

```math
T_{ijk}=\sum_A Z_A x_{Ai}x_{Aj}x_{Ak}
 -\sum_{pq}D_{pq}\langle\chi_q|x_i x_j x_k|\chi_p\rangle .
```

There are 27 Cartesian entries but only ten independent values before trace removal because the coordinates commute. PySCF packs the operators with the last Cartesian index varying fastest. A common origin changes the polynomial operators. It does not translate the density.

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

def moments(mol, D, origin=(0., 0., 0.)):
    """Net charge and raw Cartesian moments through rank three, in atomic units."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("Supply a Cartesian origin in bohr")
    R = mol.atom_coords()-origin
    Z = mol.atom_charges()
    q = Z.sum()-expectation(D, mol.intor("int1e_ovlp"))
    with mol.with_common_orig(origin):
        def electronic(order):
            op = mol.intor("int1e_"+"r"*order, comp=3**order)
            return expectation(D, op).reshape((3,)*order)
        mu = Z@R-electronic(1)
        M = np.einsum("a,ai,aj->ij", Z, R, R)-electronic(2)
        T = np.einsum("a,ai,aj,ak->ijk", Z, R, R, R)-electronic(3)
    return q, mu, M, T

models = {"CO₂":closed("C 0 0 0; O 0 0 1.16; O 0 0 -1.16"),"H₂O":closed(water())}
D = {k:density(w.mo_coeff,w.mo_occ) for k,w in models.items()}
raw = {k:moments(w.mol,D[k]) for k,w in models.items()}
for name,(q,mu,M,T) in raw.items():
    check(q,0)
    check(M,M.T)
    check(T,T.swapaxes(0,1))
    check(T,T.swapaxes(1,2))
    print(name,"μ",mu,"\nraw second moment\n",M,"\nTxxz, Tzzz",T[0,0,2],T[2,2,2])
```

```text
CO₂ μ [-0.  0. -0.]
raw second moment
 [[-10.7945882  -0.         -0.       ]
 [ -0.        -10.7945882  -0.       ]
 [ -0.         -0.        -14.7544256]]
Txxz, Tzzz 2.078027866206989e-13 -4.485926603964241e-13
H₂O μ [ 0.        -0.         0.8090905]
raw second moment
 [[-3.0648407 -0.         0.       ]
 [-0.        -5.2289895  0.       ]
 [ 0.         0.        -4.0172803]]
Txxz, Tzzz 1.1374341213561014 -1.1009731599161574
```

## 2 · Which quadrupole is being reported?

Collect the coefficient of $r^{-3}$. Because $`u_i u_i=1`$ with repeated indices summed, replace the scalar trace by $`u_i\delta_{ij}u_j`$ times that trace. This yields the Buckingham convention

```math
Q_{ij}=\frac12(3M_{ij}-\delta_{ij}M_{kk}),\qquad
V_2=\frac{u_iQ_{ij}u_j}{r^3}.
```

Tracing gives $`(3-3)M_{kk}/2=0`$. A convention using $`3M-I\,\mathrm{Tr}(M)`$ reports twice these components and needs another factor of one half in the potential. Also distinguish the per-component unit $`e a_0^2`$ from debye ångström. To convert, multiply by the dipole conversion and by ångström per bohr once.

```python
from pyscf.data.nist import AU2DEBYE, BOHR
def quadrupole(M):
    """Buckingham traceless Cartesian convention."""
    M = np.asarray(M)
    if M.shape != (3,3):
        raise ValueError("Expected one 3 by 3 raw second moment")
    return (3*M-np.eye(3)*np.trace(M))/2

for name,mf in models.items():
    Q = quadrupole(raw[name][2])
    check(np.trace(Q),0)
    check(Q,mf.quad_moment(dm=D[name],origin=np.zeros(3),unit="AU",verbose=0))
    print(name,"Q / au\n",Q,"\nQzz / D Å",Q[2,2]*AU2DEBYE*BOHR)
    if name=="CO₂":
        check(Q[0,0],-Q[2,2]/2)
        check(Q[1,1],Q[0,0])
        check(raw[name][1],0,1e-7)
        check(raw[name][3],0,1e-7)
```

```text
CO₂ Q / au
 [[ 1.9799187 -0.        -0.       ]
 [-0.         1.9799187 -0.       ]
 [-0.        -0.        -3.9598374]]
Qzz / D Å -5.326117073409698
H₂O Q / au
 [[ 1.5582942 -0.         0.       ]
 [-0.        -1.687929   0.       ]
 [ 0.         0.         0.1296348]]
Qzz / D Å 0.1743632697630158
```

## 3 · Remove traces at rank three

Set $`t_k=\sum_l T_{llk}`$. The three inequivalent placements of the delta tensor are needed because either pair of slots can be traced. A symmetric definition consistent with our potential is

```math
\Omega_{ijk}=\frac12(5T_{ijk}-\delta_{ij}t_k-\delta_{ik}t_j-\delta_{jk}t_i).
```

Trace over $i,j$. The three subtractions contribute $`3t_k,t_k,t_k`$, canceling $`5t_k`$. Contract with three unit vectors to recover the cubic term of the kernel. This leaves seven independent components.

```python
def octupole(T):
    """Traceless third moment with the far-field normalization."""
    T = np.asarray(T)
    if T.shape != (3, 3, 3):
        raise ValueError("Supply a 3 by 3 by 3 raw third moment")
    t = np.einsum("iik->k",T)
    A = np.einsum("ij,k->ijk",np.eye(3),t)
    return (5*T-A-A.transpose(0,2,1)-A.transpose(2,0,1))/2


for name,(_,_,M,T) in raw.items():
    omega = octupole(T)
    check(np.einsum("iik->k",omega),0)
    u = np.array([2.,-1.,2.])/3
    contracted = np.einsum("ijk,i,j,k",omega,u,u,u)
    check(contracted,(5*np.einsum("ijk,i,j,k",T,u,u,u)-3*np.einsum("iik,k",T,u))/2)
    print(name,"Ωzzz, tilted projection",omega[2,2,2],contracted)
```

```text
CO₂ Ωzzz, tilted projection -1.0455767516493885e-12 2.677522586002306e-13
H₂O Ωzzz, tilted projection -1.7000542293529683 2.0036555194423435
```

## 4 · Translate all moments together

If the new origin is $a$ relative to the old, expand the product $`(x_i-a_i)(x_j-a_j)(x_k-a_k)`$. Each choice of one displaced slot gives a negative term. Each choice of two gives a positive term. Use the **old** moments throughout.

```math
\begin{aligned}
\mu'_i &= \mu_i-q a_i,\\[0pt]
M'_{ij} &= M_{ij}-a_i\mu_j-a_j\mu_i+q a_i a_j,\\[0pt]
T'_{ijk} &= T_{ijk}-a_i M_{jk}-a_j M_{ik}-a_k M_{ij}\\[0pt]
&\quad +a_i a_j\mu_k+a_i a_k\mu_j+a_j a_k\mu_i-q a_i a_j a_k .
\end{aligned}
```

A shift along z gives $`Q'_{zz}=Q_{zz}-2a_z\mu_z+qa_z^2`$. For neutral centrosymmetric CO₂, $Q$ is invariant but $`T'_{zzz}=-3a_z M_{zz}`$ about a displaced center. A nonzero third moment there does not mean the molecule lost its inversion center. Use a general displacement to test mixed indices too.

```python
def shift_moments(q, mu, M, T, a):
    """Translate the origin by a. Every old coordinate decreases by a."""
    a = np.asarray(a, dtype=float)
    if a.shape != (3,):
        raise ValueError("Supply a Cartesian displacement in bohr")
    aa = np.outer(a, a)
    Mnew = M-np.outer(a,mu)-np.outer(mu,a)+q*aa
    # Add each distinct placement of a single vector against a symmetric matrix.
    def three(v, A):
        X = np.einsum("i,jk->ijk", v, A)
        return X+X.transpose(1,0,2)+X.transpose(1,2,0)
    Tnew = T-three(a,M)+three(mu,aa)-q*np.einsum("i,jk->ijk",a,aa)
    return q, mu-q*a, Mnew, Tnew

a = np.array([.35,-.6,.75])
for name,mf in models.items():
    shifted = shift_moments(*raw[name],a)
    direct = moments(mf.mol,D[name],a)
    for order,(lhs,rhs) in enumerate(zip(shifted,direct)):
        check(lhs,rhs)
        print(name,"rank",order,"maximum absolute discrepancy",np.max(abs(lhs-rhs)))
    for original,recovered in zip(raw[name],shift_moments(*shifted,-a)):
        check(original,recovered)
    check(quadrupole(shifted[2]),mf.quad_moment(dm=D[name],origin=a,unit="AU",verbose=0))
```

```text
CO₂ rank 0 maximum absolute discrepancy 0.0
CO₂ rank 1 maximum absolute discrepancy 8.331585644806185e-15
CO₂ rank 2 maximum absolute discrepancy 2.4868995751603507e-14
CO₂ rank 3 maximum absolute discrepancy 1.3500311979441904e-13
H₂O rank 0 maximum absolute discrepancy 0.0
H₂O rank 1 maximum absolute discrepancy 1.7097434579227417e-15
H₂O rank 2 maximum absolute discrepancy 3.1086244689504383e-15
H₂O rank 3 maximum absolute discrepancy 1.9539925233402755e-14
```

## 5 · Test a physical consequence

Use a probe on the positive z axis measured from the original central atom. Evaluate the direct potential from nuclear distances and the AO integrals of the inverse distance to the probe. The operator origin for `int1e_rinv` is separate from the common origin used for polynomial moments.

```math
V(P)=\sum_A\frac{Z_A}{|P-R_A|}-\mathrm{Tr}\left[D\,v(P)\right],
\qquad v_{pq}(P)=\int \frac{\chi_p(x)\chi_q(x)}{|P-x|}\,d^3x .
```

For an origin $a$ the **same** probe now has relative position $P-a$. Keeping $P$ as the relative coordinate would move the detector along with the origin. The direct value stays fixed. A truncated expansion has residual origin dependence.

```python
def direct_potential(name,P):
    m = models[name].mol
    distances = np.linalg.norm(m.atom_coords()-P,axis=1)
    if distances.min()<1e-10:
        raise ValueError("Probe coincides with a point nucleus")
    with m.with_rinv_origin(P):
        inv = m.intor("int1e_rinv")
    return m.atom_charges()@(1/distances)-expectation(D[name],inv)

def expansion(name,P,a):
    q,mu,M,T = shift_moments(*raw[name],a)
    r = np.linalg.norm(P-a)
    u = (P-a)/r
    return np.cumsum([q/r, (u@mu)/r**2, (u@quadrupole(M)@u)/r**3,
                      np.einsum("ijk,i,j,k",octupole(T),u,u,u)/r**4])

for name in models:
    for d in [6.,12.,24.,48.]:
        P = np.array([0.,0.,d])
        v = direct_potential(name,P)
        sums = expansion(name,P,np.zeros(3))
        print(name,d,"direct, errors through ranks 1, 2, 3",v,sums[1:]-v)
    assert abs(sums[-1]-v) < 2e-6
```

```text
CO₂ 6.0 direct, errors through ranks 1, 2, 3 -0.018942937441946306 [0.0189429 0.0006104 0.0006104]
CO₂ 12.0 direct, errors through ranks 1, 2, 3 -0.002318758413904831 [0.0023188 0.0000272 0.0000272]
CO₂ 24.0 direct, errors through ranks 1, 2, 3 -0.00028732166454448205 [0.0002873 0.0000009 0.0000009]
CO₂ 48.0 direct, errors through ranks 1, 2, 3 -3.583334058754328e-05 [0.0000358 0.        0.       ]
H₂O 6.0 direct, errors through ranks 1, 2, 3 0.02114097781230817 [0.0013338 0.0019339 0.0006221]
H₂O 12.0 direct, errors through ranks 1, 2, 3 0.0055923541843705404 [0.0000263 0.0001014 0.0000194]
H₂O 24.0 direct, errors through ranks 1, 2, 3 0.001408332730840789 [-0.0000037  0.0000057  0.0000006]
H₂O 48.0 direct, errors through ranks 1, 2, 3 0.0003520014707952823 [-0.0000008  0.0000003  0.       ]
```

## 6 · Explore the expansion center

The left graph displays the second moment after trace removal. The right graph compares two truncations against the direct potential. At the symmetry center of CO₂ the octupole correction vanishes. Move away and a compensating third-rank term appears. Gaussian densities extend to infinity, so the expansion is a far-field approximation. There is no finite sphere containing all electronic charge.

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

def probe_view(species="H₂O",offset=.6,distance=10):
    P = np.array([0.,0.,float(distance)])
    exact = direct_potential(species,P)
    def sample(z):
        a = np.array([0.,0.,z])
        Q = quadrupole(shift_moments(*raw[species],a)[2])
        return np.r_[Q[2,2], 1000*expansion(species,P,a)[2:]]
    s = np.linspace(-1.5,1.5,101)
    Q,v2,v3 = np.array([sample(z) for z in s]).T
    mark = sample(offset)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    a.plot(s,Q,color=teal,lw=2)
    a.scatter(offset,mark[0],color=coral,zorder=3)
    if np.ptp(Q)<1e-7:
        a.set_ylim(mark[0]-1,mark[0]+1)
    a.set(title=f"{species}   Qzz = {mark[0]:+.3f}",ylabel="Qzz / e bohr²")
    b.axhline(1000*exact,ls="--",color=ink,label="Direct")
    for i,y,color in [(1,v2,coral),(2,v3,teal)]:
        b.plot(s,y,color=color,lw=2,label=f"Through rank {i+1}")
        b.scatter(offset,mark[i],color=color,zorder=3)
    b.legend(frameon=False,fontsize=8)
    b.set(title=f"Probe fixed at +{distance} bohr",ylabel="Potential / 10⁻³ au")
    for ax in (a,b):
        ax.axvline(offset,ls=":",color=ink,lw=1)
        ax.set_xlabel("Origin along z / bohr")
    show(fig)
probe_view()
```

![Moving the origin changes individual moments and the truncated potential](figures/08-higher-moments-1.png)

Choose CO₂ and double the probe distance. Compare the error at the center with the error near either end. The y scales adjust automatically, so use the numerical output above for quantitative comparisons.

```python
_ = widgets.interact(probe_view,species=["H₂O","CO₂"],
                     offset=widgets.FloatSlider(value=.6,min=-1.5,max=1.5,step=.1,continuous_update=False),
                     distance=widgets.IntSlider(value=10,min=6,max=24,continuous_update=False))
```

**Worked prediction.** At the symmetry center of CO₂ the first omitted nonzero rank after the quadrupole is generally four. The far-field absolute error then decays as $r^{-5}$. Doubling the distance should reduce the leading error by about 32. Near a nucleus this estimate fails. An apparently good low-rank approximation for one probe direction can also reflect cancellation.

**Read further.** Compare the convention in [Buckingham's treatment of molecular moments](https://doi.org/10.1002/9780470143582.ch2) with [PySCF's quadrupole source](https://pyscf.org/_modules/pyscf/scf/hf.html#quad_moment). Before comparing with [NIST experimental quadrupoles](https://cccbdb.nist.gov/quadlistx.asp), check the component, normalization, units, electronic or vibrational state and origin. See [PySCF's molecular integral API](https://pyscf.org/pyscf_api_docs/pyscf.gto.html) for both origin contexts.

[07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [09 · Electrostatic potential and electric field](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/09-potential-and-field.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
