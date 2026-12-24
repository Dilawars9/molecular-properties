# 09 · Electrostatic potential and electric field

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/09-potential-and-field.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/09-potential-and-field.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/09-potential-and-field.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md)

**Where would a positive test charge lower its energy, and which way would it move?** Map a path around hydrogen fluoride and formaldehyde. Derive the electric field from the same integrals as the electrostatic potential, then check its sign with displaced probes and a separate real-space quadrature.

## 1 · Make the detector passive

Use RHF/cc-pVDZ at fixed geometries. The HF axis runs from F to H along +z. In formaldehyde, C is the origin and O lies along +z. Hydrogen atoms lie in the xz plane. The coordinates are specified teaching geometries. Each molecule is neutral and closed shell.

A probe of charge $`q_p`$ at $P$ adds the first-order energy $`q_p V(P)`$ to a frozen distribution. The force on that probe is $`q_p\mathbf E(P)`$, where $`\mathbf E=-\nabla_P V`$. The zero of potential is at infinity. A negative potential favors a positive probe relative to infinity. The **local slope** tells us the force. A charge that modifies the molecular orbitals introduces a second-order response, which we study in Chapters 11 and 12.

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

atoms = {"HF":"F 0 0 0; H 0 0 .9168",
         "H₂CO":"C 0 0 0; O 0 0 1.208; H .943 0 -.587; H -.943 0 -.587"}
models = {key:closed(value) for key,value in atoms.items()}
Ds = {key:density(mf.mo_coeff,mf.mo_occ) for key,mf in models.items()}
for key,mf in models.items():
    check(expectation(Ds[key],mf.get_ovlp()),mf.mol.nelectron)
    print(key,"D shape",Ds[key].shape,"μ / au",sum(dipole(mf.mol,Ds[key])))
```

```text
HF D shape (19, 19) μ / au [-0.        -0.         0.7668647]
H₂CO D shape (38, 38) μ / au [-0.         0.        -1.0607839]
```

## 2 · Reduce the potential to one AO contraction

Write the positive electron number density as $`n(x)=\sum_{ij}D_{ij}\chi_i(x)\chi_j(x)`$ for real AOs. The positions and distances below are in bohr. Define $`d_A=P-R_A`$ and $`v_P(x)=1/|P-x|`$. Inserting the density in Coulomb's integral gives

```math
V(P)=\sum_A\frac{Z_A}{|d_A|}-\sum_{ij}D_{ij}I_{ji}(P),
\qquad I_{ji}(P)=\int\chi_j(x)v_P(x)\chi_i(x)\,d^3x .
```

The first term is positive. The second includes the electronic charge sign. `with_rinv_origin` sets the center of the Coulomb kernel for the duration of the context. No orbital optimization occurs when the probe moves. Compute the pieces once before using the combined function.

```python
P = np.array([2.4,3.3,4.1])
m = models["H₂CO"].mol
with m.with_rinv_origin(P):
    I = m.intor("int1e_rinv")
Vn = m.atom_charges()@(1/np.linalg.norm(P-m.atom_coords(),axis=1))
Ve = -expectation(Ds["H₂CO"],I)
print("formaldehyde at",P,"nuclear, electronic, total / au",Vn,Ve,Vn+Ve)
```

```text
formaldehyde at [2.4 3.3 4.1] nuclear, electronic, total / au 3.1238238669294094 -3.1472403482166658 -0.023416481287256374
```

## 3 · Differentiate the kernel without differentiating the state

Since the kernel depends on a difference, $`\partial_{P_k}v_P=-\partial_{x_k}v_P`$. Integration by parts transfers the latter derivative onto the AO product. The Gaussian functions decay at infinity. The shrinking inner surface at the integrable Coulomb singularity contributes zero.

```math
\begin{aligned}
\partial_{P_k}I_{ij}
&=-\int\chi_i\chi_j\,\partial_{x_k} v_P\,d^3x\\[0pt]
&=\int[(\partial_k\chi_i)\chi_j+\chi_i(\partial_k\chi_j)]v_P\,d^3x\\[0pt]
&=B^k_{ij}+B^k_{ji}.
\end{aligned}
```

The integral `int1e_iprinv` supplies the first derivative on the bra. Each component occupies an AO matrix. Add its transpose before the trace. The electronic minus sign in the potential cancels the minus sign from taking a negative gradient.

```math
E_k(P)=\sum_A Z_A\frac{d_{Ak}}{|d_A|^3}
+\mathrm{Tr}\left[D(B^k+(B^k)^{\mathsf T})\right].
```

A useful sign check is a single electron at the origin. Its potential is negative and its field points **toward** the electron. The electronic derivative of the integral already has this direction.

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

def probe(key,x):
    return potential_field(models[key].mol,Ds[key],x)

check(probe("H₂CO",P)[0],Vn+Ve)
for key in models:
    V,E = probe(key,P)
    print(key,"potential and field",V,E)
    for h in [.1,.01,.001,.0001]:
        fd = np.array([(probe(key,P-h*u)[0]-probe(key,P+h*u)[0])/(2*h)
                       for u in np.eye(3)])
        print("step, max field discrepancy",h,np.max(abs(fd-E)))
    check(fd,E,1e-8)
```

```text
HF potential and field 0.01762189860479646 [0.0049701 0.0068339 0.000138 ]
step, max field discrepancy 0.1 3.513520482889554e-06
step, max field discrepancy 0.01 3.514664170811699e-08
step, max field discrepancy 0.001 3.5189684499670193e-10
step, max field discrepancy 0.0001 3.216288346763463e-12
H₂CO potential and field -0.023416481287256374 [-0.0057047 -0.00954    0.0002829]
step, max field discrepancy 0.1 4.324124611931879e-06
step, max field discrepancy 0.01 4.326049762859441e-08
step, max field discrepancy 0.001 4.325564351148614e-10
step, max field discrepancy 0.0001 2.3518575975600697e-11
```

## 4 · An independent real-space integral

Use atom-centered quadrature nodes $`x_g`$ with volume weights $`w_g`$. Construct the population in each volume element from the occupied MO values $`A_{gi}`$. With $`s_g=P-x_g`$, the electronic pieces become

```math
b_g=w_g\sum_i f_i |A_{gi}|^2,\qquad
V_e\simeq-\sum_g\frac{b_g}{|s_g|},\qquad
\mathbf E_e\simeq-\sum_g\frac{b_g s_g}{|s_g|^3}.
```

Unlike the analytic integral, direct quadrature samples the singular kernel. A grid point close to a probe in dense electronic matter can dominate the error. Place the comparison probe well outside the molecule. Do not soften small denominators silently. Reject an exact coincidence and report the nearest distance.

```python
from pyscf import dft
def numerical(mf,P,level):
    m = mf.mol
    grid = dft.gen_grid.Grids(m)
    grid.level = level
    grid.build()
    d = P-m.atom_coords()
    r = np.linalg.norm(d,axis=1)
    V = m.atom_charges()@(1/r)
    E = (m.atom_charges()/r**3)@d
    occ = mf.mo_occ>0
    count,closest = 0.,np.inf
    for start in range(0,len(grid.weights),2048):
        sl = slice(start,start+2048)
        x = grid.coords[sl]
        s = P-x
        t = np.linalg.norm(s,axis=1)
        closest = min(closest,t.min())
        if closest < 1e-10:
            raise ValueError("Coincident quadrature point")
        A = dft.numint.eval_ao(m,x)@mf.mo_coeff[:,occ]
        b = grid.weights[sl]*(abs(A)**2@mf.mo_occ[occ])
        V -= b@(1/t)
        E -= (b/t**3)@s
        count += b.sum()
    return V,E,count,closest

outer = np.array([5.2,6.1,5.3])
for key,mf in models.items():
    V,E = probe(key,outer)
    for level in (0,1,3):
        v,e,n,near = numerical(mf,outer,level)
        print(key,level,"ΔN, ΔV, |ΔE|, nearest node",n-mf.mol.nelectron,v-V,np.linalg.norm(e-E),near)
    check(n,mf.mol.nelectron,1e-5)
    check(v,V,2e-6)
    check(e,E,2e-6)
```

```text
HF 0 ΔN, ΔV, |ΔE|, nearest node 0.005842291307022407 -0.000610458326653962 6.378059469245379e-05 0.8552744236287133
HF 1 ΔN, ΔV, |ΔE|, nearest node -2.8140979754454065e-05 2.811191982005079e-06 2.8051550071899577e-07 0.855637192580549
HF 3 ΔN, ΔV, |ΔE|, nearest node -6.26457605790165e-08 6.6559966236529045e-09 7.156373909562148e-10 0.7236489716121501
H₂CO 0 ΔN, ΔV, |ΔE|, nearest node 0.00031802122030200053 -4.1759170311128635e-05 5.749998445059525e-06 1.6770112900204215
```

```text
H₂CO 1 ΔN, ΔV, |ΔE|, nearest node 5.375837911714143e-05 -6.439364220905616e-06 8.007897632467829e-07 0.796751737844414
H₂CO 3 ΔN, ΔV, |ΔE|, nearest node -7.273571593913175e-07 8.339942009650408e-08 9.768280985765215e-09 0.34409851006519787
```

## 5 · Test the far field

For a neutral molecule on the positive z ray the monopole cancels. The first nonzero term for these examples is dipolar. Differentiate with respect to the axial distance $r$.

```math
V(r\hat z)=\mu_z/r^2+O(r^{-3}),\qquad
E_z(r\hat z)=2\mu_z/r^3+O(r^{-4}).
```

Thus two different scaled quantities should converge to the signed dipole. The leading errors go as $1/r$. Cancel that term by forming twice the value at twice the distance minus the original value. If the axis were perpendicular to the dipole the leading axial term would vanish.

```python
for key,mf in models.items():
    target = sum(dipole(mf.mol,Ds[key]))[2]
    scaled = []
    for r in (20.,40.,80.,160.,320.):
        V,E = probe(key,np.array([0.,0.,r]))
        scaled.append(np.array([V*r*r,E[2]*r**3/2]))
        print(key,r,"scaled potential, scaled field",scaled[-1])
    extrapolated = 2*scaled[-1]-scaled[-2]
    print("target",target,"extrapolated",extrapolated)
    check(extrapolated,target,2e-3)
```

```text
HF 20.0 scaled potential, scaled field [0.8638998 0.9169248]
HF 40.0 scaled potential, scaled field [0.8132508 0.8374515]
HF 80.0 scaled potential, scaled field [0.7895673 0.8011573]
HF 160.0 scaled potential, scaled field [0.7780982 0.7837731]
HF 320.0 scaled potential, scaled field [0.7724526 0.7752609]
target 0.7668646904979813 extrapolated [0.766807  0.7667487]
H₂CO 20.0 scaled potential, scaled field [-1.1936531 -1.2669898]
H₂CO 40.0 scaled potential, scaled field [-1.1239887 -1.1570986]
H₂CO 80.0 scaled potential, scaled field [-1.0916582 -1.1074468]
H₂CO 160.0 scaled potential, scaled field [-1.0760484 -1.0837654]
H₂CO 320.0 scaled potential, scaled field [-1.0683741 -1.07219  ]
target -1.0607838707342232 extrapolated [-1.0606998 -1.0606147]
```

## 6 · Walk a path outside the molecule

Slide a probe parallel to z at fixed y = 4 bohr and x = 0. The path avoids nuclear singularities. In the upper panel a positive charge gains energy when moving uphill. The corresponding axial field in the lower panel must then be negative. The full force can have a transverse component even at an extremum along the path.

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

axis = np.linspace(-7,8,121)
def track(key):
    data = [probe(key,np.array([0.,4.,z])) for z in axis]
    return np.array([np.r_[v,e] for v,e in data])
tracks = {key:track(key) for key in models}
def path_view(species="H₂CO",z=2.):
    curve = tracks[species]
    v,e = probe(species,np.array([0.,4.,z]))
    fig,(a,b) = plt.subplots(2,1,sharex=True,figsize=(8,5.2),layout="constrained")
    for ax,i,value,label,color in [(a,0,v,"Potential / au",teal),(b,3,e[2],"Axial field / au",coral)]:
        ax.axhline(0,color=ink,lw=.7)
        ax.axvline(z,color=ink,ls=":",lw=1)
        ax.plot(axis,curve[:,i],color=color,lw=2)
        ax.scatter(z,value,color=color,zorder=3,s=45)
        ax.set_ylabel(label)
    a.set_title(f"{species} at z = {z:.2f} bohr     V = {v:+.5f} au     Ez = {e[2]:+.5f} au")
    b.plot(axis,-np.gradient(curve[:,0],axis),ls="--",color=ink,lw=1,label="Negative sampled slope")
    b.set_xlabel("Probe z / bohr")
    b.legend(frameon=False)
    show(fig)
path_view()
```

![Electrostatic potential and axial field along a probe path outside formaldehyde](figures/09-potential-and-field-1.png)

Compare the two species at positive z. Which end of each molecule faces the probe? The dashed derivative uses the coarse path spacing. Inspect the endpoints where a one-sided difference is used.

```python
_ = widgets.interact(path_view,species=["H₂CO","HF"],z=widgets.FloatSlider(value=2.,min=-7,max=8,step=.125,continuous_update=False))
```

**Exercise with a prediction.** Move the path to y = −4 bohr. Reflection symmetry gives unchanged potential and axial field, and a reversed y component. Repeat the real-space integral close to O. Good electron counts need not give a good field because the vector kernel grows as inverse distance squared.

**Source tour.** Compare the point-charge derivatives in [PySCF's QM/MM interface](https://pyscf.org/pyscf_api_docs/pyscf.qmmm.html) and the [molecular integral API](https://pyscf.org/pyscf_api_docs/pyscf.gto.html). [Psi4's one-electron property manual](https://psicode.org/psi4manual/master/oeprop.html) describes grid potential and field output. For the asymptotic series see [Buckingham, 1967](https://doi.org/10.1002/9780470143582.ch2).

[08 · Quadrupoles and the origin of higher moments](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/08-higher-moments.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [10 · Distributed multipoles](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/10-distributed-multipoles.md)
