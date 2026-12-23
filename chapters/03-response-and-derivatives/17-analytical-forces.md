# 17 · Analytical molecular forces

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/17-analytical-forces.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/17-analytical-forces.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/17-analytical-forces.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [06 · What survives at stationarity?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/06-stationarity.md) · [15 · Coupled-perturbed Kohn–Sham](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [16 · Adjoints, Lagrangians and Z-vectors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md)

**What actually pushes a nucleus in a molecular calculation?** Assemble every component of the RHF energy gradient of water and ammonia from derivative integrals. Extend water to PBE with explicit density, node and quadrature-weight derivatives. Check every Cartesian entry against total energies. Finally remove one contribution and watch the apparent force change.

## 1 · Define the sign and the stationary Lagrangian

Hold all but one Cartesian coordinate $`R_{Ax}`$ fixed. Use bohr for displacements. The energy gradient is $`g_{Ax}=dE/dR_{Ax}`$ and the physical force is $`-g_{Ax}`$. A nonzero force is expected at the prescribed unoptimized geometries.

For real closed-shell RHF let $`D=2OO^{\mathsf T}`$, where O contains occupied orbital columns, and $`W=2O\epsilon_o O^{\mathsf T}`$ in the canonical basis. The Lagrangian subtracts the occupied orthonormality constraint with multiplier $`2\epsilon_o`$. Its stationarity removes the unknown coefficient derivative from the first derivative of the total energy.

```math
\begin{aligned}
g_{Ax}={}&E_{\rm nuc}' + \mathrm{Tr}(D h')-\mathrm{Tr}(W S')\\[0pt]
&+\frac12\sum_{ijkl}\left(D_{ij}D_{kl}-\tfrac12 D_{ik}D_{jl}\right)(ij|kl)' .
\end{aligned}
```

The prime means the selected nuclear coordinate derivative. The integral derivatives include the motion of the atomic basis. In particular the metric term is only part of the basis response. We assume point nuclei, no effective core potentials and no density fitting.

**Run the experiment.** Use a fresh CPU session and Run all. The first cell installs the tested PySCF version on Colab if needed. Each notebook is self-contained. The static figure remains visible on GitHub. Run the control cell in a live kernel to explore it.

**Numerical note.** If the default eigensolver reports an internal error in the small DIIS extrapolation, the setup retries that step with the divide-and-conquer driver. The SCF tolerances and physical Hamiltonian stay fixed.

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

# Keep standard PySCF DIIS except on a LAPACK internal failure in its small solve.
class PortableDIIS(scf.diis.CDIIS):
    def extrapolate(self, nd=None):
        try:
            return super().extrapolate(nd)
        except np.linalg.LinAlgError as err:
            if "internal error" not in str(err).lower():
                raise
        n = self.get_num_vec() if nd is None else nd
        H = self._H[:n+1,:n+1]
        values,U = scipy.linalg.eigh(H,driver="evd")
        keep = abs(values)>1e-14
        if keep.all():
            coeff = np.linalg.solve(H,np.eye(n+1)[0])
        else:
            coeff = U[:,keep]@(U[0,keep].conj()/values[keep])
        return sum(c*self.get_vec(i) for i,c in enumerate(coeff[1:]))

def portable(mf):
    mf.DIIS = PortableDIIS
    return mf
```

```text
PySCF 2.15.0 NumPy 2.5.5 SciPy 1.18.1
```

```python
from pyscf import dft
from pyscf.grad import rks as rks_grad
def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = portable(scf.RHF(mol))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

ammonia = [("N",(0.,0.,0.))]+[("H",(.94*np.cos(t),.94*np.sin(t),-.38))
                             for t in 2*np.pi*np.arange(3)/3]
models = {"H₂O":closed(water(),"6-31g"),"NH₃":closed(ammonia,"6-31g")}
for key,mf in models.items():
    print(key,"AO count",mf.mol.nao,"positions / bohr\n",mf.mol.atom_coords())
```

```text
H₂O AO count 13 positions / bohr
 [[ 0.         0.         0.       ]
 [ 1.4302356  0.         1.1074067]
 [-1.4302356  0.         1.1074067]]
NH₃ AO count 15 positions / bohr
 [[ 0.         0.         0.       ]
 [ 1.7763426  0.        -0.7180959]
 [-0.8881713  1.5383578 -0.7180959]
 [-0.8881713 -1.5383578 -0.7180959]]
```

## 2 · Nuclear force and overlap

Differentiating one repulsive pair gives $`-Z_A Z_B(R_A-R_B)/|R_A-R_B|^3`$ for atom A. Accumulate the opposite derivative on B. This sign points downhill after negating the gradient.

For an AO centered on A, its nuclear derivative is minus its spatial derivative. Define $`P_A`$ as the diagonal selector of AO rows belonging to A. For the overlap, `int1e_ipovlp` returns the spatial derivative on the bra only. With $`L=-P_A\langle\nabla\chi|\chi\rangle`$ we need $`S'=L+L^{\mathsf T}`$. If both AOs move rigidly their mutual overlap cannot change.

```python
def nuclear_gradient(R,Z):
    """Gradient of point-nucleus repulsion in atomic units."""
    R,Z = np.asarray(R),np.asarray(Z)
    g = np.zeros_like(R,dtype=float)
    for i in range(len(Z)):
        for j in range(i):
            d = R[i]-R[j]
            r = np.linalg.norm(d)
            if r < 1e-12:
                raise ValueError("Coincident nuclei")
            term = -Z[i]*Z[j]*d/r**3
            g[i] += term
            g[j] -= term
    return g

def overlap_derivatives(mol):
    """Derivatives of AO overlap indexed by atom, coordinate and two AOs."""
    bra = -mol.intor("int1e_ipovlp",comp=3)
    dS = np.zeros((mol.natm,*bra.shape))
    for A,(_,_,p,q) in enumerate(mol.aoslice_by_atom()):
        dS[A,:,p:q] = bra[:,p:q]
    return dS+dS.swapaxes(-1,-2)

for key,mf in models.items():
    m = mf.mol
    gnn = nuclear_gradient(m.atom_coords(),m.atom_charges())
    ds = overlap_derivatives(m)
    check(gnn.sum(axis=0),0)
    check(ds.sum(axis=0),0)
    print(key,"nuclear gradient of central atom",gnn[0],"overlap tensor",ds.shape)
```

```text
H₂O nuclear gradient of central atom [0.        0.        2.9937977] overlap tensor (3, 3, 13, 13)
NH₃ nuclear gradient of central atom [-0.         0.        -2.1439541] overlap tensor (4, 3, 15, 15)
```

## 3 · Differentiate one- and two-electron integrals

The core matrix contains kinetic energy and all nuclear attractions. Two effects contribute. First move the basis functions on A. Then differentiate the attraction to nucleus A **for every AO pair**, using integration by parts as in Chapter 09. The unsymmetrized matrix is

```math
M^x=-P_A\langle\partial_x\chi|h|\chi\rangle
-Z_A\langle\partial_x\chi|r_A^{-1}|\chi\rangle,\qquad h'=M^x+(M^x)^{\mathsf T}.
```

The electron repulsion kernel has no explicit nuclear coordinate. Each of four AO slots can move. In the **scalar contraction** with symmetric D all four contributions are equal by swapping the functions of each electron and interchanging electrons. Let $`G^x_{ijkl}=-(\partial_x i\,j|kl)`$ for i on A. After multiplying by four the two terms reduce to

```math
g_J=2\sum_{i\in A,jkl}G^x_{ijkl}D_{ij}D_{kl},\qquad
g_K=-\sum_{i\in A,jkl}G^x_{ijkl}D_{ik}D_{jl}.
```

Do not apply this fourfold shortcut to an uncontracted derivative tensor. The index order and symmetry of the contraction are essential. The full derivative ERI array here is for a small molecule. A production code can contract shell blocks directly.

```python
def gradient_components(mf, exchange=1.):
    """Real closed-shell all-electron gradient terms excluding any grid XC."""
    m = mf.mol
    if m.has_ecp() or m._pseudo or not np.all(np.isin(mf.mo_occ,[0,2])):
        raise ValueError("Use an all-electron closed shell")
    R,Z = m.atom_coords(),m.atom_charges()
    D = mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    W = 2*(O*mf.mo_energy[mf.mo_occ>0])@O.T
    out = {"nuclei":nuclear_gradient(R,Z),
           "metric":-np.einsum("ij,axji->ax",W,overlap_derivatives(m))}
    for label in ("core","Coulomb","exchange"):
        out[label] = np.zeros_like(R)
    dh = -m.intor("int1e_ipkin",comp=3)-m.intor("int1e_ipnuc",comp=3)
    dg = -m.intor("int2e_ip1",comp=3,aosym="s1")
    for A,(_,_,p,q) in enumerate(m.aoslice_by_atom()):
        with m.with_rinv_at_nucleus(A):
            M = -Z[A]*m.intor("int1e_iprinv",comp=3)
        M[:,p:q] += dh[:,p:q]
        out["core"][A] = 2*np.einsum("xij,ij->x",M,D)
        out["Coulomb"][A] = 2*np.einsum("xijkl,ij,kl->x",dg[:,p:q],D[p:q],D)
        out["exchange"][A] = -exchange*np.einsum("xijkl,ik,jl->x",dg[:,p:q],D[p:q],D)
    return out

pieces = {key:gradient_components(mf) for key,mf in models.items()}
for key,mf in models.items():
    print(key,"last hydrogen z gradient contributions / Eh per bohr")
    for term,values in pieces[key].items():
        print(term,values[-1,2])
    g = sum(pieces[key].values())
    check(g,mf.nuc_grad_method().kernel(),2e-7)
    print("assembled forces\n",-g)
```

```text
H₂O last hydrogen z gradient contributions / Eh per bohr
nuclei -1.4968988564075252
metric -0.1968123341979619
core 3.2489344262710276
Coulomb -1.7914578982392007
exchange 0.2477977146877467
assembled forces
 [[ 0.        -0.         0.0231261]
 [ 0.0048914  0.        -0.0115631]
 [-0.0048914 -0.        -0.0115631]]
NH₃ last hydrogen z gradient contributions / Eh per bohr
nuclei 0.714651369987777
metric 0.11421792099181174
core -1.7977788100028085
Coulomb 1.1120002282300352
exchange -0.15523316015774746
assembled forces
 [[ 0.        -0.        -0.0364274]
 [-0.0047054  0.         0.0121425]
 [ 0.0023527 -0.004075   0.0121425]
 [ 0.0023527  0.004075   0.0121425]]
```

## 4 · Extend the derivative to a moving PBE grid

Replace RHF exchange by semilocal exchange and correlation. Keep the core, nuclear, Coulomb and overlap expressions, using Kohn–Sham orbitals and eigenvalues in D and W. At a grid point g anchored to atom B write $`y=(n,n_x,n_y,n_z)`$ and $`e=n\epsilon_{\rm xc}`$. At fixed MO coefficients,

```math
\partial_{A k} E_{\rm xc}=\sum_g w'_g e_g+
\sum_{gs} w_g v_{s,g} y'_{s,g},\qquad v_s=\partial e/\partial y_s.
```

The quadrature points translate with their parent. An AO on center C has derivative $`(\delta_{AB}-\delta_{AC})\partial_k\chi`$ when evaluated there. Its spatial gradient changes through **second** AO derivatives. For occupied orbital values $`\phi_i`$ the product rule yields

```math
n'=4\sum_i\phi_i\phi'_i,\qquad
n_j'=4\sum_i\left(\phi'_i\partial_j\phi_i+\phi_i\partial_j\phi'_i\right).
```

Separate the node translation and basis translation by using coefficients $`+\delta_{AB}`$ and $`-\delta_{AC}`$ independently. PySCF supplies the atom-centered grid blocks and derivatives of their Becke weights through `grids_response_cc`. Libxc supplies the Cartesian energy derivatives. We assemble the three contributions explicitly. The AO second derivative order is xx, xy, xz, yy, yz, zz.

```python
def gga_terms(mf):
    m = mf.mol
    O = mf.mo_coeff[:,mf.mo_occ>0]
    terms = {label:np.zeros((m.natm,3)) for label in ("basis XC","nodes","weights")}
    second = np.array([[4,5,6],[5,7,8],[6,8,9]])
    for B,(coords,w,dw) in enumerate(rks_grad.grids_response_cc(mf.grids)):
        ao = dft.numint.eval_ao(m,coords,deriv=2)
        phi = ao[:4]@O
        rho = 4*np.einsum("sgi,gi->sg",phi,phi[0])
        rho[0] *= .5
        exc,v = mf._numint.eval_xc_eff(mf.xc,rho,deriv=1,xctype="GGA")[:2]
        terms["weights"] += np.einsum("akg,g->ak",dw,rho[0]*exc)
        def contract(change):
            dy = 4*np.einsum("sgi,gi->sg",change,phi[0])
            dy[1:] += 4*np.einsum("sgi,gi->sg",phi[1:],change[0])
            return np.einsum("g,sg,sg->",w,v,dy)
        for k in range(3):
            grad = ao[[1+k,*second[k]]]
            terms["nodes"][B,k] += contract(grad@O)
            for A,(_,_,p,q) in enumerate(m.aoslice_by_atom()):
                terms["basis XC"][A,k] -= contract(grad[:,:,p:q]@O[p:q])
    return terms

def pbe(m):
    model = portable(dft.RKS(m))
    model.xc = "PBE,PBE"
    model.grids.level = 1
    model.small_rho_cutoff = 0.
    return model

ks = pbe(models["H₂O"].mol).run(conv_tol=1e-12,conv_tol_grad=1e-8)
assert ks.converged
ks_parts = gradient_components(ks,exchange=0.)
xc = gga_terms(ks)
ks_parts.update(xc)
gks = sum(ks_parts.values())
engine = ks.nuc_grad_method()
engine.grid_response = True
ref = engine.kernel()
print("PBE components on last H, z", {k:float(v[-1,2]) for k,v in xc.items()})
print("largest discrepancy with full grid response",abs(gks-ref).max())
print("effect of omitting node and weight derivatives",abs(xc["nodes"]+xc["weights"]).max())
check(gks,ref,3e-6)
check((xc["basis XC"]+xc["nodes"]).sum(axis=0),0,1e-7)
check(xc["weights"].sum(axis=0),0,1e-7)
```

```text
PBE components on last H, z {'basis XC': 0.169135720526682, 'nodes': 0.3827536296549445, 'weights': -0.38272523229467836}
largest discrepancy with full grid response 1.8540724511240114e-14
effect of omitting node and weight derivatives 0.00010647917954031971
```

## 5 · Rebuild displaced molecules and verify all components

Displace one nuclear coordinate in **bohr** and rebuild basis centers, overlaps, electron integrals, quadrature and orbitals. The calculation below uses 60 displaced energies across the three models. A numerical derivative of a finite quadrature should be checked against the derivative of that same quadrature, including the moving grid.

A rigid translation gives $`\sum_A g_A=0`$. For a rotationally invariant energy $`\sum_A R_A\times g_A=0`$. A finite angular grid may violate rotational invariance slightly, even with its analytic derivative implemented correctly.

```python
def displaced_energy(mf,coords,use_grid):
    moved = mf.mol.copy()
    moved.set_geom_(coords,unit="Bohr")
    f = pbe(moved) if use_grid else portable(scf.RHF(moved))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f.e_tot

def numerical_gradient(mf,use_grid,h=.0002):
    R = mf.mol.atom_coords()
    g = np.zeros_like(R)
    for index in np.ndindex(R.shape):
        shift = np.zeros_like(R)
        shift[index] = h
        g[index] = (displaced_energy(mf,R+shift,use_grid)-displaced_energy(mf,R-shift,use_grid))/(2*h)
    return g

for key,mf in [*models.items(),("PBE water",ks)]:
    grid = mf is ks
    g = gks if grid else sum(pieces[key].values())
    fd = numerical_gradient(mf,grid)
    torque = np.cross(mf.mol.atom_coords(),-g).sum(axis=0)
    print(key,"max discrepancy, net force, torque",abs(fd-g).max(),-g.sum(axis=0),torque)
    check(g,fd,2e-5 if grid else 2e-6)
    check(g.sum(axis=0),0,1e-7)
    check(torque,0,2e-4 if grid else 1e-7)
```

```text
H₂O max discrepancy, net force, torque 5.9577592859128e-09 [0. 0. 0.] [-0.  0.  0.]
```

```text
NH₃ max discrepancy, net force, torque 9.237055652738471e-09 [ 0. -0.  0.] [ 0. -0. -0.]
```

```text
PBE water max discrepancy, net force, torque 5.3434441316113634e-09 [0. 0. 0.] [-0. -0.  0.]
```

## 6 · What does a missing derivative look like?

The first panel resolves the last hydrogen's z gradient. The second displays the error in every atom's force vector after omitting one term. The two panels use opposite signs by design. Since forces are negative gradients, the force error after dropping a gradient term equals that omitted term.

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

def force_view(species="H₂O",omit="exchange"):
    terms = pieces[species]
    full = sum(terms.values())
    damaged = sum(v for label,v in terms.items() if label!=omit)
    err = full-damaged
    check(err,terms[omit])
    vals = [v[-1,2] for v in terms.values()]
    fig,(a,b) = plt.subplots(1,2,figsize=(10.3,3.9),layout="constrained")
    a.barh(list(terms),vals,color=[coral if t==omit else teal for t in terms])
    a.axvline(0,color=ink,lw=.8)
    a.set(title=species+"   ·   last H",xlabel="z gradient / Eh per bohr")
    im = b.imshow(err,cmap="RdBu_r",vmin=-abs(err).max(),vmax=abs(err).max(),aspect="auto")
    b.set(xticks=[0,1,2],xticklabels=list("xyz"),yticks=range(len(err)),
          yticklabels=[models[species].mol.atom_symbol(i)+str(i) for i in range(len(err))],
          title="Force error without "+omit)
    fig.colorbar(im,ax=b,label="Eh per bohr")
    show(fig)
force_view()
```

![Molecular energy gradients with and without one derivative contribution](figures/17-analytical-forces-1.png)

Compare removing the metric term and removing nuclear repulsion. A zero net force alone can fail to detect either mistake. The agreement of individual components with displaced energies is a stronger test.

```python
_ = widgets.interact(force_view,species=list(models),omit=widgets.Dropdown(options=list(pieces["H₂O"]),value="exchange"))
```

**Exercise with a prediction.** Repeat the PBE calculation at levels zero and two. Compare the combined node and weight correction with the finite-difference error after omitting both. Their magnitudes should track one another for a fixed step in the convergence window. A small correction at one geometry is insufficient to justify ignoring it elsewhere.

**Sources.** [Pulay's force derivation](https://doi.org/10.1080/00268976900100941) explains the moving basis. [Becke's multicenter integration](https://doi.org/10.1063/1.454033) motivates the weight response. Compare [PySCF RHF gradients](https://pyscf.org/_modules/pyscf/grad/rhf.html) and [RKS gradients](https://pyscf.org/_modules/pyscf/grad/rks.html), especially `get_vxc_full_response`.

[16 · Adjoints, Lagrangians and Z-vectors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [18 · Nuclear response and Cartesian Hessians](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/18-cartesian-hessians.md)
