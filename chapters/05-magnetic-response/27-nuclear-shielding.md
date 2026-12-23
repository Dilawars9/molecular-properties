# 27 · Absolute nuclear shielding

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/27-nuclear-shielding.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/27-nuclear-shielding.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/27-nuclear-shielding.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md)

**What exactly does a proton in water sense when a magnet is switched on?** Compute a complete shielding tensor for every nucleus in water, methane and ammonia. Use the same response to the external field for all nuclei. The local probe operators distinguish the sites.

## 1 · Differentiate the local field

Write the energy linear in nuclear moment $`m_A`$ and applied field $B$ as

```math
E(B,m_A)=E_0-m_A^TB+B^T\sigma_A m_A+\cdots,\qquad
(B_\mathrm{loc})_A=-\nabla_{m_A}E=(I-\sigma_A^T)B.
```

Here the first index of $`\sigma`$ labels the applied field. The bare Zeeman term is separate. Positive shielding decreases the field projection seen by the nucleus. The dimensionless electronic coefficient $`\partial^2 E_\mathrm{el}/(\partial B_i\partial m_{Aj})`$ is reported in parts per million. Since the perturbations are different, equality of mixed derivatives interchanges **both perturbations**, and does not imply symmetry in the two Cartesian indices alone.

Introduce $u=r-G$, $`v=r-R_A`$. Factoring the fine structure constant squared out of the nuclear vector potential leaves $`A_m=m_A\times v/|v|^3`$. The cross term between $`B\times u/2`$ and $`A_m`$ in the kinetic energy gives

```math
h^{Bm}_{ij}=\frac{\delta_{ij}(u\cdot v)-v_i u_j}{2|v|^3}.
```

This follows by expanding the scalar product of two cross products. At $`G=R_A`$ the trace divided by three is $1/(3|v|)$. That gives a direct independent check of the common-origin explicit term.

## 2 · Build one global response and many local probes

The program below uses the real RHF solution and strips $i$ from its imaginary field derivative. In Chapter 25 notation, $O'=iCU$ and $P'=2i(CUO^T-OU^TC^T)$. The coefficient response includes occupied rotations because the GIAO overlap changes. Solve the three field directions simultaneously with $L^-$. The returned multiplier response is needed for magnetizability, but the nuclear moment does not move the overlap here.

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
def closed(atoms,basis="6-31g"):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f

def benzene():
    ring = [(np.cos(t),np.sin(t),0.) for t in np.arange(6)*np.pi/3]
    return [(symbol,r*np.array(v)) for symbol,r in [("C",1.397),("H",2.483)] for v in ring]

def translated(atoms,shift):
    return [(s,np.array(r)+shift) for s,r in atoms]


def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

def hydrides():
    corners = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
    methane = [("C",np.zeros(3))]+[("H",1.087*p) for p in corners]
    z = -np.sqrt((1+2*np.cos(np.deg2rad(106.7)))/3)
    r = np.sqrt(1-z*z)
    ammonia = [("N",np.zeros(3))]
    for a in np.arange(3)*2*np.pi/3:
        ammonia.append(("H",1.012*np.array([r*np.cos(a),r*np.sin(a),z])))
    return {"H₂O":water(),"CH₄":methane,"NH₃":ammonia}


def orbital_space(mf):
    """Occupied and virtual columns with positive gaps in occupied-major order."""
    occ = mf.mo_occ == 2
    vir = mf.mo_occ == 0
    if not np.all(occ | vir) or not occ.any() or not vir.any() or np.iscomplexobj(mf.mo_coeff):
        raise ValueError("Require real closed-shell orbitals and empty virtuals")
    gaps = mf.mo_energy[vir][None,:]-mf.mo_energy[occ][:,None]
    if np.min(gaps) <= 1e-9:
        raise ValueError("Check orbital ordering or degeneracy")
    return mf.mo_coeff[:,occ],mf.mo_coeff[:,vir],gaps

def magnetic_drive(mf,origin=None):
    """Imaginary parts of the partial Fock and overlap derivatives. RHF, all-electron."""
    m,P = mf.mol,mf.make_rdm1()
    if m.has_ecp():
        raise ValueError("Use all-electron integrals")
    if origin is not None:
        with m.with_common_origin(np.asarray(origin,dtype=float)):
            h = -.5*m.intor("int1e_cg_irxp",comp=3)
        return h,np.zeros_like(h)
    S = -m.intor("int1e_igovlp",comp=3)
    h = -.5*m.intor("int1e_giao_irjxp",comp=3)
    h -= m.intor("int1e_igkin",comp=3)+m.intor("int1e_ignuc",comp=3)
    G = m.intor("int2e_ig1",comp=3,aosym="s1")
    J = np.einsum("xpqrs,rs->xpq",G,P)
    K = np.einsum("xpqrs,qr->xps",G,P)
    return h-J+.5*(K-K.swapaxes(-2,-1)),S

def exchange_block(mf,sign):
    """RHF response for a skew spatial density (-1) or symmetric spin density (+1)."""
    from pyscf import ao2mo
    if sign not in (-1,1):
        raise ValueError("Choose spatial or spin response")
    O,V,gaps = orbital_space(mf)
    no,nv = gaps.shape
    def eri(*args):
        return ao2mo.general(mf.mol,args,compact=False).reshape(
            tuple(a.shape[1] for a in args))
    direct = eri(V,V,O,O).transpose(0,2,1,3)
    crossed = eri(V,O,O,V).transpose(0,2,3,1)
    return np.diag(gaps.T.ravel())-(direct+sign*crossed).reshape(no*nv,-1)

def magnetic_response(mf,origin=None):
    """Return imaginary MO response and occupied multipliers plus projected sources."""
    O,V,gaps = orbital_space(mf)
    C,eps = mf.mo_coeff,mf.mo_energy[mf.mo_occ>0]
    n = O.shape[1]
    f,s = (C.T@a@O for a in magnetic_drive(mf,origin))
    b = f-s*eps
    U = np.zeros_like(b)
    U[:,:n] = -.5*s[:,:n]
    def induced(U):
        one = 2*C@U@O.T
        density = one-one.swapaxes(1,2)
        return -.5*C.T@mf.get_k(dm=density,hermi=2)@O
    rhs = -(b+induced(U))[:,n:]
    L = exchange_block(mf,-1)
    U[:,n:] = np.linalg.solve(L,rhs.reshape(3,-1).T).T.reshape(rhs.shape)
    residual = b+induced(U)+(mf.mo_energy[:,None]-eps)*U
    if np.max(abs(residual[:,n:]))>1e-7:
        raise ArithmeticError("Check magnetic response residual")
    return U,residual[:,:n],b,s

models = hydrides()
f = closed(models["H₂O"],"cc-pvdz")
U,E,b,s = magnetic_response(f)
print("field, MO, occupied axes",U.shape)
print("occupied response norm",np.linalg.norm(U[:,:E.shape[1]]))
print("first three virtual responses for field y\n",U[1,E.shape[1]:E.shape[1]+3])
```

```text
field, MO, occupied axes (3, 24, 5)
occupied response norm 0.2724998171550399
first three virtual responses for field y
 [[-0.        -0.         0.1260178  0.         0.       ]
 [ 0.0004048  0.0049798 -0.         0.0170511 -0.       ]
 [-0.0001167 -0.0146412 -0.         0.1120004  0.       ]]
```

## 3 · Translate the integral conventions

For an AO matrix $T$ returned by `cg_a11part` after density contraction, Libcint supplies the negative dyadic piece. The combination $`T-I\,\mathrm{Tr}T`$ restores the scalar-product term above. The London version uses `giao_a11part` and adds `a01gp` from differentiating the phased local operator. Keep the inverse-distance center on the nucleus whose field you want.

Let $`L_j`$ below denote **minus** the imaginary part of the nuclear orbital operator. With $`Y_i=CU_iO^T`$ and $`L_j^T=-L_j`$, the orbital contribution is

```math
\mathrm{Tr}[2i(Y_i-Y_i^T)(-iL_j)]=4\,\mathrm{Tr}(Y_iL_j).
```

This explains the index reversal and the factor of four. Multiply both terms by $`10^6\alpha_\mathrm{fs}^2`$ once. Test the explicit common-origin trace at every water site before comparing total GIAO results.

```python
def shielding_terms(mf,sites,origin=None):
    """Return explicit and orbital shielding in ppm, external field index first."""
    from pyscf.data import nist
    m,P = mf.mol,mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    U = magnetic_response(mf,origin)[0]
    right = mf.mo_coeff@U@O.T
    out = []
    for site in sites:
        with m.with_rinv_origin(m.atom_coord(site)):
            def contraction(name):
                A = m.intor("int1e_"+name,comp=9)
                return np.einsum("xpq,pq->x",A,P).reshape(3,3)
            if origin is None:
                T = contraction("giao_a11part")
                fixed = T-np.trace(T)*np.eye(3)+contraction("a01gp")
            else:
                with m.with_common_origin(np.asarray(origin,dtype=float)):
                    T = contraction("cg_a11part")
                fixed = T-np.trace(T)*np.eye(3)
            L = m.intor("int1e_prinvxp",comp=3)
            relax = 4*np.einsum("xqp,ypq->xy",right,L)
            out.append([fixed,relax])
    return np.asarray(out).swapaxes(0,1)*(nist.ALPHA**2*1e6)

def shielding_axes(tensor):
    """Return isotropic shielding, principal values and axes, span and signed anisotropy."""
    A = np.asarray(tensor,dtype=float)
    if A.shape!=(3,3):
        raise ValueError("One three-axis shielding tensor required")
    v,R = np.linalg.eigh((A+A.T)/2)
    iso = np.trace(A)/3
    z = np.argmax(abs(v-iso))
    return iso,v,R,np.ptp(v),1.5*(v[z]-iso)

from pyscf.data import nist
for A,R in enumerate(f.mol.atom_coords()):
    with f.mol.with_rinv_origin(R):
        inv = f.mol.intor("int1e_rinv")
    expected = np.sum(inv*f.make_rdm1())*nist.ALPHA**2*1e6/3
    fixed = shielding_terms(f,[A],R)[0,0]
    check(np.trace(fixed)/3,expected,1e-6)
    print("water site",A,"explicit trace/3 at its own origin",expected)
parts = shielding_terms(f,[0,1])
print("H1 explicit and orbital tensors / ppm\n",parts[:,1])
print("sum / ppm\n",parts[:,1].sum(axis=0))
```

```text
water site 0 explicit trace/3 at its own origin 416.2228882759204
```

```text
water site 1 explicit trace/3 at its own origin 102.52204544033032
water site 2 explicit trace/3 at its own origin 102.52204544033032
H1 explicit and orbital tensors / ppm
 [[[39.0103805 -0.         6.9988303]
  [ 0.        24.267075   0.       ]
  [ 7.963495  -0.        31.1976942]]

 [[ 0.1525907 -0.         0.6224862]
  [-0.        -0.1757813 -0.       ]
  [ 1.5384052 -0.        -0.3074063]]]
sum / ppm
 [[39.1629711 -0.         7.6213166]
 [ 0.        24.0912937  0.       ]
 [ 9.5019002 -0.        30.890288 ]]
```

## 4 · Extract observables and compare sites

For a lab direction $n$, the first-order projection is $`n^T\sigma n`$. A skew matrix contributes zero because the scalar equals its transpose. Diagonalize the symmetric part $`S=(\sigma+\sigma^T)/2`$. Its span is the largest principal value minus the smallest. For the **signed anisotropy** here choose $zz$ farthest from the mean and set

```math
\sigma_\mathrm{iso}=\mathrm{Tr}(S)/3,\qquad
\Delta=\sigma_{zz}-(\sigma_{xx}+\sigma_{yy})/2
=\tfrac32(\sigma_{zz}-\sigma_\mathrm{iso}).
```

Some tables use $`\sigma_{zz}-\sigma_\mathrm{iso}`$ instead. At an isotropic site the axes are arbitrary. For equivalent protons compare eigenvalues, since their bond axes point in different directions. Methane's central carbon should have zero span by tetrahedral symmetry.

The next reference pairs are the central atom and one proton from separate RHF/cc-pVDZ `pyscf.prop.nmr.rhf.NMR(f).kernel()` calculations with identical coordinates. They exercise the iterative CPHF implementation in the [pinned extension](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/nmr/rhf.py). The integral backend is shared.

```python
reference = {"H₂O":[347.959624,31.381518],"CH₄":[205.034874,31.613535],
             "NH₃":[277.064097,32.122887]}
results = {}
for name,atoms in models.items():
    mf = closed(atoms,"cc-pvdz")
    tensors = shielding_terms(mf,range(len(atoms))).sum(axis=0)
    results[name] = tensors
    values = [shielding_axes(t) for t in tensors]
    check([v[0] for v in values[:2]],reference[name],2e-4)
    for i,(iso,v,axes,span,delta) in enumerate(values):
        if i>1:
            check(v,values[1][1],2e-4)
        print(name,i,"iso, span, signed anisotropy",np.round([iso,span,delta],4))
check(shielding_axes(results["CH₄"][0])[3],0.,1e-4)
mirror = np.diag([-1.,1.,1.])
check(mirror@results["H₂O"][1]@mirror.T,results["H₂O"][2],1e-4)
```

```text
H₂O 0 iso, span, signed anisotropy [347.9596  36.7245  30.5862]
H₂O 1 iso, span, signed anisotropy [31.3815 20.4438 19.7303]
H₂O 2 iso, span, signed anisotropy [31.3815 20.4438 19.7303]
```

```text
CH₄ 0 iso, span, signed anisotropy [205.0349   0.       0.    ]
CH₄ 1 iso, span, signed anisotropy [31.6135  9.7439  9.7439]
CH₄ 2 iso, span, signed anisotropy [31.6135  9.7439  9.7439]
CH₄ 3 iso, span, signed anisotropy [31.6135  9.7439  9.7439]
CH₄ 4 iso, span, signed anisotropy [31.6135  9.7439  9.7439]
```

```text
NH₃ 0 iso, span, signed anisotropy [277.0641  43.7926 -43.7926]
NH₃ 1 iso, span, signed anisotropy [32.1229 16.6757 16.1593]
NH₃ 2 iso, span, signed anisotropy [32.1229 16.6757 16.1593]
NH₃ 3 iso, span, signed anisotropy [32.1229 16.6757 16.1593]
```

## 5 · Separate invariance from convergence

Translate water by several ångström and compare all 27 components. Next keep the geometry fixed and change the AO space. A nearly invariant result may still be poorly converged in basis size. Compare changes in the oxygen and proton columns. A small double-zeta survey cannot establish the complete-basis limit.

```python
moved = translated(models["H₂O"],[2.,-.5,1.])
check(sum(shielding_terms(closed(moved,"cc-pvdz"),range(3))),results["H₂O"],2e-4)
for basis in ["sto-3g","6-31g","cc-pvdz","aug-cc-pvdz"]:
    T = sum(shielding_terms(closed(water(),basis),[0,1]))
    print(basis,"O and H / ppm",np.trace(T,axis1=1,axis2=2)/3)
```

```text
sto-3g O and H / ppm [366.0296921  33.6919965]
6-31g O and H / ppm [327.1693243  32.7361728]
cc-pvdz O and H / ppm [347.9596234  31.3815176]
```

```text
aug-cc-pvdz O and H / ppm [337.2642914  31.1998373]
```

## 6 · Turn the field around a nucleus

The bars are the three principal values. On the right sweep the lab field through the xz plane. This plane need not contain all three principal axes, so a projected extremum need not reach a particular bar. Choose atom 0 for the central atom and 1 for the first proton.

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

def shield_view(system="H₂O",site=1,angle=30):
    T = results[system][site]
    iso,v,axes,span,delta = shielding_axes(T)
    deg = np.arange(181)
    n = np.stack([np.sin(np.deg2rad(deg)),deg*0.,np.cos(np.deg2rad(deg))],axis=1)
    curve = np.einsum("ti,ij,tj->t",n,T,n)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.4,3.65),layout="constrained")
    a.bar(["Low","Middle","High"],v,color=[teal,ink,coral])
    a.axhline(iso,color="0.5",ls="--")
    a.set(ylabel="Shielding / ppm",title=f"{system}  ·  atom {site}  ·  mean {iso:.2f}")
    b.plot(deg,curve,color=teal,lw=2)
    b.scatter(angle,curve[angle],s=55,color=coral,zorder=3)
    b.set(xlabel="Angle from z / degrees",ylabel="Field projection / ppm",
          title=f"Directional shielding   ·   {curve[angle]:.2f} ppm")
    if np.ptp(curve)<.01:
        b.set_ylim(iso-1,iso+1)
    show(fig)
shield_view()
```

![Water shielding along rotating field directions and its tensor components](figures/27-nuclear-shielding-1.png)

Switch between methane's carbon and proton. Molecular symmetry relates all four hydrogens, yet each hydrogen can have a substantial shielding anisotropy.

```python
_ = widgets.interact(shield_view,system=list(results),site=[1,0],angle=(0,180,1))
```

**Exercise.** Compare `np.linalg.norm(T-T.T)` for oxygen and hydrogen. Predict which site permits a skew component from local symmetry. Confirm that symmetrizing leaves every directional projection unchanged, then compare your signed anisotropy with the alternative convention above.

**References.** [Ramsey, magnetic shielding of nuclei](https://doi.org/10.1103/PhysRev.78.699), [ORCA shielding conventions](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/nmr.html) and [recent work on doubly hybrid shielding and shifts](https://pubmed.ncbi.nlm.nih.gov/43095264/). The examples are nonrelativistic electronic shieldings at fixed geometries. Chapter 28 adds a reference and a conformer model.

[26 · Magnetizability tensors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/26-magnetizability.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [28 · From shielding to chemical shift](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/28-chemical-shifts.md)
