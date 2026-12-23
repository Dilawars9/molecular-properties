# 26 · Magnetizability tensors

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/26-magnetizability.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/26-magnetizability.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/26-magnetizability.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md)

**When does a molecule resist a field most strongly?** Nitrogen and benzene each have a distinguished axis. Recover their magnetic response from the energy curvature, compare it with independent reference calculations, and predict how the energy changes as the field rotates.

## 1 · Define the sign by doing work

For an isolated closed-shell molecule with time reversal symmetry, reversing a static field gives the same energy on the same nondegenerate branch. The permanent orbital moment vanishes. Define

```math
E(B)=E(0)-\tfrac12 B^T\xi B+O(|B|^4),\qquad
m=-\nabla_B E=\xi B+O(|B|^3).
```

For a unit direction $n$, a negative $`n^T\xi n`$ raises the energy and induces a moment opposing the field. Equality of mixed partials requires a symmetric tensor. A freely rotating sample at weak field averages $`n_i n_j`$ to $`\delta_{ij}/3`$, giving $`\xi_\mathrm{iso}=\mathrm{Tr}(\xi)/3`$.

In a common gauge at the origin, differentiating $A^2/2$ twice gives $`(r^2\delta_{xy}-r_x r_y)/4`$. Define $`R_{xy}=\mathrm{Tr}(P\langle r_xr_y\rangle)`$. Then $`\xi^\mathrm{explicit}=(R-I\,\mathrm{Tr}R)/4`$. The response part is obtained by contracting the field gradients with the imaginary rotations from Chapter 25. The next cell rebuilds those rotations in a dense virtual–occupied basis.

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

n2 = closed("N 0 0 -.54885; N 0 0 .54885","cc-pvdz")
ring = closed(benzene(),"sto-3g")
for mol in (n2,ring):
    print(mol.mol.basis,"AO count",mol.mol.nao,"occupied",mol.mol.nelectron//2)
```

```text
cc-pvdz AO count 28 occupied 7
sto-3g AO count 36 occupied 21
```

## 2 · Differentiate a stationary energy

Write the RHF energy as $`\mathrm{Tr}(Ph)+\tfrac12\mathrm{Tr}[P(J-K/2)]`$. To enforce $`O^\dagger S O=I`$ subtract $`2\,\mathrm{Tr}[\epsilon_o(O^\dagger S O-I)]`$ before differentiating. Stationarity removes coefficient derivatives from the first derivative. The second derivative contains a fixed-coefficient part

```math
E^{[2]}_{xy}=\mathrm{Tr}(P h_{xy})+
\tfrac12\mathrm{Tr}[P(J_{xy}-K_{xy}/2)]-\mathrm{Tr}(W S_{xy}),
\qquad W=2O\epsilon_o O^T .
```

Here all integral derivatives include the London phases. For the one-electron term, `rr_origj` gives the ket-centered moment. Differentiating a phase once and the angular momentum term once produces the symmetrized `grjxp` term. Two phase derivatives give `ggkin`, `ggnuc` and `ggovlp`. For the electron repulsion integral, differentiating the same pair twice gives `gg1`. The two positions give identical Coulomb contractions. One derivative on each pair gives `g1g2` with a factor two by the product rule. Its Coulomb term vanishes by antisymmetry. This leaves coefficients $1,-1/4,-1/4,-1/2$ on the four contractions below.

The remaining derivative differentiates the stationarity variables once. For the real arrays after removing factors of $i$, set $`b^x_{pi}=f^x_{pi}-s^x_{pi}\epsilon_i`$. Differentiating the two sides of the occupied projector gives a factor two in addition to double occupancy. Differentiating the multiplier contributes the overlap term

```math
E^\mathrm{relax}_{xy}=4\sum_{pi}b^x_{pi}U^y_{pi}
-2\sum_{ji}s^x_{ji}\epsilon^y_{ji}.
```

The occupied block of the differentiated eigenproblem supplies $`\epsilon^y`$. A common gauge sets the overlap terms to zero. The separate pieces depend on the orbital convention. Apply the energy sign to both before adding them.

```python
def magnetic_curvature(mf,origin=None):
    """Fixed-coefficient and relaxed contributions to minus the RHF energy Hessian."""
    from pyscf.scf import jk
    m,P = mf.mol,mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    W = 2*(O*mf.mo_energy[mf.mo_occ>0])@O.T
    def trace(a,d=P):
        return np.einsum("xpq,qp->x",a,d).reshape(3,3)
    def one(name,d=P):
        return trace(m.intor("int1e_"+name,comp=9),d)
    if origin is None:
        R = one("rr_origj")
    else:
        with m.with_common_origin(np.asarray(origin,dtype=float)):
            R = one("rr")
    explicit = (np.eye(3)*np.trace(R)-R)/4
    if origin is None:
        cross = one("grjxp")
        explicit += (cross+cross.T)/2+one("ggkin")+one("ggnuc")-one("ggovlp",W)
        scripts = ["ijkl,ji->s1kl","ijkl,jk->s1il","ijkl,li->s1kj"]
        J,K,L = jk.get_jk(m,[P]*3,scripts,intor="int2e_gg1",aosym="s1",comp=9)
        mix = jk.get_jk(m,P,scripts[1],intor="int2e_g1g2",aosym="aa4",comp=9)
        explicit += trace(J-.25*(K+L)-.5*mix)
    U,E,b,s = magnetic_response(mf,origin)
    relax = 4*np.einsum("xpi,ypi->xy",b,U)-2*np.einsum("xji,yji->xy",s[:,:E.shape[1]],E)
    return -explicit,-relax

def susceptibility(xi):
    """Magnetizability in J/T² per molecule and molar SI susceptibility in m³/mol."""
    from scipy import constants as c
    B0 = c.hbar/(c.e*c.physical_constants["Bohr radius"][0]**2)
    molecular = np.asarray(xi)*c.physical_constants["Hartree energy"][0]/B0**2
    return molecular,c.mu_0*c.Avogadro*molecular

refs = {"N₂":[-1.80381431,-1.80381431,-3.76973882],
        "Benzene":[-7.32742179,-7.32742179,-24.9314463]}
tensors = {}
for name,f in [("N₂",n2),("Benzene",ring)]:
    fixed,relaxed = magnetic_curvature(f)
    X = fixed+relaxed
    tensors[name] = X
    print(name,"fixed and response diagonals / au",fixed.diagonal(),relaxed.diagonal())
    check(X,X.T,1e-6)
    check(X,np.diag(refs[name]),3e-5)
    print("principal magnetizabilities / au",np.linalg.eigvalsh(X))
    print("parallel minus perpendicular",X[2,2]-X[0,0])
```

```text
N₂ fixed and response diagonals / au [-4.0255538 -4.0255538 -3.7697388] [2.2217395 2.2217395 0.       ]
principal magnetizabilities / au [-3.7697388 -1.8038143 -1.8038143]
parallel minus perpendicular -1.9659245184251581
```

```text
Benzene fixed and response diagonals / au [-11.3845051 -11.3845051  22.2562013] [  4.0570834   4.0570834 -47.1876476]
principal magnetizabilities / au [-24.9314463  -7.3274218  -7.3274218]
parallel minus perpendicular -17.604024462865276
```

**Reference provenance.** The two regression diagonals were computed separately with the iterative RHF GIAO `Magnetizability(f).kernel()` in [PySCF Properties](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/magnetizability/rhf.py), using the same atoms, basis and PySCF version. Its implementation is marked under testing. This checks the algebra and dense solve with shared integral infrastructure. Benzene's minimal basis keeps the derivative calculation accessible. The two entries should not be used to infer a quantitative trend across basis sets.

## 3 · Independent finite-field check in a common gauge

For a field along $x$ use $`h(t)=h_0+it f_x+t^2(y^2+z^2)/8`$. This matrix is Hermitian because $`f_x`$ is real skew. Reoptimize complex orbitals at each field. Use a fixed common origin throughout this check. The GIAO branch has extra overlap and two-electron derivatives and would require a different finite-field implementation.

```python
zero = np.zeros(3)
fixed,relaxed = magnetic_curvature(n2,zero)
fx = magnetic_drive(n2,zero)[0][0]
rr = n2.mol.intor("int1e_rr",comp=9)
def field_energy(t):
    h = n2.get_hcore()+1j*t*fx+(t*t/8)*(rr[4]+rr[8])
    check(h,h.conj().T)
    f = portable(scf.RHF(n2.mol))
    f.get_hcore = lambda *args: h
    f.conv_tol,f.conv_tol_grad = 1e-13,1e-9
    f.kernel(dm0=n2.make_rdm1().astype(complex))
    assert f.converged
    return f.e_tot
for t in (.002,.001):
    plus,minus = field_energy(t),field_energy(-t)
    check(plus,minus,1e-9)
    fd = -(plus+minus-2*n2.e_tot)/t**2
    print("field, finite difference, common-gauge response",t,fd,(fixed+relaxed)[0,0])
    check(fd,(fixed+relaxed)[0,0],5e-4)
```

```text
field, finite difference, common-gauge response 0.002 -2.826276769951619 -2.82624874437792
field, finite difference, common-gauge response 0.001 -2.8262560363145894 -2.82624874437792
```

## 4 · Convert molecule to mole

The atomic unit of flux density is $`B_0=\hbar/(ea_0^2)`$. The molecular SI coefficient multiplying field squared is $`\xi_\mathrm{SI}=\xi_\mathrm{au} E_h/B_0^2`$. For a dilute, noninteracting sample $`B\simeq\mu_0 H`$ and $M=N m$ for number density $N$. Thus $`M/H=N\mu_0\xi_\mathrm{SI}`$ and the molar susceptibility is $`\chi_m=\mu_0 N_A\xi_\mathrm{SI}`$. Number density is absent from the molar quantity. Bulk susceptibility also depends on concentration, interactions and sample conditions.

```python
for name,X in tensors.items():
    molecule,molar = susceptibility(X)
    print(name,"isotropic J/T² per molecule",np.trace(molecule)/3,
          "m³/mol",np.trace(molar)/3)
    check(np.trace(X)/3,np.mean(np.linalg.eigvalsh(X)))
```

```text
N₂ isotropic J/T² per molecule -1.9405025410352442e-28 m³/mol -1.468503487065627e-10
Benzene isotropic J/T² per molecule -1.0412562039124588e-27 m³/mol -7.879857583481469e-10
```

## 5 · Rotate the field in the xz plane

Set $`n=(\sin\theta,0,\cos\theta)`$ with zero angle along the N–N bond or the benzene normal. In these axes symmetry gives $`\xi(\theta)=\xi_\parallel\cos^2\theta+\xi_\perp\sin^2\theta`$. The left panel keeps the physical orientation labels. Sorting eigenvalues alone would lose the parallel axis.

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

def tensor_view(system="Benzene",angle=30):
    X = tensors[system]
    grid = np.arange(181)
    directions = np.stack([np.sin(np.deg2rad(grid)),grid*0.,np.cos(np.deg2rad(grid))],axis=1)
    curve = np.einsum("ti,ij,tj->t",directions,X,directions)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained")
    a.bar(["x","y","z"],np.diag(X),color=[teal,teal,ink],width=.6)
    a.set(title=system+"   ·   principal axes",ylabel="Magnetizability / au")
    b.plot(grid,curve,color=ink,lw=2)
    b.scatter(angle,curve[angle],color=coral,s=60,zorder=3)
    b.set(xlabel="Angle from z / degrees",ylabel="Projected response / au",
          title=f"Along the field   ·   {curve[angle]:.3f} au")
    show(fig)
tensor_view()
```

![Principal magnetizabilities and field direction response of benzene](figures/26-magnetizability-1.png)

At which angle is the diamagnetic energy penalty smallest? Use the minus sign in section 1 before answering.

```python
_ = widgets.interact(tensor_view,system=["Benzene","N₂"],angle=(0,180,1))
```

**Exercise.** Verify that the spherical average requires a $`\sin\theta`$ integration weight. Compare the resulting isotropic value with the simple unweighted mean over the plotted angle. Then repeat N₂ in a larger basis before using a literature benchmark.

**Read further.** [Benchmarking Magnetizabilities with Recent Density Functionals](https://doi.org/10.1021/acs.jctc.0c01190) discusses basis and method sensitivity. Compare [PySCF integral contractions](https://pyscf.org/_modules/pyscf/scf/jk.html) with the [RHF reference implementation](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/magnetizability/rhf.py).

[25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [27 · Absolute nuclear shielding](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/27-nuclear-shielding.md)
