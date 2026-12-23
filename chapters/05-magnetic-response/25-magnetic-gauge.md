# 25 · Magnetic perturbations and gauge origin

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/25-magnetic-gauge.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/25-magnetic-gauge.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [04 · Rotate the molecule or move the origin?](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/04-frames-and-origins.md) · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

**Can moving an imaginary point change the predicted spectrum of a fixed molecule?** Choose the same uniform magnetic field in two vector potentials. In a finite atomic orbital basis the calculated answer can change dramatically. We will follow the missing phase into the overlap, Fock matrix and orbital response, then test it on the oxygen of water and a carbon of benzene.

## 1 · Expand the Hamiltonian before choosing a basis

Use atomic units, electron charge $-1$, fixed nuclei and a closed-shell orbital Hamiltonian. Set $`\mathbf u=\mathbf r-\mathbf G`$ and $`\mathbf A_G=\mathbf B\times\mathbf u/2`$. Its curl is $`\mathbf B`$ and divergence vanishes. With $`\mathbf p=-i\nabla`$, the kinetic energy is

```math
\tfrac12(\mathbf p+\mathbf A_G)^2
=\tfrac12p^2+\tfrac12\mathbf B\cdot(\mathbf u\times\mathbf p)
+\tfrac18[B^2u^2-(\mathbf B\cdot\mathbf u)^2].
```

The linear operator is imaginary in real AOs. It mixes states and produces the orbital paramagnetic contribution. The quadratic term gives an explicit diamagnetic curvature. For a nondegenerate ground state, expanding the perturbed state in eigenstates and enforcing first-order normalization gives

```math
E_{xy}=\langle0|H_{xy}|0\rangle+
2\,\mathrm{Re}\sum_{n\ne0}\frac{\langle0|H_x|n\rangle\langle n|H_y|0\rangle}{E_0-E_n}.
```

For $x=y$ the first term is nonnegative and the second nonpositive. Magnetizability uses **minus** this curvature. In a field-dependent basis the separation also contains basis derivatives. Only the total should be compared across gauges.

## 2 · Why a London orbital works

Move the origin to $G+d$. Then $`A_{G+d}=A_G+\nabla f`$ with $`f=-(B\times d)\cdot r/2`$. Apply $p$ to $`e^{-if}\psi`$ by the product rule. The extra $`-\nabla f`$ cancels the change in $A$. A finite set of ordinary Gaussian orbitals generally cannot represent that phase exactly. Put it on each AO centered on $`R_\mu`$ instead.

```math
\chi_\mu^B(r)=\exp[-\tfrac i2(B\times(R_\mu-G))\cdot r]\,\chi_\mu(r).
```

Every London orbital now gains the same phase on shifting $G$. In a bra–ket product the common factor cancels, leaving center differences. This is the gauge-including atomic orbital (GIAO) construction. Test the cancellation pointwise with two AO centers. Coordinates passed to the phase are in bohr, fields in atomic units.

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

def phase(B,center,G,r):
    return np.exp(-.5j*np.dot(np.cross(B,center-G),r))
B = np.array([.14,-.21,.07])
r = np.array([.45,.23,1.06])
d = np.array([2.,-.3,1.])
centers = closed(water()).mol.atom_coords()
def products(G):
    w = np.array([phase(B,R,G,r) for R in centers])
    return w.conj()[:,None]*w
check(products(np.zeros(3)),products(d))
print("pair phases\n",products(d))
```

```text
pair phases
 [[1.       +0.j        0.9949497-0.1003751j 0.9711349+0.2385309j]
 [0.9949497+0.1003751j 1.       -0.j        0.9422878+0.334804j ]
 [0.9711349-0.2385309j 0.9422878-0.334804j  1.       -0.j       ]]
```

## 3 · Solve the imaginary coupled equations

Let $C$ be the real canonical orbital matrix, $O$ its doubly occupied columns and $V$ its virtual columns. For one field component strip the imaginary unit from derivatives, writing $O'=iCU$, $S'=is$ and $`F'_\mathrm{partial}=if`$ in AO notation for the last two objects. Project $s,f$ as $C^TsO,C^TfO$ below. Differentiate $`O^\dagger S O=I`$ to get $`U_{oo}-U_{oo}^T=-s_{oo}`$. Choose $`U_{oo}=-s_{oo}/2`$. The density derivative divided by $i$ is

```math
P_1=2[CUO^T-OU^TC^T].
```

Its skew symmetry eliminates the induced Coulomb potential. Exchange survives. Differentiating $`FO=SO\epsilon_o`$ and projecting gives

```math
(\epsilon_a-\epsilon_i)U_{ai}+f_{ai}-s_{ai}\epsilon_i
-\tfrac12[V^TK(P_1)O]_{ai}=0 .
```

Move the known occupied response to the right. Inserting the virtual part of $`P_1`$ yields the matrix in virtual-major order

```math
L^-_{ai,bj}=(\epsilon_a-\epsilon_i)\delta_{ab}\delta_{ij}-(ab|ij)+(aj|ib).
```

Compare the exchange sign with the real electric perturbation in Chapter 14. The helper also accepts a symmetric spin perturbation for Chapter 29. The partial magnetic Fock derivative includes the kinetic and nuclear phase derivatives and the two-electron integral derivative at **fixed** density. In `int2e_ig1` only the first pair is differentiated. The second pair supplies the transposed exchange partner. The induced exchange above then accounts for the change in density.

For the common origin only the angular momentum term remains in the partial derivative and $s=0$. The GIAO branch uses Libcint derivative integrals. Code materializes three fourth-rank arrays for clarity, so keep these examples small.

```python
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

f = closed(water())
for origin in (np.zeros(3),None):
    U,E,b,s = magnetic_response(f,origin)
    n = E.shape[1]
    check(U[:,:n]-U[:,:n].swapaxes(1,2)+s[:,:n],0.)
    check(E+E.swapaxes(1,2),0.,1e-7)
    print("London" if origin is None else "Common","overlap and orbital norms",
          np.linalg.norm(s),np.linalg.norm(U))
```

```text
Common overlap and orbital norms 0.0 0.5120988078380282
London overlap and orbital norms 2.340888370919149 0.3900845949669235
```

## 4 · Measure the effect with a local magnetic probe

Use the isotropic shielding $`\mathrm{Tr}(\sigma_A)/3`$ in ppm as the probe. This is the mixed energy derivative with the applied field and a nuclear magnetic moment. Chapter 27 derives the explicit and response contractions below. Here keep the probe on atom zero and vary only the gauge. `None` selects London orbitals. In that representation the arbitrary common origin has already canceled analytically.

In the table, shift all nuclei by $d$ in bohr but leave the gauge fixed, then shift the gauge along with the molecule. PySCF accepts the input structures here in ångström. Convert the translation before moving the atoms. The GIAO translation test recomputes the wavefunction from scratch.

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

from pyscf.data.nist import BOHR
def probe(f,origin=None):
    tensor = shielding_terms(f,[0],origin).sum(axis=0)[0]
    return np.trace(tensor)/3
cache = {}
for label,atoms,bases in [("Water",water(),["sto-3g","6-31g","cc-pvdz"]),
                          ("Benzene",benzene(),["sto-3g"])]:
    for basis in bases:
        f = closed(atoms,basis)
        moved = closed(translated(atoms,d*BOHR),basis)
        zero = np.zeros(3)
        common = probe(f,zero)
        displaced = probe(moved,zero)
        check(displaced,probe(f,-d),2e-4)
        check(common,probe(moved,d),2e-4)
        london = probe(f)
        check(london,probe(moved),2e-4)
        with f.mol.with_common_origin(d):
            check(probe(f),london,2e-4)
        print(label,basis,"fixed, translated, London / ppm",
              np.round([common,displaced,london],5))
        cache[label] = f,london
```

```text
Water sto-3g fixed, translated, London / ppm [172.34823 165.40831 366.02969]
```

```text
Water 6-31g fixed, translated, London / ppm [268.45755 255.41828 327.16932]
```

```text
Water cc-pvdz fixed, translated, London / ppm [293.70323 274.98118 347.95962]
```

```text
Benzene sto-3g fixed, translated, London / ppm [138.07062  88.01369 121.93079]
```

## 5 · Follow a continuous gauge path

At fixed geometry the common-origin one-field operator is affine in the origin. So are its linear response and the mixed shielding derivative. Interpolate from two solves, then test a third point. Move along an oblique axis so the change is visible at both probes. A symmetry center can hide origin error along particular directions.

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

direction = np.array([.8,0.,.6])
lines = {}
for label,(f,london) in cache.items():
    base = probe(f,np.zeros(3))
    slope = probe(f,direction)-base
    check(probe(f,-2*direction),base-2*slope,1e-4)
    lines[label] = base,slope,london

def gauge_view(system="Water",offset=2):
    base,slope,london = lines[system]
    x = np.linspace(-5,5,101)
    fig,a = plt.subplots(figsize=(8,3.8),layout="constrained")
    a.plot(x,base+x*slope,color=coral,label="Common origin")
    a.axhline(london,color=teal,lw=2,label="London orbitals")
    a.axvline(offset,color="0.7",ls=":")
    a.scatter([offset]*2,[base+offset*slope,london],color=[coral,teal],s=55,zorder=4)
    a.set(xlabel="Origin displacement / bohr",ylabel="Isotropic shielding / ppm",
          title=f"{system}   ·   {cache[system][0].mol.basis}   ·   atom 0")
    a.legend(frameon=False)
    show(fig)
gauge_view()
```

![Change in water shielding as the common gauge origin moves, with the London result for comparison](figures/25-magnetic-gauge-1.png)

Try a point where the two lines meet. Agreement there alone cannot establish gauge independence.

```python
_ = widgets.interact(gauge_view,system=list(lines),offset=(-5,5,.25))
```

**Exercise.** Put the probe on hydrogen and repeat the three basis calculations. Rank the changes due to basis size separately from the changes due to origin. Increasing the basis need not decrease every component error monotonically.

**Source tour.** Compare the construction with [Wolinski, Hinton and Pulay on GIAO shielding](https://doi.org/10.1021/ja00179a005), [PySCF Properties RHF magnetic integrals and iterative solve](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/nmr/rhf.py) and [PySCF moving-overlap CPHF](https://pyscf.org/_modules/pyscf/scf/cphf.html). The dense solve here reconstructs the response matrix directly. No properties plug-in is required.

[24 · Anharmonicity and resonances](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/24-anharmonicity-and-resonances.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [26 · Magnetizability tensors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/26-magnetizability.md)
