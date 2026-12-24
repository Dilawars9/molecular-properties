# 47 · Absorption, emission and excited-state absorption

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/47-absorption-and-emission.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/47-absorption-and-emission.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [43 · Transition moments and oscillator strengths](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [46 · Excited-state permanent dipoles](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md)

The photon absorbed by a molecule, the photon emitted after relaxation and a photon absorbed by an already excited molecule can have three different energies. Build each gap from its two endpoints. We will calculate the electronic part of all three, connect one to a published excited-state absorption result and convert a spectrum from eV to nm.

## 1 · Two surfaces, four energies

Call the ground and first excited electronic surfaces $`E_0(R)`$ and $`E_1(R)`$. Use their respective relaxed geometries $`R_g,R_e`$. The light–matter interaction is fast relative to nuclear motion. A vertical arrow holds geometry fixed. An adiabatic comparison uses a different geometry for each state.

```math
A=E_1(R_g)-E_0(R_g),\qquad M=E_1(R_e)-E_0(R_e),
\qquad D=E_1(R_e)-E_0(R_g).
```

Add and subtract the energy at the relaxed endpoint on each surface. With $`\lambda_e=E_1(R_g)-E_1(R_e)`$ and $`\lambda_g=E_0(R_e)-E_0(R_g)`$,

```math
A=D+\lambda_e,\qquad M=D-\lambda_g,\qquad A-M=\lambda_e+\lambda_g.
```

This last difference is a model vertical Stokes shift. Experimental peak positions also depend on vibrational structure, environment and relaxation pathways.

**A root-selection trap.** An iterative coumarin trial located a stationary structure on a higher root. At that structure the full matrix contained another singlet about 0.53 eV lower. We repeated the relaxation with full diagonalization. The endpoint check below compares two independent constructions of the CIS matrix, one during gradient optimization and one from transformed integrals here.

Use a planar and a puckered structure for formaldehyde and two planar structures of parent coumarin. Both pairs were relaxed with RHF and singlet CIS gradients. The [surface archive](https://github.com/Dilawars9/molecular-properties/tree/main/molecules/excited) gives the numerical diagnostics. Coordinates below are **bohr**. Coumarin uses STO-3G to keep repeated calculations practical. Its restricted virtual space severely limits spectroscopy. We use it to test the energy cycle, without assuming a particular experimental fluorescent state.

**State convention.** The supplied wavefunctions use real orbitals and amplitudes. Cross-frame overlaps and transition contractions reject complex or nonfinite data. A calculation with complex spinors requires a consistent bra and ket convention.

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


def closed(atoms,basis="6-31g",charge=0):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,charge=charge,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f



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

def pair_vectors(occupied, virtual, operators):
    """One column per real AO operator, flattened in i,a order."""
    block = np.einsum("pi,xpq,qa->iax",occupied,operators,virtual,optimize=True)
    return block.reshape(-1,len(operators))

def optical_blocks(mf):
    """All-electron real singlet TDHF matrices and position pairs, index i*nv+a."""
    from pyscf import ao2mo, scf
    if not isinstance(mf,scf.hf.RHF) or hasattr(mf,"xc") or mf.mol.has_ecp():
        raise ValueError("Use a real all-electron RHF reference")
    O,V,gaps = orbital_space(mf)
    no,nv = gaps.shape
    J = ao2mo.general(mf.mol,(O,V,O,V),compact=False).reshape(no,nv,no,nv)
    K = ao2mo.general(mf.mol,(O,O,V,V),compact=False).reshape(no,no,nv,nv)
    n = gaps.size
    A = np.diag(gaps.ravel())+(2*J-K.transpose(0,2,1,3)).reshape(n,n)
    B = (2*J-J.transpose(2,1,0,3)).reshape(n,n)
    return A,B,pair_vectors(O,V,mf.mol.intor("int1e_r",comp=3))

def singlet_lines(energies,P,pairs):
    """Real singlet transition dipoles and isotropic length oscillator strengths."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (energies,P,pairs)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    mu = -np.sqrt(2)*P.T@pairs
    return mu,(2./3)*np.asarray(energies)*np.sum(mu**2,axis=1)

from scipy.constants import physical_constants
ev = physical_constants["Hartree energy in eV"][0]
def cis(f):
    A,_,d = optical_blocks(f)
    O,V,_ = orbital_space(f)
    w,Z = eigh(A,driver="evd")
    assert w[0]>0
    mu,strength = singlet_lines(w,Z,d)
    return O,V,w,Z.T.reshape(-1,O.shape[1],V.shape[1]),mu,strength


def cis_operator(X,Y,oo,vv):
    """Excited-to-excited one-body matrix element minus the ground scalar times overlap."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (X,Y,oo,vv)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    return np.sum(X*(Y@vv.T-oo.T@Y))

def cis_overlaps(left,right,S):
    """Exact real closed-shell singlet CIS overlaps across two orbital frames."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (*left,*right,S)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    O,V,X = left
    U,W,Y = right
    M,A,B = O.T@S@U,V.T@S@U,O.T@S@W
    singular = np.linalg.svd(M,compute_uv=False)
    if singular[-1]<1.e-8:
        raise ValueError("Use direct determinant overlaps for singular occupied blocks")
    N = np.linalg.solve(M,np.eye(len(M)))
    L,R = A@N,N@B
    D = V.T@S@W-L@B
    direct = np.einsum("kia,ji,ab,ljb->kl",X,N,D,Y,optimize=True)
    return np.prod(singular)**2*(direct+2*np.outer(np.einsum("kia,ai->k",X,L),
                                                  np.einsum("ljb,jb->l",Y,R)))

form_symbols = ['C', 'O', 'H', 'H']
form0 = np.array([
    [-0.0, 0.0, 0.008057099197],
    [0.0, -0.0, 2.246161399671],
    [1.746594797509, 0.0, -1.089314726943],
    [-1.746594797509, -0.0, -1.089314726943],
])
form1 = np.array([
    [0.0, 0.055522929159, -0.111685949719],
    [-0.0, 0.001527210567, 2.264744309102],
    [1.75360830927, 0.571474930137, -1.0387346572],
    [-1.75360830927, 0.571474930137, -1.0387346572],
])
nu0 = np.array([1335.52382766, 1382.78770169, 1679.74166621, 2030.93336265, 3157.59551734, 3230.13516503])
nu1 = np.array([561.58681899, 993.56733912, 1438.66707637, 1663.49793214, 3207.39676099, 3298.54161359])


coumarin_symbols = ['O', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'C', 'O', 'H', 'H', 'H', 'H', 'H', 'H']
coumarin0 = np.array([
    [-6.382853371884, 3.366062310288, 0.0],
    [-4.569764297303, 1.945433159622, -0.0],
    [-4.725758837756, -0.891124984656, 0.0],
    [-2.672976626778, -2.309474568222, -0.0],
    [-0.155860905732, -1.121389444379, 0.0],
    [2.098287926705, -2.503062732657, 0.0],
    [4.401455161586, -1.293965293267, 0.0],
    [4.498188625359, 1.343443336281, 0.0],
    [2.306206324944, 2.745902492317, -0.0],
    [-0.036905647711, 1.514087334606, 0.0],
    [-2.157705524055, 3.065392725471, -0.0],
    [-6.618031866969, -1.662210202144, -0.0],
    [-2.778569911448, -4.356159661928, -0.0],
    [2.003423181558, -4.547983251905, 0.0],
    [6.133645384808, -2.379178249806, 0.0],
    [6.310941630325, 2.294586297599, -0.0],
    [2.346278754378, 4.789640732782, -0.0],
])
coumarin1 = np.array([
    [-6.464670416711, 3.368502863596, 0.0],
    [-4.491243348798, 1.841096497512, -0.0],
    [-4.73297121861, -0.882162387288, -0.0],
    [-2.680363730156, -2.330087200267, 0.0],
    [-0.165306219236, -1.119510692013, -0.0],
    [2.082222032611, -2.488212519738, -0.0],
    [4.404221861196, -1.282114398623, 0.0],
    [4.515999642285, 1.336352221237, 0.0],
    [2.310339832334, 2.74599895656, -0.0],
    [-0.019573768558, 1.529456125216, 0.0],
    [-2.139012510507, 3.134535492371, 0.0],
    [-6.630542147709, -1.648778703901, -0.0],
    [-2.793155055065, -4.368024030281, 0.0],
    [1.990694267298, -4.532257829249, 0.0],
    [6.126707982994, -2.383297899498, 0.0],
    [6.326694860302, 2.289032814617, 0.0],
    [2.359957936398, 4.789470689755, -0.0],
])


inputs = {"Formaldehyde":(form_symbols,form0,form1,"6-31g*"),
          "Coumarin":(coumarin_symbols,coumarin0,coumarin1,"sto-3g")}
```

## 2 · A different initial state changes the operator

Let $X$ label the populated excited state and $Y$ an orthogonal higher CIS state. The nuclear and closed-shell contributions vanish with their overlap. A one-body matrix element between two substitutions is nonzero when either the hole or the particle matches. The particle term adds an electron, the hole term subtracts one. For the electronic dipole

```math
\mu_{XY,u}=-\sum_{iab}X_{ia}Y_{ib}(r_u)_{ab}
+\sum_{ija}X_{ia}Y_{ja}(r_u)_{ji}.
```

This contracts **two** sets of amplitudes and diagonal orbital blocks. The ground-to-excited moment uses one set and the occupied–virtual block. For excited-state absorption (ESA) the energy multiplier is also different,

```math
f_{1j}=\frac{2}{3}(\omega_j-\omega_1)\sum_u |\mu_{1j,u}|^2 .
```

Here $`\omega_j`$ is relative to the ground state at the same geometry. Verify the matrix element in both directions. Multiplying by the positive absorption gap gives a nonnegative upward strength. For emission the downward energy change has opposite sign. A spontaneous rate depends on the positive photon energy cubed times the squared moment.

```python
def spectrum(symbols,R,basis):
    atoms = list(zip(symbols,R*lib.param.BOHR))
    f = closed(atoms,basis)
    O,V,w,X,mu,s = cis(f)
    assert w[1]-w[0]>1e-5
    r = f.mol.intor("int1e_r")
    blocks = [(O.T@u@O,V.T@u@V) for u in r]
    def moment(x,y):
        return np.array([-cis_operator(x,y,o,v) for o,v in blocks])
    m = np.array([moment(X[0],y) for y in X[1:11]])
    check(m,[moment(y,X[0]) for y in X[1:11]])
    dw = w[1:11]-w[0]
    esa = 2*dw*np.sum(m*m,axis=1)/3
    return dict(E=np.array([f.e_tot,f.e_tot+w[0]]),w=w[:11],s=s[:11],dw=dw,esa=esa,
                frame=(O,V,X[:4]),mol=f.mol)
```

## 3 · Test the state label along a path

Sample five points at $`R(t)=(1-t)R_g+t R_e`$. This is a geometric interpolation. Its parameter has no time units. The AO basis moves with the atoms, so evaluate a cross-geometry overlap $`S_{\mu\nu}^{LR}=\langle\chi_\mu(R_L)|\chi_\nu(R_R)\rangle`$. Apply Chapter 46's determinant formula. Compare the first state with four nearby candidates. A smooth energy alone could hide a switch.

```python
paths = {}
t = np.linspace(0,1,5)
for name,(symbols,start,end,basis) in inputs.items():
    rows = []
    for x in t:
        row = spectrum(symbols,(1-x)*start+x*end,basis)
        if rows:
            prev = rows[-1]
            S = gto.intor_cross("int1e_ovlp",prev["mol"],row["mol"])
            overlaps = abs(cis_overlaps(prev["frame"],row["frame"],S)[0])
            print(name,x,"overlaps",overlaps)
            assert overlaps.argmax()==0 and overlaps[0]>.7
        rows.append(row)
    paths[name] = rows
```

```text
Formaldehyde 0.25 overlaps [0.9805628 0.        0.        0.0009801]
Formaldehyde 0.5 overlaps [0.9806869 0.        0.        0.0155818]
Formaldehyde 0.75 overlaps [0.9808007 0.        0.        0.0135804]
```

```text
Formaldehyde 1.0 overlaps [0.9809053 0.        0.        0.0104217]
```

```text
Coumarin 0.25 overlaps [0.9690825 0.        0.        0.       ]
```

```text
Coumarin 0.5 overlaps [0.9691671 0.        0.        0.       ]
```

```text
Coumarin 0.75 overlaps [0.9692228 0.        0.        0.       ]
```

```text
Coumarin 1.0 overlaps [0.969258  0.        0.        0.0046678]
```

### Close the cycle and locate the origin

The lowest vibrational levels lie above their electronic minima. With harmonic frequencies in inverse centimetres, $`E_{00}=D+\frac{hc}{2}\sum_i(\tilde\nu_{e,i}-\tilde\nu_{g,i})`$. Include all six vibrations of formaldehyde. No coumarin Hessian was assumed.

```python
from scipy import constants as c
hc = c.h*c.c/c.e*1.e9
for name,rows in paths.items():
    g0,g1 = rows[0]["E"]*ev
    e0,e1 = rows[-1]["E"]*ev
    A,M = rows[0]["w"][0]*ev,rows[-1]["w"][0]*ev
    stationary = {"Formaldehyde":[-113.865685263,-113.698816388],
                  "Coumarin":[-487.798817697,-487.638254520]}
    check([g0/ev,e1/ev],stationary[name],2.e-7)
    D,lg,le = e1-g0,e0-g0,g1-e1
    check([A,M,A-M],[D+le,D-lg,le+lg])
    assert min(le,lg)>0
    print(name,"ground and excited total energies / hartree",rows[0]["E"],rows[-1]["E"])
    print("absorption, emission, adiabatic / eV",A,M,D,"relaxation g,e / eV",lg,le)
    print("vertical wavelengths / nm",hc/A,hc/M,"line strengths",rows[0]["s"][0],rows[-1]["s"][0])
    if name=="Formaldehyde":
        correction = .5*hc*1.e-7*np.sum(nu1-nu0)
        print("ZPE difference / eV",correction,"0–0 / eV",D+correction)
```

```text
Formaldehyde ground and excited total energies / hartree [-113.8656853 -113.6897245] [-113.8447789 -113.6988164]
absorption, emission, adiabatic / eV 4.788136559471567 3.971842919073799 4.540733419524258 relaxation g,e / eV 0.5688905004503795 0.247403139947437
vertical wavelengths / nm 258.940397570623 312.1578596117098 line strengths 1.4156713737604552e-30 0.0008260810535633042
ZPE difference / eV -0.10250143773461474 0–0 / eV 4.438231981789643
Coumarin ground and excited total energies / hartree [-487.7988177 -487.6173874] [-487.7787991 -487.6382545]
absorption, emission, adiabatic / eV 4.936970095056872 3.8244134900446025 4.369146618690138 relaxation g,e / eV 0.5447331286450208 0.5678234763672663
vertical wavelengths / nm 251.1341896871911 324.1914054428102 line strengths 0.00036277087284151163 0.00017459548797420634
```

## 4 · Read an independent ESA table

[Širůček et al., Table 5](https://arxiv.org/pdf/2501.17114#page=7) list CC3/dAVTZ formaldehyde transitions. Read the valence $`1A_2`$ initial state and the Rydberg $`1B_2`$ final state. The two tabulated ground-relative energies already determine the ESA photon energy. The imported oscillator strength supplies independent matrix-element information. Compare with the **range** of calculated lines below. Assigning states by energy proximity alone would be unsafe, particularly with no diffuse functions in 6-31G*.

```python
literature = dict(initial=3.968,final=7.173,gap=3.205,length=.019,velocity=.020,mixed=.020)
check(literature["final"]-literature["initial"],literature["gap"])
print("reference nm",hc/literature["gap"],"length moment / au",
      np.sqrt(1.5*literature["length"]*ev/literature["gap"]))
row = paths["Formaldehyde"][0]
print("target root, ground gap / eV, ESA gap / eV, ground f, ESA f")
print(np.c_[np.arange(2,12),ev*row["w"][1:],ev*row["dw"],row["s"][1:],row["esa"]])
```

```text
reference nm 386.84617295850313 length moment / au 0.49190784241794755
target root, ground gap / eV, ESA gap / eV, ground f, ESA f
[[ 2.        10.2572607  5.4691242  0.0013103  0.0004243]
 [ 3.        10.6067728  5.8186362  0.2084312  0.       ]
 [ 4.        11.7393813  6.9512447  0.3576982  0.0000396]
 [ 5.        12.0058561  7.2177195  0.         0.2369982]
 [ 6.        13.2309234  8.4427868  0.020555   0.0224051]
 [ 7.        14.4408098  9.6526732  0.0021995  0.0011201]
 [ 8.        14.5960756  9.807939   0.6713901  0.       ]
 [ 9.        15.9552864 11.1671499  0.         0.000796 ]
 [10.        16.0879425 11.2998059  0.0779871  0.0073431]
 [11.        17.8262663 13.0381297  0.1580857  0.       ]]
```

## 5 · Change the horizontal axis without changing area

Broaden sticks with a Gaussian normalized per eV. For $`\lambda=hc/E`$ the derivative is negative and its magnitude is $`hc/\lambda^2`$. Reversing the array yields increasing wavelength. The spectral density becomes

```math
I_\lambda(\lambda)=I_E(hc/\lambda)\frac{hc}{\lambda^2}.
```

Integrated oscillator strength is preserved. A list of discrete stick areas only needs new positions. Multiplying stick areas by a Jacobian would introduce a spurious weighting.

```python
from scipy.integrate import trapezoid
def broaden(grid,pos,weights,width=.12):
    u = (grid[:,None]-pos)/width
    return np.exp(-.5*u*u)@weights/(width*np.sqrt(2*np.pi))
for name,rows in paths.items():
    pos = ev*rows[0]["w"]
    grid = np.linspace(.1,pos.max()+2,12001)
    y = broaden(grid,pos,rows[0]["s"])
    wavelength = (hc/grid)[::-1]
    density = y[::-1]*hc/wavelength**2
    check(trapezoid(y,grid),sum(rows[0]["s"]))
    check(trapezoid(density,wavelength),sum(rows[0]["s"]),2.e-6)
    print(name,"integrals per eV and per nm",trapezoid(y,grid),trapezoid(density,wavelength))
```

```text
Formaldehyde integrals per eV and per nm 1.497656999468125 1.4976570225484553
Coumarin integrals per eV and per nm 3.1761612530858296 3.176161295088653
```

## 6 · Move the nuclei

Left, the arrow marks the lowest gap at the current geometry. Only the first and final samples give the vertical endpoint definitions above. Right, sticks have different initial populations by construction. They are plotted as two positive line lists on separate axes. A pump–probe difference signal would also require populations, ground-state bleach and stimulated emission.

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

def optical_view(system="Formaldehyde",step=2):
    rows = paths[system]
    curves = (np.stack([r["E"] for r in rows])-rows[0]["E"][0])*ev
    x,row = t[step],rows[step]
    fig,(a,b,cax) = plt.subplots(1,3,figsize=(10.4,3.4),layout="constrained")
    for j,color in enumerate((teal,ink)):
        a.plot(t,curves[:,j],"o-",color=color,label=f"S{j}")
    a.annotate("",(x,curves[step,1]),(x,curves[step,0]),
               arrowprops=dict(arrowstyle="<->",color=coral,lw=2))
    a.set(title=system,xlabel="Geometry fraction",ylabel="Relative energy / eV",xlim=(-.06,1.06))
    a.legend(frameon=False,loc="center left" if step>=2 else "center right")
    for ax,pos,y,title,color in [(b,row["w"],row["s"],"From S0",teal),
                                  (cax,row["dw"],row["esa"],"From S1",coral)]:
        ax.vlines(pos*ev,0,y,color=color,lw=2)
        ax.set(title=title,xlabel="Photon energy / eV",ylabel="Oscillator strength",xlim=(0,ev*pos.max()*1.06))
    show(fig)
optical_view()
```

![Vertical absorption, emission and excited-state absorption at a selected geometry](figures/47-absorption-and-emission-1.png)

A gap can be well defined while its transition moment vanishes. Check the endpoint strengths before calling a gap a fluorescence peak.

```python
_ = widgets.interact(optical_view,system=list(paths),step=(0,4))
```

**Research exercise.** Add diffuse functions on formaldehyde and compute NTOs for candidate Rydberg states. Match symmetries, orbital extent and geometry before comparing to the imported ESA line. Reoptimize both surfaces if the objective is a consistent new adiabatic gap.

- [Širůček et al., JCTC (2025)](https://doi.org/10.1021/acs.jctc.5c00159) · Reference ESA oscillator strengths, gauges and methods.
- [PySCF response source](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) · Ground-state transition routine and the amplitude convention.
- [PySCF gradient source](https://pyscf.org/_modules/pyscf/grad/tdrhf.html) · Relaxing an excited energy surface.

[46 · Excited-state permanent dipoles](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/46-excited-state-dipoles.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [48 · Franck–Condon envelopes and Duschinsky mixing](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md)
