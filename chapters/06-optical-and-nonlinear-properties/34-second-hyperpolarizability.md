# 34 · Second hyperpolarizability and nonlinear optics

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/34-second-hyperpolarizability.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/34-second-hyperpolarizability.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [13 · Stable numerical differentiation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [33 · First hyperpolarizability and second-harmonic generation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md)

**Can you recover a fourth derivative from the last few digits of a molecular energy?** Use H₂ and ethylene to compare three routes to the longitudinal second hyperpolarizability. Then drive the third harmonic and identify what a measured optical quantity would contain beyond the electronic response.

## 1 · Derive the numerical target

Fix the nuclei. Apply a uniform electric field $F$ along the H–H or C=C bond, here z. Both equilibrium models have inversion symmetry. With all indices z and derivatives at zero field,

```math
E(F)=E_0-\tfrac12\alpha F^2-\tfrac1{24}\gamma F^4-\tfrac1{720}\epsilon^{(6)}F^6+\cdots.
```

We define $`\epsilon^{(6)}=-E^{(6)}(0)`$. Twice differentiating and reversing the sign gives $`\alpha(F)=\alpha+\gamma F^2/2+\cdots`$. Thus

```math
\gamma=-E^{(4)}(0)=\alpha''(0),\qquad
\mu(F)=\alpha F+\gamma F^3/6+\cdots .
```

The derivative convention uses $4!$ in an energy fit and $3!$ in a dipole fit. The static coefficient has atomic unit $`e^4a_0^4/E_h^3`$. A negative value can occur at a stable minimum since stability of the linear response does not constrain this fourth derivative to a single sign.

The next cell constructs the reference and displaced RHF states and the frequency-domain recursion from Chapter 33. For longitudinal excitation $r$ is the z position matrix. The shifted one-electron Hamiltonian is $h+Fz$. Include $`-F\sum_A Z_A R_{Az}`$ in the energy, using the same origin.

**Pairing fields.** The even fit averages opposite endpoints. A mismatch leaks a term proportional to the permanent dipole times the field mismatch into the average. Division by the fourth power of the step can amplify even a tiny offset. We allow roundoff only, require one zero and reject duplicate nodes. For an asymmetric experiment fit odd and even terms together and examine the conditioning.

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

from scipy import constants as const
Eh = const.physical_constants["Hartree energy"][0]
eV = Eh/const.e
hc = const.h*const.c*1e9/Eh  # hartree nm

def ethylene():
    atoms = []
    for s in (-1.,1.):
        atoms.append(("C",[0.,0.,s*.669]))
        for t in (-1.,1.):
            atoms.append(("H",[t*.923,0.,s*1.236]))
    return atoms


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

def singlet_blocks(eri, gaps, exchange=1.):
    """A and B without a local XC kernel, in chemists' MO integral order."""
    no,nv = gaps.shape
    if eri.shape != (no+nv,)*4:
        raise ValueError("Require full MO integrals, occupied columns first")
    o,v = slice(None,no),slice(no,None)
    coul = eri[o,v,o,v]
    ex_a = eri[o,o,v,v].transpose(0,2,1,3)
    ex_b = coul.transpose(2,1,0,3)
    diagonal = np.diag(gaps.ravel()).reshape(no,nv,no,nv)
    return diagonal+2*coul-exchange*ex_a, 2*coul-exchange*ex_b

from pyscf import ao2mo
def biased(base,F,origin=(0.,0.,0.)):
    m = base.mol
    with m.with_common_origin(np.array(origin)):
        r = m.intor("int1e_r",comp=3)
    h = base.get_hcore()+np.einsum("i,ipq->pq",F,r)
    trial = portable(scf.RHF(m))
    trial.get_hcore = lambda *args:h
    trial.conv_tol,trial.conv_tol_grad = 1e-12,1e-8
    trial.max_cycle = 90
    trial.kernel(dm0=base.make_rdm1())
    assert trial.converged
    nuclear = m.atom_charges()@(m.atom_coords()-np.asarray(origin))
    return trial,trial.e_tot-F@nuclear

def static_at(f):
    A,B,d = optical_blocks(f)
    return 4*d.T@np.linalg.solve(A+B,d)

def drive_data(f):
    C = f.mo_coeff
    eri = ao2mo.kernel(f.mol,C,compact=False).reshape((C.shape[1],)*4)
    r = C.T@f.mol.intor("int1e_r",comp=3)@C
    return eri,f.mo_energy,r,f.mol.nelectron//2

def harmonics(data,n,omega,order=2):
    eri,eps,r,no = data
    return harmonic_response(eri,eps,np.einsum("i,ipq->pq",n,r),no,omega,order)


def harmonic_response(eri,eps,r,nocc,omega,order=2):
    """TDHF dipole derivatives for a single positive-frequency electric field.
    Real canonical spatial MOs, r is the position matrix along the drive.
    Returns projected alpha, beta and optionally gamma in the derivative convention.
    """
    from math import factorial
    if order not in (1,2,3) or omega<0:
        raise ValueError("Choose order 1 to 3 and nonnegative frequency")
    o,v = slice(None,nocc),slice(nocc,None)
    gaps = eps[v][None,:]-eps[o][:,None]
    A,B = (m.reshape(gaps.size,-1) for m in singlet_blocks(eri,gaps))
    eye = np.eye(gaps.size)
    def field(D):
        return 2*np.einsum("pqrs,sr->pq",eri,D)-np.einsum("prsq,rs->pq",eri,D)
    def comm(H,D):
        return H@D-D@H
    D = [np.diag(np.arange(len(eps))<nocc).astype(float)]
    F = [np.diag(eps)]
    values = []
    for n in range(1,order+1):
        product = sum((D[k]@D[n-k] for k in range(1,n)),np.zeros_like(r))
        diag = np.zeros_like(r)
        diag[o,o],diag[v,v] = -product[o,o],product[v,v]
        source = comm(r,D[n-1])+comm(field(diag),D[0])
        for k in range(1,n):
            source += comm(F[k],D[n-k])
        H = np.block([[A-n*omega*eye,B],[B,A+n*omega*eye]])
        rhs = np.r_[-source[v,o].T.ravel(),source[o,v].ravel()]
        X,Y = np.linalg.solve(H,rhs).reshape((2,)+gaps.shape)
        dn = diag.copy()
        dn[v,o],dn[o,v] = X.T,Y
        D.append(dn)
        F.append(field(dn))
        err = sum(comm(F[k],D[n-k]) for k in range(n+1))+comm(r,D[n-1])-n*omega*dn
        idem = D[0]@dn+dn@D[0]+product-dn
        if max(np.max(abs(err)),np.max(abs(idem)),abs(np.trace(dn)))>1e-6:
            raise ArithmeticError("Inspect the response residual, projector or pole distance")
        values.append(-2*factorial(n)*np.trace(r@dn))
    return np.array(values)

axis = np.array([0.,0.,1.])
h2 = "H 0 0 -.37; H 0 0 .37"
models = {"H₂":closed(h2,"aug-cc-pvdz"),"Ethylene":closed(ethylene(),"6-31g")}
target = {}
for name,f in models.items():
    data = drive_data(f)
    alpha,beta,gamma = harmonics(data,axis,0.,3)
    check(alpha,static_at(f)[2,2],2e-6)
    check(beta,0.,1e-5)
    target[name] = gamma
    e1 = biased(f,.004*axis)[1]
    e2 = biased(f,.004*axis,[1.,-2.,4.])[1]
    check(e1,e2,1e-9)
    print(name,"static alpha, beta, gamma",alpha,beta,gamma,"origin residual",e2-e1)
```

```text
H₂ static alpha, beta, gamma 6.516597766869752 2.655881085211698e-13 570.1253547246229 origin residual -4.440892098500626e-16
```

```text
Ethylene static alpha, beta, gamma 33.19004112274808 1.1021258870470309e-12 -1378.0516739131406 origin residual 7.105427357601002e-14
```

## 2 · Fit a small energy difference

Average $E(F)$ and $E(-F)$ to cancel odd numerical contamination, but inspect their difference first. A large failure of inversion symmetry is a reason to inspect the SCF branch. Subtract $E(0)$. For each fitting window of half width $h$ introduce $t=F/h$ and use the regression

```math
y(t)=\sum_{j=1}^p c_{2j}t^{2j},\qquad
\alpha=-2c_2/h^2,\qquad\gamma=-24c_4/h^4.
```

The scaled design matrix contains comparable column magnitudes. Fit with least squares instead of forming normal equations. For a quartic fit the neglected sixth-order energy contributes $O(h^2)$ to $`\gamma`$. Roundoff or SCF noise of size $`\delta E`$ contributes $`O(\delta E/h^4)`$. Decreasing the field indefinitely therefore makes an energy derivative worse.

Use six nonzero magnitudes per window and cache repeated SCF evaluations. In addition, round the same energies to ten decimals in hartree. This deliberately discards precision **after** convergence to isolate the effect of exporting short tables.

```python
def energy_derivatives(fields,energies,degree):
    """Fit the even energy change on a symmetric field grid. Return alpha and gamma."""
    if np.iscomplexobj(fields) or np.iscomplexobj(energies):
        raise ValueError("Use real static fields and energies")
    x,E = np.asarray(fields,dtype=float),np.asarray(energies,dtype=float)
    if (x.ndim!=1 or x.shape!=E.shape or degree not in (4,6,8,10)
            or not np.isfinite(x).all() or not np.isfinite(E).all()
            or np.unique(x).size!=x.size or not np.any(x==0) or x.size<degree+1):
        raise ValueError("Require distinct finite fields, zero and sufficient paired energies")
    # Odd terms can dominate a fourth derivative. Allow only roundoff in each pair.
    if not np.allclose(x,-x[::-1],rtol=16*np.finfo(float).eps,atol=0):
        raise ValueError("Pair opposite fields exactly before fitting the even energy")
    h = np.max(abs(x))
    y = .5*(E+E[::-1])-E[x==0][0]
    powers = np.arange(2,degree+1,2)
    M = (x[:,None]/h)**powers
    c,_,rank,_ = np.linalg.lstsq(M,y,rcond=None)
    if rank<len(powers):
        raise ValueError("Insufficient independent field magnitudes")
    return -2*c[0]/h**2,-24*c[1]/h**4

windows = np.array([.0015,.003,.006,.012,.018])
fits = {}
for name,f in models.items():
    cache = {0.:f.e_tot}
    for k,h in enumerate(windows):
        F = np.arange(-6,7)*h/6
        for x in F:
            key = round(float(x),12)
            if key not in cache:
                cache[key] = biased(f,x*axis)[1]
        E = np.array([cache[round(float(x),12)] for x in F])
        check(E,E[::-1],1e-9)
        for degree in [4,6,8]:
            fits[name,degree,k] = np.array([energy_derivatives(F,y,degree)[1]
                                           for y in (E,np.round(E,10))])
    print(name,"h, degree 4, 6, 8 and degree 6 with rounded energies")
    for k,h in enumerate(windows):
        print(np.round([h]+[fits[name,d,k][0] for d in (4,6,8)]+[fits[name,6,k][1]],5))
    check(fits[name,6,3][0]/target[name],1.,.003)
test_grid = np.arange(-2,3)*.01
def polar_energy(x):
    return 2-5*x-2*x**2-3*x**4
check(energy_derivatives(test_grid,polar_energy(test_grid),4),[4,72],1.e-6)
test_grid[-1] += 1.e-7
try:
    energy_derivatives(test_grid,polar_energy(test_grid),4)
except ValueError as error:
    print("Asymmetric test grid rejected.",error)
else:
    raise AssertionError("Unequal opposite fields passed the symmetry check")
```

```text
H₂ h, degree 4, 6, 8 and degree 6 with rounded energies
[    0.0015    570.17651   570.23434   570.19655 -4652.54992]
[  0.003   570.26275 570.12811 570.14088 199.67139]
[  0.006   570.67251 570.12517 570.12535 556.37754]
[  0.012   572.32218 570.11814 570.12541 569.1057 ]
[  0.018   575.09961 570.08845 570.12552 569.95345]
```

```text
Ethylene h, degree 4, 6, 8 and degree 6 with rounded energies
[    0.0015  -1378.72264 -1396.44484 -1483.67962 -3858.14534]
[    0.003   -1377.97689 -1378.55001 -1380.21384 -1370.4715 ]
[    0.006   -1377.03628 -1378.04919 -1378.09645 -1391.75411]
[    0.012   -1373.97939 -1378.05416 -1378.05696 -1379.50269]
[    0.018   -1368.89275 -1378.04833 -1378.05061 -1378.27541]
Asymmetric test grid rejected. Pair opposite fields exactly before fitting the even energy
```

## 3 · Differentiate the polarizability and change the basis

Obtain the coupled static polarizability along z at each displaced field, keeping all coordinates unchanged. With the symmetric stencil

```math
G(h)=\frac{\alpha_{zz}(h)-2\alpha_{zz}(0)+\alpha_{zz}(-h)}{h^2}
=\gamma+\frac{h^2}{12}\alpha_{zz}^{(4)}(0)+O(h^4),
```

the combination $[4G(h/2)-G(h)]/3$ removes the leading error. Only two powers of step size amplify numerical noise here. Compare against the zero-frequency recursion, which uses no finite field step. Try a basis ladder on H₂ at the **same** internuclear separation. Adding diffuse functions and adding angular flexibility probe different sources of error.

```python
def gamma_slope(f,h):
    a0 = static_at(f)[2,2]
    def second(t):
        return (sum(static_at(biased(f,s*t*axis)[0])[2,2] for s in [-1,1])-2*a0)/t**2
    coarse,fine = second(h),second(h/2)
    return coarse,fine,(4*fine-coarse)/3
for name,f in models.items():
    values = gamma_slope(f,.008)
    print(name,"coarse, fine, extrapolated, recursion",*values,target[name])
    check(values[-1]/target[name],1.,.002)
for basis in ["cc-pvdz","aug-cc-pvdz","aug-cc-pvtz"]:
    a,b,g = harmonics(drive_data(closed(h2,basis)),axis,0.,3)
    print(basis,"H₂ longitudinal alpha and gamma",a,g)
```

```text
H₂ coarse, fine, extrapolated, recursion 571.8548323975226 570.554563013137 570.1211398850085 570.1253547246229
```

```text
Ethylene coarse, fine, extrapolated, recursion -1374.8391603001232 -1377.2475924511696 -1378.0504031681849 -1378.0516739131406
cc-pvdz H₂ longitudinal alpha and gamma 6.4080356056038505 -43.754311315038514
aug-cc-pvdz H₂ longitudinal alpha and gamma 6.516597766869752 570.1253547246229
aug-cc-pvtz H₂ longitudinal alpha and gamma 6.434024170126529 603.9788820615386
```

## 4 · Carry the nonlinear source to the third harmonic

Write $`D_j`$ for the one-spin density coefficient at $`j\omega`$ from Chapter 33. The $`3\omega`$ source and the idempotency correction are

```math
S_3=[r,D_2]+[G(D_1),D_2]+[G(D_2),D_1],
\qquad C_3=D_1D_2+D_2D_1.
```

Use $`-(C_3)_{oo}`$ and $`(C_3)_{vv}`$ on the diagonal, then solve the response matrix with shifts $`\pm3\omega`$ for the two off-diagonal blocks. Read out $`\gamma(-3\omega;\omega,\omega,\omega)=-12\,\mathrm{Tr}(rD_3)`$. For a real cosine of peak amplitude $F$, the $`3\omega`$ cosine amplitude is $`\gamma F^3/24`$ because $`\cos^3 x=(3\cos x+\cos 3x)/4`$ in the instantaneous limit. The same positive-frequency combinatorics applies with the corresponding dynamic coefficient.

In contrast, the optical Kerr process involves $`\omega,\omega,-\omega`$. A two-photon transition amplitude to a specified final state contains sums over intermediate states and two incident polarizations. Its squared modulus is a different observable. A static fourth derivative supplies neither that final-state label nor a two-photon cross section.

```python
def paired_modes(A,B):
    """Positive TDHF frequencies and columns P=X+Y, Q=X-Y with P.T@Q=I."""
    from scipy.linalg import eigh
    if not (np.allclose(A,A.T) and np.allclose(B,B.T)):
        raise ValueError("Expected symmetric real singlet blocks")
    L = np.linalg.cholesky(A-B)
    w2,Z = eigh(L.T@(A+B)@L,driver="evd")
    if w2[0]<=1e-12:
        raise ValueError("Inspect the stability of this reference")
    w = np.sqrt(w2)
    P = (L@Z)/np.sqrt(w)
    Q = ((A+B)@P)/w
    return w,P,Q

for name,f in models.items():
    A,B,d = optical_blocks(f)
    w = paired_modes(A,B)[0]
    data = drive_data(f)
    for nm in (1064.,800.,633.):
        assert 3*hc/nm<w.min()
        g = harmonics(data,axis,hc/nm,3)[2]
        print(name,nm,"nm input, THG gamma / au",g,"ratio to static",g/target[name])
```

```text
H₂ 1064.0 nm input, THG gamma / au 657.2670160376209 ratio to static 1.1528464934787692
H₂ 800.0 nm input, THG gamma / au 738.0844313562966 ratio to static 1.294600258065702
H₂ 633.0 nm input, THG gamma / au 874.9915538067985 ratio to static 1.5347353815362754
```

```text
Ethylene 1064.0 nm input, THG gamma / au -1735.068483465407 ratio to static 1.259073601019964
Ethylene 800.0 nm input, THG gamma / au -2149.479106542492 ratio to static 1.5597957226370127
Ethylene 633.0 nm input, THG gamma / au -3137.9399972657397 ratio to static 2.277084420466751
```

## 5 · Import a different contribution without mixing definitions

[Shelton, Table 4](https://www.physics.unlv.edu/~shelton/pdf_mypapers/MolPhys_60_65_1987.pdf#page=10) tabulates **vibrational** responses near 633 nm for several optical processes. Read just the H₂ and D₂ degenerate four-wave mixing (DFWM) and third-harmonic generation (THG) columns. The table's unit is $`10^{-62}\,\mathrm C^4\mathrm m^4\mathrm J^{-3}`$. These are the source's process-specific tensor combinations. Changing units preserves their averaging convention.

Isotope substitution leaves the clamped electronic response unchanged at fixed geometry and changes the vibrational contribution substantially. Adding this table directly to our longitudinal electronic component would combine different orientational averages and possibly different field conventions. Keep the two calculations distinct.

```python
vibrational = {"H₂":[.759,-.020],"D₂":[.737,-.010]}
a0 = const.physical_constants["Bohr radius"][0]
unit = (const.e*a0)**4/Eh**3
for species,row in vibrational.items():
    print(species,"literature vibrational DFWM and THG in atomic units",np.array(row)*1e-62/unit)
```

```text
H₂ literature vibrational DFWM and THG in atomic units [121.724739  -3.207503]
D₂ literature vibrational DFWM and THG in atomic units [118.1964857  -1.6037515]
```

## 6 · Locate the useful field window

The left panel displays the full-precision fit and recursion. The right shows absolute error on a logarithmic scale, exposing loss of precision after rounding. Window indices start at zero.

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

def window_view(molecule="H₂",degree=6,window=2):
    values = np.array([fits[molecule,degree,k] for k in range(len(windows))])
    ref = target[molecule]
    x = windows*1000
    fig,(a,b) = plt.subplots(1,2,figsize=(9.8,3.6),layout="constrained")
    a.axhline(ref,color=ink,ls="--",label="Response")
    a.plot(x,values[:,0],"o-",color=teal,label="Energy fit")
    a.scatter(x[window],values[window,0],color=coral,s=65,zorder=3)
    a.ticklabel_format(useOffset=False,axis="y")
    a.set(title=f"{molecule}   ·   degree {degree}",ylabel="Longitudinal γ / au")
    for i,(color,label) in enumerate([(teal,"Full precision"),(coral,"10 decimals")]):
        b.semilogy(x,np.maximum(abs(values[:,i]-ref),1e-10),"o-",color=color,label=label)
    b.axvline(x[window],color=ink,ls=":")
    b.set(title=f"Half width   ·   {windows[window]:.4f} au",ylabel="Absolute error / au")
    for ax in (a,b):
        ax.set_xlabel("Maximum field / 10⁻³ au")
        ax.legend(frameon=False,fontsize=8)
    show(fig)
window_view()
```

![Sensitivity of the fourth energy derivative to the field window and polynomial order](figures/34-second-hyperpolarizability-1.png)

Find the best window for each degree with and without rounding. One good-looking point is weak evidence. Look for several neighboring windows that agree with the response calculation.

```python
_ = widgets.interact(window_view,molecule=list(models),degree=[6,4,8],window=(0,4,1))
```

**Exercise.** Convert every energy to a ten-decimal string before reading it back. Compare with the rounding experiment. Then replace ethylene's basis by one with diffuse functions and check the first root before applying the same optical frequencies.

**References.** [Vibrational terms and process definitions](https://doi.org/10.1080/00268978700100051), [nonlinear response and two-photon absorption in VeloxChem](https://veloxchem.org/docs/nlo/) and [numerical differentiation on arbitrary grids](https://doi.org/10.1090/S0025-5718-1988-0935077-0).

[33 · First hyperpolarizability and second-harmonic generation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [35 · Optical rotation and dispersion](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md)
