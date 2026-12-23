# 33 · First hyperpolarizability and second-harmonic generation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/33-second-harmonic-generation.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/33-second-harmonic-generation.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [13 · Stable numerical differentiation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/13-numerical-differentiation.md) · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

**Can a static derivative predict the light emitted at twice the incident frequency?** Calculate the first hyperpolarizability of water, carbon dioxide and urea. Take a derivative of the static polarizability, then propagate the frequency labels explicitly through a second-order time-dependent Hartree–Fock (TDHF) calculation.

## 1 · Specify what the tensor multiplies

For an electronic ground state at fixed nuclei, use the derivative convention for a static field $F$,

```math
E(F)=E_0-\mu_i F_i-\frac12\alpha_{ij}F_iF_j
-\frac1{3!}\beta_{ijk}F_iF_jF_k+\cdots.
```

Repeated Cartesian indices are summed. Since $`\mu_i(F)=-\partial_i E`$, the quadratic dipole coefficient is $`\beta_{ijk}/2`$ and $`\beta_{ijk}=\partial_k\alpha_{ij}`$. Mixed derivatives commute for a smooth static energy. If inversion maps the molecule onto itself, $E(F)=E(-F)$ and every odd energy derivative vanishes. CO₂ supplies a stringent zero test.

For each direction $k$ reconverge the RHF orbitals with $`h'=h+F_k r_k`$ and rebuild the coupled polarizability from `optical_blocks`. The nuclear field term is linear and has zero second derivative. The Chapter 31 matrices use occupied–virtual pair order $ia$.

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


def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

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


def urea():
    # Idealized planar C2v test geometry in angstrom, z along C=O
    atoms = [("C",[0.,0.,0.]),("O",[0.,0.,1.22])]
    for sign in (-1.,1.):
        atoms.extend([("N",[sign*1.16,0.,-.68]),("H",[sign*2.03,0.,-.17]),
                      ("H",[sign*1.16,0.,-1.69])])
    return atoms
models = {"Water":closed(water(),"aug-cc-pvdz"),
          "CO₂":closed("O 0 0 -1.16; C 0 0 0; O 0 0 1.16","6-31g"),
          "Urea":closed(urea(),"6-31g")}
def beta_step(f,h):
    beta = np.empty((3,3,3))
    for k,e in enumerate(np.eye(3)):
        plus = static_at(biased(f,h*e)[0])
        minus = static_at(biased(f,-h*e)[0])
        beta[:,:,k] = (plus-minus)/(2*h)
    return beta
```

## 2 · Test the unaveraged components

Expand each displaced response through third order in $h$. The even terms cancel and the slope error is $`h^2\alpha'''/6+O(h^4)`$. A half step reduces this term by four. Use $`\beta_R=[4\beta(h/2)-\beta(h)]/3`$ and compare raw permutations **before** symmetrizing. A converged field energy alone does not guarantee sufficiently accurate response derivatives.

```python
from itertools import permutations
static = {}
for name,f in models.items():
    coarse,fine = beta_step(f,.004),beta_step(f,.002)
    T = (4*fine-coarse)/3
    asym = max(abs(T-T.transpose(p)).max() for p in permutations(range(3)))
    print(name,"max step change and permutation error",abs(fine-coarse).max(),asym)
    print("z-output slice / au\n",T[2])
    assert asym<.02
    static[name] = T
check(static["CO₂"],0.,.001)
```

```text
Water max step change and permutation error 0.00643319302512424 2.4932956627782277e-05
z-output slice / au
 [[-12.0931705   0.          0.       ]
 [  0.         -0.0664205  -0.       ]
 [ -0.          0.         -5.0131494]]
```

```text
CO₂ max step change and permutation error 7.893685705084863e-11 9.80002750035162e-11
z-output slice / au
 [[ 0.  0. -0.]
 [ 0.  0. -0.]
 [-0.  0. -0.]]
```

```text
Urea max step change and permutation error 0.018661595357471583 7.736509246569767e-06
z-output slice / au
 [[-53.798427   -0.          0.       ]
 [ -0.          6.5116808   0.       ]
 [  0.         -0.         85.8233432]]
```

## 3 · Construct an actual harmonic response

Take the analytic driving component $`u=F e^{-i\omega t}`$ polarized along $n$. For a real cosine the positive-frequency amplitude is half the peak amplitude. Define $`r=n\cdot\mathbf r`$ and expand the **one-spin** MO density as $`D=\sum_{j\ge0} u^j D_j`$. The Fock matrix is $`\epsilon+ur+\sum_{j\ge1}u^j G(D_j)`$ with $G(D)=2J(D)-K(D)$. Insert the expansions into $`i\dot D=[F[D],D]`$. The coefficient of $u^j$ satisfies

```math
j\omega D_j=[\epsilon,D_j]+[G(D_j),D_0]+S_j,
\qquad S_j=[r,D_{j-1}]+\sum_{k=1}^{j-1}[G(D_k),D_{j-k}].
```

For $j=2$ the source is $`[r+G(D_1),D_1]`$. Even if the output frequency is far below the first resonance, both the intermediate $`\omega`$ response and the $`2\omega`$ solve affect the answer.

Idempotency supplies the diagonal blocks. With $`C_j=\sum_{k=1}^{j-1}D_kD_{j-k}`$, equating coefficients in $D^2=D$ gives

```math
(D_j)_{oo}=-(C_j)_{oo},\qquad (D_j)_{vv}=(C_j)_{vv}.
```

Call this known block-diagonal part $`Z_j`$. Add $`[G(Z_j),D_0]`$ to the source to obtain $`T_j`$. Pack the unknown blocks as $`X_{ia}=(D_j)_{ai}`$ and $`Y_{ia}=(D_j)_{ia}`$. The virtual–occupied row has a minus sign on the source when moved across the equals sign. The occupied–virtual row has the opposite commutator sign. Thus

```math
\begin{pmatrix}A-j\omega I&B\\B&A+j\omega I\end{pmatrix}
\binom{X}{Y}=\binom{-(T_j)_{vo}^T}{(T_j)_{ov}}.
```

Read out $`-2j!\,\mathrm{Tr}(rD_j)`$. The two counts spin and the factorial converts the series coefficient to the derivative convention. At positive frequency a single Fourier component need not be Hermitian. Forcing $Y=X$ destroys dispersion. The helper checks the full commutator, trace conservation and idempotency at each order. It also handles the third harmonic used in Chapter 34. These are undamped solves away from poles.

```python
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

z = np.eye(3)[2]
tilt = np.array([1.,0.,1.])/np.sqrt(2)
data = {name:drive_data(f) for name,f in models.items()}
def project(T,n):
    return np.einsum("ijk,i,j,k",T,n,n,n)
for name,f in models.items():
    A,B,d = optical_blocks(f)
    root = np.linalg.cholesky(A-B)
    lowest = np.sqrt(np.linalg.eigvalsh(root.T@(A+B)@root)[0])
    print(name,"lowest excitation and largest doubled frequency",lowest,2*.0856)
    assert 2*.0856<lowest
    for n in (z,tilt):
        alpha,beta = harmonics(data[name],n,0.)
        check(alpha,n@static_at(f)@n,1e-6)
        check(beta,project(static[name],n),.02)
    check(harmonics(data[name],z,0.)[1],static[name][2,2,2],.02)
```

```text
Water lowest excitation and largest doubled frequency 0.3174780452593995 0.1712
```

```text
CO₂ lowest excitation and largest doubled frequency 0.3044387257931661 0.1712
```

```text
Urea lowest excitation and largest doubled frequency 0.2849319349252509 0.1712
```

## 4 · Compare frequency dispersion with a published tensor component

Use $`\beta_{zzz}(-2\omega;\omega,\omega)`$, with input and output along the water bisector. [Table I in the 2003 gas-phase comparison](https://doi.org/10.1063/1.1627760) reports the HF column below. Use the table's rounded photon energies directly. Keep its numbers separate from our aug-cc-pVDZ calculation. Geometry and basis details need to match before treating an absolute difference as an implementation error. The sign of a third-rank zzz component also reverses if the positive bisector is reversed.

Compare fractional dispersion $`\beta(\omega)/\beta(0)-1`$ for this same component. This removes an overall sign or normalization difference. It cannot remove basis dependence. The mean hyperpolarizability in the table uses a different contraction.

```python
omega = np.array([0.,.0428,.0570,.0856])
literature = np.array([-7.30,-7.81,-8.25,-9.73])
own = np.array([harmonics(data["Water"],z,w)[1] for w in omega])
print("omega, this zzz, published HF zzz, relative increases (%)")
print(np.c_[omega,own,literature,100*(own/own[0]-1),100*(literature/literature[0]-1)])
print("1064 nm CO₂ residual",harmonics(data["CO₂"],tilt,hc/1064)[1])
check(harmonics(data["CO₂"],tilt,hc/1064)[1],0.,1e-6)
```

```text
omega, this zzz, published HF zzz, relative increases (%)
[[ 0.        -5.0131493 -7.3        0.         0.       ]
 [ 0.0428    -5.3200513 -7.81       6.1219385  6.9863014]
 [ 0.057     -5.5846421 -8.25      11.3998761 13.0136986]
 [ 0.0856    -6.5137811 -9.73      29.9339125 33.2876712]]
1064 nm CO₂ residual -6.711810879782951e-12
```

## 5 · Rotate the polarization and analyzer together

Use $`n=(\sin\theta,0,\cos\theta)`$. Reflection in the yz plane forbids odd powers of x in all three examples. The collinear contraction is $`b(\theta)=b_{zzz}\cos^3\theta+C\sin^2\theta\cos\theta`$, where $`C=b_{zxx}+b_{xzx}+b_{xxz}`$. Evaluating at zero and 45 degrees determines both coefficients without assuming dynamic permutation symmetry between input and output. Check that interpolation at a third angle agrees with a direct frequency-domain solve.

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

def projected_curve(pair,deg):
    s,c = np.sin(np.deg2rad(deg)),np.cos(np.deg2rad(deg))
    axis,diagonal = pair
    return axis*c**3+(2*np.sqrt(2)*diagonal-axis)*s*s*c
curves = {}
for name,system in data.items():
    for nm in (1064,800,633):
        curves[name,nm] = [harmonics(system,n,hc/nm)[1] for n in (z,tilt)]
    probe = np.array([.5,0.,np.sqrt(.75)])
    check(projected_curve(curves[name,800],30),harmonics(system,probe,hc/800)[1],1e-5)
def shg_view(molecule="Water",angle=35,nm=1064):
    grid = np.arange(181)
    pair = curves[molecule,nm]
    T = static[molecule]
    y = projected_curve(pair,grid)
    ref = projected_curve([project(T,n) for n in (z,tilt)],grid)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.7,3.7),layout="constrained")
    a.plot(grid,ref,color=ink,ls="--",label="Static")
    a.plot(grid,y,color=teal,label=f"SHG at {nm} nm input")
    a.scatter(angle,y[angle],color=coral,zorder=4)
    a.set(title=molecule+"   ·   signed projection",ylabel="β along field / au")
    a.legend(frameon=False,fontsize=8)
    b.plot(grid,y*y,color=ink)
    b.scatter(angle,y[angle]**2,color=coral,zorder=4)
    b.set(title=f"Output wavelength   ·   {nm/2:g} nm",ylabel="Squared projection / au²")
    if molecule=="CO₂":
        a.set_ylim(-.01,.01)
        b.set_ylim(-1e-5,1e-4)
    for ax in (a,b):
        ax.set_xlabel("Angle from z / degrees")
    show(fig)
shg_view()
```

![Projected first hyperpolarizability of water for static and second-harmonic fields](figures/33-second-harmonic-generation-1.png)

The square is a relative molecular proxy. A bulk intensity needs number density, orientational order, local fields, propagation and phase matching. In an isotropic achiral liquid the coherent electric-dipole second-order response cancels even for molecules with a large individual β.

```python
_ = widgets.interact(shg_view,molecule=list(models),angle=(0,180,1),nm=[1064,800,633])
```

**Exercise.** Reverse the molecular z direction while holding the field axes fixed. Confirm that the signed zzz response changes sign while its square is invariant. Explain why a static-field derivative of a dynamic polarizability would instead involve one zero-frequency input.

**Reading and code.** [Gas-phase and solvated water, Table I](https://pure.rug.nl/ws/files/67440802/1.1627760.pdf#page=7), [PySCF Properties static hyperpolarizability](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/polarizability/rhf.py) and [nonlinear response in VeloxChem](https://veloxchem.org/docs/nlo/).

[32 · From molecular response to refractive index](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/32-refractive-index.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [34 · Second hyperpolarizability and nonlinear optics](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md)
