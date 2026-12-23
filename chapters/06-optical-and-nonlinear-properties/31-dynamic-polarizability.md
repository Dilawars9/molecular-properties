# 31 · Frequency-dependent polarizability

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/31-dynamic-polarizability.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/31-dynamic-polarizability.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [05 · How a virtual state polarizes a molecule](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/05-perturbation-theory.md) · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

**How does a molecule respond when the field changes as fast as its electrons can move?** Apply a sinusoidal electric field to water and ethylene. Compute the response in two independent ways, first by solving a driven equation and then by adding the contributions of every excitation in the finite orbital space.

## 1 · Build the electronic oscillators

Take a real closed-shell determinant in a fixed AO basis. Occupied orbitals have indices $i,j$, virtuals $a,b$. In the electric dipole approximation the electron perturbation is $`+F_\ell(t)r_\ell`$. The observable has the opposite sign because electrons are negative. The nuclei are clamped. Start from the orthonormal MO representation of the time-dependent mean-field equation

```math
i\dot D=[F[D]+r_\ell F_\ell(t),D],\qquad D_0=\mathrm{diag}(I_o,0).
```

Here $D$ is the one-spin projector. Linearizing idempotency $D^2=D$ sets its first-order occupied–occupied and virtual–virtual blocks to zero. The virtual–occupied block has free evolution $`(\epsilon_a-\epsilon_i)D_{ai}`$. The opposite block has the opposite energy difference. Keep both at the same Fourier frequency.

For RHF the induced Fock operator is $`2J[D_1]-K[D_1]`$. Insert the two off-diagonal blocks and collect coefficients of $`D_{bj}`$ and $`D_{jb}`$. In chemists' notation

```math
A_{ia,jb}=(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
+2(ia|jb)-(ij|ab),\qquad B_{ia,jb}=2(ia|jb)-(ib|ja).
```

Store a pair at row $`i n_v+a`$. Only two AO-to-MO integral transformations are required. `J.transpose(2,1,0,3)` reads $(ja|ib)$, which equals $(ib|ja)$ by pair exchange. The observable column is $`d_{ia,k}=\langle i|r_k|a\rangle`$.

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

from pyscf.tdscf import rhf as td_rhf
refs = {"Water":closed(water(),"aug-cc-pvdz"),"Ethylene":closed(ethylene(),"6-31g")}
blocks = {}
for name,f in refs.items():
    A,B,d = optical_blocks(f)
    refA,refB = td_rhf.get_ab(f)
    check(A,refA.reshape(A.shape))
    check(B,refB.reshape(B.shape))
    print(name,"pairs",len(A),"first three xyz position rows\n",d[:3])
    blocks[name] = A,B,d
```

```text
Water pairs 180 first three xyz position rows
 [[-0.         0.         0.0056748]
 [-0.0059304  0.        -0.       ]
 [ 0.        -0.        -0.0156132]]
Ethylene pairs 144 first three xyz position rows
 [[ 0.        -0.         0.       ]
 [ 0.        -0.        -0.       ]
 [ 0.0422806  0.         0.       ]]
```

## 2 · Solve the driven problem

Use $`e^{-i\omega t}`$ and $`z=\omega+i\eta`$. Write $X,Y$ for minus the forward and backward density amplitudes per unit field, so the right-hand side is positive. Moving the commutator to the left gives

```math
\begin{pmatrix}A-zI&B\\B&A+zI\end{pmatrix}
\begin{pmatrix}X\\Y\end{pmatrix}=\begin{pmatrix}d\\d\end{pmatrix},
\qquad \alpha(z)=2d^T(X+Y).
```

The factor two counts spins. At zero frequency the two equations coincide under exchange of the blocks. Thus $`\alpha(0)=4d^T(A+B)^{-1}d`$, the coupled static response in Chapter 14. Eliminating the backward block altogether changes even the static limit. Away from resonances the undamped response is real and even. For a damped causal response the negative-frequency branch is the complex conjugate.

```python
def driven_alpha(A,B,d,z):
    """Direct complex frequency response, atomic units."""
    eye = np.eye(len(A))
    H = np.block([[A-z*eye,B],[B,A+z*eye]])
    rhs = np.vstack([d,d])
    response = np.linalg.solve(H,rhs)
    return 2*rhs.T@response

for name,(A,B,d) in blocks.items():
    static = 4*d.T@np.linalg.solve(A+B,d)
    check(driven_alpha(A,B,d,0.),static)
    check(driven_alpha(A,B,d,-.08),driven_alpha(A,B,d,.08))
    check(driven_alpha(A,B,d,-.08+.01j),driven_alpha(A,B,d,.08+.01j).conj())
    print(name,"static and 0.08 Eh diagonals",static.diagonal(),
          driven_alpha(A,B,d,.08).diagonal())
```

```text
Water static and 0.08 Eh diagonals [9.0320866 7.3224033 8.0484767] [9.1606554 7.4814824 8.1842257]
Ethylene static and 0.08 Eh diagonals [19.6740858  7.1917559 33.1900411] [20.0263105  7.2569229 34.6962895]
```

## 3 · Derive the sum over paired modes

Set the source to zero. Adding and subtracting the equations for a positive-frequency eigenvector gives

```math
(A+B)P_n=\Omega_n Q_n,\qquad (A-B)Q_n=\Omega_n P_n,
\quad P_n=X_n+Y_n,\quad Q_n=X_n-Y_n.
```

Require $`P_m^T Q_n=\delta_{mn}`$. If $A-B=LL^T$ is positive definite, insert $`P_n=LZ_n/\sqrt{\Omega_n}`$ and eliminate $`Q_n`$. The symmetric problem $`L^T(A+B)LZ_n=\Omega_n^2 Z_n`$ avoids diagonalizing a nonsymmetric doubled matrix. A negative squared root indicates an instability. Do not turn it into a real excitation by taking an absolute value.

The normalized singlet transition position is $`t_n=\sqrt2 d^T P_n`$. Each positive root and its negative partner contribute

```math
\alpha_{ij}(z)=\sum_n t_{ni}t_{nj}
\left(\frac{1}{\Omega_n-z}+\frac{1}{\Omega_n+z}\right)
=\sum_n\frac{2\Omega_n t_{ni}t_{nj}}{\Omega_n^2-z^2}.
```

For these real singlets the electric dipole sign cancels in the product. Verify **all nine** entries at static, optical and broadened frequencies. The sum is complete only within this finite particle–hole space.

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

def spectral_alpha(w,dipoles,z):
    """Sum over positive roots including each negative-frequency partner."""
    z = np.asarray(z)
    if np.any(np.isclose(abs(z.real[...,None]),w,atol=1e-10,rtol=0)
              & (z.imag[...,None]==0)):
        raise ValueError("Undamped pole. Change frequency or supply physical damping")
    weights = 2*w/(w**2-z[...,None]**2)
    return np.einsum("...n,ni,nj->...ij",weights,dipoles,dipoles.conj(),optimize=True)

tables = {}
for name,(A,B,d) in blocks.items():
    w,P,Q = paired_modes(A,B)
    check(P.T@Q,np.eye(len(w)),2e-7)
    check((A-B)@Q,P*w,2e-7)
    t = np.sqrt(2)*P.T@d
    tables[name] = w,t
    for z in (0.,hc/589.3,(8+.16j)/eV):
        check(spectral_alpha(w,t,z),driven_alpha(A,B,d,z),2e-7)
    strength = 2*w*np.sum(t*t,axis=1)/3
    print(name,"lowest roots / eV and oscillator strengths\n",np.c_[w*eV,strength][:7])
    print("oscillator sum and electrons",strength.sum(),refs[name].mol.nelectron)
```

```text
Water lowest roots / eV and oscillator strengths
 [[ 8.6390177  0.0498497]
 [10.3196001  0.       ]
 [10.979231   0.1030185]
 [12.106159   0.0054162]
 [12.6215282  0.0277324]
 [12.8015785  0.0002149]
 [13.1857661  0.       ]]
oscillator sum and electrons 8.204001533402675 10
Ethylene lowest roots / eV and oscillator strengths
 [[ 8.1215779  0.4702131]
 [ 9.4510834  0.       ]
 [10.164717   0.0000874]
 [10.2326094  0.       ]
 [10.3465424  0.       ]
 [11.6074156  0.       ]
 [12.7764325  0.       ]]
oscillator sum and electrons 9.740491556625239 16
```

## 4 · What makes a pole visible?

The oscillator strength $`f_n=2\Omega_n|t_n|^2/3`$ weights each line. A dark root can lie below a bright band. In the complete nonrelativistic limit the Thomas–Reiche–Kuhn sum approaches the electron count. A finite basis can miss that value even when both response algorithms agree.

A switch-on or phenomenological loss gives a retarded denominator $`\Omega_n-\omega-i\eta`$. Near an isolated positive pole the imaginary part is proportional to $`\eta/[(\Omega_n-\omega)^2+\eta^2]`$. The chosen $`\eta`$ is a half width in **energy**, with full width $`2\eta`$ in that limit. The dashed vertical lines are the low-energy bright roots. Our plotted imaginary response is not an absolute absorption cross section. An absorbed-power curve includes an additional frequency factor.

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

def dispersion_view(system="Water",energy=8.,width=.15):
    w,t = tables[system]
    x = np.linspace(2.,15.,1001)
    a = np.trace(spectral_alpha(w,t,(x+1j*width)/eV),axis1=1,axis2=2)/3
    probe = np.trace(spectral_alpha(w,t,(energy+1j*width)/eV))/3
    fig,axes = plt.subplots(1,2,figsize=(9.7,3.6),layout="constrained")
    visible = (2*w*(t*t).sum(axis=1)/3>.005)&(w*eV<15)
    for ax,y,point,title,color in zip(axes,[a.real,a.imag],[probe.real,probe.imag],
                                       ["Dispersion","Absorptive response"],[ink,teal]):
        for pole in w[visible]*eV:
            ax.axvline(pole,color="0.86",ls="--",lw=.8)
        ax.plot(x,y,color=color,lw=1.7)
        ax.axvline(energy,color=coral,ls=":")
        ax.scatter(energy,point,color=coral,zorder=4)
        ax.set(xlabel="Photon energy / eV",ylabel="Mean polarizability / au",
               title=f"{title}   ·   {point:.2f} au")
    fig.suptitle(f"{system}    |    half width {width:.2f} eV",color=ink)
    show(fig)
dispersion_view()
```

![Real and absorptive parts of a damped water polarizability with a selected photon energy](figures/31-dynamic-polarizability-1.png)

Decrease the half width as you approach an allowed resonance. Watch which part of the response changes sign and which remains nonnegative.

```python
_ = widgets.interact(dispersion_view,system=list(tables),energy=(2.,15.,.05),width=(.05,.5,.05))
```

**Exercise.** Cut the sum to the first five roots. Measure the Frobenius error at zero frequency and 589.3 nm. The inverse-energy weights favor lower roots but many weak transitions can accumulate. Try adding diffuse functions to ethylene and record the change in the oscillator sum separately.

**Source tour.** Compare [PySCF's singlet matrix and transition routines](https://pyscf.org/_modules/pyscf/tdscf/rhf.html), the [frequency-dependent RHF solver](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/polarizability/rhf.py) and [VeloxChem's real and complex response examples](https://veloxchem.org/docs/polarizability/). For the underlying theory see [Helgaker et al., molecular response functions](https://doi.org/10.1021/cr2002239).

[30 · Electron paramagnetic resonance](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [32 · From molecular response to refractive index](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/32-refractive-index.md)
