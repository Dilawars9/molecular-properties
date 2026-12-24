# 58 · Basis and model convergence by property

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/58-basis-and-model-convergence.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/58-basis-and-model-convergence.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md) · [11 · Static polarizability from finite fields](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md) · [33 · First hyperpolarizability and second-harmonic generation](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/33-second-harmonic-generation.md) · [55 · When an MP2 density gives the wrong dipole](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md)

**How large a basis does a property need?** CO has a small signed dipole and a substantial nonlinear response. Water changes its polarizability dramatically with diffuse functions. A fluorine anion can converge cleanly in a space that makes electron loss energetically favorable. Design a convergence study that exposes all three traps.

Fix the molecular frame, electronic state, nuclei and field sign. Use the carbon-to-oxygen direction and the water bisector toward the H atoms as $+z$. Place the ion at the origin. Coordinates in bohr are frozen across basis changes. Report every response in atomic units.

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
molecules = {'CO': [['C', [0.0, 0.0, 0.0]], ['O', [0.0, 0.0, 2.13161106851]]],
 'H2O': [['O', [0.0, 0.0, 0.0]],
         ['H', [1.43023555128, 0.0, 1.10740668411]],
         ['H', [-1.43023555128, 0.0, 1.10740668411]]],
 'F-': [['F', [0.0, 0.0, 0.0]]]}

def reference(name,basis):
    m = gto.M(atom=molecules[name],charge=-1 if name=="F-" else 0,
              unit="Bohr",basis=basis,verbose=0)
    f = portable(scf.RHF(m)).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
    if not f.converged:
        raise RuntimeError("Reference SCF failed")
    return f


from scipy import constants as c
debye = c.physical_constants["atomic unit of electric dipole moment"][0]*c.c*1.e21

def field_scf(f,z):
    """Return a new RHF solution and the physical total energy, including nuclei."""
    m = f.mol
    rz = m.intor("int1e_r")[2]
    trial = portable(scf.RHF(m))
    h = f.get_hcore()+z*rz
    trial.get_hcore = lambda *args: h
    trial.conv_tol,trial.conv_tol_grad = 1.e-13,1.e-9
    trial.kernel(dm0=f.make_rdm1())
    if not trial.converged:
        raise RuntimeError("Field SCF failed")
    return trial,trial.e_tot-z*(m.atom_charges()@m.atom_coords()[:,2])


print("Basis sizes for CO and water")
for name in ("CO","H2O"):
    print(name,reference(name,"cc-pvdz").mol.nao,reference(name,"aug-cc-pvdz").mol.nao)
```

```text
Basis sizes for CO and water
CO 28 46
```

```text
H2O 24 41
```

## 1 · Define one difference at a time

For a prediction $`P(B,R,M,\eta)`$ record basis $B$, geometry $R$, method $M$ and numerical controls $`\eta`$. A basis increment is $`P(B_2,R,M,\eta)-P(B_1,R,M,\eta)`$. Repeating at a second method tests the mixed difference

```math
I_{BM}=[P(B_2,M_2)-P(B_1,M_2)]-[P(B_2,M_1)-P(B_1,M_1)] .
```

If this is large relative to your target, a cheap basis correction transferred to the expensive method is unreliable. Four corners are required. The sequence below contains **three controlled contrasts**.

| Pair | What changes | What to inspect |
|:---|:---|:---|
| 6-31G → 6-31G* | Heavy-atom angular flexibility | Bond polarization |
| cc-pVDZ → cc-pCVDZ | Additional tight functions on C, O or F | Sensitivity of the near-core space |
| cc-pVDZ → aug-cc-pVDZ | Long radial tails | Virtual response and electron attachment |

Use cc-pVDZ on H in the middle comparison. Hydrogen has no inner shell. At RHF, more tight functions test flexibility, with no core correlation energy in this model. The Pople and Dunning sets do not form a single cardinal sequence. We use the augmented double-zeta result as a named comparison point and make no complete-basis extrapolation.

## 2 · Derive a separate diagnostic for each order

Expand $`\mu_z(s)=\mu_z+\alpha_{zz}s+\beta_{zzz}s^2/2+\gamma_{zzzz}s^3/6+\cdots`$. At zero field, trace the density with the position operator and restore the nuclear contribution. Differentiate $D=2OO^T$ with $O'=VU^T$ to get two identical terms per spin pair. Since the perturbation adds $+s z$ to the electronic Hamiltonian,

```math
K U=-d,\qquad \alpha=-4d^T U=4d^TK^{-1}d,
\qquad d_{ia,x}=\langle i|r_x|a\rangle.
```

Here $K$ is the static singlet orbital Hessian from Chapter 14. A small eigenvalue can amplify a new transition direction. A good ground-state dipole therefore provides little assurance about the induced moment.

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

def rhf_response(mf):
    """First-order occupied orbital rotations per physical field component, ia by xyz."""
    A,B,d = optical_blocks(mf)
    K = A+B
    np.linalg.cholesky(K)
    return np.linalg.solve(K,-d),d

f = reference("H2O","aug-cc-pvdz")
U,d = rhf_response(f)
print("Water alpha / au\n",-4*d.T@U)
```

```text
Water alpha / au
 [[ 9.0320866  0.        -0.       ]
 [ 0.         7.3224033 -0.       ]
 [-0.        -0.         8.0484767]]
```

## 3 · Use finite fields as an independent check

Reoptimize RHF at $`\pm h`$ and $`\pm h/2`$. Taking odd and even combinations gives

```math
a_h=\frac{\mu(h)-\mu(-h)}{2h},\qquad
b_h=\frac{\mu(h)+\mu(-h)-2\mu(0)}{h^2}.
```

The truncation errors start at $h^2$ in both, but the amplification of dipole noise scales as $1/h$ and $1/h^2$ respectively. Extrapolate using $`(4q_{h/2}-q_h)/3`$. Keep the raw step change as a diagnostic. It can include SCF noise, so it is no confidence interval.

The following independent comparison values were generated with [Psi4](https://psicode.org/psi4manual/master/scf.html) using conventional integrals and the same Cartesian inputs. The columns are $`\mu_z,\alpha_{zz}`$ from zero-field expectation and extrapolated dipole slopes. See the [raw energies, dipoles and driver](https://github.com/Dilawars9/molecular-properties/tree/main/benchmarks/panel). These numbers test implementation consistency at two bases. They carry no reference for $`\beta`$.

```python
psi4_values = {'CO/aug-cc-pvdz': [-0.10159817793869053, 14.41749966522643],
 'CO/cc-pvdz': [-0.09152127370110463, 12.16988760511839],
 'F-/aug-cc-pvdz': [1.6398417341568405e-15, 5.618323885959516],
 'F-/cc-pvdz': [-2.90739188210007e-16, 0.8771120542485927],
 'H2O/aug-cc-pvdz': [0.7863968475860637, 8.048476724751248],
 'H2O/cc-pvdz': [0.8090905070649117, 5.08538953627972]}

def moment(f):
    z = f.mol.intor("int1e_r")[2]
    return f.mol.atom_charges()@f.mol.atom_coords()[:,2]-np.sum(f.make_rdm1()*z)

def probe(f,h=.002):
    U,d = rhf_response(f)
    tensor = -4*d.T@U
    check(tensor,tensor.T)
    mu = moment(f)
    def diff(t):
        p,m = [moment(field_scf(f,x)[0]) for x in (t,-t)]
        return np.array([(p-m)/(2*t),(p+m-2*mu)/t**2])
    wide,fine = diff(h),diff(h/2)
    alpha,beta = (4*fine-wide)/3
    check(alpha,tensor[2,2],2.e-5)
    return np.array([mu,tensor[2,2],beta]),tensor,abs(wide-fine)

def binding(basis,ion):
    atom = gto.M(atom=molecules["F-"],spin=1,basis=basis,unit="Bohr",verbose=0)
    neutral = portable(scf.UHF(atom)).run(conv_tol=1.e-11)
    assert neutral.converged
    return neutral.e_tot-ion.e_tot,ion.mo_energy[ion.mo_occ>0].max(),neutral.spin_square()[0]

bases = ["6-31g","6-31g*","cc-pvdz","cc-pcvdz","aug-cc-pvdz"]
grid = {}
for name in molecules:
    for basis in bases:
        spec = {"O":basis,"H":"cc-pvdz"} if (basis=="cc-pcvdz" and name=="H2O") else basis
        f = reference(name,spec)
        values,tensor,drift = probe(f)
        grid[name,basis] = f.mol.nao,values,drift
        if name=="F-":
            check(tensor,np.eye(3)*tensor[2,2],1.e-6)
            check(values[[0,2]],0.,.001)
            print("  gap, HOMO / Eh, spin^2",binding(basis,f))
        if name+"/"+basis in psi4_values:
            check(values[:2],psi4_values[name+"/"+basis],2.e-5)
        print(name,basis,f.mol.nao,values,"step change",drift)
```

```text
CO 6-31g 18 [-0.2202588 12.4944496 22.1154232] step change [0.0000161 0.0047814]
```

```text
CO 6-31g* 28 [-0.1301494 12.1743792 19.4578286] step change [0.0000111 0.0051174]
```

```text
CO cc-pvdz 28 [-0.0915213 12.1698876 19.8557738] step change [0.0000079 0.0070989]
```

```text
CO cc-pcvdz 36 [-0.0911904 12.2246945 20.0114722] step change [0.0000074 0.0048456]
```

```text
CO aug-cc-pvdz 46 [-0.1015982 14.4174999 31.8086629] step change [0.0005118 0.0026552]
H2O 6-31g 13 [  1.0348955   4.4024241 -14.3807137] step change [0.0000546 0.0045507]
H2O 6-31g* 18 [ 0.8729414  4.9011591 -9.9939126] step change [0.000033  0.0034538]
```

```text
H2O cc-pvdz 24 [  0.8090905   5.0853895 -10.648189 ] step change [0.0000346 0.0033709]
H2O cc-pcvdz 28 [  0.8099985   5.0890911 -10.6164184] step change [0.0000343 0.0011385]
```

```text
H2O aug-cc-pvdz 41 [ 0.7863969  8.0484767 -5.0239563] step change [0.0002846 0.0066028]
  gap, HOMO / Eh, spin^2 (np.float64(-0.010678944049217876), np.float64(-0.07774658752808095), np.float64(0.7509058478321835))
F- 6-31g 9 [-0.         0.4516343 -0.0000001] step change [0.0000002 0.0000001]
  gap, HOMO / Eh, spin^2 (np.float64(-0.013231424231605615), np.float64(-0.07774658752807229), np.float64(0.7526262674273956))
F- 6-31g* 14 [-0.         1.7711616  0.       ] step change [0.0000002 0.       ]
  gap, HOMO / Eh, spin^2 (np.float64(-0.009256736714974068), np.float64(-0.08260775232514915), np.float64(0.7520058719516793))
F- cc-pvdz 14 [0.        0.8771121 0.       ] step change [0. 0.]
```

```text
  gap, HOMO / Eh, spin^2 (np.float64(-0.008725691041092887), np.float64(-0.0834436018230157), np.float64(0.7520315185873461))
F- cc-pcvdz 18 [-0.         0.8894317  0.       ] step change [0. 0.]
  gap, HOMO / Eh, spin^2 (np.float64(0.047190648845528926), np.float64(-0.18121543673925308), np.float64(0.7536415615173802))
F- aug-cc-pvdz 23 [ 0.         5.6183238 -0.       ] step change [0.0002368 0.       ]
```

## 4 · Can the ion hold the electron?

At fixed nuclei compare $`D_e=E(\mathrm{F},{}^2P)-E(\mathrm{F}^-,{}^1S)`$, taking the free electron at zero energy. A positive value favors attachment in this comparison. For the open-shell atom inspect $`\langle S^2\rangle`$ against 0.75. The frozen-orbital Koopmans estimate $`-\epsilon_{\mathrm{HOMO}}`$ omits relaxation of the neutral. For cc-pVDZ the orbital is negative even though the computed detachment energy is about −0.0093 hartree. Augmenting the basis changes the energy difference to about +0.0472 hartree. This is a model stability check, far from a precision electron affinity.

The spherical ion should have an isotropic polarizability and zero odd-rank electric dipole response tensors at the center. Its $`\alpha_{zz}`$ moves from about 0.88 to 5.62 au. A near-zero $`\beta`$ in both spaces is a symmetry result, so percentage errors would be meaningless. The charged dipole also depends on origin. Keep it fixed throughout.

## 5 · Break the combined error into controlled runs

For CO, compare a looser SCF, a 1% elongation and a change from RHF to all-electron MP2 separately. Recompute the field-dependent correlated energy so that the MP2 dipole includes the response discussed in Chapter 55. Report the four corners before combining them.

```python
from pyscf import mp
def correlated_mu(f,h=.0005):
    def energy(s):
        trial,E = field_scf(f,s)
        return E+mp.MP2(trial).kernel()[0]
    return (energy(-h)-energy(h))/(2*h)

corners = []
for basis in bases[2::2]:
    f = reference("CO",basis)
    loose = portable(scf.RHF(f.mol)).run(conv_tol=1.e-7,conv_tol_grad=1.e-4)
    assert loose.converged
    R = f.mol.atom_coords()
    R[1,2] *= 1.01
    moved = f.mol.set_geom_(R,unit="Bohr",inplace=False)
    stretch = portable(scf.RHF(moved)).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
    assert stretch.converged
    corners.append([moment(f),correlated_mu(f)])
    print(basis,"SCF and geometry increments / D",debye*(np.array(
          [moment(loose),moment(stretch)])-moment(f)))
corners = debye*np.array(corners)
print("Rows DZ and aug-DZ, columns HF and MP2 / D\n",corners)
print("Interaction / D",np.diff(np.diff(corners,axis=0),axis=1).item())
```

```text
cc-pvdz SCF and geometry increments / D [-0.0000559 -0.0552194]
```

```text
aug-cc-pvdz SCF and geometry increments / D [-0.0000914 -0.0555549]
Rows DZ and aug-DZ, columns HF and MP2 / D
 [[-0.2326239  0.3811568]
 [-0.2582368  0.2970777]]
Interaction / D -0.05846615646724787
```

The MP2 basis increment is around −0.084 D. At RHF it is about −0.026 D. Transferring the latter leaves a discrepancy of nearly 0.06 D even for this small molecule. That difference is much larger than the field-step drift in Chapter 55.

## 6 · Inspect the cost of changing the space

AO count is a reproducible size indicator. The dense response here stores a matrix with $`(n_o n_v)^2`$ elements. Factorization work grows as $`(n_o n_v)^3`$. Wall time also depends on integral screening, hardware and threading. The second panel compares each result with the augmented calculation in the **same property units**.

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

def basis_view(name="H2O",prop="alpha"):
    i = ["mu","alpha","beta"].index(prop)
    n,y,delta = zip(*(grid[name,b] for b in bases))
    y = np.array(y)[:,i]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    colors = [ink,coral,gold,"#7965a1",teal]
    for x,v,label,color in zip(n,y,bases,colors):
        a.scatter(x,v,s=55,color=color,label=label)
    a.set(xlabel="Spatial AO count",ylabel=prop+" / au",title=name+"   ·   "+prop)
    a.legend(fontsize=8,frameon=False,ncol=2,loc="upper left",bbox_to_anchor=(0,-.16))
    b.barh(bases,y-y[-1],color=colors)
    b.axvline(0,color=ink,lw=.8)
    b.set(title="Offset from aug-cc-pVDZ",xlabel="Signed difference / au")
    show(fig)
    if i:
        print("Step changes in basis order",np.array(delta)[:,i-1])
basis_view()
```

![Basis size versus molecular response and field step sensitivity](figures/58-basis-and-model-convergence-1.png)

```text
Step changes in basis order [0.0000546 0.000033  0.0000346 0.0000343 0.0002846]
```

Select CO and switch between alpha and beta. Now try water. The nonlinear response can change much more than the permanent dipole, even decreasing in magnitude when the linear response grows.

```python
_ = widgets.interact(basis_view,name=["H2O","CO","F-"],prop=["alpha","mu","beta"])
```

## 7 · Reading and next test

Read the [PySCF basis conventions](https://pyscf.org/user/gto.html) and compare the separate surveys by Hait and Head-Gordon for [dipoles](https://doi.org/10.1021/acs.jctc.7b01252) and [static polarizabilities](https://doi.org/10.1039/C8CP03569E). Trace the [restricted SCF implementation](https://pyscf.org/_modules/pyscf/scf/hf.html) from `get_hcore` through `get_veff` to `make_rdm1`.

**Research exercise.** Repeat the cc-pVXZ and aug-cc-pVXZ contrasts at triple zeta, then halve both field steps for $`\beta`$. Separate the last cardinal increment, diffuse increment and field drift. Pick an absolute target for each property before looking at the results. If the drift exceeds that target, tighten the field calculations before drawing a conclusion about basis quality.

[57 · Relativistic operators and picture change](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [59 · Experimental data and uncertainty](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md)
