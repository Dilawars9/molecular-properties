# 36 · Circular dichroism

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/36-circular-dichroism.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/36-circular-dichroism.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [35 · Optical rotation and dispersion](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md)

**How can two samples absorb the same amount of ordinary light yet have opposite circular dichroism?** Simulate electronic circular dichroism (ECD) of both methyloxirane enantiomers and two neutral alanine conformers. Calculate complex transition products, compare them with PySCF operator contractions, and build absorption and signed difference spectra on the same energy axis.

## 1 · Follow electric and magnetic amplitudes

Define $`\Delta\epsilon=\epsilon_L-\epsilon_R`$ and adopt the circular-polarization convention of the [VeloxChem optical activity derivation](https://veloxchem.org/docs/opt-act/). In the electric and magnetic dipole approximation the transition amplitude contains $`\mu\cdot E + m\cdot B`$. For a plane wave propagating along z, $`B=\hat z\times E/c`$. The two circular electric polarizations $`(\hat x\pm i\hat y)/\sqrt2`$ are eigenvectors of the cross product with opposite imaginary eigenvalues. Squaring the amplitude gives electric and magnetic squares independent of handedness and an interference term with opposite signs. For an isotropic sample the orientational average of each dyad contracts to a trace divided by three.

Use one direction for **both** transition arrays, from ground to excited state. Hermiticity gives the return amplitude by complex conjugation. With energies in hartree,

```math
f_n=\frac23\Omega_n\sum_k|\mu_{0n,k}|^2,\qquad
R_n=\mathrm{Im}\sum_k\mu_{0n,k}m_{0n,k}^* .
```

The two quantities need not be large for the same transition. For real singlet orbitals the magnetic amplitude is imaginary, yet it is exactly this part that the interference measures.

## 2 · Rebuild the transition moments

Use the S epoxide of Chapter 35 at RHF/6-31G. For the two gas-phase S-alanine structures use RHF/STO-3G to limit the dense matrices. These are neutral NH₂–CH(CH₃)–COOH conformers, without a solvent or zwitterion. The embedded geometries were generated using ETKDGv3 and MMFF94 from `N[C@@H](C)C(=O)O`. A and B are distinct local force-field minima. They are separate examples without assumed populations.

Construct the full positive TDHF spectrum as in Chapter 31. Symmetric electric integrals use $P=X+Y$. Skew momentum and angular momentum integrals use $Q=X-Y$. Use a nuclear-charge center as origin for each geometry. A consistently reflected origin matters for the length gauge.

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


epoxide = [
    ("C",(-1.19832668,0.21897967,-0.02970405)),
    ("C",(0.01441718,-0.46997893,0.48464193)),
    ("C",(1.39391635,0.06043512,0.20265103)),
    ("O",(0.74604926,0.27049778,1.46723216)),
    ("H",(-2.03812609,0.06536682,0.65491403)),
    ("H",(-1.47567376,-0.18839911,-1.00667905)),
    ("H",(-1.04295680,1.29707336,-0.14170510)),
    ("H",(-0.12344431,-1.53066268,0.64300064)),
    ("H",(1.50524812,0.91690181,-0.45006945)),
    ("H",(2.21889673,-0.64021383,0.17696297)),
]


alanine1 = [
    ("N",(-0.53291159,1.37855787,-0.51883319)),
    ("C",(-0.29875930,0.23906109,0.39869750)),
    ("C",(-1.32041167,-0.85334346,0.11566214)),
    ("C",(1.12891564,-0.30581315,0.25673434)),
    ("O",(1.52501935,-1.41360864,0.58111224)),
    ("O",(1.99809213,0.59851518,-0.25224698)),
    ("H",(0.26189725,2.01582665,-0.41161874)),
    ("H",(-0.45766977,1.04403197,-1.48006430)),
    ("H",(-0.40800460,0.59849101,1.42747326)),
    ("H",(-2.34319752,-0.47442328,0.21720556)),
    ("H",(-1.20385906,-1.26058345,-0.89530697)),
    ("H",(-1.20268648,-1.68594816,0.81800158)),
    ("H",(2.85357560,0.11923636,-0.25681644)),
]


alanine2 = [
    ("N",(-0.67224903,0.96795807,-0.95642031)),
    ("C",(-0.30023613,0.14862157,0.21557789)),
    ("C",(-0.98252389,-1.20775541,0.11277422)),
    ("C",(1.22300783,-0.00396866,0.30458556)),
    ("O",(1.84717920,-0.98111729,0.68574660)),
    ("O",(1.88251435,1.13234588,-0.02730935)),
    ("H",(-0.09070904,1.80964476,-0.94269878)),
    ("H",(-1.63723668,1.27716233,-0.85840944)),
    ("H",(-0.62424233,0.66034540,1.12886708)),
    ("H",(-0.75066202,-1.82571276,0.98729606)),
    ("H",(-2.07148180,-1.10070042,0.06015660)),
    ("H",(-0.64883298,-1.75881985,-0.77408980)),
    ("H",(2.82547251,0.88199637,0.06392365)),
]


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

def reflected(atoms):
    return [(symbol,(-x,y,z)) for symbol,(x,y,z) in atoms]

def chiral_model(atoms,basis):
    f = closed(atoms,basis)
    A,B,d = optical_blocks(f)
    w,P,Q = paired_modes(A,B)
    return f,w,P,Q


def chiral_moments(mf,w,P,Q,origin):
    """Ground-to-state electric (length, velocity) and orbital magnetic moments."""
    m = mf.mol
    O,V,_ = orbital_space(mf)
    with m.with_common_origin(np.array(origin,dtype=float)):
        r = pair_vectors(O,V,m.intor("int1e_r",comp=3))
        ell = pair_vectors(O,V,m.intor("int1e_cg_irxp",comp=3))
    grad = pair_vectors(O,V,m.intor("int1e_ipovlp",comp=3))
    length = -np.sqrt(2)*P.T@r
    p = 1j*np.sqrt(2)*Q.T@grad
    velocity = -1j*p/w[:,None]
    magnetic = .5j*np.sqrt(2)*Q.T@ell
    return length,velocity,magnetic

def rotatory_strength(electric,magnetic):
    """Both arrays store <0|operator|n>. Return signed electronic strengths."""
    return np.imag(np.sum(electric*np.conj(magnetic),axis=-1))

def transitions(model):
    f,w,P,Q = model
    m = f.mol
    center = np.average(m.atom_coords(),axis=0,weights=m.atom_charges())
    return chiral_moments(f,w,P,Q,center)
specs = {"Epoxide":(epoxide,"6-31g"),"Alanine A":(alanine1,"sto-3g"),
         "Alanine B":(alanine2,"sto-3g")}
models = {}
for name,(atoms,basis) in specs.items():
    model = chiral_model(atoms,basis)
    mirror = chiral_model(reflected(atoms),basis)
    check(model[1],mirror[1],3e-6)
    models[name] = model,mirror
    L,V,M = transitions(model)
    w = model[1]
    strength = 2*w*np.sum(abs(L)**2,axis=1)/3
    print(name,"eV, oscillator strength, R length and velocity")
    print(np.column_stack([w*eV,strength,rotatory_strength(L,M),rotatory_strength(V,M)])[:5])
```

```text
Epoxide eV, oscillator strength, R length and velocity
[[ 9.6734097  0.0028641 -0.0089945 -0.0116739]
 [10.2614609  0.0057447  0.0180105  0.0191263]
 [10.6882141  0.1203255  0.0478481  0.0316319]
 [11.2264823  0.291852  -0.0088006 -0.0029815]
 [11.6031259  0.0430165  0.0131615  0.0052328]]
```

```text
Alanine A eV, oscillator strength, R length and velocity
[[ 5.2573437  0.0005364 -0.0046461 -0.007254 ]
 [ 9.2474289  0.0028979 -0.0225278 -0.0109653]
 [10.0267465  0.151455  -0.0011663  0.000013 ]
 [12.1058126  0.0219766 -0.0150653 -0.0269007]
 [13.5883076  0.0049729  0.0337866  0.0347708]]
```

```text
Alanine B eV, oscillator strength, R length and velocity
[[ 5.3265781  0.0004353 -0.00271   -0.0018919]
 [ 9.4314546  0.0050934 -0.0440781 -0.011661 ]
 [10.0006578  0.1643132  0.0193326  0.0057023]
 [11.6558663  0.0246887  0.003198  -0.0009429]
 [13.311488   0.0082889 -0.0118535 -0.0040692]]
```

## 3 · Check root normalization and operator conventions

A second route uses PySCF's `get_ab` and the doubled generalized problem $`H u=\Omega\,\eta u`$, with $`\eta=\mathrm{diag}(I,-I)`$. The metric is indefinite, so avoid calling a positive-definite generalized solver with $`\eta`$ as the second matrix. At this stable reference $H$ is positive definite. Reverse the pencil to solve $`\eta u=(1/\Omega)H u`$. The largest positive reciprocal eigenvalues give the lowest excitations. Compare four roots with the Cholesky construction.

To test operator conventions, pass our amplitudes to PySCF's transition routines. In its restricted convention $X^T X-Y^T Y=1/2$ for a single state, so supply $`(P\pm Q)/\sqrt8`$. The current RHF interface returns the transition **position**, a real array for the imaginary velocity operator and a magnetic array requiring a factor $-i/2$ in our convention. Test the actual vectors. A consistently wrong overall sign could survive checks of oscillator strengths alone.

```python
from pyscf.tdscf import rhf as td_rhf
model = models["Epoxide"][0]
f,w,P,Q = model
A,B = [t.reshape(len(w),len(w)) for t in td_rhf.get_ab(f)]
H = np.block([[A,B],[B,A]])
metric = np.diag(np.r_[np.ones(len(w)),-np.ones(len(w))])
inv = eigh(metric,H,subset_by_index=(len(H)-4,len(H)-1),eigvals_only=True)
check(1/inv[::-1],w[:4],1e-7)
td = f.TDHF()
shape = orbital_space(f)[2].shape
td.xy = [((p+q).reshape(shape)/np.sqrt(8),(p-q).reshape(shape)/np.sqrt(8))
         for p,q in zip(P.T[:4],Q.T[:4])]
td.e = w[:4]
L,V,M = transitions(model)
check(L[:4],-td.transition_dipole())
check(V[:4],-td.transition_velocity_dipole()/td.e[:,None])
check(M[:4],-.5j*td.transition_magnetic_dipole())
print("independent reciprocal-pencil roots / eV",eV/inv[::-1])
```

```text
independent reciprocal-pencil roots / eV [ 9.6734097 10.2614609 10.6882141 11.2264823]
```

## 4 · Break a formula deliberately

Replace every excited ket by $`e^{i\phi_n}|n\rangle`$. Both stored transition arrays acquire that phase. The return amplitude contributes the inverse phase, so $`R_n`$ stays unchanged. Multiplying two outgoing amplitudes instead leaves $`e^{2i\phi_n}`$. A sign flip alone would miss this bug because $(-1)^2=1$. Choose general complex phases.

An electric vector acquires $U$ under reflection, whereas the axial magnetic vector acquires $`\det(U)U`$. Consequently $`f_n`$ is unchanged and $`R_n`$ reverses. For a nearly degenerate cluster, individual states can rotate into one another. Compare the sum over that cluster or a broadened curve.

```python
phase = np.exp(1j*np.random.default_rng(36).uniform(0,2*np.pi,(len(w),1)))
check(rotatory_strength(phase*L,phase*M),rotatory_strength(L,M))
wrong = np.imag(np.sum((phase*L)*(phase*M),axis=1))
print("wrong product, largest error",np.max(abs(wrong-rotatory_strength(L,M))))
for name,(s,r) in models.items():
    left = transitions(s)
    right = transitions(r)
    for E1,E2 in zip(left[:2],right[:2]):
        check(np.sum(abs(E1[:5])**2,axis=1),np.sum(abs(E2[:5])**2,axis=1),2e-5)
        check(rotatory_strength(E1,left[2])[:5],-rotatory_strength(E2,right[2])[:5],2e-5)
```

```text
wrong product, largest error 0.6905494153552156
```

## 5 · From discrete lines to decadic molar coefficients

Let $`G_s(E-\Omega_n)`$ be a Gaussian normalized per hartree with standard deviation $s$. Retain all roots before selecting the displayed range. With the fine structure constant $`\alpha_\mathrm{fs}`$ and $`a_0`$ in cm, the ordinary electric-dipole absorption and circular difference cross sections are

```math
\sigma(E)=2\pi^2\alpha_\mathrm{fs}a_0^2\sum_n f_n G_s(E-\Omega_n),
```

```math
\Delta\sigma(E)=\frac{16\pi^2}{3}\alpha_\mathrm{fs}^2a_0^2
\sum_n\Omega_n R_n G_s(E-\Omega_n).
```

One way to check the relative prefactor is to take the ratio for a single isolated transition. The oscillator strength definition reduces it to $`4\alpha_\mathrm{fs} R_n/|\mu_{0n}|^2`$, just the electric–magnetic cross term over the electric square. The $1/c$ factor becomes $`\alpha_\mathrm{fs}`$ in atomic units. The $`\Omega_n`$ multiplier matters when neighboring positive and negative lines overlap.

For a concentration $C$ in mol/L the number density in cm⁻³ is $`N_A C/1000`$. Equating $`I/I_0=\exp(-N\sigma l)`$ to $`10^{-\epsilon C l}`$ gives $`\epsilon=N_A\sigma/(1000\ln10)`$ for path length in cm. Changing a plot label from hartree to eV does not change a cross section evaluated at a specified energy. The Gaussian below is normalized **before** the display conversion.

```python
def ecd_bands(grid,w,electric,magnetic,width):
    """Unit-area Gaussian smoothing. All energies and standard deviation in hartree."""
    if width<=0:
        raise ValueError("Positive standard deviation required")
    strength = rotatory_strength(electric,magnetic)
    oscillator = (2./3)*w*np.sum(abs(electric)**2,axis=1)
    u = (np.asarray(grid)[:,None]-w)/width
    kernels = np.exp(-.5*u*u)/(width*np.sqrt(2*np.pi))
    return kernels@oscillator,kernels@(w*strength)

from scipy.integrate import trapezoid
def spectra(model,x,gauge,width):
    L,V,M = transitions(model)
    electric = L if gauge=="Length" else V
    bands,ecd = ecd_bands(x/eV,model[1],electric,M,width/eV)
    a0cm = const.physical_constants["Bohr radius"][0]*100
    factor = const.Avogadro*a0cm**2/(1000*np.log(10))
    return factor*2*np.pi**2*const.alpha*bands,factor*(16*np.pi**2/3)*const.alpha**2*ecd

grid = np.linspace(3.,16.,901)
for name,(s,r) in models.items():
    ordinary,difference = spectra(s,grid,"Velocity",.2)
    same,opposite = spectra(r,grid,"Velocity",.2)
    check(ordinary,same,.05)
    check(difference,-opposite,.001)
    print(name,"peak |Δε| in displayed interval",max(abs(difference)))
small = np.linspace(w[0]-.15,w[3]+.15,2001)
fband,rband = ecd_bands(small,w[:4],L[:4],M[:4],.005)
check(trapezoid(fband,small),np.sum(2*w[:4]*np.sum(abs(L[:4])**2,axis=1)/3))
check(trapezoid(rband,small),w[:4]@rotatory_strength(L[:4],M[:4]))
```

```text
Epoxide peak |Δε| in displayed interval 270.54964360611433
Alanine A peak |Δε| in displayed interval 46.962865946120246
Alanine B peak |Δε| in displayed interval 21.45767442015532
```

## 6 · Separate conformer and gauge sensitivity

Compare A and B in one gauge first. Then hold A fixed and switch gauge. Both changes can be large in the small orbital space. These are sensitivity tests. The alanine calculation omits diffuse and continuum states and cannot assign experimental bands quantitatively. At high energy the Gaussian curves are a representation of a discrete basis spectrum.

A racemate cancels the difference signal when enantiomers have the same conditions and populations. The ordinary absorption remains. The top curves should therefore overlap. The bottom curves should be opposite.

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

def cd_view(sample="Epoxide",gauge="Velocity",width=.2):
    fig,(a,b) = plt.subplots(2,1,figsize=(9.3,5.2),sharex=True,layout="constrained")
    for system,label,color,style in zip(models[sample],["S","R"],[teal,coral],["-","--"]):
        y,dy = spectra(system,grid,gauge,width)
        a.plot(grid,y/1000,color=color,ls=style,lw=2,label=label)
        b.plot(grid,dy,color=color,ls=style,lw=1.8)
    a.set(title=f"{sample}   ·   {gauge} gauge   ·   Gaussian σ = {width:.2f} eV",
          ylabel="ε / 10³ M⁻¹ cm⁻¹")
    a.legend(frameon=False,ncol=2)
    b.axhline(0,color="0.6",lw=.7)
    b.set(xlabel="Photon energy / eV",ylabel="Δε / M⁻¹ cm⁻¹",xlim=(3,16))
    show(fig)
cd_view()
```

![Absorption and signed circular dichroism of mirror-related methyloxirane structures](figures/36-circular-dichroism-1.png)

Explore the first alanine peak and the higher-energy cluster separately. Increasing the width can erase a close pair of opposite signs even while their ordinary absorption adds.

```python
_ = widgets.interact(cd_view,sample=list(specs),gauge=["Velocity","Length"],width=(.08,.5,.02))
```

**Exercise.** Construct an adjustable 70:30 conformer mixture at fixed handedness by averaging the two spectra, then mix equal amounts of its mirror. Apply the same kernel and grid to every component. Explain why averaging the geometries first would not give the same result.

**Beyond this chapter.** Vibrational circular dichroism requires nuclear-motion derivatives, including atomic axial tensors. An electronic transition moment and a vibrational frequency cannot replace them. See the [VeloxChem optical activity derivation](https://veloxchem.org/docs/opt-act/), [gas-phase amino acid measurements](https://doi.org/10.1038/s41467-022-28184-0), [PySCF RHF transition routines](https://pyscf.org/_modules/pyscf/tdscf/rhf.html) and [a recent vibrational circular dichroism study](https://pubmed.ncbi.nlm.nih.gov/41870167/).

[35 · Optical rotation and dispersion](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [37 · Mulliken and Löwdin populations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
