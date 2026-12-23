# 35 · Optical rotation and dispersion

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/35-optical-rotation.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/35-optical-rotation.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/35-optical-rotation.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md)

**Can the computed sense of optical rotation depend on where we place the molecule?** Build two enantiomers of propylene oxide (methyloxirane), resolve the mixed electric–magnetic response, and calculate their optical rotatory dispersion. Use a deliberate origin displacement as a diagnostic. This chapter models isotropic, isolated molecules far from absorption.

## 1 · Specify the handedness before the calculation

The supplied coordinates in ångström are an S geometry generated from `C[C@H]1CO1` using RDKit ETKDGv3 and MMFF94. Atom 1 is the chiral carbon. In priority order its neighbors are oxygen 3, ring methylene 2, methyl 0 and hydrogen 7. The sign of the oriented determinant of the first three neighbors relative to the fourth reverses under a reflection. A rigid proper rotation leaves it unchanged. Reflect x to make R and solve the electronic problem again. The S or R descriptor alone does not predict the sign of optical rotation.

Use RHF/6-31G and all singlet TDHF roots from Chapter 31. This is a small basis for chiroptics. The difference between gauges will be part of the result. The geometry is embedded so Colab requires no conformer-generation software.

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


def oriented(atoms):
    xyz = np.array([x for symbol,x in atoms])
    return np.linalg.det(xyz[[3,2,0]]-xyz[7])
mirror = reflected(epoxide)
print("signed determinants / Å³",oriented(epoxide),oriented(mirror))
assert oriented(epoxide)>0
check(oriented(epoxide),-oriented(mirror))
S = chiral_model(epoxide,"6-31g")
R = chiral_model(mirror,"6-31g")
check(S[0].e_tot,R[0].e_tot,1e-8)
check(S[1],R[1],2e-6)
print("first five roots / eV",S[1][:5]*eV)
```

```text
signed determinants / Å³ 6.028131153694839 -6.028131153694839
```

```text
first five roots / eV [ 9.6734097 10.2614609 10.6882141 11.2264823 11.6031259]
```

## 2 · Track the imaginary unit

Use ground-to-state amplitudes throughout. For the electronic charge in atomic units, $`\mu=-r`$, $`p=-i\nabla`$ and $`m_G=-(r-G)\times p/2`$. The latter is the orbital moment in units of $`e\hbar/m_e`$. The electric quadrupole is relevant to oriented optical activity. Here the isotropic trace selects the electric dipole–magnetic dipole contribution.

Let $P=X+Y$, $Q=X-Y$ with $P^TQ=I$. Real, symmetric position integrals contract with the sum. The real skew matrices representing imaginary operators contract with the difference because interchanging the bra and ket reverses their signs. With occupied–virtual contractions implied,

```math
\mu^L_{0n}=-\sqrt2 P_n^T r,\quad
p_{0n}=i\sqrt2 Q_n^T d,\quad
m_{0n}=\frac{i}{2}\sqrt2 Q_n^T\ell_G .
```

Here `int1e_ipovlp` gives $`d_{ia}=\langle\nabla i|a\rangle=-\langle i|\nabla a\rangle`$, and `int1e_cg_irxp` gives $`\ell_G=\langle i|(r-G)\times\nabla|a\rangle`$. The factors of $`\sqrt2`$ are singlet spin normalization. In an exact local Hamiltonian $[H,r]=-ip$. Taking the ground-to-excited matrix element gives $`-\Omega_n r_{0n}=-ip_{0n}`$, so the velocity form is $`\mu^V_{0n}=-ip_{0n}/\Omega_n`$. The two forms need not agree in a finite orbital basis.

The Rosenfeld rotatory strength is a signed scalar

```math
R_n=\mathrm{Im}\,[\mu_{0n}\cdot m_{n0}]
=\mathrm{Im}\,[\mu_{0n}\cdot m_{0n}^*].
```

The electric moment is polar. The magnetic moment is axial. Under a real orthogonal transformation $U$, the latter transforms with an extra $`\det U`$. Therefore $`R_n`$ is unchanged by proper rotations and changes sign under reflection. Compute the two tensors independently.

```python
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

zero = np.zeros(3)
def strengths(model,origin):
    length,velocity,mag = chiral_moments(*model,origin)
    return np.array([rotatory_strength(t,mag) for t in (length,velocity)])
rs,rr = strengths(S,zero),strengths(R,zero)
print("S roots in eV, length and velocity strengths / au")
print(np.c_[S[1]*eV,rs.T][:8])
check(rs[:,:8],-rr[:,:8],2e-5)
```

```text
S roots in eV, length and velocity strengths / au
[[ 9.6734097 -0.0095878 -0.0116739]
 [10.2614609  0.0183225  0.0191263]
 [10.6882141  0.0527862  0.0316319]
 [11.2264823 -0.0171992 -0.0029815]
 [11.6031259  0.0121625  0.0052328]
 [12.1806572 -0.0470243 -0.0325765]
 [12.5218946  0.0110629  0.0130688]
 [12.7121217  0.3018998  0.2955752]]
```

## 3 · Obtain a specific rotation

A linear polarization is an equal superposition of the circular modes. After a path length $l$ their phases differ by $`2\pi l(n_L-n_R)/\lambda_0`$. The rotation is half that difference. Adopt positive rotation for a clockwise turn viewed toward the source, with the electric and magnetic signs above. The isotropic Rosenfeld sum combines both frequency branches

```math
\mathcal B(\omega)=\frac{2}{3}\sum_n\frac{R_n}{\Omega_n^2-\omega^2}.
```

The factor $1/3$ takes an orientational average. The denominator follows by subtracting the negative-frequency propagator from the positive one and dividing by $`\omega`$. This mixed response is distinct from the first hyperpolarizability often also denoted beta.

In the dilute limit the Rosenfeld formula for specific rotation, in degrees per dm per g/mL, is

```math
[\alpha]_\lambda=\frac{28800\pi^2 N_A}{M\lambda_\mathrm{cm}^2}
\,a_{0,\mathrm{cm}}^4\,\mathcal B(\omega).
```

Here $M$ is molar mass in g/mol and $`\lambda_\mathrm{cm}`$ the **vacuum** wavelength in cm. The coefficient includes 10 cm per dm and $`180/\pi`$ degrees per radian applied to the molecular rotation factor $`16\pi^3`$. The atomic-unit length factor is fourth power because of the electric–magnetic response convention. A factor two error occurs if the magnetic moment is entered in Bohr magnetons without conversion.

As a cross-check solve the driven electric problem without summing over states. At nonzero frequency the Chapter 31 solution satisfies $`X-Y=2\omega Q(\Omega^2-\omega^2 I)^{-1}P^T d_r`$. Contract it with the skew angular integral and divide the trace by $`3\omega`$ to obtain the same length-form $`\mathcal B`$.

```python
def specific_rotation(w,R,nm,molar_mass):
    """Undamped isotropic rotation in degrees dm^-1 (g/mL)^-1 below first pole."""
    from scipy import constants as c
    wavelength = np.asarray(nm,dtype=float)
    if np.any(wavelength<=0) or molar_mass<=0:
        raise ValueError("Positive wavelength and molar mass required")
    z = c.h*c.c*1e9/(c.physical_constants["Hartree energy"][0]*wavelength)
    if np.any(z>=np.min(w)):
        raise ValueError("Use the off-resonant region below the first pole")
    beta = (2./3)*np.sum(R/(w**2-z[...,None]**2),axis=-1)
    a0cm = c.physical_constants["Bohr radius"][0]*100
    return 28800*np.pi**2*c.Avogadro*a0cm**4*beta/(molar_mass*(wavelength*1e-7)**2)

mass = 58.08
a0cm = const.physical_constants["Bohr radius"][0]*100
conversion = 28800*np.pi**2*const.Avogadro*a0cm**4
print("factor when the wavenumber is in cm⁻¹",conversion)
check(conversion/1.343e-4,1.,.001)
def electric_route(f,nm):
    A,B,d = optical_blocks(f)
    O,V,gaps = orbital_space(f)
    with f.mol.with_common_origin(zero):
        ell = pair_vectors(O,V,f.mol.intor("int1e_cg_irxp",comp=3))
    z = hc/nm
    I = np.eye(len(A))
    L = np.block([[A-z*I,B],[B,A+z*I]])
    X,Y = np.split(np.linalg.solve(L,np.vstack([d,d])),2)
    mixed = np.sum(ell*(X-Y))/(3*z)
    return conversion*mixed/(mass*(nm*1e-7)**2)
nm = np.array([405.,532.,589.3,633.])
for label,r1,r2 in zip(("Length","Velocity"),rs,rr):
    s = specific_rotation(S[1],r1,nm,mass)
    r = specific_rotation(R[1],r2,nm,mass)
    print(label,"wavelength, S and R\n",np.c_[nm,s,r])
    check(s,-r,.003)
check(electric_route(S[0],589.3),specific_rotation(S[1],rs[0],589.3,mass),1e-5)
```

```text
factor when the wavenumber is in cm⁻¹ 0.0001342294053414858
Length wavelength, S and R
 [[405.        -86.9641939  86.9641939]
 [532.        -49.4456729  49.4456729]
 [589.3       -40.0929084  40.0929084]
 [633.        -34.6432287  34.6432287]]
Velocity wavelength, S and R
 [[ 405.        -105.6298945  105.6298945]
 [ 532.         -59.7517788   59.7517788]
 [ 589.3        -48.3942604   48.3942604]
 [ 633.         -41.789348    41.789348 ]]
```

## 4 · Move the magnetic origin and then move the molecule

Shift $G$ by a vector $a$. Since $`m_{G+a}=m_G+a\times p/2`$, the change in a velocity-form rotational strength vanishes for these real-orbital states. The momentum vector is imaginary with a common phase, and its scalar triple product with itself is zero. The length form requires the hypervirial relation to enforce the same cancellation. A discrepancy can survive with a finite basis. The velocity sum here is a state-by-state construction. A direct velocity response implementation must also address its spurious zero-frequency term.

Translate the molecule by **minus** the same vector and hold the origin at zero. The relative coordinates are identical to those for the original molecule with shifted origin. Re-solve to check that equivalence. Specify the origin in bohr and the geometry in ångström.

```python
from pyscf.data.nist import BOHR
a = np.array([2.,-3.,1.])
L,V,M = chiral_moments(*S,zero)
shifted = chiral_moments(*S,a)[2]
check(shifted-M,.5j*np.cross(a,S[1][:,None]*V),1.e-7)
moved = chiral_model([(s,np.array(x)-a*BOHR) for s,x in epoxide],"6-31g")
def pair_at(model,origin):
    return np.array([specific_rotation(model[1],r,589.3,mass) for r in strengths(model,origin)])
check(pair_at(S,a),pair_at(moved,zero),.003)
check(pair_at(S,a)[1],pair_at(S,zero)[1],1e-5)
print("length and velocity at zero",pair_at(S,zero))
print("length and velocity at shifted origin",pair_at(S,a))
```

```text
length and velocity at zero [-40.0929084 -48.3942604]
length and velocity at shifted origin [-109.9021871  -48.3942604]
```

## 5 · Sweep wavelength and origin

For a physically mirrored experiment reflect the origin vector as well. Otherwise the two finite-basis length calculations sample different relative origins. Use a displacement along the normalized direction of the previous test. The right panel shows the origin sensitivity of S at the selected wavelength.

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

direction = a/np.linalg.norm(a)
def rotation_view(gauge="Length",wavelength=589,offset=0):
    i = ["Length","Velocity"].index(gauge)
    nm = np.linspace(380.,780.,151)
    fig,(left,right) = plt.subplots(1,2,figsize=(9.9,3.8),layout="constrained")
    for model,sign,label,color in [(S,1,"S",teal),(R,-1,"R",coral)]:
        origin = offset*direction*np.array([sign,1,1])
        y = specific_rotation(model[1],strengths(model,origin)[i],nm,mass)
        left.plot(nm,y,color=color,label=label)
    left.axvline(wavelength,color="0.45",ls=":")
    left.set(xlabel="Vacuum wavelength / nm",title=gauge+"   ·   mirrored origins")
    positions = np.arange(-5,6)
    for k,label,color in [(0,"Length",ink),(1,"Velocity",teal)]:
        ends = [specific_rotation(S[1],strengths(S,t*direction)[k],wavelength,mass) for t in (0,1)]
        y = ends[0]+positions*(ends[1]-ends[0])
        right.plot(positions,y,color=color,label=label)
        right.scatter(offset,ends[0]+offset*(ends[1]-ends[0]),color=color)
    right.set(xlabel="Origin displacement / bohr",title=f"S   ·   {wavelength} nm")
    for ax in (left,right):
        ax.set_ylabel("Specific rotation / ° mL g⁻¹ dm⁻¹")
        ax.legend(frameon=False)
    show(fig)
rotation_view()
```

![Opposite optical rotations of propylene oxide enantiomers and finite basis gauge differences](figures/35-optical-rotation-1.png)

Compare the origin dependence with the difference between gauges. A horizontal velocity curve establishes an invariance property. Agreement with measured rotations would also require basis and correlation convergence, temperature and environmental information.

```python
_ = widgets.interact(rotation_view,gauge=["Length","Velocity"],wavelength=(380,780,1),offset=(-5,5,1))
```

**Exercise.** Repeat with STO-3G. Compare the 589.3 nm rotation, the two-gauge spread and the origin slope. Then truncate the state sum in order of excitation energy and check how much cancellation comes from the high-energy states.

**Sources.** [Origin dependence in length-gauge calculations](https://doi.org/10.1002/chir.23575), [Rosenfeld conversion and velocity form, Eqs. 22–25](https://doi.org/10.1039/D3CP01814H), [VeloxChem methyloxirane tutorial](https://veloxchem.org/docs/opt-act/) and [PySCF transition operators](https://pyscf.org/_modules/pyscf/tdscf/rhf.html).

[34 · Second hyperpolarizability and nonlinear optics](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/34-second-hyperpolarizability.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [36 · Circular dichroism](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/36-circular-dichroism.md)
