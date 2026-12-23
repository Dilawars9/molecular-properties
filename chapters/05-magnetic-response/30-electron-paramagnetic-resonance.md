# 30 · Electron paramagnetic resonance

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/30-electron-paramagnetic-resonance.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/30-electron-paramagnetic-resonance.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [27 · Absolute nuclear shielding](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/27-nuclear-shielding.md)

**Which parts of an EPR spectrum can you predict from a spin density?** Build a doublet methyl radical in PySCF, calculate the proton contact interaction and assemble a spin Hamiltonian. Then use a published anisotropic parameter set for trapped nitric oxide. The difference between these two routes matters whenever spin–orbit coupling or the environment controls the spectrum.

## 1 · A spin at a nucleus

Use planar methyl with 1.079 Å C–H bonds, ¹²C and three ¹H nuclei. Neutral CH₃ has nine electrons. PySCF `spin=1` means $`N_\alpha-N_\beta=1`$, corresponding to the highest projection of a doublet. With one-electron occupations, form the two density matrices

```math
P^\tau=C^\tau_\mathrm{occ}(C^\tau_\mathrm{occ})^\dagger,\qquad
\rho_s(R_A)=\sum_{pq}\chi_p(R_A)(P^\alpha-P^\beta)_{pq}\chi_q(R_A).
```

The overlap trace counts a net one electron, but a local value can be negative. The singly occupied out-of-plane orbital has a node at every in-plane proton. Relaxation of the other orbitals can polarize the C–H bonds, producing a nonzero contact even there. Check $`\langle S^2\rangle`$ against $S(S+1)=0.75$ and keep the unrestricted result visible.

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
angles = np.arange(3)*2*np.pi/3
atoms = [("C",(0.,0.,0.))]+[("H",(1.079*np.cos(t),1.079*np.sin(t),0.)) for t in angles]
m = gto.M(atom=atoms,unit="Angstrom",spin=1,basis="cc-pvdz",verbose=0)
f = portable(scf.UHF(m))
f.conv_tol,f.conv_tol_grad = 1.e-12,1.e-8
f.kernel()
assert f.converged
def spin_at_sites(f):
    P = []
    for C,n in zip(f.mo_coeff,f.mo_occ):
        O = C[:,n>0]
        P.append(O@O.conj().T)
    check(P,f.make_rdm1())
    D = P[0]-P[1]
    check(np.trace(D@f.get_ovlp()),f.mol.spin)
    ao = f.mol.eval_gto("GTOval",f.mol.atom_coords())
    return np.einsum("ap,pq,aq->a",ao,D,ao)
rho = spin_at_sites(f)
print("electron counts",m.nelec,"<S²>, effective multiplicity",f.spin_square())
print("carbon followed by protons, spin density / bohr⁻³",rho)
check(rho[1:],rho[1],1e-6)
```

```text
electron counts (5, 4) <S²>, effective multiplicity (np.float64(0.7612063832202951), np.float64(2.011175162157981))
carbon followed by protons, spin density / bohr⁻³ [ 0.203257  -0.0253381 -0.0253381 -0.0253381]
```

## 2 · Turn a point density into MHz

The contact field of an electron magnetic dipole contributes $`2\mu_0\boldsymbol\mu_e\delta(r)/3`$. Since $`\boldsymbol\mu_e=-g_e\mu_B S`$ with positive $`g_e`$ here, the energy $`-\boldsymbol\mu_N\cdot B_e`$ gives a positive prefactor for a proton. In a highest-projection state the spin density along z is $`\rho_s/2`$. Divide by $S$ to recover the operator coefficient. For density in inverse cubic bohr,

```math
A_\mathrm{FC}(\mathrm{MHz})=
\frac{2\mu_0}{3h}\frac{g_e\mu_B g_N\mu_N}{10^6 a_0^3}
\frac{\rho_s(R_A)}{2S}.
```

Here $`\mu_N`$ denotes the nuclear magneton. A hydrogenic 1s orbital with fixed nucleus has density $`1/\pi`$ at the origin. The corresponding point-contact estimate should be around 1.42 GHz. The test is intentionally approximate because it excludes finite mass, nuclear structure and radiative corrections. For the methyl protons a second route uses the Cartesian trace of the spin operator integrals from Chapter 29.

```python
def contact_mhz(spin_density,nuclear_g,spin=.5):
    """Point-nucleus Fermi contact from alpha-minus-beta density in bohr^-3."""
    from scipy import constants as c
    if spin<=0:
        raise ValueError("Use the highest projection of a nonzero spin")
    ge = abs(c.physical_constants["electron g factor"][0])
    muB = c.physical_constants["Bohr magneton"][0]
    muN = c.physical_constants["nuclear magneton"][0]
    a0 = c.physical_constants["Bohr radius"][0]
    return (2*c.mu_0/3)*ge*muB*nuclear_g*muN*np.asarray(spin_density)/(2*spin*c.h*a0**3*1e6)

from pyscf.data import gyro
gH = gyro.get_nuc_g_factor("H")
A_H = contact_mhz(1/np.pi,gH)
check(A_H,1420.,5.)
spin_dm = f.make_rdm1()[0]-f.make_rdm1()[1]
for site in range(1,4):
    with m.with_rinv_origin(m.atom_coord(site)):
        a = m.intor("int1e_sa01sp",comp=12).reshape(3,4,m.nao,m.nao)[:,:3]
    contact = -np.trace(a,axis1=0,axis2=1)/3
    check(np.sum(contact*spin_dm),4*np.pi*rho[site]/3,1e-6)
A = contact_mhz(rho[1:],gH)
print("point hydrogen check / MHz",A_H)
print("methyl proton contact / MHz",A)
```

```text
point hydrogen check / MHz 1422.8075752029076
methyl proton contact / MHz [-113.2583331 -113.2583331 -113.2583331]
```

## 3 · Construct the full spin space

Work in frequency units, dimensionless spin matrices and positive electron g values. Write

```math
H/h=(\mu_B/h)B^T g S-\sum_k(g_k\mu_N/h)B^T I_k+
\sum_k S^T A_k I_k.
```

Here $B$ is in tesla. Divide magneton frequencies by a million to use MHz throughout. With descending $m$, the raising operator has $`\langle m+1|J_+|m\rangle=\sqrt{J(J+1)-m(m+1)}`$ on the first superdiagonal. Set $`J_x=(J_++J_-)/2`$ and $`J_y=(J_+-J_-)/(2i)`$. In Python `2j` denotes the imaginary number $2i$.

Each operator acts on its own tensor factor with identities elsewhere. Methyl therefore needs $`2\times2^3=16`$ states after omitting spin-zero carbon. Nitric oxide with ¹⁴N and ¹⁶O needs $`2\times3=6`$. The number of states grows multiplicatively.

```python
def spin_operators(j):
    """Dimensionless x,y,z matrices in descending m order."""
    if j<0 or not float(2*j).is_integer():
        raise ValueError("Expected nonnegative integer or half-integer spin")
    m = j-np.arange(int(2*j)+1)
    plus = np.diag(np.sqrt(j*(j+1)-m[1:]*(m[1:]+1)),1)
    return np.array([(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)])

def spin_system(g,nuclei):
    """Return H0 and field slopes in MHz and MHz/T for S=1/2.
    Each nucleus is (spin, signed nuclear g factor, hyperfine matrix in MHz).
    """
    from scipy import constants as c
    from functools import reduce
    spins = [.5]+[n[0] for n in nuclei]
    identities = [np.eye(int(2*j+1)) for j in spins]
    def local(k):
        def lift(op):
            mats = identities.copy()
            mats[k] = op
            return reduce(np.kron,mats)
        return np.array([lift(op) for op in spin_operators(spins[k])])
    S = local(0)
    def mhz(name):
        return c.physical_constants[name][0]/c.h/1e6
    slope = mhz("Bohr magneton")*np.einsum("ab,bij->aij",g,S)
    H0 = np.zeros_like(S[0])
    for k,(_,gn,A) in enumerate(nuclei,1):
        I = local(k)
        slope -= gn*mhz("nuclear magneton")*I
        H0 += np.einsum("ab,aij,bjk->ik",A,S,I,optimize=True)
    return H0,slope

for j in [.5,1.]:
    X,Y,Z = spin_operators(j)
    check(X@Y-Y@X,1j*Z)
    check(X@X+Y@Y+Z@Z,j*(j+1)*np.eye(len(X)))
from scipy import constants as const
ge = abs(const.physical_constants["electron g factor"][0])
beta = const.physical_constants["Bohr magneton"][0]/const.h/1e6
Bfree = 9500/(ge*beta)
free = spin_system(ge*np.eye(3),[])
def levels(system,B):
    H0,slope = system
    H = H0+B*slope[2]
    check(H,H.conj().T)
    return np.linalg.eigvalsh(H)
check(np.ptp(levels(free,Bfree)),9500.)
print("free-spin resonance at 9.5 GHz / mT",1000*Bfree)
```

```text
free-spin resonance at 9.5 GHz / mT 338.98363887083724
```

## 4 · Supply the pieces that spin density cannot determine

**Methyl.** Use the vacuum B3LYP/EPRIII principal g values reported by [Benetis and co-workers](https://doi.org/10.1021/acs.jpca.5b05648), z normal to the methyl plane. Combine them with our UHF isotropic proton contacts. This mixed model omits the anisotropic proton hyperfine interaction. The g shifts are imported electronic structure results.

**Nitric oxide.** Use the trapped NO center reported for W- and N-doped titanium dioxide in [Gorman and co-workers, section 3.2](https://doi.org/10.3390/catal11111305). Use ¹⁴N with $I=1$. The reported hyperfine components are magnitudes, with the first below 2.8 MHz. For this model take the first as zero, other signs positive, and align the g and A axes in the listed order. Neglect the nitrogen quadrupole interaction. This parameter set is specific to a trapped center. A gas-phase NO radical has orbital degeneracy and requires a different treatment.

For the methyl high-field limit, retaining only $`S_z I_{kz}`$ makes the allowed transitions depend on $`\sum m_{Ik}`$. The generating polynomial $(1+x)^3$ yields multiplicities 1, 3, 3, 1. Exact diagonalization below keeps the omitted transverse terms as well.

```python
gMe = np.diag([2.002993,2.002993,2.002231])
gNO = np.diag([2.001,1.998,1.921])
NO_A = np.diag([0.,89.7,26.9])
nuclei = [(.5,gH,A.mean()*np.eye(3)) for k in range(3)]
systems = {"NO":spin_system(gNO,[(1.,gyro.get_nuc_g_factor("N"),NO_A)]),
           "CH₃":spin_system(gMe,nuclei)}
for label,system in systems.items():
    print(label,len(levels(system,Bfree)),"states")
uncoupled = spin_system(ge*np.eye(3),[(.5,gH,np.zeros((3,3)))])
e = levels(uncoupled,Bfree)
check(e[2:]-e[:2],9500.)
from itertools import product
mI,multiplicity = np.unique(np.sum(list(product([-.5,.5],repeat=3)),axis=1),return_counts=True)
check(multiplicity,[1,3,3,1])
print("first-order methyl fields along z / mT",(9500-mI*A.mean())/(beta*gMe[2,2])*1000)
```

```text
NO 6 states
CH₃ 16 states
first-order methyl fields along z / mT [332.936313  336.9778304 341.0193478 345.0608651]
```

## 5 · Simulate a continuous-wave experiment

Choose a field direction $`n=(\sin\theta,0,\cos\theta)`$ and a transverse microwave polarized along y. The transition operator is $`T=\partial(H/h)/\partial B_y`$. If $V$ diagonalizes the static Hamiltonian, evaluate $`V^\dagger T V`$. At high temperature the population difference between levels is proportional to the frequency gap divided by the Hilbert-space dimension $d$. Dropping common factors, at fixed $`\nu_0`$ the field-swept absorption is

```math
S(B)\propto\sum_{i\lt j}\frac{\nu_{ji}}{d}
|(V^\dagger T V)_{ij}|^2
\frac{\exp[-(\nu_{ji}-\nu_0)^2/(2s^2)]}{s}.
```

Use an illustrative Gaussian standard deviation $s=5$ MHz. Evaluate directly on a field grid. No separate frequency-to-field conversion of a normalized stick area is applied. For small modulation, a phase-sensitive continuous-wave experiment approximately records the field derivative. Differentiate numerically. At zero coupling a spectator nuclear spin doubles the number of electron transitions but halves the weight per level, giving the same curve.

```python
def epr_sweep(system,fields,angle,microwave=9500.,sigma=5.):
    """Relative high-temperature absorption at fixed microwave frequency in MHz."""
    if sigma<=0 or microwave<=0:
        raise ValueError("Use positive frequency and Gaussian width in MHz")
    H0,slope = system
    t = np.deg2rad(angle)
    Z = np.sin(t)*slope[0]+np.cos(t)*slope[2]
    H = H0+np.asarray(fields)[:,None,None]*Z
    energies,V = np.linalg.eigh(H)
    transitions = V.conj().swapaxes(-1,-2)@slope[1]@V
    i,j = np.triu_indices(len(H0),k=1)
    gap = energies[:,j]-energies[:,i]
    weight = abs(transitions[:,i,j])**2*gap/len(H0)
    return (weight*np.exp(-.5*((gap-microwave)/sigma)**2)).sum(axis=1)/sigma

fields = np.linspace(.322,.365,861)
isolated = epr_sweep(free,fields,0)
check(epr_sweep(uncoupled,fields,0)/isolated.max(),isolated/isolated.max(),1e-9)
check(fields[isolated.argmax()],Bfree,3e-5)
from scipy.signal import find_peaks
signal = epr_sweep(systems["CH₃"],fields,0)
peaks,_ = find_peaks(signal,height=.1*signal.max(),distance=15)
print("exact methyl peaks / mT",fields[peaks]*1000)
assert len(peaks)==4
```

```text
exact methyl peaks / mT [332.9  336.95 341.   345.05]
```

## 6 · Rotate the field

The left panel is the normalized derivative. The right follows the electronic Zeeman center $`B_\mathrm{res}=\nu_0/[(\mu_B/h)|g^Tn|]`$ with hyperfine interactions switched off. The xz plane connects axes 3 and 1. Select yz to rotate toward the large second nitrogen component. The microwave polarization changes from y to x to remain transverse.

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

def epr_view(radical="NO",angle=15,plane="xz"):
    H0,slope = systems[radical]
    order = [0,1,2] if plane=="xz" else [1,0,2]
    y = epr_sweep((H0,slope[order]),fields,angle)
    dy = np.gradient(y,fields)
    g = gNO if radical=="NO" else gMe
    grid = np.arange(91)
    n = np.stack([np.sin(np.deg2rad(grid)),grid*0.,np.cos(np.deg2rad(grid))],axis=1)
    center = 9500e3/(beta*np.linalg.norm(n[:,order]@g,axis=1))
    fig,(a,b) = plt.subplots(1,2,figsize=(9.8,3.7),layout="constrained")
    a.plot(fields*1000,dy/max(abs(dy)),color=ink)
    half = 8 if radical=="CH₃" else 3
    a.set(xlim=(center[angle]-half,center[angle]+half),xlabel="Static field / mT",
          ylabel="Normalized derivative",title=f"{radical}   ·   {plane}   ·   9.5 GHz   ·   {angle}°")
    b.plot(grid,center,color=teal,lw=2)
    b.scatter(angle,center[angle],color=coral,s=65,zorder=4)
    b.ticklabel_format(useOffset=False,axis="y")
    b.set(xlabel="Angle from z / degrees",ylabel="Electronic resonance / mT",title="Zeeman center")
    show(fig)
epr_view()
```

![Field-swept spin Hamiltonian spectrum and angle dependence of trapped nitric oxide](figures/30-electron-paramagnetic-resonance-1.png)

Look at NO near 90 degrees in the xz plane, then select yz. The unresolved first hyperfine component and the assumed linewidth both affect the apparent collapse. Try replacing zero by 2 MHz and halving the linewidth.

```python
_ = widgets.interact(epr_view,radical=list(systems),angle=(0,90,1),plane=["xz","yz"])
```

**Exercise.** Integrate the absorption over a sphere of orientations with uniform spacing in $`\cos\theta`$ and azimuth. Rotate the microwave polarization with the field. Average before normalizing and differentiating. Such a powder average answers a different question from this oriented sweep.

**Methods and references.** Compare the contact normalization with [PySCF's UHF hyperfine code](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/hfc/uhf.py) and the spin–orbit requirements with the [ORCA EPR manual](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/epr.html). The [methyl study](https://doi.org/10.1021/acs.jpca.5b05648) and [trapped NO measurements](https://doi.org/10.3390/catal11111305) supply the specialist inputs. The spin Hamiltonian and spectrum are calculated here.

[29 · Indirect nuclear spin couplings](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/29-spin-spin-couplings.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [31 · Frequency-dependent polarizability](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/06-optical-and-nonlinear-properties/31-dynamic-polarizability.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
