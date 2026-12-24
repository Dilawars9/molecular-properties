# 55 · When an MP2 density gives the wrong dipole

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/55-mp2-dipoles.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/55-mp2-dipoles.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/55-mp2-dipoles.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [16 · Adjoints, Lagrangians and Z-vectors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md)

**Can a correct MP2 density predict the wrong end of CO as positive?** Put C at the origin and O on the positive $z$ axis, 1.128 Å away. Positive $`\mu_z`$ points from the negative end toward oxygen. A density check and an energy derivative check will give different answers. We will account for the difference to a few millionths of an atomic unit.

Use all electrons, real restricted orbitals, clamped nuclei and a static uniform field. Hydrogen fluoride (F at the origin, H at 0.917 Å) is a second polar bond with a much larger mean-field moment. All field calculations use atomic units. The following coordinates are in bohr.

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
 'HF': [['F', [0.0, 0.0, 0.0]], ['H', [0.0, 0.0, 1.73287885623]]]}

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


from pyscf import mp
f = reference("CO","cc-pvdz")
r = f.mol.intor("int1e_r")[2]
nuclear = f.mol.atom_charges()@f.mol.atom_coords()[:,2]
print("RHF / D",debye*(nuclear-np.sum(r*f.make_rdm1())))
```

```text
RHF / D -0.2326238701079297
```

## 1 · Which energy is being differentiated?

For a field $s$ the electronic core Hamiltonian is $h+s z$ because an electron has charge $-1$. Subtract $`s\sum_A Z_A R_{Az}`$ once from the total energy. With $C(s)$ the orbitals of the field-dependent Hartree–Fock problem, write

```math
\mu_z=-\frac{dE}{ds}=\mu_z^{\mathrm{HF}}-
\left.\frac{\partial E_2}{\partial s}\right|_C-
\sum_{ia}\frac{\partial E_2}{\partial\kappa_{ai}}\frac{d\kappa_{ai}}{ds}.
```

The occupied–virtual rotation gradient of the HF energy vanishes by Brillouin stationarity. HF optimizes no such derivative of the second-order correction. The first partial derivative allows the occupied and virtual eigenvalues to change within fixed subspaces. The second term involving $`E_2`$ lets those subspaces move. We will separate them by taking two different paths through the very same energy function.

## 2 · A doubles problem in four indices

In a semicanonical basis diagonalize $O^T F O$ and $V^T F V$ independently. Define $`g_{ijab}=(ia|jb)`$ in chemists' notation. Projection of the first-order wave equation onto a double substitution gives $`(\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j)t_{ijab}=-g_{ijab}`$. Thus

```math
t_{ijab}=\frac{g_{ijab}}{\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b},
\qquad \tau_{ijab}=2t_{ijab}-t_{ijba},
\qquad E_2=\sum_{ijab}g_{ijab}\tau_{ijab}.
```

For each spatial pair the two spins contribute direct terms, while exchange requires equal spin. Counting ordered pairs gives the coefficients 2 and −1. There is no extra quarter with these spin-summed spatial amplitudes. `ao2mo.general` returns the order $i,a,j,b$, so a reshape alone silently contracts the wrong pairs.

## 3 · Differentiate a denominator into a density

For a diagonal shift $`\delta F_{ii}`$ both occupied slots can be hit. Differentiating $`1/\Delta`$ gives $`-\delta\Delta/\Delta^2`$. The virtual slots contribute with the opposite sign. To extend this to off-diagonal perturbations, write the amplitude equation as $Lt=g$, where $L$ applies the occupied Fock block on each hole index and minus the virtual block on each particle index. Then $`\delta t=-L^{-1}(\delta L)t`$ at fixed integrals. The self-adjoint $L$ commutes with exchange, so transferring its inverse to the other side gives $`\delta E_2=-\tau^T(\delta L)t`$. For example the first slot contributes $`-\sum_{ijkab}\tau_{ikab}\delta F_{ij}t_{jkab}`$. Pair symmetry doubles it.

```math
D^{(2)}_{ij}=-2\sum_{kab} t_{ikab}\tau_{jkab},
\qquad D^{(2)}_{ab}=2\sum_{ijc}t_{ijac}\tau_{ijbc}.
```

Embed the two blocks as $`O D_{oo}^{(2)}O^T+V D_{vv}^{(2)}V^T`$. The two traces cancel in an orthonormal frame. In AOs test $`\mathrm{Tr}(SD^{(2)})=0`$. No occupied–virtual term has entered yet. We extend the doubles expression away from the reference. A possible singles energy quadratic in the off-diagonal Fock block has zero first derivative at the canonical HF point.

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

def mp2_pairs(O,V,F,mol):
    """Real closed-shell semicanonical MP2 with fixed occupied and virtual spaces."""
    from pyscf import ao2mo
    from scipy.linalg import eigh
    eo,U = eigh(O.T@F@O,driver="evd")
    ev,W = eigh(V.T@F@V,driver="evd")
    o,v = O@U,V@W
    gaps = eo[:,None]-ev
    if gaps.max()>=-1.e-9:
        raise ValueError("Require separated occupied and virtual blocks")
    g = ao2mo.general(mol,(o,v,o,v),compact=False)
    g = g.reshape(len(eo),len(ev),len(eo),len(ev)).transpose(0,2,1,3)
    denominator = gaps[:,None,:,None]+gaps[None,:,None,:]
    t = g/denominator
    tau = 2*t-t.swapaxes(2,3)
    energy = np.einsum("ijab,ijab",tau,g)
    doo = -2*np.einsum("ikab,jkab->ij",t,tau,optimize=True)
    dvv = 2*np.einsum("ijac,ijbc->ab",t,tau,optimize=True)
    return energy,o@doo@o.T+v@dvv@v.T

O,V,gaps = orbital_space(f)
energy,D = mp2_pairs(O,V,f.get_fock(),f.mol)
standard = mp.MP2(f).run()
check(energy,standard.e_corr)
check(D,standard.make_rdm1(ao_repr=True)-f.make_rdm1())
check(D,D.T)
check(np.trace(D@f.get_ovlp()),0.)
print("Energy / Eh, fixed correction / D",energy,-np.sum(r*D)*debye)
rng = np.random.default_rng(55)
def rotate(block):
    n = block.shape[1]
    return block@np.linalg.qr(rng.normal(size=(n,n)))[0]
e1,D1 = mp2_pairs(rotate(O),rotate(V),f.get_fock(),f.mol)
check(e1,energy)
check(D1,D)
```

```text
Energy / Eh, fixed correction / D -0.2907783091777658 0.1448675465513534
```

## 4 · Follow the orbitals

Differentiate the vanishing occupied–virtual Fock block. The explicit source is $`d_{ia}=\langle i|z|a\rangle`$. Rotating the bra and ket gives the orbital gap. The density change $2(VU^TO^T+OUV^T)$ induces the Coulomb and exchange terms below, with $U$ stored in $i,a$ order.

```math
K_{ia,jb}=(\epsilon_a-\epsilon_i)\delta_{ij}\delta_{ab}
+4(ia|jb)-(ij|ab)-(ib|ja),\qquad KU=-d .
```

Here $K=A+B$ as in Chapter 14. Solve all three Cartesian sources together. A Cholesky failure would invalidate the positive-curvature assumption used here. Embed $U$ into an antisymmetric generator $`L_{\mathrm{rot}}`$ with lower left block $U^T$. Right multiplication by $`\exp(sL_{\mathrm{rot}})`$ preserves the AO metric even at a finite step.

For the **explicit** path add $sz$ to the original Fock matrix. For the **orbital** path rebuild the zero-field Fock matrix with the rotated occupied density and transform the two-electron integrals again. Adding $sz$ here would count the explicit contribution twice. Finally solve new SCF and MP2 equations at every field as an independent end-to-end check.

```python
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

def correlated_slopes(f,h=.0005):
    from scipy.linalg import expm
    from pyscf import mp
    m = f.mol
    O,V,gaps = orbital_space(f)
    F = f.get_fock()
    rz = m.intor("int1e_r")[2]
    n = O.shape[1]
    U = rhf_response(f)[0][:,2].reshape(gaps.shape)
    L = np.zeros((m.nao,m.nao))
    L[n:,:n],L[:n,n:] = U.T,-U
    def evaluate(t):
        fixed = mp2_pairs(O,V,F+t*rz,m)[0]
        C = np.column_stack((O,V))@expm(t*L)
        o,v = C[:,:n],C[:,n:]
        moved_F = f.get_hcore()+f.get_veff(m,2*o@o.T)
        orbital = mp2_pairs(o,v,moved_F,m)[0]
        trial,total = field_scf(f,t)
        corr = mp.MP2(trial).kernel()[0]
        return np.array([fixed,orbital,total,total+corr])
    estimates = [(evaluate(-t)-evaluate(t))/(2*t) for t in (h,h/2)]
    return (4*estimates[1]-estimates[0])/3,estimates
```

## 5 · Close the derivative budget

For each path compute $M(h)=[E(-h)-E(h)]/(2h)$. Taylor expansion gives $`M(h)=\mu+c_2h^2+O(h^4)`$, so $(4M(h/2)-M(h))/3$ cancels the leading error. Inspect the step change before trusting a small residual. The checks below are in atomic units before conversion.

```python
pairs = {}
for name in molecules:
    for basis in ("cc-pvdz","aug-cc-pvdz"):
        mf = reference(name,basis)
        o,v,_ = orbital_space(mf)
        _,corr = mp2_pairs(o,v,mf.get_fock(),mf.mol)
        a,steps = correlated_slopes(mf)
        check(a[0],-np.sum(corr*mf.mol.intor("int1e_r")[2]),2.e-7)
        check(a[3],a[:3].sum(),3.e-6)
        check(steps[0],steps[1],5.e-6)
        pairs[name,basis] = debye*a
        print(name,basis,"fixed, rotation, HF, full / D",debye*a,
              "closure / au",a[3]-a[:3].sum())
```

```text
CO cc-pvdz fixed, rotation, HF, full / D [ 0.1448675  0.4689117 -0.2326239  0.3811553] closure / au -3.413275220798262e-08
```

```text
CO aug-cc-pvdz fixed, rotation, HF, full / D [ 0.1367365  0.4185748 -0.2582368  0.2970747] closure / au 6.374560139466023e-08
HF cc-pvdz fixed, rotation, HF, full / D [-0.0275796 -0.0808118  1.949576   1.8411846] closure / au 1.364186541508161e-10
```

```text
HF aug-cc-pvdz fixed, rotation, HF, full / D [-0.0377117 -0.0908062  1.9311238  1.802606 ] closure / au 3.754146993273366e-08
```

For CO/cc-pVDZ start at −0.2326 D. Adding +0.1449 D leaves −0.0878 D. Orbital relaxation adds +0.4689 D, moving the total to +0.3812 D. Diffuse functions reduce the total to about +0.2971 D. The sign survives this basis change. Hydrogen fluoride has two negative corrections and retains a positive moment. Neither agreement with a derivative nor the sign alone establishes quantitative experimental accuracy.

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

def pair_view(name="CO",basis="cc-pvdz"):
    fixed,orb,hf,full = pairs[name,basis]
    fig,ax = plt.subplots(figsize=(8,3.5))
    x = np.array([hf,fixed,orb,full])
    base = np.array([0,hf,hf+fixed,0])
    ax.bar(range(4),x,bottom=base,color=[ink,teal,gold,ink],width=.65)
    for i,y in enumerate(base+x):
        if i<3:
            ax.plot([i+.32,i+.68],[y,y],ls=":",color=ink)
        ax.annotate(f"{x[i]:+.4f}",(i,y),xytext=(0,6 if x[i]>0 else -14),
                    textcoords="offset points",ha="center")
    ax.axhline(0,color=ink,lw=.7)
    ax.set(xticks=range(4),xticklabels=["RHF","Fixed increment","Rotation increment","Full slope"],
           ylabel="Signed dipole / D",title=f"{name}  ·  {basis}    |    Dipole contributions")
    limits = np.r_[0,base+x]
    pad = .22*np.ptp(limits)
    ax.set_ylim(limits.min()-pad,limits.max()+pad)
    show(fig)
pair_view()
```

![Signed CO dipole increments and totals with and without orbital relaxation](figures/55-mp2-dipoles-1.png)

**Try it.** Follow the top or bottom edge of each floating bar to find the running total. Reverse both nuclei along the axis and predict which quantities will stay invariant before rerunning. A magnitude-only plot would lose the chief diagnostic.

```python
_ = widgets.interact(pair_view,name=list(molecules),basis=["cc-pvdz","aug-cc-pvdz"])
```

## 6 · Source trail and extension

Read [PySCF MP2 kernel and density implementation](https://pyscf.org/_modules/pyscf/mp/mp2.html) at `kernel`, `_gamma1_intermediates` and `make_rdm1`. Trace the placement of the Hartree–Fock density and the convention for orbital response in the [MP API](https://pyscf.org/pyscf_api_docs/pyscf.mp.html). [Helgaker and coauthors on molecular response](https://pubmed.ncbi.nlm.nih.gov/22236047/) give the wider stationary-Lagrangian framework.

**Research exercise.** Replace the orbital path by central differences along each independent rotation to form $`g_\kappa`$. Solve $`K^Tz=g_\kappa`$ once. The moment correction is $z^Td$, since $`-g_\kappa^TU=g_\kappa^TK^{-1}d`$. Check all three components against explicit field calculations. Keep the core active until both codes use identical frozen-orbital projectors.

[54 · Acidity and microscopic protonation states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/54-acidity-and-microstates.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [56 · Coupled-cluster properties and lambda equations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md)
