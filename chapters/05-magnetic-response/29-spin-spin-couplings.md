# 29 · Indirect nuclear spin couplings

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/29-spin-spin-couplings.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/29-spin-spin-couplings.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/29-spin-spin-couplings.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [27 · Absolute nuclear shielding](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/27-nuclear-shielding.md)

**Why can a one-bond coupling be negative?** Compute the indirect nuclear spin interaction in hydrogen fluoride and fluoromethane. Separate four electronic mechanisms, change the isotope after the electronic solve, then compare the calculated signs with gas-phase data. Use signed couplings throughout.

## 1 · Separate nuclei from electrons

For dimensionless nuclear spin operators the indirect Hamiltonian is $`H_J/h=I_A^T J_{AB} I_B`$ in Hz. In a fast-tumbling liquid the scalar coupling is $`\mathrm{Tr}(J_{AB})/3`$. Direct through-space nuclear dipole coupling is a separate interaction.

Write the electronic mixed derivative after removing $`\alpha_\mathrm{fs}^4`$ as $`M_{AB}`$. Our nuclei carry moments $`g_A\mu_N I_A`$, where $`\mu_N=e\hbar/(2m_p)`$. In atomic units $`\mu_N=m_e/(2m_p)`$ and $`\gamma_A=g_A\mu_N/\hbar`$ in SI. The two magnetic operators each supply one factor of $`\alpha_\mathrm{fs}^2`$. Thus

```math
J_{AB}=\frac{E_h}{h}\left(\frac{m_e}{2m_p}\right)^2 g_Ag_B\,\alpha_\mathrm{fs}^4 M_{AB}.
```

Using ordinary frequency requires $h$, not an additional $`2\pi`$ after this conversion. PySCF Properties returns a reduced tensor already containing $`\alpha_\mathrm{fs}^4`$. Our array convention factors it out until the last step.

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

def coupling_hz(terms,g1,g2):
    """Convert reduced electronic coefficients (without alpha^4) to Hz."""
    from scipy import constants as c
    hartree = c.physical_constants["Hartree energy"][0]
    return terms*(hartree/c.h)*c.alpha**4*(c.m_e/(2*c.m_p))**2*g1*g2

from pyscf.data import gyro
g = {s:gyro.get_nuc_g_factor(s) for s in ["H","C","F"]}
g["D"] = .85743823
print("nuclear g for ¹H, ¹³C, ¹⁹F and ²H",g)
print("Hz per reduced unit for HF",coupling_hz(1.,g["H"],g["F"]))
```

```text
nuclear g for ¹H, ¹³C, ¹⁹F and ²H {'H': 5.58569468, 'C': 1.4048236, 'F': 5.257736, 'D': 0.85743823}
Hz per reduced unit for HF 40.63167695210196
```

## 2 · Construct the four Ramsey mechanisms

Let $`v_A=r-R_A`$ and $`u_A=v_A/|v_A|^3`$. Write the two orbital vector potentials as $`m_A\times u_A`$ and $`m_B\times u_B`$ with common constants removed. Their scalar product gives the **diamagnetic spin–orbit** term

```math
M^\mathrm{DSO}_{xy}=\int \rho(r)
[\delta_{xy}(u_A\cdot u_B)-u_{B,x}u_{A,y}]\,d^3r.
```

Use a molecular quadrature and the total RHF density. The integrand is sharply varying near each nucleus. Increase the grid level and compare its isotropic value with the specialized integral implementation later. Reversing the nuclei transposes the dyadic term.

The **paramagnetic spin–orbit** operator has imaginary matrix elements proportional to $`u_A\times p`$. Strip $i$ as in Chapter 25. It drives orbital rotations with the skew response block $L^-$. The spin perturbation instead drives opposite changes in the two spin densities. Their Coulomb fields cancel and their spatial perturbations are real symmetric. Therefore

```math
L^\pm_{ai,bj}=(\epsilon_a-\epsilon_i)\delta_{ab}\delta_{ij}
-(ab|ij)\mp(aj|ib).
```

Use the upper sign for spin response. The **Fermi contact** term samples orbitals precisely at the nucleus. With the electron spin factor of one half included, $`F_{A,ai}=(4\pi/3)\phi_a(R_A)\phi_i(R_A)`$. The **spin dipole** operator samples the anisotropic $`[3v_xv_w-r_A^2\delta_{xw}]/r_A^5`$ kernel with $`r_A=|v_A|`$. The spin tensor $`Q_{A,xw}`$ combines contact times $`\delta_{xw}`$ and a traceless dipolar part. The first three components of each `int1e_sa01sp` block encode this combination after symmetrization and sign conversion. Check its Cartesian trace against a completely separate evaluation of AOs at the nucleus.

```python
def methyl_fluoride():
    atoms = [("C",(0.,0.,0.)),("F",(0.,0.,1.382))]
    for t in 2*np.pi*np.arange(3)/3:
        atoms.append(("H",1.09*np.array([np.sqrt(8)*np.cos(t),np.sqrt(8)*np.sin(t),-1])/3))
    return atoms

def operators(mf,site):
    m = mf.mol
    O,V,_ = orbital_space(mf)
    with m.with_rinv_origin(m.atom_coord(site)):
        pso = -m.intor("int1e_prinvxp",comp=3)
        raw = m.intor("int1e_sa01sp",comp=12).reshape(3,4,m.nao,m.nao)[:,:3]
    spin = -.5*(raw+raw.swapaxes(-1,-2))
    v = m.eval_gto("GTOval",m.atom_coords()[site:site+1])[0]
    fc = (4*np.pi/3)*np.outer(v,v)
    check(np.trace(spin,axis1=0,axis2=1)/3,fc,1e-7)
    return V.T@pso@O,V.T@spin@O,V.T@fc@O

def direct_term(mf,i,j,level):
    from pyscf import dft
    m = mf.mol
    grid = dft.gen_grid.Grids(m)
    grid.level = level
    grid.build()
    T = np.zeros((3,3))
    P = mf.make_rdm1()
    for start in range(0,len(grid.weights),6000):
        sl = slice(start,start+6000)
        xyz = grid.coords[sl]
        ao = m.eval_gto("GTOval",xyz)
        rho = np.sum((ao@P)*ao,axis=1)
        def unit_field(site):
            x = xyz-m.atom_coord(site)
            return x/np.linalg.norm(x,axis=1)[:,None]**3
        T += unit_field(i).T@((grid.weights[sl]*rho)[:,None]*unit_field(j))
    return np.trace(T)*np.eye(3)-T.T


hf = closed("H 0 0 .917; F 0 0 0","cc-pvdz")
ch3f = closed(methyl_fluoride(),"cc-pvdz")
for f in [hf,ch3f]:
    for sign in [-1,1]:
        L = exchange_block(f,sign)
        check(L,L.T,1e-9)
        print(f.mol.natm,"atoms, response sign",sign,"lowest curvature",np.linalg.eigvalsh(L)[0])
    print("contact norm at atom 0",np.linalg.norm(operators(f,0)[2]))
```

```text
2 atoms, response sign -1 lowest curvature 0.42089981973088336
2 atoms, response sign 1 lowest curvature 0.37752306965991655
contact norm at atom 0 2.0487705263441853
5 atoms, response sign -1 lowest curvature 0.42581459598282484
```

```text
5 atoms, response sign 1 lowest curvature 0.30677164334837204
contact norm at atom 0 50.62964047203793
```

## 3 · Solve and contract

If $`L X_B=-Q_B`$, contracting the response with the first perturbation gives

```math
M^\mathrm{spin}_{xy}=-4\sum_w Q_{A,xw}^T (L^+)^{-1} Q_{B,yw},
\qquad M^\mathrm{PSO}_{xy}=-4p_{A,x}^T(L^-)^{-1}p_{B,y}.
```

The factor four counts the two occupied electrons and the two projector derivatives. Cross terms of contact with spin dipole have zero **isotropic trace** because the dipolar tensor is traceless and the response matrix has no Cartesian spin index. In the full tensor the second output below retains those mixed terms. Its isotropic value is the pure spin dipole contribution.

Solve linear systems directly, without forming inverses. The minus sign does not make every coupling negative. The two local source vectors are different, so their bilinear form can have either sign. For every pair solve the reversed problem as well.

```python
def ramsey_terms(left,right,odd,spin,dso):
    """Reduced tensors without alpha^4. Spin includes contact and dipolar operators."""
    p,q,f = left
    r,s,g = right
    def solve(L,v):
        return np.linalg.solve(L,v.reshape(-1,L.shape[0]).T).T.reshape(v.shape)
    contact = -4*np.sum(f*solve(spin,g))*np.eye(3)
    total = -4*np.einsum("xwai,ywai->xy",q,solve(spin,s))
    orbital = -4*np.einsum("xai,yai->xy",p,solve(odd,r))
    return np.stack([contact,total-contact,orbital,dso])

records = {}
def evaluate(f,i,j):
    odd,spin = exchange_block(f,-1),exchange_block(f,1)
    if np.linalg.eigvalsh(spin)[0]<=0:
        raise ValueError("Examine a possible spin instability")
    A,B = operators(f,i),operators(f,j)
    direct = direct_term(f,i,j,4)
    M = ramsey_terms(A,B,odd,spin,direct)
    reverse = ramsey_terms(B,A,odd,spin,direct_term(f,j,i,4))
    check(M,reverse.swapaxes(1,2),2e-6)
    ga,gb = [g[f.mol.atom_symbol(k)] for k in (i,j)]
    hz = coupling_hz(M,ga,gb)
    return np.trace(hz,axis1=1,axis2=2)/3

for label,f,i,j in [("HF",hf,0,1),("C–F",ch3f,0,1),("C–H",ch3f,0,2),("F–H",ch3f,1,2)]:
    components = evaluate(f,i,j)
    records[label] = components
    print(label,"FC, SD, PSO, DSO / Hz",components.round(4),"sum",components.sum())
check(evaluate(ch3f,1,3),records["F–H"],.003)
```

```text
HF FC, SD, PSO, DSO / Hz [347.3743 -19.1008 195.0179   1.2936] sum 524.584973606122
```

```text
C–F FC, SD, PSO, DSO / Hz [-120.1774   21.181    32.3238    0.5431] sum -66.12957274426022
```

```text
C–H FC, SD, PSO, DSO / Hz [163.0694  -0.1529  -0.119    0.652 ] sum 163.44950235436957
```

```text
F–H FC, SD, PSO, DSO / Hz [52.3562 -4.0091 11.1078 -1.7552] sum 57.69967091224779
```

## 4 · Three checks that answer different questions

**Implementation.** Compare isotropic values with separate `SpinSpinCoupling` calculations using `with_fcsd=True`, one pair at a time, up to 100 CPHF cycles and the same cc-pVDZ structures. The [reference code](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/ssc/rhf.py) uses a different DSO integration. Its DSO dyad is stored with the opposite index ordering for these non-collinear pairs. Trace comparisons are insensitive to that transpose. Pair reciprocity above checks our full convention.

**Isotope.** Hold geometry and electronic state fixed and replace ¹H by ²H. Each term should scale by $`g_D/g_H`$. Real isotope shifts may include vibrational averaging. The spin of deuterium is 1, so its multiplet also differs from that of a proton.

**Experiment.** Compare ¹J(C,F), ¹J(C,H) and ²J(F,H) with the selected CH₃F gas values in [Table 3 of the fluoromethane study](https://doi.org/10.3390/molecules28031499). Keep the sign. The cc-pVDZ basis on **every atom** gives a reproducible model comparison. It is not optimized for the near-nucleus cusp. A signed J value can also require more experimental information than a simple peak spacing.

```python
bench = {"HF":524.584975,"C–F":-66.129593,"C–H":163.449535,"F–H":57.699604}
for name,expected in bench.items():
    check(records[name].sum(),expected,.005)
for name,observed in [("C–F",-163.10),("C–H",147.37),("F–H",46.64)]:
    print(name,"model minus experimental Hz",records[name].sum()-observed)
    assert np.sign(observed)==np.sign(records[name].sum())
ratio = g["D"]/g["H"]
check(coupling_hz(1.,g["D"],g["F"])/coupling_hz(1.,g["H"],g["F"]),ratio)
print("predicted DF / Hz at fixed geometry",records["HF"].sum()*ratio)
for level in (2,3,4):
    dso = direct_term(hf,0,1,level)
    print("grid",level,"HF DSO / Hz",coupling_hz(dso,g["H"],g["F"]).trace()/3)
```

```text
C–F model minus experimental Hz 96.97042725573978
C–H model minus experimental Hz 16.079502354369566
F–H model minus experimental Hz 11.059670912247789
predicted DF / Hz at fixed geometry 80.52699565981828
grid 2 HF DSO / Hz 1.2936278945769573
grid 3 HF DSO / Hz 1.293576523325309
grid 4 HF DSO / Hz 1.293562488452172
```

## 5 · Change only the radial flexibility on H

Free the primitive exponents already present in the hydrogen contraction by allowing independent coefficients. Retain contracted cc-pVDZ on fluorine. This is a sensitivity test. A systematic study would also add tight s primitives and compare a coupling-optimized basis on both nuclei. Check whether the orbital term or contact term changes most.

```python
basis = {"H":gto.uncontract(gto.basis.load("cc-pvdz","H")),"F":"cc-pvdz"}
flex = closed("H 0 0 .917; F 0 0 0",basis)
print("change on decontracting H / Hz",evaluate(flex,0,1)-records["HF"])
```

```text
change on decontracting H / Hz [-10.659404   -1.3176892   1.547654   -0.0564635]
```

## 6 · Inspect cancellation

In the plot HF means the diatomic. The other three labels are pairs in CH₃F. The checkbox substitutes D only on a pair containing H. Keep the signed sum distinct from the sum of absolute magnitudes.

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

def coupling_plot(pair="C–F",deuterate=False):
    scale = ratio if deuterate and "H" in pair else 1.
    y = records[pair]*scale
    fig,(a,b) = plt.subplots(1,2,figsize=(9.4,3.6),layout="constrained")
    a.bar(["FC","SD","PSO","DSO"],y,color=np.where(y<0,coral,teal))
    a.axhline(0,color=ink,lw=.8)
    label = pair.replace("H","D") if deuterate else pair
    a.set(ylabel="Contribution / Hz",title=label+"   ·   Ramsey terms")
    b.step(np.arange(5),np.r_[0,np.cumsum(y)],where="mid",color=ink)
    b.scatter(np.arange(1,5),np.cumsum(y),color=teal)
    b.axhline(0,color="0.5",lw=.8)
    b.set(xticks=[1,2,3,4],xticklabels=["FC","+ SD","+ PSO","+ DSO"],
          title=f"Total   ·   {y.sum():.2f} Hz",ylabel="Running sum / Hz")
    show(fig)
coupling_plot()
```

![Contact, spin dipole and orbital contributions to a fluoromethane coupling](figures/29-spin-spin-couplings-1.png)

Select C–F and switch the isotope box. Predict why the fixed-geometry value stays the same. Now try F–H.

```python
_ = widgets.interact(coupling_plot,pair=["C–F","C–H","F–H","HF"],deuterate=False)
```

**Exercise.** For the fluorine–hydrogen pair rotate the molecular frame before integration. The trace should remain stable. Use the full tensors to test whether the Cartesian rotation and the site-order transpose commute. Inspect grid error before treating small discrepancies as physical anisotropy.

**Sources.** [Ramsey's electron-mediated coupling theory](https://doi.org/10.1103/PhysRev.91.303), [PySCF nuclear g factors](https://github.com/pyscf/pyscf/blob/master/pyscf/data/gyro.py), [ORCA spin–spin implementation notes](https://www.faccts.de/docs/orca/6.1/manual/contents/spectroscopyproperties/nmr.html) and [gas-phase measurements and correlated calculations](https://www.mdpi.com/1420-3049/28/3/1499).

[28 · From shielding to chemical shift](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/28-chemical-shifts.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [30 · Electron paramagnetic resonance](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/30-electron-paramagnetic-resonance.md)
