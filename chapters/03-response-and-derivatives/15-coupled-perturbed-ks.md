# 15 · Coupled-perturbed Kohn–Sham

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/15-coupled-perturbed-ks.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/15-coupled-perturbed-ks.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md)

**What changes when the Fock operator depends on a numerical density grid?** Construct the closed-shell coupled-perturbed Kohn–Sham (CPKS) operator for CO and H₂O. Start with a local density functional, include the full Cartesian gradient response for PBE, then mix in exact exchange. Compare a dense solve with a grid action and differentiate a reconverged dipole.

## 1 · Define a family of self-consistent models

Use RHF-style spatial occupancies with restricted Kohn–Sham (RKS) orbitals. The global hybrid fraction c enters both the reference and its derivative. Our family uses

```math
E_{\rm xc}=c E_x^{\rm HF}+(1-c)E_x^{\rm PBE}+E_c^{\rm PBE}.
```

At $c=0.25$ this is PBE0. At other fractions we explicitly label the model. As a separate local control use LDA exchange and VWN correlation. Use 6-31G to make multiple full SCF calculations feasible. Neither the basis nor the grid ladder is intended as a benchmark limit.

For orbital pair $(i,a)$ the RHF derivation carries over with the two exchange permutations multiplied by c. The new term is the change in the **semilocal** potential. The response operator is

```math
H=\Delta+4J_{\rm pair}-c(K_A+K_B)+H^{\rm xc}.
```

PySCF supplies the converged orbitals, Gaussian integrals and Libxc derivatives. We build the density variables, transition products, induced interaction and solver below. Range separation, kinetic-energy density and unrestricted spin require extra terms.

**Before trying another functional.** The solver checks the functional type and range parameter before starting SCF. In a range-separated hybrid the full Coulomb exchange kernel alone misses a distance-dependent part. Compare the short- and long-range calls in [PySCF’s response code](https://pyscf.org/_modules/pyscf/scf/_response_functions.html). A meta-GGA also needs additional density variables. Both cases require a different response operator.

**Run the experiment.** Use a fresh CPU session and Run all. The first cell installs the tested PySCF version on Colab if needed. Each notebook is self-contained. The static figure remains visible on GitHub. Run the control cell in a live kernel to explore it.

**Numerical note.** If the default eigensolver reports an internal error in the small DIIS extrapolation, the setup retries that step with the divide-and-conquer driver. The SCF tolerances and physical Hamiltonian stay fixed.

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
from pyscf import dft, ao2mo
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

atoms = {"CO":"C 0 0 0; O 0 0 1.1282","H₂O":water()}
def model(name,level,code):
    m = gto.M(atom=atoms[name],basis="6-31g",verbose=0)
    f = portable(dft.RKS(m))
    f.xc = code
    ni = f._numint
    omega,_,_ = ni.rsh_and_hybrid_coeff(code,spin=m.spin)
    if (omega!=0 or ni._xc_type(code) not in ("LDA","GGA") or ni.libxc.is_nlc(code)):
        raise ValueError("Use LDA, GGA or a global GGA hybrid without nonlocal correlation")
    f.grids.level = level
    f.small_rho_cutoff = 0.
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    return f

def hybrid(c):
    return f"{1-c:.6f}*PBE+{c:.6f}*HF,PBE" if c else "PBE,PBE"
print("functional used at one quarter exchange",hybrid(.25))
for unsupported in ("CAM-B3LYP","SCAN"):
    try:
        model("CO",1,unsupported)
    except ValueError as error:
        assert "global GGA hybrid" in str(error)
    else:
        raise AssertionError("Unsupported kernel accepted")
```

```text
functional used at one quarter exchange 0.750000*PBE+0.250000*HF,PBE
```

## 2 · Which second derivatives does the grid need?

For LDA use $y=(n)$ and for GGA use $`y=(n,n_x,n_y,n_z)`$ with $`n_k=\partial_k n`$. The local energy per **volume** is $`e=n\epsilon_{\rm xc}`$. The first and second derivatives with respect to y give $`v_s`$ and $`f_{st}`$. Libxc often uses $`\sigma=\nabla n\cdot\nabla n`$ internally. A direct chain rule gives

```math
v_k=2e_\sigma n_k,\qquad f_{nk}=2e_{n\sigma}n_k,\qquad
f_{kl}=2e_\sigma\delta_{kl}+4e_{\sigma\sigma}n_kn_l .
```

The Kronecker delta comes from differentiating $`n_k`$ itself. Omitting it loses part of the GGA response. `eval_xc_eff` handles this conversion. Its first return is the energy per electron. Its derivatives refer to the **energy density**. Verify a direction in density space, including nonzero transverse gradients.

```python
ni = dft.numint.NumInt()
y = np.array([[.43],[.12],[-.05],[.08]])
direction = np.array([[.2],[-.4],[.3],[.1]])
def xc(y):
    return ni.eval_xc_eff("PBE,PBE",y,deriv=2,xctype="GGA")[:3]
exc,v,f = xc(y)
s = 1e-5
plus,minus = xc(y+s*direction),xc(y-s*direction)
check((plus[1]-minus[1])/(2*s),np.einsum("abg,bg->ag",f,direction),1e-7)
check(((y+s*direction)[0]*plus[0]-(y-s*direction)[0]*minus[0])/(2*s),
      np.sum(v*direction,axis=0),1e-8)
print("energy per electron",exc,"Cartesian Hessian\n",f[:,:,0])
```

```text
energy per electron [-0.6218274] Cartesian Hessian
 [[-0.595815   0.0004953 -0.0002064  0.0003302]
 [ 0.0004953 -0.0011009  0.0002508 -0.0004013]
 [-0.0002064  0.0002508 -0.0006034  0.0001672]
 [ 0.0003302 -0.0004013  0.0001672 -0.0007665]]
```

## 3 · Project the induced potential onto orbital pairs

At node g define the pair column $`t_{0,g,ia}=\phi_i\phi_a`$. For a gradient component use the product rule $`t_{k,g,ia}=(\partial_k\phi_i)\phi_a+\phi_i(\partial_k\phi_a)`$. Differentiating $`n=2\sum_i\phi_i^2`$ gives

```math
\delta y_{s,g}=4\sum_{ia} t_{s,g,ia}x_{ia},\qquad
\delta v_{s,g}=\sum_t f_{st,g}\delta y_{t,g}.
```

The weak form contracts the induced potential with the same pair products. No finite-difference spatial divergence is required.

```math
(H^{\rm xc}x)_{ia}=\sum_{gs}w_g t_{s,g,ia}\delta v_{s,g}.
```

The factor four occurs once. In the dense representation each node contributes $`4t_g^{\mathsf T}w_g f_g t_g`$. Process nodes in blocks to avoid an array with two pair indices at every node. Cache the products for repeated iterative applications on these small molecules.

```python
def grid_pairs(ao, occupied, virtual):
    """Products of orbitals and optional Cartesian derivatives at each grid node."""
    if ao.ndim != 3 or len(ao) not in (1,4):
        raise ValueError("Use a value row or value plus three gradients")
    o,v = ao@occupied,ao@virtual
    t = o[:,:,:,None]*v[0,None,:,None,:]
    t[1:] += o[0,None,:,:,None]*v[1:,:,None,:]
    return t.reshape(len(ao),ao.shape[1],-1)

def kernel_action(products, weighted_kernel, x):
    """Restricted singlet XC action with the Cartesian density-variable Hessian."""
    delta = 4*(products@x)
    delta_v = np.einsum("abg,bg->ag",weighted_kernel,delta)
    return np.einsum("agk,ag->k",products,delta_v)

def grid_terms(mf,O,V):
    ni = mf._numint
    kind = ni._xc_type(mf.xc)
    assert kind in ("LDA","GGA")
    grid = mf.grids
    n = O.shape[1]*V.shape[1]
    Hxc = np.zeros((n,n))
    cache = []
    for start in range(0,len(grid.weights),2048):
        sl = slice(start,start+2048)
        ao = dft.numint.eval_ao(mf.mol,grid.coords[sl],deriv=int(kind=="GGA"))
        if kind=="LDA":
            ao = ao[None,:,:]
        o = ao@O
        rho = 4*np.einsum("sgi,gi->sg",o,o[0])
        rho[0] *= .5
        f = ni.eval_xc_eff(mf.xc,rho,deriv=2,xctype=kind)[2]
        wf = f*grid.weights[sl]
        t = grid_pairs(ao,O,V)
        ft = np.einsum("stg,tgk->sgk",wf,t)
        Hxc += 4*t.reshape(-1,n).T@ft.reshape(-1,n)
        cache.append((t,wf))
    return Hxc,cache
```

## 4 · Differentiate the entire induced Fock matrix

For an arbitrary real trial vector x, let $`U=OxV^{\mathsf T}`$ where x is reshaped by occupied and virtual indices. Then $`\delta D=2(U+U^{\mathsf T})`$. Contract the AO derivatives of Coulomb and exchange and add the grid action. A centered change of `get_veff` at $`D\pm s\delta D`$ tests the interaction derivative in a **fixed** MO basis. It excludes the bare orbital gap. The reference grids must remain identical.

A separate test below takes a small external field, solves the new RKS problem and differentiates its dipole. That test includes the gap, the induced potential and self-consistency.

```python
def cg_response(action, rhs, diagonal, tol=1e-10, limit=250):
    """Diagonal-preconditioned conjugate gradients for real positive curvature."""
    d,b = np.asarray(diagonal),np.asarray(rhs)
    if b.ndim != 1 or b.shape != d.shape or np.any(d<=0) or tol<=0:
        raise ValueError("Use equal-length vectors, positive diagonal and tolerance")
    x = np.zeros_like(b,dtype=float)
    r = b.copy()
    errors = [np.linalg.norm(r)]
    if errors[-1] <= tol:
        return x,np.array(errors)
    p = r/d
    rz = r@p
    for _ in range(limit):
        Ap = action(p)
        if p@Ap <= 0:
            raise ValueError("Nonpositive search curvature")
        step = rz/(p@Ap)
        x += step*p
        r = r-step*Ap
        errors.append(np.linalg.norm(r))
        if errors[-1] <= tol:
            return x,np.array(errors)
        new = r@(r/d)
        p = r/d+(new/rz)*p
        rz = new
    raise RuntimeError("Response did not converge")

def analyze(name,level,code,validate=False):
    mf = model(name,level,code).run()
    assert mf.converged
    O,V,gaps = orbital_space(mf)
    n = gaps.size
    c = mf._numint.hybrid_coeff(code,spin=0)
    C = np.column_stack([O,V])
    eri = ao2mo.kernel(mf.mol,C,compact=False).reshape((C.shape[1],)*4)
    A,B = singlet_blocks(eri,gaps,c)
    Hxc,cache = grid_terms(mf,O,V)
    H = (A+B).reshape(n,n)+Hxc
    check(H,H.T,2e-8)
    assert np.linalg.eigvalsh(H)[0]>0
    r = mf.mol.intor("int1e_r")
    drives = pair_vectors(O,V,r)
    X = np.linalg.solve(H,-drives)
    alpha = -4*drives.T@X
    check(alpha,alpha.T,1e-8)
    def delta(x):
        side = O@x.reshape(gaps.shape)@V.T
        return 2*(side+side.T)
    def action(x):
        J,K = mf.get_jk(dm=delta(x))
        local = sum(kernel_action(t,wf,x) for t,wf in cache)
        return gaps.ravel()*x+(O.T@(J-.5*c*K)@V).ravel()+local
    x = np.random.default_rng(15).normal(size=n)
    x /= np.linalg.norm(x)
    check(action(x),H@x,2e-7)
    D = mf.make_rdm1()
    h = 1e-5
    changed = [mf.get_veff(mf.mol,D+sign*h*delta(x)) for sign in (1,-1)]
    numerical = (O.T@(changed[0]-changed[1])@V).ravel()/(2*h)
    error = max(abs(numerical-(H@x-gaps.ravel()*x)))
    assert error < 3e-5, error
    if validate:
        for tol in [1e-5,1e-9]:
            solution,res = cg_response(action,-drives[:,2],gaps.ravel(),tol=tol)
            actual = np.linalg.norm(H@solution+drives[:,2])
            print(name,code,"tol, iterations, residual",tol,len(res)-1,actual)
            assert actual < 2*tol+2e-7
        check(solution,X[:,2],2e-6)
        def field_mu(F):
            trial = model(name,level,code)
            core = mf.get_hcore()+F*r[2]
            trial.get_hcore = lambda *args: core
            trial.conv_tol,trial.conv_tol_grad = 1e-13,1e-9
            trial.kernel(dm0=D)
            assert trial.converged
            return trial.dip_moment(unit="AU",verbose=0)
        step = .0003
        slope = (field_mu(step)-field_mu(-step))/(2*step)
        print("dipole derivative minus analytic z column",slope-alpha[:,2])
        check(slope,alpha[:,2],.002)
    return alpha[2,2],error,len(mf.grids.weights)
```

## 5 · Separate numerical convergence from changing the model

For CO compare the local, gradient and hybrid operators with direct iteration and relaxed field differences. For both molecules vary the integration grid while holding the functional fixed within each series. Recompute the reference orbitals after every change. The iterative solve above uses only the AO and grid action. The dense matrix remains available for verification.

```python
print("LDA exchange and VWN correlation",analyze("CO",1,"LDA,VWN",True))
fractions = [0.,.25,.5]
levels = [0,1,2]
scan = {}
for name in atoms:
    for c in fractions:
        for level in levels:
            result = analyze(name,level,hybrid(c),validate=(level==1 and c in (0.,.25)))
            scan[name,c,level] = result
            print(name,c,level,"αzz, Fock error, nodes",result)
```

```text
CO LDA,VWN tol, iterations, residual 1e-05 6 2.2563891633691114e-06
CO LDA,VWN tol, iterations, residual 1e-09 9 3.2623338916304426e-11
dipole derivative minus analytic z column [-0.        -0.         0.0000091]
LDA exchange and VWN correlation (np.float64(12.623442909921877), np.float64(7.717482000679787e-10), 10360)
```

```text
CO 0.0 0 αzz, Fock error, nodes (np.float64(12.641410166983551), np.float64(5.385060730667135e-10), 2176)
```

```text
CO PBE,PBE tol, iterations, residual 1e-05 6 2.104261878641454e-06
CO PBE,PBE tol, iterations, residual 1e-09 8 5.393452002642478e-10
dipole derivative minus analytic z column [ 0.       -0.       -0.000003]
CO 0.0 1 αzz, Fock error, nodes (np.float64(12.653803281166876), np.float64(5.638505391758475e-10), 10360)
```

```text
CO 0.0 2 αzz, Fock error, nodes (np.float64(12.653704728792967), np.float64(6.756653812833857e-10), 22416)
CO 0.25 0 αzz, Fock error, nodes (np.float64(12.61899074360448), np.float64(5.24903336074356e-10), 2176)
CO 0.750000*PBE+0.250000*HF,PBE tol, iterations, residual 1e-05 6 5.434286129117541e-06
CO 0.750000*PBE+0.250000*HF,PBE tol, iterations, residual 1e-09 9 3.2847991259855274e-10
```

```text
dipole derivative minus analytic z column [0.       0.       0.000007]
CO 0.25 1 αzz, Fock error, nodes (np.float64(12.627963058069847), np.float64(4.806688796987757e-10), 10360)
CO 0.25 2 αzz, Fock error, nodes (np.float64(12.627875154045746), np.float64(3.1565675073785826e-10), 22416)
```

```text
CO 0.5 0 αzz, Fock error, nodes (np.float64(12.585892196056582), np.float64(3.1555756271894886e-10), 2176)
CO 0.5 1 αzz, Fock error, nodes (np.float64(12.591306234518374), np.float64(4.1633783920413947e-10), 10360)
```

```text
CO 0.5 2 αzz, Fock error, nodes (np.float64(12.591233150052386), np.float64(3.7452704999829667e-10), 22416)
H₂O 0.0 0 αzz, Fock error, nodes (np.float64(4.959199819646222), np.float64(2.5205076741030563e-10), 2328)
H₂O PBE,PBE tol, iterations, residual 1e-05 5 2.0790610445230516e-06
H₂O PBE,PBE tol, iterations, residual 1e-09 7 4.268136945326624e-10
dipole derivative minus analytic z column [ 0.        -0.         0.0000003]
H₂O 0.0 1 αzz, Fock error, nodes (np.float64(4.947056058570458), np.float64(4.1864561817206436e-10), 10128)
```

```text
H₂O 0.0 2 αzz, Fock error, nodes (np.float64(4.947157977771825), np.float64(5.681397071549688e-10), 21952)
H₂O 0.25 0 αzz, Fock error, nodes (np.float64(4.725208889987596), np.float64(2.9444205580653193e-10), 2328)
H₂O 0.750000*PBE+0.250000*HF,PBE tol, iterations, residual 1e-05 6 4.6375001436556227e-07
H₂O 0.750000*PBE+0.250000*HF,PBE tol, iterations, residual 1e-09 8 7.75146440235756e-10
dipole derivative minus analytic z column [-0.         0.         0.0000032]
H₂O 0.25 1 αzz, Fock error, nodes (np.float64(4.718032916581652), np.float64(2.0863525490577572e-10), 10128)
```

```text
H₂O 0.25 2 αzz, Fock error, nodes (np.float64(4.71811043300662), np.float64(3.0275225382236925e-10), 21952)
H₂O 0.5 0 αzz, Fock error, nodes (np.float64(4.532251002681547), np.float64(4.5828854600138413e-10), 2328)
H₂O 0.5 1 αzz, Fock error, nodes (np.float64(4.52882954839287), np.float64(2.336052462581506e-10), 10128)
```

```text
H₂O 0.5 2 αzz, Fock error, nodes (np.float64(4.528885534798582), np.float64(2.9362794140563864e-10), 21952)
```

## 6 · View both errors

The left panel shows the physical prediction. The right panel reports an internal derivative discrepancy for one normalized trial direction. A small discrepancy on a coarse grid only demonstrates consistency on that grid. Judge quadrature sensitivity from changes across levels. The selected exchange fraction is highlighted.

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

def kernel_view(species="CO",exchange=.25):
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    for c,color in zip(fractions,[ink,teal,coral]):
        rows = np.array([scan[species,c,l] for l in levels])
        width = 3 if c==exchange else 1
        a.plot(levels,rows[:,0],"o-",color=color,lw=width,label=f"{100*c:.0f}% HF")
        b.semilogy(levels,rows[:,1],"o-",lw=width,color=color)
    a.set(title=species+"   ·   axial response",ylabel="αzz / au")
    b.set(title="Directional derivative test",ylabel="Max projected discrepancy / au")
    for ax in (a,b):
        ax.set(xticks=levels,xlabel="PySCF grid level")
    a.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,-.20),fontsize=9)
    show(fig)
kernel_view()
```

![CO axial polarizability and kernel checks across grids and exact exchange fractions](figures/15-coupled-perturbed-ks-1.png)

Compare water and CO at 25% exchange. The highlighted series follows a single functional. A wrong factor of two in the kernel would generally persist even if the quadrature were refined.

```python
_ = widgets.interact(kernel_view,species=list(atoms),exchange=widgets.SelectionSlider(options=fractions,value=.25))
```

**Exercise with a check.** Zero the gradient rows of t only in the induced action. LDA is unchanged. PBE no longer agrees with the full projected derivative. Restore those rows and omit the exchange response instead. The pure PBE case should recover while PBE0 still fails. These tests separate the two sources of error.

**Source tour.** Read [PBE](https://doi.org/10.1103/PhysRevLett.77.3865), [PySCF's DFT implementation guide](https://pyscf.org/contributor/dft_developer.html) and [the numerical integration source](https://pyscf.org/_modules/pyscf/dft/numint.html). Trace `eval_xc_eff`, `nr_rks_fxc` and the response operator in [PySCF's SCF response code](https://pyscf.org/_modules/pyscf/scf/_response_functions.html). The last two are reference implementations for the action developed here.

[14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [16 · Adjoints, Lagrangians and Z-vectors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md)
