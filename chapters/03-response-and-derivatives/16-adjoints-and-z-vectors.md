# 16 · Adjoints, Lagrangians and Z-vectors

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/16-adjoints-and-z-vectors.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/16-adjoints-and-z-vectors.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/16-adjoints-and-z-vectors.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [15 · Coupled-perturbed Kohn–Sham](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md)

**How can one linear solve give the sensitivity of a molecular property to nine different perturbations?** Use LiH and CO to differentiate a directional measure of electronic size. Compare three calculations of the same derivative, then deliberately expose a transpose error that a symmetric Hartree–Fock matrix would hide.

## 1 · Pick a target that is not stationary

At the Hartree–Fock minimum the energy is stationary with respect to occupied–virtual rotations. Other observables can have nonzero orbital gradients there. Take a unit direction $`u=(1,2,3)/\sqrt{14}`$ and the projected position $`s=u\cdot r`$. Define an electronic variance per electron

```math
m=\frac{\mathrm{Tr}(D s)}{N},\qquad
T=\frac{\mathrm{Tr}(D s^2)}{N}-m^2 .
```

This quantity measures the squared width of a one-electron number distribution along u, in bohr squared. It is distinct from the variance of the total many-electron dipole, which would involve pairs. Use the integral of $s^2$ directly. Multiplying two finite-basis matrices for s inserts an incomplete resolution of the identity and generally changes the operator.

Translate s by a constant a. The change in the second moment is $2am+a^2$, exactly the change in the squared mean. Test this invariance using the AO overlap for the identity operator.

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
from pyscf import ao2mo
def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = portable(scf.RHF(mol))
    mf.conv_tol = 1e-12
    mf.conv_tol_grad = 1e-8
    mf.kernel()
    assert mf.converged
    return mf

def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)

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

molecules = {"LiH":closed("Li 0 0 0; H 0 0 1.595"),"CO":closed("C 0 0 0; O 0 0 1.1282")}
u = np.array([1.,2.,3.])/np.sqrt(14)
def operators(mf):
    m = mf.mol
    r = m.intor("int1e_r")
    rr = m.intor("int1e_rr",comp=9).reshape(3,3,m.nao,m.nao)
    s = np.einsum("k,kpq->pq",u,r)
    s2 = np.einsum("k,l,klpq->pq",u,u,rr)
    drives = np.concatenate([r,rr[[0,1,2,0,0,1],[0,1,2,1,2,2]]])
    return s,s2,drives

def width(D,s,s2,N):
    mean = expectation(D,s)/N
    return expectation(D,s2)/N-mean**2

for key,mf in molecules.items():
    s,s2,_ = operators(mf)
    D,S,N = mf.make_rdm1(),mf.get_ovlp(),mf.mol.nelectron
    T = width(D,s,s2,N)
    a = 2.3
    check(width(D,s+a*S,s2+2*a*s+a*a*S,N),T)
    print(key,"variance / bohr²",T,"matrix-product bias",width(D,s,s@np.linalg.solve(S,s),N)-T)
```

```text
LiH variance / bohr² 2.0622088024212224 matrix-product bias -0.1171928563113056
CO variance / bohr² 1.319900009117961 matrix-product bias -0.037335965628853884
```

## 2 · Differentiate the target and the constraint separately

The orbital derivative of the width follows from the chain rule at fixed N. Insert the first-order density from Chapter 14. For an infinitesimal real rotation $`x_{ia}`$ the two equivalent sides of the density and double occupancy give

```math
\delta T=\frac{1}{N}\mathrm{Tr}\left[\delta D(s^2-2ms)\right],
\qquad g_{ia}=\frac{4}{N}\langle i|s^2-2ms|a\rangle.
```

For each perturbation k add $`\lambda_k W_k`$ to the core Hamiltonian and keep s fixed. Take the linear operators x,y,z and six quadratic monomials. They are independent mathematical probes. The quadratic potentials are not constrained to be source-free electrostatic fields. The strength has units of energy per length for linear probes and energy per length squared for quadratic probes.

The derivative of the occupied–virtual Fock residual gives the response equation. In the following x collects orbital rotations, B holds the projected perturbations and t is the explicit partial derivative of the target at fixed orbitals.

```math
HX=-B,\qquad B_{ia,k}=\langle i|W_k|a\rangle,\qquad
\frac{dT}{d\lambda_k}=t_k+g^{\mathsf T}X_k .
```

Here t is zero. The field changes the orbitals, not the definition of width.

```python
labels = ["x","y","z","xx","yy","zz","xy","xz","yz"]
def problem(mf):
    O,V,gaps = orbital_space(mf)
    C = np.column_stack([O,V])
    eri = ao2mo.kernel(mf.mol,C,compact=False).reshape((C.shape[1],)*4)
    A,B = singlet_blocks(eri,gaps)
    H = (A+B).reshape(gaps.size,gaps.size)
    s,s2,W = operators(mf)
    N = mf.mol.nelectron
    mean = expectation(mf.make_rdm1(),s)/N
    effective = (s2-2*mean*s)/N
    g = 4*(O.T@effective@V).ravel()
    return H,g,pair_vectors(O,V,W),gaps.ravel()

systems = {key:problem(mf) for key,mf in molecules.items()}
for key,(H,g,B,diag) in systems.items():
    print(key,"H and B shapes",H.shape,B.shape,"orbital gradient norm",np.linalg.norm(g))
    assert np.linalg.norm(g)>1e-3
```

```text
LiH H and B shapes (34, 34) (34, 9) orbital gradient norm 3.1143925267585693
CO H and B shapes (147, 147) (147, 9) orbital gradient norm 1.046004087705009
```

## 3 · Make the Lagrangian stationary

Introduce the residual $`R(x,\lambda)`$ of the orbital equations and define $`\mathcal L=T-z^{\mathsf T}R`$. At the solution R vanishes, so the two scalars agree. Their derivatives along the solution also agree. Collect the implicit orbital derivatives before choosing z.

```math
\frac{d\mathcal L}{d\lambda_k}=t_k-z^{\mathsf T}B_k+
(g-H^{\mathsf T}z)^{\mathsf T}X_k.
```

Set $`H^{\mathsf T}z=g`$. The last term vanishes for **every** perturbation. We can now discard X if the scalar target is all we need. Changing the sign of the constraint in the Lagrangian changes both the adjoint equation and the final contraction.

```python
def property_adjoint(H, gradient, drives, explicit):
    """Stationary Lagrangian for residual H x + drive = 0."""
    z = np.linalg.solve(H.T,gradient)
    return z, np.asarray(explicit)-z@drives

results = {}
for key,(H,g,B,diag) in systems.items():
    X = np.linalg.solve(H,-B)
    direct = g@X
    z,adjoint = property_adjoint(H,g,B,np.zeros(B.shape[1]))
    check(H.T@z,g,1e-10)
    check(H@X,-B,1e-10)
    check(direct,adjoint,1e-10)
    results[key] = adjoint
    print(key,dict(zip(labels,np.round(adjoint,6).tolist())))
```

```text
LiH {'x': -0.953526, 'y': -1.907051, 'z': -3.822747, 'xx': -11.721848, 'yy': -13.967027, 'zz': -30.637394, 'xy': -1.496786, 'xz': -3.033128, 'yz': -6.066256}
CO {'x': 0.272421, 'y': 0.544842, 'z': 0.543837, 'xx': -0.27877, 'yy': -0.397483, 'zz': -1.590227, 'xy': -0.079142, 'xz': -0.496483, 'yz': -0.992967}
```

## 4 · Expose a hidden transpose error

For RHF H is symmetric. Solving $Hz=g$ accidentally gives the right answer. Premultiply each equation by the inverse gap. This changes the residual coordinates while preserving X. With $`M=\mathrm{diag}(1/\Delta)`$ the new Jacobian and drives are $MH$ and $MB$. The new multiplier must satisfy $`M^{\mathsf T}\tilde z=z`$. Thus the contracted derivative is unchanged. The scaled matrix is generally nonsymmetric.

```python
for key,(H,g,B,diag) in systems.items():
    L,Q = H/diag[:,None],B/diag[:,None]
    zscaled,derivative = property_adjoint(L,g,Q,0.)
    check(derivative,results[key])
    check(zscaled/diag,np.linalg.solve(H.T,g))
    wrong = -np.linalg.solve(L,g)@Q
    print(key,"asymmetry",np.linalg.norm(L-L.T),"wrong solve max error",max(abs(wrong-derivative)))
    assert max(abs(wrong-derivative))>1e-5
```

```text
LiH asymmetry 0.25124727888796117 wrong solve max error 0.6683632577033478
CO asymmetry 1.150038442255904 wrong solve max error 0.11096663714766009
```

## 5 · Recompute the same scalar at both signs

Use the same observable and physical field signs as in the analytic problem. Starting from the same reference at opposite strengths avoids directional bias. Use smaller numerical steps for the quadratic operators because their matrix elements can grow rapidly in the outer region. Track the occupied spaces and halve the step as a check.

```python
def occupied_match(old, new, S, minimum=.9):
    """Reject lost occupied directions in a common fixed AO basis."""
    if old.shape != new.shape or old.shape[1] == 0:
        raise ValueError("Occupied dimensions changed or empty")
    sigma = np.linalg.svd(old.conj().T@S@new,compute_uv=False)
    if sigma[-1] < minimum:
        raise ValueError("Occupied subspaces do not match")
    return sigma[-1]

def displaced(mf,W,strength):
    f = portable(scf.RHF(mf.mol))
    core = mf.get_hcore()+strength*W
    f.get_hcore = lambda *args: core
    f.conv_tol,f.conv_tol_grad = 1e-13,1e-9
    f.kernel(dm0=mf.make_rdm1())
    assert f.converged
    occupied_match(mf.mo_coeff[:,mf.mo_occ>0],f.mo_coeff[:,f.mo_occ>0],mf.get_ovlp())
    return f.make_rdm1()

numerical = {}
for key,mf in molecules.items():
    s,s2,W = operators(mf)
    def sample(k,h):
        values = [width(displaced(mf,W[k],sign*h),s,s2,mf.mol.nelectron) for sign in (1,-1)]
        return (values[0]-values[1])/(2*h)
    steps = [2e-4]*3+[5e-5]*6
    coarse = np.array([sample(i,h) for i,h in enumerate(steps)])
    fine = np.array([sample(i,h/2) for i,h in enumerate(steps)])
    numerical[key] = (4*fine-coarse)/3
    print(key,"extrapolated minus adjoint",numerical[key]-results[key])
    check(numerical[key],results[key],.001)
```

```text
LiH extrapolated minus adjoint [-0.0000003 -0.0000006 -0.0000099 -0.0000324 -0.0000315 -0.0000223
  0.        -0.0000019 -0.0000039]
```

```text
CO extrapolated minus adjoint [ 0.0000002  0.0000003 -0.0000002 -0.0000005  0.         0.0000005
  0.0000004  0.0000009  0.0000006]
```

## 6 · Test an explicit target derivative

Suppose the measuring axis rotates as the x perturbation is turned on. Parameterize it by $`u(\lambda)=u\cos\lambda+v\sin\lambda`$ with a perpendicular unit v. Here the numerical parameter controls both the field in atomic units and the angle in radians. At zero, $`s'=v\cdot r`$. Set $w=s'$. The operator derivative adds

```math
t=\frac{2}{N}\mathrm{Tr}\left[D(sw-mw)\right].
```

The Lagrangian has eliminated only the implicit orbital derivative. This term must still be added.

```python
mf = molecules["LiH"]
v = np.array([3.,0.,-1.])/np.sqrt(10)
check(u@v,0.)
r = mf.mol.intor("int1e_r")
rr = mf.mol.intor("int1e_rr").reshape(3,3,mf.mol.nao,mf.mol.nao)
D,N = mf.make_rdm1(),mf.mol.nelectron
def linear(a):
    return np.einsum("x,xpq->pq",a,r)
def quadratic(a,b):
    return np.einsum("x,y,xypq->pq",a,b,rr)
m = expectation(D,linear(u))/N
explicit = 2*expectation(D,quadratic(u,v)-m*linear(v))/N
def rotated(h):
    a = u*np.cos(h)+v*np.sin(h)
    return width(displaced(mf,r[0],h),linear(a),quadratic(a,a),N)
h = .0001
fd = (rotated(h)-rotated(-h))/(2*h)
print("orbital, explicit, total, numerical",results["LiH"][0],explicit,results["LiH"][0]+explicit,fd)
assert abs(explicit)>1e-4
check(fd,results["LiH"][0]+explicit,.001)
```

```text
orbital, explicit, total, numerical -0.9535255976229895 -0.820195917398717 -1.7737215150217065 -1.7737169594278512
```

## 7 · Count right-hand sides, not wall-clock promises

For P independent perturbations and one scalar target, the direct approach needs P solution columns and the adjoint needs one. Both can reuse a factorization. Building all perturbations and contracting them still costs work. If the number of target observables exceeds P, the direct route can be preferable.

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

def adjoint_view(species="CO",count=9):
    k = np.arange(1,count+1)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.7,3.8),layout="constrained")
    a.plot(k,k,"o-",color=ink,label="Direct")
    a.plot(k,np.ones(count),"s--",color=teal,label="Adjoint")
    a.set(xlim=(.7,9.3),ylim=(0,10),xticks=range(1,10),title="One scalar observable",
          xlabel="Perturbations",ylabel="Solution columns")
    a.legend(frameon=False)
    diff = np.abs(results[species][:count]-numerical[species][:count])
    b.bar(labels[:count],np.maximum(diff,1e-14),color=coral)
    b.set(yscale="log",title=species+"   ·   numerical check",
          xlabel="Perturbing operator",ylabel="Absolute discrepancy / au")
    show(fig)
adjoint_view()
```

![Direct and adjoint response costs and derivatives of a molecular second moment](figures/16-adjoints-and-z-vectors-1.png)

Move the count from one to nine. The error bars report numerical discrepancies in each derivative's own atomic units. The first three and remaining six have different dimensions.

```python
_ = widgets.interact(adjoint_view,species=["CO","LiH"],count=widgets.IntSlider(min=1,max=9,value=9,continuous_update=False))
```

**Exercise with a prediction.** Change the target to the sum of the variances along three perpendicular axes. Form the sum of their orbital gradients before solving. Linearity implies that its Z-vector equals the sum of three separately solved Z-vectors. The same idea applies to a weighted sum of observables.

**Scope and sources.** This is an orbital adjoint for an RHF-based observable. Correlated energy derivatives can also require amplitude multipliers and derivative integrals. See [Handy and Schaefer, 1984](https://doi.org/10.1063/1.447489), [Helgaker et al., 2012](https://doi.org/10.1021/cr2002239) and the [PySCF MP2 density documentation](https://pyscf.org/pyscf_api_docs/pyscf.mp.html) to distinguish a density with orbital relaxation from an unrelaxed contraction.

[15 · Coupled-perturbed Kohn–Sham](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/15-coupled-perturbed-ks.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [17 · Analytical molecular forces](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/17-analytical-forces.md)
