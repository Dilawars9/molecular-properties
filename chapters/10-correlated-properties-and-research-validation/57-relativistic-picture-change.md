# 57 · Relativistic operators and picture change

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/57-relativistic-picture-change.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/57-relativistic-picture-change.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/57-relativistic-picture-change.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [03 · One electron, two electrons and the energy of a pair](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/03-reduced-densities.md) · [25 · Magnetic perturbations and gauge origin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/25-magnetic-gauge.md) · [56 · Coupled-cluster properties and lambda equations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md)

**What happens to an observable when we eliminate the small component of a relativistic wavefunction?** For HCl, HBr and HI we will build a spin-free exact two-component one-electron Hamiltonian (SFX2C-1e), transform the position operator and isolate the change in dipole at identical density. A second calculation on HI tests whether a large apparent effect survives a change in contraction.

Use all electrons, point nuclei, fixed representative geometries and the same spatial AO basis in both sectors after restricted kinetic balance. The spin-free construction omits spin–orbit coupling and retains the ordinary two-electron Coulomb interaction. We study a zero-field electric expectation. Magnetic response and derivatives of the field-dependent decoupling require additional terms.

**Run the experiment.** Use a fresh CPU session and Run all. The first cell installs PySCF and Basis Set Exchange on Colab if needed. PySCF obtains x2c-svpall from the local Basis Set Exchange package. The static figure remains visible on GitHub. Run the control cell in a live kernel to explore it.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault("OMP_NUM_THREADS","1")
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    for package,wanted in [("pyscf","2.15.0"),("basis-set-exchange","0.12")]:
        try:
            installed = version(package)
        except PackageNotFoundError:
            installed = None
        if installed != wanted:
            subprocess.check_call([sys.executable,"-m","pip","install","-q",package+"=="+wanted])
print("Basis Set Exchange",version("basis-set-exchange"))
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
Basis Set Exchange 0.12
```

```text
PySCF 2.15.0 NumPy 2.5.5 SciPy 1.18.1
```

```python
from scipy import constants
debye = constants.physical_constants["atomic unit of electric dipole moment"][0]*constants.c*1.e21
speed = lib.param.LIGHT_SPEED
length = {"Cl":1.275,"Br":1.414,"I":1.609}
def molecule(atom,free=False):
    m = gto.M(atom=[[atom,(0,0,0)],["H",(0,0,length[atom])]],
              basis="x2c-svpall",unit="Angstrom",verbose=0)
    return m.decontract_basis()[0] if free else m

print("c / au",speed)
for atom in length:
    m = molecule(atom)
    print("H"+atom,"electrons, spatial functions",m.nelectron,m.nao)
```

```text
c / au 137.03599967994
HCl electrons, spatial functions 18 23
HBr electrons, spatial functions 36 37
HI electrons, spatial functions 54 41
```

## 1 · Balance the two components

Subtract the rest energy from the Dirac equation. The large and small diagonal operators become $V$ and $V-2c^2$ and the off-diagonal operator is $`c\,\boldsymbol\sigma\cdot\mathbf p`$. At low momentum the small component is approximately $`(\boldsymbol\sigma\cdot\mathbf p)/(2c)`$ times the large component. Apply this relation to the **basis functions**, allowing independent expansion coefficients. Since $`(\boldsymbol\sigma\cdot\mathbf p)^2=p^2`$, the small-component overlap becomes $K=T/(2c^2)$ with $T$ the ordinary kinetic matrix.

The cross block is $T$. The small diagonal block contains $-2c^2K=-T$ and the scalar part of the potential sandwich. Define $`W_{\mu\nu}=\sum_k\langle p_k\chi_\mu|V|p_k\chi_\nu\rangle`$. Dropping the spin-vector part gives the real generalized eigenproblem

```math
H\binom{C_L}{C_S}=
\begin{pmatrix} V&T\\ T&W/(4c^2)-T\end{pmatrix}
\binom{C_L}{C_S}=
\begin{pmatrix} S&0\\0&K\end{pmatrix}
\binom{C_L}{C_S}\epsilon .
```

Here $S$ is AO overlap. The subscript $S$ on $`C_S`$ denotes the small component. Choose the upper half of the spectrum after checking the gap around $-c^2$. This assumes a well-conditioned, ordinary molecular electronic branch. A near-linear dependency in the metric calls for a basis review.

## 2 · Pull the electronic subspace back to the AO metric

In the electronic eigenvectors solve $`X C_L=C_S`$. Any vector of this subspace is $(u,Xu)^T$ in block notation, with norm $u^T M u$ and $M=S+X^TKX$. Returning $u$ as the new AO coefficients would silently change the normalization. Seek a renormalizer $R$ with $R^TMR=S$. In a symmetrically orthogonalized basis the metric is $A=S^{-1/2}MS^{-1/2}$. Insert its inverse square root between the two basis changes

```math
R=S^{-1/2}A^{-1/2}S^{1/2},\qquad
B=\binom{R}{XR},\qquad h_+=B^THB.
```

Substitution gives $S^{1/2}A^{-1/2}AA^{-1/2}S^{1/2}=S$. The order matters because $M$ and $S$ need not commute. Test the electronic eigenvalues as well as the overlap.

```python
def scalar_decoupling(S,T,V,W,c):
    """Spin-free one-electron X2C in a common, linearly independent AO basis."""
    from scipy.linalg import eigh,block_diag
    n = len(S)
    K = T/(2*c*c)
    H = np.block([[V,T],[T,W/(4*c*c)-T]])
    e,U = eigh(H,block_diag(S,K),driver="gvd")
    if not e[n-1] < -c*c < e[n]:
        raise ValueError("Check separation of the electronic subspace")
    X = np.linalg.solve(U[:n,n:].T,U[n:,n:].T).T
    metric = S+X.T@K@X
    def power(A,p):
        w,v = eigh(A,driver="evd")
        if w.min()<=1.e-12:
            raise ValueError("Ill-conditioned metric")
        return (v*w**p)@v.T
    A = power(S,-.5)
    R = A@power(A@metric@A,-.5)@power(S,.5)
    return X,R,H,metric

def picture_even(X,R,large,small):
    """Pull a block diagonal operator back into the original AO metric."""
    return R.T@(large+X.T@small@X)@R

def decouple(m):
    S,T,V,W = [m.intor_symmetric("int1e_"+key) for key in ("ovlp","kin","nuc","pnucp")]
    X,R,H,M = scalar_decoupling(S,T,V,W,speed)
    B = np.vstack((R,X@R))
    h = B.T@H@B
    K = T/(2*speed**2)
    check(R.T@M@R,S,2.e-8)
    check(picture_even(X,R,S,K),S,2.e-8)
    high = eigh(H,scipy.linalg.block_diag(S,K),eigvals_only=True,driver="gvd")[m.nao:]
    check(eigh(h,S,eigvals_only=True,driver="gvd"),high,2.e-6)
    return X,R,h,S,K
X,R,h,S,K = decouple(molecule("Br"))
print("Largest absolute changes from identity",abs(X-np.eye(len(X))).max(),
      abs(R-np.eye(len(R))).max())
```

```text
Largest absolute changes from identity 0.05447166687373141 0.009714337967715259
```

## 3 · Transform the observable

A block-diagonal (even) scalar observable with blocks $`O_L`$ and $`O_S`$ has matrix

```math
O_+=R^T(O_L+X^TO_SX)R .
```

For position $`r_j`$ the large block is the usual dipole integral. The small block is $`\sum_k\langle p_k\chi_\mu|r_j|p_k\chi_\nu\rangle/(4c^2)`$. In the PySCF integral `int1e_sprsp` each direction has four quaternion components. Select index 3, the scalar component. Applying the renormalizer to the large block alone would even fail the identity-operator check above.

Translate the origin by $a$ along $z$. Subtract $aS$ from the large block and $aK$ from the small block. Linearity then demands $`z_+\mapsto z_+-aS`$. A spin-summed density $D$ contributes $`+a\,\mathrm{Tr}(DS)`$ to the electronic moment. Nuclear translation contributes $`-a\sum_A Z_A`$, giving exact cancellation for a neutral molecule.

```python
def position(m,X,R,S,K):
    r = m.intor("int1e_r")
    prp = m.intor_symmetric("int1e_sprsp").reshape(3,4,m.nao,m.nao)[:,3]/(4*speed**2)
    pc = picture_even(X,R,r,prp)
    a = 1.7
    shifted = picture_even(X,R,r[2]-a*S,prp[2]-a*K)
    check(shifted,pc[2]-a*S)
    return r,prp,pc,shifted
```

## 4 · Separate changes of state and operator

Use three measurements. First solve ordinary RHF with $h=T+V$. Then solve RHF with $`h_+`$ and keep the bare position. Finally use the transformed position with that **same** scalar density. The nuclear part is identical, so the two increments are

```math
\Delta_{\mathrm{state}}=-\mathrm{Tr}[(D_+-D_0)z],\qquad
\Delta_{\mathrm{op}}=-\mathrm{Tr}[D_+(z_+-z)] .
```

The partition depends on the path. If the operator is changed first, the cross term moves to the other increment. Disable PySCF's automatic decontraction so the manual construction and library use precisely the same spaces. In the last run release the contractions for both calculations together.

```python
def measure(atom,free=False):
    m = molecule(atom,free)
    X,R,h,S,K = decouple(m)
    bare = portable(scf.RHF(m)).run(conv_tol=1.e-11)
    scalar = portable(scf.RHF(m).sfx2c1e())
    scalar.with_x2c.xuncontract = False
    scalar.conv_tol = 1.e-11
    scalar.kernel(dm0=bare.make_rdm1())
    assert bare.converged and scalar.converged
    check(h,scalar.get_hcore(),2.e-7)
    check(X,scalar.with_x2c.get_xmat(),2.e-7)
    r,prp,pc,shifted = position(m,X,R,S,K)
    check(pc,scalar.with_x2c.picture_change(("int1e_r",prp)),2.e-7)
    D0,D = bare.make_rdm1(),scalar.make_rdm1()
    nuclear = m.atom_charges()@m.atom_coords()[:,2]
    mu = nuclear-np.sum(D*pc[2])
    check(mu,nuclear-1.7*m.nelectron-np.sum(D*shifted),2.e-7)
    result = np.array([nuclear-np.sum(D0*r[2]),nuclear-np.sum(D*r[2]),mu])
    check(np.diff(result),[-np.sum((D-D0)*r[2]),-np.sum(D*(pc[2]-r[2]))])
    return debye*result

series = {atom:measure(atom) for atom in length}
uncontracted = measure("I",True)
for atom,x in [*series.items(),("I free",uncontracted)]:
    print("H"+atom,"NR, scalar/bare, scalar/transformed / D",x,"operator / microD",1.e6*np.diff(x)[1])
```

```text
HCl NR, scalar/bare, scalar/transformed / D [1.4067364 1.3921086 1.3921003] operator / microD -8.27607890263593
HBr NR, scalar/bare, scalar/transformed / D [1.225491  1.0743314 1.0742983] operator / microD -33.10897417141412
HI NR, scalar/bare, scalar/transformed / D [1.6238111 0.5683655 0.5683761] operator / microD 10.638077915348099
HI free NR, scalar/bare, scalar/transformed / D [0.7669813 0.6393366 0.639338 ] operator / microD 1.3476996619798953
```

## 5 · When the biggest bar misleads

For contracted HI the ordinary and scalar results are about 1.624 and 0.568 D. Release the contractions and they become roughly 0.767 and 0.639 D. The basis was optimized for relativistic work. Forcing the same contracted radial shapes on a nonrelativistic core can give an unbalanced comparison. The first difference cannot be quoted as a basis-converged relativistic correction.

The fixed-density operator correction is just tens of microdebye here and can change sign. It involves cancellation between the small block and normalization. Use its own axis and inspect the decontracted control. The result is specific to an electric dipole. Operators concentrated near the nucleus can have different sensitivity.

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

def heavy_view(atom="I"):
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.5),layout="constrained")
    for key,x in series.items():
        a.plot(range(3),x,"o-",lw=2.5 if atom==key else 1,
               color=teal if atom==key else "0.65")
        a.text(2.09,x[-1],"H"+key,va="center")
    a.plot(range(3),uncontracted,"o--",color=gold)
    a.text(2.09,uncontracted[-1]+.03,"HI free",color=ink)
    a.set(xticks=range(3),xticklabels=["NR","Scalar","Transformed"],xlim=(-.15,2.8),
          ylabel="Dipole / D",title="States and operators")
    vals = [1.e6*(x[2]-x[1]) for x in [*series.values(),uncontracted]]
    b.bar(["HCl","HBr","HI","HI free"],vals,color=[teal if k==atom else ink for k in length]+[gold])
    b.axhline(0,lw=.7,color=ink)
    b.set(title="Operator alone",ylabel="Change / microdebye")
    show(fig)
heavy_view()
```

![Hydrogen halide dipoles and isolated operator corrections under scalar X2C](figures/57-relativistic-picture-change-1.png)

Select each halogen. Which change would you have attributed to picture change if only the two endpoints had been printed?

```python
_ = widgets.interact(heavy_view,atom=["I","Br","Cl"])
```

## 6 · Source trail and research boundary

Follow [PySCF's scalar X2C source](https://pyscf.org/_modules/pyscf/x2c/sfx2c1e.html) through `get_hcore`, `picture_change` and `dip_moment`. [Cheng and Gauss](https://doi.org/10.1063/1.3624397) develop derivatives of the one-electron decoupling. [Pollak and Weigend](https://doi.org/10.1021/acs.jctc.7b00593) describe the basis design. A point nucleus here is an explicit simplification relative to their finite-nucleus design.

**Research exercise.** Repeat with a larger X2C basis at fixed geometry and then change the nuclear model alone. Archive each overlap minimum eigenvalue. To extend to a heavy-element shielding tensor require a spin–orbit reference, matching magnetic gauge, nuclear model and operator transformation, including response of the decoupling where appropriate. The scalar validation above cannot certify such a tensor.

[56 · Coupled-cluster properties and lambda equations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/56-coupled-cluster-response.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [58 · Basis and model convergence by property](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md)
