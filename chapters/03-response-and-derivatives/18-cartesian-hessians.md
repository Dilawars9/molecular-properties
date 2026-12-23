# 18 · Nuclear response and Cartesian Hessians

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/18-cartesian-hessians.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/18-cartesian-hessians.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/18-cartesian-hessians.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [14 · Coupled-perturbed Hartree–Fock](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/14-coupled-perturbed-hf.md) · [17 · Analytical molecular forces](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/17-analytical-forces.md)

**Why does a linear molecule have five external directions while a bent molecule has six?** Find stationary structures of CO₂ and H₂O, differentiate every Cartesian gradient component, then rebuild the analytical RHF Hessian with a nuclear CPHF solve. Separate electronic relaxation from explicit integral curvature and check translations and rotations without projecting them away first.

## 1 · Find a meaningful place to test curvature

The unweighted Cartesian Hessian has entries

```math
K_{Ax,By}=\frac{\partial g_{Ax}}{\partial R_{By}},
\qquad E(R+s)=E(R)+g^{\mathsf T}s+\tfrac12 s^{\mathsf T}Ks+\cdots .
```

Its units are hartree per bohr squared. A Hessian element couples two Cartesian coordinates. A vibrational frequency additionally requires masses and a dynamical eigenproblem.

Optimize only symmetry-independent coordinates at RHF/6-31G. For water use the x and z coordinates of one H, reflecting x for the other. For CO₂ use the positive O displacement along z. The central atom stays at the origin. Reflection and translation determine the remaining gradients, but we still check **all** components. Root finding gives a stationary geometry. Curvature will tell us whether it is a local minimum.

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
from scipy.optimize import root
from pyscf import ao2mo
from pyscf.hessian import rhf as rhf_hessian
def geometry(name,p):
    if name=="H₂O":
        x,z = p
        return ["O","H","H"],np.array([[0,0,0],[x,0,z],[-x,0,z]])
    z = p[0]
    return ["C","O","O"],np.array([[0,0,0],[0,0,z],[0,0,-z]])

def solve_at(labels,R):
    m = gto.M(atom=list(zip(labels,R)),unit="Bohr",basis="6-31g",verbose=0)
    mf = portable(scf.RHF(m))
    mf.conv_tol,mf.conv_tol_grad = 1e-13,1e-9
    mf.conv_tol_cpscf = 1e-11
    mf.kernel()
    assert mf.converged
    return mf

def stationary(name,start):
    def residual(p):
        mf = solve_at(*geometry(name,p))
        g = mf.nuc_grad_method().kernel()
        return g[1,[0,2]] if name=="H₂O" else g[1,[2]]
    sol = root(residual,start,options={"eps":1e-10,"xtol":1e-8})
    mf = solve_at(*geometry(name,sol.x))
    largest = np.max(abs(mf.nuc_grad_method().kernel()))
    print(name,"parameters / bohr",sol.x,"max gradient",largest,"solver status",sol.message)
    assert largest < 1e-6
    return mf

models = {"H₂O":stationary("H₂O",[1.43,1.1]),"CO₂":stationary("CO₂",[2.18])}
```

```text
H₂O parameters / bohr [1.4837497 1.0093896] max gradient 8.43769498715119e-13 solver status The solution converged.
```

```text
CO₂ parameters / bohr [2.1939915] max gradient 1.9184653865522705e-13 solver status The solution converged.
```

## 2 · Construct a numerical Hessian without enforcing symmetry

For coordinate j displace only that coordinate by $+h$ and $-h$. Rebuild the basis and reoptimize the electrons at both geometries. Each pair of gradients yields one **column**. For three atoms the full procedure needs 18 displaced gradients per structure and step.

```math
K_{ij}(h)=\frac{g_i(R+h e_j)-g_i(R-h e_j)}{2h}+O(h^2).
```

PySCF returns a tensor ordered by atom A, atom B, Cartesian x, Cartesian y. Our flattened index is $3A+x$. Transpose the middle two axes before reshaping. A naive reshape of a three-atom Hessian is especially treacherous because all four axes happen to have length three.

```python
def by_gradients(mf,h):
    m = mf.mol
    labels = [m.atom_symbol(i) for i in range(m.natm)]
    R = m.atom_coords()
    out = np.empty((R.size,R.size))
    def grad(X):
        return solve_at(labels,X).nuc_grad_method().kernel().ravel()
    for j in range(R.size):
        delta = np.zeros_like(R)
        delta.flat[j] = h
        out[:,j] = (grad(R+delta)-grad(R-delta))/(2*h)
    return out

def flatten(t):
    n = t.shape[0]*3
    return t.transpose(0,2,1,3).reshape(n,n)

numerical,analytic = {},{}
for key,mf in models.items():
    raw = mf.Hessian().kernel()
    exact = analytic[key] = flatten(raw)
    check(exact[:3,3:6],raw[0,1])
    for h in [.002,.001]:
        K = by_gradients(mf,h)
        print(key,h,"max asymmetry, error",abs(K-K.T).max(),abs(K-exact).max())
    numerical[key] = K
    check(K,exact,3e-5)
```

```text
H₂O 0.002 max asymmetry, error 1.969373742305436e-06 2.0985748159230155e-06
```

```text
H₂O 0.001 max asymmetry, error 4.964957255881863e-07 5.280735868584685e-07
```

```text
CO₂ 0.002 max asymmetry, error 1.1864942539574486e-07 1.6445600730996546e-05
```

```text
CO₂ 0.001 max asymmetry, error 1.0203993983104453e-07 4.278692691039865e-06
```

## 3 · Differentiate the moving orbital basis

For coordinate y denote the explicit AO Fock derivative at fixed AO density by $F^{[y]}$. It includes the derivative of the core and the two-electron integrals. Let $`S_y`$ be the overlap derivative. In contrast to an electric field, the occupied part of the orbital derivative can no longer be zero. Differentiate $`O^{\mathsf T}SO=I`$ and choose the symmetric occupied gauge.

```math
O_y=OU_y+VX_y^{\mathsf T},\qquad
U_y+U_y^{\mathsf T}=-O^{\mathsf T}S_yO,\qquad
U_y=-\tfrac12 O^{\mathsf T}S_yO .
```

The occupied part produces a known density change $`D^o_y=2(OU_yO^{\mathsf T}+OU_y^{\mathsf T}O^{\mathsf T})`$. Move its induced potential to the driving side. The same static matrix H as in Chapter 14 governs the unknown virtual response.

```math
\sum_{jb}H_{ia,jb}X_{jb,y}=
-\langle a|F^{[y]}+G[D^o_y]-\epsilon_i S_y|i\rangle.
```

Use PySCF's `make_h1` for explicit integral derivatives. Construct U, all nine right-hand sides, H and the first-order orbitals explicitly. The helper G builds the induced closed-shell potential from AO integrals.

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

def overlap_derivatives(mol):
    """Derivatives of AO overlap indexed by atom, coordinate and two AOs."""
    bra = -mol.intor("int1e_ipovlp",comp=3)
    dS = np.zeros((mol.natm,*bra.shape))
    for A,(_,_,p,q) in enumerate(mol.aoslice_by_atom()):
        dS[A,:,p:q] = bra[:,p:q]
    return dS+dS.swapaxes(-1,-2)

def nuclear_response(mf):
    O,V,gaps = orbital_space(mf)
    no,nv = gaps.shape
    C = np.column_stack([O,V])
    eps = mf.mo_energy[mf.mo_occ>0]
    hess = mf.Hessian()
    eri = ao2mo.kernel(mf.mol,C,compact=False).reshape((C.shape[1],)*4)
    A,B = singlet_blocks(eri,gaps)
    H = (A+B).reshape(gaps.size,gaps.size)
    raw = hess.make_h1(mf.mo_coeff,mf.mo_occ)
    F = np.asarray(raw).reshape(-1,len(O),len(O))
    S = overlap_derivatives(mf.mol).reshape(F.shape)
    U = -.5*(O.T@S@O)
    def density_change(dO):
        side = dO@O.T
        return 2*(side+side.swapaxes(-1,-2))
    def G(D):
        J,K = mf.get_jk(dm=D)
        return J-.5*K
    Fknown = F+G(density_change(O@U))
    rhs = V.T@(Fknown@O-(S@O)*eps)
    rhs = rhs.transpose(0,2,1).reshape(len(F),-1).T
    X = np.linalg.solve(H,-rhs)
    check(H@X,-rhs,1e-10)
    dO = O@U+V@X.T.reshape(-1,no,nv).transpose(0,2,1)
    overlap = O.T@mf.get_ovlp()@dO
    check(overlap+overlap.swapaxes(-1,-2)+O.T@S@O,0,1e-9)
    Ftotal = F+G(density_change(dO))
    dE = O.T@Ftotal@O+U*(eps[:,None]+eps[None,:])
    refO,refE = hess.solve_mo1(mf.mo_energy,mf.mo_coeff,mf.mo_occ,raw)
    check(dO,np.asarray(refO).reshape(dO.shape),3e-6)
    check(dE,np.asarray(refE).reshape(dE.shape),3e-6)
    return F,S,dO,dE

responses = {key:nuclear_response(mf) for key,mf in models.items()}
for key,(_,_,dO,dE) in responses.items():
    print(key,"orbital derivatives and occupied multiplier derivatives",dO.shape,dE.shape)
```

```text
H₂O orbital derivatives and occupied multiplier derivatives (9, 13, 5) (9, 5, 5)
CO₂ orbital derivatives and occupied multiplier derivatives (9, 27, 11) (9, 11, 11)
```

## 4 · Reconstruct the relaxation terms

In this gauge the occupied energy matrix need not stay diagonal. Differentiating the projected Fock matrix gives

```math
\epsilon_y=O^{\mathsf T}(F^{[y]}+G[D_y])O+U_y\epsilon+\epsilon U_y .
```

In Chapter 17 the metric contribution was $`-\mathrm{Tr}(W S_x)`$ with $`W=2O\epsilon O^{\mathsf T}`$. Differentiate W. The two orbital terms are equal after contraction and the energy-matrix term appears once. Likewise the density derivative contracted with the explicit Fock derivative supplies two equal orbital terms. With $`\langle A,B\rangle=\mathrm{Tr}(A^{\mathsf T}B)`$,

```math
\begin{aligned}
K_{xy}^{\rm resp}={}&4\langle F^{[x]}O-S_xO\epsilon,O_y\rangle\\[0pt]
&-2\langle O^{\mathsf T}S_xO,\epsilon_y\rangle .
\end{aligned}
```

This is a hybrid implementation. PySCF supplies `partial_hess_elec` for explicit second integral derivatives at fixed orbital coefficients. We add the response above and the nuclear curvature. The nuclear pair potential $`Z_A Z_B/r`$ contributes $`Z_A Z_B(3uu^{\mathsf T}-I)/r^3`$ to each diagonal block and its negative to the two cross blocks, with u the bond unit vector.

```python
def dipole_coupling(vector):
    """Map a source dipole to the electric field at displacement vector in bohr."""
    d = np.asarray(vector,dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-10:
        raise ValueError("Supply one nonzero finite displacement")
    r = np.linalg.norm(d)
    u = d/r
    return (3*np.outer(u,u)-np.eye(3))/r**3

def nuclear_hessian(R,Z):
    """Point-charge curvature in atom-major Cartesian order."""
    R,Z = np.asarray(R),np.asarray(Z)
    h = np.zeros((len(Z),3,len(Z),3))
    for i in range(len(Z)):
        for j in range(i):
            d = R[i]-R[j]
            block = Z[i]*Z[j]*dipole_coupling(d)
            h[i,:,i,:] += block
            h[j,:,j,:] += block
            h[i,:,j,:] -= block
            h[j,:,i,:] -= block
    return h.reshape(R.size,R.size)

def assemble(mf,parts):
    F,S,dO,dE = parts
    O = mf.mo_coeff[:,mf.mo_occ>0]
    eps = mf.mo_energy[mf.mo_occ>0]
    orbitals = 4*np.einsum("xpi,ypi->xy",F@O-(S@O)*eps,dO)
    multipliers = -2*np.einsum("xij,yij->xy",O.T@S@O,dE)
    m = mf.mol
    nuclei = nuclear_hessian(m.atom_coords(),m.atom_charges())
    hess = mf.Hessian()
    check(nuclei,flatten(hess.hess_nuc()))
    partial = flatten(hess.partial_hess_elec())
    return partial+nuclei,orbitals,multipliers

for key,mf in models.items():
    fixed,orbitals,energy = assemble(mf,responses[key])
    rebuilt = fixed+orbitals+energy
    print(key,"fixed and response contributions to the central–neighbor block")
    print(fixed[:3,3:6],"\n",(orbitals+energy)[:3,3:6])
    print("max full discrepancy",abs(rebuilt-analytic[key]).max())
    check(rebuilt,analytic[key],5e-6)
```

```text
H₂O fixed and response contributions to the central–neighbor block
[[-0.2182404 -0.        -0.1144508]
 [-0.         0.0137642 -0.       ]
 [-0.2185644 -0.        -0.1641737]]
 [[-0.1942761  0.        -0.1661827]
 [ 0.        -0.0137642 -0.       ]
 [ 0.0131804  0.        -0.0553424]]
max full discrepancy 8.308578686166967e-10
```

```text
CO₂ fixed and response contributions to the central–neighbor block
[[-0.1424801 -0.         0.       ]
 [-0.        -0.1424801  0.       ]
 [ 0.         0.        -0.0131552]]
 [[ 0.0712984  0.         0.       ]
 [ 0.         0.0712984 -0.       ]
 [ 0.        -0.        -0.9178098]]
max full discrepancy 3.1598523797526923e-10
```

## 5 · Verify the external null space

A common translation changes no interparticle distance. Its three tangent vectors must lie in the null space anywhere on an isolated molecular energy surface. For a rotation with skew generator L, rotational covariance of the gradient instead gives $K(LR)=Lg$. Therefore a rotation is generally a null direction only **at stationarity**.

Center the coordinates and form three rotational tangents using cross products. In a linear molecule a rotation about its own axis gives zero. A singular-value decomposition of all six trial columns identifies the independent directions without having to guess the molecular axis. Test the raw Hessian on those columns before any projection. The remaining directions are unweighted internal displacements.

```python
def external_space(coords, threshold=1e-9):
    """Orthonormal translations and nonzero infinitesimal rotations, unweighted."""
    R = np.asarray(coords,dtype=float)
    R = R-R.mean(axis=0)
    translations = np.tile(np.eye(3),(len(R),1))
    rotations = np.column_stack([np.cross(axis,R).ravel() for axis in np.eye(3)])
    U,s,_ = np.linalg.svd(np.column_stack([translations,rotations]),full_matrices=False)
    return U[:,s>threshold*s[0]]

for key,mf in models.items():
    Q = external_space(mf.mol.atom_coords())
    K = analytic[key]
    assert Q.shape[1] == (5 if key=="CO₂" else 6)
    check(K@Q,0,5e-6)
    internal = scipy.linalg.null_space(Q.T)
    curvatures = np.linalg.eigvalsh(internal.T@K@internal)
    print(key,"external rank",Q.shape[1],"max null residual",abs(K@Q).max())
    print("internal curvatures / Eh per bohr²",curvatures)
    assert np.min(curvatures)>0
```

```text
H₂O external rank 6 max null residual 9.28482430147887e-10
internal curvatures / Eh per bohr² [0.1991581 0.9340172 1.4284636]
CO₂ external rank 5 max null residual 2.629919615415588e-10
internal curvatures / Eh per bohr² [0.2135452 0.2135452 1.1990418 2.7928951]
```

## 6 · Inspect the blocks

Select two atom indices. The highlighted region of the full matrix appears on the right at its own scale. Exchanging the selected atoms transposes the block. Off-diagonal blocks need not themselves be symmetric.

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

from matplotlib.patches import Rectangle
def block_view(species="H₂O",atom_a=0,atom_b=1):
    K = analytic[species]
    names = [models[species].mol.atom_symbol(i)+str(i) for i in range(3)]
    i,j = atom_a*3,atom_b*3
    block = K[i:i+3,j:j+3]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.7,4.1),layout="constrained")
    for ax,M in [(a,K),(b,block)]:
        bound = max(1e-9,np.max(abs(M)))
        im = ax.imshow(M,cmap="RdBu_r",vmin=-bound,vmax=bound)
        fig.colorbar(im,ax=ax,shrink=.77)
    a.add_patch(Rectangle((j-.5,i-.5),3,3,fill=False,color=gold,lw=3))
    a.set(xticks=[1,4,7],yticks=[1,4,7],xticklabels=names,yticklabels=names,title=species+"   ·   Cartesian curvature")
    b.set(xticks=range(3),yticks=range(3),xticklabels=list("xyz"),yticklabels=list("xyz"),
          title=names[atom_a]+" × "+names[atom_b]+"   ·   Eh / bohr²")
    for p,q in np.ndindex(block.shape):
        b.text(q,p,f"{block[p,q]:.3f}",ha="center",va="center",
               color="white" if abs(block[p,q])>.55*bound else ink,fontsize=9)
    show(fig)
block_view()
```

![Cartesian Hessian and a selected atom pair block of water](figures/18-cartesian-hessians-1.png)

Inspect the two transverse curvatures of CO₂. Compare the block coupling the terminal atoms with the central–terminal block. Locate the repeated bending curvature in the printed internal spectrum.

```python
_ = widgets.interact(block_view,species=list(models),atom_a=[0,1,2],atom_b=[1,0,2])
```

**Exercise with a prediction.** Stretch one O–H distance and repeat the raw external test away from the optimized structure. Translations should still vanish. The residual under rotations now depends on the nonzero gradient. Projecting first would hide this diagnostic. The next step toward a vibrational analysis is to mass-weight K and construct external directions in the same mass metric.

**Source tour.** Trace `make_h1`, `solve_mo1`, `partial_hess_elec` and `hess_elec` in [PySCF's RHF Hessian implementation](https://pyscf.org/_modules/pyscf/hessian/rhf.html). Compare the mass treatment in [PySCF's vibrational analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html) and the formalism of [Pople et al.](https://doi.org/10.1002/qua.560160825).

[17 · Analytical molecular forces](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/03-response-and-derivatives/17-analytical-forces.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
