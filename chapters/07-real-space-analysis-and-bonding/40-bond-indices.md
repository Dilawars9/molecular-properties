# 40 · Mayer and Wiberg bond indices

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/40-bond-indices.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/40-bond-indices.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [37 · Mulliken and Löwdin populations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

Why does a triple bond sometimes give an index above three? Calculate a pair matrix for N₂, staggered ethane and planar ethylene. Then change the distance and the metric separately. A bond index depends on the representation and the electronic state.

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
def closed(atoms,basis="6-31g",charge=0):
    m = gto.M(atom=atoms,unit="Angstrom",basis=basis,charge=charge,verbose=0)
    f = portable(scf.RHF(m))
    f.conv_tol,f.conv_tol_grad = 1e-12,1e-8
    f.kernel()
    assert f.converged
    return f



length = {"N₂":1.098,"Ethane":1.535,"Ethylene":1.338,"Acetylene":1.203}
def geometry(name,stretch=0.):
    z = np.array([0.,0.,1.])
    half = (length[name]+stretch)/2
    atom = "N" if name=="N₂" else "C"
    result = [(atom,-half*z),(atom,half*z)]
    for sign in (-1,1):
        if name=="Ethane":
            phase = 0. if sign<0 else np.pi/3
            for t in phase+np.arange(3)*2*np.pi/3:
                d = (sign*z+np.sqrt(8)*np.array([np.cos(t),np.sin(t),0.]))/3
                result.append(("H",sign*half*z+1.09*d))
        if name=="Ethylene":
            for side in (-1,1):
                result.append(("H",[side*.923,0.,sign*(half+.567)]))
        if name=="Acetylene":
            result.append(("H",sign*(half+1.061)*z))
    return result


f = closed(geometry("Ethylene"),"cc-pvdz")
D,S = f.make_rdm1(),f.get_ovlp()
def owners(m):
    return np.repeat(np.arange(m.natm),np.diff(m.aoslice_by_atom()[:,2:4],axis=1).ravel())
ids = owners(f.mol)
print("Functions per atom",np.bincount(ids))
check(D@S@D,2*D)
```

```text
Functions per atom [14 14  5  5  5  5]
```

## 1 · Follow an electron pair through the metric

For a closed-shell determinant $`D=2C_oC_o^T`$. Because $`C_o^TSC_o=I`$, the mixed matrix $T=DS$ satisfies $T^2=2T$. Partition its rows and columns by parent atoms. Define a block trace including the diagonal for now,

```math
K_{AB}=\mathrm{Tr}(T_{AB}T_{BA})=
\sum_{\mu\in A}\sum_{\nu\in B}T_{\mu\nu}T_{\nu\mu}.
```

Cycling the trace makes this symmetric even for rectangular blocks. For a fixed row atom,

```math
\sum_B K_{AB}=\mathrm{Tr}[(T^2)_{AA}]=2\mathrm{Tr}(T_{AA})=2N_A .
```

Subtracting the same-atom term gives the sum of interatomic indices, often called a valence index. The diagonal contains intra-atomic terms and is removed only after testing this identity. Since $DS$ need not be symmetric, squaring every element in place gives a different answer.

```python
def population_matrix(D,S,method):
    """One real spin or total density. The diagonal gives AO populations."""
    if method=="Mulliken":
        return D@S
    if method!="Löwdin":
        raise ValueError("Choose Mulliken or Löwdin")
    from scipy.linalg import eigh
    s,U = eigh(S,driver="evd")
    if s[0]<=1e-10*s[-1]:
        raise ValueError("Check linear dependence before assigning AO labels")
    root = (U*np.sqrt(s))@U.T
    return root@D@root

def group_map(labels):
    """Incidence matrix from AO rows to integer labels starting at zero."""
    labels = np.asarray(labels,int)
    if labels.ndim!=1 or labels.min()<0:
        raise ValueError("Expected a vector of nonnegative group labels")
    return np.eye(labels.max()+1)[labels]

G = group_map(ids)
T = D@S
full = G.T@(T*T.T)@G
check(full.sum(axis=1),2*G.T@np.diag(T))
ab = T[np.ix_(ids==0,ids==1)]
ba = T[np.ix_(ids==1,ids==0)]
print("Mayer C–C, incorrect square, reverse square",
      np.trace(ab@ba),np.sum(ab**2),np.sum(ba**2))
check(np.trace(ab@ba),full[0,1])
print("Row sums after removing self terms",full.sum(axis=1)-full.diagonal())
```

```text
Mayer C–C, incorrect square, reverse square 2.0583706941616593 2.636429326001292 2.6364293260009486
Row sums after removing self terms [4.0246422 4.0246422 0.9757385 0.9757385 0.9757385 0.9757385]
```

## 2 · Change the representation, then derive the spin factor

For a symmetric Löwdin basis let $L=S^{1/2}DS^{1/2}$. The metric disappears and $L$ is symmetric. The Wiberg index in this convention is

```math
W_{AB}=\sum_{\mu\in A,\nu\in B}L_{\mu\nu}^2=\|L_{AB}\|_F^2 .
```

It is nonnegative. An index in a natural atomic orbital basis changes the partition. In contrast, for Mayer a change of functions confined to each atom gives $T'=B^{-1}TB$ with block-diagonal $B$. Neighboring inverse factors cancel inside the trace. Symmetric orthogonalization generally mixes atoms and need not have this invariance for nonorthogonal changes.

In a real unrestricted determinant define $`T_\sigma`$ from each spin density using the appropriate metric. With total $`T=T_\alpha+T_\beta`$ and difference $`M=T_\alpha-T_\beta`$,

```math
T_{\mu\nu}T_{\nu\mu}+M_{\mu\nu}M_{\nu\mu}
=2\sum_{\sigma=\alpha,\beta}(T_\sigma)_{\mu\nu}(T_\sigma)_{\nu\mu}.
```

The mixed-spin terms cancel. For RHF take $`D^\alpha=D^\beta=D/2`$. Using the total density twice would multiply the result by four. The code uses `Mulliken` to select the mixed metric and `Löwdin` to select the symmetric one.

```python
def pair_indices(Da,Db,S,labels,method):
    """Spin-resolved Mayer (Mulliken) or Wiberg (Löwdin), real AO basis."""
    G = group_map(labels)
    T = [population_matrix(D,S,method) for D in (Da,Db)]
    full = 2*G.T@sum(t*t.T for t in T)@G
    return full-np.diag(np.diag(full))

def literal_pairs(P,Q,labels):
    # Loop over one triangle, adding each contribution to both atom orders.
    B = np.zeros((max(labels)+1,)*2)
    for i in range(len(labels)):
        for j in range(i):
            a,b = labels[i],labels[j]
            if a!=b:
                v = 2*(P[i,j]*P[j,i]+Q[i,j]*Q[j,i])
                B[a,b] += v
                B[b,a] += v
    return B

metrics = ["Mulliken","Löwdin"]
for method in metrics:
    B = pair_indices(D/2,D/2,S,ids,method)
    P = population_matrix(D/2,S,method)
    check(B,literal_pairs(P,P,ids))
    check(B,B.T)
    print(method,"C–C and C–H",B[0,1],B[0,2])
    if method=="Löwdin":
        check(B[0,1],np.sum((2*P[np.ix_(ids==0,ids==1)])**2))
```

```text
Mulliken C–C and C–H 2.0583706941616597 0.9749481745551707
Löwdin C–C and C–H 2.1105340518689317 0.9691683472363384
```

## 3 · Test labels and a genuinely open shell

Reverse the input atom list and redo the SCF. Undo that permutation on both axes of the output. As a separate spin test, put one electron in H₂⁺ at 1.06 Å. In a symmetric orthogonal two-site minimal basis the occupied vector has entries $`1/\sqrt2`$. One spin contributes $2(1/2)^2=1/2$. A spin-summed square alone would give $1/4$.

```python
def matrices(f):
    P = f.make_rdm1()/2
    return np.array([pair_indices(P,P,f.get_ovlp(),owners(f.mol),m) for m in metrics])
rev = closed(geometry("Ethylene")[::-1],"cc-pvdz")
check(matrices(f),matrices(rev)[:,::-1,::-1],2e-6)
ion = gto.M(atom="H 0 0 0; H 0 0 1.06",charge=1,spin=1,basis="sto-3g",verbose=0)
e,c = eigh(scf.hf.get_hcore(ion),ion.intor("int1e_ovlp"))
P = np.outer(c[:,0],c[:,0])
B = pair_indices(P,np.zeros_like(P),ion.intor("int1e_ovlp"),owners(ion),"Löwdin")
print("One-electron test",B[0,1])
check(B[0,1],.5)
```

```text
One-electron test 0.49999999999999983
```

## 4 · Follow a constrained stretch

Translate the two groups along z without relaxing any other coordinate. This is a vertical electronic comparison at each prescribed geometry. A restricted singlet forces paired occupancy and can retain a large index even as orbital overlap falls. In minimal-basis symmetric RHF H₂ the symmetric orthogonal bonding orbital stays equally distributed at all finite separations, so its Wiberg index stays one. An index alone is a poor dissociation criterion.

```python
steps = [0.,.1,.2,.3,.4]
bases = ["6-31g","cc-pvdz"]
systems = ["N₂","Ethane","Ethylene"]
scan = {}
for name in systems:
    for basis in bases:
        data = np.array([matrices(closed(geometry(name,dr),basis)) for dr in steps])
        scan[name,basis] = data
        print(name,basis,"Mayer and Wiberg, first and last")
        print(data[[0,-1],:,0,1])
```

```text
N₂ 6-31g Mayer and Wiberg, first and last
[[2.6340021 3.5248001]
 [2.8712415 3.213363 ]]
```

```text
N₂ cc-pvdz Mayer and Wiberg, first and last
[[2.9279685 3.5167398]
 [2.9487796 3.2155704]]
```

```text
Ethane 6-31g Mayer and Wiberg, first and last
[[0.9209899 1.1049486]
 [0.9732332 1.0201434]]
```

```text
Ethane cc-pvdz Mayer and Wiberg, first and last
[[1.0698931 1.0969083]
 [1.0101783 0.9567302]]
Ethylene 6-31g Mayer and Wiberg, first and last
[[1.9485176 2.1282127]
 [1.9659034 2.0298169]]
```

```text
Ethylene cc-pvdz Mayer and Wiberg, first and last
[[2.0583707 2.1105341]
 [1.9742677 1.9362746]]
```

## 5 · Repeat the electronic calculation in Psi4

The six pairs below were obtained in Psi4 1.11 with the same coordinates, restricted singlets, spherical functions and conventional four-index SCF. Avoid a default density-fitting approximation when checking the last digits. In particular, replacing the five spherical d functions of cc-pVDZ with six Cartesian ones changes the variational space. The embedded values test the central pair at zero stretch. The optional function returns both full matrices so that hydrogen blocks can be checked as well.

Run the function in a separate Psi4 environment by copying `geometry`, `length` and the NumPy import. There is no Psi4 dependency in the default Colab run.

```python
def psi4_indices(atoms,basis):
    import psi4
    psi4.set_num_threads(1)
    lines = ["0 1","units angstrom","symmetry c1","no_com","no_reorient"]
    lines += [f"{s} {x:.12f} {y:.12f} {z:.12f}" for s,(x,y,z) in atoms]
    m = psi4.geometry("\n".join(lines))
    psi4.set_options({"reference":"rhf","basis":basis,"scf_type":"pk","puream":True,
                      "e_convergence":1e-12,"d_convergence":1e-10})
    energy,wfn = psi4.energy("scf",molecule=m,return_wfn=True)
    psi4.oeprop(wfn,"MAYER_INDICES","WIBERG_LOWDIN_INDICES")
    return np.array([wfn.variable(key).np.copy() for key in
                     ("MAYER INDICES","WIBERG LOWDIN INDICES")])


independent = {"N₂":[[2.63400211,3.52480013],[2.92796846,3.51673984]],
               "Ethane":[[.92098992,1.10494863],[1.06989309,1.09690831]],
               "Ethylene":[[1.94851759,2.12821269],[2.05837069,2.11053405]]}
for name in systems:
    for basis,ref in zip(bases,independent[name]):
        pair = scan[name,basis][0,:,0,1]
        check(pair,ref,2e-6)
        print(name,basis,"max central-pair error",np.max(abs(pair-ref)))
        # Optional full matrix check with Psi4 installed
        # check(psi4_indices(geometry(name),basis),scan[name,basis][0],2e-6)
```

```text
N₂ 6-31g max central-pair error 4.185772617404382e-09
N₂ cc-pvdz max central-pair error 5.009539894018644e-09
Ethane 6-31g max central-pair error 4.373530648749124e-09
Ethane cc-pvdz max central-pair error 3.3118803255405282e-09
Ethylene 6-31g max central-pair error 3.5273379772604585e-09
Ethylene cc-pvdz max central-pair error 4.161659905577153e-09
```

## 6 · Distinguish the central pair from the rest of the matrix

The left panel compares the same two nuclei throughout. The right panel includes weak non-neighbor terms. Inspect the values before declaring a cutoff for a molecular graph.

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

def index_view(system="Ethane",basis="6-31g",step=0):
    data = scan[system,basis]
    x = length[system]+np.array(steps)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.8),layout="constrained")
    for y,c,label in zip(data[:,:,0,1].T,[teal,ink],["Mayer","Wiberg"]):
        a.plot(x,y,"o-",label=label,color=c)
    a.axvline(x[step],ls=":",color=coral)
    a.set(title=f"{system}   ·   {basis}",xlabel="Heavy-atom distance / Å",ylabel="Pair index")
    a.legend(frameon=False)
    labels = [s+str(i) for i,(s,p) in enumerate(geometry(system))]
    M = data[step,0]
    im = b.imshow(M,cmap="RdBu_r",vmin=-M.max(),vmax=M.max())
    b.set(title=f"Mayer   ·   {x[step]:.3f} Å",xticks=range(len(M)),yticks=range(len(M)))
    b.set_xticklabels(labels,rotation=50)
    b.set_yticklabels(labels)
    fig.colorbar(im,ax=b,shrink=.82)
    show(fig)
index_view()
```

![Mayer and Wiberg indices during stretching and an atom pair matrix](figures/40-bond-indices-1.png)

Check how much a basis change shifts each curve. Try to find a stretch where the methods disagree on the direction of change.

```python
_ = widgets.interact(index_view,system=systems,basis=bases,step=(0,4))
```

**Exercise.** In ethylene scale one carbon AO by two. Apply $S'=B^TSB$ and $D'=B^{-1}DB^{-T}$. Quantify which pair values survive. Now mix a carbon and a hydrogen row and explain the loss of the atom-local argument.

**Sources.** [Mayer, 1983](https://doi.org/10.1016/0009-2614%2883%2980005-0) and [Wiberg, 1968](https://doi.org/10.1016/0040-4020%2868%2988057-3). The explicit triangular loop follows [Psi4's population analysis code](https://github.com/psi4/psi4/blob/45f4a4c9b057223a8fdf38fa19b18ae0a74b4fe7/psi4/src/psi4/libmints/oeprop.cc#L2307-L2506). The independent runs above also check the numerical values for both conventions.

[39 · ESP fits and restrained charges](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [41 · Electron localization function](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/41-electron-localization.md)
