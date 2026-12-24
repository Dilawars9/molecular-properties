# 39 · ESP fits and restrained charges

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/39-restrained-esp-charges.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/39-restrained-esp-charges.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [09 · Electrostatic potential and electric field](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/09-potential-and-field.md) · [37 · Mulliken and Löwdin populations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

An electrostatic potential is a function in space. An atom-centered charge model replaces it with a handful of numbers. Fit methanol and benzene, test each fit on a second surface and see how symmetry and restraints alter the result. All calculations use RHF/6-31G* on fixed structures.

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



def methyl(center,out,phase=0.):
    # out points from the attached heavy atom toward the methyl carbon
    ez = np.array(out,dtype=float)/np.linalg.norm(out)
    ex = np.cross(ez,[0.,1.,0.])
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez,ex)
    group = [("C",center)]
    for t in phase+np.arange(3)*2*np.pi/3:
        radial = ex*np.cos(t)+ey*np.sin(t)
        group.append(("H",center+1.09*(ez+np.sqrt(8)*radial)/3))
    return group



def benzene():
    ring = [(np.cos(t),np.sin(t),0.) for t in np.arange(6)*np.pi/3]
    return [(symbol,r*np.array(v)) for symbol,r in [("C",1.397),("H",2.483)] for v in ring]



from scipy.spatial.distance import cdist
BOHR = lib.param.BOHR
z = np.array([0.,0.,1.])
methanol = methyl(-1.43*z,-z)+[("O",np.zeros(3)),("H",(.907,0.,.315))]
models = {"Methanol":closed(methanol,"6-31g*"),"Benzene":closed(benzene(),"6-31g*")}
print("Methanol labels",[(i,s) for i,(s,_) in enumerate(methanol)])
```

```text
Methanol labels [(0, 'C'), (1, 'H'), (2, 'H'), (3, 'H'), (4, 'O'), (5, 'H')]
```

## 1 · Choose what is being fitted

At a probe $`\mathbf x_g`$ outside the nuclei the energy per unit positive test charge in atomic units is

```math
V_g=\sum_A\frac{Z_A}{|\mathbf x_g-\mathbf R_A|}
-\sum_{\mu\nu}D_{\mu\nu}\left\langle\chi_\nu\left|\frac1{|\mathbf r-\mathbf x_g|}\right|\chi_\mu\right\rangle .
```

The point-charge model is $`(Aq)_g`$ with $`A_{gA}=1/|\mathbf x_g-\mathbf R_A|`$. Use bohr for both sets of coordinates. The second term is the potential of all electrons at the probe. Sampling the local density there would miss almost all of the source.

Choose radii H 1.20, C 1.70 and O 1.52 Å as model inputs. On each inflated sphere put height $`z_j=1-2(j+1/2)/N`$ and azimuth $`(j+1/2)\pi(3-\sqrt5)`$. Uniform spacing in height samples equal-area strips. Reject points inside another inflated sphere. Each retained point has equal objective weight. Equal initial counts on unequal spheres do **not** give uniform weight per physical area.

```python
def surface_points(R,radii,scale,count,phase=0.):
    """Exposed Fibonacci sphere samples. All lengths use the same units."""
    from scipy.spatial.distance import cdist
    r = scale*np.asarray(radii)
    j = np.arange(count)+.5
    z = 1-2*j/count
    t = np.pi*(3-np.sqrt(5))*j+phase
    xy = np.sqrt(1-z*z)
    unit = np.column_stack((xy*np.cos(t),xy*np.sin(t),z))
    p = (R[:,None,:]+r[:,None,None]*unit).reshape(-1,3)
    return p[np.all(cdist(p,R)>=r-1e-10,axis=1)]

def sample(f,scale,count,phase):
    m,R,D = f.mol,f.mol.atom_coords(),f.make_rdm1()
    radii = np.array([{1:1.20,6:1.70,8:1.52}[q] for q in m.atom_charges()])/BOHR
    xyz = surface_points(R,radii,scale,count,phase)
    A = 1/cdist(xyz,R)
    values = []
    for start in range(0,len(xyz),64):
        ints = m.intor("int1e_grids",grids=xyz[start:start+64])
        values.extend(np.einsum("gij,ji->g",ints,D))
    V = A@m.atom_charges()-values
    with m.with_rinv_origin(xyz[0]):
        check(V[0],A[0]@m.atom_charges()-np.trace(D@m.intor("int1e_rinv")))
    return xyz,A,V

scales = [1.4,1.6,1.8,2.]
train = {(name,s):sample(f,s,128,0.) for name,f in models.items() for s in scales}
test = {name:sample(f,2.2,191,.71) for name,f in models.items()}
for name in models:
    print(name,"training counts",[len(train[name,s][0]) for s in scales],
          "independent test count",len(test[name][0]))
```

```text
Methanol training counts [256, 224, 200, 175] independent test count 238
Benzene training counts [383, 325, 278, 241] independent test count 311
```

## 2 · Eliminate equality constraints exactly

The first row of $C$ is all ones. Its target is the molecular charge. Each remaining row $`e_i^T-e_j^T`$ has target zero. Benzene has two symmetry classes. Tying the three methyl protons is a transferable model choice inspired by methyl rotation. They need not see identical environments in a single frozen methanol conformation.

Find any particular solution $p=C^+d$ and an orthonormal basis $U$ for the null space of $C$. Every feasible charge vector has the form $q=p+Uz$. With $`X=A/\sqrt M`$ and $`y=V/\sqrt M`$, minimize $`\|XUz-(y-Xp)\|^2`$. Small singular values of $XU$ reveal combinations of charges that can change substantially without much effect on the outside potential. Squaring this matrix into normal equations squares its condition number.

```python
def constraints(name,tie):
    m = models[name].mol
    groups = [[1,2,3]] if name=="Methanol" else [range(6),range(6,12)]
    rows = [np.ones(m.natm)]
    E = np.eye(m.natm)
    if tie:
        for group in groups:
            rows.extend(E[i]-E[group[0]] for i in group[1:])
    return np.array(rows),np.r_[m.charge,np.zeros(len(rows)-1)]

for name in models:
    C,d = constraints(name,True)
    print(name,"constraints, sites",C.shape,"free",C.shape[1]-np.linalg.matrix_rank(C))
```

```text
Methanol constraints, sites (3, 6) free 3
Benzene constraints, sites (11, 12) free 1
```

## 3 · Derive a restrained fit

Use a hyperbolic cost on heavy sites $`h_i=1`$ only. In our numerical convention $a$ multiplies a penalty added to **half the mean** squared potential error, with charges in e and $b=0.1$ e.

```math
J(q)=\tfrac12\|Xq-y\|^2+a\sum_i h_i(\sqrt{q_i^2+b^2}-b).
```

Near zero the penalty is quadratic, $`a h_i q_i^2/(2b)`$. Far away its slope approaches $`\pm a h_i`$. Differentiation gives the projected stationarity equation

```math
U^T[X^T(Xq-y)+W(q)q]=0,\qquad
W_{ii}(q)=\frac{a h_i}{\sqrt{q_i^2+b^2}} .
```

Freeze $W$ at the previous iterate. Stack $`\sqrt W`$ below $X$ and zeros below $y$. Substitute $q=p+Uz$ in **both** blocks. Concavity of $`\sqrt{t+b^2}`$ in $`t=q_i^2`$ makes its tangent a quadratic upper bound in $`q_i`$. Minimizing that bound should decrease the true objective. Check the projected gradient with newly computed weights.

This single-stage experiment uses a RESP-style penalty. Published RESP parameters depend on the objective normalization, sampling rules and fitting stages. Directly transferring a coefficient from a sum-of-squares protocol would change its effective strength here.

```python
def restrained_fit(A,V,C,target,heavy,a=0.,b=.1,tol=1e-10):
    """Equality-constrained fit with heavy-site hyperbolic restraints."""
    from scipy.linalg import null_space
    if a<0 or b<=0:
        raise ValueError("Nonnegative strength and positive smoothing required")
    p = np.linalg.lstsq(C,target,rcond=None)[0]
    if not np.allclose(C@p,target,rtol=0,atol=1e-10):
        raise ValueError("Inconsistent constraints")
    U = null_space(C)
    X = A/np.sqrt(len(V))
    y = V/np.sqrt(len(V))
    s = np.linalg.svd(X@U,compute_uv=False)
    q = p.copy()
    history = []
    for _ in range(500):
        w = a*np.asarray(heavy)/np.hypot(q,b)
        M = np.vstack([X,np.diag(np.sqrt(w))])
        rhs = np.r_[y,np.zeros(len(p))]-M@p
        z,_,rank,_ = np.linalg.lstsq(M@U,rhs,rcond=None)
        if rank<len(z):
            raise ValueError("Unresolved charge directions")
        q = p+U@z
        r = X@q-y
        history.append(.5*(r@r)+a*(heavy@(np.hypot(q,b)-b)))
        g = X.T@r+a*heavy*q/np.hypot(q,b)
        if np.linalg.norm(U.T@g)<tol:
            return q,s,np.array(history)
    raise RuntimeError("Constrained gradient still large")

strengths = [0.,1e-6,1e-5,1e-4,1e-3]
def fit(name,scale,strength,tie):
    _,A,V = train[name,scale]
    C,d = constraints(name,tie)
    h = (models[name].mol.atom_charges()>1).astype(float)
    q,s,hist = restrained_fit(A,V,C,d,h,strength)
    check(C@q,d)
    assert np.max(np.diff(hist),initial=0.)<1e-12
    _,B,T = test[name]
    def rms(e):
        return 1000*np.sqrt(np.mean(e*e))
    return q,s,rms(A@q-V),rms(B@q-T),len(hist)

for name in models:
    for tie in [False,True]:
        for a in [0.,1e-5,1e-3]:
            q,s,tr,te,it = fit(name,1.6,a,tie)
            print(name,tie,a,"condition, train / test RMS (milliau), steps",
                  np.round([s[0]/s[-1],tr,te],5),it)
            print(q.round(5))
```

```text
Methanol False 0.0 condition, train / test RMS (milliau), steps [28.09776  2.10461  0.87932] 1
[ 0.12811  0.01611  0.04879  0.04861 -0.66821  0.42659]
Methanol False 1e-05 condition, train / test RMS (milliau), steps [28.09776  2.19458  0.92464] 6
[-0.00793  0.05608  0.0793   0.07901 -0.61813  0.41167]
Methanol False 0.001 condition, train / test RMS (milliau), steps [28.09776 13.58185  7.05284] 6
[-0.00636  0.17157 -0.06427 -0.06575 -0.03098 -0.00421]
Methanol True 0.0 condition, train / test RMS (milliau), steps [27.35303  2.32842  1.01589] 1
[ 0.11584  0.03956  0.03956  0.03956 -0.6379   0.40338]
Methanol True 1e-05 condition, train / test RMS (milliau), steps [27.35303  2.38812  1.03373] 5
[-0.00872  0.07062  0.07062  0.07062 -0.59838  0.39525]
Methanol True 0.001 condition, train / test RMS (milliau), steps [27.35303 15.86983  9.1205 ] 9
[-0.00936  0.00291  0.00291  0.00291 -0.04873  0.04935]
Benzene False 0.0 condition, train / test RMS (milliau), steps [139.59108   0.77051   0.23025] 1
[-0.14131 -0.14219 -0.14481 -0.14088 -0.13672 -0.13662  0.14042  0.1418
  0.1425   0.14078  0.1384   0.13862]
Benzene False 1e-05 condition, train / test RMS (milliau), steps [139.59108   1.06481   0.42931] 11
[-0.12954 -0.13117 -0.13126 -0.13014 -0.12604 -0.12606  0.12883  0.13032
  0.13031  0.12959  0.12736  0.1278 ]
Benzene False 0.001 condition, train / test RMS (milliau), steps [139.59108   8.50671   4.30111] 3
[-0.00917 -0.00918 -0.00917 -0.00918 -0.0091  -0.0091   0.00685  0.00986
  0.00902  0.01046  0.00746  0.01125]
Benzene True 0.0 condition, train / test RMS (milliau), steps [1.      0.77224 0.22872] 1
[-0.14043 -0.14043 -0.14043 -0.14043 -0.14043 -0.14043  0.14043  0.14043
  0.14043  0.14043  0.14043  0.14043]
Benzene True 1e-05 condition, train / test RMS (milliau), steps [1.      1.066   0.42839] 5
[-0.12904 -0.12904 -0.12904 -0.12904 -0.12904 -0.12904  0.12904  0.12904
  0.12904  0.12904  0.12904  0.12904]
Benzene True 0.001 condition, train / test RMS (milliau), steps [1.      8.5076  4.30073] 3
[-0.00915 -0.00915 -0.00915 -0.00915 -0.00915 -0.00915  0.00915  0.00915
  0.00915  0.00915  0.00915  0.00915]
```

## 4 · Validate the plain solution independently

Solve the Lagrange multiplier equations for unrestrained methanol. This small comparison deliberately forms a Gram matrix. Use the null-space calculation for the scan. Then perturb the observations along the least visible left singular vector by a known RMS error $`\epsilon`$. The norm of the charge change should be $`\epsilon/s_{\min}`$.

```python
from scipy.linalg import null_space
_,A,V = train["Methanol",1.6]
C,d = constraints("Methanol",False)
q,s,*_ = fit("Methanol",1.6,0.,False)
K = np.block([[A.T@A,C.T],[C,np.zeros((len(d),len(d)))]])
check(np.linalg.solve(K,np.r_[A.T@V,d])[:len(q)],q)
left,sv,right = np.linalg.svd(A@null_space(C)/np.sqrt(len(V)),full_matrices=False)
eps = 1e-5
noise = np.sqrt(len(V))*eps*left[:,-1]
perturbed = restrained_fit(A,V+noise,C,d,np.ones(len(q)))[0]
check(np.linalg.norm(perturbed-q),eps/sv[-1])
print("RMS perturbation and norm of charge shift",eps,eps/sv[-1])
```

```text
RMS perturbation and norm of charge shift 1e-05 0.0035260292273553697
```

## 5 · Inspect the residual in space

Colors on the outer shell report model minus quantum potential. Compare restraint strengths using the printed RMS and the color scale. Plotting x and y projects near and far points together. Both surfaces use the same electronic state, so this is spatial validation only.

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

def fit_view(system="Methanol",scale=1.6,strength=1e-5,tie=True):
    q,s,tr,te,it = fit(system,scale,strength,tie)
    P,B,T = test[system]
    err = 1000*(B@q-T)
    labels = [models[system].mol.atom_symbol(i)+str(i) for i in range(len(q))]
    fig,(a,b) = plt.subplots(1,2,figsize=(10.3,3.7),layout="constrained")
    a.bar(labels,q,color=np.where(q>0,coral,teal))
    a.axhline(0,color=ink,lw=.7)
    a.tick_params(axis="x",rotation=50)
    a.set(title=f"{system}   ·   condition {s[0]/s[-1]:.1f}",ylabel="Charge / e")
    lim = max(abs(err))
    pts = b.scatter(P[:,0]*BOHR,P[:,1]*BOHR,c=err,cmap="RdBu_r",s=14,vmin=-lim,vmax=lim)
    b.set(xlabel="x / Å",ylabel="y / Å",aspect="equal",title=f"Test RMS   ·   {te:.3f} milliau")
    fig.colorbar(pts,ax=b,label="Potential error / milliau")
    show(fig)
fit_view()
```

![Fitted site charges and out-of-sample electrostatic potential errors](figures/39-restrained-esp-charges-1.png)

Set the restraint to zero and move the fitting surface away from the molecule. Inspect the conditioning before and after adding equivalences.

```python
_ = widgets.interact(fit_view,system=list(models),scale=scales,strength=strengths,tie=True)
```

**Exercise.** Design a transfer test by rotating the hydroxyl group around the C–O axis and recomputing the potential. Keep the training charges frozen. Compare the error of a fit to a single conformer with one obtained by vertically stacking two training systems with shared charge variables.

**References and source.** [Bayly et al., the RESP model](https://doi.org/10.1021/j100142a004), [the open-source RESP implementation](https://github.com/cdsgroup/resp), [PySCF one-electron integrals](https://pyscf.org/_modules/pyscf/gto/mole.html) and [Psi4 electrostatic potential output](https://psicode.org/psi4manual/master/oeprop.html).

[38 · Stockholder atoms and Hirshfeld-I](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [40 · Mayer and Wiberg bond indices](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/40-bond-indices.md)
