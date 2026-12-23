# 28 · From shielding to chemical shift

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/28-chemical-shifts.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/28-chemical-shifts.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/28-chemical-shifts.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [27 · Absolute nuclear shielding](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/27-nuclear-shielding.md)

**Can a computed shielding assign an ethanol peak?** Run a small prediction study with an explicit reference and a molecule held out of calibration. Predict both carbon sites before examining their errors. Then explore how conformer populations and the choice of reference change the answer.

## 1 · Match a reference to the measured nucleus

In a rapidly tumbling liquid write $`\sigma=\mathrm{Tr}(\boldsymbol\sigma)/3`$. For the same isotope and static field, the first-order Larmor frequency is $`|\gamma|B_0(1-\sigma)/(2\pi)`$ with dimensionless $`\sigma`$. Form the frequency ratio and then express both input shieldings in ppm.

```math
\delta_X=10^6\frac{\nu_X-\nu_\mathrm{ref}}{\nu_\mathrm{ref}}
=\frac{\sigma_\mathrm{ref}^{\rm ppm}-\sigma_X^{\rm ppm}}{1-10^{-6}\sigma_\mathrm{ref}^{\rm ppm}}.
```

The widely used difference approximation drops the denominator correction. A larger shielding gives a smaller shift. Use separate proton and carbon values even though both reference spectra use tetramethylsilane (TMS). A methyl proton and methyl carbon experience different electronic shielding.

## 2 · Define the geometry and data contract

Use idealized fixed geometries in ångström, gas-phase RHF/STO-3G and GIAO response throughout. The minimal basis makes a complete TMS calculation practical here. It is a deliberately demanding test of transferability to experimental shifts. The methyl builder chooses a transverse frame and three radial directions separated by 120 degrees. Each C–H bond has projection $1/3$ on the outward axis. On ethanol the C–C–O–H torsion is the rotation around the positive z axis from the plane containing the methyl carbon.

Calculations are self-contained. Chapter 25 derives `magnetic_response` and Chapter 27 derives `shielding_terms`. We keep the full routines visible so you can follow the chain all the way back to AO derivatives.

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

def magnetic_drive(mf,origin=None):
    """Imaginary parts of the partial Fock and overlap derivatives. RHF, all-electron."""
    m,P = mf.mol,mf.make_rdm1()
    if m.has_ecp():
        raise ValueError("Use all-electron integrals")
    if origin is not None:
        with m.with_common_origin(np.asarray(origin,dtype=float)):
            h = -.5*m.intor("int1e_cg_irxp",comp=3)
        return h,np.zeros_like(h)
    S = -m.intor("int1e_igovlp",comp=3)
    h = -.5*m.intor("int1e_giao_irjxp",comp=3)
    h -= m.intor("int1e_igkin",comp=3)+m.intor("int1e_ignuc",comp=3)
    G = m.intor("int2e_ig1",comp=3,aosym="s1")
    J = np.einsum("xpqrs,rs->xpq",G,P)
    K = np.einsum("xpqrs,qr->xps",G,P)
    return h-J+.5*(K-K.swapaxes(-2,-1)),S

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

def magnetic_response(mf,origin=None):
    """Return imaginary MO response and occupied multipliers plus projected sources."""
    O,V,gaps = orbital_space(mf)
    C,eps = mf.mo_coeff,mf.mo_energy[mf.mo_occ>0]
    n = O.shape[1]
    f,s = (C.T@a@O for a in magnetic_drive(mf,origin))
    b = f-s*eps
    U = np.zeros_like(b)
    U[:,:n] = -.5*s[:,:n]
    def induced(U):
        one = 2*C@U@O.T
        density = one-one.swapaxes(1,2)
        return -.5*C.T@mf.get_k(dm=density,hermi=2)@O
    rhs = -(b+induced(U))[:,n:]
    L = exchange_block(mf,-1)
    U[:,n:] = np.linalg.solve(L,rhs.reshape(3,-1).T).T.reshape(rhs.shape)
    residual = b+induced(U)+(mf.mo_energy[:,None]-eps)*U
    if np.max(abs(residual[:,n:]))>1e-7:
        raise ArithmeticError("Check magnetic response residual")
    return U,residual[:,:n],b,s

def shielding_terms(mf,sites,origin=None):
    """Return explicit and orbital shielding in ppm, external field index first."""
    from pyscf.data import nist
    m,P = mf.mol,mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    U = magnetic_response(mf,origin)[0]
    right = mf.mo_coeff@U@O.T
    out = []
    for site in sites:
        with m.with_rinv_origin(m.atom_coord(site)):
            def contraction(name):
                A = m.intor("int1e_"+name,comp=9)
                return np.einsum("xpq,pq->x",A,P).reshape(3,3)
            if origin is None:
                T = contraction("giao_a11part")
                fixed = T-np.trace(T)*np.eye(3)+contraction("a01gp")
            else:
                with m.with_common_origin(np.asarray(origin,dtype=float)):
                    T = contraction("cg_a11part")
                fixed = T-np.trace(T)*np.eye(3)
            L = m.intor("int1e_prinvxp",comp=3)
            relax = 4*np.einsum("xqp,ypq->xy",right,L)
            out.append([fixed,relax])
    return np.asarray(out).swapaxes(0,1)*(nist.ALPHA**2*1e6)

def chemical_shift(sigma,reference):
    """Shieldings enter in ppm. Return the exact frequency-ratio shift in ppm."""
    return (np.asarray(reference)-np.asarray(sigma))/(1.-np.asarray(reference)*1e-6)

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

def standards():
    zero = np.zeros(3)
    z = np.array([0.,0.,1.])
    tms = [("Si",zero)]
    for out in np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3):
        tms += methyl(1.87*out,out)
    acetone = [("C",zero),("O",1.21*z)]
    for sign in (-1,1):
        axis = np.array([sign*np.sqrt(.75),0.,-.5])
        acetone += methyl(1.51*axis,axis)
    methanol = methyl(-1.43*z,-z)+[("O",zero),("H",np.array([.907,0.,.315]))]
    nitrile = [("C",zero),("N",1.16*z)]+methyl(-1.46*z,-z)
    return {"TMS":tms,"Methanol":methanol,"Acetone":acetone,"Acetonitrile":nitrile}

def ethanol(torsion):
    z = np.array([0.,0.,1.])
    axis = np.array([np.sqrt(8),0.,-1])/3
    atoms = methyl(1.51*axis,axis,np.pi)+[("C",np.zeros(3)),("O",1.43*z)]
    for sign in (-1.,1.):
        atoms.append(("H",1.09*np.array([-np.sqrt(2),sign*np.sqrt(6),-1])/3))
    t,b = np.deg2rad([torsion,108.])
    oh = np.array([np.sin(b)*np.cos(t),np.sin(b)*np.sin(t),-np.cos(b)])
    return atoms+[("H",1.43*z+.96*oh)]


def site_values(atoms):
    f = closed(atoms,"sto-3g")
    tensors = sum(shielding_terms(f,range(len(atoms))))
    return np.trace(tensors,axis1=1,axis2=2)/3
structures = standards()
sigma = {name:site_values(atoms) for name,atoms in structures.items()}
ref = {}
for symbol in ("C","H"):
    sites = [i for i,(s,r) in enumerate(structures["TMS"]) if s==symbol]
    ref[symbol] = sigma["TMS"][sites].mean()
    print("TMS",symbol,"mean ppm",ref[symbol],"site range",np.ptp(sigma["TMS"][sites]))
    check(chemical_shift(ref[symbol],ref[symbol]),0.)
print("methanol proton prediction",chemical_shift(sigma["Methanol"][1:4].mean(),ref["H"]))
```

```text
TMS C mean ppm 244.65335034488456 site range 6.821210263296962e-12
TMS H mean ppm 33.39178111209278 site range 0.0875182273950017
methanol proton prediction 1.8398019659920488
```

TMS proton positions within a rigid methyl group can have distinct computed shieldings. The reference averages the sites, modeling rapid rotation. Use the same equivalence decision for acetone's methyl carbons, represented as one experimental line.

## 3 · Fit without letting the target into the training set

Use [Gottlieb, Kotlyar and Nudelman, Table 2](https://doi.org/10.1021/jo971176v), CDCl₃, room temperature $`24\pm1`$ °C, on the TMS scale. The response variable is a **carbon-13** chemical shift in ppm. Use the methanol carbon, the acetonitrile nitrile carbon and both acetone environments. Keep both ethanol carbons out. This is a four-site calibration from three molecules, enough to expose a failure and too small for a general accuracy claim.

Minimize $`\sum_i(y_i-a-bx_i)^2`$, where $`x_i`$ is a TMS-referenced prediction. Differentiating with respect to $a$ and $b$ makes the residual orthogonal to the constant and prediction columns. Substitution gives

```math
b=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sum_i(x_i-\bar x)^2},\qquad a=\bar y-b\bar x.
```

Solve by least squares and verify the residual conditions. With an intercept, translating all calculated shifts by the same amount can be absorbed in the fit. An improved calibrated error alone cannot prove that TMS was computed accurately.

```python
def fit_shifts(x,y):
    """Fit experimental = intercept + slope * calculated by unweighted least squares."""
    x,y = np.asarray(x),np.asarray(y)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<3:
        raise ValueError("Use at least three matched training sites")
    A = np.stack((np.ones_like(x),x),axis=1)
    coef,_,rank,_ = np.linalg.lstsq(A,y,rcond=None)
    if rank!=2:
        raise ValueError("Need distinct calculated shifts")
    return coef

train = [("Methanol",[0],50.41),("Acetonitrile",[0],116.43),
         ("Acetone",[0],207.07),("Acetone",[2,6],30.92)]
assert all(name!="Ethanol" for name,sites,obs in train)
x = np.array([chemical_shift(sigma[name][sites].mean(),ref["C"]) for name,sites,obs in train])
y = np.array([obs for name,sites,obs in train])
a,b = fit_shifts(x,y)
resid = y-(a+b*x)
check(resid.sum(),0.)
check(x@resid,0.,1e-7)
check(b,((x-x.mean())@(y-y.mean()))/np.sum((x-x.mean())**2))
print("intercept and slope",a,b)
for row,raw,err in zip(train,x,resid):
    print(row[0],row[1],"raw, observed, observed minus fit",raw,row[2],err)
```

```text
intercept and slope -10.84434881390795 1.3590333971355006
Methanol [0] raw, observed, observed minus fit 45.00997065618149 50.41 0.08429548806842035
Acetonitrile [0] raw, observed, observed minus fit 106.13379945956582 116.43 -16.96502921652376
Acetone [0] raw, observed, observed minus fit 152.45097009379646 207.07 10.728389030733126
Acetone [2, 6] raw, observed, observed minus fit 26.20392125112372 30.92 6.1523446977221425
```

## 4 · Average ethanol conformers

In fast exchange, average the signed site frequency over the equilibrium distribution. For conformer family $k$ with multiplicity $`d_k`$ and **per conformer** free energy $`G_k`$,

```math
p_k=\frac{d_k e^{-(G_k-G_\min)/(RT)}}{\sum_j d_j e^{-(G_j-G_\min)/(RT)}},\qquad
\bar\sigma_s=\sum_k p_k\sigma_{ks}.
```

The trans family has one member. The gauche pair at ±60° is mirror related in an achiral environment. Check its calculated carbons explicitly before combining the pair. If a supplied free energy already included the degeneracy entropy, multiplying by two again would double count it. Slow exchange would give multiple peaks instead of this average.

Use a **scenario** with gauche 1.0 kJ/mol above trans for each member. This adjustable gap is neither a calculated solution free energy nor a fit to the held-out ethanol measurements. Treat it as independent of temperature for this sensitivity analysis. Subtract the minimum before exponentiation to avoid overflow.

```python
def conformer_populations(energies,multiplicity,T):
    """Per-family probabilities from relative free energies in kJ/mol."""
    from scipy.constants import R
    G,m = map(lambda v: np.asarray(v,dtype=float),(energies,multiplicity))
    if G.ndim!=1 or G.shape!=m.shape or T<=0 or np.any(m<=0) or not G.size:
        raise ValueError("Use one positive weight per energy and positive kelvin")
    logw = np.log(m)-1000*(G-G.min())/(R*T)
    w = np.exp(logw-logw.max())
    return w/w.sum()

angles = [180,60,-60]
confs = np.array([site_values(ethanol(t))[[0,4]] for t in angles])
check(confs[1],confs[2],2e-4)
families = np.stack([confs[0],confs[1:].mean(axis=0)])
print("shieldings, rows trans and gauche, columns CH₃ and CH₂\n",families)
def predict(T,gap):
    p = conformer_populations([0.,gap],[1,2],T)
    raw = chemical_shift(p@families,ref["C"])
    check(raw,p@chemical_shift(families,ref["C"]))
    return p,raw,a+b*raw
check(conformer_populations([0.,0.],[1,2],297.15),[1/3,2/3])
p,raw,fit = predict(297.15,1.)
print("family probabilities",p,"raw and calibrated predictions",raw,fit)
```

```text
shieldings, rows trans and gauche, columns CH₃ and CH₂
 [[226.8504205 194.5608083]
 [225.3282145 195.5433965]]
family probabilities [0.428397 0.571603] raw and calibrated predictions [18.6775968 49.5430126] [14.539129  56.4862599]
```

## 5 · Open the holdout

Use ethanol CH₃ at atom 0 and CH₂ bonded to oxygen at atom 4. The assignments follow connectivity, without sorting by the observed value. These two carbon sites do not require a pro-R/pro-S proton assignment. Both columns share the same experimental solvent and temperature as training. The model omits explicit hydrogen bonding, vibrational averaging and solvent polarization.

```python
observed = np.array([18.41,58.28])
for method,pred in [("TMS",raw),("Calibrated",fit)]:
    error = pred-observed
    print(method,"prediction minus experiment / ppm",error,"MAE",np.mean(abs(error)))
print("TMS denominator correction / ppm",raw-(ref["C"]-p@families))
```

```text
TMS prediction minus experiment / ppm [ 0.2675968 -8.7369874] MAE 4.502292112067568
Calibrated prediction minus experiment / ppm [-3.870871  -1.7937401] MAE 2.8323055301936204
TMS denominator correction / ppm [0.0045695 0.0121209]
```

## 6 · Separate population sensitivity from calibration

Move the gauche gap in kJ/mol and temperature in kelvin. The experimental points stay fixed at the original measurement conditions. The slider explores a model sensitivity. It does not provide variable-temperature measurements.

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

def shift_view(T=297,gap=1.,method="TMS"):
    p,raw,fit = predict(T,gap)
    pred = raw if method=="TMS" else fit
    fig,(left,right) = plt.subplots(1,2,figsize=(9.6,3.7),layout="constrained")
    grid = np.linspace(-5,6,151)
    left.plot(grid,[conformer_populations([0,g],[1,2],T)[1] for g in grid],color=teal)
    left.scatter(gap,p[1],color=coral,s=65,zorder=3)
    left.set(xlabel="Gauche − trans / kJ mol⁻¹",ylabel="Gauche pair fraction",
             ylim=(0,1),title=f"Ethanol   ·   {T} K")
    for i,(xp,yo) in enumerate(zip(pred,observed)):
        right.plot([xp,yo],[i,i],color="0.75",lw=3)
    right.scatter(pred,[0,1],color=coral,label=method,s=60)
    right.scatter(observed,[0,1],color=ink,marker="x",label="CDCl₃",s=60)
    right.set(yticks=[0,1],yticklabels=["CH₃","CH₂"],ylim=(-.6,1.45),
              xlim=(max(80,max(pred)+6),min(0,min(pred)-6)),xlabel="¹³C chemical shift / ppm",
              title=f"Held-out MAE   ·   {np.mean(abs(pred-observed)):.2f} ppm")
    right.legend(frameon=False,loc="lower center",ncol=2)
    show(fig)
shift_view()
```

![Ethanol carbon shifts from TMS referencing and a held-out calibration](figures/28-chemical-shifts-1.png)

If changing populations moves the lines only slightly compared with the prediction error, look at basis and electronic structure before fitting a new conformer gap.

```python
_ = widgets.interact(shift_view,T=(200,500,1),gap=(-5.,6.,.25),method=["TMS","Calibrated"])
```

**Exercise.** Refit after dropping the acetone carbonyl. Inspect the slope and holdout errors. One distant point can dominate a regression. For a larger study use molecule-level splits, fix atom matching before analysis and report performance by chemical environment.

**References.** [IUPAC chemical shift conventions](https://doi.org/10.1351/pac200173111795), [original experimental data](https://doi.org/10.1021/jo971176v), [compiled solvent assignments](https://www2.chem.wisc.edu/deptfiles/OrgLab/handouts/Midterm%20Summer%202014.pdf#page=24) and [the PySCF shielding source](https://github.com/pyscf/properties/blob/4eee5a430fb47eca5962f36fdcaf75c2b87e7ede/pyscf/prop/nmr/rhf.py).

[27 · Absolute nuclear shielding](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/27-nuclear-shielding.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [29 · Indirect nuclear spin couplings](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/29-spin-spin-couplings.md)
