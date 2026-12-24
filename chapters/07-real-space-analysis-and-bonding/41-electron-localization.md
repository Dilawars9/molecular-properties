# 41 · Electron localization function

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/41-electron-localization.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/41-electron-localization.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [38 · Stockholder atoms and Hirshfeld-I](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md)

Where in a C–C bond is an electron least likely to encounter a nearby electron of the same spin? Read the density and kinetic energy density separately, build the electron localization function (ELF), and rotate a plane through ethane, ethylene and acetylene. The value at the center of a triple bond might surprise you.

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


for k in ("Ethane","Ethylene","Acetylene"):
    print(k,"C–C distance / Å",length[k],"atoms",len(geometry(k)))
```

```text
Ethane C–C distance / Å 1.535 atoms 8
Ethylene C–C distance / Å 1.338 atoms 6
Acetylene C–C distance / Å 1.203 atoms 4
```

## 1 · From exclusion to a local curvature

Work with a single real closed-shell determinant at fixed nuclei. For spin $`\sigma`$ define $`\gamma_\sigma(\mathbf r,\mathbf r')=\sum_i\phi_i(\mathbf r)\phi_i(\mathbf r')`$, summing over occupied orbitals of that spin. The direct product of densities counts independent pairs. Antisymmetry subtracts the exchange term. Dividing the resulting ordered pair density by the probability density of the first electron gives

```math
P_\sigma(\mathbf r'|\mathbf r)=\rho_\sigma(\mathbf r')-
\frac{|\gamma_\sigma(\mathbf r,\mathbf r')|^2}{\rho_\sigma(\mathbf r)} .
```

At coincidence the terms cancel. To derive the leading term let $v$ be the vector of occupied orbital values at $`\mathbf r`$, $u$ the values at $`\mathbf r+\mathbf s`$. Then $`P_\sigma=u^T[I-vv^T/(v^Tv)]u`$. The projector annihilates $v$, so only the first derivatives on **both** sides contribute at second order. Insert $`u=v+\sum_a s_a\partial_a v+O(s^2)`$ and average over a sphere using $`\langle s_as_b\rangle=s^2\delta_{ab}/3`$. Since $`v^T\partial_a v=\partial_a\rho_\sigma/2`$,

```math
\langle P_\sigma\rangle=\frac{s^2}{3}\left[
\sum_{i\in\sigma}|\nabla\phi_i|^2-
\frac{|\nabla\rho_\sigma|^2}{4\rho_\sigma}\right]+O(s^4).
```

A small bracket means slow recovery of the conditional probability near the reference electron. This local measure does not count electron pairs in a bond.

## 2 · Match every factor of two to the code

For double occupancy $`\rho_\sigma=\rho/2`$. The bracket becomes $`\tau-\tau_W`$, in the following positive kinetic energy convention,

```math
\rho=2\sum_i\phi_i^2,\qquad \nabla\rho=4\sum_i\phi_i\nabla\phi_i,\qquad
\tau=\frac12\sum_i 2|\nabla\phi_i|^2,\qquad
\tau_W=\frac{|\nabla\rho|^2}{8\rho}.
```

Here $i$ indexes occupied **spatial** orbitals. PySCF supplies AO values and three first derivatives in rows 0 through 3. Multiply each row block by the same occupied MO coefficient matrix. The resulting `g` array has axes Cartesian component, grid point and occupied MO. For a direct check use the AO density matrix in PySCF's meta-GGA evaluator, requesting no Laplacian.

```python
def orbital_fields(ao,C):
    """Density, gradient and positive kinetic density for doubly occupied real MOs."""
    psi = ao[0]@C
    g = ao[1:4]@C
    rho = 2*np.einsum("gi,gi->g",psi,psi)
    grad = 4*np.einsum("xgi,gi->gx",g,psi)
    tau = np.einsum("xgi,xgi->g",g,g)
    return rho,grad,tau

from pyscf import dft
systems = {name:closed(geometry(name),"cc-pvdz") for name in ("Ethane","Ethylene","Acetylene")}
def evaluate(f,xyz):
    C = f.mo_coeff[:,f.mo_occ>0]
    assert np.all(f.mo_occ[f.mo_occ>0]==2)
    ao = dft.numint.eval_ao(f.mol,np.asarray(xyz),deriv=1)
    return orbital_fields(ao,C)

def plane(f,angle,offset=0.):
    # z runs along the bond. u is a transverse coordinate in a rotatable plane.
    z = np.linspace(-3.2,3.2,241)
    u = np.linspace(-2.2,2.2,171)
    Z,U = np.meshgrid(z,u)
    x = U*np.cos(angle)-offset*np.sin(angle)
    y = U*np.sin(angle)+offset*np.cos(angle)
    xyz = np.column_stack((x.ravel(),y.ravel(),Z.ravel()))/lib.param.BOHR
    blocks = [evaluate(f,xyz[start:start+4096]) for start in range(0,len(xyz),4096)]
    return z,u,tuple(np.concatenate(v) for v in zip(*blocks))


xyz = np.array([[0.,0.,0.],[.4,.3,-.2],[.2,.8,1.4]])
for name,f in systems.items():
    rho,grad,tau = evaluate(f,xyz)
    ao = dft.numint.eval_ao(f.mol,xyz,deriv=1)
    ref = dft.numint.eval_rho(f.mol,ao,f.make_rdm1(),xctype="MGGA",hermi=1,with_lapl=False)
    check(np.vstack((rho,grad.T,tau)),ref)
    print(name,"midpoint density, positive kinetic density",rho[0],tau[0])
```

```text
Ethane midpoint density, positive kinetic density 0.24519473701154232 0.05268341673236937
Ethylene midpoint density, positive kinetic density 0.3401780170776532 0.1287940350331247
Acetylene midpoint density, positive kinetic density 0.39453953401162717 0.2777875823508557
```

## 3 · Verify the conditional probability directly

Test the curvature at a point away from the nuclei. For a direction $`\hat n`$ compute the squared norm of $u$ perpendicular to $v$. This avoids subtracting nearly equal densities. The six axial directions integrate the quadratic term exactly. Dividing by $s^2$ leaves a leading $s^2$ error from the fourth-order terms. In the small-step regime halving the radius reduces that error by about four. Inspect the last two errors. At the largest steps, cancellation with higher powers can hide this trend.

```python
f = systems["Ethylene"]
p = xyz[1]
C = f.mo_coeff[:,f.mo_occ>0]
v = (dft.numint.eval_ao(f.mol,p[None,:])@C)[0]
rho,grad,tau = evaluate(f,p[None,:])
target = tau[0]-grad[0]@grad[0]/(8*rho[0])
def curvature_at(s):
    offsets = np.vstack([np.eye(3),-np.eye(3)])*s
    u = dft.numint.eval_ao(f.mol,p+offsets)@C
    residual = u-np.outer(u@v,v)/(v@v)
    return 3*np.mean(np.sum(residual**2,axis=1))/s**2

for h in [.1,.05,.025,.0125]:
    print("bohr, estimate, absolute error",h,curvature_at(h),abs(curvature_at(h)-target))
check((4*curvature_at(.0125)-curvature_at(.025))/3,target,1e-6)
```

```text
bohr, estimate, absolute error 0.1 0.12096236373584965 2.9466277916001538e-06
bohr, estimate, absolute error 0.05 0.12096235199857847 2.9583650627829083e-06
bohr, estimate, absolute error 0.025 0.120964433175546 8.771880952440636e-07
bohr, estimate, absolute error 0.0125 0.12096508248635406 2.2787728719275702e-07
```

## 4 · Set the reference scale and identify the vacuum

Count two spin states per occupied momentum inside the Fermi sphere. Its volume gives $`\rho=2(4\pi k_F^3/3)/(2\pi)^3`$. The occupied average of $k^2/2$ is $`3k_F^2/10`$. Multiplication by the local density gives the uniform reference,

```math
\tau_\mathrm{TF}=\frac3{10}(3\pi^2)^{2/3}\rho^{5/3},\qquad
\mathrm{ELF}=\frac{1}{1+[(\tau-\tau_W)/\tau_\mathrm{TF}]^2}.
```

The uniform gas gives one half. A single real doubly occupied orbital gives $`\tau=\tau_W`$ wherever the density is positive, so ELF is one even in a distant orbital tail. A density threshold prevents empty regions from looking like well populated bonding regions. We return NaN there for plotting. Neither the spin pairing nor the real-orbital assumption is valid in general magnetic or open-shell problems.

```python
def localization(rho,grad,tau,cutoff=5e-4):
    """Spin-paired ELF. Omitted points carry NaN to distinguish vacuum from zero."""
    if cutoff<=0:
        raise ValueError("Use a positive density cutoff")
    good = rho>=cutoff
    r = rho[good]
    tw = np.sum(grad[good]**2,axis=1)/(8*r)
    uniform = .3*(3*np.pi**2)**(2/3)*r**(5/3)
    values = np.full(len(rho),np.nan)
    values[good] = 1/(1+((tau[good]-tw)/uniform)**2)
    return values

r = np.array([.01,.2,.8])
check(localization(r,np.zeros((3,3)),.3*r*(3*np.pi**2*r)**(2/3)),.5)
hydrogen = closed("H 0 0 -.37; H 0 0 .37","cc-pvdz")
check(localization(*evaluate(hydrogen,xyz)),1.)
assert np.isnan(localization(np.array([0.]),np.zeros((1,3)),np.zeros(1))[0])

from pyscf.dft.gen_grid import Grids
grid = Grids(f.mol)
grid.level = 3
grid.build()
integral = 0.
for start in range(0,len(grid.weights),4096):
    sl = slice(start,start+4096)
    integral += grid.weights[sl]@evaluate(f,grid.coords[sl])[2]
kinetic = np.trace(f.make_rdm1()@f.mol.intor("int1e_kin"))
print("Integrated tau, AO kinetic energy, difference / hartree",integral,kinetic,integral-kinetic)
check(integral,kinetic,2e-4)
```

```text
Integrated tau, AO kinetic energy, difference / hartree 77.87536694481676 77.87536652391836 4.2089840235348674e-07
```

## 5 · Compare point values with ChemTools

Orient the C–C bond along z. At zero rotation the map lies in xz. Ethylene's hydrogens lie in this plane. The four reference points are on the perpendicular bisector at x = 0, 0.44, 0.88 and 1.32 Å. They were evaluated with [ChemTools at revision 47c9fe2](https://github.com/theochem/chemtools/blob/47c9fe255848b8dbc6f589beb738421f76401885/chemtools/toolbox/interactions.py#L259-L331). Its default rational transform uses exponent two and sets excluded samples to zero. Match that output convention only during the comparison. This tests the transformation of the same input fields. The AO and conditional-probability checks above test the fields and interpretation separately.

```python
reference = {"Ethane":[.96479467,.83338109,.25902999,.06026368],
             "Ethylene":[.93177485,.76194818,.18461981,.02438442],
             "Acetylene":[.82794907,.88992908,.84895786,.69331166]}
zero_planes = {}
for name,f in systems.items():
    z,u,fields = zero_planes[name] = plane(f,0.)
    values = localization(*fields)
    line = values.reshape(len(u),len(z))[:,len(z)//2]
    check(line[[85,102,119,136]],reference[name],2e-6)
    print(name,"samples kept",np.isfinite(values).sum(),"profile",line[[85,102,119,136]])
    # Optional full-plane test with ChemTools in a separate environment
    # from chemtools.toolbox.interactions import ELF
    # check(np.nan_to_num(values),ELF(*fields,denscut=.0005).value)
```

```text
Ethane samples kept 32537 profile [0.9647947 0.8333811 0.25903   0.0602637]
Ethylene samples kept 33663 profile [0.9317749 0.7619482 0.1846198 0.0243844]
Acetylene samples kept 30479 profile [0.8279491 0.8899291 0.8489579 0.6933117]
```

At the midpoint the density increases from ethane to acetylene while ELF falls. Symmetry makes the density gradient vanish there. Occupied π orbitals can have a node on the axis yet contribute nonzero transverse derivatives to $`\tau`$. Move off the axis and watch where the high-ELF regions occur.

## 6 · Explore the transverse structure

The dashed line marks the section used on the right. Circles mark the carbons. Every image uses a fixed color scale. Rotate ethylene by a quarter turn and compare it with the cylindrically symmetric acetylene calculation.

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

def elf_view(system="Ethylene",angle=0.,log_cut=-4):
    z,u,fields = zero_planes[system] if angle==0 else plane(systems[system],angle)
    val = localization(*fields,cutoff=10.**log_cut).reshape(len(u),len(z))
    fig,(a,b) = plt.subplots(1,2,figsize=(10.2,3.75),layout="constrained",width_ratios=[1.35,1])
    pic = a.pcolormesh(z,u,val,cmap="viridis",vmin=0,vmax=1,shading="auto")
    a.axvline(0,color="white",ls="--",lw=1)
    a.scatter(np.array([-1,1])*length[system]/2,[0,0],s=32,facecolors="none",edgecolors="white")
    a.set(aspect="equal",xlabel="Bond axis z / Å",ylabel="Transverse u / Å",
          title=f"{system}   ·   plane at {np.degrees(angle):.0f}°")
    fig.colorbar(pic,ax=a,shrink=.78,label="ELF")
    b.axhline(.5,color="0.65",ls=":",label="Uniform gas")
    b.plot(u,val[:,len(z)//2],color=teal,lw=2)
    b.scatter(0,val[len(u)//2,len(z)//2],color=coral,zorder=3)
    b.set(ylim=(0,1.04),xlabel="Transverse u / Å",ylabel="ELF at z = 0",title="Through the midpoint")
    b.legend(frameon=False,loc="lower center")
    show(fig)
elf_view()
```

![A hydrocarbon localization map and a transverse profile through the bond](figures/41-electron-localization-1.png)

The rotation control is in radians. Raise the density cutoff by two orders of magnitude, then compare the same two planes again. White space denotes omitted points.

```python
_ = widgets.interact(elf_view,system=list(systems),angle=[0.,.3,.6,.9,1.2,np.pi/2],log_cut=(-6,-2))
```

**Exercise.** Track the maximum along the transverse profile as the C–C distance increases by 0.1 Å. Repeat at two resolutions. A peak in a two-dimensional slice can be a saddle in three dimensions. What additional derivatives and integration would you need to assign a localization basin population?

**References and code.** [Becke and Edgecombe, 1990](https://doi.org/10.1063/1.458517), [ChemTools ELF documentation](https://chemtools.org/modules/generated/chemtools.toolbox.interactions.ELF.html) and [PySCF AO and density evaluation](https://pyscf.org/_modules/pyscf/dft/numint.html).

[40 · Mayer and Wiberg bond indices](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/40-bond-indices.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [42 · Quantum theory of atoms in molecules](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/42-density-topology.md)
