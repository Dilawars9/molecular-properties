# 42 · Quantum theory of atoms in molecules

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/42-density-topology.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/42-density-topology.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/42-density-topology.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [41 · Electron localization function](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/41-electron-localization.md)

The electron density of a water dimer has a saddle displaced from the line joining the donor hydrogen to the acceptor oxygen. Find it from orbital derivatives, follow the two ascending paths and compare with a separate topology program. Use H₂ and CO to see how a surface defined by gradient flow leads to a measurable numerical integration error.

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


def dimer():
    # Donor on the left along z. The second water has its bisector tilted toward x.
    L = .9572
    angle = np.deg2rad(104.5)
    b = np.deg2rad(55.)
    x,y,z = np.eye(3)
    O = 1.455*z
    A = [("O",-O),("H",-O+L*z),
         ("H",-O+L*(x*np.sin(angle)+z*np.cos(angle))),("O",O)]
    for sign in [-1,1]:
        u = (x*np.sin(b)+z*np.cos(b))*np.cos(angle/2)+sign*y*np.sin(angle/2)
        A.append(("H",O+L*u))
    return A

cases = {"H₂":[("H",(0.,0.,-.37)),("H",(0.,0.,.37))],
         "Ethene":geometry("Ethylene"),"Water dimer":dimer(),
         "CO":[("C",(0.,0.,-.564)),("O",(0.,0.,.564))]}
pairs = {"H₂":(0,1),"Ethene":(0,1),"Water dimer":(1,3),"CO":(0,1)}
models = {k:closed(v,"cc-pvdz") for k,v in cases.items()}


for name,f in models.items():
    print(name,"selected atom indices",pairs[name],"RHF / hartree",f.e_tot)
```

```text
H₂ selected atom indices (0, 1) RHF / hartree -1.1287000935564397
Ethene selected atom indices (0, 1) RHF / hartree -78.03979437787169
Water dimer selected atom indices (1, 3) RHF / hartree -152.06102784489377
CO selected atom indices (0, 1) RHF / hartree -112.74931132976069
```

## 1 · Differentiate the density twice

The quantum theory of atoms in molecules (QTAIM) uses the topology of the electron density. All four examples use RHF/cc-pVDZ and fixed geometries in ångström. Derivatives and integration use atomic units. We search for a specified critical point in each case. A global search for all attractors, rings and cages would require additional seeds and connectivity checks.

At a point let $`v_\mu=\chi_\mu`$, $`J_{a\mu}=\partial_a\chi_\mu`$, $`K_{ab\mu}=\partial_a\partial_b\chi_\mu`$. Hold the real symmetric AO density $D$ fixed. These are spatial derivatives of a single electronic state. Moving a nucleus would also change the orbitals and basis. Set $t=Dv$ and apply the product rule,

```math
\rho=v^T Dv,\qquad g_a=2J_a t,\qquad
H_{ab}=2\sum_\mu K_{ab\mu}t_\mu+2J_a D J_b^T .
```

The first Hessian term differentiates an AO gradient. The second differentiates the density contraction on the other AO. PySCF returns ten rows in the order value, x, y, z, xx, xy, xz, yy, yz, zz. Expand the six unique second derivatives into a symmetric tensor. The Laplacian is $`\mathrm{Tr}(H)`$, in electrons per bohr to the fifth power.

```python
def density_jet(mol,D,point):
    """Value, gradient and Cartesian Hessian for one real AO density, bohr."""
    from pyscf.dft.numint import eval_ao
    a = eval_ao(mol,np.array(point,float).reshape(1,3),deriv=2)[:,0]
    v,J = a[0],a[1:4]
    H = a[[[4,5,6],[5,7,8],[6,8,9]]]
    t = D@v
    return v@t,2*J@t,2*(H@t+J@D@J.T)

def field(f):
    D = f.make_rdm1()
    return lambda x:density_jet(f.mol,D,x)

jet = field(models["Water dimer"])
p = np.array([.18,-.21,.45])
rho,g,H = jet(p)
check(H,H.T)
for h in [.01,.005,.0025]:
    plus = [jet(p+h*e) for e in np.eye(3)]
    minus = [jet(p-h*e) for e in np.eye(3)]
    gn = np.array([a[0]-b[0] for a,b in zip(plus,minus)])/(2*h)
    Hn = np.column_stack([a[1]-b[1] for a,b in zip(plus,minus)])/(2*h)
    print("h, gradient and Hessian errors",h,max(abs(gn-g)),np.max(abs(Hn-H)))
check(gn,g,2e-6)
check(Hn,H,1e-5)
```

```text
h, gradient and Hessian errors 0.01 1.060317018630741e-06 2.4056316676734912e-05
h, gradient and Hessian errors 0.005 2.650681947199973e-07 6.0139565022654384e-06
h, gradient and Hessian errors 0.0025 6.626635653400603e-08 1.5034814525582973e-06
```

## 2 · Identify a stationary point without minimizing the density

Solve $`g(\mathbf r)=0`$. The first-order expansion $`g(\mathbf r+\delta)=g(\mathbf r)+H\delta+O(\|\delta\|^2)`$ gives the Newton equation $`H\delta=-g`$. Handle an indefinite Hessian directly. Replacing it with a positive matrix would change the saddle search. The step cap helps keep the iteration near the seed. Neither the cap nor a small gradient proves we reached the desired root. Far into the vacuum every derivative can be tiny.

For a nondegenerate stationary point, the rank is three. The signature is the number of positive eigenvalues minus the number of negative ones.

| Type | Sorted signs | Rank and signature |
|:---|:---:|:---:|
| Attractor | − − − | (3, −3) |
| Bond | − − + | (3, −1) |
| Ring | − + + | (3, +1) |
| Cage | + + + | (3, +3) |

In a bond critical point two directions have negative curvature. The remaining positive direction leads uphill on both sides. The sign of the trace depends on the **magnitudes**. Compare CO with H₂ before using that sign to infer chemistry.

```python
def density_stationary(jet,start,radius=.25,tol=1e-10,limit=60):
    """Local Newton search with a length cap. Verify the root after convergence."""
    x = np.array(start,float)
    for j in range(limit):
        rho,g,H = jet(x)
        w,V = np.linalg.eigh(H)
        if rho<1e-7 or min(abs(w))<1e-8:
            raise ValueError("Vacuum or nearly degenerate critical point")
        if np.linalg.norm(g)<tol:
            return x,rho,w,V,j
        d = np.linalg.solve(H,-g)
        x += d*min(1.,radius/np.linalg.norm(d))
    raise RuntimeError("No stationary point reached")

roots = {}
for name,f in models.items():
    jet = field(f)
    R = f.mol.atom_coords()
    a,b = pairs[name]
    seed = (R[a]+R[b])/2+[.03,0.,.02]
    x,r,w,V,n = roots[name] = density_stationary(jet,seed)
    norm = np.linalg.norm(jet(x)[1])
    assert norm<1e-10 and np.sign(w).sum()==-1
    print(name,"iterations, gradient norm",n,norm)
    print("position / Å",x*lib.param.BOHR,"density",r)
    print("eigenvalues",w,"Laplacian",sum(w))
```

```text
H₂ iterations, gradient norm 2 2.1589112994129045e-11
position / Å [-0. -0. -0.] density 0.2598293489746463
eigenvalues [-0.8182488 -0.8182488  0.2814586] Laplacian -1.3550389849840818
Ethene iterations, gradient norm 2 7.633505617645459e-12
position / Å [-0.  0.  0.] density 0.34017801707765316
eigenvalues [-0.7288221 -0.512163   0.3151648] Laplacian -0.9258203346454391
Water dimer iterations, gradient norm 5 5.773761285054564e-14
position / Å [ 0.0257071 -0.         0.1694494] density 0.022821012720613335
eigenvalues [-0.0292696 -0.0283704  0.1525821] Laplacian 0.09494197821453998
CO iterations, gradient norm 8 1.3197908011965481e-21
position / Å [-0.         0.        -0.1962943] density 0.4766426473374934
eigenvalues [-1.700425  -1.700425   5.2956123] Laplacian 1.894762296659084
```

## 3 · Connect the saddle to its endpoints

Near the saddle, $`g(\mathbf r_*+\epsilon v_3)\simeq\epsilon\lambda_3 v_3`$. Choose both signs of the eigenvector for the positive eigenvalue. An eigensolver can reverse its phase without changing the unordered endpoints.

Integrate the normalized gradient by arc length $s$,

```math
\frac{d\mathbf r}{ds}=\frac{g}{\|g\|},\qquad
\frac{d\rho}{ds}=g^T\frac{d\mathbf r}{ds}=\|g\|.
```

The second identity is a diagnostic for the integration direction. The normalized tangent is singular at the saddle, so displace by 0.001 bohr first. At each step use the tangent at the start, two midpoint estimates and a final estimate with Runge–Kutta weights $1,2,2,1$ divided by six. Stop inside a 0.12 bohr sphere around a nucleus. That endpoint criterion is specific to these examples. A non-nuclear attractor or a study of exact attractor locations would require a different stopping test.

```python
def ascent_paths(jet,x,w,V,centers,step=.025,stop=.12):
    """RK4 paths on both sides of a (3,-1) saddle. Stop near a nucleus."""
    if not (w[1]<0<w[2]) or step<=0 or stop<=step:
        raise ValueError("Check saddle signature and integration step")
    def tangent(p):
        g = jet(p)[1]
        norm = np.linalg.norm(g)
        if norm<1e-12:
            raise ValueError("Gradient too small to orient path")
        return g/norm
    result = []
    for sign in (-1,1):
        p = x+sign*1e-3*V[:,2]
        curve = [x,p]
        for _ in range(2000):
            d = np.linalg.norm(centers-p,axis=1)
            if min(d)<stop:
                result.append((int(d.argmin()),np.array(curve)))
                break
            k1 = tangent(p)
            k2 = tangent(p+step*k1/2)
            k3 = tangent(p+step*k2/2)
            k4 = tangent(p+step*k3)
            p = p+step*(k1+2*k2+2*k3+k4)/6
            curve.append(p)
        else:
            raise RuntimeError("Endpoint unresolved")
    return result

paths = {}
for name,f in models.items():
    x,r,w,V,n = roots[name]
    R = f.mol.atom_coords()
    jet = field(f)
    for step in (.04,.02):
        branches = ascent_paths(jet,x,w,V,R,step)
        assert sorted(end for end,_ in branches)==sorted(pairs[name])
        for end,curve in branches:
            assert np.all(np.diff([jet(point)[0] for point in curve])>0.)
            assert np.linalg.norm(curve[-1]-R[end])<.12
    paths[name] = branches
    print(name,"endpoints and fine-grid point counts",[(end,len(p)) for end,p in branches])
```

```text
H₂ endpoints and fine-grid point counts [(0, 31), (1, 31)]
Ethene endpoints and fine-grid point counts [(0, 60), (1, 60)]
Water dimer endpoints and fine-grid point counts [(1, 60), (3, 118)]
CO endpoints and fine-grid point counts [(0, 31), (1, 68)]
```

## 4 · Compare with Critic2 on the same wavefunction

Export only occupied orbitals and their occupations. [PySCF's WFN writer](https://pyscf.org/_modules/pyscf/tools/wfn_format.html) expands the contractions and spherical functions into primitive Cartesian components. Critic2 1.7 reads this wavefunction as its reference field and performs its own automatic search. The WFN text precision limits agreement. Coordinates in this table are in ångström and field values in atomic units. Compare the chosen saddle by location **and** by density and Laplacian. In the dimer an accidental match to one of four covalent O–H saddles would be a different result.

```python
from pyscf.tools import wfn_format
from io import StringIO
def export_wfn(f):
    out = StringIO()
    keep = f.mo_occ>0
    wfn_format.write_mo(out,f.mol,f.mo_coeff[:,keep],f.mo_energy[keep],f.mo_occ[keep])
    return out.getvalue()

external = {"H₂":[0.,0.,0.,.259829348,-1.35503897],
            "Ethene":[0.,0.,0.,.340178016,-.925820329],
            "Water dimer":[.02570713,0.,.16944945,.0228210129,.0949419791],
            "CO":[0.,0.,-.19629431,.476642652,1.89476236]}
for name,f in models.items():
    print(name,export_wfn(f).splitlines()[1])
    x,r,w,V,n = roots[name]
    error = np.r_[x*lib.param.BOHR,r,w.sum()]-external[name]
    check(error,0.,2e-6)
    print("max absolute component error",max(abs(error)))
```

```text
H₂ GAUSSIAN              1 MOL ORBITALS     14 PRIMITIVES        2 NUCLEI
max absolute component error 1.4984081753155465e-08
Ethene GAUSSIAN              8 MOL ORBITALS     82 PRIMITIVES        6 NUCLEI
max absolute component error 5.645439116186424e-09
Water dimer GAUSSIAN             10 MOL ORBITALS     82 PRIMITIVES        6 NUCLEI
max absolute component error 1.053128566991246e-09
CO GAUSSIAN              7 MOL ORBITALS     54 PRIMITIVES        2 NUCLEI
max absolute component error 6.33409160677445e-08
```

## 5 · From a path to an atomic basin

A basin $`\Omega_A`$ collects points whose ascent trajectories reach the same attractor. A boundary follows the density gradient so the normal flux $`\nabla\rho\cdot\hat n`$ vanishes. With decay at infinity the divergence theorem gives two different integration tests,

```math
N_A=\int_{\Omega_A}\rho\,d^3r,\qquad \sum_A N_A=N,\qquad
\int_{\Omega_A}\nabla^2\rho\,d^3r=\oint_{\partial\Omega_A}\nabla\rho\cdot\hat n\,dS=0 .
```

The first checks the total amount assigned. The last applies separately to each basin and can reveal cancellation hidden in a good total. Two paths alone cannot supply a basin surface.

For H₂ symmetry places the dividing surface at $z=0$. Prove the integrated population independently by tensor-product quadrature over one half-space. With cylindrical symmetry replace $`dx\,dy`$ by $`2\pi s\,ds`$. Integrate $s,z$ on a finite interval and change the box size as well as quadrature order.

```python
from pyscf import dft
from numpy.polynomial.legendre import leggauss
def half_space(f,extent,n):
    node,weight = leggauss(n)
    t,v = (1+node)*extent/2,weight*extent/2
    s,z = np.meshgrid(t,t)
    p = np.column_stack((s.ravel(),np.zeros(s.size),z.ravel()))
    ao = dft.numint.eval_ao(f.mol,p)
    rho = np.sum((ao@f.make_rdm1())*ao,axis=1)
    return 2*np.pi*np.sum(np.outer(v,v)*s*rho.reshape(s.shape))
for L,n in [(5.,32),(10.,64),(14.,96)]:
    half = half_space(models["H₂"],L,n)
    print("extent, nodes, one H basin",L,n,half)
check(half,1.,1e-7)
```

```text
extent, nodes, one H basin 5.0 32 0.9996358732177999
extent, nodes, one H basin 10.0 64 0.9999999999895849
extent, nodes, one H basin 14.0 96 0.9999999999999951
```

## 6 · Audit external basin populations

For CO the boundary is curved. Import the [Critic2 basin table](https://github.com/Dilawars9/molecular-properties/blob/main/benchmarks/critic2/basins.csv), embedded below for offline use. Critic2 bisects rays to find where the ascent destination changes, then integrates radially up to the boundary. We used 220 radial Gauss–Legendre points, a boundary precision setting of $10^{-7}$ and increasing polar orders. Both diatomics lie along z, so the density is independent of azimuth. The small azimuthal setting of four is specific to this symmetry.

Read the raw populations before subtracting nuclear charges. No correction forces the sum to an integer. Test stability to 0.001 electron, inspect both integrated Laplacians, and avoid quoting precision beyond these checks.

```python
import csv
basin_csv = """system,polar_nodes,atom,symbol,population,integrated_laplacian_au
h2,320,1,H,9.99997085E-01,-3.18654775E-05
h2,320,2,H,9.99997082E-01,-3.18593323E-05
h2,640,1,H,9.99997074E-01,-3.19898486E-05
h2,640,2,H,9.99997074E-01,-3.19859598E-05
h2,1280,1,H,9.99997075E-01,-3.19757102E-05
h2,1280,2,H,9.99997074E-01,-3.19746087E-05
co,320,1,C,4.63208010E+00,1.35131332E-04
co,320,2,O,9.36801371E+00,6.39614268E-04
co,640,1,C,4.63225474E+00,8.86653136E-04
co,640,2,O,9.36801396E+00,6.39433148E-04
co,1280,1,C,4.63201558E+00,-2.37455311E-04
co,1280,2,O,9.36801397E+00,6.39592653E-04"""


rows = list(csv.DictReader(StringIO(basin_csv)))
for key,name in [("h2","H₂"),("co","CO")]:
    m = models[name].mol
    series = []
    for n in (320,640,1280):
        sample = [r for r in rows if r["system"]==key and int(r["polar_nodes"])==n]
        assert [r["symbol"] for r in sample]==[m.atom_symbol(i) for i in range(m.natm)]
        pop = np.array([float(r["population"]) for r in sample])
        lap = np.array([float(r["integrated_laplacian_au"]) for r in sample])
        print(name,n,"populations, electron residual, integrated Laplacians",
              pop,pop.sum()-m.nelectron,lap)
        series.append(pop)
    assert np.max(np.ptp(series,axis=0))<.001
    assert np.max(abs(lap))<.001 and abs(pop.sum()-m.nelectron)<.0001
    print("Charges / e",np.round(m.atom_charges()-pop,3))
    if name=="H₂":
        check(pop,half,1e-5)
```

```text
H₂ 320 populations, electron residual, integrated Laplacians [0.9999971 0.9999971] -5.832999999899613e-06 [-0.0000319 -0.0000319]
H₂ 640 populations, electron residual, integrated Laplacians [0.9999971 0.9999971] -5.851999999917368e-06 [-0.000032 -0.000032]
H₂ 1280 populations, electron residual, integrated Laplacians [0.9999971 0.9999971] -5.851000000056672e-06 [-0.000032 -0.000032]
Charges / e [0. 0.]
CO 320 populations, electron residual, integrated Laplacians [4.6320801 9.3680137] 9.380999999919482e-05 [0.0001351 0.0006396]
CO 640 populations, electron residual, integrated Laplacians [4.6322547 9.368014 ] 0.0002686999999994555 [0.0008867 0.0006394]
CO 1280 populations, electron residual, integrated Laplacians [4.6320156 9.368014 ] 2.9550000000710952e-05 [-0.0002375  0.0006396]
Charges / e [ 1.368 -1.368]
```

The H₂ integral stabilizes a few millionths of an electron below one per atom. Refining only the polar grid cannot remove every source of error. For CO the carbon population changes nonmonotonically. The stable interpretation at this resolution is about 4.632 electrons on C and 9.368 on O. A QTAIM point charge alone does not reproduce a molecular dipole because basins can have internal dipoles.

## 7 · Follow a selected path

The plot is an xz slice of the three-dimensional density, in logarithmic color. Both paths are integrated in three dimensions. Only atoms in the plane are shown. White circles mark nuclei and the orange diamond marks the saddle. The slider reveals a fraction of each trajectory in order of integration. The bar chart shows the three local curvatures at the saddle.

```python
import matplotlib.pyplot as plt
import ipywidgets as widgets
from io import BytesIO
from IPython.display import Image, display
teal, coral, ink, gold = "#007e75", "#c84d35", "#17324b", "#c98810"
plt.rcParams.update({"figure.dpi":110, "font.size":10, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.titleweight":"bold",
                     "axes.titlecolor":ink, "axes.labelcolor":ink})
def figure_bytes(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buffer.getvalue()

from functools import lru_cache

@lru_cache(maxsize=4)
def density_map(system):
    f = models[system]
    R = f.mol.atom_coords()*lib.param.BOHR
    in_plane = np.flatnonzero(abs(R[:,1])<1e-6)
    z = np.linspace(R[:,2].min()-.45,R[:,2].max()+.45,245)
    span = max(1.,.38*np.ptp(z))
    u = np.linspace(-span,span,151)
    Z,X = np.meshgrid(z,u)
    P = np.column_stack([X.ravel(),np.zeros(X.size),Z.ravel()])/lib.param.BOHR
    D = f.make_rdm1()
    dens = []
    for start in range(0,len(P),4096):
        ao = dft.numint.eval_ao(f.mol,P[start:start+4096])
        dens.append(((ao@D)*ao).sum(axis=1))
    log = np.log10(np.maximum(1e-10,np.concatenate(dens).reshape(Z.shape)))
    return R,in_plane,z,u,log

def path_image(system,fraction):
    R,in_plane,z,u,log = density_map(system)
    x,r,w,V,n = roots[system]
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,3.8),layout="constrained",width_ratios=[1.55,1])
    im = a.contourf(z,u,log,levels=np.linspace(-3,1,41),extend="both",cmap="cividis")
    a.contour(z,u,log,levels=np.arange(-3,1,.25),linewidths=.4,colors="white",alpha=.5)
    for end,curve in paths[system]:
        q = curve[:1+round(fraction*(len(curve)-1))]*lib.param.BOHR
        a.plot(q[:,2],q[:,0],color="#fe8562",lw=2.6)
    for i in in_plane:
        a.text(R[i,2],R[i,0],models[system].mol.atom_symbol(i),ha="center",va="center",color=ink,
               bbox=dict(boxstyle="circle,pad=.23",facecolor="white",edgecolor=ink))
    a.scatter([x[2]*lib.param.BOHR],[x[0]*lib.param.BOHR],marker="D",color=coral,
              edgecolor="white",s=48,zorder=4)
    a.set(aspect="equal",xlabel="z / Å",ylabel="x / Å",title=f"{system}   ·   {fraction:.0%} of path")
    fig.colorbar(im,ax=a,shrink=.78,label="log₁₀ density / au")
    b.bar(["λ₁","λ₂","λ₃"],w,color=[ink,ink,teal])
    b.axhline(0,lw=.7,color="0.2")
    b.set(ylabel="Curvature / au",title=f"Laplacian   ·   {w.sum():+.4f} au")
    return figure_bytes(fig)

def path_view(system="Water dimer",fraction=1.):
    display(Image(data=path_image(system,fraction)))

initial_png = path_image("Water dimer",1.)
display(Image(data=initial_png))
```

![Log density, gradient paths and Hessian eigenvalues at a bond critical point](figures/42-density-topology-1.png)

Compare the intermolecular path with the covalent C–C path. Both have the same signature. Neither a bond path nor the sign of the Laplacian alone determines an interaction energy. The controls reuse the computed density map for each molecule. Release the slider to move along the path.

```python
selector = widgets.Dropdown(options=list(models),value="Water dimer",description="System")
progress = widgets.FloatSlider(min=0.,max=1.,value=1.,step=.05,
                               description="Fraction",continuous_update=False)
picture = widgets.Image(value=initial_png,format="png",layout=widgets.Layout(width="100%"))
def update_path(change):
    picture.value = path_image(selector.value,progress.value)
for control in (selector,progress):
    control.observe(update_path,names="value")
display(widgets.VBox([selector,progress,picture]))
```

**Exercise.** Move the acceptor by 0.2 Å along z without changing either monomer. Recompute the density, start at the old saddle and compare with a midpoint seed. Confirm both endpoints and the gradient norm before interpreting a change of density. Reusing the original basin populations or orbital coefficients after displacement would break the comparison.

**References and reproduction.** [Bader on molecular structure](https://doi.org/10.1021/cr00005a013), [Critic2 algorithms](https://doi.org/10.1016/j.cpc.2013.10.026), [stationary point search](https://aoterodelaroza.github.io/critic2/manual/cpsearch/) and [basin integration](https://aoterodelaroza.github.io/critic2/manual/integrate/). See the [WFN files and control decks](https://github.com/Dilawars9/molecular-properties/tree/main/benchmarks/critic2) and [reference runner](https://github.com/Dilawars9/molecular-properties/blob/main/tools/critic2_reference.py) to repeat the independent calculations.

[41 · Electron localization function](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/41-electron-localization.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [43 · Transition moments and oscillator strengths](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
