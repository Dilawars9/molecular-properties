# 38 · Stockholder atoms and Hirshfeld-I

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/38-stockholder-atoms.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/38-stockholder-atoms.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/38-stockholder-atoms.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [02 · From orbital coefficients to charge and spin](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/01-foundations/02-orbital-density.md) · [37 · Mulliken and Löwdin populations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md)

Is the nitrogen in ammonium positive or negative? The answer can change while every molecular orbital stays fixed. Assign each point of the molecular density in proportion to isolated reference atoms. Then let the references respond to the charges they acquire.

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



basis = "6-31++g"
form = [("C",(0.,0.,0.)),("O",(0.,0.,1.208)),
        ("H",(.94,0.,-.584)),("H",(-.94,0.,-.584))]
tetra = np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]])/np.sqrt(3)
ammonium = [("N",np.zeros(3))]+[("H",1.03*u) for u in tetra]
systems = {"Formaldehyde":closed(form,basis),"Ammonium":closed(ammonium,basis,1)}

def molecular_grid(f,level):
    grid = dft.gen_grid.Grids(f.mol)
    grid.atom_grid = (level,302 if level==50 else 590)
    grid.prune = None
    grid.build()
    xyz,v = grid.coords,grid.weights
    keep = (v!=0)&(np.linalg.norm(xyz,axis=1)<40.)
    xyz,v = xyz[keep],v[keep]
    C = f.mo_coeff[:,f.mo_occ>0]
    psi = dft.numint.eval_ao(f.mol,xyz)@C
    rho = 2*(psi*psi).sum(axis=1)
    return xyz,v,rho


for name,f in systems.items():
    print(name,"charge, electrons, energy",f.mol.charge,f.mol.nelectron,f.e_tot)
```

```text
Formaldehyde charge, electrons, energy 0 16 -113.81212564760678
Ammonium charge, electrons, energy 1 10 -56.51651865646515
```

## 1 · The local variational problem

Write the molecular electron density as a sum of atomic densities $`\rho_A`$. At a fixed point minimize the relative information measure with positive reference densities $`p_A`$,

```math
L=\sum_A\rho_A\ln(\rho_A/p_A)-\lambda\left(\sum_A\rho_A-\rho\right).
```

Stationarity gives $`\ln(\rho_A/p_A)+1=\lambda`$. Every fragment has the same enhancement factor $`e^{\lambda-1}`$. Summing fixes it to $`\rho/\sum_Bp_B`$. The second derivative $`1/\rho_A`$ is positive. Consequently

```math
w_A=\frac{p_A}{\sum_Bp_B},\quad \rho_A=w_A\rho,\quad
q_A=Z_A-\sum_g v_g w_A(\mathbf r_g)\rho(\mathbf r_g).
```

Here $`v_g`$ includes the molecular quadrature partition. That partition prevents overcounting overlapping numerical grids. The stockholder weight assigns electrons. Applying either partition twice changes the integral. Provided weights close pointwise, the error in total charge is exactly the negative of the electron quadrature error.

## 2 · Build the free-atom library

Use the same all-electron 6-31++G basis as the molecule. At charge $q=-1,0,+1$ use UHF with explicit $`N_\alpha-N_\beta`$ for the ground configuration of each atom or ion. H⁺ has zero electrons. Store the spherical average of the spin sum,

```math
p_A^{(q)}(r)=\frac1{4\pi}\int \rho_A^{(q)}(r\hat u)\,d\Omega,\qquad
4\pi\int_0^\infty r^2 p_A^{(q)}(r)\,dr=Z_A-q .
```

An open p shell can pick a Cartesian direction. In this s,p basis the angular terms are at most quadratic. The six signed axes integrate constants, odd terms and $`\langle u_i u_j\rangle=\delta_{ij}/3`$ exactly. For d functions the density contains fourth-degree terms and the rule must change. The nonuniform radial nodes resolve the core. The spline returns density per volume, with no radial Jacobian in the stockholder ratio.

Some anions, especially isolated N⁻, are poorly described as bound atoms. A finite Gaussian basis confines the tail. These reproducible references define a model whose sensitivity matters particularly for NH₄⁺.

```python
from scipy.interpolate import CubicSpline
from scipy.integrate import simpson
from scipy.spatial.distance import cdist
from pyscf import dft
radial = np.linspace(0.,8.,2001)**2
def atom_record(symbol,q,spin):
    if symbol=="H" and q==1:
        return 0.,np.zeros_like(radial)
    m = gto.M(atom=[(symbol,(0.,0.,0.))],basis=basis,charge=q,spin=spin,verbose=0)
    f = portable(scf.UHF(m)).run(conv_tol=1e-11)
    assert f.converged and max(m.bas_angular(i) for i in range(m.nbas))<=1
    D = f.make_rdm1().sum(axis=0)
    axes = np.vstack([np.eye(3),-np.eye(3)])
    xyz = (radial[:,None,None]*axes).reshape(-1,3)
    ao = dft.numint.eval_ao(m,xyz)
    rho = ((ao@D)*ao).sum(axis=1).reshape(-1,6).mean(axis=1)
    check(simpson(4*np.pi*radial**2*rho,x=radial),m.nelectron,1e-6)
    return f.e_tot,rho

spins = {"H":[0,1,0],"C":[3,2,1],"N":[2,3,2],"O":[1,2,3]}
records = {(s,q):atom_record(s,q,t) for s in spins for q,t in zip([-1,0,1],spins[s])}
def table_at(m,points):
    distances = cdist(m.atom_coords(),points)
    assert distances.max()<radial[-1]
    return np.array([[np.maximum(0.,CubicSpline(radial,records[m.atom_symbol(i),q][1])(r))
                      for q in (-1,0,1)] for i,r in enumerate(distances)])


for s in spins:
    print(s,"energies from anion to cation",[round(records[s,q][0],7) for q in (-1,0,1)])
```

```text
H energies from anion to cation [np.float64(-0.4870726), np.float64(-0.4988011), 0.0]
C energies from anion to cation [np.float64(-37.7008404), np.float64(-37.6809246), np.float64(-37.2835172)]
N energies from anion to cation [np.float64(-54.3145544), np.float64(-54.3862941), np.float64(-53.8700404)]
O energies from anion to cation [np.float64(-74.763868), np.float64(-74.7834575), np.float64(-74.3437419)]
```

## 3 · Iterate populations with fractional reference charges

Neutral references produce the original Hirshfeld assignment. To iterate, take $`k=\lfloor q_A\rfloor`$, $`x=q_A-k`$ and form a mixture of **densities**,

```math
p_A(q_A)=(1-x)p_A^{(k)}+x p_A^{(k+1)} .
```

Its integral is $`Z_A-q_A`$. For $`q_A=-0.3`$ this means 30% anion and 70% neutral. Our three-state implementation uses the equivalent distance from zero. It rejects an ion outside the library. Small negative spline undershoots are set to zero and a common floor of $10^{-100}$ prevents undefined tail ratios. No density is renormalized after the integration.

Start all sites at zero even for the cation. Each update forms all weights from the previous vector. Monitor $`\max_A|q_A^{j+1}-q_A^j|`$. A stationary vector tests the fixed point, while convergence of the integration grid requires a separate experiment.

```python
def stock_weights(table,q):
    """table[atom, charge+1, point] for integer charges -1, 0 and +1."""
    q = np.asarray(q,float)
    if np.any(abs(q)>1) or table.shape[:2]!=(len(q),3):
        raise ValueError("Extend the ionic library, do not clip charges")
    i = np.arange(len(q))
    u = np.abs(q[:,None])
    pro = (1-u)*table[:,1]+u*table[i,1+np.sign(q).astype(int)]
    if np.any(pro<0):
        raise ValueError("Negative reference density")
    pro = pro+1.e-100
    return pro/pro.sum(axis=0)

def stock_iteration(Z,mass,table,tol=1e-8,limit=150):
    """Undamped Hirshfeld-I. mass[g] is quadrature weight times density."""
    q = np.zeros(len(Z))
    history = [q.copy()]
    for _ in range(limit):
        new = Z-stock_weights(table,q)@mass
        history.append(new.copy())
        if np.max(abs(new-q))<tol:
            return np.array(history)
        q = new
    raise RuntimeError("Stockholder charges did not converge")

results = {}
for name,f in systems.items():
    m = f.mol
    for nr in (50,90):
        xyz,v,rho = molecular_grid(f,nr)
        table = table_at(m,xyz)
        hist = stock_iteration(m.atom_charges(),v*rho,table)
        w = stock_weights(table,hist[-1])
        check(w.sum(axis=0),1.)
        check(hist[-1].sum()-m.charge,m.nelectron-v@rho)
        check(hist[-1][2:],hist[-1][-1],1e-6)
        print(name,nr,"electrons, iterations",v@rho,len(hist)-1)
        print("original",hist[1],"iterative",hist[-1])
        if nr==50:
            coarse = hist[-1]
        else:
            check(hist[-1].sum(),m.charge,2e-6)
            check(hist[-1],coarse,6e-5)
            check(hist[-1],m.atom_charges()-w@(v*rho),2e-8)
            results[name] = hist
```

```text
Formaldehyde 50 electrons, iterations 15.999999095938186 47
original [ 0.1618734 -0.2700288  0.0540781  0.0540781] iterative [ 0.4052224 -0.4709219  0.0328502  0.0328502]
```

```text
Formaldehyde 90 electrons, iterations 15.999999958815959 47
original [ 0.1618732 -0.2700291  0.054078   0.054078 ] iterative [ 0.4052222 -0.4709225  0.0328502  0.0328502]
Ammonium 50 electrons, iterations 10.000029643327377 66
original [0.0860134 0.2284892 0.2284892 0.2284892 0.2284892] iterative [-0.9609867  0.4902393  0.4902393  0.4902393  0.4902393]
```

```text
Ammonium 90 electrons, iterations 10.000000679690082 66
original [0.0860314 0.228492  0.228492  0.228492  0.228492 ] iterative [-0.9609456  0.4902362  0.4902362  0.4902362  0.4902362]
```

## 4 · Compare the same calculation in HORTON-Part

These targets came from HORTON-Part 1.2.0 with the **same** input densities, radial samples and fine molecular quadrature. A stock database would test a different physical choice. We use 90 radial and 590 angular nodes per atom without pruning, omitting zero quadrature weights and points beyond 40 bohr from the origin. The coarse run uses 50 and 302.

The optional adapter runs in a separate environment with HORTON-Part 1.2.0, SciPy 1.16.3 and PySCF 2.15.0. Its default molecular-grid change metric attempts to integrate radial arrays on the larger molecular grid. Override only the stopping metric with the maximum charge change, tightened to $10^{-9}$ e. The package performs its own spline evaluation, population integration and iterative update. The stored targets let the ordinary notebook test the result without installing HORTON-Part.

```python
def horton_check(f,xyz,v,rho):
    from grid import Grid,OneDGrid
    from horton_part import HirshfeldIWPart
    from horton_part.core.proatomdb import ProAtomRecord,ProAtomDB
    from pyscf.data.elements import charge
    import logging
    dr = np.gradient(radial)
    dr[[0,-1]] *= .5
    radial_grid = OneDGrid(radial,dr)
    library = ProAtomDB([ProAtomRecord(charge(s),q,E,radial_grid,y)
                         for (s,q),(E,y) in records.items() if not (s=="H" and q==1)])
    m = f.mol
    Z = m.atom_charges().astype(int)
    logger = logging.getLogger("partition")
    logger.setLevel(logging.ERROR)
    class ChargeStop(HirshfeldIWPart):
        def compute_change(self,new,old):
            return np.max(abs(new-old))
    part = ChargeStop(m.atom_coords(),Z,Z.astype(float),Grid(xyz,v),rho,library,
                          grid_type=3,threshold=1e-9,maxiter=200,logger=logger)
    part.do_partitioning()
    return part["charges"]


targets = {"Formaldehyde":[.40522221,-.47092247,.03285015,.03285015],
           "Ammonium":[-.96094566]+[.49023625]*4}
for name,h in results.items():
    check(h[-1],targets[name],2e-6)
    print(name,"max discrepancy / e",max(abs(h[-1]-targets[name])))
    # Optional in the reference environment
    # f = systems[name]
    # print(horton_check(f,*molecular_grid(f,90)))
```

```text
Formaldehyde max discrepancy / e 1.8774447996250387e-08
Ammonium max discrepancy / e 2.205980276226427e-08
```

## 5 · Watch the stockholder boundary move

Plot all weights on the line from C to O or from N to one chosen H. Other atoms can own density on that line. The first update uses neutral pro-atoms. The right panel marks the output of the selected update and compares it with the eventual solution. In ammonium the hydrogens lose electrons and their pro-atoms shrink. The consequent transfer of weight to nitrogen reverses its initial charge sign.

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

def stock_view(system="Ammonium",iteration=15):
    h = results[system]
    m = systems[system].mol
    R = m.atom_coords()
    u = np.linspace(-.5,1.5,401)
    line = R[0]+u[:,None]*(R[1]-R[0])
    j = min(iteration,len(h)-1)
    w = stock_weights(table_at(m,line),h[j-1])
    fig,(a,b) = plt.subplots(1,2,figsize=(9.9,3.7),layout="constrained")
    labels = [m.atom_symbol(i)+str(i) for i in range(2)]
    a.stackplot(u,w[0],w[1],w[2:].sum(axis=0),colors=[teal,ink,gold],
                labels=labels+["Other H"],alpha=.88)
    for x in (0,1):
        a.axvline(x,color="white",ls=":")
    a.set(ylim=(0,1),xlim=(-.5,1.5),xlabel="Fraction of bond length",ylabel="Weight",
          title=f"{system}   ·   update {j}")
    a.legend(loc="lower center",ncol=3,fontsize=8)
    for k,c in enumerate([teal,ink]):
        b.plot(np.arange(1,len(h)),h[1:,k],color=c,label=labels[k])
        b.scatter(j,h[j,k],color=coral,zorder=4)
    b.axhline(0,color="0.7",lw=.8)
    b.set(title=f"{labels[0]} charge   ·   {h[j,0]:+.4f} e",xlabel="Update",ylabel="Charge / e")
    b.legend(frameon=False)
    show(fig)
stock_view()
```

![Atomic stockholder weights along a bond and convergence of the charge iteration](figures/38-stockholder-atoms-1.png)

Compare the first and fortieth updates. Check whether the bond midpoint belongs equally to its two endpoints.

```python
_ = widgets.interact(stock_view,system=list(systems),iteration=(1,45))
```

**Exercise.** Replace the ionic library with a second diffuse basis using only s and p functions. Hold the molecular grid and orbitals fixed first. Then change the molecule too. Which change dominates the ammonium nitrogen charge? If a charge leaves the tabulated interval, document the missing ion before extending the model.

**References.** [Hirshfeld, 1977](https://doi.org/10.1007/BF00549096), [Bultinck et al., 2007](https://doi.org/10.1063/1.2715563), [HORTON-Part source](https://github.com/LISA-partitioning-method/horton-part) and [PySCF grid construction](https://pyscf.org/_modules/pyscf/dft/gen_grid.html).

[37 · Mulliken and Löwdin populations](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/37-mulliken-and-lowdin.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [39 · ESP fits and restrained charges](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/07-real-space-analysis-and-bonding/39-restrained-esp-charges.md)
