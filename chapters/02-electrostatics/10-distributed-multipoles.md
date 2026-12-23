# 10 · Distributed multipoles

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/10-distributed-multipoles.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/10-distributed-multipoles.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/10-distributed-multipoles.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [08 · Quadrupoles and the origin of higher moments](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/08-higher-moments.md) · [09 · Electrostatic potential and electric field](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/09-potential-and-field.md)

**If atomic charges and dipoles reproduce the total charge and molecular dipole, do they reproduce the potential?** Partition the same electron density in three different ways. Test water and benzene on exterior points that never entered the partition. Benzene is a particularly demanding control because zero monopole and dipole leave its quadrupole exposed.

## 1 · Generate a common density for every partition

Use the familiar water geometry. Benzene is a regular hexagon in the xy plane with a C–C side of 1.397 Å and a radial C–H bond of 1.080 Å. We use RHF/6-31G for benzene to keep a full quadrature and many exact probes accessible on a CPU. The water calculation uses cc-pVDZ. Compare partitions **within** each model.

Let $`b_g=w_g n(x_g)`$ be the population carried by grid node g. The quadrature weight $`w_g`$ includes the grid generator's own atom-centered integration partition. We separately define a **chemical analysis** weight for each site after building the molecular grid.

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
```

```text
PySCF 2.15.0 NumPy 2.5.5 SciPy 1.18.1
```

```python
from pyscf import dft
def water(angle=104.5, length=.9572):
    s = length*np.sin(np.deg2rad(angle/2))
    c = length*np.cos(np.deg2rad(angle/2))
    return [("O",(0.,0.,0.)), ("H",(s,0.,c)), ("H",(-s,0.,c))]

def closed(atoms, basis="cc-pvdz", charge=0):
    mol = gto.M(atom=atoms, unit="Angstrom", basis=basis, charge=charge, verbose=0)
    mf = scf.RHF(mol)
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

def dipole(mol, D, origin=(0., 0., 0.)):
    """Return nuclear and electronic vectors separately in e bohr."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("An origin has three Cartesian coordinates in bohr")
    with mol.with_common_orig(origin):
        r = mol.intor("int1e_r", comp=3)
    return mol.atom_charges() @ (mol.atom_coords()-origin), -expectation(D, r)

ring = np.arange(6)*np.pi/3
benzene = [(label,(r*np.cos(t),r*np.sin(t),0.))
           for label,r in [("C",1.397),("H",2.477)] for t in ring]
models = {"H₂O":closed(water()), "C₆H₆":closed(benzene,"6-31g")}

def populations(mf,level=3):
    grid = dft.gen_grid.Grids(mf.mol)
    grid.level = level
    grid.build()
    b = np.empty(len(grid.weights))
    keep = mf.mo_occ>0
    for start in range(0,len(b),2048):
        sl = slice(start,start+2048)
        values = dft.numint.eval_ao(mf.mol,grid.coords[sl])@mf.mo_coeff[:,keep]
        b[sl] = grid.weights[sl]*(abs(values)**2@mf.mo_occ[keep])
    return grid.coords,b

samples = {k:populations(mf,4 if k=='C₆H₆' else 3) for k,mf in models.items()}
for k,(x,b) in samples.items():
    print(k,"nodes",len(b),"population",b.sum(),"residual",b.sum()-models[k].mol.nelectron)
```

```text
H₂O nodes 33704 population 10.000000168959382 residual 1.6895938159677826e-07
C₆H₆ nodes 265896 population 42.00000030541479 residual 3.054147867942447e-07
```

## 2 · Assign each electron fractionally

Choose positive inverse length $`\kappa`$ in inverse bohr. Our simple geometric partition shares density according to distance to a nucleus. For a point equidistant from two sites their relative weights are equal irrespective of element.

```math
s_A(x)=e^{-\kappa |x-R_A|},\qquad
W_A(x)=\frac{s_A(x)}{\sum_B s_B(x)},\qquad \sum_A W_A(x)=1.
```

Subtract the smallest distance on each row before exponentiating. The resulting common factor cancels and prevents all scores underflowing far from the molecule. The functions are continuous everywhere and smooth away from nuclear cusps. As $`\kappa`$ approaches zero each site receives nearly the same share. For very large values most nodes go to their nearest center.

Give the nucleus at $`R_A`$ entirely to site A. Its local dipole about that point is zero. The electronic dipole carries a minus sign. The rearranged expression in the last line avoids a large grid by site by component array in the moment contraction.

```math
\begin{aligned}
N_A&=\sum_g b_g W_A(x_g),\quad q_A=Z_A-N_A,\\[0pt]
p_A&=-\sum_g b_g W_A(x_g)(x_g-R_A)\\[0pt]
&=N_A R_A-\sum_g b_g W_A(x_g)x_g.
\end{aligned}
```

This is a teaching partition. Hirshfeld weights use reference atom densities. Stone's distributed multipole analysis (DMA) has its own prescription for assigning multipole contributions. The following numbers are specific to the exponential weights.

```python
def smooth_sites(R, Z, points, electrons, decay, amplitudes=None):
    """Split quadrature populations using normalized exponential distance weights."""
    R, Z = np.asarray(R), np.asarray(Z)
    x, n = np.asarray(points), np.asarray(electrons)
    if R.shape != (Z.size,3) or x.shape != (n.size,3) or n.ndim != 1 or Z.ndim != 1:
        raise ValueError("Supply site and grid positions and one weight per row")
    if decay <= 0 or not np.isfinite(decay):
        raise ValueError("Positive inverse length required")
    distance = np.linalg.norm(x[:,None,:]-R[None,:,:], axis=2)
    scores = np.exp(-decay*(distance-distance.min(axis=1, keepdims=True)))
    if amplitudes is not None:
        a = np.asarray(amplitudes)
        if a.shape != Z.shape or np.any(a <= 0) or not np.isfinite(a).all():
            raise ValueError("Use positive finite amplitudes, one per site")
        scores *= a
    W = scores / scores.sum(axis=1, keepdims=True)
    populations = n @ W
    q = Z-populations
    local = populations[:,None]*R - (W*n[:,None]).T @ x
    return q, local

decays = (.5,1.5,4.)
sites = {}
for name,mf in models.items():
    m = mf.mol
    X,b = samples[name]
    for k in decays:
        q,p = smooth_sites(m.atom_coords(),m.atom_charges(),X,b,k)
        sites[name,k] = q,p
        print(name,k,"first site q, local dipole",q[0],p[0])
print("Water rows [q, px, py, pz]\n", np.column_stack(sites["H₂O",1.5]))
```

```text
H₂O 0.5 first site q, local dipole 3.6186007903124464 [ 0.        0.       -0.138677]
H₂O 1.5 first site q, local dipole 2.0000001474202413 [-0.         0.         0.5437321]
H₂O 4.0 first site q, local dipole 0.9155433518929108 [ 0.        -0.         1.0786472]
C₆H₆ 0.5 first site q, local dipole 1.5776856462274589 [ 4.8421393  0.        -0.       ]
C₆H₆ 1.5 first site q, local dipole 0.8506919300655191 [1.0190438 0.        0.       ]
```

```text
C₆H₆ 4.0 first site q, local dipole 0.5351240973390547 [ 0.5799929  0.        -0.       ]
Water rows [q, px, py, pz]
 [[ 2.0000001 -0.         0.         0.5437321]
 [-1.0000002  1.4328126 -0.         1.2400859]
 [-1.0000002 -1.4328126 -0.         1.2400859]]
```

## 3 · Derive two kinds of closure

A local first moment about $`R_A`$ must be translated to the molecular origin before summing. Substitute $`x=(x-R_A)+R_A`$ into the first moment of each site's signed charge. Then use the partition of unity.

```math
\begin{aligned}
\sum_A q_A &= \sum_A Z_A-\sum_g b_g,\\[0pt]
\sum_A(q_A R_A+p_A) &= \sum_A Z_A R_A-\sum_g b_g x_g .
\end{aligned}
```

The first check compares two sums on the **same grid**. Roundoff should dominate. A second check compares the grid result to exact AO integrals. Its error includes quadrature. Dropping the local dipoles breaks dipole closure in general. For a centrosymmetric molecule even a poor model can pass a zero-dipole test.

```python
for name,mf in models.items():
    m = mf.mol
    R,Z = m.atom_coords(),m.atom_charges()
    X,b = samples[name]
    grid_mu = Z@R-b@X
    exact_mu = sum(dipole(m,mf.make_rdm1()))
    check(grid_mu,exact_mu,5e-5)
    check(Z.sum()-b.sum(),m.charge,5e-5)
    for k in decays:
        q,p = sites[name,k]
        recovered = q@R+p.sum(axis=0)
        check(q.sum(),Z.sum()-b.sum(),1e-9)
        check(recovered,grid_mu,1e-9)
        print(name,k,"|charge-only error|, |full error| / au",
              np.linalg.norm(q@R-exact_mu),np.linalg.norm(recovered-exact_mu))
```

```text
H₂O 0.5 |charge-only error|, |full error| / au 4.816353398763485 3.4075434407476735e-07
H₂O 1.5 |charge-only error|, |full error| / au 3.02390422792762 3.4075434274249977e-07
H₂O 4.0 |charge-only error|, |full error| / au 1.82296952393726 3.407543345268497e-07
C₆H₆ 0.5 |charge-only error|, |full error| / au 2.565019057654081e-13 9.447429389840718e-13
C₆H₆ 1.5 |charge-only error|, |full error| / au 6.10713655601501e-13 1.890915318450402e-12
C₆H₆ 4.0 |charge-only error|, |full error| / au 8.643171838353334e-13 6.637245462736426e-12
```

## 4 · Project the model onto points outside the density

Let $`d_A=P-R_A`$. Expanding the Coulomb kernel about each center through local rank one gives

```math
V_{\rm sites}(P)=\sum_A\left(\frac{q_A}{|d_A|}+
                 \frac{p_A\cdot d_A}{|d_A|^3}\right).
```

Each term retains its own displacement. A collection of off-center charges can generate a nonzero molecular quadrupole even if every local quadrupole was discarded. This explains why a model of benzene with zero molecular dipole can still predict a potential.

Use a deterministic spherical distribution with near-uniform area per probe. Sample z uniformly on the unit sphere and advance azimuth by the golden angle. The exterior radius is 6 bohr for water and 9 bohr for benzene. No potential was used to fit $`q_A`$ or $`p_A`$.

```python
def site_potential(points, centers, charges, dipoles):
    """Exterior potential of point charges and dipoles at a batch of probes."""
    x = np.asarray(points)
    R, q, p = map(np.asarray, (centers, charges, dipoles))
    if x.ndim != 2 or x.shape[1] != 3 or R.shape != (q.size,3) or p.shape != R.shape or q.ndim != 1:
        raise ValueError("Use Cartesian row arrays and one charge per center")
    d = x[:,None,:]-R[None,:,:]
    r = np.linalg.norm(d,axis=2)
    if np.any(r < 1e-10):
        raise ValueError("Probe coincides with an expansion center")
    return (1/r)@q + (np.einsum("gai,ai->ga",d,p)/r**3).sum(axis=1)

def sphere(n):
    i = np.arange(n)
    z = 1-2*(i+.5)/n
    t = i*np.pi*(3-np.sqrt(5))
    h = np.sqrt(1-z*z)
    return np.c_[h*np.cos(t),h*np.sin(t),z]

def reference(mf,X):
    R,Z = mf.mol.atom_coords(),mf.mol.atom_charges()
    D = mf.make_rdm1()
    values = []
    for P in X:
        with mf.mol.with_rinv_origin(P):
            I = mf.mol.intor("int1e_rinv")
        values.append(Z@(1/np.linalg.norm(P-R,axis=1))-expectation(D,I))
    return np.array(values)

radius = {"H₂O":6.,"C₆H₆":9.}
probes = {k:r*sphere(64) for k,r in radius.items()}
truth = {k:reference(mf,probes[k]) for k,mf in models.items()}
def predict(name,k,rank):
    q,p = sites[name,k]
    return site_potential(probes[name],models[name].mol.atom_coords(),q,p*rank)

def rms(y):
    return np.sqrt(np.mean(y*y))

for name in models:
    print(name,"RMS of true potential / au",rms(truth[name]))
    for k in decays:
        for rank in [0,1]:
            err = predict(name,k,rank)-truth[name]
            print("κ, rank, RMS error, maximum absolute error",k,rank,rms(err),max(abs(err)))
```

```text
H₂O RMS of true potential / au 0.013599813087356038
κ, rank, RMS error, maximum absolute error 0.5 0 0.07938411069901734 0.13201872133636866
κ, rank, RMS error, maximum absolute error 0.5 1 0.022185284917730388 0.0642398530534686
κ, rank, RMS error, maximum absolute error 1.5 0 0.04994470204698503 0.08316820151022336
κ, rank, RMS error, maximum absolute error 1.5 1 0.0064692871501941945 0.018670747681309233
κ, rank, RMS error, maximum absolute error 4.0 0 0.03022613300386557 0.050438523301361324
κ, rank, RMS error, maximum absolute error 4.0 1 0.003249034899124168 0.006876814424247956
C₆H₆ RMS of true potential / au 0.004095697891227968
κ, rank, RMS error, maximum absolute error 0.5 0 0.04851719583273126 0.08058008506271011
κ, rank, RMS error, maximum absolute error 0.5 1 0.114983184110732 0.21587632091399167
κ, rank, RMS error, maximum absolute error 1.5 0 0.028046056690363173 0.04639837415213756
κ, rank, RMS error, maximum absolute error 1.5 1 0.009847246678253443 0.02326886572280064
κ, rank, RMS error, maximum absolute error 4.0 0 0.01916030380576095 0.031561030282347205
κ, rank, RMS error, maximum absolute error 4.0 1 0.006509165182158921 0.010571682474989706
```

## 5 · Challenge the partition

At $`\kappa=1.5`$ the equal-amplitude model assigns approximately **positive two** to oxygen in water. The neighboring hydrogens take substantial shares of the oxygen core density. A local dipole can compensate for the resulting moment error but cannot make that assignment chemically transferable. On benzene even the RMS error of the full model can exceed the RMS of the reference potential. In that case a prediction of zero would fare better on this shell.

Change just one assumption. Multiply the exponential for each site by its nuclear charge. This increases the oxygen weight relative to each hydrogen near O. Keep the same inverse length and probe set to isolate the effect. This heuristic still lacks element-specific radial densities. Treat the following as a sensitivity check. Do not select a decay parameter on these probes and then claim independent validation on them.

```python
for name,mf in models.items():
    m = mf.mol
    R,Z = m.atom_coords(),m.atom_charges()
    q,p = smooth_sites(R,Z,*samples[name],1.5,amplitudes=Z)
    oldq,oldp = sites[name,1.5]
    check(q@R+p.sum(axis=0),oldq@R+oldp.sum(axis=0),1e-9)
    new = site_potential(probes[name],R,q,p)
    print(name,"first charge before and after",oldq[0],q[0],
          "RMS errors",rms(predict(name,1.5,1)-truth[name]),rms(new-truth[name]))
```

```text
H₂O first charge before and after 2.0000001474202413 -0.7704595965970533 RMS errors 0.0064692871501941945 0.0023292472100301643
C₆H₆ first charge before and after 0.8506919300655191 -0.2457186473773909 RMS errors 0.009847246678253443 0.009240435258499631
```

### Collapse the expansion

Collapse all sites onto the origin while keeping the molecular charge and dipole. Compare with the distributed calculation. Benzene's single-center rank-one prediction should be nearly zero. Now check origin invariance of the distributed potential by translating probes and all centers by the same vector. Local dipoles remain defined relative to their own sites.

```python
for name,mf in models.items():
    R = mf.mol.atom_coords()
    q,p = sites[name,1.5]
    total = q@R+p.sum(axis=0)
    collapsed = site_potential(probes[name],np.zeros((1,3)),np.array([q.sum()]),total[None,:])
    print(name,"collapsed and distributed RMS errors",
          rms(collapsed-truth[name]),rms(predict(name,1.5,1)-truth[name]))
    shift = np.array([.6,-.4,1.1])
    check(site_potential(probes[name]+shift,R+shift,q,p),predict(name,1.5,1))
    if name=="C₆H₆":
        check(collapsed,0,1e-5)
```

```text
H₂O collapsed and distributed RMS errors 0.004081688169380116 0.0064692871501941945
C₆H₆ collapsed and distributed RMS errors 0.004095697904360465 0.009847246678253443
```

## 6 · Which sites produce the error?

Choose a molecule, decay parameter, maximum local rank and a highlighted site. On the left the colors indicate charge sign and the marker areas reflect charge magnitude. The right panel shows the residual of the entire model and the change in residual when just the highlighted site is removed. Removing it is a sensitivity experiment and typically violates charge closure.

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

def sites_view(species="H₂O",decay=1.5,rank=1,site=0):
    m = models[species].mol
    R = m.atom_coords()
    q,p = sites[species,decay]
    chosen = site if site < len(q) else 0
    j = 2 if species=="H₂O" else 1
    X = probes[species]
    err = predict(species,decay,rank)-truth[species]
    keep = np.arange(len(q))!=chosen
    removed = site_potential(X,R[keep],q[keep],rank*p[keep])-truth[species]
    fig,(a,b) = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    a.scatter(R[:,0],R[:,j],s=130+530*abs(q)/max(abs(q)),c=np.where(q>0,coral,teal))
    for i,pos in enumerate(R):
        a.text(pos[0],pos[j],str(i),ha="center",va="center",color="white",fontsize=8,weight="bold")
    a.scatter(*R[chosen,[0,j]],s=850,ec=ink,fc="none",lw=1.5)
    a.set(title=f"{species}   site {chosen} ({m.atom_symbol(chosen)})   q = {q[chosen]:+.3f} e",
          xlabel="x / bohr",ylabel=("z" if j==2 else "y")+" / bohr",aspect="equal")
    a.margins(.24)
    b.axhline(0,color=ink,lw=.6)
    b.plot(1000*removed,color=gold,lw=1,alpha=.8,label="Selected site omitted")
    b.plot(1000*err,color=teal,lw=2,label="All sites")
    b.set(title=f"All-site RMS error   {1000*rms(err):.3f} × 10⁻³ au",
          xlabel="Probe index from north to south",ylabel="Model − AO potential / 10⁻³ au")
    b.legend(frameon=False,fontsize=8)
    show(fig)
sites_view()
```

![Water site charges and potential errors with all sites and with one omitted](figures/10-distributed-multipoles-1.png)

Select rank 0 for charges alone and rank 1 to include local dipoles. Site numbers start at zero. Benzene sites 0–5 are carbons and 6–11 are hydrogens. Water has three sites, so its selector automatically shortens when you switch molecules.

```python
species_pick = widgets.Dropdown(options=list(models),description="Molecule")
site_pick = widgets.IntSlider(min=0,max=2,value=0,description="Site",continuous_update=False)
def resize(change):
    site_pick.max = models[change["new"]].mol.natm-1
species_pick.observe(resize,names="value")
_ = widgets.interact(sites_view,species=species_pick,decay=widgets.SelectionSlider(options=decays,value=1.5),
                     rank=widgets.Dropdown(options=[("Charges",0),("Add dipoles",1)],value=1),site=site_pick)
```

**Exercise with a prediction.** Double both shell radii. On a neutral polar molecule a charge-only model with a wrong molecular dipole has a leading potential error proportional to inverse radius squared. A dipole-closed model generally starts at inverse radius cubed. Check whether the RMS error ratios approach four and eight. A residual numerical monopole eventually spoils both laws. In benzene symmetry cancels the dipole even for rank zero, so an exponent change is not guaranteed.

**Source tour.** Compare [Hirshfeld's stockholder construction](https://doi.org/10.1007/BF00549096), [Stone's treatment of distributed multipoles](https://doi.org/10.1021/ct050190%2B) and [PySCF's integration grid](https://pyscf.org/_modules/pyscf/dft/gen_grid.html). For an implementation of density-based partitioning inspect [HORTON-PART](https://github.com/LISA-partitioning-method/horton-part).

[09 · Electrostatic potential and electric field](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/09-potential-and-field.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [11 · Static polarizability from finite fields](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/11-static-polarizability.md)
