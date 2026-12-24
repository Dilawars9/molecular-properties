# 60 · A reproducible property benchmark

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/60-property-benchmark.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/60-property-benchmark.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [22 · Raman activities and polarization](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/22-raman-activities.md) · [43 · Transition moments and oscillator strengths](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/43-transition-moments.md) · [52 · Solvation and standard states](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) · [59 · Experimental data and uncertainty](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md)

**Can a second program reconstruct your result from the published inputs?** Assemble a seven-molecule benchmark of signed dipoles and static polarizabilities. For each prediction compare two implementations in PySCF with an independently generated Psi4 reference. Track failed jobs, inspect a worst case and replay its field sweep.

This is a test of numerical reproducibility at specified RHF models. Experimental accuracy requires the separate comparison in Chapter 59. Both programs can agree while missing correlation, nuclear motion and environmental effects.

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
molecules = {'H2O': [['O', [0.0, 0.0, 0.0]],
         ['H', [1.43023555128, 0.0, 1.10740668411]],
         ['H', [-1.43023555128, 0.0, 1.10740668411]]],
 'CO2': [['C', [0.0, 0.0, 0.0]],
         ['O', [0.0, 0.0, -2.1920823045]],
         ['O', [0.0, 0.0, 2.1920823045]]],
 'H2CO': [['C', [0.0, 0.0, 0.0]],
          ['O', [0.0, 0.0, 2.28278915847]],
          ['H', [1.77634255709, 0.0, -1.10360005675]],
          ['H', [-1.77634255709, 0.0, -1.10360005675]]],
 'HF': [['F', [0.0, 0.0, 0.0]], ['H', [0.0, 0.0, 1.73287885623]]],
 'NH3': [['N', [0.0, 0.0, 0.0]],
         ['H', [1.77634255709, 0.0, -0.71809592733]],
         ['H', [-0.88817127855, 1.53835778026, -0.71809592733]],
         ['H', [-0.88817127855, -1.53835778026, -0.71809592733]]],
 'HCN': [['H', [0.0, 0.0, -2.01255832266]],
         ['C', [0.0, 0.0, 0.0]],
         ['N', [0.0, 0.0, 2.17885422162]]],
 'N2': [['N', [0.0, 0.0, -1.03745964239]], ['N', [0.0, 0.0, 1.03745964239]]]}

def reference(name,basis):
    m = gto.M(atom=molecules[name],charge=-1 if name=="F-" else 0,
              unit="Bohr",basis=basis,verbose=0)
    f = portable(scf.RHF(m)).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
    if not f.converged:
        raise RuntimeError("Reference SCF failed")
    return f


from scipy import constants as c
debye = c.physical_constants["atomic unit of electric dipole moment"][0]*c.c*1.e21

def field_scf(f,z):
    """Return a new RHF solution and the physical total energy, including nuclei."""
    m = f.mol
    rz = m.intor("int1e_r")[2]
    trial = portable(scf.RHF(m))
    h = f.get_hcore()+z*rz
    trial.get_hcore = lambda *args: h
    trial.conv_tol,trial.conv_tol_grad = 1.e-13,1.e-9
    trial.kernel(dm0=f.make_rdm1())
    if not trial.converged:
        raise RuntimeError("Field SCF failed")
    return trial,trial.e_tot-z*(m.atom_charges()@m.atom_coords()[:,2])


development = ["H2O","CO2","H2CO"]
holdout = ["HF","NH3","HCN","N2"]
bases = ["cc-pvdz","aug-cc-pvdz"]
limits = np.array([2.e-6,2.e-5])
assert set(development).isdisjoint(holdout)
assert set(development+holdout)==set(molecules)
print("Threads",lib.num_threads(),"maximum absolute deviations / au",limits)
```

```text
Threads 1 maximum absolute deviations / au [0.000002 0.00002 ]
```

## 1 · Freeze the question

Use neutral closed shells at fixed Cartesian geometries in bohr. Keep the supplied orientation and origin. Use spherical Gaussian functions, all electrons, ordinary Coulomb and exchange, no density fitting, no implicit solvent and no geometry relaxation. For each basis report $`\mu_z`$ in $`e a_0`$ and $`\alpha_{zz}`$ in atomic units. A rotation can leave the scalar mean polarizability unchanged while moving a different diagonal entry into the score.

Water tests a polar bond angle. CO₂ has zero permanent dipole by inversion even though its longitudinal response is large. Formaldehyde has a signed carbonyl component. Set tolerances and step sizes before scoring the other four molecules. Hold out both basis rows of each together. The answers are embedded for offline teaching. For a genuinely blind extension, have a second researcher withhold new reference values until the calculation settings and predictions are frozen.

## 2 · Two routes, one sign convention

Take the static energy expansion in a physical field $s$,

```math
E(s)=E_0-\mu_z s-\frac12\alpha_{zz}s^2-\frac16\beta_{zzz}s^3-\frac1{24}\gamma_{zzzz}s^4+\cdots .
```

**Analytic route.** Construct the spin-summed AO density $`D=2C_o C_o^T`$. HF stationarity removes first-order orbital terms in the energy derivative. The second derivative still depends on the occupied–virtual rotations $U$. With $`d_{ia}=\langle i|z|a\rangle`$ and the static singlet Hessian $K=A+B$,

```math
\mu_z=\sum_A Z_A R_{Az}-\mathrm{Tr}(Dz),\qquad
K U=-d,\qquad \alpha_{zz}=-4d^TU .
```

The factor four comes from spin and differentiation of both orbital factors. Construct the matrices from MO integrals and solve all directions. Test tensor symmetry before extracting component 2.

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

def pair_vectors(occupied, virtual, operators):
    """One column per real AO operator, flattened in i,a order."""
    block = np.einsum("pi,xpq,qa->iax",occupied,operators,virtual,optimize=True)
    return block.reshape(-1,len(operators))

def optical_blocks(mf):
    """All-electron real singlet TDHF matrices and position pairs, index i*nv+a."""
    from pyscf import ao2mo, scf
    if not isinstance(mf,scf.hf.RHF) or hasattr(mf,"xc") or mf.mol.has_ecp():
        raise ValueError("Use a real all-electron RHF reference")
    O,V,gaps = orbital_space(mf)
    no,nv = gaps.shape
    J = ao2mo.general(mf.mol,(O,V,O,V),compact=False).reshape(no,nv,no,nv)
    K = ao2mo.general(mf.mol,(O,O,V,V),compact=False).reshape(no,no,nv,nv)
    n = gaps.size
    A = np.diag(gaps.ravel())+(2*J-K.transpose(0,2,1,3)).reshape(n,n)
    B = (2*J-J.transpose(2,1,0,3)).reshape(n,n)
    return A,B,pair_vectors(O,V,mf.mol.intor("int1e_r",comp=3))

def rhf_response(mf):
    """First-order occupied orbital rotations per physical field component, ia by xyz."""
    A,B,d = optical_blocks(mf)
    K = A+B
    np.linalg.cholesky(K)
    return np.linalg.solve(K,-d),d
```

**Energy route.** Rebuild the density under each of four fields, adding $s z$ to the electronic core and subtracting the nuclear term from the total energy. The two odd terms survive subtraction, while adding both energies removes them.

```math
M_h=\frac{E(-h)-E(h)}{2h}=\mu_z+\frac{\beta_{zzz}h^2}{6}+O(h^4),
```

```math
A_h=-\frac{E(h)+E(-h)-2E(0)}{h^2}
=\alpha_{zz}+\frac{\gamma_{zzzz}h^2}{12}+O(h^4).
```

Use $`(4Q_{h/2}-Q_h)/3`$ to cancel both quadratic biases. A quartic polynomial with known coefficients must give exactly the target up to rounding. For energies with independent absolute errors bounded by $`\delta`$, a worst-case bound on the unextrapolated curvature error is $`4\delta/h^2`$. Halving the step amplifies that bound fourfold. This is why we keep the two raw estimates as well as the extrapolation.

```python
def axial_stencil(energies,h):
    """Energy order 0, +h, -h, +h/2, -h/2 for a physical field in atomic units."""
    e = np.asarray(energies,float)
    if e.shape!=(5,) or not np.isfinite(e).all() or not np.isfinite(h) or h<=0:
        raise ValueError("Require five finite energies and a positive step")
    def pair(p,m,t):
        return np.array([(m-p)/(2*t),-((p-e[0])+(m-e[0]))/t**2])
    wide = pair(e[1],e[2],h)
    fine = pair(e[3],e[4],h/2)
    return np.array([wide,fine,(4*fine-wide)/3])

t = np.array([0,.02,-.02,.01,-.01])
test = -8.-.7*t-3*t*t+8*t**3-50*t**4
check(axial_stencil(test,.02)[-1],[.7,6.])
```

## 3 · Where the references came from

[The independent driver](https://github.com/Dilawars9/molecular-properties/blob/main/tools/panel_psi4.py) ran Psi4 1.11 in C1 symmetry with conventional PK integrals, no translation or reorientation and one thread. It reads [the same atom lists](https://github.com/Dilawars9/molecular-properties/blob/main/benchmarks/panel/inputs.json). The [archive](https://github.com/Dilawars9/molecular-properties/blob/main/benchmarks/panel/psi4.json) contains the five energies, five dipoles, steps and elapsed times for each row. No Psi4 installation is required to use this notebook.

The positive program parameter $t$ in this Psi4 perturbation corresponds to physical field $-t$. If $p(t)$ denotes its reported dipole, the physical derivative is $[p(-h)-p(h)]/(2h)$. Extrapolate as above. The driver independently checks that the zero-field expectation equals the energy slope with the corresponding sign and that the dipole derivative equals the negative energy curvature. The two embedded columns are the expectation and extrapolated dipole derivative.

```python
psi4_values = {'CO2/aug-cc-pvdz': [4.907185768843192e-13, 23.64787912456312],
 'CO2/cc-pvdz': [-9.769962616701378e-15, 20.09746294023029],
 'H2CO/aug-cc-pvdz': [-1.1284560806764432, 21.39778983791274],
 'H2CO/cc-pvdz': [-1.0621849562303893, 18.226739749492182],
 'H2O/aug-cc-pvdz': [0.7863968475860637, 8.048476724751248],
 'H2O/cc-pvdz': [0.8090905070649117, 5.08538953627972],
 'HCN/aug-cc-pvdz': [-1.2963711237424054, 22.376309919071247],
 'HCN/cc-pvdz': [-1.2353577013080734, 20.02688407268316],
 'HF/aug-cc-pvdz': [0.7597625954579963, 5.58741040813356],
 'HF/cc-pvdz': [0.7670222721015126, 4.018120694552689],
 'N2/aug-cc-pvdz': [-6.479261571712414e-13, 14.879025469268262],
 'N2/cc-pvdz': [-1.5298873279334657e-13, 13.632777328723217],
 'NH3/aug-cc-pvdz': [-0.6363240609089373, 12.895120593086135],
 'NH3/cc-pvdz': [-0.6629913093048145, 6.345586608141478]}

assert set(psi4_values)=={n+"/"+b for n in molecules for b in bases}
for name in ["CO2","N2"]:
    for basis in bases:
        check(psi4_values[name+"/"+basis][0],0.,1.e-8)
print("Development references / au")
for name in development:
    print(name,[psi4_values[name+"/"+b] for b in bases])
```

```text
Development references / au
H2O [[0.8090905070649117, 5.08538953627972], [0.7863968475860637, 8.048476724751248]]
CO2 [[-9.769962616701378e-15, 20.09746294023029], [4.907185768843192e-13, 23.64787912456312]]
H2CO [[-1.0621849562303893, 18.226739749492182], [-1.1284560806764432, 21.39778983791274]]
```

## 4 · Require complete coverage

The first timing includes building the molecule, zero-field RHF and coupled response. The second is incremental time for the four field SCFs from the same density. Record cycles in order $0,+h,-h,+h/2,-h/2$. One dense Hessian requires $`8(n_on_v)^2`$ bytes in double precision. This is a lower bound on simultaneous array storage. It excludes other matrices, integrals and Python overhead.

Keep exceptions and tolerance failures with their molecule and basis. Require all six development and all eight test rows. A method that fails on a difficult molecule could otherwise improve its apparent mean error by losing that row.

```python
from time import perf_counter
def run_case(name,basis,h=.001):
    start = perf_counter()
    f = reference(name,basis)
    m = f.mol
    mu = m.atom_charges()@m.atom_coords()[:,2]-np.sum(f.make_rdm1()*m.intor("int1e_r")[2])
    U,d = rhf_response(f)
    alpha = -4*d.T@U
    check(alpha,alpha.T)
    analytic = np.array([mu,alpha[2,2]])
    mid = perf_counter()
    energies = [float(f.e_tot)]
    cycles = [f.cycles]
    for t in (h,-h,h/2,-h/2):
        trial,E = field_scf(f,t)
        energies.append(float(E))
        cycles.append(trial.cycles)
    route = axial_stencil(energies,h)
    n = len(U)
    return dict(analytic=analytic,field=route[-1],path=route,energies=energies,
                step=h,seconds=np.array([mid-start,perf_counter()-mid]),
                cycles=cycles,nao=m.nao,hessian_bytes=8*n*n)

def batch(names):
    data,failures = {},{}
    for name in names:
        for basis in bases:
            key = name+"/"+basis
            try:
                row = run_case(name,basis)
                for route in ("analytic","field"):
                    delta = row[route]-psi4_values[key]
                    if not np.all(abs(delta)<=limits):
                        raise ArithmeticError(f"{route} outside tolerance {delta}")
                data[key] = row
                print(key,row["analytic"],"cycles",row["cycles"],
                      "seconds",row["seconds"].round(3),"K bytes",row["hessian_bytes"])
            except Exception as exc:
                failures[key] = (type(exc).__name__,str(exc))
    print("Coverage",len(data),"/",2*len(names),"failures",failures)
    if failures:
        raise RuntimeError(f"Incomplete panel {failures}")
    return data

results = batch(development)
results.update(batch(holdout))
```

```text
H2O/cc-pvdz [0.8090905 5.0853895] cycles [11, 14, 14, 20, 20] seconds [0.107 0.06 ] K bytes 72200
```

```text
H2O/aug-cc-pvdz [0.7863969 8.0484767] cycles [14, 17, 18, 21, 25] seconds [0.084 0.168] K bytes 259200
```

```text
CO2/cc-pvdz [-0.        20.0974625] cycles [11, 26, 21, 24, 26] seconds [0.155 0.273] K bytes 930248
```

```text
CO2/aug-cc-pvdz [ 0.        23.6478789] cycles [12, 16, 30, 26, 29] seconds [0.498 1.18 ] K bytes 3256352
```

```text
H2CO/cc-pvdz [-1.062185  18.2267398] cycles [16, 29, 23, 25, 21] seconds [0.117 0.196] K bytes 460800
```

```text
H2CO/aug-cc-pvdz [-1.1284561 21.3977899] cycles [14, 32, 28, 22, 25] seconds [0.367 0.918] K bytes 1605632
Coverage 6 / 6 failures {}
HF/cc-pvdz [0.7670223 4.0181207] cycles [11, 12, 12, 10, 10] seconds [0.033 0.039] K bytes 39200
```

```text
HF/aug-cc-pvdz [0.7597626 5.5874104] cycles [12, 16, 16, 16, 18] seconds [0.048 0.097] K bytes 145800
NH3/cc-pvdz [-0.6629913  6.3455866] cycles [11, 12, 13, 17, 16] seconds [0.052 0.076] K bytes 115200
```

```text
NH3/aug-cc-pvdz [-0.6363241 12.8951206] cycles [15, 24, 24, 21, 21] seconds [0.155 0.343] K bytes 405000
```

```text
HCN/cc-pvdz [-1.2353577 20.0268841] cycles [12, 19, 18, 23, 23] seconds [0.083 0.137] K bytes 264992
```

```text
HCN/aug-cc-pvdz [-1.2963711 22.3763099] cycles [13, 20, 23, 20, 21] seconds [0.268 0.472] K bytes 903168
N2/cc-pvdz [-0.        13.6327773] cycles [10, 16, 24, 12, 12] seconds [0.049 0.087] K bytes 172872
```

```text
N2/aug-cc-pvdz [ 0.        14.8790257] cycles [11, 17, 18, 16, 18] seconds [0.125 0.245] K bytes 596232
Coverage 8 / 8 failures {}
```

## 5 · Compare like with like

At fixed basis, property and route define $`e_m=P_m-R_m`$. Report mean signed error, mean absolute error and largest absolute deviation. Never divide by the tiny permanent dipole of a centrosymmetric molecule. Never average a dipole with a polarizability. For each basis and property also resample the **paired** absolute errors across the four test molecules. The two routes share the reference and use the same structures.

```math
\Delta=\frac{1}{4}\sum_{m=1}^4
\left(|e_m^{\mathrm{field}}|-|e_m^{\mathrm{analytic}}|\right).
```

The percentile range describes sensitivity to the selected molecules. It excludes unknown systematic errors shared by both electronic models. Reporting it at this panel size is a diagnostic exercise.

```python
def paired_interval(first,second,draws=10000,seed=59):
    """Equal-weight paired group means and bootstrap percentiles, first minus second."""
    a,b = np.asarray(first,float),np.asarray(second,float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or draws<1:
        raise ValueError("Supply at least two matched groups and positive draws")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Resolve missing groups before resampling")
    diff = a-b
    samples = np.random.default_rng(seed).integers(len(diff),size=(draws,len(diff)))
    return diff.mean(),np.quantile(diff[samples].mean(axis=1),[.025,.975])

def errors(i,basis,route):
    keys = [n+"/"+basis for n in holdout]
    return np.array([results[k][route][i]-psi4_values[k][i] for k in keys])

for i,prop in enumerate(["mu","alpha"]):
    for basis in bases:
        for route in ["field","analytic"]:
            e = errors(i,basis,route)
            print(prop,basis,route,"bias, MAE, max / au",
                  *(f"{x:.3e}" for x in [e.mean(),abs(e).mean(),abs(e).max()]))
        diff,span = paired_interval(abs(errors(i,basis,"field")),
                                    abs(errors(i,basis,"analytic")),seed=60)
        print("Paired MAE difference and range / au",*(f"{x:.3e}" for x in [diff,*span]))
```

```text
mu cc-pvdz field bias, MAE, max / au 8.468e-11 2.488e-10 5.673e-10
mu cc-pvdz analytic bias, MAE, max / au 1.071e-09 1.071e-09 2.951e-09
Paired MAE difference and range / au -8.218e-10 -1.972e-09 7.016e-11
mu aug-cc-pvdz field bias, MAE, max / au -7.353e-11 2.318e-10 4.567e-10
mu aug-cc-pvdz analytic bias, MAE, max / au -2.610e-10 2.657e-09 5.836e-09
Paired MAE difference and range / au -2.425e-09 -4.359e-09 -4.919e-10
alpha cc-pvdz field bias, MAE, max / au 7.634e-08 5.099e-07 8.671e-07
alpha cc-pvdz analytic bias, MAE, max / au -7.612e-10 7.874e-09 1.727e-08
Paired MAE difference and range / au 5.020e-07 2.063e-07 7.706e-07
alpha aug-cc-pvdz field bias, MAE, max / au 9.155e-07 1.071e-06 2.307e-06
alpha aug-cc-pvdz analytic bias, MAE, max / au 7.750e-08 7.750e-08 2.709e-07
Paired MAE difference and range / au 9.930e-07 1.527e-08 1.971e-06
```

## 6 · Investigate the largest residual

The left panel uses signed errors to preserve direction. The right panel always inspects the energy route for the molecule selected by the largest absolute error on the left. Inspect whether step halving reduces the discrepancy, then compare the extrapolation and analytic result against the independent reference. Near zero the largest numerical residual can change with the linear algebra library.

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

def panel_view(prop="alpha",basis="aug-cc-pvdz",route="field"):
    i = ["mu","alpha"].index(prop)
    e = errors(i,basis,route)
    worst = holdout[np.argmax(abs(e))]
    key = worst+"/"+basis
    row = results[key]
    delta = np.r_[row["path"][:,i],row["analytic"][i]]-psi4_values[key][i]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.7,3.8),layout="constrained")
    a.bar(holdout,e,color=[coral if n==worst else teal for n in holdout])
    a.set(title=prop+"   ·   "+route+"   ·   "+basis,ylabel="Calculation minus Psi4 / au")
    b.bar(["h","h/2","Extrap.","Analytic"],delta,color=[ink,ink,gold,teal])
    b.set(title=worst+"   ·   Step test",ylabel="Calculation minus Psi4 / au")
    for ax in (a,b):
        ax.axhline(0,color=ink,lw=.7)
        ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
        ax.title.set_y(1.08)
    show(fig)
    print(key,"reference",psi4_values[key][i],"SCF cycles",row["cycles"])
    print("Field order 0, +h, -h, +h/2, -h/2",row["energies"])
panel_view()
```

![Held-out deviations by molecule and field convergence for the largest residual](figures/60-property-benchmark-1.png)

```text
HCN/aug-cc-pvdz reference 22.376309919071247 SCF cycles [13, 20, 23, 20, 21]
Field order 0, +h, -h, +h/2, -h/2 [-92.88749264156323, -92.88620746026736, -92.88880019927826, -92.88684725324613, -92.88814362396506]
```

Select the analytic dipole and compare the signs of HF and HCN in the supplied frames. Both molecules have their hydrogen end toward the positive dipole direction, yet the coordinate axes place hydrogen on opposite sides. A sign change in only one implementation is a reason to inspect rotation and the nuclear field term.

```python
_ = widgets.interact(panel_view,prop=["alpha","mu"],basis=bases[::-1],route=["field","analytic"])
```

Repeat the worst augmented field curvature from a new zero-field calculation. A replay tolerance is an engineering choice, separate from the tolerance to a second program.

```python
name = holdout[np.argmax(abs(errors(1,bases[1],"field")))]
key = name+"/"+bases[1]
repeat = run_case(name,bases[1])
check(repeat["energies"],results[key]["energies"],2.e-11)
check(repeat["field"],results[key]["field"],2.e-5)
print("Replayed",key,"AO count",repeat["nao"],"field pair",repeat["field"])
```

```text
Replayed HCN/aug-cc-pvdz AO count 55 field pair [-1.2963711 22.3763122]
```

## 7 · What the benchmark licenses you to say

There are 28 property targets, each checked twice. The 16 held-out targets come from only four chemical identities. Conventional RHF agreement to the stated tolerances validates these numerical implementations on this panel. A claim about accuracy in solution, excited states or a chemical family beyond these inputs would require a different experiment.

**Optional solvent challenge.** Reopen [Chapter 52](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/52-solvation-and-standard-states.md) and recompute the methanol surface-charge energy with two cavity resolutions. Freeze the dielectric, radii, geometry and standard states. Compare the same cavity discretization against the library energy before comparing a transfer free energy with experiment. Keep both solvent metrics outside the gas-phase scores.

Read [Smith et al. on Psi4](https://doi.org/10.1063/5.0006002), the [PySCF RHF implementation](https://pyscf.org/_modules/pyscf/scf/hf.html), [Pernot and Savin on performance comparisons](https://doi.org/10.1063/5.0006202) and the [independent replay instructions](https://github.com/Dilawars9/molecular-properties/tree/main/benchmarks/panel). For a new benchmark publish geometries, software versions, units, timing scope, exclusions, failures and full-precision intermediates alongside plots.

[59 · Experimental data and uncertainty](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
