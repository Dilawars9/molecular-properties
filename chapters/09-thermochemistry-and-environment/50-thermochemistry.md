# 50 · Enthalpy, entropy, heat capacity and free energy

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/50-thermochemistry.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/50-thermochemistry.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [49 · Molecular partition functions](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/49-partition-functions.md)

Does a bound electronic structure imply favorable association in the gas phase? Build a balance sheet for one water molecule donating a hydrogen bond to ammonia. We will differentiate the log partition function, check each species against PySCF and follow the sign of the reaction free energy with temperature.

## 1 · Specify a reaction and its reference

Consider $`\mathrm{H_2O(g)+NH_3(g)\rightleftharpoons H_2O\cdots NH_3(g)}`$. Take the coefficient vector $`\nu=(-1,-1,+1)`$ in that order. A positive coefficient forms a product, and $`\Delta\nu=-1`$. Choose an ideal-gas standard pressure of one bar, including for the weak complex.

Below are stationary geometries in bohr, average masses in u, RHF/cc-pVDZ energies in hartree and unscaled wavenumbers in inverse centimetres. [Regenerate them here](https://github.com/Dilawars9/molecular-properties/blob/main/tools/gas_structures.py). The complex includes all fifteen internal modes. Its optimizer reported precision loss near the minimum. The final Cartesian gradient norm is below $`3\times10^{-7}`$ hartree per bohr and the projected curvatures are positive. We will test the sensitivity to the softest coordinate explicitly.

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
gas = {
    "H2O": dict(sigma=2,energy=-76.027053512765,
        atoms=[
            ("O",[-0.00080461849, -0.0001149455, 5.58805953463]),
            ("H",[0.01139377607, 0.0016276823, 3.79988065845]),
            ("H",[1.70906161577, 0.2441516594, 6.05112224462]),
        ],masses=[15.999, 1.008, 1.008],
        freq=[1775.6547961, 4113.4084081, 4211.7238804]),
    "NH3": dict(sigma=3,energy=-56.195731543457,
        atoms=[
            ("N",[0.0, 0.0, 0.01515586762]),
            ("H",[1.75544855284, -0.0, -0.72314788321]),
            ("H",[-0.87772427642, 1.52026304179, -0.72314788321]),
            ("H",[-0.87772427642, -1.52026304179, -0.72314788321]),
        ],masses=[14.007, 1.008, 1.008, 1.008],
        freq=[1197.1823549, 1797.7403028, 1797.7403048, 3673.5580679, 3793.7664081, 3793.7664085]),
    "complex": dict(sigma=1,energy=-132.232976809104,
        atoms=[
            ("N",[0.07771574083, 0.00377875428, -0.09129548052]),
            ("H",[1.74050924877, 0.02730142372, -1.01878881561]),
            ("H",[-0.91447637589, 1.49722230974, -0.73343039903]),
            ("H",[-0.84777866863, -1.54890842904, -0.69111101422]),
            ("O",[-0.03213636109, 0.08199338129, 5.71244221997]),
            ("H",[0.00787090499, 0.05785479406, 3.91185697186]),
            ("H",[1.6879462841, 0.12642216228, 6.19510117439]),
        ],masses=[14.007, 1.008, 1.008, 1.008, 15.999, 1.008, 1.008],
        freq=[18.8508694, 155.3793535, 168.7446742, 175.8075781, 410.8252518, 642.9888603, 1218.0717314, 1790.9921921, 1793.1599208, 1814.7848914, 3678.2740606, 3800.3055767, 3800.4541872, 4020.0036926, 4178.2607999]),
}


def inertia_constants(coords,masses):
    """Principal moments in u bohr² and finite-axis rotational constants in GHz."""
    from scipy import constants as c
    m = np.asarray(masses)
    R = np.asarray(coords)-np.average(coords,axis=0,weights=m)
    second = R.T@(m[:,None]*R)
    moments = np.linalg.eigvalsh(np.trace(second)*np.eye(3)-second)
    valid = moments>max(moments)*1e-10
    factor = c.h/(8*np.pi**2*c.atomic_mass*c.physical_constants["Bohr radius"][0]**2)
    B = np.full(3,np.nan)
    B[valid] = factor/moments[valid]*1e-9
    return moments,B

def parameters(item):
    mass = np.array(item["masses"])
    R = np.array([x for _,x in item["atoms"]])
    moments,B = inertia_constants(R,mass)
    return mass,B,np.array(item["freq"]),item["sigma"]


from scipy import constants as c
Eh = c.physical_constants["Hartree energy"][0]*c.N_A
nu = np.array([-1.,-1.,1.])
args = {name:parameters(item) for name,item in gas.items()}
electronic = Eh*np.array([item["energy"] for item in gas.values()])
print("electronic binding / kJ mol⁻¹",nu@electronic/1000)
for name,(m,B,wn,sigma) in args.items():
    print(name,"modes",len(wn),"lowest / cm⁻¹",wn.min(),"symmetry",sigma)
check(nu@np.array([a[0].sum() for a in args.values()]),0.)
```

```text
electronic binding / kJ mol⁻¹ -26.75844351738691
H2O modes 3 lowest / cm⁻¹ 1775.6547961 symmetry 2
NH3 modes 6 lowest / cm⁻¹ 1197.1823549 symmetry 3
complex modes 15 lowest / cm⁻¹ 18.8508694 symmetry 1
```

## 2 · Differentiate the right potential

Let $`L=\sum_i\ln q_i`$ use Chapter 49's molecular factors with $`V/N=k_BT/p`$. Use molar energies throughout this chapter. At fixed pressure the chemical potential is

```math
G=E_{\rm el}+E_{\rm ZP}-RTL,\qquad
S=-\left(\frac{\partial G}{\partial T}\right)_p
=R(L+TL'),\qquad
H=G+TS=E_{\rm el}+E_{\rm ZP}+RT^2L'.
```

Here $L'$ is a pressure-fixed derivative. The translational factor is proportional to $T^{5/2}/p$, and the rotational factor to $T^{d/2}$ for $d$ active axes. Thus their enthalpies are $5RT/2$ and $dRT/2$. If we had differentiated the fixed-volume canonical sum we would instead have obtained internal energy. The ideal gas has $H-U=RT$ per mole.

For a harmonic mode define $`x=\theta/T`$, $n=1/(e^x-1)$ and $`L_i=-\ln(1-e^{-x})`$. Since $`dL_i/dx=-n`$ and $dx/dT=-x/T$,

```math
TL_i'=xn,\quad H_i=R\theta(1/2+n),\quad
S_i=R[xn-\ln(1-e^{-x})].
```

Differentiating $n$ gives $dn/dx=-n(1+n)$. The vibrational heat capacity is therefore

```math
C_{p,i}=Rx^2 n(1+n)=R\left[\frac{xe^{-x/2}}{1-e^{-x}}\right]^2 .
```

It approaches $R$ as $x$ tends to zero. The vibrational contribution to $`C_v`$ is identical. Translation accounts for the entire $`C_p-C_v=R`$ difference in this model. Keep electronic multiplicity fixed. Zero-point energy has zero temperature derivative.

```python
def gas_logs(masses,B,wn,sigma,T,p,degeneracy=1):
    """Single-particle log factors, excluding electronic energy and ZPE. SI, u, GHz and cm^-1."""
    from scipy import constants as c
    masses,B,wn = map(np.asarray,(masses,B,wn))
    if min(T,p,sigma,degeneracy)<=0 or np.any(masses<=0) or np.any(wn<=0):
        raise ValueError("Use positive T, pressure, masses, counts and frequencies")
    active = B[np.isfinite(B)]
    axes = len(active)
    if axes not in (2,3) or len(wn)!=3*len(masses)-3-axes or np.any(active<=0):
        raise ValueError("Check rotational axes and vibrational mode count")
    length = c.h/np.sqrt(2*np.pi*masses.sum()*c.atomic_mass*c.k*T)
    translation = np.log(c.k*T/(p*length**3))
    theta = c.h*active*1.e9/c.k
    rotation = .5*np.log(T/theta).sum()-np.log(sigma)
    if axes==3:
        rotation += .5*np.log(np.pi)
    x = c.h*c.c*100*wn/(c.k*T)
    vibration = -np.log(-np.expm1(-x)).sum()
    return np.array([translation,rotation,vibration,np.log(degeneracy)])

def gas_thermo(masses,B,wn,sigma,T,p,degeneracy=1):
    """Molar thermal terms in J and K relative to electronic energy, with ZPE."""
    from scipy import constants as c
    logs = gas_logs(masses,B,wn,sigma,T,p,degeneracy)
    x = c.h*c.c*100*np.asarray(wn)/(c.k*T)
    d = np.isfinite(B).sum()
    denom = -np.expm1(-x)
    zpe = c.R*T*x.sum()/2
    vib = (x*np.exp(-x)/denom).sum()
    enthalpy = c.R*T*(2.5+d/2+vib)+zpe
    entropy = c.R*(logs.sum()+2.5+d/2+vib)
    cp = c.R*(2.5+d/2+np.sum((x*np.exp(-x/2)/denom)**2))
    return dict(ZPE=zpe,U=enthalpy-c.R*T,H=enthalpy,S=entropy,G=enthalpy-T*entropy,
                Cv=cp-c.R,Cp=cp)

T0,p0 = 298.15,1.e5
for name,par in args.items():
    values = gas_thermo(*par,T0,p0)
    print(name,"H correction / kJ mol⁻¹",values["H"]/1000,
          "S and Cp / J mol⁻¹ K⁻¹",values["S"],values["Cp"])
    check(values["Cp"]-values["Cv"],c.R)
    check(values["H"]-values["U"],c.R*T0)
    check(values["G"],values["H"]-T0*values["S"])
    for h in [.1,.02]:
        plus,minus = [gas_thermo(*par,T0+d,p0) for d in (h,-h)]
        check((plus["H"]-minus["H"])/(2*h),values["Cp"],2e-6)
        check((minus["G"]-plus["G"])/(2*h),values["S"],3e-6)
```

```text
H2O H correction / kJ mol⁻¹ 70.33598739132844 S and Cp / J mol⁻¹ K⁻¹ 188.34694636646768 33.3738680450921
NH3 H correction / kJ mol⁻¹ 105.99044323234047 S and Cp / J mol⁻¹ K⁻¹ 192.1258764697949 34.336602929203224
complex H correction / kJ mol⁻¹ 183.8112753482247 S and Cp / J mol⁻¹ K⁻¹ 308.9535586667901 76.32819223194672
```

## 3 · Audit units against PySCF

The `thermo` routine expects frequencies in the units returned as `freq_au` by its harmonic analysis. Its mass metric uses atomic mass units. A Hessian eigenvalue is in hartree per u per bohr squared. Convert its square root to cycles per second with

```math
f_{\rm Hz}=\frac{\sqrt{\lambda}}{2\pi}
\sqrt{\frac{E_h}{m_u a_0^2}} .
```

Invert this relation before passing the measured-in-code wavenumbers. Feeding a wavenumber directly would freeze most modes. We provide the electronic energy and molecule explicitly so the two calculations use the same inputs. This comparison tests thermodynamic assembly. The separate numerical derivatives test the functional relationships.

```python
from pyscf.hessian import thermo
nist = thermo.nist
scale = np.sqrt(nist.HARTREE2J/(nist.ATOMIC_MASS*nist.BOHR_SI**2))/(2*np.pi)
for name,item in gas.items():
    m = gto.M(atom=item["atoms"],unit="Bohr",basis="cc-pvdz",verbose=0)
    model = scf.RHF(m)
    model.e_tot = item["energy"]
    freq = np.array(item["freq"])*100*nist.LIGHT_SPEED_SI/scale
    ref = thermo.thermo(model,freq,temperature=T0,pressure=p0)
    check(ref["sym_number"][0],item["sigma"])
    values = gas_thermo(*args[name],T0,p0)
    residual = {}
    for key in ("H","G","S","Cp","Cv"):
        base = item["energy"] if key in ("H","G") else 0.
        residual[key] = values[key]-(ref[key+"_tot"][0]-base)*Eh
        check(residual[key],0.,.08 if key in ("H","G") else .0003)
    print(name,"differences in J/mol or J/mol/K",np.array(list(residual.values())))
```

```text
H2O differences in J/mol or J/mol/K [ 0.0032149 -0.018647   0.0000733  0.0000113  0.0000085]
NH3 differences in J/mol or J/mol/K [ 0.0032697 -0.0190589  0.0000749  0.0000129  0.0000102]
complex differences in J/mol or J/mol/K [ 0.0073267 -0.0306389  0.0001273  0.0000308  0.0000281]
```

## 4 · Build the molar reaction ledger

Apply $`\nu^\mathsf{T}`$ separately to each column. The thermal enthalpy column below excludes both electronic and zero-point terms. The sum of the four columns must equal the independently contracted total Gibbs energies. Direct subtraction of the large electronic numbers is safe with the stored precision. Rounding each species to a few decimals of hartree first would be disastrous.

The dimensionless equilibrium constant is $`K_p=\exp[-\Delta G^\circ/(RT)]`$. For actual partial pressures, $`\Delta G=\Delta G^\circ+RT\ln Q`$ with $`Q=\prod_i(p_i/p^\circ)^{\nu_i}`$. Changing only the chosen reference pressure adds $`\Delta\nu RT\ln(p_2^\circ/p_1^\circ)`$ to the standard reaction energy. The quotient changes by exactly the opposite amount in energy units.

```python
def ledger(T,p,minimum=None):
    rows = []
    for m,B,wn,sigma in args.values():
        if minimum is not None:
            wn = np.maximum(wn,minimum)
        rows.append(gas_thermo(m,B,wn,sigma,T,p))
    col = lambda key: np.array([r[key] for r in rows])
    terms = nu@np.column_stack([electronic,col("ZPE"),col("H")-col("ZPE"),-T*col("S")])
    check(terms.sum(),nu@(electronic+col("G")),2.e-6)
    return terms/1000
parts = ledger(T0,p0)
print("ΔE, ΔZPE, ΔH thermal, −TΔS / kJ mol⁻¹",parts)
print("ΔG° / kJ mol⁻¹",parts.sum(),"Kp",np.exp(-1000*parts.sum()/(c.R*T0)))
partial = np.array([2000.,3500.,30.])
def actual(p):
    return ledger(T0,p).sum()+c.R*T0/1000*(nu@np.log(partial/p))
check(actual(p0),actual(5*p0))
print("ΔG at chosen partial pressures / kJ mol⁻¹",actual(p0))
for cutoff in [20,50,100]:
    print("frequency floor / cm⁻¹",cutoff,"ΔG° / kJ mol⁻¹",ledger(T0,p0,cutoff).sum())
```

```text
ΔE, ΔZPE, ΔH thermal, −TΔS / kJ mol⁻¹ [-26.7584435   9.0459378  -1.5610931  21.3234686]
ΔG° / kJ mol⁻¹ 2.049869819297083 Kp 0.4373995631989278
ΔG at chosen partial pressures / kJ mol⁻¹ -0.050545167876837827
frequency floor / cm⁻¹ 20 ΔG° / kJ mol⁻¹ 2.1966651049985444
frequency floor / cm⁻¹ 50 ΔG° / kJ mol⁻¹ 4.47315881313655
frequency floor / cm⁻¹ 100 ΔG° / kJ mol⁻¹ 6.209437287523798
```

## 5 · What drives association?

The complex gains six intermolecular vibrational coordinates relative to the two monomers. The loss of relative free translation costs entropy. Soft intermolecular modes partly compensate it, and treating a shallow angular motion as an unbounded harmonic coordinate can exaggerate this compensation. In the small $x$ limit, $`S_i/R`$ approaches $`1-\ln x`$. A vanishing frequency gives a divergent entropy.

The dashed curve replaces each frequency below 100 inverse centimetres everywhere in the oscillator model, including ZPE. This is a sensitivity test. In the next chapter we replace one whole coordinate by a periodic Hamiltonian.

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

def thermal_view(temperature=300,bar=1.):
    p = bar*1e5
    parts = ledger(temperature,p)
    grid = np.linspace(150,650,101)
    fig,(a,b) = plt.subplots(1,2,figsize=(9.3,3.6),layout="constrained")
    vals = np.r_[parts,parts.sum()]
    a.bar(["ΔE","ΔZPE","Thermal","−TΔS","ΔG°"],vals,
          color=[teal,teal,teal,coral,ink])
    a.set(title=f"Association at {temperature} K",ylabel="kJ mol⁻¹")
    for cutoff,color,label,style in [(None,ink,"Harmonic","-"),(100,coral,"100 cm⁻¹ floor","--")]:
        b.plot(grid,[ledger(t,p,cutoff).sum() for t in grid],style,label=label,color=color)
    for ax in (a,b):
        ax.axhline(0,color="#8395a0",lw=.8)
    b.axvline(temperature,color=gold,ls=":")
    b.set(title=f"Reference pressure {bar:g} bar",xlabel="Temperature / K",ylabel="ΔG° / kJ mol⁻¹")
    b.legend(frameon=False)
    show(fig)
thermal_view()
```

![Energy contributions and Gibbs energy of gas-phase water–ammonia association](figures/50-thermochemistry-1.png)

Try changing the reference pressure by a factor of ten. Predict the direction of the change from $`\Delta\nu`$ before moving the control. The molecular binding energy should stay fixed.

```python
_ = widgets.interact(thermal_view,temperature=(150,650,10),bar=(.5,10.,.5))
```

**Research exercise.** Separate the monomer distortion energy from the frozen-geometry interaction energy. Repeat with ghost functions to estimate basis-set superposition error. RHF omits dispersion correlation and the finite basis can artificially stabilize the complex. Numerical agreement between thermochemistry routines does not validate the electronic binding energy.

- [PySCF thermochemistry source](https://pyscf.org/_modules/pyscf/hessian/thermo.html) · Follow `harmonic_analysis`, `rotational_symmetry_number` and the per-component sums in `thermo`.
- [ASE ideal gas implementation](https://docs.ase-lib.org/_modules/ase/thermochemistry.html) · Compare treatment of potential energy, pressure and imaginary modes.
- [Boys and Bernardi (1970)](https://doi.org/10.1080/00268977000101561) · Basis sharing in molecular interaction energies.

[49 · Molecular partition functions](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [51 · Conformers, low modes and hindered rotors](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/51-hindered-rotors.md)
