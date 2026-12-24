# 59 · Experimental data and uncertainty

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/59-experimental-uncertainty.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/59-experimental-uncertainty.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/59-experimental-uncertainty.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [23 · From sticks to measured spectra](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/23-spectral-lineshapes.md) · [28 · From shielding to chemical shift](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/05-magnetic-response/28-chemical-shifts.md) · [50 · Enthalpy, entropy, heat capacity and free energy](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/50-thermochemistry.md) · [58 · Basis and model convergence by property](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md)

**Does scaling harmonic frequencies improve gas heat capacities?** A correction that helps both water and ammonia can spoil the result for acetone. Construct the observations, fit without seeing the test molecule and quantify how much a three-molecule comparison can support.

We use thermochemical evaluations from the NIST Chemistry WebBook. Some entries summarize many measurements, some incorporate statistical thermodynamics, and some are smooth fits. Four temperatures from a single evaluation do not constitute four independent experiments. The distinction determines how to split and resample the data.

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
models = {'H2O': {'atoms': [['O', [-0.0008046184852841271, -0.0001149454978963746, 5.588059534634809]],
                   ['H', [0.01139377607268129, 0.0016276822960977235, 3.7998806584467215]],
                   ['H', [1.7090616157667717, 0.24415165939525793, 6.051122244615055]]],
         'masses': [15.999, 1.008, 1.008],
         'freq': [1775.654796068019, 4113.408408139214, 4211.723880365119],
         'sigma': 2},
 'NH3': {'atoms': [['N', [4.9891908441020964e-15, 2.662408618620628e-15, 0.015155867621495052]],
                   ['H', [1.7554485528350263, -1.3313614718196112e-15, -0.7231478832085638]],
                   ['H', [-0.8777242764175072, 1.5202630417917793, -0.7231478832085458]],
                   ['H', [-0.8777242764175233, -1.520263041791769, -0.7231478832085366]]],
         'masses': [14.007, 1.008, 1.008, 1.008],
         'freq': [1197.1823548557745,
                  1797.7403028363021,
                  1797.7403048083072,
                  3673.5580679026725,
                  3793.766408121773,
                  3793.76640851756],
         'sigma': 3},
 'Acetone': {'atoms': [['C', [-2.4381241608793762, -0.09144764380766732, -0.22231163240410456]],
                       ['C', [0.026990879690752586, 0.3130569430942678, 1.1652649308332437]],
                       ['O', [0.07731381897870976, 0.8967356964246873, 3.3378355461518288]],
                       ['C', [2.425023687322613, -0.06050100177644784, -0.3432700982057629]],
                       ['H', [-2.569557995194192, 1.197141895553902, -1.8304340832616828]],
                       ['H', [-4.015233763913554, 0.23095169852815842, 1.055708646654431]],
                       ['H', [-2.5276799761518673, -2.014713294626848, -0.9685183875608568]],
                       ['H', [2.5018243459493004, -1.9827056859347545, -1.0936208565241796]],
                       ['H', [4.0594883691604675, 0.28232897581147276, 0.8548720853842693]],
                       ['H', [2.45995479503563, 1.229152416730928, -1.9555261699617457]]],
             'masses': [12.011, 12.011, 15.999, 12.011, 1.008, 1.008, 1.008, 1.008, 1.008, 1.008],
             'freq': [45.7365046818753,
                      155.24029353078174,
                      402.53607905612546,
                      530.9813456147538,
                      575.7991657129521,
                      847.9113577795034,
                      952.8969739354134,
                      967.0960942130432,
                      1169.2293771285015,
                      1217.0399145245558,
                      1335.3417560581374,
                      1497.363778557689,
                      1516.3361006384523,
                      1556.3838471372474,
                      1564.8940304885773,
                      1565.3489097510112,
                      1587.2731428298082,
                      2008.530899101561,
                      3179.931423451846,
                      3187.490956788966,
                      3247.2281295956604,
                      3255.759519863258,
                      3305.1849088922663,
                      3306.5959110424833],
             'sigma': 2}}

for n,m in models.items():
    print(n,len(m["freq"]),"modes",m["sigma"],"rotational symmetry number")
    assert min(m["freq"])>0 and len(m["freq"])==3*len(m["atoms"])-6
```

```text
H2O 3 modes 2 rotational symmetry number
NH3 6 modes 3 rotational symmetry number
Acetone 24 modes 2 rotational symmetry number
```

## 1 · Match the observable before subtracting numbers

Use ideal-gas molar $`C_p`$ at 500, 600, 700 and 800 K in J mol⁻¹ K⁻¹ with a one-bar standard state. Water and ammonia use the Chase tables via the Shomate fit. With $`t=T/(1000\,\mathrm K)`$,

```math
C_p^\circ(T)=A+Bt+Ct^2+Dt^3+E/t^2 .
```

The fitted intervals begin at 500 K for water and 298 K for ammonia. For acetone take Chao's recommended rows at the actual temperatures. We do no interpolation. Use the gas tables for [water](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7732185&Units=SI&Mask=1), [ammonia](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7664417&Units=SI&Mask=1) and [acetone](https://webbook.nist.gov/cgi/cbook.cgi?ID=C67641&Units=SI&Mask=1). For example water at 500 K has $t=0.5$. The last term contributes $4E$ and the full value is 35.2184.

We join on chemical identity and temperature after enforcing phase, quantity, units, pressure convention and averaging. An individual optimized conformer cannot stand in for a thermal population. Each evaluation contributes one number per molecule and temperature. The code deliberately rejects even a second row with a new conformer label. Aggregate a theoretical ensemble before the join. Missing uncertainty stays missing.

```python
temps = np.array([500,600,700,800])
coeff = {"H2O":[30.09200,6.832514,6.793435,-2.534480,.082139],
         "NH3":[19.99563,49.77119,-15.37599,1.921168,.189174]}
def target(name,T):
    if name=="Acetone":
        return {500:108.08,600:122.20,700:134.43,800:145.00}[T]
    low,high = (500,1700) if name=="H2O" else (298,1400)
    if not low<=T<=high:
        raise ValueError("Outside fit range")
    t = T/1000
    return np.dot(coeff[name],[1.,t,t*t,t**3,t**-2])

conditions = dict(phase="ideal gas",unit="J mol^-1 K^-1",p=100000,
                  average="thermal",assignment="whole molecule",quantity="Cp")
def records():
    return [dict(**conditions,name=n,T=int(T),value=float(target(n,T)),
                 source="Chao 1986" if n=="Acetone" else "Chase 1998",
                 uncertainty=None) for n in models for T in temps]

def align(rows):
    table = {}
    for r in rows:
        key = r["name"],r["T"]
        if any(r[k]!=v for k,v in conditions.items()) or key in table:
            raise ValueError("Incompatible or duplicate observation")
        if not r["source"] or not np.isfinite(r["value"]):
            raise ValueError("Missing provenance or value")
        table[key] = r["value"]
    if set(table)!={(n,T) for n in models for T in temps}:
        raise ValueError("Check identities and temperatures")
    return np.array([[table[n,T] for T in temps] for n in models])

observed = align(records())
print("Molecules in row order",list(models))
print(observed)
for edit in [dict(phase="liquid"),dict(T=490),dict(unit="cal mol^-1 K^-1"),
             dict(assignment="unresolved"),dict(average="equilibrium geometry"),{}]:
    rows = records()
    if edit:
        rows[0].update(edit)
    else:
        rows.append(dict(rows[0],conformer=2))
    try:
        align(rows)
    except ValueError:
        continue
    raise AssertionError("Incompatible pair accepted")


check(observed[0,0],35.21836175,1.e-7)
```

```text
Molecules in row order ['H2O', 'NH3', 'Acetone']
[[ 35.2183617  36.3178612  37.5018469  38.736498 ]
 [ 42.0340695  45.2634432  48.3462579  51.2511708]
 [108.08      122.2       134.43      145.       ]]
```

## 2 · Reconstruct the prediction

The embedded RHF/cc-pVDZ stationary points have coordinates in bohr, masses in u and projected harmonic wavenumbers in cm⁻¹. The [water and ammonia calculation](https://github.com/Dilawars9/molecular-properties/blob/main/tools/gas_structures.py) and [acetone driver](https://github.com/Dilawars9/molecular-properties/blob/main/tools/acetone_modes.py) compute gradients and Hessians. The acetone BFGS optimizer reported loss of precision. Its final gradient norm was $`5.23\times10^{-7}`$ hartree/bohr and all 24 projected modes were positive. Retain the structure under the explicit $10^{-6}$ gradient criterion and flag the softest mode for scrutiny.

For one oscillator let $`x=hc f\tilde\nu/(k_BT)`$ with trial multiplier $f$. For wavenumbers in cm⁻¹ multiply by 100 before using SI constants. Summing the geometric series gives $q=e^{-x/2}/(1-e^{-x})$. Log differentiation yields

```math
U_{\mathrm{vib}}=RT\sum_k x_k\left(\frac12+\frac{1}{e^{x_k}-1}\right).
```

Since $`Tx_k`$ is constant, only the occupation derivative contributes to $`C_p`$. Each nonlinear molecule adds $3R/2$ each from translation and rotation, plus $R$ from $pV$.

```math
C_p=4R+R\sum_k\left(\frac{x_ke^{-x_k/2}}{1-e^{-x_k}}\right)^2 .
```

The bracket tends to one for a soft mode and zero at high frequency. This explains why a scale change affects different molecules unevenly. The log partition functions also give entropy. The high-temperature rotor has a factor $`1/\sigma`$ from equivalent orientations. It shifts entropy by $`-R\ln\sigma`$ and drops out of heat capacity. We use symmetry numbers 2, 3 and 2 and ignore nuclear spin weights throughout.

```python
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

def parameters(item):
    mass = np.array(item["masses"])
    R = np.array([x for _,x in item["atoms"]])
    moments,B = inertia_constants(R,mass)
    return mass,B,np.array(item["freq"]),item["sigma"]


from scipy.constants import R
for n,item in models.items():
    mass,B,wn,sigma = parameters(item)
    p = gas_thermo(mass,B,wn,sigma,600,1.e5)
    q = gas_thermo(mass,B,wn,1,600,1.e5)
    check(p["S"]-q["S"],-R*np.log(sigma))
    check(p["Cp"],q["Cp"])
    print(n,p["Cp"],"classical limit",R*(4+len(wn)))
```

```text
H2O 35.529674235587805 classical limit 58.20123832707267
NH3 42.13200096233413 classical limit 83.1446261815324
Acetone 121.74373674219527 classical limit 232.8049533082907
```

## 3 · Hold out a molecule, including every temperature

Compare an unscaled model with a fixed trial factor of 0.90. This factor is an illustrative intervention. Separately fit $f$ by minimizing the mean squared heat-capacity residual over two molecules and predict the entire third curve.

```math
f_{-g}=\arg\min_{0.75\le f\le1.10}
\frac{1}{8}\sum_{m\ne g}\sum_T [C_{p,m}(T;f)-y_{mT}]^2 .
```

The objective weights each of eight training points equally because all three grids are balanced. A random row split would let the model see the other temperatures of its test species. The model uses a single scale across stretches, bends and torsions. There is no physical reason for that approximation to transfer perfectly.

```python
from scipy.optimize import minimize_scalar
params = {n:parameters(m) for n,m in models.items()}
def predict(name,T,scale=1.):
    mass,B,wn,sigma = params[name]
    return gas_thermo(mass,B,wn*scale,sigma,T,1.e5)

def panel(scale):
    return np.array([[predict(n,T,scale)["Cp"] for T in temps] for n in models])

raw = panel(1.)
trial = panel(.90)
held = np.empty_like(raw)
def training_loss(scale,train):
    return np.mean((panel(scale)[train]-observed[train])**2)
for i,n in enumerate(models):
    train = np.arange(len(models))!=i
    fit = minimize_scalar(training_loss,args=(train,),bounds=(.75,1.1),method="bounded")
    assert fit.success
    held[i] = panel(fit.x)[i]
    print("Omitted",n,"factor",fit.x,"held-out residuals",held[i]-observed[i])

for name in models:
    dH = (predict(name,600.01)["H"]-predict(name,599.99)["H"])/.02
    check(dH,predict(name,600)["Cp"],1.e-6)
    print(name,"lowest mode",min(params[name][2]))
for model in [raw,trial,held]:
    print("MAE by molecule",abs(model-observed).mean(axis=1))
```

```text
Omitted H2O factor 0.9873948953294759 held-out residuals [-0.5626504 -0.7134828 -0.8824889 -1.0636573]
Omitted NH3 factor 0.9951712333525129 held-out residuals [-2.7366543 -3.0470329 -3.2575488 -3.3943845]
Omitted Acetone factor 0.8535825689579472 held-out residuals [11.755149  12.2964946 12.5697575 12.6923422]
H2O lowest mode 1775.654796068019
NH3 lowest mode 1197.1823548557745
Acetone lowest mode 45.7365046818753
MAE by molecule [0.8879826 3.1975408 0.3146615]
MAE by molecule [0.158924  1.1881258 8.0879141]
MAE by molecule [ 0.8055699  3.1089051 12.3284358]
```

When acetone is withheld the fitted factor is about 0.854. Its held-out mean absolute error rises to about 12.33 J mol⁻¹ K⁻¹, against 0.31 unscaled. A 45.7 cm⁻¹ mode, internal rotations and many stretches distinguish acetone from the small hydrides. Agreement before scaling could reflect cancellation. Replacing the torsions requires the corresponding rotor partition functions and removal of the original modes as in Chapter 51.

## 4 · Separate reported uncertainty from model error

Use a second check at 298.15 K, away from the fit panel. The WebBook gives one-bar standard gas entropies for water and ammonia (Cox, Wagman et al.) and an ideal-gas heat capacity for acetone (Chao). The three quoted ± values are preserved as published. Their coverage conventions need independent verification before use as standard deviations. Display absolute residuals in the original units. Never pool $S$ and $`C_p`$ just because their dimensions coincide.

For a residual $e=P-Y$ the variance, when known, is $`u_P^2+u_Y^2-2\mathrm{Cov}(P,Y)`$. A table's quoted uncertainty supplies neither uncertainty of the model nor covariance. For two methods sharing the same data, $`(P_A-Y)-(P_B-Y)=P_A-P_B`$ cancels the reference in a signed difference. Absolute errors retain dependence on $Y$ and must be paired.

```python
checks = [("H2O","S",188.835,.010),("NH3","S",192.77,.05),("Acetone","Cp",75.02,.11)]
for n,prop,value,quoted in checks:
    pred = predict(n,298.15)[prop]
    print(n,prop,"reference",value,"±",quoted,"prediction",round(pred,4),
          "absolute error",round(abs(pred-value),4))
```

```text
H2O S reference 188.835 ± 0.01 prediction 188.3469 absolute error 0.4881
NH3 S reference 192.77 ± 0.05 prediction 192.1259 absolute error 0.6441
Acetone Cp reference 75.02 ± 0.11 prediction 74.9823 absolute error 0.0377
```

## 5 · How much can three groups tell us?

Average absolute errors over the four temperatures *within* each molecule. For the two fixed models define $`d_m=\mathrm{MAE}_{0.90,m}-\mathrm{MAE}_{1,m}`$. Sample three molecule indices with replacement and apply the same indices to both models. This preserves the paired comparison and correlations across temperature. Take the middle 95% of resampled means. With three species we can enumerate all $3^3$ ordered resamples to check the simulation. Use the inverse empirical CDF on the 27 equiprobable values. Linear interpolation between order statistics would shift the endpoints in this very small distribution.

A negative difference favors scaling. This empirical interval describes sensitivity to resampling the observed groups. There are too few independently selected species for a population accuracy claim. The fitted folds share training molecules, so we keep their residuals descriptive and resample only the two fixed models.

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

from itertools import product
a,b = [abs(x-observed).mean(axis=1) for x in (trial,raw)]
estimate,interval = paired_interval(a,b)
exact = [(a-b)[list(ids)].mean() for ids in product(range(3),repeat=3)]
check(estimate,np.mean(exact))
check(interval,np.quantile(exact,[.025,.975],method="inverted_cdf"))
print("Scaled minus raw",a-b,"mean",estimate,"percentile range",interval)
```

```text
Scaled minus raw [-0.7290586 -2.0094151  7.7732526] mean 1.678259634069392 percentile range [-2.0094151  7.7732526]
```

## 6 · Inspect a matched observation

The estimate is about +1.68 with a percentile range from −2.01 to +7.77 J mol⁻¹ K⁻¹. Two species improve and one deteriorates sharply. The sign of the average depends on which species we draw. The vertical line selects a temperature from an actual reference row.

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

def data_view(name="Acetone",T=700):
    i,j = list(models).index(name),list(temps).index(T)
    fig,(x,y) = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    x.plot(temps,observed[i],"ko",label="Evaluated",zorder=5)
    for arr,label,color in zip([raw,trial,held],["Unscaled","Fixed 0.90","Held out"],[ink,teal,coral]):
        x.plot(temps,arr[i],color=color,label=label)
        y.plot(temps,arr[i]-observed[i],"o-",color=color)
    for ax in (x,y):
        ax.axvline(T,ls=":",color=gold)
        ax.set(xticks=temps,xlabel="Temperature / K")
    x.set(title=name+"   ·   Gas heat capacity",ylabel="Cp / J mol⁻¹ K⁻¹")
    y.axhline(0,color=ink,lw=.8)
    y.set(title="Prediction minus evaluation",ylabel="Residual / J mol⁻¹ K⁻¹")
    x.legend(frameon=False,fontsize=8)
    show(fig)
    print(name,T,"K, evaluated",observed[i,j],"held-out prediction",held[i,j])
data_view()
```

![Gas heat capacities and signed errors of two vibrational models](figures/59-experimental-uncertainty-1.png)

```text
Acetone 700 K, evaluated 134.43 held-out prediction 146.9997574508955
```

Compare ammonia at 600 K with acetone at the same temperature. Which conclusion would change if only the hydrides were published?

```python
_ = widgets.interact(data_view,name=["Acetone","NH3","H2O"],T=list(map(int,temps)))
```

## 7 · Reproduce and extend

Review the [NIST WebBook](https://webbook.nist.gov/chemistry/) citations linked in Section 1, including Chao's 1986 ideal-gas evaluation and the 1998 NIST–JANAF tables. See [Pernot and Savin on paired benchmarking](https://doi.org/10.1063/5.0006202) and [PySCF harmonic analysis](https://pyscf.org/_modules/pyscf/hessian/thermo.html).

**Research exercise.** Add alcohols and ketones with explicit evaluation ranges. Hold out one entire chemical family and refit the remaining groups. If resampling the fitted procedure, repeat training inside every resample and keep test identities outside training. Record the data source as an additional grouping variable whenever several curves derive from a common fit.

[58 · Basis and model convergence by property](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/58-basis-and-model-convergence.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [60 · A reproducible property benchmark](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/10-correlated-properties-and-research-validation/60-property-benchmark.md)
