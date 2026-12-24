# 48 · Franck–Condon envelopes and Duschinsky mixing

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/48-franck-condon-and-duschinsky.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/48-franck-condon-and-duschinsky.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/48-franck-condon-and-duschinsky.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [20 · Isotopes, rotations and mode tracking](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [47 · Absorption, emission and excited-state absorption](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md)

What fraction of a band sits in the 0–0 line? Start with a carbon monoxide bond that lengthens upon excitation, then allow all six vibrational coordinates of formaldehyde to mix. Compute **signed amplitudes** first. Square only after all contributions to a final state have been added.

## 1 · A displacement with a known answer

Under the Born–Oppenheimer and Condon approximations the vibronic electric dipole factorizes into a constant electronic moment and a vibrational overlap $`F_{\mathbf n}=\langle\mathbf n_e|0_g\rangle`$. The factors $`|F_{\mathbf n}|^2`$ sum to one for a complete final oscillator basis. An oscillator strength also depends on photon energy. Here we study the overlap distribution at zero temperature.

For CO use the lowest transversely bright degenerate singlet pair and the RHF ground state in 6-31G*. The [surface calculation](https://github.com/Dilawars9/molecular-properties/blob/main/tools/co_surfaces.py) minimizes each energy and uses a five-point curvature. For reduced mass $`\mu=m_Cm_O/(m_C+m_O)`$ and equilibrium distance $`r_s`$ the mass-weighted coordinate is $`q_s=\sqrt{\mu}(r-r_s)`$. Then $`q_e=q_g+K`$ with $`K=\sqrt{\mu}(r_g-r_e)`$. In atomic units $`\omega_s=\sqrt{k_s/\mu}`$.

First set both frequencies to $`\omega_g`$. Completing the square in the product of ground Gaussians gives $`F_0=\exp(-\omega_g K^2/4)`$. Expanding the displaced Gaussian in normalized oscillator functions gives

```math
S=\omega_g K^2/2,\qquad F_n=F_0\frac{(\sqrt{\omega_g/2}\,K)^n}{\sqrt{n!}},
\qquad |F_n|^2=e^{-S}\frac{S^n}{n!}.
```

This is the Poisson limit. Retain the actual excited curvature for a second calculation.

**Check the dimensions first.** A square Duschinsky transformation needs the same number of active modes on both sides. If an optimization loses a mode, inspect the Hessian and the projected rigid space before assigning modes. A smaller set cannot be matched by silently dropping an index.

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
from scipy import constants as c
from scipy.special import factorial
to_cm = c.physical_constants["hartree-inverse meter relationship"][0]/100
u_to_me = c.atomic_mass/c.m_e
mass = u_to_me*12*15.99491461957/(12+15.99491461957)
r = np.array([2.1044656490,2.3196561914])
curvature = np.array([1.5476347910,.7073233525])
omega = np.sqrt(curvature/mass)
shift = np.sqrt(mass)*(r[0]-r[1])
S = omega[0]*shift**2/2
n = np.arange(21)
poisson = np.exp(-S)*S**n/factorial(n)
print("CO frequencies / cm⁻¹",omega*to_cm,"S",S,"original 0–0 fraction",poisson[0])
```

```text
CO frequencies / cm⁻¹ [2442.2859268 1651.0919622] S 3.2201245522603146 original 0–0 fraction 0.03995008207774039
```

## 2 · Align structures and vibrational frames

Take the two local stationary geometries from Chapter 47. The following are Cartesian displacements $`L_s`$ in columns normalized by $`L_s^\mathsf{T}M_u L_s=I`$ with masses in u. They came from projecting out rigid motion and diagonalizing mass-weighted Hessians obtained by central differences of analytic gradients at displacements of 0.001 bohr. The [input archive](https://github.com/Dilawars9/molecular-properties/tree/main/molecules/excited) includes raw Hessians, residual gradients and evaluation details.

The frequencies are given in inverse centimetres. Convert to hartree for the recurrence. With $`B_s=M_u^{1/2}L_s`$ the columns are Euclidean orthonormal. Center each geometry on its mass center. Apply the same proper rotation to the excited geometry and to every Cartesian mode. For row coordinates the rotation acts on the right, so on stacked column displacements each three-component block gets its transpose.

```python
form_symbols = ['C', 'O', 'H', 'H']
form0 = np.array([
    [-0.0, 0.0, 0.008057099197],
    [0.0, -0.0, 2.246161399671],
    [1.746594797509, 0.0, -1.089314726943],
    [-1.746594797509, -0.0, -1.089314726943],
])
form1 = np.array([
    [0.0, 0.055522929159, -0.111685949719],
    [-0.0, 0.001527210567, 2.264744309102],
    [1.75360830927, 0.571474930137, -1.0387346572],
    [-1.75360830927, 0.571474930137, -1.0387346572],
])
nu0 = np.array([1335.52382766, 1382.78770169, 1679.74166621, 2030.93336265, 3157.59551734, 3230.13516503])
nu1 = np.array([561.58681899, 993.56733912, 1438.66707637, 1663.49793214, 3207.39676099, 3298.54161359])


Lg = np.array([
    [-6e-12, 0.127871905392, 1.02e-10, 1.36e-10, 1.91e-10, 0.095675068213],
    [-0.148839637673, -7e-12, -2.17e-10, -2.76e-10, -8e-12, -0.0],
    [-4.02e-10, -2.1e-10, 0.003592124979, 0.215455061479, -0.059815947093, 9e-11],
    [3e-12, -0.068555674363, -5e-11, -6.6e-11, -1e-12, -0.000552028583],
    [0.036737863262, 2e-12, 5.4e-11, 6.8e-11, 2e-12, 0.0],
    [3.94e-10, 2.03e-10, -0.076068590031, -0.153002981842, 0.001388997254, 2.5e-11],
    [-1.28e-10, -0.217260284644, 0.333335693225, -0.171139159414, -0.596419790742, -0.565212774869],
    [0.594575758475, 2.9e-11, 8.67e-10, 1.102e-09, 3e-11, 0.0],
    [-7.12e-10, -0.560602320143, 0.582246453864, -0.06855907683, 0.34508692075, 0.349505480319],
    [1.5e-10, -0.217260284476, -0.333335693644, 0.17113915884, 0.596419788477, -0.56521277725],
    [0.594575758475, 2.9e-11, 8.67e-10, 1.102e-09, 3e-11, 0.0],
    [-7.68e-10, 0.560602319426, 0.582246454623, -0.068559075851, 0.345086919341, -0.349505481788],
])
Le = np.array([
    [0.0, 0.119174604483, 3e-12, 1e-12, -2e-12, 0.091720995506],
    [-0.140999798152, 0.0, 0.004332062767, 0.000970224213, 0.024137081038, 1e-12],
    [-0.011725819052, 2e-12, -0.018503414862, -0.216751735237, -0.05049599683, -1e-12],
    [-0.0, -0.063878544568, -1e-12, -0.0, 0.0, 0.002065140981],
    [0.032994604464, -0.0, 0.011525300866, -0.002333533773, 0.000908110286, -0.0],
    [-0.011214431786, 0.0, -0.059521493691, 0.159551067537, -0.000423022582, 0.0],
    [-0.091962382758, -0.202596370581, 0.334315082741, 0.116658633111, -0.6019011303, -0.56244073302],
    [0.577606062204, -0.044000478022, -0.117248008812, 0.012741290443, -0.150904229016, -0.165987628283],
    [0.158799244564, -0.579829846843, 0.582483144589, 0.024317276583, 0.303980429355, 0.319543447823],
    [0.091962382755, -0.202596370563, -0.334315082753, -0.116658633113, 0.60190113032, -0.562440732999],
    [0.577606062205, 0.044000478025, -0.117248008809, 0.012741290443, -0.150904229022, 0.165987628276],
    [0.158799244564, 0.579829846817, 0.582483144614, 0.024317276592, 0.303980429365, -0.319543447815],
])


masses = np.array([12.,15.99491461957,1.00782503223,1.00782503223])
```

Insert the ground-frame expansion $`R=R_g+M^{-1/2}B_g q_g`$ into $`q_e=B_e^\mathsf{T}M^{1/2}(R-R_e)`$. Here $M$ uses electron masses. In the aligned frame

```math
q_e=J q_g+K,\qquad J_{\rm raw}=B_e^\mathsf{T}B_g,\qquad
K=B_e^\mathsf{T}M^{1/2}(R_g-R_e).
```

Assign excited columns by maximizing the sum of squared overlaps, then fix signs and permute the frequencies too. Rigid subspaces change with geometry. Inspect the singular values of $`J_{\rm raw}=U\Sigma V^\mathsf{T}`$. We approximate it by the nearest orthogonal matrix $`UV^\mathsf{T}`$. This maximizes the trace against the raw matrix and minimizes the squared Frobenius distance. Report the discarded distortion. The approximation matters for a molecule moving out of plane.

```python
def align_frame(reference, mobile, weights):
    """Row-vector rotation aligning mobile to reference, excluding reflections."""
    def center(X):
        return X-np.average(X,axis=0,weights=weights)
    x,y = center(np.asarray(reference)),center(np.asarray(mobile))
    U,_,Vh = np.linalg.svd(y.T@(np.asarray(weights)[:,None]*x))
    return U@np.diag([1.,1.,np.sign(np.linalg.det(U@Vh))])@Vh

def match_modes(left,right,weights):
    """Match equal sets of real Cartesian modes. Return order, signs and squared overlaps."""
    from scipy.optimize import linear_sum_assignment
    left,right,m = map(np.asarray,(left,right,weights))
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (left,right,m)):
        raise ValueError("Use finite real masses and modes")
    if (m.ndim!=1 or np.any(m<=0) or left.ndim!=2 or left.shape!=right.shape
            or left.shape[0]!=3*m.size or not left.size):
        raise ValueError("Require equal 3N by k mode sets and N positive masses")
    w = np.repeat(np.sqrt(m),3)
    def unit(D):
        x = w[:,None]*D
        lengths = np.linalg.norm(x,axis=0)
        if np.any(lengths==0) or not np.isfinite(lengths).all():
            raise ValueError("Each mode must have a finite nonzero mass norm")
        return x/lengths
    overlaps = unit(left).T@unit(right)
    rows,order = linear_sum_assignment(-abs(overlaps)**2)
    phase = np.where(overlaps[rows,order]<0,-1.,1.)
    return order,phase,abs(overlaps)**2

def duschinsky(Rg,Re,Lg,Le,masses):
    """Fit q_e = J q_g + K in atomic units, using bohr and u-normalized modes."""
    from scipy import constants as c
    rot = align_frame(Rg,Re,masses)
    center = lambda R: R-np.average(R,axis=0,weights=masses)
    delta = center(Rg)-center(Re)@rot
    aligned = np.kron(np.eye(len(masses)),rot.T)@Le
    order,signs,_ = match_modes(Lg,aligned,masses)
    scale = np.repeat(np.sqrt(masses),3)
    G = scale[:,None]*Lg
    E = scale[:,None]*aligned[:,order]*signs
    for modes in (G,E):
        if not np.allclose(modes.T@modes,np.eye(modes.shape[1]),atol=1e-7,rtol=0):
            raise ValueError("Check Cartesian normalization")
    U,s,VT = np.linalg.svd(E.T@G)
    return U@VT,E.T@(scale*delta.ravel())*np.sqrt(c.atomic_mass/c.m_e),order,s

J,K,order,singular = duschinsky(form0,form1,Lg,Le,masses)
wg,we = nu0/to_cm,nu1[order]/to_cm
check(J.T@J,np.eye(6))
print("excited column numbers",order+1,"singular values",singular)
print("distance to orthogonal",np.linalg.norm(1-singular))
print("K / atomic units",K)
print("J",J.round(4))
```

```text
excited column numbers [1 2 3 4 5 6] singular values [1.        1.        1.        0.9999349 0.9956584 0.9712113]
distance to orthogonal 0.02911429277195032
K / atomic units [-25.2764776   0.          0.8653499  16.4081587   1.659866    0.       ]
J [[ 0.9758 -0.      0.0924  0.0442  0.1932 -0.    ]
 [-0.      0.9997  0.      0.     -0.     -0.0246]
 [-0.0936 -0.      0.9904 -0.0995  0.0215 -0.    ]
 [-0.0471 -0.      0.0962  0.9936 -0.0358 -0.    ]
 [-0.1919 -0.     -0.0365  0.0297  0.9803 -0.    ]
 [-0.      0.0246  0.      0.      0.      0.9997]]
```

## 3 · Integrate once, generate many overlaps

For $d$ oscillators let $G,E$ be diagonal matrices of ground and excited angular frequencies. The normalized ground wavefunction is $`(\det G/\pi^d)^{1/4}\exp(-q^\mathsf{T}Gq/2)`$. Multiply the excited vacuum at $y=Jq+K$ by the normalized Hermite generating factor

```math
\exp(\sqrt{2}\,t^\mathsf{T}E^{1/2}y-t^\mathsf{T}t/2)
=\sum_{\mathbf n}\frac{t^{\mathbf n}}{\sqrt{\mathbf n!}}
\frac{\psi^e_{\mathbf n}(y)}{\psi^e_0(y)} .
```

At $t=0$ the combined exponent in $q$ has precision $`A=G+J^\mathsf{T}EJ`$, linear term $`b=-J^\mathsf{T}EK`$ and constant $`-K^\mathsf{T}EK/2`$. Shift the integration variable by $u=A^{-1}b$. Multiplying the two normalization constants by the Gaussian volume $`(2\pi)^{d/2}/\sqrt{\det A}`$ gives

```math
F_0=\frac{2^{d/2}(\det G\det E)^{1/4}}{\sqrt{\det A}}
\exp[-(K^\mathsf{T}EK-b^\mathsf{T}u)/2].
```

For nonzero $t$ replace $b$ by $`b+\sqrt{2}J^\mathsf{T}E^{1/2}t`$ and keep the constant terms from $K$ and $t$. Collect powers to obtain $`Z(t)=F_0\exp(\ell^\mathsf{T}t+t^\mathsf{T}Rt/2)`$ with

```math
\ell=\sqrt{2}E^{1/2}(Ju+K),\qquad
R=2E^{1/2}JA^{-1}J^\mathsf{T}E^{1/2}-I.
```

Equate coefficients in $`\partial_i Z=(\ell_i+\sum_j R_{ij}t_j)Z`$. The factorials produce the square roots in the recursion,

```math
F_{m+e_i}=\frac{\ell_iF_m+\sum_{j:m_j>0}R_{ij}\sqrt{m_j}F_{m-e_j}}
{\sqrt{m_i+1}} .
```

Enumerate by total quanta. Every predecessor is already stored. Choosing the first occupied index avoids duplicate work. The number of states through $N$ is $`\binom{N+d}{d}`$.

```python
def fc_amplitudes(wg,we,J,K,cutoff):
    """Real harmonic overlaps from the ground vacuum to total quanta <= cutoff."""
    from itertools import combinations_with_replacement
    wg,we,J,K = map(np.asarray,(wg,we,J,K))
    n = len(wg)
    if we.shape!=(n,) or K.shape!=(n,) or J.shape!=(n,n) or cutoff<0:
        raise ValueError("Use matching dimensions and nonnegative cutoff")
    if np.any(wg<=0) or np.any(we<=0) or not np.allclose(J.T@J,np.eye(n),rtol=0,atol=1e-8):
        raise ValueError("Need positive frequencies and orthogonal mixing")
    A = np.diag(wg)+J.T@(we[:,None]*J)
    b = -J.T@(we*K)
    u = np.linalg.solve(A,b)
    D = np.diag(np.sqrt(we))
    ell = np.sqrt(2)*D@(J@u+K)
    R = 2*D@J@np.linalg.solve(A,J.T@D)-np.eye(n)
    log0 = (n*np.log(2)/2+np.log(wg*we).sum()/4
            -np.linalg.slogdet(A)[1]/2-((we*K)@K-b@u)/2)
    result = {(0,)*n:np.exp(log0)}
    for total in range(1,cutoff+1):
        for indices in combinations_with_replacement(range(n),total):
            target = np.bincount(indices,minlength=n)
            m = target.copy()
            i = indices[0]
            m[i] -= 1
            value = ell[i]*result[tuple(m)]
            for j in np.flatnonzero(m):
                factor = R[i,j]*np.sqrt(m[j])
                m[j] -= 1
                value += factor*result[tuple(m)]
                m[j] += 1
            result[tuple(target)] = value/np.sqrt(target[i])
    return result

def progression(a,b):
    values = fc_amplitudes([a],[b],np.eye(1),[shift],20)
    return np.array([values[(i,)]**2 for i in n])
check(progression(omega[0],omega[0]),poisson,1e-12)
actual = progression(*omega)
print("CO n, equal curvature, calculated curvatures",np.c_[n,poisson,actual][:8])
identity = fc_amplitudes(wg,wg,np.eye(6),np.zeros(6),3)
check(identity[(0,)*6],1.)
check(list(identity.values())[1:],0.)
```

```text
CO n, equal curvature, calculated curvatures [[0.        0.0399501 0.0730394]
 [1.        0.1286442 0.2264092]
 [2.        0.2071252 0.3085166]
 [3.        0.222323  0.2396244]
 [4.        0.178977  0.114211 ]
 [5.        0.1152656 0.0329306]
 [6.        0.0618616 0.0050133]
 [7.        0.0284574 0.0002144]]
```

## 4 · Test completeness and compare an independent implementation

Use the **unrenormalized** cumulative sum as a convergence measure. The selected reference values below are squared overlaps from Psience 1.6.3 for all final states with at most two quanta. Its common ground frame takes an excited center $`-J^\mathsf{T}K`$ and mode columns $`J^\mathsf{T}`$. The [comparison script](https://github.com/Dilawars9/molecular-properties/blob/main/tools/vibronic_reference.py) regenerates them without fitting. This isolates the integral evaluation given the same harmonic inputs.

```python
psience = {
    (0, 0, 0, 0, 0, 0): 0.09075257215270956,
    (1, 0, 0, 0, 0, 0): 0.14631897047129286,
    (0, 1, 0, 0, 0, 0): 3.257488922480226e-21,
    (0, 0, 1, 0, 0, 0): 0.00010707512583274558,
    (0, 0, 0, 1, 0, 0): 0.11017135158261061,
    (0, 0, 0, 0, 1, 0): 0.00032726218599541133,
    (0, 0, 0, 0, 0, 1): 5.0976041354235144e-23,
    (2, 0, 0, 0, 0, 0): 0.06407155093767122,
    (1, 1, 0, 0, 0, 0): 5.8636135656749184e-21,
    (1, 0, 1, 0, 0, 0): 0.0002641265688086483,
    (1, 0, 0, 1, 0, 0): 0.17926047611075982,
    (1, 0, 0, 0, 1, 0): 0.002087043082239143,
    (1, 0, 0, 0, 0, 1): 1.1632269930396868e-22,
    (0, 2, 0, 0, 0, 0): 0.0012215116735272108,
    (0, 1, 1, 0, 0, 0): 1.688744614061587e-22,
    (0, 1, 0, 1, 0, 0): 3.106467440565568e-23,
    (0, 1, 0, 0, 1, 0): 1.0615916048920278e-23,
    (0, 1, 0, 0, 0, 1): 1.0238343269664812e-05,
    (0, 0, 2, 0, 0, 0): 0.000263087607670321,
    (0, 0, 1, 1, 0, 0): 0.0002087735371350255,
    (0, 0, 1, 0, 1, 0): 2.7358106193069416e-07,
    (0, 0, 1, 0, 0, 1): 5.1653890322804196e-23,
    (0, 0, 0, 2, 0, 0): 0.056472882451764204,
    (0, 0, 0, 1, 1, 0): 0.000521493943086017,
    (0, 0, 0, 1, 0, 1): 5.716554521981331e-25,
    (0, 0, 0, 0, 2, 0): 4.8335273651033586e-05,
    (0, 0, 0, 0, 1, 1): 4.006927504761182e-23,
    (0, 0, 0, 0, 0, 2): 5.279507839596743e-06,
}


amps = fc_amplitudes(wg,we,J,K,9)
err = max(abs(amps[q]**2-p) for q,p in psience.items())
assert len(psience)==28 and err<1e-9
print("Psience maximum probability difference",err)
cumulative = np.cumsum(np.bincount([sum(q) for q in amps],weights=np.square(list(amps.values()))))
print("probability through each total from 0 to 9",cumulative)
assert .999<cumulative[-1]<=1+1.e-10
```

```text
Psience maximum probability difference 8.177528099118092e-12
probability through each total from 0 to 9 [0.0907526 0.3476772 0.6521123 0.8547256 0.9457473 0.9798874 0.9923735
 0.997014  0.998811  0.9995183]
```

## 5 · Isolate rotation, displacement and frequency changes

The energy offset from the harmonic origin is $`\sum_i n_i \omega_{e,i}`$. Use the matched frequencies even with mixing disabled. Setting displacement to zero leaves changes in curvature. Odd **total** excitation then vanishes by inversion of all coordinates. Even overtones can survive. Changing displacement in this control holds both Hessians fixed.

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

def envelope_view(displacement=1.,mixing=True,cutoff=7):
    mat = J if mixing else np.eye(6)
    table = fc_amplitudes(wg,we,mat,displacement*K,cutoff)
    position = np.array(list(table))@(we*to_cm)
    prob = np.square(list(table.values()))
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.8),width_ratios=[1.65,1],layout="constrained")
    a.vlines(position,0,prob,lw=1.5,color=teal)
    a.set(xlim=(-120,10500),title=f"All sticks sum to {prob.sum():.5f}",
          xlabel="Offset from 0–0 / cm⁻¹",ylabel="Squared overlap")
    image = b.imshow(mat**2,vmin=0,vmax=1,cmap="viridis")
    b.set(title="Squared mixing",xlabel="Ground mode",ylabel="Matched excited mode")
    for axis in [b.xaxis,b.yaxis]:
        axis.set_ticks(range(6),labels=range(1,7))
    fig.colorbar(image,ax=b,shrink=.8)
    show(fig)
envelope_view()
```

![Franck–Condon progression and Duschinsky mode mixing](figures/48-franck-condon-and-duschinsky-1.png)

The plot clips the high-energy tail for readability. The title includes every computed state. Compare cutoffs 3 and 8 before interpreting the tallest stick.

```python
_ = widgets.interact(envelope_view,displacement=(0.,1.4,.1),mixing=True,cutoff=(1,9))
```

## 6 · Limits of the envelope

The formaldehyde $`n\to\pi^*`$ line is electric-dipole forbidden at the planar ground structure. Multiplication by that zero electronic moment would extinguish every Condon absorption stick here. The plot isolates nuclear overlaps. For a physical intensity model, expand the electronic moment to first order in normal coordinates (Herzberg–Teller coupling). A local harmonic well also misses tunneling between equivalent puckered structures.

**Extension.** Reverse the two surfaces. Show that the inverse transform has displacement $`-J^\mathsf{T}K`$, and check that the vacuum overlap is unchanged while the excited progressions differ.

- [Ruhoff, Chemical Physics (1994)](https://doi.org/10.1016/0301-0104%2894%2900173-1) · Multidimensional overlap recurrence relations.
- [Psience FranckCondonModel](https://mccoygroup.github.io/Psience/Psience/Vibronic/FCFs/FranckCondonModel.html) · Follow the handling of centers and rotations in `eval_fcf_overlaps`.
- [PySCF CIS gradient implementation](https://pyscf.org/_modules/pyscf/grad/tdrhf.html) · Electronic response entering the excited Hessian.

[47 · Absorption, emission and excited-state absorption](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/08-electronic-transitions-and-vibronic-structure/47-absorption-and-emission.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [49 · Molecular partition functions](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/09-thermochemistry-and-environment/49-partition-functions.md) · [Research exercises](https://github.com/Dilawars9/molecular-properties/blob/main/RESEARCH.md)
