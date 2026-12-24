# 20 · Isotopes, rotations and mode tracking

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/20-isotopes-and-mode-tracking.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/20-isotopes-and-mode-tracking.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

**Does a peak keep its identity when H becomes D?** Label the two hydrogens of water, replace them individually, and ask which vibration moved. There are two tracking problems here. The body frame may turn, and the displacements may mix even in a fixed frame.

## 1 · Freeze the potential and change the kinetic term

Under the Born–Oppenheimer approximation the electronic Hamiltonian sees the same charges at the same sites. Keep the equilibrium coordinates and $K$ fixed. For a nondegenerate eigenpair $`Kd=\lambda Md`$ normalized by $d^TMd=1$, differentiate with respect to an isotope parameter $t$ and premultiply by $d^T$. Terms containing $d'$ cancel since $`d^TK=\lambda d^TM`$. Consequently

```math
\lambda'=-\lambda d^TM'd,\qquad
\frac{d\ln\tilde\nu}{dt}=-\frac12\sum_A m_A'\|d_A\|^2.
```

A mode with little hydrogen motion barely feels a hydrogen mass change. For $`M(t)=tM_0`$ the equation integrates exactly to $`\tilde\nu(t)=\tilde\nu(1)/\sqrt t`$. Deuteration of both hydrogens leaves oxygen unchanged, so this simple ratio is only a guide. Test the differential identity on the positive-x hydrogen with a small fictitious mass change before making the full substitution.

**Missing modes.** This assignment assumes two complete mode sets of equal size. Removing a different number of modes on each side changes the row identities returned by the assignment solver. Inspect omitted and imaginary modes first. A partial match requires storing both row and column indices and identifying the unmatched modes.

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
from scipy.optimize import root
from pyscf.hessian import thermo
from scipy import constants as const
def electronic(labels,R,basis="6-31g"):
    m = gto.M(atom=list(zip(labels,R)),unit="Bohr",basis=basis,verbose=0)
    mf = portable(scf.RHF(m))
    mf.conv_tol,mf.conv_tol_grad,mf.conv_tol_cpscf = 1e-12,1e-8,1e-10
    mf.kernel()
    assert mf.converged
    return mf

def equilibrium(name):
    water_case = name=="H₂O"
    labels = ["O","H","H"] if water_case else ["C","O","O"]
    def build(p):
        z = p[-1]
        x = p[0] if water_case else 0.
        return electronic(labels,[[0.,0.,0.],[x,0.,z],[-x,0.,z if water_case else -z]])
    def residual(p):
        g = build(p).nuc_grad_method().kernel()
        return g[1,[0,2]] if water_case else g[1,[2]]
    start = [1.48375,1.00939] if water_case else [2.19399]
    sol = root(residual,start,options={"eps":1e-9,"xtol":1e-8})
    mf = build(sol.x)
    check(mf.nuc_grad_method().kernel(),0,2e-6)
    return mf

mass_table = {"H":1.00782503223,"D":2.01410177812,"C":12.,"O":15.99491461957}
def unpack(mf):
    m = mf.mol
    symbols = [m.atom_symbol(a) for a in range(m.natm)]
    masses = np.array([mass_table[s] for s in symbols])
    raw = mf.Hessian().kernel()
    K = raw.transpose(0,2,1,3).reshape(3*m.natm,-1)
    return symbols,m.atom_coords(),masses,K


def normal_modes(K, coords, masses, rtol=1e-9):
    """Return signed cm^-1, mass-normalized Cartesian columns and rigid basis."""
    from scipy import constants as c
    R,m,H = map(np.asarray,(coords,masses,K))
    if R.shape!=(m.size,3) or m.ndim!=1 or H.shape!=(R.size,R.size):
        raise ValueError("Use one mass per atom and a Cartesian square Hessian")
    if np.any(m<=0) or not np.isfinite(m).all() or not 0<rtol<1:
        raise ValueError("Positive finite masses and a relative rank threshold required")
    if not np.allclose(H,H.T,atol=1e-7,rtol=0):
        raise ValueError("Inspect the raw Cartesian asymmetry")
    r = R-np.average(R,axis=0,weights=m)
    trans = np.tile(np.eye(3),(len(m),1))
    rot = np.column_stack([np.cross(axis,r).ravel() for axis in np.eye(3)])
    root = np.repeat(np.sqrt(m),3)
    L = root[:,None]*np.column_stack((trans,rot))
    U,s,_ = np.linalg.svd(L,full_matrices=True)
    k = np.count_nonzero(s>rtol*s[0])
    Q,B = U[:,:k],U[:,k:]
    F = (.5*(H+H.T))/root[:,None]/root[None,:]
    values,V = np.linalg.eigh(B.T@F@B)
    modes = (B@V)/root[:,None]
    Eh = c.physical_constants["Hartree energy"][0]
    a0 = c.physical_constants["Bohr radius"][0]
    scale = np.sqrt(Eh/(c.atomic_mass*a0**2))/(2*np.pi*c.c*100)
    freq = np.sign(values)*np.sqrt(abs(values))*scale
    return freq,modes,Q

mf = equilibrium("H₂O")
labels,R,m,K = unpack(mf)
nu,D,_ = normal_modes(K,R,m)
check(normal_modes(K,R,2*m)[0],nu/np.sqrt(2))
step = np.array([0.,1.e-4,0.])
def logfreq(masses):
    return np.log(normal_modes(K,R,masses)[0])
local = -.5*np.sum(D[3:6]**2,axis=0)
check((logfreq(m+step)-logfreq(m-step))/(2*step[1]),local,1e-7)
print("log slope per u",local)
print("mass participation by atom\n",(D.reshape(3,3,-1)**2).sum(axis=1)*m[:,None])
```

```text
log slope per u [-0.2277567 -0.2405996 -0.228384 ]
mass participation by atom
 [[0.0818442 0.0300707 0.0793155]
 [0.4590779 0.4849647 0.4603422]
 [0.4590779 0.4849647 0.4603422]]
```

## 2 · Recenter the rotor

Let $`r_A`$ be measured from the **new** center of mass. Substitute the rigid velocity $`\Omega\times r_A`$ into $T$. Expanding the squared cross product gives $`T=\Omega^TI\Omega/2`$ and

```math
I=\sum_A m_A[(r_A^Tr_A)1_3-r_A r_A^T].
```

For a principal axis $a$, the coefficient of $`(J_a/\hbar)^2`$ in the rigid Hamiltonian divided by $h$ is $`B_a=h/(8\pi^2 I_a)`$ in Hz. Convert u bohr² to kg m² first. Sorting moments upward gives the conventional descending constants $A,B,C$. The perpendicular moment of a planar molecule equals the sum of the in-plane moments. Check this identity in each row. A linear rotor has only two finite-axis constants.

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

cases = {}
for first,second in [(False,False),(True,False),(False,True),(True,True)]:
    names = ["O","D" if first else "H","D" if second else "H"]
    mass = np.array([mass_table[s] for s in names])
    moments,Brot = inertia_constants(R,mass)
    freq,d,_ = normal_modes(K,R,mass)
    check(moments[:2].sum(),moments[2])
    cases[first,second] = mass,freq,d
    print(names,"COM",np.average(R,axis=0,weights=mass))
    print("GHz",Brot.round(3),"cm⁻¹",freq.round(2))
check(cases[True,False][1],cases[False,True][1],1e-4)
```

```text
['O', 'H', 'H'] COM [0.        0.        0.1129657]
GHz [989.527 406.704 288.236] cm⁻¹ [1737.01 3988.5  4145.43]
['O', 'D', 'H'] COM [0.0785127 0.        0.1604   ]
GHz [813.841 261.265 197.774] cm⁻¹ [1524.6  2950.88 4071.73]
['O', 'H', 'D'] COM [-0.0785127  0.         0.1604   ]
GHz [813.841 261.265 197.774] cm⁻¹ [1524.6  2950.88 4071.73]
['O', 'D', 'D'] COM [0.        0.        0.2030666]
GHz [550.473 203.508 148.579] cm⁻¹ [1276.18 2864.21 3046.29]
```

The HDO sites give the same spectrum by reflection. Their displacement components in a labeled frame differ. These are equilibrium rotor constants. Microwave measurements in the vibrational ground state include vibrational averaging. Diagonal Born–Oppenheimer corrections, anharmonic geometry shifts and nuclear spin statistics are outside this mass substitution.

## 3 · Register a second calculation

Suppose a program prints HDO after centering and rotating it. Keep atom correspondence fixed. Center the row-coordinate matrices $X,Y$ with one common set of weights $W$. Seek a proper rotation $U$ minimizing $`\|W^{1/2}(YU-X)\|_F^2`$. Only the cross term depends on $U$, so maximize $`\mathrm{Tr}(U^TY^TWX)`$. If $`Y^TWX=L\Sigma R^T`$, the solution is

```math
U=L\,\mathrm{diag}(1,1,\det(LR^T))R^T.
```

The last sign excludes a mirror image at minimum cost. Rotate each displacement as a vector without translating it. For a linear molecule rotation around the molecular axis remains undetermined.

Choose **one** mass metric, here ordinary water, for comparing shapes. Normalize both sets in it and score $`S_{ij}=|\hat d_i^TM\hat e_j|^2`$. Find the permutation maximizing $`\sum_i S_{i,\pi(i)}`$ globally so two rows cannot claim the same column. Retain signed overlaps for comparing derivatives. These scores measure similarity. They need not sum to one because the new modes are orthogonal in a different metric.

```python
def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])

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

_,nu_hdo,d_hdo = cases[True,False]
turn = rotate_y(47)
Y = R@turn+[2.,-1.,3.]
U = align_frame(R,Y,m)
check(np.linalg.det(U),1.)
def transform(d,U):
    return np.einsum("aik,ij->ajk",d.reshape(3,3,-1),U).reshape(9,-1)
back = transform(transform(d_hdo,turn),U)
check(back,d_hdo)
order,phase,S = match_modes(D,back,m)
print("squared overlap\n",S)
print("matched HDO frequencies",nu_hdo[order])
print("signed HDO stretch columns\n",(back[:,order]*phase)[:,1:])
```

```text
squared overlap
 [[0.9055684 0.0001774 0.0002114]
 [0.0000123 0.5668188 0.4439083]
 [0.0000001 0.3881445 0.5556065]]
matched HDO frequencies [1524.5991581 2950.8782132 4071.732791 ]
signed HDO stretch columns
 [[ 0.0645051 -0.0543555]
 [ 0.        -0.       ]
 [ 0.0446775  0.0278827]
 [-0.5643611  0.023808 ]
 [-0.        -0.       ]
 [-0.3516483  0.0361147]
 [ 0.1041128  0.8150825]
 [-0.        -0.       ]
 [-0.0063081 -0.514692 ]]
```

## 4 · When the best assignment is ambiguous

A degenerate bend is a plane in mass-weighted space. Rotate its two basis vectors by 45 degrees. Every individual score drops to one half while the two principal angles stay zero. Singular values of $`Y_1^TY_2`$ for orthonormal bases are the cosines of those angles. With different mass metrics first orthonormalize both bases in the same metric by QR.

```python
_,Rc,mc,Kc = unpack(equilibrium("CO₂"))
fc,dc,_ = normal_modes(Kc,Rc,mc)
check(fc[0],fc[1],1e-4)
Y1 = np.repeat(np.sqrt(mc),3)[:,None]*dc[:,:2]
Y2 = Y1@np.array([[1,1],[-1,1]])/np.sqrt(2)
check((Y1.T@Y2)**2,.5)
check(np.linalg.svd(Y1.T@Y2,compute_uv=False),1.)
check(Y1@Y1.T,Y2@Y2.T)
print("individual scores\n",(Y1.T@Y2)**2)
```

```text
individual scores
 [[0.5 0.5]
 [0.5 0.5]]
```

## 5 · Swap the two sites

Read each row from the H₂O mode toward the selected isotopologue. Near a tie, report the stretch pair together. The lines on the right use the global assignment and can cross.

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

def isotope_view(first=True,second=False):
    mass,freq,d = cases[first,second]
    order,phase,S = match_modes(D,d,m)
    label = ["H₂O","HDO","D₂O"][int(first)+int(second)]
    fig,(a,b) = plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
    a.imshow(S,cmap="GnBu",vmin=0,vmax=1)
    for (i,j),v in np.ndenumerate(S):
        a.text(j,i,f"{v:.2f}",color="white" if v>.63 else ink,ha="center",va="center")
    a.set(xticks=range(3),yticks=range(3),xlabel=label+" mode",ylabel="H₂O mode",title="Squared shape overlap")
    for i,j in enumerate(order):
        b.plot([0,1],[nu[i],freq[j]],"o-",color=[ink,teal,coral][i])
        b.text(1.06,freq[j],f"{freq[j]:.0f}",va="center")
    b.set(xticks=[0,1],xticklabels=["H₂O",label],xlim=(-.15,1.45),ylim=(950,4400),
          ylabel="Wavenumber / cm⁻¹",title="Matched frequencies")
    show(fig)
isotope_view()
```

![Matched water isotope frequencies and overlaps between Cartesian mode directions](figures/20-isotopes-and-mode-tracking-1.png)

The first checkbox changes H at positive x. The second changes H at negative x.

```python
_ = widgets.interact(isotope_view,first=True,second=False)
```

**Exercise.** Sweep the first mass continuously from H to D. Compare the log-slope prediction of section 1 with the exact shift. Expect the approximation to deteriorate as the two stretches localize. Tracking in small steps and tracking directly from H₂O can then answer different questions.

**Sources.** [Kabsch, least-squares registration](https://doi.org/10.1107/S0567739476001873), [SciPy assignment solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html), [NIST isotope masses](https://physics.nist.gov/cgi-bin/Compositions/stand_alone.pl?ascii=ascii&ele=) and [PySCF rotation constants and mass conventions](https://pyscf.org/_modules/pyscf/hessian/thermo.html).

[19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [21 · Infrared intensities](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/21-infrared-intensities.md)
