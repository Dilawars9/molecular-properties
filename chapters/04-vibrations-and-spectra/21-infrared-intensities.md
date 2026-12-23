# 21 · Infrared intensities

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/molecular-properties/blob/main/notebooks/21-infrared-intensities.ipynb) · [Full notebook](https://github.com/Dilawars9/molecular-properties/blob/main/notebooks/21-infrared-intensities.ipynb) · [Read on GitHub](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/21-infrared-intensities.md) · [Learning guide](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md)

**Background** · [07 · A dipole from three independent routes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/02-electrostatics/07-permanent-dipoles.md) · [19 · Harmonic normal modes](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/19-harmonic-modes.md)

**How can CO₂ absorb infrared light with a permanent dipole of zero?** The radiation probes the dipole change during a vibration. Build that change twice, once by differentiating the electronic wavefunction and once by actually moving the atoms. Check signs before squaring anything.

## 1 · From a transition moment to a derivative

Use the electric dipole interaction $`-\boldsymbol\mu\cdot\mathbf E(t)`$ and expand the dipole about equilibrium. In mass-normalized mechanical coordinates

```math
\boldsymbol\mu(q)=\boldsymbol\mu_0+\sum_s \mathbf g_s q_s+\cdots,\qquad
\langle 1_s|\boldsymbol\mu|0\rangle
=\sqrt{\frac{\hbar}{2\omega_s}}\mathbf g_s.
```

Orthogonality kills the constant term. The linear term follows by writing $`q_s`$ as a multiple of the sum of the creation and annihilation operators. A permanent molecular dipole therefore tells us little about a particular fundamental.

For a random orientation $`\langle|\mathbf e\cdot\mathbf g|^2\rangle=|\mathbf g|^2/3`$ for a unit polarization $`\mathbf e`$. In SI the integrated one-molecule absorption cross section over angular frequency is $`\pi\omega_s|\boldsymbol\mu_{10}|^2/(3\epsilon_0\hbar c)`$. Divide by $`2\pi c`$ to integrate over inverse metres, substitute the transition moment, and multiply by Avogadro's constant. The frequency cancels. For a slope whose numerical entries are in $`e/\sqrt{\mathrm u}`$, the integrated Napierian intensity is

```math
A_s=\frac{N_A e^2}{12\epsilon_0 c^2 m_u\,1000}\sum_i g_{is}^2\quad\mathrm{km\,mol^{-1}}.
```

The factor of 1000 changes metres to kilometres. Decadic absorbance would introduce a separate $`\ln 10`$. No linewidth enters this area.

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

def vibrations(name):
    mf = equilibrium(name)
    labels,R,m,K = unpack(mf)
    freq,D,Q = normal_modes(K,R,m)
    assert np.all(freq>0)
    return mf,labels,R,m,freq,D



def ir_strengths(apt,modes):
    """Cartesian dipole gradients in e and modes in u^-1/2, output km/mol."""
    from scipy import constants as c
    slope = np.asarray(apt).reshape(3,-1)@modes
    factor = c.Avogadro*c.e**2/(12*c.epsilon_0*c.c**2*c.atomic_mass*1000)
    return slope,factor*np.sum(slope**2,axis=0)

unit_slope = np.array([[1.],[0.],[0.]])
factor = ir_strengths(np.eye(3),unit_slope)[1][0]
print("km/mol at unit slope",factor)
check(factor,974.88,.01)
models = {name:vibrations(name) for name in ("H₂O","CO₂")}
```

```text
km/mol at unit slope 974.8801098122944
```

## 2 · Resolve the atomic polar tensor

For real closed-shell orbitals let $O$ collect occupied coefficients, $P=2OO^T$, and $`r^i_{pq}=\langle\chi_p|r_i|\chi_q\rangle`$ at a fixed origin. Differentiate Chapter 07's dipole component with respect to $`R_{Ak}`$. The free indices are dipole direction, displaced atom, displacement direction.

```math
\mu_i=\sum_A Z_A R_{Ai}-\mathrm{Tr}(Pr^i),\qquad
T_{iAk}=Z_A\delta_{ik}-\mathrm{Tr}(P^{Ak}r^i)-\mathrm{Tr}(P r^{i,Ak}).
```

The first term is nuclear. For the second, Chapter 18 supplies the occupied-coefficient derivative $O^{Ak}$ in the moving AO basis, including the occupied overlap response. The product rule gives $P^{Ak}=2[O^{Ak}O^T+O(O^{Ak})^T]$. Omitting the overlap response would violate differentiated orbital normalization.

For the last term only basis functions centered on $A$ move. On the ket, $`\partial_{R_{Ak}}\chi_q=-\partial_k\chi_q`$ for $q$ on $A$. The minus sign cancels the electronic charge sign. The real symmetric density makes the bra contribution equal to the ket contribution, leaving

```math
-\mathrm{Tr}(P r^{i,Ak})=2\sum_p\sum_{q\in A}P_{pq}\langle\chi_p|r_i\partial_k|\chi_q\rangle.
```

`int1e_irp` packs the nine components with $k$ fastest. `p:q` below slices the displaced atom's ket columns. The orbital solve uses the PySCF RHF Hessian interface. We build the density derivative, integral contractions and spectral observable explicitly.

```python
def atomic_polar_tensor(mf):
    m = mf.mol
    C,occ,eps = mf.mo_coeff,mf.mo_occ,mf.mo_energy
    O = C[:,occ>0]
    D = mf.make_rdm1()
    r = m.intor("int1e_r",comp=3)
    ket = m.intor("int1e_irp",comp=9).reshape(3,3,m.nao,m.nao)
    h = mf.Hessian()
    dO,_ = h.solve_mo1(eps,C,occ,h.make_h1(C,occ))
    nuclei = np.einsum("A,ik->iAk",m.atom_charges(),np.eye(3))
    orbitals,basis = np.zeros_like(nuclei),np.zeros_like(nuclei)
    for A,(_,_,p,q) in enumerate(m.aoslice_by_atom()):
        half = dO[A]@O.T
        dD = 2*(half+half.swapaxes(1,2))
        orbitals[:,A] = -np.einsum("ipq,kqp->ik",r,dD)
        basis[:,A] = 2*np.einsum("ikpq,pq->ik",ket[:,:,:,p:q],D[:,p:q])
    return nuclei,orbitals,basis


results = {}
for name,(mf,labels,R,m,nu,D) in models.items():
    terms = atomic_polar_tensor(mf)
    T = sum(terms)
    for label,part in zip(("nuclei","orbitals","basis"),terms):
        print(name,label,"atom 0\n",part[:,0].round(5))
    check(T.sum(axis=1),mf.mol.charge*np.eye(3),3e-6)
    g,A = ir_strengths(T,D)
    results[name] = T,g,A
    print("columns are modes\n",g.round(6))
    print("cm⁻¹ and km/mol\n",np.column_stack([nu,A]).round(4))
```

```text
H₂O nuclei atom 0
 [[8. 0. 0.]
 [0. 8. 0.]
 [0. 0. 8.]]
H₂O orbitals atom 0
 [[ 0.93419 -0.       0.     ]
 [ 0.      -0.23005  0.     ]
 [-0.      -0.       0.62788]]
H₂O basis atom 0
 [[-9.48393  0.       0.     ]
 [-0.      -8.7446  -0.     ]
 [-0.       0.      -9.07257]]
columns are modes
 [[-0.        0.        0.236022]
 [-0.        0.       -0.      ]
 [-0.355283 -0.055058 -0.      ]]
cm⁻¹ and km/mol
 [[1737.009   123.0551]
 [3988.5022    2.9552]
 [4145.4333   54.3072]]
CO₂ nuclei atom 0
 [[6. 0. 0.]
 [0. 6. 0.]
 [0. 0. 6.]]
CO₂ orbitals atom 0
 [[-0.23539 -0.       0.     ]
 [-0.      -0.23539  0.     ]
 [-0.       0.       3.13732]]
CO₂ basis atom 0
 [[-4.98923 -0.      -0.     ]
 [ 0.      -4.98923 -0.     ]
 [ 0.      -0.      -6.26951]]
columns are modes
 [[-0.262451  0.003652  0.        0.      ]
 [-0.003652 -0.262451 -0.        0.      ]
 [ 0.        0.       -0.        0.9708  ]]
cm⁻¹ and km/mol
 [[ 656.5732   67.1632]
 [ 656.5732   67.1632]
 [1407.4419    0.    ]
 [2374.4636  918.7783]]
```

## 3 · Challenge every tensor entry

Translate all atoms by the same vector $t$. The dipole shifts by $`Q_\mathrm{tot}t`$ because the electrons follow the nuclei. Differentiation gives the sum rule $`\sum_A T_{iAk}=Q_\mathrm{tot}\delta_{ik}`$ tested above. A neutral molecule has vanishing column sums. This is a necessary check, but errors on different atoms could cancel.

Independently reconverge at both ends of each Cartesian displacement and compute the total dipole directly in atomic units. Form a central difference with error $O(h^2)$. Then displace all atoms together along one column $`D_s`$ and check the chain rule $`g_{is}=\sum_{Ak}T_{iAk}D_{Ak,s}`$ without mass weighting a second time.

```python
def direct_mu(labels,R):
    f = electronic(labels,R)
    r = f.mol.intor("int1e_r",comp=3)
    return f.mol.atom_charges()@R-np.einsum("ipq,qp->i",r,f.make_rdm1())

def derivative(labels,R,v,h=.001):
    delta = h*v.reshape(R.shape)
    return (direct_mu(labels,R+delta)-direct_mu(labels,R-delta))/(2*h)

for name,(_,labels,R,m,nu,D) in models.items():
    T,g,A = results[name]
    fd = np.array([derivative(labels,R,v) for v in np.eye(R.size)]).T
    diff = fd-T.reshape(3,-1)
    print(name,"largest Cartesian discrepancy",abs(diff).max())
    check(diff,0.,2e-5)
    check(derivative(labels,R,D[:,-1]),g[:,-1],2e-5)
    check(ir_strengths(T,-D)[1],A)
    if name=="CO₂":
        check(A[2],0.,1e-6)
        check(A[0],A[1],1e-4)
        assert min(A[[0,1,3]])>1
```

```text
H₂O largest Cartesian discrepancy 4.3525058412985373e-07
```

```text
CO₂ largest Cartesian discrepancy 8.226079322604107e-06
```

## 4 · Read the symmetry from the slopes

The CO₂ symmetric stretch preserves inversion. The dipole is odd under inversion, so it stays zero along this path. The antisymmetric stretch permits a longitudinal change. The two bends permit transverse changes. Their individual directions can rotate within the degenerate subspace. An unresolved band includes **both** bend intensities.

The left panel offsets coincident sticks slightly for legibility. The right shows the three signed components of $`\Delta\mu=q_s g_s`$ in the linear approximation. The title gives the unshifted frequency. Reversing a mode flips all slopes together.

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

def ir_view(species="H₂O",mode=0):
    nu = models[species][4]
    _,g,A = results[species]
    fig,(a,b) = plt.subplots(1,2,figsize=(9.6,3.7),layout="constrained")
    pos = nu.copy()
    if species=="CO₂":
        pos[:2] += [-26,26]
    for i,p in enumerate(pos):
        color = coral if i==mode else teal
        a.vlines(p,0,A[i],color,lw=3)
        a.scatter(p,A[i],color=color,s=30)
    a.set(xlim=(0,nu.max()*1.12),xlabel="Wavenumber / cm⁻¹",ylabel="Area / km mol⁻¹",
          title=f"{species}   ·   {A[mode]:.2f} km/mol")
    q = np.linspace(-.1,.1)
    for k,col in enumerate([teal,coral,ink]):
        b.plot(q,g[k,mode]*q,color=col,label="xyz"[k],lw=2,ls=["-","--",":"][k])
    span = max(abs(g[:,mode]).max()*.12,.002)
    b.set(ylim=(-span,span),xlabel="Displacement / bohr √u",ylabel="Δμ / e bohr",
          title=f"Mode {mode}   ·   {nu[mode]:.1f} cm⁻¹")
    b.legend(frameon=False)
    show(fig)
ir_view()
```

![Infrared sticks and dipole change along a water normal mode](figures/21-infrared-intensities-1.png)

Select CO₂ mode 2, then mode 3. Would a static dipole measurement distinguish these two cases?

```python
species_box = widgets.Dropdown(options=["H₂O","CO₂"])
mode_box = widgets.IntSlider(min=0,max=2,value=0)
def sync_range(change):
    mode_box.max = 3 if change["new"]=="CO₂" else 2
species_box.observe(sync_range,names="value")


_ = widgets.interact(ir_view,species=species_box,mode=mode_box)
```

**Exercise.** Repeat the sum rule after dropping each term of $T$ in turn. An omitted nuclear term leaves $`-N_e I`$ for a neutral system. To model HDO retain the same $T$ and change only the modes as in Chapter 20. Some strength moves between the two stretches because the mass-weighted directions mix.

**Sources.** [PySCF orbital response and Hessian code](https://pyscf.org/_modules/pyscf/hessian/rhf.html), [Libcint one-electron operator definitions](https://github.com/sunqm/libcint/blob/master/scripts/auto_intor.cl) and [VeloxChem vibrational spectroscopy](https://veloxchem.org/docs/vib-spect/) give implementation context. Compare the conversion with [VeloxChem IR intensities, Eq. 19](https://pmc.ncbi.nlm.nih.gov/articles/PMC12814550/).

[20 · Isotopes, rotations and mode tracking](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/20-isotopes-and-mode-tracking.md) · [All chapters](https://github.com/Dilawars9/molecular-properties/blob/main/LEARNING.md) · [22 · Raman activities and polarization](https://github.com/Dilawars9/molecular-properties/blob/main/chapters/04-vibrations-and-spectra/22-raman-activities.md)
