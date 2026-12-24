"""Normal modes, infrared and Raman spectra, anharmonic models. Atomic units unless specified."""
import numpy as np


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


def ir_strengths(apt,modes):
    """Cartesian dipole gradients in e and modes in u^-1/2, output km/mol."""
    from scipy import constants as c
    slope = np.asarray(apt).reshape(3,-1)@modes
    factor = c.Avogadro*c.e**2/(12*c.epsilon_0*c.c**2*c.atomic_mass*1000)
    return slope,factor*np.sum(slope**2,axis=0)


def raman_measures(tensors):
    """Isotropic derivative, anisotropy squared, Placzek activity and rho."""
    t = np.asarray(tensors,dtype=float)
    if t.shape[-2:]!=(3,3) or not np.allclose(t,t.swapaxes(-1,-2),atol=1e-7):
        raise ValueError("Static tensor derivatives must be symmetric")
    a = np.trace(t,axis1=-2,axis2=-1)/3
    gamma2 = 1.5*np.sum((t-a[...,None,None]*np.eye(3))**2,axis=(-1,-2))
    activity = 45*a**2+7*gamma2
    parallel = 45*a**2+4*gamma2
    rho = np.divide(3*gamma2,parallel,out=np.full_like(parallel,np.nan),where=parallel>1e-14)
    return a,gamma2,activity,rho


def stokes_weights(freq,activities,laser_nm,temperature):
    """Relative nonresonant Stokes areas with one common scale left unspecified."""
    from scipy import constants as c
    nu = np.asarray(freq,dtype=float)
    if laser_nm<=0 or temperature<=0 or np.any(nu<=0) or np.any(nu>=1e7/laser_nm):
        raise ValueError("Require positive temperature and physical Stokes shifts")
    x = c.h*c.c*100*nu/(c.k*temperature)
    return np.asarray(activities)*(1e7/laser_nm-nu)**4/(nu*(-np.expm1(-x)))


def band_profile(grid,centers,areas,shape,width,resolution=0.):
    """Area density. Intrinsic and instrument widths are FWHM in cm^-1."""
    from scipy.special import voigt_profile
    x,nu,A = map(np.asarray,(grid,centers,areas))
    if nu.ndim!=1 or x.ndim!=1 or nu.shape!=A.shape or width<=0 or resolution<0:
        raise ValueError("Check dimensions and FWHM")
    d = x[:,None]-nu
    f = np.sqrt(8*np.log(2))
    if shape=="Gaussian":
        sigma = np.hypot(width,resolution)/f
        profiles = np.exp(-.5*(d/sigma)**2)/(sigma*np.sqrt(2*np.pi))
    elif shape=="Lorentzian":
        gamma = width/2
        if resolution==0:
            profiles = gamma/(np.pi*(d*d+gamma**2))
        else:
            profiles = voigt_profile(d,resolution/f,gamma)
    else:
        raise ValueError("Choose Gaussian or Lorentzian")
    return profiles@A


def wavelength_density(wavenumber,density):
    """Increasing inverse cm to increasing micrometres, conserving area."""
    nu,y = map(np.asarray,(wavenumber,density))
    if nu.ndim!=1 or y.shape!=nu.shape or np.any(nu<=0) or np.any(np.diff(nu)<=0):
        raise ValueError("Require increasing positive wavenumbers and matched samples")
    return (1e4/nu)[::-1],(y*nu**2/1e4)[::-1]


def grid_levels(x,potential,mass,count=3):
    """Dirichlet box. Full uniform grid including walls, all in atomic units."""
    from scipy.linalg import eigh_tridiagonal
    x,V = np.asarray(x),np.asarray(potential)
    dx = np.diff(x)
    if x.ndim!=1 or V.shape!=x.shape or not 1<=count<=len(x)-2 or mass<=0:
        raise ValueError("Invalid potential, mass or level count")
    if dx[0]<=0 or not np.allclose(dx,dx[0],rtol=1e-9,atol=0):
        raise ValueError("Expected uniform increasing grid")
    b = .5/(mass*dx[0]**2)
    return eigh_tridiagonal(V[1:-1]+2*b,np.full(len(x)-3,-b),select="i",
                            select_range=(0,count-1),eigvals_only=True)


def stretch_pt2(mass,k2,k3,k4,count=3):
    """1D harmonic, first-order quartic and second-order cubic energies in Eh."""
    if mass<=0 or k2<=0 or count<1:
        raise ValueError("Use a bound reference oscillator")
    omega = np.sqrt(k2/mass)
    n = np.arange(count+4)
    a = np.diag(np.sqrt(n[1:]),1)
    x = (a+a.T)/np.sqrt(2*mass*omega)
    E = omega*(n+.5)
    V3 = k3*np.linalg.matrix_power(x,3)/6
    V4 = k4*np.linalg.matrix_power(x,4)/24
    gap = E[:,None]-E[None,:]
    np.fill_diagonal(gap,np.inf)
    return E[:count],V4.diagonal()[:count],(V3**2/gap).sum(axis=1)[:count]


def fermi_pair(stretch,overtone,coupling,amplitudes=(1.,0.)):
    """Resolved energies and strengths. An exact degeneracy gives one summed line."""
    H = np.array([[stretch,coupling],[coupling,overtone]],float)
    a = np.asarray(amplitudes)
    if a.shape!=(2,) or not np.isfinite(a).all() or not np.isfinite(H).all():
        raise ValueError("Use two finite amplitudes and a finite Hamiltonian")
    if stretch==overtone and coupling==0:
        return np.array([stretch],float),np.array([np.vdot(a,a).real])
    E,U = np.linalg.eigh(H)
    return E,abs(a@U)**2
