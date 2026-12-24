"""Numerical kernels reproduced in the standalone notebooks."""
import numpy as np


def density(C, occ):
    """AO density for one set of orbital columns, including complex phases."""
    C, occ = np.asarray(C), np.asarray(occ)
    if C.ndim != 2 or occ.shape != (C.shape[1],) or np.iscomplexobj(occ):
        raise ValueError("Use one real occupation per orbital column")
    if not (np.isfinite(occ).all() and np.all((0 <= occ) & (occ <= 2))):
        raise ValueError("Spatial occupations must be in [0, 2]")
    return (C * occ) @ C.conj().T


def expectation(D, operator):
    """Trace over the last two operator axes. Leave all component axes intact."""
    D, operator = np.asarray(D), np.asarray(operator)
    if D.ndim != 2 or D.shape[0] != D.shape[1] or operator.shape[-2:] != D.shape:
        raise ValueError("Expected square matrices in the same basis")
    return np.einsum("ij,...ji->...", D, operator)


def rotate_y(degrees):
    """Active rotation of Cartesian column vectors about +y."""
    t = np.deg2rad(degrees)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]])


def dipole(mol, D, origin=(0., 0., 0.)):
    """Return nuclear and electronic vectors separately in e bohr."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("An origin has three Cartesian coordinates in bohr")
    with mol.with_common_orig(origin):
        r = mol.intor("int1e_r", comp=3)
    return mol.atom_charges() @ (mol.atom_coords()-origin), -expectation(D, r)


def singlet_rdms(C):
    """Spin-summed 1- and 2-RDMs of two electrons in real orthonormal orbitals."""
    C = np.asarray(C)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or np.iscomplexobj(C):
        raise ValueError("Supply a square real singlet coefficient matrix")
    if not np.allclose(C, C.T, atol=1e-9, rtol=0) or abs(np.sum(C*C)-1) > 1e-9:
        raise ValueError("Normalize the coefficients and check spin symmetry")
    return 2*C@C.T, 2*np.einsum("pr,qs->pqrs", C, C)


def field_response(energies, vectors, position):
    """Return virtual gaps and per-state static tensors for one real electron."""
    e, C = np.asarray(energies), np.asarray(vectors)
    if e.ndim != 1 or e.size < 2 or C.ndim != 2 or C.shape[1] != e.size:
        raise ValueError("Supply matching eigenvalues and eigenvectors")
    if np.iscomplexobj(C) or position.shape != (3, C.shape[0], C.shape[0]):
        raise ValueError("Use real orbitals and three AO position matrices")
    gap = e[1:]-e[0]
    if not np.all(np.isfinite(gap) & (gap > 1e-10)):
        raise ValueError("Require a nondegenerate ground level")
    r = np.einsum("i,xij,ja->ax", C[:,0], position, C[:,1:])
    return gap, 2*np.einsum("ax,ay,a->axy", r, r, 1/gap)


def curvature(minus, centre, plus, h):
    """Central second derivative on a symmetric grid."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive step")
    return ((plus-centre)+(minus-centre))/h**2


def eigen_slope(c, energy, dh, ds):
    """Explicit Hamiltonian and overlap terms for a metric-normalized eigenpair."""
    return np.vdot(c, dh@c).real, -energy*np.vdot(c, ds@c).real


def finite_field(energy, h):
    """Dipole from total energies at four fields. The callable accepts a scalar."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive field step")
    coarse = (energy(-h)-energy(h))/(2*h)
    fine = (energy(-h/2)-energy(h/2))/h
    return coarse, fine, (4*fine-coarse)/3


def moments(mol, D, origin=(0., 0., 0.)):
    """Net charge and raw Cartesian moments through rank three, in atomic units."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("Supply a Cartesian origin in bohr")
    R = mol.atom_coords()-origin
    Z = mol.atom_charges()
    q = Z.sum()-expectation(D, mol.intor("int1e_ovlp"))
    with mol.with_common_orig(origin):
        def electronic(order):
            op = mol.intor("int1e_"+"r"*order, comp=3**order)
            return expectation(D, op).reshape((3,)*order)
        mu = Z@R-electronic(1)
        M = np.einsum("a,ai,aj->ij", Z, R, R)-electronic(2)
        T = np.einsum("a,ai,aj,ak->ijk", Z, R, R, R)-electronic(3)
    return q, mu, M, T


def quadrupole(M):
    """Buckingham traceless Cartesian convention."""
    M = np.asarray(M)
    if M.shape != (3,3):
        raise ValueError("Expected one 3 by 3 raw second moment")
    return (3*M-np.eye(3)*np.trace(M))/2


def shift_moments(q, mu, M, T, a):
    """Translate the origin by a. Every old coordinate decreases by a."""
    a = np.asarray(a, dtype=float)
    if a.shape != (3,):
        raise ValueError("Supply a Cartesian displacement in bohr")
    aa = np.outer(a, a)
    Mnew = M-np.outer(a,mu)-np.outer(mu,a)+q*aa
    # Add each distinct placement of a single vector against a symmetric matrix.
    def three(v, A):
        X = np.einsum("i,jk->ijk", v, A)
        return X+X.transpose(1,0,2)+X.transpose(1,2,0)
    Tnew = T-three(a,M)+three(mu,aa)-q*np.einsum("i,jk->ijk",a,aa)
    return q, mu-q*a, Mnew, Tnew


def octupole(T):
    """Traceless third moment with the far-field normalization."""
    T = np.asarray(T)
    if T.shape != (3, 3, 3):
        raise ValueError("Supply a 3 by 3 by 3 raw third moment")
    t = np.einsum("iik->k",T)
    A = np.einsum("ij,k->ijk",np.eye(3),t)
    return (5*T-A-A.transpose(0,2,1)-A.transpose(2,0,1))/2


def potential_field(mol, D, point):
    """Frozen all-electron electrostatic potential and field at one point in bohr."""
    P = np.asarray(point, dtype=float)
    if P.shape != (3,) or not np.isfinite(P).all():
        raise ValueError("Supply one finite probe position")
    delta = P - mol.atom_coords()
    distance = np.linalg.norm(delta, axis=1)
    if np.min(distance) < 1e-10:
        raise ValueError("Point-nucleus singularity at probe")
    Z = mol.atom_charges()
    with mol.with_rinv_origin(P):
        v = mol.intor("int1e_rinv")
        bra = mol.intor("int1e_iprinv", comp=3)
    V = Z @ (1/distance) - expectation(D, v)
    field = (Z/distance**3) @ delta + expectation(D, bra + bra.transpose(0,2,1))
    return V, field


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


def static_tensor(evaluate, step):
    """Differentiate all dipoles and diagonal energy curvatures at fixed geometry."""
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Use a positive finite field step")
    zero = evaluate(np.zeros(3))[0]
    columns, diagonal = [], []
    for direction in np.eye(3):
        ep, mp = evaluate(step*direction)
        em, mm = evaluate(-step*direction)
        columns.append((mp-mm)/(2*step))
        diagonal.append(-curvature(em,zero,ep,step))
    return np.column_stack(columns), np.array(diagonal)


def invariants(alpha):
    """Isotropic response and nonnegative anisotropy of a real symmetric tensor."""
    A = np.asarray(alpha)
    if A.shape != (3,3) or not np.allclose(A,A.T,rtol=0,atol=1e-10):
        raise ValueError("Check symmetry before computing invariants")
    mean = np.trace(A)/3
    return mean, np.sqrt(1.5)*np.linalg.norm(A-mean*np.eye(3))


def dipole_coupling(vector):
    """Map a source dipole to the electric field at displacement vector in bohr."""
    d = np.asarray(vector,dtype=float)
    if d.shape != (3,) or not np.isfinite(d).all() or np.linalg.norm(d) < 1e-10:
        raise ValueError("Supply one nonzero finite displacement")
    r = np.linalg.norm(d)
    u = d/r
    return (3*np.outer(u,u)-np.eye(3))/r**3


def polarization_system(alpha_a, alpha_b, vector):
    """Two-site stiffness, response blocks, coupling and Jacobi spectral radius."""
    A = np.zeros((6,6))
    for i, block in enumerate([alpha_a, alpha_b]):
        a = np.asarray(block)
        if (a.shape != (3,3) or not np.isfinite(a).all()
                or not np.allclose(a,a.T,atol=1e-10,rtol=0) or np.linalg.eigvalsh(a)[0] <= 0):
            raise ValueError("Positive definite symmetric response required")
        A[3*i:3*i+3,3*i:3*i+3] = a
    T = dipole_coupling(vector)
    B = np.zeros_like(A)
    B[:3,3:] = B[3:,:3] = T
    L = np.linalg.cholesky(A)
    radius = np.max(np.abs(np.linalg.eigvalsh(L.T@B@L)))
    return np.linalg.solve(A,np.eye(6))-B, A, B, radius


def mutual_response(system, external, tol=1e-11, limit=500):
    """Jacobi iteration with a stability guard and an absolute field residual."""
    K,A,B,radius = system
    field = np.asarray(external)
    if field.shape != (6,) or not np.isfinite(field).all() or tol <= 0:
        raise ValueError("Use two finite Cartesian fields and a positive tolerance")
    if radius >= 1:
        raise ValueError("Unstable point model")
    p = np.zeros(6)
    residuals = []
    for _ in range(limit):
        p = A@(field+B@p)
        residuals.append(np.linalg.norm(K@p-field))
        if residuals[-1] < tol:
            return p, np.array(residuals)
    raise RuntimeError("No convergence within the iteration budget")


def stencil(nodes, order):
    """Dimensionless finite-difference weights on a short, distinct stencil."""
    import math
    x = np.asarray(nodes,dtype=float)
    if x.ndim != 1 or not np.isfinite(x).all() or np.unique(x).size != x.size:
        raise ValueError("Use distinct finite offsets")
    if not isinstance(order,(int,np.integer)) or not 0 <= order < x.size:
        raise ValueError("Need more nodes than the derivative order")
    target = np.zeros(x.size)
    target[order] = math.factorial(order)
    return np.linalg.solve(np.vander(x,increasing=True).T,target)


def occupied_match(old, new, S, minimum=.9):
    """Reject lost occupied directions in a common fixed AO basis."""
    if old.shape != new.shape or old.shape[1] == 0:
        raise ValueError("Occupied dimensions changed or empty")
    sigma = np.linalg.svd(old.conj().T@S@new,compute_uv=False)
    if sigma[-1] < minimum:
        raise ValueError("Occupied subspaces do not match")
    return sigma[-1]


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


def singlet_blocks(eri, gaps, exchange=1.):
    """A and B without a local XC kernel, in chemists' MO integral order."""
    no,nv = gaps.shape
    if eri.shape != (no+nv,)*4:
        raise ValueError("Require full MO integrals, occupied columns first")
    o,v = slice(None,no),slice(no,None)
    coul = eri[o,v,o,v]
    ex_a = eri[o,o,v,v].transpose(0,2,1,3)
    ex_b = coul.transpose(2,1,0,3)
    diagonal = np.diag(gaps.ravel()).reshape(no,nv,no,nv)
    return diagonal+2*coul-exchange*ex_a, 2*coul-exchange*ex_b


def pair_vectors(occupied, virtual, operators):
    """One column per real AO operator, flattened in i,a order."""
    block = np.einsum("pi,xpq,qa->iax",occupied,operators,virtual,optimize=True)
    return block.reshape(-1,len(operators))


def cg_response(action, rhs, diagonal, tol=1e-10, limit=250):
    """Diagonal-preconditioned conjugate gradients for real positive curvature."""
    d,b = np.asarray(diagonal),np.asarray(rhs)
    if b.ndim != 1 or b.shape != d.shape or np.any(d<=0) or tol<=0:
        raise ValueError("Use equal-length vectors, positive diagonal and tolerance")
    x = np.zeros_like(b,dtype=float)
    r = b.copy()
    errors = [np.linalg.norm(r)]
    if errors[-1] <= tol:
        return x,np.array(errors)
    p = r/d
    rz = r@p
    for _ in range(limit):
        Ap = action(p)
        if p@Ap <= 0:
            raise ValueError("Nonpositive search curvature")
        step = rz/(p@Ap)
        x += step*p
        r = r-step*Ap
        errors.append(np.linalg.norm(r))
        if errors[-1] <= tol:
            return x,np.array(errors)
        new = r@(r/d)
        p = r/d+(new/rz)*p
        rz = new
    raise RuntimeError("Response did not converge")


def property_adjoint(H, gradient, drives, explicit):
    """Stationary Lagrangian for residual H x + drive = 0."""
    z = np.linalg.solve(H.T,gradient)
    return z, np.asarray(explicit)-z@drives


def grid_pairs(ao, occupied, virtual):
    """Products of orbitals and optional Cartesian derivatives at each grid node."""
    if ao.ndim != 3 or len(ao) not in (1,4):
        raise ValueError("Use a value row or value plus three gradients")
    o,v = ao@occupied,ao@virtual
    t = o[:,:,:,None]*v[0,None,:,None,:]
    t[1:] += o[0,None,:,:,None]*v[1:,:,None,:]
    return t.reshape(len(ao),ao.shape[1],-1)


def kernel_action(products, weighted_kernel, x):
    """Restricted singlet XC action with the Cartesian density-variable Hessian."""
    delta = 4*(products@x)
    delta_v = np.einsum("abg,bg->ag",weighted_kernel,delta)
    return np.einsum("agk,ag->k",products,delta_v)


def nuclear_gradient(R,Z):
    """Gradient of point-nucleus repulsion in atomic units."""
    R,Z = np.asarray(R),np.asarray(Z)
    g = np.zeros_like(R,dtype=float)
    for i in range(len(Z)):
        for j in range(i):
            d = R[i]-R[j]
            r = np.linalg.norm(d)
            if r < 1e-12:
                raise ValueError("Coincident nuclei")
            term = -Z[i]*Z[j]*d/r**3
            g[i] += term
            g[j] -= term
    return g


def overlap_derivatives(mol):
    """Derivatives of AO overlap indexed by atom, coordinate and two AOs."""
    bra = -mol.intor("int1e_ipovlp",comp=3)
    dS = np.zeros((mol.natm,*bra.shape))
    for A,(_,_,p,q) in enumerate(mol.aoslice_by_atom()):
        dS[A,:,p:q] = bra[:,p:q]
    return dS+dS.swapaxes(-1,-2)


def gradient_components(mf, exchange=1.):
    """Real closed-shell all-electron gradient terms excluding any grid XC."""
    m = mf.mol
    if m.has_ecp() or m._pseudo or not np.all(np.isin(mf.mo_occ,[0,2])):
        raise ValueError("Use an all-electron closed shell")
    R,Z = m.atom_coords(),m.atom_charges()
    D = mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    W = 2*(O*mf.mo_energy[mf.mo_occ>0])@O.T
    out = {"nuclei":nuclear_gradient(R,Z),
           "metric":-np.einsum("ij,axji->ax",W,overlap_derivatives(m))}
    for label in ("core","Coulomb","exchange"):
        out[label] = np.zeros_like(R)
    dh = -m.intor("int1e_ipkin",comp=3)-m.intor("int1e_ipnuc",comp=3)
    dg = -m.intor("int2e_ip1",comp=3,aosym="s1")
    for A,(_,_,p,q) in enumerate(m.aoslice_by_atom()):
        with m.with_rinv_at_nucleus(A):
            M = -Z[A]*m.intor("int1e_iprinv",comp=3)
        M[:,p:q] += dh[:,p:q]
        out["core"][A] = 2*np.einsum("xij,ij->x",M,D)
        out["Coulomb"][A] = 2*np.einsum("xijkl,ij,kl->x",dg[:,p:q],D[p:q],D)
        out["exchange"][A] = -exchange*np.einsum("xijkl,ik,jl->x",dg[:,p:q],D[p:q],D)
    return out


def nuclear_hessian(R,Z):
    """Point-charge curvature in atom-major Cartesian order."""
    R,Z = np.asarray(R),np.asarray(Z)
    h = np.zeros((len(Z),3,len(Z),3))
    for i in range(len(Z)):
        for j in range(i):
            d = R[i]-R[j]
            block = Z[i]*Z[j]*dipole_coupling(d)
            h[i,:,i,:] += block
            h[j,:,j,:] += block
            h[i,:,j,:] -= block
            h[j,:,i,:] -= block
    return h.reshape(R.size,R.size)


def external_space(coords, threshold=1e-9):
    """Orthonormal translations and nonzero infinitesimal rotations, unweighted."""
    R = np.asarray(coords,dtype=float)
    R = R-R.mean(axis=0)
    translations = np.tile(np.eye(3),(len(R),1))
    rotations = np.column_stack([np.cross(axis,R).ravel() for axis in np.eye(3)])
    U,s,_ = np.linalg.svd(np.column_stack([translations,rotations]),full_matrices=False)
    return U[:,s>threshold*s[0]]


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
    """Global assignment in a fixed mass metric. Return order, signs and scores."""
    from scipy.optimize import linear_sum_assignment
    w = np.repeat(np.sqrt(weights),3)
    def unit(D):
        x = w[:,None]*D
        return x/np.linalg.norm(x,axis=0)
    overlaps = unit(left).T@unit(right)
    _,order = linear_sum_assignment(-abs(overlaps)**2)
    phase = np.where(overlaps[np.arange(len(order)),order]<0,-1.,1.)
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
    """Sorted mixed levels and squared coherent transition amplitudes."""
    H = np.array([[stretch,coupling],[coupling,overtone]],float)
    E,U = np.linalg.eigh(H)
    return E,abs(np.asarray(amplitudes)@U)**2


def magnetic_drive(mf,origin=None):
    """Imaginary parts of the partial Fock and overlap derivatives. RHF, all-electron."""
    m,P = mf.mol,mf.make_rdm1()
    if m.has_ecp():
        raise ValueError("Use all-electron integrals")
    if origin is not None:
        with m.with_common_origin(np.asarray(origin,dtype=float)):
            h = -.5*m.intor("int1e_cg_irxp",comp=3)
        return h,np.zeros_like(h)
    S = -m.intor("int1e_igovlp",comp=3)
    h = -.5*m.intor("int1e_giao_irjxp",comp=3)
    h -= m.intor("int1e_igkin",comp=3)+m.intor("int1e_ignuc",comp=3)
    G = m.intor("int2e_ig1",comp=3,aosym="s1")
    J = np.einsum("xpqrs,rs->xpq",G,P)
    K = np.einsum("xpqrs,qr->xps",G,P)
    return h-J+.5*(K-K.swapaxes(-2,-1)),S


def exchange_block(mf,sign):
    """RHF response for a skew spatial density (-1) or symmetric spin density (+1)."""
    from pyscf import ao2mo
    if sign not in (-1,1):
        raise ValueError("Choose spatial or spin response")
    O,V,gaps = orbital_space(mf)
    no,nv = gaps.shape
    def eri(*args):
        return ao2mo.general(mf.mol,args,compact=False).reshape(
            tuple(a.shape[1] for a in args))
    direct = eri(V,V,O,O).transpose(0,2,1,3)
    crossed = eri(V,O,O,V).transpose(0,2,3,1)
    return np.diag(gaps.T.ravel())-(direct+sign*crossed).reshape(no*nv,-1)


def magnetic_response(mf,origin=None):
    """Return imaginary MO response and occupied multipliers plus projected sources."""
    O,V,gaps = orbital_space(mf)
    C,eps = mf.mo_coeff,mf.mo_energy[mf.mo_occ>0]
    n = O.shape[1]
    f,s = (C.T@a@O for a in magnetic_drive(mf,origin))
    b = f-s*eps
    U = np.zeros_like(b)
    U[:,:n] = -.5*s[:,:n]
    def induced(U):
        one = 2*C@U@O.T
        density = one-one.swapaxes(1,2)
        return -.5*C.T@mf.get_k(dm=density,hermi=2)@O
    rhs = -(b+induced(U))[:,n:]
    L = exchange_block(mf,-1)
    U[:,n:] = np.linalg.solve(L,rhs.reshape(3,-1).T).T.reshape(rhs.shape)
    residual = b+induced(U)+(mf.mo_energy[:,None]-eps)*U
    if np.max(abs(residual[:,n:]))>1e-7:
        raise ArithmeticError("Check magnetic response residual")
    return U,residual[:,:n],b,s


def magnetic_curvature(mf,origin=None):
    """Fixed-coefficient and relaxed contributions to minus the RHF energy Hessian."""
    from pyscf.scf import jk
    m,P = mf.mol,mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    W = 2*(O*mf.mo_energy[mf.mo_occ>0])@O.T
    def trace(a,d=P):
        return np.einsum("xpq,qp->x",a,d).reshape(3,3)
    def one(name,d=P):
        return trace(m.intor("int1e_"+name,comp=9),d)
    if origin is None:
        R = one("rr_origj")
    else:
        with m.with_common_origin(np.asarray(origin,dtype=float)):
            R = one("rr")
    explicit = (np.eye(3)*np.trace(R)-R)/4
    if origin is None:
        cross = one("grjxp")
        explicit += (cross+cross.T)/2+one("ggkin")+one("ggnuc")-one("ggovlp",W)
        scripts = ["ijkl,ji->s1kl","ijkl,jk->s1il","ijkl,li->s1kj"]
        J,K,L = jk.get_jk(m,[P]*3,scripts,intor="int2e_gg1",aosym="s1",comp=9)
        mix = jk.get_jk(m,P,scripts[1],intor="int2e_g1g2",aosym="aa4",comp=9)
        explicit += trace(J-.25*(K+L)-.5*mix)
    U,E,b,s = magnetic_response(mf,origin)
    relax = 4*np.einsum("xpi,ypi->xy",b,U)-2*np.einsum("xji,yji->xy",s[:,:E.shape[1]],E)
    return -explicit,-relax


def shielding_terms(mf,sites,origin=None):
    """Return explicit and orbital shielding in ppm, external field index first."""
    from pyscf.data import nist
    m,P = mf.mol,mf.make_rdm1()
    O = mf.mo_coeff[:,mf.mo_occ>0]
    U = magnetic_response(mf,origin)[0]
    right = mf.mo_coeff@U@O.T
    out = []
    for site in sites:
        with m.with_rinv_origin(m.atom_coord(site)):
            def contraction(name):
                A = m.intor("int1e_"+name,comp=9)
                return np.einsum("xpq,pq->x",A,P).reshape(3,3)
            if origin is None:
                T = contraction("giao_a11part")
                fixed = T-np.trace(T)*np.eye(3)+contraction("a01gp")
            else:
                with m.with_common_origin(np.asarray(origin,dtype=float)):
                    T = contraction("cg_a11part")
                fixed = T-np.trace(T)*np.eye(3)
            L = m.intor("int1e_prinvxp",comp=3)
            relax = 4*np.einsum("xqp,ypq->xy",right,L)
            out.append([fixed,relax])
    return np.asarray(out).swapaxes(0,1)*(nist.ALPHA**2*1e6)


def ramsey_terms(left,right,odd,spin,dso):
    """Reduced tensors without alpha^4. Spin includes contact and dipolar operators."""
    p,q,f = left
    r,s,g = right
    def solve(L,v):
        return np.linalg.solve(L,v.reshape(-1,L.shape[0]).T).T.reshape(v.shape)
    contact = -4*np.sum(f*solve(spin,g))*np.eye(3)
    total = -4*np.einsum("xwai,ywai->xy",q,solve(spin,s))
    orbital = -4*np.einsum("xai,yai->xy",p,solve(odd,r))
    return np.stack([contact,total-contact,orbital,dso])


def coupling_hz(terms,g1,g2):
    """Convert reduced electronic coefficients (without alpha^4) to Hz."""
    from scipy import constants as c
    hartree = c.physical_constants["Hartree energy"][0]
    return terms*(hartree/c.h)*c.alpha**4*(c.m_e/(2*c.m_p))**2*g1*g2


def susceptibility(xi):
    """Magnetizability in J/T² per molecule and molar SI susceptibility in m³/mol."""
    from scipy import constants as c
    B0 = c.hbar/(c.e*c.physical_constants["Bohr radius"][0]**2)
    molecular = np.asarray(xi)*c.physical_constants["Hartree energy"][0]/B0**2
    return molecular,c.mu_0*c.Avogadro*molecular


def shielding_axes(tensor):
    """Return isotropic shielding, principal values and axes, span and signed anisotropy."""
    A = np.asarray(tensor,dtype=float)
    if A.shape!=(3,3):
        raise ValueError("One three-axis shielding tensor required")
    v,R = np.linalg.eigh((A+A.T)/2)
    iso = np.trace(A)/3
    z = np.argmax(abs(v-iso))
    return iso,v,R,np.ptp(v),1.5*(v[z]-iso)


def chemical_shift(sigma,reference):
    """Shieldings enter in ppm. Return the exact frequency-ratio shift in ppm."""
    return (np.asarray(reference)-np.asarray(sigma))/(1.-np.asarray(reference)*1e-6)


def conformer_populations(energies,multiplicity,T):
    """Per-family probabilities from relative free energies in kJ/mol."""
    from scipy.constants import R
    G,m = map(lambda v: np.asarray(v,dtype=float),(energies,multiplicity))
    if G.ndim!=1 or G.shape!=m.shape or T<=0 or np.any(m<=0) or not G.size:
        raise ValueError("Use one positive weight per energy and positive kelvin")
    logw = np.log(m)-1000*(G-G.min())/(R*T)
    w = np.exp(logw-logw.max())
    return w/w.sum()


def fit_shifts(x,y):
    """Fit experimental = intercept + slope * calculated by unweighted least squares."""
    x,y = np.asarray(x),np.asarray(y)
    if x.ndim!=1 or x.shape!=y.shape or len(x)<3:
        raise ValueError("Use at least three matched training sites")
    A = np.stack((np.ones_like(x),x),axis=1)
    coef,_,rank,_ = np.linalg.lstsq(A,y,rcond=None)
    if rank!=2:
        raise ValueError("Need distinct calculated shifts")
    return coef


def contact_mhz(spin_density,nuclear_g,spin=.5):
    """Point-nucleus Fermi contact from alpha-minus-beta density in bohr^-3."""
    from scipy import constants as c
    if spin<=0:
        raise ValueError("Use the highest projection of a nonzero spin")
    ge = abs(c.physical_constants["electron g factor"][0])
    muB = c.physical_constants["Bohr magneton"][0]
    muN = c.physical_constants["nuclear magneton"][0]
    a0 = c.physical_constants["Bohr radius"][0]
    return (2*c.mu_0/3)*ge*muB*nuclear_g*muN*np.asarray(spin_density)/(2*spin*c.h*a0**3*1e6)


def spin_operators(j):
    """Dimensionless x,y,z matrices in descending m order."""
    if j<0 or not float(2*j).is_integer():
        raise ValueError("Expected nonnegative integer or half-integer spin")
    m = j-np.arange(int(2*j)+1)
    plus = np.diag(np.sqrt(j*(j+1)-m[1:]*(m[1:]+1)),1)
    return np.array([(plus+plus.T)/2,(plus-plus.T)/(2j),np.diag(m)])


def spin_system(g,nuclei):
    """Return H0 and field slopes in MHz and MHz/T for S=1/2.
    Each nucleus is (spin, signed nuclear g factor, hyperfine matrix in MHz).
    """
    from scipy import constants as c
    from functools import reduce
    spins = [.5]+[n[0] for n in nuclei]
    identities = [np.eye(int(2*j+1)) for j in spins]
    def local(k):
        def lift(op):
            mats = identities.copy()
            mats[k] = op
            return reduce(np.kron,mats)
        return np.array([lift(op) for op in spin_operators(spins[k])])
    S = local(0)
    def mhz(name):
        return c.physical_constants[name][0]/c.h/1e6
    slope = mhz("Bohr magneton")*np.einsum("ab,bij->aij",g,S)
    H0 = np.zeros_like(S[0])
    for k,(_,gn,A) in enumerate(nuclei,1):
        I = local(k)
        slope -= gn*mhz("nuclear magneton")*I
        H0 += np.einsum("ab,aij,bjk->ik",A,S,I,optimize=True)
    return H0,slope


def epr_sweep(system,fields,angle,microwave=9500.,sigma=5.):
    """Relative high-temperature absorption at fixed microwave frequency in MHz."""
    if sigma<=0 or microwave<=0:
        raise ValueError("Use positive frequency and Gaussian width in MHz")
    H0,slope = system
    t = np.deg2rad(angle)
    Z = np.sin(t)*slope[0]+np.cos(t)*slope[2]
    H = H0+np.asarray(fields)[:,None,None]*Z
    energies,V = np.linalg.eigh(H)
    transitions = V.conj().swapaxes(-1,-2)@slope[1]@V
    i,j = np.triu_indices(len(H0),k=1)
    gap = energies[:,j]-energies[:,i]
    weight = abs(transitions[:,i,j])**2*gap/len(H0)
    return (weight*np.exp(-.5*((gap-microwave)/sigma)**2)).sum(axis=1)/sigma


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


def paired_modes(A,B):
    """Positive TDHF frequencies and columns P=X+Y, Q=X-Y with P.T@Q=I."""
    from scipy.linalg import eigh
    if not (np.allclose(A,A.T) and np.allclose(B,B.T)):
        raise ValueError("Expected symmetric real singlet blocks")
    L = np.linalg.cholesky(A-B)
    w2,Z = eigh(L.T@(A+B)@L,driver="evd")
    if w2[0]<=1e-12:
        raise ValueError("Inspect the stability of this reference")
    w = np.sqrt(w2)
    P = (L@Z)/np.sqrt(w)
    Q = ((A+B)@P)/w
    return w,P,Q


def driven_alpha(A,B,d,z):
    """Direct complex frequency response, atomic units."""
    eye = np.eye(len(A))
    H = np.block([[A-z*eye,B],[B,A+z*eye]])
    rhs = np.vstack([d,d])
    response = np.linalg.solve(H,rhs)
    return 2*rhs.T@response


def spectral_alpha(w,dipoles,z):
    """Sum over positive roots including each negative-frequency partner."""
    z = np.asarray(z)
    if np.any(np.isclose(abs(z.real[...,None]),w,atol=1e-10,rtol=0)
              & (z.imag[...,None]==0)):
        raise ValueError("Undamped pole. Change frequency or supply physical damping")
    weights = 2*w/(w**2-z[...,None]**2)
    return np.einsum("...n,ni,nj->...ij",weights,dipoles,dipoles.conj(),optimize=True)


def gas_index(alpha_au,pressure_pa,temperature):
    """Ideal number density and Lorentz local field, real transparent branch."""
    from scipy import constants as c
    a0 = c.physical_constants["Bohr radius"][0]
    p,a = np.asarray(pressure_pa),np.asarray(alpha_au)
    if np.iscomplexobj(a) or np.any(p<0) or temperature<=0:
        raise ValueError("Require real response, nonnegative Pa and positive K")
    x = 4*np.pi*a0**3*p*a/(3*c.k*temperature)
    if np.any((x>=1)|(x<=-.5)):
        raise ValueError("Outside the transparent branch")
    return np.sqrt((1+2*x)/(1-x))


def harmonic_response(eri,eps,r,nocc,omega,order=2):
    """TDHF dipole derivatives for a single positive-frequency electric field.
    Real canonical spatial MOs, r is the position matrix along the drive.
    Returns projected alpha, beta and optionally gamma in the derivative convention.
    """
    from math import factorial
    if order not in (1,2,3) or omega<0:
        raise ValueError("Choose order 1 to 3 and nonnegative frequency")
    o,v = slice(None,nocc),slice(nocc,None)
    gaps = eps[v][None,:]-eps[o][:,None]
    A,B = (m.reshape(gaps.size,-1) for m in singlet_blocks(eri,gaps))
    eye = np.eye(gaps.size)
    def field(D):
        return 2*np.einsum("pqrs,sr->pq",eri,D)-np.einsum("prsq,rs->pq",eri,D)
    def comm(H,D):
        return H@D-D@H
    D = [np.diag(np.arange(len(eps))<nocc).astype(float)]
    F = [np.diag(eps)]
    values = []
    for n in range(1,order+1):
        product = sum((D[k]@D[n-k] for k in range(1,n)),np.zeros_like(r))
        diag = np.zeros_like(r)
        diag[o,o],diag[v,v] = -product[o,o],product[v,v]
        source = comm(r,D[n-1])+comm(field(diag),D[0])
        for k in range(1,n):
            source += comm(F[k],D[n-k])
        H = np.block([[A-n*omega*eye,B],[B,A+n*omega*eye]])
        rhs = np.r_[-source[v,o].T.ravel(),source[o,v].ravel()]
        X,Y = np.linalg.solve(H,rhs).reshape((2,)+gaps.shape)
        dn = diag.copy()
        dn[v,o],dn[o,v] = X.T,Y
        D.append(dn)
        F.append(field(dn))
        err = sum(comm(F[k],D[n-k]) for k in range(n+1))+comm(r,D[n-1])-n*omega*dn
        idem = D[0]@dn+dn@D[0]+product-dn
        if max(np.max(abs(err)),np.max(abs(idem)),abs(np.trace(dn)))>1e-6:
            raise ArithmeticError("Inspect the response residual, projector or pole distance")
        values.append(-2*factorial(n)*np.trace(r@dn))
    return np.array(values)


def energy_derivatives(fields,energies,degree):
    """Fit the even energy change on a symmetric field grid. Return alpha and gamma."""
    x,E = np.asarray(fields,dtype=float),np.asarray(energies,dtype=float)
    if (x.ndim!=1 or x.shape!=E.shape or degree not in (4,6,8,10)
            or not np.allclose(x,-x[::-1]) or not np.any(x==0) or not np.any(x>0)):
        raise ValueError("Require a symmetric field grid with zero and an even degree")
    h = np.max(abs(x))
    y = .5*(E+E[::-1])-E[x==0][0]
    powers = np.arange(2,degree+1,2)
    M = (x[:,None]/h)**powers
    c,_,rank,_ = np.linalg.lstsq(M,y,rcond=None)
    if rank<len(powers):
        raise ValueError("Insufficient independent field magnitudes")
    return -2*c[0]/h**2,-24*c[1]/h**4


def chiral_moments(mf,w,P,Q,origin):
    """Ground-to-state electric (length, velocity) and orbital magnetic moments."""
    m = mf.mol
    O,V,_ = orbital_space(mf)
    with m.with_common_origin(np.array(origin,dtype=float)):
        r = pair_vectors(O,V,m.intor("int1e_r",comp=3))
        ell = pair_vectors(O,V,m.intor("int1e_cg_irxp",comp=3))
    grad = pair_vectors(O,V,m.intor("int1e_ipovlp",comp=3))
    length = -np.sqrt(2)*P.T@r
    p = 1j*np.sqrt(2)*Q.T@grad
    velocity = -1j*p/w[:,None]
    magnetic = .5j*np.sqrt(2)*Q.T@ell
    return length,velocity,magnetic


def rotatory_strength(electric,magnetic):
    """Both arrays store <0|operator|n>. Return signed electronic strengths."""
    return np.imag(np.sum(electric*np.conj(magnetic),axis=-1))


def specific_rotation(w,R,nm,molar_mass):
    """Undamped isotropic rotation in degrees dm^-1 (g/mL)^-1 below first pole."""
    from scipy import constants as c
    wavelength = np.asarray(nm,dtype=float)
    if np.any(wavelength<=0) or molar_mass<=0:
        raise ValueError("Positive wavelength and molar mass required")
    z = c.h*c.c*1e9/(c.physical_constants["Hartree energy"][0]*wavelength)
    if np.any(z>=np.min(w)):
        raise ValueError("Use the off-resonant region below the first pole")
    beta = (2./3)*np.sum(R/(w**2-z[...,None]**2),axis=-1)
    a0cm = c.physical_constants["Bohr radius"][0]*100
    return 28800*np.pi**2*c.Avogadro*a0cm**4*beta/(molar_mass*(wavelength*1e-7)**2)


def ecd_bands(grid,w,electric,magnetic,width):
    """Unit-area Gaussian smoothing. All energies and standard deviation in hartree."""
    if width<=0:
        raise ValueError("Positive standard deviation required")
    strength = rotatory_strength(electric,magnetic)
    oscillator = (2./3)*w*np.sum(abs(electric)**2,axis=1)
    u = (np.asarray(grid)[:,None]-w)/width
    kernels = np.exp(-.5*u*u)/(width*np.sqrt(2*np.pi))
    return kernels@oscillator,kernels@(w*strength)


def population_matrix(D,S,method):
    """One real spin or total density. The diagonal gives AO populations."""
    if method=="Mulliken":
        return D@S
    if method!="Löwdin":
        raise ValueError("Choose Mulliken or Löwdin")
    from scipy.linalg import eigh
    s,U = eigh(S,driver="evd")
    if s[0]<=1e-10*s[-1]:
        raise ValueError("Check linear dependence before assigning AO labels")
    root = (U*np.sqrt(s))@U.T
    return root@D@root


def group_map(labels):
    """Incidence matrix from AO rows to integer labels starting at zero."""
    labels = np.asarray(labels,int)
    if labels.ndim!=1 or labels.min()<0:
        raise ValueError("Expected a vector of nonnegative group labels")
    return np.eye(labels.max()+1)[labels]


def pair_indices(Da,Db,S,labels,method):
    """Spin-resolved Mayer (Mulliken) or Wiberg (Löwdin), real AO basis."""
    G = group_map(labels)
    T = [population_matrix(D,S,method) for D in (Da,Db)]
    full = 2*G.T@sum(t*t.T for t in T)@G
    return full-np.diag(np.diag(full))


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


def surface_points(R,radii,scale,count,phase=0.):
    """Exposed Fibonacci sphere samples. All lengths use the same units."""
    from scipy.spatial.distance import cdist
    r = scale*np.asarray(radii)
    j = np.arange(count)+.5
    z = 1-2*j/count
    t = np.pi*(3-np.sqrt(5))*j+phase
    xy = np.sqrt(1-z*z)
    unit = np.column_stack((xy*np.cos(t),xy*np.sin(t),z))
    p = (R[:,None,:]+r[:,None,None]*unit).reshape(-1,3)
    return p[np.all(cdist(p,R)>=r-1e-10,axis=1)]


def restrained_fit(A,V,C,target,heavy,a=0.,b=.1,tol=1e-10):
    """Equality-constrained fit with heavy-site hyperbolic restraints."""
    from scipy.linalg import null_space
    if a<0 or b<=0:
        raise ValueError("Nonnegative strength and positive smoothing required")
    p = np.linalg.lstsq(C,target,rcond=None)[0]
    if not np.allclose(C@p,target,rtol=0,atol=1e-10):
        raise ValueError("Inconsistent constraints")
    U = null_space(C)
    X = A/np.sqrt(len(V))
    y = V/np.sqrt(len(V))
    s = np.linalg.svd(X@U,compute_uv=False)
    q = p.copy()
    history = []
    for _ in range(500):
        w = a*np.asarray(heavy)/np.hypot(q,b)
        M = np.vstack([X,np.diag(np.sqrt(w))])
        rhs = np.r_[y,np.zeros(len(p))]-M@p
        z,_,rank,_ = np.linalg.lstsq(M@U,rhs,rcond=None)
        if rank<len(z):
            raise ValueError("Unresolved charge directions")
        q = p+U@z
        r = X@q-y
        history.append(.5*(r@r)+a*(heavy@(np.hypot(q,b)-b)))
        g = X.T@r+a*heavy*q/np.hypot(q,b)
        if np.linalg.norm(U.T@g)<tol:
            return q,s,np.array(history)
    raise RuntimeError("Constrained gradient still large")


def orbital_fields(ao,C):
    """Density, gradient and positive kinetic density for doubly occupied real MOs."""
    psi = ao[0]@C
    g = ao[1:4]@C
    rho = 2*np.einsum("gi,gi->g",psi,psi)
    grad = 4*np.einsum("xgi,gi->gx",g,psi)
    tau = np.einsum("xgi,xgi->g",g,g)
    return rho,grad,tau


def localization(rho,grad,tau,cutoff=5e-4):
    """Spin-paired ELF. Omitted points carry NaN to distinguish vacuum from zero."""
    if cutoff<=0:
        raise ValueError("Use a positive density cutoff")
    good = rho>=cutoff
    r = rho[good]
    tw = np.sum(grad[good]**2,axis=1)/(8*r)
    uniform = .3*(3*np.pi**2)**(2/3)*r**(5/3)
    values = np.full(len(rho),np.nan)
    values[good] = 1/(1+((tau[good]-tw)/uniform)**2)
    return values


def density_jet(mol,D,point):
    """Value, gradient and Cartesian Hessian for one real AO density, bohr."""
    from pyscf.dft.numint import eval_ao
    a = eval_ao(mol,np.array(point,float).reshape(1,3),deriv=2)[:,0]
    v,J = a[0],a[1:4]
    H = a[[[4,5,6],[5,7,8],[6,8,9]]]
    t = D@v
    return v@t,2*J@t,2*(H@t+J@D@J.T)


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


def singlet_lines(energies,P,pairs):
    """Real singlet transition dipoles and isotropic length oscillator strengths."""
    mu = -np.sqrt(2)*P.T@pairs
    return mu,(2./3)*np.asarray(energies)*np.sum(mu**2,axis=1)


def cis_densities(O,V,X):
    """Directed singlet transition, hole and particle AO matrices, unit CIS norm."""
    if X.shape!=(O.shape[1],V.shape[1]) or not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Expected a unit occupied-by-virtual CIS amplitude")
    return np.sqrt(2)*O@X@V.T,O@(X@X.T)@O.T,V@(X.T@X)@V.T


def transition_pairs(O,V,X):
    """Thin SVD. Return normalized hole and particle orbitals and squared weights."""
    if not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Use a unit CIS amplitude for pair weights")
    U,s,VT = np.linalg.svd(X,full_matrices=False)
    return O@U,V@VT.T,s*s


def cis_operator(X,Y,oo,vv):
    """Excited-to-excited one-body matrix element minus the ground scalar times overlap."""
    return np.sum(X*(Y@vv.T-oo.T@Y))


def cis_overlaps(left,right,S):
    """Exact real closed-shell singlet CIS overlaps across two orbital frames."""
    O,V,X = left
    U,W,Y = right
    M,A,B = O.T@S@U,V.T@S@U,O.T@S@W
    singular = np.linalg.svd(M,compute_uv=False)
    if singular[-1]<1.e-8:
        raise ValueError("Use direct determinant overlaps for singular occupied blocks")
    N = np.linalg.solve(M,np.eye(len(M)))
    L,R = A@N,N@B
    D = V.T@S@W-L@B
    direct = np.einsum("kia,ji,ab,ljb->kl",X,N,D,Y,optimize=True)
    return np.prod(singular)**2*(direct+2*np.outer(np.einsum("kia,ai->k",X,L),
                                                  np.einsum("ljb,jb->l",Y,R)))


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


def rotor_levels(scan,inertia,points=181):
    """Periodic Fourier grid. Uniform input energies in kJ/mol, inertia in u Å²."""
    from scipy import constants as c
    from scipy.signal import resample
    from scipy.linalg import eigh
    V = np.asarray(scan,dtype=float)
    if V.ndim!=1 or points<len(V) or points%2!=1 or inertia<=0:
        raise ValueError("Use a positive inertia and an odd grid covering the scan")
    m = np.rint(np.fft.fftfreq(points)*points)
    factor = c.hbar**2*c.N_A/(2*inertia*c.atomic_mass*1.e-20*1000)
    column = np.fft.ifft(factor*m**2).real
    j = np.arange(points)
    kinetic = column[(j[:,None]-j)%points]
    potential = resample(V,points)
    return eigh(kinetic+np.diag(potential),driver="evd")


def thermal_levels(levels,T):
    """Periodic energy spectrum in kJ/mol to free energy, entropy and occupations."""
    from scipy.constants import R
    from scipy.special import logsumexp
    e = np.asarray(levels)
    if T<=0 or e.ndim!=1 or e.size==0:
        raise ValueError("Use positive kelvin and a list of levels")
    rt = .001*R*T
    logq = logsumexp(-e/rt)
    prob = np.exp(-e/rt-logq)
    return -rt*logq,1000*(prob@e+rt*logq)/T,prob


def cpcm_charge(S,v,epsilon):
    """C-PCM surface charges and polarization work for a symmetric Coulomb matrix."""
    if epsilon<1 or not np.allclose(S,S.T,atol=1.e-10,rtol=0):
        raise ValueError("Check the dielectric and surface Coulomb matrix")
    q = np.linalg.solve(S,-(1.-1./epsilon)*v)
    return q,.5*(q@v)


def standard_shift(T,pressure,concentration=1.):
    """Ideal gas from Pa to mol/L at fixed kelvin. Return J/mol."""
    from scipy.constants import R
    if min(T,pressure,concentration)<=0:
        raise ValueError("Temperature, pressure and concentration must be positive")
    return R*T*np.log(1000*concentration*R*T/pressure)


def transfer_ensemble(weights,transfer,T):
    """Gas probabilities and matched transfer energies in kJ/mol to solution ensemble."""
    from scipy.constants import R
    from scipy.special import logsumexp
    p,g = np.asarray(weights),np.asarray(transfer)
    if T<=0 or p.shape!=g.shape or p.ndim!=1 or np.any(p<=0) or not np.isclose(p.sum(),1.):
        raise ValueError("Use paired vectors with normalized positive probabilities")
    rt = R*T/1000
    a = np.log(p)-g/rt
    total = logsumexp(a)
    return -rt*total,np.exp(a-total)


def redox_terms(oxidized,reduced,T):
    """One-electron reduction components in J/mol excluding a common electron."""
    from scipy import constants as c
    go,so,qo,spin_o = oxidized[:4]
    gr,sr,qr,spin_r = reduced[:4]
    if qo-qr!=1 or abs(spin_o-spin_r)!=1 or T<=0:
        raise ValueError("Check one-electron charge, spin and temperature")
    factor = c.physical_constants["Hartree energy"][0]*c.N_A
    return np.array([factor*(gr-go),factor*((sr-gr)-(so-go)),
                     -c.R*T*np.log((spin_r+1)/(spin_o+1))])


def relative_voltage(target,reference):
    """Signed contributions in V, with J/mol terms for each reduction."""
    from scipy import constants as c
    return -(np.asarray(target)-np.asarray(reference))/(c.e*c.N_A)


def proton_groups(cost,removed,weights,T):
    """Group microstates by protons removed. Energies in kJ/mol, no proton term."""
    from scipy.constants import R
    from scipy.special import logsumexp
    g,n,m = map(np.asarray,(cost,removed,weights))
    if T<=0 or g.ndim!=1 or not g.size or n.shape!=g.shape or m.shape!=g.shape or np.any(m<=0):
        raise ValueError("Match state records and use positive multiplicities and temperature")
    keys = np.unique(n)
    if not np.array_equal(keys,np.arange(len(keys))):
        raise ValueError("Provide each consecutive proton count starting at zero")
    rt = .001*R*T
    a = np.log(m)-g/rt
    return -rt*np.array([logsumexp(a[n==k]) for k in keys])


def proton_fractions(pka,pH):
    """Charge-group probabilities in order of increasing protons removed."""
    from scipy.special import logsumexp
    k = np.asarray(pka)
    if k.ndim!=1:
        raise ValueError("Provide a list of successive macroscopic pKa values")
    a = np.log(10)*(np.asarray(pH)[...,None]*np.arange(len(k)+1)-np.r_[0.,np.cumsum(k)])
    return np.exp(a-logsumexp(a,axis=-1,keepdims=True))


def mp2_pairs(O,V,F,mol):
    """Real closed-shell semicanonical MP2 with fixed occupied and virtual spaces."""
    from pyscf import ao2mo
    from scipy.linalg import eigh
    eo,U = eigh(O.T@F@O,driver="evd")
    ev,W = eigh(V.T@F@V,driver="evd")
    o,v = O@U,V@W
    gaps = eo[:,None]-ev
    if gaps.max()>=-1.e-9:
        raise ValueError("Require separated occupied and virtual blocks")
    g = ao2mo.general(mol,(o,v,o,v),compact=False)
    g = g.reshape(len(eo),len(ev),len(eo),len(ev)).transpose(0,2,1,3)
    denominator = gaps[:,None,:,None]+gaps[None,:,None,:]
    t = g/denominator
    tau = 2*t-t.swapaxes(2,3)
    energy = np.einsum("ijab,ijab",tau,g)
    doo = -2*np.einsum("ikab,jkab->ij",t,tau,optimize=True)
    dvv = 2*np.einsum("ijac,ijbc->ab",t,tau,optimize=True)
    return energy,o@doo@o.T+v@dvv@v.T


def rhf_response(mf):
    """First-order occupied orbital rotations per physical field component, ia by xyz."""
    A,B,d = optical_blocks(mf)
    K = A+B
    np.linalg.cholesky(K)
    return np.linalg.solve(K,-d),d


def cluster_matrix(t1,t2):
    """Small real closed-shell CCSD excitation matrix in alpha-major determinant order."""
    from itertools import combinations
    from scipy.sparse import csr_matrix,kron,eye
    no,nv = t1.shape
    n = no+nv
    strings = sorted(sum(1<<i for i in occ) for occ in combinations(range(n),no))
    index = {s:i for i,s in enumerate(strings)}
    size = len(strings)
    if size**2>600:
        raise ValueError("Use a smaller demonstration space")
    identity = eye(size,format="csr")
    ops = []
    for i in range(no):
        for a in range(no,n):
            M = np.zeros((size,size))
            for j,s in enumerate(strings):
                if s&(1<<i) and not s&(1<<a):
                    between = s&((1<<a)-(1<<(i+1)))
                    M[index[s^(1<<i)^(1<<a)],j] = (-1)**between.bit_count()
            e = csr_matrix(M)
            ops.append(kron(e,identity,format="csr")+kron(identity,e,format="csr"))
    cluster = csr_matrix((size**2,size**2))
    g = t2.transpose(0,2,1,3).reshape(len(ops),-1)
    for p,op in enumerate(ops):
        cluster += t1.ravel()[p]*op
        for q,other in enumerate(ops):
            cluster += .5*g[p,q]*(op@other)
    ranks = np.array([(s>>no).bit_count() for s in strings])
    rank = (ranks[:,None]+ranks).ravel()
    return cluster,np.flatnonzero((rank==1)|(rank==2)),int(rank.max())


def similarity(H,T,degree):
    """Apply the finite exp(-T) H exp(T) polynomial to a determinant matrix."""
    def left(A,operator):
        result = A.copy()
        term = A
        for k in range(1,degree+1):
            term = (operator@term)/k
            result += term
        return result
    return left(left(H.T,T.T).T,-T)


def projected_adjoint(bar,indices):
    """At a converged pure-excitation root solve J^T lambda = -dE/dt."""
    J = bar[np.ix_(indices,indices)]-bar[0,0]*np.eye(len(indices))
    b = bar[0,indices]
    return J,np.linalg.solve(J.T,-b)


def scalar_decoupling(S,T,V,W,c):
    """Spin-free one-electron X2C in a common, linearly independent AO basis."""
    from scipy.linalg import eigh,block_diag
    n = len(S)
    K = T/(2*c*c)
    H = np.block([[V,T],[T,W/(4*c*c)-T]])
    e,U = eigh(H,block_diag(S,K),driver="gvd")
    if not e[n-1] < -c*c < e[n]:
        raise ValueError("Check separation of the electronic subspace")
    X = np.linalg.solve(U[:n,n:].T,U[n:,n:].T).T
    metric = S+X.T@K@X
    def power(A,p):
        w,v = eigh(A,driver="evd")
        if w.min()<=1.e-12:
            raise ValueError("Ill-conditioned metric")
        return (v*w**p)@v.T
    A = power(S,-.5)
    R = A@power(A@metric@A,-.5)@power(S,.5)
    return X,R,H,metric


def picture_even(X,R,large,small):
    """Pull a block diagonal operator back into the original AO metric."""
    return R.T@(large+X.T@small@X)@R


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
