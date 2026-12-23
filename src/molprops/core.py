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
