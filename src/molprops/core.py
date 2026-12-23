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
