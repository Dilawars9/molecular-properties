"""Permanent multipoles, potentials and induction. Atomic units unless specified."""
import numpy as np

from .foundations import (
    curvature, expectation,
)


def dipole(mol, D, origin=(0., 0., 0.)):
    """Return nuclear and electronic vectors separately in e bohr."""
    origin = np.asarray(origin, dtype=float)
    if origin.shape != (3,):
        raise ValueError("An origin has three Cartesian coordinates in bohr")
    with mol.with_common_orig(origin):
        r = mol.intor("int1e_r", comp=3)
    return mol.atom_charges() @ (mol.atom_coords()-origin), -expectation(D, r)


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
