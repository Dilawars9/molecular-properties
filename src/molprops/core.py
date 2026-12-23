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
