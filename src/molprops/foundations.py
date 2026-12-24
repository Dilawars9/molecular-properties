"""Density matrices, expectations and frames. Atomic units unless specified."""
import numpy as np


def density(C, occ):
    """AO density for one set of orbital columns, including complex phases."""
    C, occ = np.asarray(C), np.asarray(occ)
    if C.ndim != 2 or occ.shape != (C.shape[1],) or np.iscomplexobj(occ):
        raise ValueError("Use one real occupation per orbital column")
    if not (np.isfinite(C).all() and np.isfinite(occ).all() and np.all((0 <= occ) & (occ <= 2))):
        raise ValueError("Use finite coefficients and spatial occupations in [0, 2]")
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


def singlet_rdms(C):
    """Spin-summed 1- and 2-RDMs of two electrons in real orthonormal orbitals."""
    C = np.asarray(C)
    if C.ndim != 2 or C.shape[0] != C.shape[1] or np.iscomplexobj(C):
        raise ValueError("Supply a square real singlet coefficient matrix")
    if not np.allclose(C, C.T, atol=1e-9, rtol=0) or abs(np.sum(C*C)-1) > 1e-9:
        raise ValueError("Normalize the coefficients and check spin symmetry")
    return 2*C@C.T, 2*np.einsum("pr,qs->pqrs", C, C)


def eigen_slope(c, energy, dh, ds):
    """Explicit Hamiltonian and overlap terms for a metric-normalized eigenpair."""
    return np.vdot(c, dh@c).real, -energy*np.vdot(c, ds@c).real


def curvature(minus, centre, plus, h):
    """Central second derivative on a symmetric grid."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive step")
    return ((plus-centre)+(minus-centre))/h**2
