"""Real singlet excited states, state tracking and vibronic overlaps. Atomic units unless specified."""
import numpy as np

from .vibrations import (
    align_frame, match_modes,
)


def singlet_lines(energies,P,pairs):
    """Real singlet transition dipoles and isotropic length oscillator strengths."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (energies,P,pairs)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    mu = -np.sqrt(2)*P.T@pairs
    return mu,(2./3)*np.asarray(energies)*np.sum(mu**2,axis=1)


def cis_densities(O,V,X):
    """Directed singlet transition, hole and particle AO matrices, unit CIS norm."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (O,V,X)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    if X.shape!=(O.shape[1],V.shape[1]) or not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Expected a unit occupied-by-virtual CIS amplitude")
    return np.sqrt(2)*O@X@V.T,O@(X@X.T)@O.T,V@(X.T@X)@V.T


def transition_pairs(O,V,X):
    """Thin SVD. Return normalized hole and particle orbitals and squared weights."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (O,V,X)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    if not np.isclose(np.vdot(X,X),1.,rtol=0,atol=1e-8):
        raise ValueError("Use a unit CIS amplitude for pair weights")
    U,s,VT = np.linalg.svd(X,full_matrices=False)
    return O@U,V@VT.T,s*s


def cis_operator(X,Y,oo,vv):
    """Excited-to-excited one-body matrix element minus the ground scalar times overlap."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (X,Y,oo,vv)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
    return np.sum(X*(Y@vv.T-oo.T@Y))


def cis_overlaps(left,right,S):
    """Exact real closed-shell singlet CIS overlaps across two orbital frames."""
    if any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (*left,*right,S)):
        raise ValueError("This real-orbital implementation requires finite real inputs")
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
