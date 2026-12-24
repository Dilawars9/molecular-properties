"""Perturbations, orbital response, grid kernels and nuclear derivatives. Atomic units unless specified."""
import numpy as np

from .electric import (
    dipole_coupling,
)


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


def finite_field(energy, h):
    """Dipole from total energies at four fields. The callable accepts a scalar."""
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Use a finite positive field step")
    coarse = (energy(-h)-energy(h))/(2*h)
    fine = (energy(-h/2)-energy(h/2))/h
    return coarse, fine, (4*fine-coarse)/3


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


def rhf_response(mf):
    """First-order occupied orbital rotations per physical field component, ia by xyz."""
    A,B,d = optical_blocks(mf)
    K = A+B
    np.linalg.cholesky(K)
    return np.linalg.solve(K,-d),d
