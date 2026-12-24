"""Magnetic response, shielding, couplings and spin Hamiltonians. Atomic units unless specified."""
import numpy as np

from .response import (
    orbital_space,
)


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
