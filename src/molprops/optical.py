"""Optical and nonlinear response and chiral observables. Atomic units unless specified."""
import numpy as np

from .response import (
    orbital_space, pair_vectors, singlet_blocks,
)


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
    if np.iscomplexobj(fields) or np.iscomplexobj(energies):
        raise ValueError("Use real static fields and energies")
    x,E = np.asarray(fields,dtype=float),np.asarray(energies,dtype=float)
    if (x.ndim!=1 or x.shape!=E.shape or degree not in (4,6,8,10)
            or not np.isfinite(x).all() or not np.isfinite(E).all()
            or np.unique(x).size!=x.size or not np.any(x==0) or x.size<degree+1):
        raise ValueError("Require distinct finite fields, zero and sufficient paired energies")
    # Odd terms can dominate a fourth derivative. Allow only roundoff in each pair.
    if not np.allclose(x,-x[::-1],rtol=16*np.finfo(float).eps,atol=0):
        raise ValueError("Pair opposite fields exactly before fitting the even energy")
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
