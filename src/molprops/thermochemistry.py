"""Conformers, thermal functions, reaction and solution cycles. Atomic units unless specified."""
import numpy as np


def conformer_populations(energies,multiplicity,T):
    """Per-family probabilities from relative free energies in kJ/mol."""
    from scipy.constants import R
    G,m = map(lambda v: np.asarray(v,dtype=float),(energies,multiplicity))
    if G.ndim!=1 or G.shape!=m.shape or T<=0 or np.any(m<=0) or not G.size:
        raise ValueError("Use one positive weight per energy and positive kelvin")
    logw = np.log(m)-1000*(G-G.min())/(R*T)
    w = np.exp(logw-logw.max())
    return w/w.sum()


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
    if (V.ndim!=1 or not V.size or not np.isfinite(V).all() or not np.isfinite(inertia)
            or points<len(V) or points%2!=1 or inertia<=0):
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
    if T<=0 or not np.isfinite(T) or e.ndim!=1 or not e.size or not np.isfinite(e).all():
        raise ValueError("Use positive finite kelvin and finite levels")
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
