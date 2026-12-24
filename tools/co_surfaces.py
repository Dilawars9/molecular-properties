"""Regenerate CO bond lengths and force constants for Chapter 48 with PYTHONPATH=src."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.linalg import eigh
from scipy import constants as c
from pyscf import gto,scf,lib
from molprops.core import optical_blocks,singlet_lines
from functools import lru_cache
@lru_cache(None)
def surfaces(r):
    m=gto.M(atom=[("C",(0.,0.,0.)),("O",(0.,0.,r))],unit="Bohr",basis="6-31g*",verbose=0)
    f=scf.RHF(m).run(conv_tol=1e-13,conv_tol_grad=1e-9)
    assert f.converged
    A,_,d=optical_blocks(f)
    e,Z=eigh(A,driver='evd')
    mu,osc=singlet_lines(e,Z,d)
    i=np.flatnonzero(np.linalg.norm(mu[:8,:2],axis=1)>.005)[0]
    assert abs(e[i+1]-e[i])<1e-7 and np.linalg.norm(mu[i,:2])>.005
    return f.e_tot,f.e_tot+np.mean(e[i:i+2])
if __name__=="__main__":
    masses=[12.,15.99491461957]
    mass=np.prod(masses)/sum(masses)*c.atomic_mass/c.m_e
    for j in [0,1]:
        E=lambda r:surfaces(r)[j]
        r=minimize_scalar(E,bounds=(1.96,2.42),method="bounded",options={"xatol":1e-7}).x
        h=.002
        k=(-E(r+2*h)+16*E(r+h)-30*E(r)+16*E(r-h)-E(r-2*h))/(12*h*h)
        print('result',j,r,r*lib.param.BOHR,E(r),k,np.sqrt(k/mass)*219474.63137)
