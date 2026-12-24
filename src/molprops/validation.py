"""Paired group resampling and finite-field reference checks. Atomic units unless specified."""
import numpy as np


def paired_interval(first,second,draws=10000,seed=59):
    """Equal-weight paired group means and bootstrap percentiles, first minus second."""
    a,b = np.asarray(first,float),np.asarray(second,float)
    if a.ndim!=1 or a.shape!=b.shape or len(a)<2 or draws<1:
        raise ValueError("Supply at least two matched groups and positive draws")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Resolve missing groups before resampling")
    diff = a-b
    samples = np.random.default_rng(seed).integers(len(diff),size=(draws,len(diff)))
    return diff.mean(),np.quantile(diff[samples].mean(axis=1),[.025,.975])


def axial_stencil(energies,h):
    """Energy order 0, +h, -h, +h/2, -h/2 for a physical field in atomic units."""
    e = np.asarray(energies,float)
    if e.shape!=(5,) or not np.isfinite(e).all() or not np.isfinite(h) or h<=0:
        raise ValueError("Require five finite energies and a positive step")
    def pair(p,m,t):
        return np.array([(m-p)/(2*t),-((p-e[0])+(m-e[0]))/t**2])
    wide = pair(e[1],e[2],h)
    fine = pair(e[3],e[4],h/2)
    return np.array([wide,fine,(4*fine-wide)/3])
