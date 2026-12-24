"""Rebuild the Chapter 47–48 geometries and optional formaldehyde Hessians."""
import argparse
import json
from pathlib import Path

import numpy as np
from pyscf import scf,gto,lib
from scipy.optimize import minimize
from scipy.linalg import eigh
from molprops import normal_modes

folder = Path(__file__).resolve().parents[1]/"molecules/excited"


def evaluate(symbols,R,basis,state):
    m = gto.M(atom=list(zip(symbols,R)),unit="Bohr",basis=basis,verbose=0)
    f = scf.RHF(m).run(conv_tol=1e-12,conv_tol_grad=1e-8)
    assert f.converged
    if not state:
        return f.e_tot,f.nuc_grad_method().kernel(),0.
    td = f.TDA()
    a,_ = td.get_ab()
    no,nv = a.shape[:2]
    e,y = eigh(a.reshape(no*nv,-1),driver="evd")
    assert e[1]-e[0]>1e-5 and e[0]>0
    amp = (y[:,0].reshape(no,nv)/np.sqrt(2),0)
    g = td.nuc_grad_method()
    g.cphf_conv_tol = 1e-10
    return f.e_tot+e[0],g.kernel(xy=amp),e[1]-e[0]


def relax_singlet(obj,x0):
    """Switch to gradient extrapolation when energy differences lose precision."""
    history = []

    class SmallGradient(Exception):
        pass

    def store(x):
        e,g = obj(x)
        history.append((x.copy(),g.copy(),e))
        if np.linalg.norm(g)<2.8e-5:
            raise SmallGradient
        return e,g

    try:
        minimize(store,x0,jac=True,method="BFGS",options={"gtol":3e-6,"maxiter":85})
    except SmallGradient:
        pass

    for iteration in range(16):
        x,g,e = history[-1]
        if np.linalg.norm(g)<1.e-5:
            return x,e,g
        if np.linalg.norm(g)>1.e-4:
            raise RuntimeError("BFGS stopped far from stationarity")
        prev = history[-20:-1]
        if prev:
            dg = np.stack([h[1]-g for h in prev])
            dx = np.stack([h[0]-x for h in prev])
            weights = np.linalg.lstsq(dg.T,-g,rcond=1e-5)[0]
            step = weights@dx
        else:
            step = -g
        if iteration:
            step -= .7*g
        if np.linalg.norm(step)>.002:
            step = -g
        new = x+step
        e,g = obj(new)
        history.append((new,g,e))
    raise RuntimeError("Inspect the residual gradient and state identity")



def optimize(name,out):
    basis = "sto-3g" if name=="coumarin" else "6-31g*"
    orig = gto.M(atom=str(folder/(name+".xyz")),basis=basis,verbose=0)
    symbols = [orig.atom_symbol(i) for i in range(orig.natm)]
    R = orig.atom_coords()
    masses = np.array([{"C":12.,"H":1.00782503223,"O":15.99491461957}[s] for s in symbols])
    for state in (0,1):
        if state and name=="form":
            R[2:,1] += .6
        if state and name=="coumarin":
            R = np.array(json.loads((folder/"seed.json").read_text()))

        def obj(x):
            E,g,gap = evaluate(symbols,x.reshape(-1,3),basis,state)
            print(name,state,round(E,9),np.linalg.norm(g),gap,flush=True)
            return E,g.ravel()

        if state and name=="coumarin":
            x,energy,gradient = relax_singlet(obj,R.ravel())
        else:
            res = minimize(obj,R.ravel(),jac=True,method="BFGS",options={"gtol":3.e-7,"maxiter":85})
            print(res.message,flush=True)
            x,energy,gradient = res.x,res.fun,res.jac
        R = x.reshape(-1,3)
        assert np.linalg.norm(gradient)<1e-5
        info = dict(R=R.tolist(),symbols=symbols,energy=float(energy),g=gradient.tolist())
        if name=="form":
            K = np.array([(obj(x+s)[1]-obj(x-s)[1])/.002 for s in np.eye(R.size)*.001])
            assert abs(K-K.T).max()<1e-5
            freq,L,_ = normal_modes(.5*(K+K.T),R,masses)
            assert min(freq)>0
            info.update(K=K.tolist(),freq=freq.tolist(),L=L.tolist())
        (out/f"{name}{state}.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("system",choices=("form","coumarin"))
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    if args.output.resolve()==folder.resolve():
        parser.error("Choose a separate output directory")
    args.output.mkdir(parents=True,exist_ok=True)
    lib.num_threads(1)
    optimize(args.system,args.output)
