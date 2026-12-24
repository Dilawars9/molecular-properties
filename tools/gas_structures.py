"""Prepare the four RHF/cc-pVDZ stationary structures for Chapters 49–50."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from pyscf import gto,scf,lib
from molprops import normal_modes

ammonia = [("N",[0.,0.,0.])]+[("H",[.94*np.cos(a),.94*np.sin(a),-.38])
                               for a in np.arange(3)*2*np.pi/3]
water = [("O",[0.,0.,2.96]),("H",[0.,0.,2.]),("H",[.91,.13,3.21])]
start = {"N2":[("N",[0.,0.,0.]),("N",[0.,0.,1.10])],"H2O":water,
         "NH3":ammonia,"complex":ammonia+water}


def optimize(atoms):
    symbols = [s for s,x in atoms]
    initial = np.array([x for s,x in atoms])/lib.param.BOHR

    def solve(x):
        m = gto.M(atom=list(zip(symbols,x.reshape(-1,3))),unit="Bohr",basis="cc-pvdz",verbose=0)
        f = scf.RHF(m).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
        assert f.converged
        return f

    def obj(x):
        f = solve(x)
        return f.e_tot,f.nuc_grad_method().kernel().ravel()

    result = minimize(obj,initial.ravel(),jac=True,method="BFGS",options={"gtol":1.e-7,"maxiter":160})
    f = solve(result.x)
    R = f.mol.atom_coords()
    H = f.Hessian().kernel().transpose(0,2,1,3).reshape(R.size,R.size)
    masses = f.mol.atom_mass_list(isotope_avg=True)
    freq = normal_modes(H,R,masses)[0]
    print(symbols,result.message,np.linalg.norm(result.jac),freq,flush=True)
    assert np.linalg.norm(result.jac)<1.e-6 and min(freq)>0
    return dict(atoms=list(zip(symbols,R.tolist())),freq=freq.tolist(),
                masses=masses.tolist(),energy=f.e_tot,gradient=result.jac.tolist())


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    out = parser.parse_args().output
    out.mkdir(exist_ok=True,parents=True)
    lib.num_threads(1)
    data = {key:optimize(atoms) for key,atoms in start.items()}
    (out/"gas.json").write_text(json.dumps(data,indent=2)+"\n")
