"""Read one XYZ geometry in angstrom and rotate its static RHF response."""
import argparse
from pathlib import Path

import numpy as np
from pyscf import gto, scf

from molprops import dipole, rhf_response


def geometry(path):
    lines = path.read_text().splitlines()
    if len(lines)<3 or int(lines[0])!=len(lines)-2:
        raise ValueError("Provide one XYZ frame with a count and comment line")
    atoms = []
    for line in lines[2:]:
        symbol,x,y,z = line.split()
        xyz = np.array([x,y,z],float)
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite XYZ coordinates")
        atoms.append((symbol,xyz))
    return atoms


def solve(atoms,charge,basis):
    mol = gto.M(atom=atoms,charge=charge,basis=basis,unit="Angstrom",spin=0,verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
    if not mf.converged:
        raise RuntimeError("RHF did not converge")
    mu = sum(dipole(mol,mf.make_rdm1()))
    U,d = rhf_response(mf)
    alpha = -4*d.T@U
    np.testing.assert_allclose(alpha,alpha.T,atol=1.e-8,rtol=0)
    return mu,alpha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz",type=Path,nargs="?",default=Path(__file__).with_name("water.xyz"))
    parser.add_argument("--charge",type=int,default=0)
    parser.add_argument("--basis",default="cc-pvdz")
    parser.add_argument("--angle",type=float,default=31.,help="active rotation about y in degrees")
    parser.add_argument("--field",type=float,nargs=3,default=[0.,0.,.001],help="lab field xyz in au")
    args = parser.parse_args()
    if not np.isfinite([args.angle,*args.field]).all():
        parser.error("Use finite fields and angles")
    atoms = geometry(args.xyz)
    mu,alpha = solve(atoms,args.charge,args.basis)
    a = np.deg2rad(args.angle)
    c,s = np.cos(a),np.sin(a)
    R = np.array([[c,0,s],[0,1,0],[-s,0,c]])
    rotated = [(symbol,R@point) for symbol,point in atoms]
    mu_r,alpha_r = solve(rotated,args.charge,args.basis)
    np.testing.assert_allclose(mu_r,R@mu,atol=2.e-6,rtol=0)
    np.testing.assert_allclose(alpha_r,R@alpha@R.T,atol=3.e-5,rtol=0)
    print("Original dipole (e bohr)",mu,"\nOriginal alpha (au)\n",alpha)
    print("Rotated dipole (e bohr)",mu_r,"\nRotated alpha (au)\n",alpha_r)
    print("Induced dipole in fixed lab field, linear term (e bohr)",alpha_r@args.field)


if __name__=="__main__":
    main()
