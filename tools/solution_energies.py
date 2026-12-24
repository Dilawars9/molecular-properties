"""Regenerate Chapter 53–54 single points. Run from the project root."""
import argparse
from pathlib import Path
import json
import numpy as np
from pyscf import lib, gto, dft, solvent

folder = Path(__file__).resolve().parents[1]/"molecules/thermochemistry"


def solve_point(atoms,charge,spin,eps,diffuse):
    basis = {s:("6-31+g*" if diffuse and s in ("C","O","N") else "6-31g*")
             for s,_ in atoms}
    mol = gto.M(atom=atoms,charge=charge,spin=spin,basis=basis,unit="Angstrom",verbose=0)
    def build():
        f = (dft.UKS(mol) if spin else dft.RKS(mol)).density_fit(auxbasis="def2-universal-jfit")
        f.xc = "PBE"
        f.grids.level = 1
        f.conv_tol = 1.e-9
        f.max_cycle = 100
        return f
    vacuum = build()
    vacuum.kernel()
    assert vacuum.converged
    pcm = solvent.PCM(mol)
    pcm.method,pcm.eps,pcm.lebedev_order,pcm.vdw_scale = "C-PCM",eps,17,1.2
    liquid = build().PCM(pcm)
    liquid.kernel(dm0=vacuum.make_rdm1())
    assert liquid.converged
    return dict(gas=float(vacuum.e_tot),solution=float(liquid.e_tot),
                polarization=float(liquid.with_solvent.e),eps=eps,diffuse=diffuse,
                charge=charge,spin=spin,nao=mol.nao_nr(),electrons=mol.nelectron,
                s2=[float(f.spin_square()[0]) for f in (vacuum,liquid)])


def run(folder_out,systems):
    coords = json.loads((folder/"structures.json").read_text())
    folder_out.mkdir(exist_ok=True,parents=True)
    for system in systems:
        for diffuse in ([False,True] if system in ("BQ","Fc","MeBQ") else [True]):
            for label in coords[system]:
                atoms,q,spin = coords[system][label]
                name = f"{system}-{label}-{'plus' if diffuse else 'base'}"
                file = folder_out/(name+".json")
                if file.exists():
                    continue
                print("Computing",name,flush=True)
                result = solve_point(atoms,q,spin,35.94 if system in ("BQ","Fc","MeBQ") else 78.36,diffuse)
                print(name,result,flush=True)
                file.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("systems",nargs="+")
    args = p.parse_args()
    lib.num_threads(1)
    run(args.output,args.systems)
