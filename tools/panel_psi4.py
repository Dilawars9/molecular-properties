"""Independent RHF reference for Chapters 58 and 60. Run in a Psi4 environment."""
from pathlib import Path
from time import perf_counter
import json
import sys
import numpy as np
import psi4

inputs = Path(__file__).resolve().parents[1]/"benchmarks/panel/inputs.json"


def reference(item,basis,h=.001):
    # Positive Psi4 perturb_dipole corresponds to the negative physical field.
    lines = [str(item["charge"])+" 1","units bohr","symmetry c1","no_com","no_reorient"]
    lines.extend(f"{s} {x:.11f} {y:.11f} {z:.11f}" for s,(x,y,z) in item["atoms"])
    m = psi4.geometry("\n".join(lines))
    psi4.set_options(dict(basis=basis,reference="rhf",scf_type="pk",puream=True,guess="sad",
                           e_convergence=1e-12,d_convergence=1e-10,maxiter=150,
                           perturb_h=True,perturb_with="dipole"))
    start = perf_counter()
    energies,dipoles = [],[]
    for t in [0.,h,-h,h/2,-h/2]:
        psi4.set_options({"perturb_dipole":[0.,0.,t]})
        energy,wfn = psi4.energy("scf",molecule=m,return_wfn=True)
        energies.append(float(energy))
        dipoles.append(float(wfn.variable("SCF DIPOLE")[2]))
        psi4.core.clean()
    e,p = np.array(energies),np.array(dipoles)
    alpha = (4*(p[4]-p[3])/h-(p[2]-p[1])/(2*h))/3
    slope = (4*(e[3]-e[4])/h-(e[1]-e[2])/(2*h))/3
    curvature = -(16*(e[3]+e[4]-2*e[0])-(e[1]+e[2]-2*e[0]))/(3*h*h)
    np.testing.assert_allclose([slope,curvature],[p[0],alpha],atol=2.e-5,rtol=0)
    return dict(mu=p[0],alpha=alpha,seconds=round(perf_counter()-start,3),
                step=h,energies=energies,dipoles=dipoles)


if __name__=="__main__":
    out = Path(sys.argv[1])
    psi4.set_num_threads(1)
    psi4.set_memory("1 GiB")
    psi4.core.set_output_file(str(out.with_suffix(".log")),False)
    result = dict(engine=psi4.__version__,threads=1,records={})
    for key,item in json.loads(inputs.read_text()).items():
        for basis in ["cc-pvdz","aug-cc-pvdz"]:
            data = reference(item,basis)
            print(key,basis,data["mu"],data["alpha"],flush=True)
            result["records"][key+"/"+basis] = data
            out.write_text(json.dumps(result,indent=2)+"\n")
