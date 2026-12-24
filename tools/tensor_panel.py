"""Calculate or compare the signed molecular vectors in benchmarks/tensors."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"benchmarks/tensors"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def slopes(dipoles,h):
    """Physical field order 0, +h, -h, +h/2, -h/2."""
    p = np.asarray(dipoles)
    if p.shape!=(5,3) or not np.isfinite(p).all() or not np.isfinite(h) or h<=0:
        raise ValueError("Require five finite dipole vectors and a positive step")
    return (4*(p[3]-p[4])/h-(p[1]-p[2])/(2*h))/3


def pyscf_case(case,spec):
    from pyscf import gto, scf
    from molprops import dipole, rhf_response
    mol = gto.M(atom=case["atoms"],basis=spec["basis"],unit=spec["unit"],
                charge=spec["charge"],spin=case["spin"],verbose=0)
    def solve(field=0.,guess=None):
        f = (scf.UHF if mol.spin else scf.RHF)(mol)
        if field:
            core = f.get_hcore()+field*mol.intor("int1e_r")[2]
            f.get_hcore = lambda *args: core
        f.conv_tol,f.conv_tol_grad,f.max_cycle = 1.e-12,1.e-8,150
        f.kernel(dm0=guess)
        if not f.converged:
            raise RuntimeError("Unconverged SCF")
        D = f.make_rdm1()
        mu = sum(dipole(mol,D.sum(axis=0) if mol.spin else D))
        return f,mu
    f,mu = solve()
    record = dict(mu=mu.tolist(),nao=mol.nao,cycles=f.cycles)
    if mol.spin:
        samples = [mu.tolist()]
        for sign in (1,-1,.5,-.5):
            g,p = solve(sign*spec["step"],f.make_rdm1())
            samples.append(p.tolist())
        record.update(dipoles=samples,s2=float(f.spin_square()[0]),
                      alpha_z=slopes(samples,spec["step"]).tolist())
    else:
        U,d = rhf_response(f)
        tensor = -4*d.T@U
        np.testing.assert_allclose(tensor,tensor.T,rtol=0,atol=1.e-8)
        record.update(alpha=tensor.tolist(),alpha_z=tensor[:,2].tolist(),
                      hessian_bytes=8*len(U)**2)
    return record


def psi4_case(case,spec):
    import psi4
    lines = [f"{spec['charge']} {case['spin']+1}","units "+spec["unit"],
             "symmetry c1","no_com","no_reorient"]
    lines.extend(f"{s} {x:.11f} {y:.11f} {z:.11f}" for s,(x,y,z) in case["atoms"])
    mol = psi4.geometry("\n".join(lines))
    psi4.set_options(dict(basis=spec["basis"],reference="uhf" if case["spin"] else "rhf",
                           scf_type="pk",puream=True,guess="sad",maxiter=150,
                           e_convergence=1.e-12,d_convergence=1.e-10,
                           perturb_h=True,perturb_with="dipole"))
    h = spec["step"]
    energies,points = [],[]
    for s in [0.,h,-h,h/2,-h/2]:
        # The Psi4 perturbation parameter has the opposite sign to the physical field.
        psi4.set_options({"perturb_dipole":[0.,0.,-s]})
        energy,f = psi4.energy("scf",molecule=mol,return_wfn=True)
        energies.append(float(energy))
        points.append(np.asarray(f.variable("SCF DIPOLE")).tolist())
        psi4.core.clean()
    return dict(energies=energies,dipoles=points,mu=points[0],alpha_z=slopes(points,h).tolist())


def calculate(engine,out):
    if out.exists():
        raise FileExistsError("Choose a new output file to preserve earlier predictions")
    if engine=="pyscf":
        import pyscf
        pyscf.lib.num_threads(1)
        run,version = pyscf_case,pyscf.__version__
    else:
        import psi4
        psi4.set_num_threads(1)
        psi4.set_memory("1 GiB")
        psi4.core.set_output_file(str(out.with_suffix(".log")),False)
        run,version = psi4_case,psi4.__version__
    source = ROOT/"inputs.json"
    spec = json.loads(source.read_text())
    records,failures = {},{}
    for name,case in spec["cases"].items():
        t = perf_counter()
        try:
            result = run(case,spec)
            if name=="LiH" and engine=="psi4":
                # Preserve the name-only comparison. Match PySCF's Li d exponent.
                original = result
                result = run(case,dict(spec,basis="cc-pvdz-canonical"))
                result.update(basis="cc-pvdz-canonical",name_only=original)
            result["seconds"] = round(perf_counter()-t,3)
            records[name] = result
            print(name,result["mu"],result["alpha_z"],flush=True)
        except Exception as error:
            failures[name] = f"{type(error).__name__}: {error}"
            print(name,failures[name],file=sys.stderr)
    data = dict(engine=engine,version=version,threads=1,inputs_sha256=digest(source),
                records=records,failures=failures)
    out.write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    if failures:
        raise RuntimeError("Incomplete run. See the failures field")


def compare(prediction,reference):
    source = ROOT/"inputs.json"
    spec = json.loads(source.read_text())
    tables = []
    for path,engine in [(prediction,"pyscf"),(reference,"psi4")]:
        data = json.loads(path.read_text())
        if data["engine"]!=engine or data["inputs_sha256"]!=digest(source):
            raise ValueError("Engine or input revision changed")
        if data["failures"] or set(data["records"])!=set(spec["cases"]):
            raise ValueError("Incomplete panel")
        tables.append(data["records"])
    report = {}
    for name in spec["cases"]:
        report[name] = {}
        for key,tol in spec["thresholds"].items():
            p,r = (np.asarray(t[name][key]) for t in tables)
            if p.shape!=(3,) or r.shape!=(3,) or not np.all(abs(p-r)<=tol):
                raise ValueError(f"{name} {key} outside tolerance: {p-r}")
            report[name][key] = (p-r).tolist()
    return report


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("pyscf","psi4","check"))
    parser.add_argument("--out",type=Path)
    parser.add_argument("--prediction",type=Path,default=ROOT/"pyscf.json")
    parser.add_argument("--reference",type=Path,default=ROOT/"psi4.json")
    args = parser.parse_args()
    if args.action=="check":
        print(json.dumps(compare(args.prediction,args.reference),indent=2))
    elif args.out is None:
        parser.error("Supply --out with a new output file")
    else:
        calculate(args.action,args.out)
