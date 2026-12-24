"""Capture one saved calculation per section and check the archived tensor residuals."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from .tensor_panel import ROOT, compare
else:
    from tensor_panel import ROOT, compare

REPO = ROOT.parents[1]
# Number, zero-based cell, unique numeric token, quantity, units, system, method,
# basis, solver or comparison, state, supporting files.
TARGETS = [
    (1,6,"-0.2336005","mu_z","D","CO","RHF","cc-pVDZ","AO contraction and rotation","ground",[]),
    (7,4,"0.809090509356235","mu_z","e bohr","H2O","RHF","cc-pVDZ","AO contraction and quadrature","ground",[]),
    (14,8,"5.0853895","alpha_zz","au","H2O","RHF","cc-pVDZ","static CPHF","ground",[]),
    (19,4,"656.5731904","bending frequency (twice)","cm^-1","CO2","RHF","6-31G","projected harmonic Hessian","ground",[]),
    (27,6,"31.3815","isotropic H shielding","ppm","H2O","RHF","cc-pVDZ","GIAO and PySCF Properties","ground",[]),
    (31,6,"8.6390177","vertical root","eV","H2O","TDHF","aug-cc-pVDZ","paired modes","S0 -> first singlet",[]),
    (42,6,"0.022821012720613335","intermolecular saddle density","e/bohr^3","water dimer","RHF","cc-pVDZ","Newton and Critic2 on same density","ground",["benchmarks/critic2/saddles.csv","benchmarks/critic2/water-dimer.wfn"]),
    (48,10,"0.0907526","vacuum probability","1","H2CO","RHF/CIS","6-31G*","harmonic overlap and Psience","S0 v=0 -> S1 v=0",["molecules/excited/form0.json","molecules/excited/form1.json","molecules/excited/psience.json"]),
    (49,8,"-31.850024056286852","G minus electronic energy","kJ/mol","N2","RHF","cc-pVDZ","RRHO and ASE","ground",["molecules/thermochemistry/gas.json"]),
    (60,10,"8.0484767","alpha_zz","au","H2O","RHF","aug-cc-pVDZ","CPHF and Psi4 field differences","ground",["benchmarks/panel/inputs.json","benchmarks/panel/psi4.json"]),
]


def evidence():
    records = []
    for i,idx,token,key,units,molecule,method,basis,solver,state,files in TARGETS:
        path = next((REPO/"notebooks").glob(f"{i:02}-*.ipynb"))
        cells = json.loads(path.read_text())["cells"]
        source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"]=="code")
        raw = "".join("".join(o.get("text",[])) for o in cells[idx]["outputs"])
        if token not in raw:
            raise ValueError(f"Review changed value in {path.name} cell {idx}")
        records.append(dict(chapter=f"{i:02}",kind="computed",system=molecule,
            method=method,basis=basis,auxiliary_basis=None,solver=solver,charge=0,spin_2S=0,
            state=state,phase="isolated" if i!=49 else "ideal gas",
            temperature_K=298.15 if i==49 else None,pressure_Pa=100000 if i==49 else None,
            origin="fixed notebook frame" if i in (1,7,14,42,60) else None,
            frequency_au=0 if i in (14,60) else None,damping_au=None,
            property=key,units=units,value=float(token),uncertainty="printed precision only",
            notebook=path.relative_to(REPO).as_posix(),cell_zero_based=idx,
            input_code_sha256=sha256(source.encode()).hexdigest(),output=raw,
            supporting_sha256={f:sha256((REPO/f).read_bytes()).hexdigest() for f in files}))
    return {"schema":1,"records":records}


def residuals():
    a,b = [json.loads((ROOT/f).read_text())["records"] for f in ("pyscf.json","psi4.json")]
    spec = json.loads((ROOT/"inputs.json").read_text())
    scores = compare(ROOT/"pyscf.json",ROOT/"psi4.json")
    rows = []
    for name,case in spec["cases"].items():
        geometry = json.dumps(case["atoms"],separators=(",",":")).encode()
        rows.append(dict(system=name,group=case["group"],geometry_bohr_sha256=sha256(geometry).hexdigest(),
            charge=spec["charge"],spin_2S=case["spin"],multiplicity=case["spin"]+1,
            basis_pyscf=spec["basis"],basis_psi4=b[name].get("basis",spec["basis"]),
            method="UHF" if case["spin"] else "RHF",state="ground reference",phase="isolated",
            origin_bohr=[0,0,0],temperature_K=None,grid=None,auxiliary_basis=None,
            frequency_au=0,damping_au=0,step_au=spec["step"],units="atomic",
            uncertainty="numerical acceptance limits",converged=True,
            pyscf_cycles=a[name]["cycles"],pyscf_seconds=a[name]["seconds"],
            psi4_seconds=b[name]["seconds"],dense_matrix_bytes=a[name].get("hessian_bytes"),
            signed=scores[name],absolute={k:list(map(abs,v)) for k,v in scores[name].items()},
            failures=["name-only basis mismatch"] if "name_only" in b[name] else []))
    return {"schema":1,"thresholds":spec["thresholds"],"records":rows}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    args = parser.parse_args()
    for path,data in [(REPO/"data/evidence.json",evidence()),(ROOT/"residuals.json",residuals())]:
        text = json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False)+"\n"
        if args.build:
            path.write_text(text)
        elif path.read_text()!=text:
            raise SystemExit(f"Review changes and run python tools/evidence.py --build for {path}")
        print(f"Verified {len(data['records'])} records in {path.name}")
