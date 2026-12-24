"""Regenerate the Chapter 59 RHF/cc-pVDZ acetone structure and vibrations."""
from pathlib import Path
import json
import sys
from gas_structures import optimize
from pyscf import lib

root = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    if lib.num_threads()!=1:
        lib.num_threads(1)
    inputs = json.loads((root/"molecules/thermochemistry/structures.json").read_text())
    result = optimize(inputs["acetone"]["neutral"][0])
    Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
