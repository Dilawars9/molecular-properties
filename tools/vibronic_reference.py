"""Re-evaluate 28 final states independently with Psience. See molecules/excited."""
from itertools import combinations_with_replacement
from pathlib import Path
import json
import numpy as np
from scipy.constants import physical_constants
from Psience.Vibronic import FranckCondonModel
from molprops import duschinsky, fc_amplitudes

folder = Path(__file__).resolve().parents[1]/"molecules/excited"
g,e = [json.loads((folder/f"form{i}.json").read_text()) for i in (0,1)]
mass = np.array([12.,15.99491461957,1.00782503223,1.00782503223])
J,K,order,_ = duschinsky(*[np.array(m[k]) for k in ("R","L") for m in (g,e)],mass)
scale = physical_constants["hartree-inverse meter relationship"][0]/100
wg,we = np.array(g["freq"])/scale,np.array(e["freq"])[order]/scale
n = len(K)
I = np.eye(n)
states = np.array([np.bincount(idx,minlength=n) for total in range(3)
                   for idx in combinations_with_replacement(range(n),total)])
values = FranckCondonModel.eval_fcf_overlaps(
    np.zeros((1,n),int),wg,I,I,np.zeros(n),states,we,J.T,J,-J.T@K,
    rotation_order="es",rotation_center="gs",include_rotation=True,logger=False)
prob = np.array(values).ravel()**2
print(json.dumps({"quanta":states.tolist(),"probability":prob.tolist()},indent=2))
ref = json.loads((folder/"psience.json").read_text())
np.testing.assert_array_equal(states,ref["quanta"])
ours = fc_amplitudes(wg,we,J,K,2)
for sample in (ref["probability"],[ours[tuple(k)]**2 for k in states]):
    np.testing.assert_allclose(prob,sample,atol=1.e-9,rtol=0)
