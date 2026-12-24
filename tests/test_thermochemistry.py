"""Analytic limits and provenance for Chapters 49–54."""
import ast
import json
from pathlib import Path
import unittest

import nbformat
import numpy as np
from numpy.testing import assert_allclose
from scipy import constants as c
import molprops as mp

root = Path(__file__).resolve().parents[1]
folder = root/"molecules/thermochemistry"


def assignment(number,key):
    path = next((root/"notebooks").glob(f"{number}-*.ipynb"))
    for cell in nbformat.read(path,as_version=4).cells:
        if cell.cell_type=="code":
            for node in ast.parse(cell.source).body:
                if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])==key:
                    return node.value
    raise KeyError(key)


class Thermal(unittest.TestCase):
    def test_derivative_and_symmetry(self):
        args = ([14.,14.],[np.nan,60.,60.],[2360.])
        def state(T,sigma=2):
            return mp.gas_thermo(*args,sigma,T,1.e5)
        for T in (150.,450.,1000.):
            ref = state(T)
            a,b = state(T+.01),state(T-.01)
            self.assertAlmostEqual((a["H"]-b["H"])/.02,ref["Cp"],places=6)
            self.assertAlmostEqual((b["G"]-a["G"])/.02,ref["S"],places=6)
            self.assertAlmostEqual(ref["H"]-ref["U"],c.R*T)
            self.assertAlmostEqual(state(T,1)["S"]-ref["S"],c.R*np.log(2))
        with self.assertRaises(ValueError):
            mp.gas_logs(args[0],args[1],[0.],2,300,1e5)

    def test_rotor_spectrum_and_shift(self):
        v = np.zeros(24)
        E,U = mp.rotor_levels(v,2.,101)
        factor = c.hbar**2*c.N_A/(4*c.atomic_mass*1e-17)
        assert_allclose(E[:9],np.array([0,1,1,4,4,9,9,16,16])*factor,atol=1e-10)
        F,S,p = mp.thermal_levels(E,300.)
        assert_allclose(U**2@p,1./len(E),atol=1e-12)
        A,B,q = mp.thermal_levels(E+7.,300.)
        self.assertAlmostEqual(A-F,7.)
        self.assertAlmostEqual(B,S)
        assert_allclose(p,q,atol=1.e-14)
        phi = np.linspace(0.,2*np.pi,len(v),endpoint=False)
        barrier = 3.*(1.-np.cos(3*phi))
        E1,_ = mp.rotor_levels(barrier,2.,101)
        E2,_ = mp.rotor_levels(np.roll(barrier,3),2.,101)
        assert_allclose(E1[:10],E2[:10],atol=1.e-10)

    def test_pcm_and_transfer(self):
        S = np.array([[2.,.1],[.1,1.]])
        v = np.array([.1,-.2])
        q,w = mp.cpcm_charge(S,v,5.)
        assert_allclose(S@q,-.8*v)
        self.assertAlmostEqual(q@S@q/1.6+q@v,w)
        self.assertLess(w,0.)
        T = 298.15
        self.assertAlmostEqual(mp.standard_shift(T,1000*c.R*T),0.)
        weights = mp.conformer_populations([0.,1.],[1,2],T)
        F,p = mp.transfer_ensemble(weights,[3.,-1.],T)
        assert_allclose(p,mp.conformer_populations([3.,0.],[1,2],T))
        self.assertLess(F,weights@[3.,-1.])
        with self.assertRaises(ValueError):
            mp.transfer_ensemble([1.,1.],[3.,-1.],T)

    def test_electron_and_proton_cycles(self):
        ox,red = [0.,0.,0,0],[0.,-.01,-1,1]
        v = mp.redox_terms(ox,red,298.15)
        self.assertAlmostEqual(mp.relative_voltage(v,[0.,0.,v[2]]).sum(),
                               .01*c.physical_constants["Hartree energy in eV"][0])
        with self.assertRaises(ValueError):
            mp.redox_terms(red,ox,298.15)
        G = mp.proton_groups([0.,5.,5.,10.],[0,1,1,2],[1,1,1,1],298.15)
        delta = np.diff(G)*1000/(c.R*298.15*np.log(10))
        self.assertAlmostEqual(delta[1]-delta[0],np.log10(4))
        assert_allclose(mp.proton_fractions(delta,delta.mean()),[.25,.5,.25])
        assert_allclose(mp.proton_fractions([7.],[-900.,900.]),[[1.,0.],[0.,1.]])
        with self.assertRaises(ValueError):
            mp.proton_groups([0.,1.],[0,2],[1,1],300.)

    def test_gas_and_scans(self):
        gas = json.loads((folder/"gas.json").read_text())
        for number in (49,50):
            data = assignment(number,"gas")
            for key,value in zip(data.keys,data.values):
                ref = gas[key.value]
                item = {k.arg:ast.literal_eval(k.value) for k in value.keywords}
                self.assertLess(np.linalg.norm(ref["gradient"]),1e-6)
                self.assertGreater(min(ref["freq"]),0.)
                self.assertAlmostEqual(item["energy"],ref["energy"],places=10)
                assert_allclose(item["freq"],ref["freq"],atol=1e-7,rtol=0)
                assert_allclose(item["masses"],ref["masses"])
                assert_allclose([x for s,x in item["atoms"]],[x for s,x in ref["atoms"]],atol=1e-10)
        scans = assignment(51,"scans")
        for key,value in zip(scans.keys,scans.values):
            name = {"n-Butane":"butane","Ethanol":"ethanol"}[key.value]
            rows = json.loads((folder/(name+".json")).read_text())["rows"]
            self.assertEqual([r[0] for r in rows],list(range(-180,180,5)))
            self.assertLess(max(abs((r[0]-r[1]+180)%360-180) for r in rows),.01)
            assert_allclose(ast.literal_eval(value.args[0]),[r[2] for r in rows],atol=1e-7,rtol=0)
            if name=="ethanol":
                self.assertEqual(json.loads(json.dumps(ast.literal_eval(assignment(52,"ethanol")))),
                                 [rows[i][3] for i in (0,24,48)])

    def test_electronic_archive(self):
        energies = json.loads((folder/"electronic.json").read_text())
        xyz = json.loads((folder/"structures.json").read_text())
        seen = set()
        for number,system in [(53,"BQ"),(54,"acetate")]:
            source = ast.literal_eval(assignment(number,"rebuild"))
            self.assertEqual(json.loads(json.dumps(source)),xyz[system])
            for key,data in ast.literal_eval(assignment(number,"entries")).items():
                seen.add(key)
                molecule,state,basis = key.split("-")
                rec = energies[key]
                _,charge,spin = xyz[molecule][state]
                self.assertEqual((rec["charge"],rec["spin"]),(charge,spin))
                self.assertEqual(rec["diffuse"],basis=="plus")
                self.assertEqual(rec["eps"],35.94 if number==53 else 78.36)
                tail = [spin,*rec["s2"]] if number==53 else [rec["electrons"]]
                assert_allclose(data,[rec["gas"],rec["solution"],charge,*tail],atol=1.e-11,rtol=0)
        self.assertEqual(set(energies),seen)
