"""Numerical limits and provenance of the final six chapters."""
import ast
import json
from pathlib import Path
import unittest

import nbformat
import numpy as np
from numpy.testing import assert_allclose
from scipy.linalg import expm
import molprops as mp

root = Path(__file__).resolve().parents[1]
folder = root/"benchmarks/panel"


def literal(number,key):
    book = next((root/"notebooks").glob(f"{number}-*.ipynb"))
    for cell in nbformat.read(book,as_version=4).cells:
        if cell.cell_type=="code":
            for node in ast.parse(cell.source).body:
                if isinstance(node,ast.Assign) and ast.unparse(node.targets[0])==key:
                    return ast.literal_eval(node.value)
    raise KeyError(key)


class Validation(unittest.TestCase):
    def test_projected_lambda_and_polynomial(self):
        T,idx,k = mp.cluster_matrix(np.array([[.13]]),np.full((1,1,1,1),-.02))
        self.assertEqual(k,2)
        assert_allclose((T@T@T).toarray(),0.)
        H = np.arange(16.).reshape(4,4)
        H = H+H.T
        bar = mp.similarity(H,T,k)
        assert_allclose(bar,expm(-T.toarray())@H@expm(T.toarray()),atol=1.e-12)
        # A known non-symmetric projected root with all excitations included.
        bar = np.array([[1.,3.,2.],[0.,4.,1.],[0.,0.,5.]])
        J,y = mp.projected_adjoint(bar,np.array([1,2]))
        assert_allclose(y,[-1.,-.25])
        assert_allclose(np.r_[1,y]@bar,np.r_[1,y])

    def test_halide_basis_available(self):
        from pyscf import gto
        for atom in ("H","Cl","Br","I"):
            with self.subTest(atom=atom):
                self.assertTrue(gto.basis.load("x2c-svpall",atom))

    def test_scalar_free_particle(self):
        S = np.eye(2)
        T = np.diag([.5,2.])
        c = 137.
        X,R,H,M = mp.scalar_decoupling(S,T,0*S,0*S,c)
        B = np.vstack([R,X@R])
        assert_allclose(mp.picture_even(X,R,S,T/(2*c*c)),S,atol=1.e-11)
        expected = c*c*(np.sqrt(1+2*np.diag(T)/c**2)-1)
        assert_allclose(B.T@H@B,np.diag(expected),atol=1.e-10)

    def test_bootstrap_and_stencil(self):
        mean,span = mp.paired_interval([1.,5.,9.],[0.,4.,8.])
        assert_allclose([mean,*span],1.)
        with self.assertRaises(ValueError):
            mp.paired_interval([1.,np.nan],[0.,2.])
        with self.assertRaises(ValueError):
            mp.axial_stencil([0]*5,0)
        t = np.array([0,.125,-.125,.0625,-.0625])
        route = mp.axial_stencil(3-2*t-4*t**2+7*t**3+t**4,.125)
        assert_allclose(route[2],[2.,8.])

    def test_inputs_and_splits(self):
        systems = json.loads((folder/"inputs.json").read_text())
        records = json.loads((folder/"psi4.json").read_text())["records"]
        for number in (55,56,58,60):
            molecules = literal(number,"molecules")
            for name,coords in molecules.items():
                self.assertEqual(coords,systems[name]["atoms"])
                self.assertEqual(systems[name]["charge"],-1 if name=="F-" else 0)
            if number in (58,60):
                expected = {name+"/"+b for name in molecules for b in ("cc-pvdz","aug-cc-pvdz")}
                refs = literal(number,"psi4_values")
                self.assertEqual(set(refs),expected)
                for key,pair in refs.items():
                    self.assertEqual(pair,[records[key][x] for x in ("mu","alpha")])
        for split in ("development","holdout"):
            self.assertEqual(literal(60,split),[k for k,v in systems.items() if v["split"]==split])
        self.assertEqual(set(molecules),set(literal(60,"development")+literal(60,"holdout")))

    def test_psi4_sign_and_curvature(self):
        records = json.loads((folder/"psi4.json").read_text())["records"]
        self.assertEqual(len(records),18)
        for name,item in records.items():
            with self.subTest(name=name):
                p,h = np.array(item["dipoles"]),item["step"]
                # Convert the program parameter to the physical field by swapping each pair.
                e = np.array(item["energies"])[[0,2,1,4,3]]
                target = [item["mu"],item["alpha"]]
                assert_allclose(mp.axial_stencil(e,h)[2],target,atol=2.e-5,rtol=0)
                alpha = (4*(p[4]-p[3])/h-(p[2]-p[1])/(2*h))/3
                assert_allclose([p[0],alpha],target,atol=1.e-12,rtol=0)

    def test_thermal_data(self):
        inputs = json.loads((root/"molecules/thermochemistry/gas.json").read_text())
        inputs["Acetone"] = json.loads((root/"molecules/validation/acetone.json").read_text())
        models = literal(59,"models")
        for key,model in models.items():
            for field in ("atoms","freq","masses"):
                self.assertEqual(model[field],inputs[key][field])
            self.assertLess(np.linalg.norm(inputs[key]["gradient"]),1.e-6)
            self.assertEqual(len(model["freq"]),3*len(model["atoms"])-6)
            self.assertGreater(min(model["freq"]),0.)
