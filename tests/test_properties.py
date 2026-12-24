"""Independent checks on the numerical kernels and the saved educational artifacts."""
import ast
import inspect
from pathlib import Path
import unittest

import nbformat
import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

import molprops
from molprops import core as mp

root = Path(__file__).resolve().parents[1]


class Properties(unittest.TestCase):
    def test_metric_complex_and_trace_order(self):
        S = np.array([[1.,.3],[.3,1.]])
        U = np.array([[1,1j],[1j,1]])/np.sqrt(2)
        C = np.linalg.solve(np.linalg.cholesky(S).T,U)
        D = mp.density(C,[1.,0.])
        Y = np.array([[0,-1j],[1j,0]])
        assert_allclose(D@S@D,D,atol=1e-12)
        assert_allclose(mp.expectation(D,np.stack([S,Y])),[1,np.vdot(C[:,0],Y@C[:,0])])
        with self.assertRaises(ValueError):
            mp.density(C,[2,-1])

    def test_rotation(self):
        U = mp.rotate_y(90)
        assert_allclose(U@[0,0,1],[1,0,0],atol=1e-12)
        assert_allclose(U.T@U,np.eye(3),atol=1e-12)

    def test_signed_charges_translation(self):
        xyz = np.array([[1.,2.,0.],[-1.,.2,1.],[.5,0.,1.]])
        charges = np.array([2.,-1.,.5])
        def raw(X):
            return (charges.sum(), charges@X, X.T@(charges[:,None]*X),
                    np.einsum("a,ai,aj,ak->ijk",charges,X,X,X))
        a = np.array([.7,-1.2,.3])
        predicted = mp.shift_moments(*raw(xyz),a)
        for x,y in zip(predicted,raw(xyz-a)):
            assert_allclose(x,y,atol=1e-12)
        assert_allclose(np.trace(mp.quadrupole(predicted[2])),0,atol=1e-12)
        assert_allclose(np.einsum("iik->k",mp.octupole(predicted[3])),0,atol=1e-12)

    def test_pair_phase(self):
        D,G = mp.singlet_rdms(np.diag([.6,-.8]))
        D2,G2 = mp.singlet_rdms(np.diag([.6,.8]))
        assert_allclose(D,D2)
        assert_allclose(np.einsum("pqrr->pq",G),D)
        self.assertAlmostEqual(G[0,1,0,1],-G2[0,1,0,1])
        with self.assertRaises(ValueError):
            mp.singlet_rdms(np.eye(2))

    def test_response(self):
        r = np.zeros((3,2,2))
        r[:,0,1] = r[:,1,0] = [1.,-2.,0.]
        _,A = mp.field_response(np.array([-1.,1.]),np.eye(2),r)
        assert_allclose(A[0],[[1,-2,0],[-2,4,0],[0,0,0]])
        with self.assertRaises(ValueError):
            mp.field_response([1.,1.],np.eye(2),r)

    def test_field_and_slope(self):
        def energy(x):
            return 3.-2*x-4*x**2+x**3
        self.assertAlmostEqual(mp.finite_field(energy,.01)[2],2.)
        self.assertAlmostEqual(mp.curvature(energy(-.01),energy(0),energy(.01),.01),-8.)
        assert_allclose(mp.eigen_slope(np.array([.5]),-2.,np.array([[4.]]),np.array([[6.]])),[1,3])
        with self.assertRaises(ValueError):
            mp.finite_field(energy,0.)

    def test_molecular_regression(self):
        m = gto.M(atom="C 0 0 0; O 0 0 1.16; O 0 0 -1.16",basis="cc-pvdz",verbose=0)
        w = scf.RHF(m).run(conv_tol=1e-12)
        self.assertTrue(w.converged)
        D = mp.density(w.mo_coeff,w.mo_occ)
        q,mu,M,T = mp.moments(m,D)
        assert_allclose([q,*mu],0,atol=1e-7)
        self.assertAlmostEqual(mp.quadrupole(M)[2,2],-3.9598374,places=5)
        a = np.array([.1,.3,-.4])
        moved = mp.shift_moments(q,mu,M,T,a)
        for x,y in zip(mp.moments(m,D,a),moved):
            assert_allclose(x,y,atol=1e-8)
        assert_allclose(sum(mp.dipole(m,D,a)),mu,atol=1e-8)

    def test_standalone_definitions(self):
        functions = {k:ast.dump(ast.parse(inspect.getsource(v)).body[0])
                     for k,v in inspect.getmembers(mp,inspect.isfunction)}
        self.assertEqual(len(functions),113)
        self.assertEqual(set(functions),set(dict(inspect.getmembers(molprops,inspect.isfunction))))
        for name in functions:
            f = getattr(mp,name)
            self.assertIs(f,getattr(molprops,name))
            self.assertTrue(f.__module__.startswith("molprops."))
            self.assertNotEqual(f.__module__,"molprops.core")
            self.assertIs(f,getattr(inspect.getmodule(f),name))
        used = set()
        for path in sorted((root/"notebooks").glob("*.ipynb")):
            book = nbformat.read(path,as_version=4)
            self.assertEqual(sum("interactive" in c.metadata.get("tags",[]) for c in book.cells),1)
            self.assertNotIn("widgets",book.metadata)
            for cell in book.cells:
                if cell.cell_type != "code":
                    continue
                for node in ast.parse(cell.source).body:
                    if isinstance(node,ast.FunctionDef) and node.name in functions:
                        self.assertEqual(ast.dump(node),functions[node.name],f"{path.name} {node.name}")
                        used.add(node.name)
        self.assertEqual(used,set(functions))
