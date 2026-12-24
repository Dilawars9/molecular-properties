"""Independent checks for the electronic and vibrational kernels in 43–48."""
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
folder = root/"molecules/excited"


def surface(name,i):
    return json.loads((folder/f"{name}{i}.json").read_text())


def inputs(number):
    path = next((root/"notebooks").glob(f"{number}-*.ipynb"))
    book = nbformat.read(path,as_version=4)
    for cell in book.cells:
        if cell.cell_type!="code":
            continue
        for node in ast.parse(cell.source).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                value = node.value
                if isinstance(value,ast.Call) and ast.unparse(value.func)=="np.array":
                    value = value.args[0]
                try:
                    yield node.targets[0].id,ast.literal_eval(value)
                except (ValueError,TypeError):
                    pass


class Excited(unittest.TestCase):
    def test_mo_rotations_and_phases(self):
        rng = np.random.default_rng(43)
        C = np.linalg.qr(rng.normal(size=(7,7)))[0]/np.arange(1.,8.)[:,None]
        O,V = C[:,:3],C[:,3:]
        S = np.diag(np.arange(1.,8.)**2)
        X = rng.normal(size=(3,4))
        X /= np.linalg.norm(X)
        U,W = [np.linalg.qr(rng.normal(size=(n,n)))[0] for n in (3,4)]
        t,h,p = mp.cis_densities(O,V,X)
        transformed = O@U,V@W,U.T@X@W
        assert_allclose(mp.cis_densities(*transformed),[t,h,p],atol=1e-13)
        a,b,w = mp.transition_pairs(*transformed)
        assert_allclose((a*np.sqrt(2*w))@b.T,t,atol=1e-13)
        r = rng.normal(size=(3,7,7))
        r += r.transpose(0,2,1)
        d = mp.pair_vectors(O,V,r)
        m,f = mp.singlet_lines([.3],X.reshape(-1,1),d)
        assert_allclose(m[0],-np.einsum("xij,ji->x",r,t))
        assert_allclose(f,[.2*np.sum(m**2)])
        for u in r:
            assert_allclose(mp.cis_operator(X,X,O.T@u@O,V.T@u@V),np.trace((p-h)@u))
        assert_allclose(np.trace((p-h)@S),0,atol=1.e-13)
        with self.assertRaises(ValueError):
            mp.cis_densities(O,V,X/np.sqrt(2))

    def test_many_electron_minors(self):
        rng = np.random.default_rng(46)
        C,D = [np.linalg.qr(rng.normal(size=(5,5)))[0] for _ in range(2)]
        O,V,U,W = C[:,:2],C[:,2:],D[:,:2],D[:,2:]
        Z = np.eye(6).reshape(6,2,3)
        overlap = mp.cis_overlaps((O,V,Z),(U,W,Z),np.eye(5))
        det = lambda a,b: np.linalg.det(a.T@b)
        for i,a,j,b in np.ndindex(2,3,2,3):
            l,r = O.copy(),U.copy()
            l[:,i],r[:,j] = V[:,a],W[:,b]
            expected = det(O,U)*det(l,r)+det(l,U)*det(O,r)
            self.assertAlmostEqual(overlap[3*i+a,3*j+b],expected)
        with self.assertRaises(ValueError):
            mp.cis_overlaps((O,V,Z),(U,W,Z),np.zeros((5,5)))

    def test_surfaces_and_reference(self):
        mass = np.array([12.,15.99491461957,1.00782503223,1.00782503223])
        optical,envelope = (dict(inputs(i)) for i in (47,48))
        for name in ("form","coumarin"):
            for i in range(2):
                data = surface(name,i)
                key = name+str(i)
                self.assertLess(np.linalg.norm(data["g"]),1e-5)
                assert_allclose(optical[key],data["R"],atol=1e-11)
                self.assertEqual(optical[name+"_symbols"],data["symbols"])
                if name=="form":
                    H = np.array(data["K"])
                    self.assertLess(abs(H-H.T).max(),3e-6)
                    nu,L,_ = mp.normal_modes(.5*(H+H.T),data["R"],mass)
                    assert_allclose(nu,data["freq"],atol=1e-6)
                    assert_allclose(np.abs(L),np.abs(data["L"]),atol=1e-8)
                    assert_allclose(optical["nu"+str(i)],nu)
                    assert_allclose(envelope["nu"+str(i)],nu)
                    assert_allclose(envelope[key],data["R"],atol=1e-11)
                    assert_allclose(envelope[("Lg","Le")[i]],data["L"],atol=1e-11)
        g,e = surface("form",0),surface("form",1)
        J,K,order,s = mp.duschinsky(*[np.array(m[k]) for k in ("R","L") for m in (g,e)],mass)
        self.assertGreater(s.min(),.97)
        scale = c.physical_constants["hartree-inverse meter relationship"][0]/100
        freq = np.array(g["freq"])/scale,np.array(e["freq"])[order]/scale
        values = mp.fc_amplitudes(*freq,J,K,2)
        ref = json.loads((folder/"psience.json").read_text())
        self.assertEqual(len(values),28)
        for q,p in zip(ref["quanta"],ref["probability"],strict=True):
            self.assertAlmostEqual(values[tuple(q)]**2,p,places=9)
            self.assertEqual(envelope["psience"][tuple(q)],p)

    def test_harmonic_limits(self):
        a,b = np.array([.005,.01]),np.array([.011,.006])
        J = np.array([[.8,-.6],[.6,.8]])
        K = np.array([11.,-1.])
        vac = mp.fc_amplitudes(a,b,J,K,0)[0,0]
        reverse = mp.fc_amplitudes(b,a,J.T,-J.T@K,0)[0,0]
        self.assertAlmostEqual(vac,reverse)
        equal = mp.fc_amplitudes(a,a,np.eye(2),K,4)
        self.assertAlmostEqual(equal[0,0]**2,np.exp(-a@(K*K)/2))
        self.assertAlmostEqual(equal[1,0]/equal[0,0],np.sqrt(a[0]/2)*K[0])
        with self.assertRaises(ValueError):
            mp.fc_amplitudes(a,b,J*.9,K,2)
