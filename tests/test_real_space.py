"""Independent limits, symmetry and external tables for Chapters 37–42."""
import ast
import csv
from pathlib import Path
import unittest

import nbformat
import numpy as np
from numpy.testing import assert_allclose
from pyscf import dft, gto, scf

import molprops as mp


class RealSpaceTests(unittest.TestCase):
    def test_nonorthogonal_population_and_block_product(self):
        S = np.array([[1.,.45],[.45,1.]])
        C = np.array([[1.],[-.3]])
        C /= np.sqrt(C.T@S@C)
        P = C@C.T
        T = mp.population_matrix(2*P,S,"Mulliken")
        L = mp.population_matrix(2*P,S,"Löwdin")
        assert_allclose([T.trace(),L.trace()],2.)
        self.assertLess(T[1,1],0.)
        self.assertTrue(np.all(L.diagonal()>=0))
        for name,A in [("Mulliken",T),("Löwdin",L)]:
            B = mp.pair_indices(P,P,S,[0,1],name)
            assert_allclose(B[0,1],A[0,1]*A[1,0])
            assert_allclose(B.sum(axis=1),2*A.diagonal()-A.diagonal()**2)
        with self.assertRaises(ValueError):
            mp.population_matrix(P,np.ones((2,2)),"Löwdin")

    def test_spin_and_atom_blocks(self):
        c = np.array([.5,.5,1/np.sqrt(2)])
        P = np.outer(c,c)
        for name in ("Mulliken","Löwdin"):
            for scale in (0.,1.):
                B = mp.pair_indices(P,scale*P,np.eye(3),[0,0,1],name)
                assert_allclose(B,(1+scale)*np.array([[0.,.5],[.5,0.]]))

    def test_proatom_interpolation_and_closure(self):
        table = np.array([[[3.,2.],[1.,2.],[0.,0.]],[[2.,3.],[2.,1.],[0.,0.]]])
        w = mp.stock_weights(table,[-.5,.5])
        assert_allclose(w[0],[2/3,.8])
        assert_allclose(w.sum(axis=0),1.)
        h = mp.stock_iteration(np.ones(2),np.ones(2),table)
        assert_allclose(h[-1],0.,atol=1e-15)
        with self.assertRaises(ValueError):
            mp.stock_weights(table,[0.,-1.1])

    def test_surface_and_unregularized_fit(self):
        from scipy.spatial.distance import cdist
        R = np.array([[0.,0.,0.],[1.,1.,1.],[1.,0.,-1.]])
        points = mp.surface_points(R,[1.,1.,1.],1.5,54,.325)
        d = cdist(points,R)
        assert_allclose(d.min(axis=1),1.5)
        self.assertLess(len(d),3*54)
        truth = np.array([-.6,.3,.3])
        C = np.array([[1.,1.,1.],[0.,1.,-1.]])
        q,s,_ = mp.restrained_fit(1/d,(1/d)@truth,C,np.zeros(2),np.ones(3))
        assert_allclose(q,truth)
        self.assertEqual(len(s),1)
        with self.assertRaises(ValueError):
            mp.restrained_fit(1/d,(1/d)@truth,C[[0,0]],np.array([0.,1.]),np.ones(3))

    def test_hyperbolic_fit_with_known_optimum(self):
        a,b = .02,.1
        truth = np.array([-.3,.3])
        V = truth+2*a*truth/np.hypot(truth,b)
        q,_,hist = mp.restrained_fit(np.eye(2),V,np.ones((1,2)),[0.],np.ones(2),a,b)
        assert_allclose(q,truth,atol=1e-8)
        self.assertTrue(np.all(np.diff(hist)<1e-14))

    def test_hydrogen_orbitals_and_stationary_point(self):
        m = gto.M(atom="H 0 0 -.37; H 0 0 .37",basis="cc-pvdz",verbose=0)
        f = scf.RHF(m).run(conv_tol=1e-12)
        self.assertTrue(f.converged)
        D = f.make_rdm1()
        points = np.array([[0.,0.,0.],[.23,-.4,.15]])
        ao = dft.numint.eval_ao(m,points,deriv=1)
        fields = mp.orbital_fields(ao,f.mo_coeff[:,:1])
        assert_allclose(mp.localization(*fields),1.)
        def jet(x):
            return mp.density_jet(m,D,x)
        for i,p in enumerate(points):
            rho,g,H = jet(p)
            assert_allclose(rho,fields[0][i])
            assert_allclose(g,fields[1][i],atol=1e-12)
            fd = np.array([(jet(p+h)[1]-jet(p-h)[1])/.0002 for h in np.eye(3)*.0001])
            assert_allclose(H,fd,atol=2e-7)
        x,r,w,V,_ = mp.density_stationary(jet,[.03,0.,.02])
        assert_allclose(x,0.,atol=1e-8)
        assert_allclose([r,w.sum()],[.259829348,-1.35503897],atol=2e-6)
        ends = mp.ascent_paths(jet,x,w,V,m.atom_coords())
        self.assertEqual(sorted(i for i,_ in ends),[0,1])

    def test_mask_and_signature_guards(self):
        r = np.array([0.,.1])
        vals = mp.localization(r,np.zeros((2,3)),.3*(3*np.pi**2)**(2/3)*r**(5/3))
        self.assertTrue(np.isnan(vals[0]))
        self.assertAlmostEqual(vals[1],.5)
        with self.assertRaises(ValueError):
            mp.density_stationary(lambda x:(0.,np.zeros(3),np.eye(3)),np.zeros(3))
        with self.assertRaises(ValueError):
            mp.ascent_paths(None,np.zeros(3),np.ones(3),np.eye(3),np.zeros((1,3)))

    def test_critic2_tables_match_notebook(self):
        root = Path(__file__).resolve().parents[1]
        folder = root/"benchmarks"/"critic2"
        book = nbformat.read(root/"notebooks"/"42-density-topology.ipynb",as_version=4)
        data = {}
        for c in book.cells:
            if c.cell_type=="code":
                for item in ast.parse(c.source).body:
                    if isinstance(item,ast.Assign) and isinstance(item.targets[0],ast.Name):
                        key = item.targets[0].id
                        if key in ("external","basin_csv"):
                            data[key] = ast.literal_eval(item.value)
        self.assertEqual(data["basin_csv"].strip(),(folder/"basins.csv").read_text().strip())
        with (folder/"saddles.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        for system,tag in [("h2","H₂"),("ethene","Ethene"),("water-dimer","Water dimer"),("co","CO")]:
            candidates = [[float(r[k]) for k in ("x_A","y_A","z_A","rho_au","laplacian_au")]
                          for r in rows if r["system"]==system]
            self.assertTrue(any(np.allclose(v,data["external"][tag],rtol=0,atol=1e-8)
                                for v in candidates))
