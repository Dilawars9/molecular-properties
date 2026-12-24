"""Checks independent of saved notebook execution and of orbital signs."""
import unittest
import numpy as np
from numpy.testing import assert_allclose
from pyscf import ao2mo, gto, scf
from pyscf.tdscf.rhf import get_ab
import molprops as mp


class Response(unittest.TestCase):
    def test_irregular_stencil(self):
        points = np.array([-2.,-.25,.1,.5,1.])
        weights = mp.stencil(points,2)
        assert_allclose(weights @ (1+2*points+3*points**2+4*points**3+points**4),6.)
        with self.assertRaises(ValueError):
            mp.stencil([0,0,1],1)

    def test_occupied_subspace(self):
        S = np.diag([1.,4.,9.])
        O = np.diag([1.,.5,1/3])[:,:2]
        self.assertAlmostEqual(mp.occupied_match(O,-O[:,::-1],S),1.)
        with self.assertRaises(ValueError):
            mp.occupied_match(O,np.diag([1.,.5,1/3])[:,1:],S)

    def test_matrix_free_solve(self):
        H = np.array([[4.,-2.,1.],[-2.,6.,1.],[1.,1.,5.]])
        b = np.array([1.,-.4,.6])
        x,r = mp.cg_response(lambda p:H@p,b,np.diag(H))
        assert_allclose(H@x,b,atol=1e-10)
        self.assertLess(r[-1],1e-10)
        with self.assertRaises(ValueError):
            mp.cg_response(lambda p:-p,b,np.ones(3))

    def test_grid_action(self):
        rng = np.random.default_rng(9)
        ao = rng.normal(size=(4,8,5))
        o,v = np.eye(5)[:,:2],np.eye(5)[:,2:]
        t = mp.grid_pairs(ao,o,v)
        assert_allclose(t[2,:,4],ao[2,:,1]*ao[0,:,3]+ao[0,:,1]*ao[2,:,3])
        w = rng.normal(size=(4,4,8))
        x = rng.normal(size=6)
        H = 4*sum(t[:,g].T@w[:,:,g]@t[:,g] for g in range(8))
        assert_allclose(mp.kernel_action(t,w,x),H@x,atol=1e-10)

    def test_nonsymmetric_adjoint(self):
        H = np.array([[1.,3.],[0.,2.]])
        g = np.array([2.,-1.])
        B = np.array([[2.,3.,1.],[1.,0.,3.]])
        explicit = np.array([1.,2.,0.])
        z,value = mp.property_adjoint(H,g,B,explicit)
        assert_allclose(H.T@z,g)
        assert_allclose(value,explicit+g@np.linalg.solve(H,-B))

    def test_molecular_blocks_and_gradient(self):
        m = gto.M(atom="Li 0 0 0; H 0 0 1.595",basis="6-31g",verbose=0)
        mf = scf.RHF(m).run(conv_tol=1e-12,conv_tol_grad=1e-8)
        self.assertTrue(mf.converged)
        O,V,gaps = mp.orbital_space(mf)
        eri = ao2mo.kernel(m,mf.mo_coeff,compact=False).reshape((m.nao,)*4)
        for a,b in zip(mp.singlet_blocks(eri,gaps),get_ab(mf)):
            assert_allclose(a,b,atol=1e-9)
        r = m.intor("int1e_r")
        d = mp.pair_vectors(O,V,r)
        assert_allclose(d[:,2],(O.T@r[2]@V).ravel(),atol=1e-10)
        assert_allclose(sum(mp.gradient_components(mf).values()),
                        mf.nuc_grad_method().kernel(),atol=2e-7)

    def test_nuclear_hessian_and_rigid_motion(self):
        R = np.array([[0.,0.,0.],[.7,.1,.5],[-.7,.1,.5]])
        Z = np.array([8.,1.,1.])
        K = mp.nuclear_hessian(R,Z)
        assert_allclose(K,K.T,atol=1e-12)
        assert_allclose(K@np.tile(np.eye(3),(3,1)),0,atol=1e-12)
        for i,vector in enumerate(np.eye(R.size)):
            d = 1e-5*vector.reshape(R.shape)
            fd = (mp.nuclear_gradient(R+d,Z)-mp.nuclear_gradient(R-d,Z))/2e-5
            assert_allclose(fd.ravel(),K[:,i],atol=1e-7)
        self.assertEqual(mp.external_space(R).shape,(9,6))
        linear = np.array([[1.,2.,3.],[0.,0.,0.],[-1.,-2.,-3.]])
        self.assertEqual(mp.external_space(linear).shape,(9,5))

    def test_diis_internal_failure(self):
        """Exercise the alternate LAPACK path on regular and dependent vectors."""
        import ast
        from pathlib import Path
        from unittest.mock import patch
        import nbformat
        import scipy
        books = Path(__file__).resolve().parents[1]/"notebooks"
        helpers = []
        for path in sorted(books.glob("*.ipynb")):
            cells = nbformat.read(path,as_version=4).cells
            code = "\n".join(c.source for c in cells if c.cell_type=="code")
            calls = any(isinstance(n,ast.Call) and isinstance(n.func,ast.Name)
                        and n.func.id=="portable" for n in ast.walk(ast.parse(code)))
            self.assertEqual(calls,"class PortableDIIS" in code,path.name)
            if calls:
                helpers.append(cells[1].source.split("class PortableDIIS",1)[1])
        self.assertEqual(len(set(helpers)),1)
        namespace = dict(scf=scf,scipy=scipy,np=np)
        exec(compile(ast.parse("class PortableDIIS"+helpers[0]),"<DIIS test>","exec"),namespace)
        for diagonal in ([1.,2.,3.],[1.,0.,0.]):
            obj = namespace["PortableDIIS"]()
            matrix = np.ones((4,4))
            matrix[0,0] = 0.
            matrix[1:,1:] = np.diag(diagonal)
            obj._H = matrix
            obj.get_vec = lambda i: np.eye(3)[i]
            reference = (np.linalg.pinv(matrix,rcond=1e-14)@np.eye(4)[0])[1:]
            with patch.object(scf.diis.CDIIS,"extrapolate",
                              side_effect=np.linalg.LinAlgError("Internal Error.")):
                assert_allclose(obj.extrapolate(3),reference,atol=1e-12)
            with patch.object(scf.diis.CDIIS,"extrapolate",
                              side_effect=np.linalg.LinAlgError("Singular matrix")):
                with self.assertRaises(np.linalg.LinAlgError):
                    obj.extrapolate(3)
