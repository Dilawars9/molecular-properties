"""Independent limiting cases for Chapters 19–24."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.integrate import trapezoid

import molprops as mp


class VibrationalTests(unittest.TestCase):
    def test_diatomic_saddle_and_inertia(self):
        R = np.array([[0.,0.,0.],[0.,0.,2.]])
        mass = np.array([1.,3.])
        v = np.array([0.,0.,-1.,0.,0.,1.])
        K = .3*np.outer(v,v)
        nu,D,Q = mp.normal_modes(K,R,mass)
        self.assertEqual(Q.shape,(6,5))
        assert_allclose(D.T@K@D,[[.4]])
        assert_allclose(mp.normal_modes(-K,R+1,mass*4)[0],-nu/2)
        moments,B = mp.inertia_constants(R,mass)
        assert_allclose(moments,[0,3,3])
        self.assertTrue(np.isnan(B[0]))
        assert_allclose(B[1],B[2])
        with self.assertRaises(ValueError):
            mp.normal_modes(K,R,[1,0])

    def test_registration_and_assignment(self):
        X = np.array([[1,0,0],[0,2,0],[0,0,-3],[0,0,0.]])
        w = np.arange(1.,5.)
        turn = mp.rotate_y(27)
        assert_allclose(mp.align_frame(X,X@turn+2,w),turn.T,atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(mp.align_frame(X,-X,w)),1.)
        D = np.eye(12)[:,:3]
        other = D[:,[2,0,1]]*[-2.,3.,-4.]
        order,phase,score = mp.match_modes(D,other,w)
        assert_allclose(order,[1,2,0])
        assert_allclose(phase,[1,-1,-1])
        assert_allclose(score[:,order],np.eye(3))

    def test_dipole_and_raman(self):
        apt = np.stack([np.eye(3),-np.eye(3)],axis=1)
        rigid = np.vstack([np.eye(3)]*2)
        assert_allclose(mp.ir_strengths(apt,rigid)[1],0)
        assert_allclose(mp.ir_strengths(apt,np.eye(6)[:,:3])[1],
                        974.88,atol=.01)
        t = np.array([np.eye(3),np.diag([1,0,-1]),np.zeros((3,3))])
        _,_,S,rho = mp.raman_measures(t)
        assert_allclose(S,[45,21,0])
        assert_allclose(rho[:2],[0,.75])
        self.assertTrue(np.isnan(rho[2]))
        with self.assertRaises(ValueError):
            mp.stokes_weights([20000],[1.],532,300)
        cold = mp.stokes_weights([1000],[1.],500,1)
        assert_allclose(cold,19000.**4/1000)

    def test_area_and_reciprocal_coordinate(self):
        x = np.linspace(500,1500,10001)
        y = mp.band_profile(x,[1000],[7],"Gaussian",16,12)
        assert_allclose(trapezoid(y,x),7.)
        assert_allclose(y[5100],y[5000]/2)
        lam,z = mp.wavelength_density(x,y)
        self.assertTrue(np.all(np.diff(lam)>0))
        assert_allclose(trapezoid(z,lam),7.)
        L = mp.band_profile(x,[1000],[1],"Lorentzian",20)
        assert_allclose(trapezoid(L,x),2*np.arctan(50)/np.pi)
        with self.assertRaises(ValueError):
            mp.wavelength_density(x[::-1],y)

    def test_oscillator(self):
        x = np.linspace(-9,9,3001)
        levels = mp.grid_levels(x,.5*x*x,1.)
        assert_allclose(levels,[.5,1.5,2.5],atol=2e-5)
        E,q,c = mp.stretch_pt2(1.,1.,6.,24.)
        n = np.arange(3)
        assert_allclose(E,n+.5)
        assert_allclose(q,.75*(2*n*n+2*n+1))
        assert_allclose(c,-(30*n*n+30*n+11)/8)

    def test_resonance_phase(self):
        e,w = mp.fermi_pair(1200,1200,30)
        assert_allclose(e,[1170,1230])
        assert_allclose(w,[.5,.5])
        for sign in (-1,1):
            _,strength = mp.fermi_pair(1200,1200,sign*30,(1,sign))
            assert_allclose(strength,[0.,2.],atol=1e-14)
