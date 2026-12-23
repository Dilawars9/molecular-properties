"""Analytic limits, molecular regressions and rejection of unstable models."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

from molprops import (dipole_coupling, invariants, mutual_response, polarization_system,
                      potential_field, site_potential, smooth_sites, static_tensor)


class Electrostatics(unittest.TestCase):
    def test_probe_translation_and_sign(self):
        m = gto.M(atom="F 0 0 0; H 0 0 .9168",basis="cc-pvdz",verbose=0)
        D = scf.RHF(m).run(conv_tol=1e-12).make_rdm1()
        P = np.array([2.4,3.3,4.1])
        v,E = potential_field(m,D,P)
        self.assertAlmostEqual(v,.01762190,places=6)
        h = .0001
        fd = [(potential_field(m,D,P-h*u)[0]-potential_field(m,D,P+h*u)[0])/(2*h)
              for u in np.eye(3)]
        assert_allclose(fd,E,atol=2e-8,rtol=0)
        shift = np.array([1.,-.2,1.1])
        moved = m.copy()
        moved.set_geom_(m.atom_coords()+shift,unit="Bohr")
        w,G = potential_field(moved,D,P+shift)
        assert_allclose([w,*G],[v,*E],atol=1e-9)
        with self.assertRaises(ValueError):
            potential_field(m,D,m.atom_coords()[1])

    def test_sites_close_at_extreme_decay(self):
        R = np.array([[0.,0.,0.],[2.,0.,0.]])
        Z = np.array([1.,1.])
        x = np.array([[1.,1.,0.],[3.,1.,0.]])
        b = np.array([.75,1.25])
        q,p = smooth_sites(R,Z,x,b,1e5)
        assert_allclose(q,[.625,-.625])
        assert_allclose(q@R+p.sum(axis=0),Z@R-b@x,atol=1e-12)
        q2,_ = smooth_sites(R,Z,x,b,1e5,amplitudes=np.array([3.,1.]))
        self.assertAlmostEqual(q2[0],1.-.75*.75)
        with self.assertRaises(ValueError):
            smooth_sites(R,Z,x,b,-1.)

    def test_dipolar_potential_sign(self):
        origin = np.zeros((1,3))
        poles = np.array([[0.,0.,2.],[0.,0.,-2.]])
        assert_allclose(site_potential(poles,origin,[1.],[[0.,0.,1.]]),[.75,.25])
        with self.assertRaises(ValueError):
            site_potential(origin,origin,[1.],origin)

    def test_field_hessian_in_a_tilted_frame(self):
        n = np.array([1.,2.,3.])/np.sqrt(14)
        A = 4*np.eye(3)+3*np.outer(n,n)
        mu = np.array([.6,-.4,0.])
        def evaluate(F):
            return -mu@F-.5*F@A@F, mu+A@F
        raw,second = static_tensor(evaluate,.001)
        assert_allclose(raw,A,atol=1e-10)
        assert_allclose(second,np.diag(A),atol=1e-10)
        assert_allclose(invariants(A),[5.,3.])
        with self.assertRaises(ValueError):
            invariants(np.triu(A))

    def test_two_isotropic_sites(self):
        a = 4.
        z = np.array([0.,0.,1.])
        alpha = a*np.eye(3)
        d = 4.
        assert_allclose(dipole_coupling(d*z),np.diag([-1,-1,2])/d**3)
        system = polarization_system(alpha,alpha,d*z)
        K,A,B,radius = system
        self.assertAlmostEqual(radius,2*a/d**3)
        f = np.r_[z,z]
        p,residuals = mutual_response(system,f)
        assert_allclose(p,a*f/(1-radius),atol=1e-10)
        self.assertLess(residuals[-1],1e-11)
        self.assertAlmostEqual(.5*p@K@p-p@f,-.5*p@f)
        with self.assertRaises(RuntimeError):
            mutual_response(system,f,limit=1)

    def test_unstable_but_invertible(self):
        a = 4*np.eye(3)
        system = polarization_system(a,a,[0.,0.,1.9])
        K = system[0]
        f = np.arange(6.)
        assert_allclose(K@np.linalg.solve(K,f),f,atol=1e-10)
        self.assertLess(np.linalg.eigvalsh(K)[0],0)
        with self.assertRaises(ValueError):
            mutual_response(system,f)
        with self.assertRaises(ValueError):
            polarization_system(-a,a,[0.,0.,4.])
        with self.assertRaises(ValueError):
            dipole_coupling(np.zeros(3))
