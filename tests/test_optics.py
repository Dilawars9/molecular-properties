"""Analytic limits, a molecular response and spectral sum rules for Chapters 31–36."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf, ao2mo
from scipy import constants as c
from scipy.integrate import trapezoid

import molprops as mp


class OpticsTests(unittest.TestCase):
    def test_hydrogen_three_routes(self):
        mol = gto.M(atom="H 0 0 -.37; H 0 0 .37", basis="cc-pvdz", verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1e-12)
        self.assertTrue(mf.converged)
        A, B, d = mp.optical_blocks(mf)
        w, P, Q = mp.paired_modes(A, B)
        assert_allclose(P.T @ Q, np.eye(len(w)), atol=1e-10)
        assert_allclose((A-B) @ Q, w*P, atol=1e-10)
        mu, _, m = mp.chiral_moments(mf, w, P, Q, [0., 0., 0.])
        assert_allclose(mp.rotatory_strength(mu, m), 0., atol=1e-10)
        z = np.array([0., .08, w[0]+.015j])
        direct = np.array([mp.driven_alpha(A, B, d, v) for v in z])
        assert_allclose(direct, mp.spectral_alpha(w, mu, z), atol=1e-9)
        C = mf.mo_coeff
        r = C.T @ mol.intor("int1e_r", comp=3)[2] @ C
        eri = ao2mo.restore(1, ao2mo.kernel(mol, C), C.shape[1])
        alpha, beta, gamma = mp.harmonic_response(eri, mf.mo_energy, r, 1, .08, 3)
        assert_allclose(alpha, direct[1, 2, 2], atol=1e-9)
        assert_allclose(beta, 0., atol=1e-8)
        shifted = mp.harmonic_response(eri, mf.mo_energy, r+3*np.eye(len(r)), 1, .08, 3)
        assert_allclose(shifted, [alpha, beta, gamma], atol=1e-8)

    def test_unstable_mode_and_undamped_pole(self):
        with self.assertRaises(ValueError):
            mp.paired_modes(np.eye(2), -2*np.eye(2))
        for pole in [.5, -.5]:
            with self.assertRaises(ValueError):
                mp.spectral_alpha(np.array([.5]), np.ones((1, 3)), pole)

    def test_two_level_static_derivatives(self):
        # Two electrons in the lower eigenstate of [[0,tF],[tF,D]].
        D, t = .8, .4
        result = mp.harmonic_response(np.zeros((2,)*4), np.array([0., D]),
                                      np.array([[0., t], [t, 0.]]), 1, 0., 3)
        assert_allclose(result, [4*t**2/D, 0., -48*t**4/D**3], atol=1e-12)

    def test_even_fit(self):
        F = np.arange(-4, 5)*.01
        E = .4*F-3*F**2+F**3+2*F**4+15*F**6
        assert_allclose(mp.energy_derivatives(F, E, 6), [6., -48.], atol=1e-8)
        with self.assertRaises(ValueError):
            mp.energy_derivatives(F[3:6], E[3:6], 4)

    def test_gas_density(self):
        a0 = c.physical_constants["Bohr radius"][0]
        p = np.array([0., 100., 101325.])
        n = mp.gas_index(8., p, 280.)
        self.assertEqual(n[0], 1.)
        assert_allclose((n*n-1)/(n*n+2), 4*np.pi*8*a0**3*p/(3*c.k*280), atol=1e-15)
        with self.assertRaises(ValueError):
            mp.gas_index(8.+.2j, p, 280.)

    def test_phase_and_band_area(self):
        w = np.array([.3, .6])
        d = np.array([[1., 0., 0.], [0., 2., 0.]])
        m = np.array([[.2j, 0., 0.], [0., -.1j, 0.]])
        R = np.array([-.2, .2])
        phase = np.exp(1j*np.array([[.42], [-1.1]]))
        assert_allclose(mp.rotatory_strength(d*phase, m*phase), R)
        grid = np.linspace(0., 1., 2001)
        f, g = mp.ecd_bands(grid, w, d, m, .02)
        assert_allclose(trapezoid(f, grid), 2/3*(.3+4*.6))
        assert_allclose(trapezoid(g, grid), w @ R)
        assert_allclose(mp.ecd_bands(grid, w, -d, m, .02), [f, -g])

    def test_rotation_scale_and_pole(self):
        w, R = np.array([.5]), np.array([.01])
        # Photon energy in hartree from lambda in nm, cgs mass/path conversion.
        expected = 1.34229405e-4*(2/3)*.01/(.25-(45.56335/600)**2)/(60*(600e-7)**2)
        assert_allclose(mp.specific_rotation(w, R, 600., 60.), expected, rtol=2e-6)
        with self.assertRaises(ValueError):
            mp.specific_rotation(w, R, 75., 60.)
