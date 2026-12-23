"""Small-system and analytic limiting cases for the magnetic chapters."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from scipy import constants as c

import molprops as mp


class MagneticTests(unittest.TestCase):
    def test_hydrogen_fluoride_giao_and_translation(self):
        def calculate(z):
            mol = gto.M(atom=[("H", (0., 0., z+.917)), ("F", (0., 0., z))],
                        basis="cc-pvdz", verbose=0)
            mf = scf.RHF(mol)
            mf.conv_tol = 1.e-12
            mf.kernel()
            self.assertTrue(mf.converged)
            U, E, b, s = mp.magnetic_response(mf)
            n = E.shape[1]
            assert_allclose(U[:, :n]-U[:, :n].swapaxes(1, 2), -s[:, :n], atol=1e-9)
            return sum(mp.shielding_terms(mf, [0, 1])), sum(mp.magnetic_curvature(mf))
        T, X = calculate(0.)
        shifted, X1 = calculate(1.3)
        assert_allclose(T, shifted, atol=.0001)
        assert_allclose(abs(T).sum(), 1358.982632, atol=.0002)
        assert_allclose(X, X1, atol=1e-6)
        assert_allclose(X, np.diag([-2.12023755, -2.12023755, -2.00365675]), atol=2e-6)

    def test_shielding_conventions(self):
        Q = mp.rotate_y(27)
        t = np.array([[10., 3., 0.], [-3., 16., 0.], [0., 0., 28.]])
        iso, v, R, span, delta = mp.shielding_axes(Q@t@Q.T)
        assert_allclose([iso, span, delta], [18., 18., 15.])
        assert_allclose(v, [10., 16., 28.])
        assert_allclose(R@np.diag(v)@R.T, Q@np.diag(v)@Q.T, atol=1.e-10)
        molecular, molar = mp.susceptibility(-1.)
        assert_allclose(molecular, -7.89104e-29, rtol=1.e-5)
        assert_allclose(molar/molecular, c.mu_0*c.Avogadro, rtol=1e-12)

    def test_referencing_and_weights(self):
        self.assertAlmostEqual(mp.chemical_shift(100., 200.), 100/.9998)
        assert_allclose(mp.conformer_populations([10000., 10000.], [1, 2], 200.), [1/3, 2/3])
        assert_allclose(mp.conformer_populations([-1000., 1000.], [1, 1], 10.), [1., 0.])
        assert_allclose(mp.fit_shifts([1., 2., 5.], [3., 5., 11.]), [1., 2.])
        with self.assertRaises(ValueError):
            mp.fit_shifts([2., 2., 2.], [1., 2., 3.])

    def test_contact_only_and_isotope_sign(self):
        p = np.zeros((3, 1, 1))
        f = np.ones((1, 1))
        q = np.eye(3)[:, :, None, None]
        M = mp.ramsey_terms((p, q, f), (p, q, f), f, f, np.zeros((3, 3)))
        assert_allclose(M[0], -4*np.eye(3))
        assert_allclose(M[1:], 0.)
        assert_allclose(mp.coupling_hz(M, 2., -1.), -2*mp.coupling_hz(M, 1., 1.))

    def test_spin_multiplets(self):
        assert_allclose(mp.contact_mhz(1/np.pi, 5.58569468), 1422.808, atol=.002)
        for j in [.5, 1., 1.5]:
            X, Y, Z = mp.spin_operators(j)
            assert_allclose(X@Y-Y@X, 1j*Z, atol=1.e-12)
        H, slopes = mp.spin_system(2*np.eye(3), [(.5, 5., 20*np.eye(3))])
        assert_allclose(np.linalg.eigvalsh(H), [-15., 5., 5., 5.])
        assert_allclose(slopes, slopes.conj().swapaxes(1, 2))
        free = mp.spin_system(2*np.eye(3), [])
        B = np.linspace(.335, .345, 101)
        y = mp.epr_sweep(free, B, 0.)
        assert_allclose(y/y.max(), mp.epr_sweep(free, B, 39.)/y.max(), atol=1.e-10)
