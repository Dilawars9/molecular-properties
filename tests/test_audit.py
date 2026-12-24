"""Counterexamples from the 60-chapter review, including a polar molecule."""
import json
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf

import molprops as mp


class Audit(unittest.TestCase):
    def test_even_fit_requires_pairs(self):
        field = np.arange(-2, 3)*.01
        def energy(x):
            return 2-5*x-2*x**2-3*x**4
        assert_allclose(mp.energy_derivatives(field,energy(field),4), [4,72], atol=1.e-7)
        field[-1] += 1.e-7
        with self.assertRaises(ValueError):
            mp.energy_derivatives(field,energy(field),4)
        for f in ([-.1,0,0,.1], [-.1,-.1,0,.1,.1], [-.1,0,np.inf]):
            with self.assertRaises(ValueError):
                mp.energy_derivatives(f,np.zeros(len(f)),4)

    def test_polar_water(self):
        path = Path(__file__).resolve().parents[1]/"benchmarks/panel/inputs.json"
        atoms = json.loads(path.read_text())["H2O"]["atoms"]
        mol = gto.M(atom=atoms, unit="Bohr", basis="cc-pvdz", verbose=0)
        mf = scf.RHF(mol).run(conv_tol=1.e-12,conv_tol_grad=1.e-8)
        self.assertTrue(mf.converged)
        z = mol.intor("int1e_r")[2]
        nuclear = mol.atom_charges() @ mol.atom_coords()[:,2]
        def total(s):
            trial = scf.RHF(mol)
            trial.get_hcore = lambda *args: mf.get_hcore()+s*z
            trial.conv_tol,trial.conv_tol_grad = 1.e-12,1.e-8
            trial.kernel(dm0=mf.make_rdm1())
            self.assertTrue(trial.converged)
            return trial.e_tot-s*nuclear

        fields = np.arange(-6,7)*.012/6
        energies = np.array([total(s) for s in fields])
        alpha,gamma = mp.energy_derivatives(fields,energies,6)
        C = mf.mo_coeff
        from pyscf import ao2mo
        eri = ao2mo.kernel(mol,C,compact=False).reshape((mol.nao,)*4)
        response = mp.harmonic_response(eri,mf.mo_energy,C.T@z@C,mol.nelectron//2,0.,3)
        assert_allclose(alpha,response[0],atol=2.e-6)
        assert_allclose(gamma,response[2],atol=.03)
        fields[-1] += 1.e-7
        energies[-1] = total(fields[-1])
        with self.assertRaises(ValueError):
            mp.energy_derivatives(fields,energies,6)

    def test_real_cis_contract(self):
        O,V = np.eye(3)[:,:1],np.eye(3)[:,1:]
        x = np.array([[.6,.8]])
        for phase in (1.,-1.):
            t,h,p = mp.cis_densities(O,V,phase*x)
            assert_allclose([np.trace(h),np.trace(p)],1.)
            assert_allclose(t,phase*mp.cis_densities(O,V,x)[0])
        for bad in (1j*x, x*np.nan):
            case = (O,V,bad[None])
            for fn,args in [(mp.cis_densities,(O,V,bad)),(mp.transition_pairs,(O,V,bad)),
                            (mp.cis_operator,(bad,bad,np.eye(1),np.eye(2))),
                            (mp.cis_overlaps,(case,case,np.eye(3))),
                            (mp.singlet_lines,(np.ones(1),bad.T,np.ones((2,3))))]:
                with self.subTest(fn=fn.__name__), self.assertRaises(ValueError):
                    fn(*args)
        with self.assertRaises(ValueError):
            mp.cis_densities(O,V*1j,x)

    def test_mode_assignment_contract(self):
        D = np.eye(3)
        for rhs in (-D[:,1:],np.zeros_like(D),D*np.nan,D*1j):
            with self.assertRaises(ValueError):
                mp.match_modes(D,rhs,[1])
        with self.assertRaises(ValueError):
            mp.match_modes(D,D,[0])
        order,sign,_ = mp.match_modes(D,-D[:,::-1],[1])
        assert_allclose(order,[2,1,0])
        assert_allclose(sign,-1.)

    def test_fermi_degeneracy(self):
        for amplitudes in ([1.,0.],[.6,.8],[1.,1j]):
            E,I = mp.fermi_pair(1200.,1200.,0.,amplitudes)
            assert_allclose(E,[1200.])
            assert_allclose(I,[np.vdot(amplitudes,amplitudes).real])
        self.assertEqual(len(mp.fermi_pair(1200.,1200.,.0001)[0]),2)

    def test_missing_inputs(self):
        for value in (np.nan,np.inf):
            with self.assertRaises(ValueError):
                mp.density([[value]],[1])
            with self.assertRaises(ValueError):
                mp.thermal_levels([0,value],298.)
            with self.assertRaises(ValueError):
                mp.thermal_levels([0],value)
            with self.assertRaises(ValueError):
                mp.rotor_levels([0,value,2],1)
            with self.assertRaises(ValueError):
                mp.energy_derivatives(np.arange(-2,3),[1,0,value,0,1],4)
        assert_allclose(mp.density([[1j]],[1]),[[1.]])
