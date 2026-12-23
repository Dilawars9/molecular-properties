"""Optional cross-check with PySCF Properties. See VALIDATION.md for pinned source."""
import numpy as np
from numpy.testing import assert_allclose
from pyscf import gto, scf
from pyscf.data import gyro, nist
from pyscf.prop import magnetizability, nmr, ssc


def solve(atoms, basis="cc-pvdz"):
    mf = scf.RHF(gto.M(atom=atoms, unit="Angstrom", basis=basis, verbose=0))
    mf.conv_tol, mf.conv_tol_grad = 1.e-12, 1.e-8
    mf.kernel()
    if not mf.converged:
        raise RuntimeError("SCF did not converge")
    return mf


def magnetizabilities():
    theta = np.arange(6)*np.pi/3
    ring = [(s, (r*np.cos(t), r*np.sin(t), 0.))
            for s, r in [("C", 1.397), ("H", 2.483)] for t in theta]
    for f, target in [
        (solve("N 0 0 -.54885; N 0 0 .54885"), [-1.80381431]*2+[-3.76973882]),
        (solve(ring, "sto-3g"), [-7.32742179]*2+[-24.9314463]),
    ]:
        xi = magnetizability.rhf.Magnetizability(f).kernel()
        print("26  GIAO magnetizability / au", xi.diagonal())
        assert_allclose(xi, np.diag(target), atol=3e-5)


def shieldings():
    half = np.deg2rad(104.5/2)
    water = [("O", (0., 0., 0.))]+[
        ("H", (.9572*i*np.sin(half), 0., .9572*np.cos(half))) for i in (1, -1)]
    tetrahedron = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    methane = [("C", (0., 0., 0.))]+[("H", a*1.087/np.sqrt(3)) for a in tetrahedron]
    z = -np.sqrt((1+2*np.cos(np.deg2rad(106.7)))/3)
    r = np.sqrt(1-z*z)
    ammonia = [("N", (0., 0., 0.))]+[
        ("H", 1.012*np.array([r*np.cos(t), r*np.sin(t), z])) for t in np.arange(3)*2*np.pi/3]
    for atoms, target in [(water, [347.959624, 31.381518]), (methane, [205.034874, 31.613535]),
                          (ammonia, [277.064097, 32.122887])]:
        iso = np.trace(nmr.rhf.NMR(solve(atoms)).kernel(), axis1=1, axis2=2)/3
        print("27  GIAO shielding / ppm", iso)
        assert_allclose(iso[:2], target, atol=2.e-4)
        assert_allclose(iso[1:], target[1], atol=2.e-4)


def couplings():
    from scipy import constants as c
    hf = solve("H 0 0 .917; F 0 0 0")
    ch3f = solve([("C", (0., 0., 0.)), ("F", (0., 0., 1.382))]+[
        ("H", 1.09*np.array([np.sqrt(8)*np.cos(t), np.sqrt(8)*np.sin(t), -1])/3)
        for t in np.arange(3)*2*np.pi/3])
    # Extension tensors already contain nist.ALPHA**4. Match the notebook's CODATA constants.
    scale = (c.physical_constants["Hartree energy"][0]/c.h)*(c.m_e/(2*c.m_p))**2
    scale *= (c.alpha/nist.ALPHA)**4
    for f, i, j, target in [(hf, 0, 1, 524.584975), (ch3f, 0, 1, -66.129593),
                            (ch3f, 0, 2, 163.449535), (ch3f, 1, 2, 57.699604)]:
        job = ssc.rhf.SpinSpinCoupling(f)
        job.nuc_pair = [(i, j)]
        job.with_fcsd, job.max_cycle_cphf = True, 100
        gg = np.prod([gyro.get_nuc_g_factor(f.mol.atom_symbol(k)) for k in (i, j)])
        J = scale*gg*np.trace(job.kernel()[0])/3
        print("29  pair", i, j, "isotropic coupling / Hz", J)
        assert_allclose(J, target, atol=.005)


if __name__ == "__main__":
    magnetizabilities()
    shieldings()
    couplings()
