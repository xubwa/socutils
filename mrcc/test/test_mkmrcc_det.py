'''Checks of the determinant-space Mk-MRCC (socutils.mrcc.mkmrcc_det) on
non-relativistic spin-orbital Hamiltonians built from pyscf RHF:

  * one reference, rank 2   ==  pyscf GCCSD
  * one reference, rank 3   ==  socutils.cc._ccsdt_bruteforce (CCSDT)
  * full rank               ==  FCI (one reference and a multireference model space)
  * a two-configuration case (H4 near the square geometry, CAS(2,2) M_s = 0):
    the error against FCI falls with the rank and vanishes at full rank

run:  python -m pytest -q mrcc/test/test_mkmrcc_det.py   (or as a script)
'''
import numpy as np
from pyscf import gto, scf, ao2mo, fci, cc
from socutils.mrcc import mkmrcc_det
from socutils.mrcc.mkmrcc_det import MkMRCC, cas_determinants


def spinorb_integrals(mf, nfrozen=0):
    '''Spin-orbital (alpha, beta interleaved, by orbital energy) one-electron
    Hamiltonian with the frozen core folded in, chemists' (pq|rs), the core
    energy (with nuclear repulsion), the orbital energies and 2 m_s labels.
    nfrozen: frozen spatial orbitals.'''
    mo = mf.mo_coeff
    nmo = mo.shape[1]
    h = mo.T @ mf.get_hcore() @ mo
    eri = ao2mo.restore(1, ao2mo.full(mf.mol, mo), nmo)
    n2 = 2 * nmo
    H = np.zeros((n2, n2))
    G = np.zeros((n2, n2, n2, n2))
    spin = np.array([0, 1] * nmo)
    sp = np.repeat(np.arange(nmo), 2)
    H = h[np.ix_(sp, sp)] * (spin[:, None] == spin[None, :])
    G = eri[np.ix_(sp, sp, sp, sp)] * ((spin[:, None] == spin[None, :])[:, :, None, None]
                                      * (spin[:, None] == spin[None, :])[None, None, :, :])
    nf = 2 * nfrozen
    ecore = mf.energy_nuc()
    hc = H.copy()
    if nf:
        c = slice(0, nf)
        ecore += np.einsum('ii', H[c, c])
        ecore += 0.5 * (np.einsum('iijj', G[c, c, c, c]) - np.einsum('ijji', G[c, c, c, c]))
        hc = H + np.einsum('pqii->pq', G[:, :, c, c]) - np.einsum('piiq->pq', G[:, c, c, :])
    a = slice(nf, n2)
    eps = mf.mo_energy[sp][a]
    return hc[a, a], G[a, a, a, a], ecore, eps, (1 - 2 * spin)[a]


def fci_energy(h1, eri, norb, nelec, ecore):
    from socutils.fci import zfci
    e, _ = zfci.kernel(h1.astype(complex), eri.astype(complex), norb, nelec)
    return e + ecore


def h2o():
    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    return mol, mf


def test_single_reference_ccsd():
    mol, mf = h2o()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf, nfrozen=1)
    norb, nelec = h1.shape[0], mol.nelectron - 2
    ref = [(1 << nelec) - 1]
    mk = MkMRCC(h1, eri, norb, nelec, ref, rank=2, ecore=ecore, verbose=0)
    e, _, _ = mk.kernel()
    gmf = scf.addons.convert_to_ghf(mf)
    mcc = cc.GCCSD(gmf, frozen=2).run(conv_tol=1e-11, verbose=0)
    print('rank 2, one reference: %.10f   GCCSD %.10f   diff %.2e' % (e, mcc.e_tot, e - mcc.e_tot))
    assert abs(e - mcc.e_tot) < 1e-8


def test_single_reference_ccsdt():
    from socutils.cc import _ccsdt_bruteforce as bf
    mol, mf = h2o()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf, nfrozen=1)
    norb, nelec = h1.shape[0], mol.nelectron - 2
    ref = [(1 << nelec) - 1]
    mk = MkMRCC(h1, eri, norb, nelec, ref, rank=3, ecore=ecore, verbose=0)
    e, _, _ = mk.kernel()
    # the brute-force CCSDT of socutils, with its own Hamiltonian build and sign convention
    g = (eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)).astype(complex)
    fock = h1 + np.einsum('piqi->pq', g[:, :nelec, :, :nelec])
    ecc, *_ = bf.kernel(fock, g, nelec, norb, np.real(np.diag(fock)), conv_tol=1e-12)
    ehf = np.einsum('ii', h1[:nelec, :nelec]) + 0.5 * np.einsum('ijij', g[:nelec, :nelec, :nelec, :nelec])
    print('rank 3, one reference: %.10f   brute-force CCSDT %.10f   diff %.2e'
          % (e, ehf.real + ecore + ecc, e - (ehf.real + ecore + ecc)))
    assert abs(e - (ehf.real + ecore + ecc)) < 1e-8


def test_full_rank_is_fci():
    mol, mf = h2o()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf, nfrozen=1)
    norb, nelec = h1.shape[0], mol.nelectron - 2
    efci = fci_energy(h1, eri, norb, nelec, ecore)
    ref = [(1 << nelec) - 1]
    mk = MkMRCC(h1, eri, norb, nelec, ref, rank=nelec, ecore=ecore, verbose=0)
    e, _, _ = mk.kernel()
    print('full rank, one reference: %.10f   FCI %.10f   diff %.2e' % (e, efci, e - efci))
    assert abs(e - efci) < 1e-8


def h4(r=1.0, theta=88.0):
    # four H atoms on a circle-like rectangle (the D2h H4 model): theta = 90 is the square
    a = r * np.sin(np.radians(theta) / 2)
    b = r * np.cos(np.radians(theta) / 2)
    mol = gto.M(atom=[['H', (a, b, 0)], ['H', (-a, b, 0)], ['H', (a, -b, 0)], ['H', (-a, -b, 0)]],
                basis='6-31g', unit='Angstrom', verbose=0)
    mf = scf.RHF(mol).run()
    return mol, mf


def test_two_configuration_h4():
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    from socutils.fci import zfci
    efci, _ = zfci.kernel(h1.astype(complex), eri.astype(complex), norb, nelec, nroots=12)
    efci = np.asarray(efci) + ecore
    # CAS(2,2) in spatial orbitals = 2 electrons in spin-orbitals 2..5, M_s = 0:
    # |..aA bA|, |..aA bB|, |..aB bA|, |..aB bB| style determinants; the
    # closed-shell two-configuration singlet is followed (start on the two
    # closed-shell determinants)
    model = cas_determinants(norb, nelec, ncore=2, ncas=4, nelecas=2, orb_labels=lab, target_label=0)
    closed = [m for m in model if (m >> 2) & 3 in (0, 3)]
    ci0 = np.array([1.0 if m in closed else 0.0 for m in sorted(model)])
    out = []
    for rank in (2, 3, 4):
        mk = MkMRCC(h1, eri, norb, nelec, model, rank=rank, ecore=ecore, orb_labels=lab, verbose=0)
        e, c, _ = mk.kernel(ci0=ci0)
        k = int(np.argmin(abs(efci - e)))
        out.append((e, efci[k]))
        print('H4 CAS(2,2) M_s=0 (%d references) rank %d: E = %.10f  nearest FCI root %d %.10f  diff % .3e  conv %s  |c| = %s'
              % (len(model), rank, e, k, efci[k], e - efci[k], mk.converged, np.round(np.abs(c), 4)))
    assert abs(out[-1][0] - out[-1][1]) < 1e-8
    assert abs(out[1][0] - out[-1][0]) < abs(out[0][0] - out[-1][0])


def test_full_rank_open_shell_root():
    '''the open-shell M_s = 0 root of the same model space, full rank: an FCI root as well'''
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    from socutils.fci import zfci
    efci, _ = zfci.kernel(h1.astype(complex), eri.astype(complex), norb, nelec, nroots=12)
    efci = np.asarray(efci) + ecore
    model = cas_determinants(norb, nelec, ncore=2, ncas=4, nelecas=2, orb_labels=lab, target_label=0)
    mk = MkMRCC(h1, eri, norb, nelec, model, rank=nelec, ecore=ecore, orb_labels=lab, verbose=0)
    e, c, _ = mk.kernel()
    k = int(np.argmin(abs(efci - e)))
    print('H4 open-shell M_s=0 root, full rank: E = %.10f  FCI root %d %.10f  diff % .3e' % (e, k, efci[k], e - efci[k]))
    assert abs(e - efci[k]) < 1e-8


if __name__ == '__main__':
    test_single_reference_ccsd()
    test_single_reference_ccsdt()
    test_full_rank_is_fci()
    test_two_configuration_h4()
    test_full_rank_open_shell_root()
