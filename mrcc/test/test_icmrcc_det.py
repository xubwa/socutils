'''Checks of the determinant-space ic-MRCC (socutils.mrcc.icmrcc_det):

  * no active orbitals: rank 2 == GCCSD, rank 3 == brute-force CCSDT
  * full rank, relax = 'full' == FCI (H4 STO-3G CAS(2,2), M_s = 0 root 0)
  * no active orbitals and no spectator operators: the single-reference
    limit is exactly CC
  * the components of a triplet (H4 CAS(2,2), M_s = 0 with two determinants
    against M_s = 1 with one), state-specific: NOT degenerate at truncated
    rank (spin-orbital operators do not commute with S-; ~0.6-0.9 mEh at
    rank 2, as for the Mk ansatz); printed, not asserted.  With spin-free
    operators, or with one T common to the three components (ensemble),
    they are degenerate (scripts in o2zfs_coord/mkmrcc).
  * dethamil.sparse_hamiltonian == zfci.make_hmat on a subset of determinants

    python mrcc/test/test_icmrcc_det.py   (SOCUTILS_ENV selects the checkout under test)
'''
import os, sys
sys.path.insert(0, os.environ.get('SOCUTILS_ENV', os.path.expanduser('~/apps/socutils-git-env')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pyscf import scf, cc
from socutils.mrcc.icmrcc_det import ICMRCC
from test_mkmrcc_det import h2o, h4, spinorb_integrals


def test_single_reference():
    from socutils.cc import _ccsdt_bruteforce as bf
    mol, mf = h2o()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf, nfrozen=1)
    norb, nelec = h1.shape[0], mol.nelectron - 2
    e2 = ICMRCC(h1, eri, norb, nelec, nelec, 0, 0, rank=2, ecore=ecore, verbose=0).kernel()[0]
    gmf = scf.addons.convert_to_ghf(mf)
    ecc = cc.GCCSD(gmf, frozen=2).run(conv_tol=1e-11, verbose=0).e_tot
    print('no active orbitals, rank 2: %.10f   GCCSD %.10f   diff %.2e' % (e2, ecc, e2 - ecc))
    assert abs(e2 - ecc) < 1e-8
    e3 = ICMRCC(h1, eri, norb, nelec, nelec, 0, 0, rank=3, ecore=ecore, verbose=0).kernel()[0]
    g = (eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)).astype(complex)
    fock = h1 + np.einsum('piqi->pq', g[:, :nelec, :, :nelec])
    et, *_ = bf.kernel(fock, g, nelec, norb, np.real(np.diag(fock)), conv_tol=1e-12)
    ehf = np.einsum('ii', h1[:nelec, :nelec]) + 0.5 * np.einsum('ijij', g[:nelec, :nelec, :nelec, :nelec])
    et = ehf.real + ecore + et
    print('no active orbitals, rank 3: %.10f   CCSDT %.10f   diff %.2e' % (e3, et, e3 - et))
    assert abs(e3 - et) < 1e-8


def _h4():
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    return mol, h1, eri, ecore, lab


def test_full_rank_is_fci():
    from socutils.fci import zfci
    from pyscf import gto, scf
    mol = gto.M(atom=[['H', (0.5, 0.5, 0)], ['H', (-0.5, 0.5, 0)], ['H', (0.5, -0.55, 0)], ['H', (-0.5, -0.55, 0)]],
                basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    efci = np.asarray(zfci.kernel(h1.astype(complex), eri.astype(complex), norb, nelec, nroots=12)[0]) + ecore
    for relax in ('full', 'once', 'none'):
        ic = ICMRCC(h1, eri, norb, nelec, 2, 4, 2, rank=nelec, ecore=ecore, orb_labels=lab,
                    target_label=0, relax=relax, verbose=0)
        e = ic.kernel()[0]
        k = int(np.argmin(abs(efci - e)))
        print('H4 CAS(2,2) M_s=0 root 0, full rank, relax %-4s: %.10f  nearest FCI %.10f  diff % .2e  conv %s'
              % (relax, e, efci[k], e - efci[k], ic.converged))
        if relax == 'full':
            assert ic.converged and abs(e - efci[k]) < 1e-8


def test_triplet_components():
    mol, h1, eri, ecore, lab = _h4()
    norb, nelec = h1.shape[0], mol.nelectron
    for rank in (2, 3):
        for relax in ('full', 'none'):
            kw = dict(rank=rank, ecore=ecore, orb_labels=lab, relax=relax, verbose=0)
            a = ICMRCC(h1, eri, norb, nelec, 2, 4, 2, target_label=2, **kw)
            e1 = a.kernel()[0]
            b = ICMRCC(h1, eri, norb, nelec, 2, 4, 2, target_label=0, **kw)
            hcas = b.hmat[b.cas_idx][:, b.cas_idx].toarray()
            b.root = int(np.argmin(abs(np.sort(np.linalg.eigvalsh(hcas)) - a.e_cas)))
            e0 = b.kernel()[0]
            print('H4 triplet, state-specific, rank %d relax %-4s: M_s=1 %.10f  M_s=0 %.10f  diff % .2e Eh  conv %s %s'
                  % (rank, relax, e1, e0, e0 - e1, a.converged, b.converged))
            assert a.converged and b.converged


def test_single_reference_no_spectators():
    '''the M_s = 1 determinant of H4 (a one-determinant CAS), no spectator
    operators: rank 2 == CCSD of that determinant'''
    from socutils.mrcc.mkmrcc_det import MkMRCC, cas_determinants
    mol, h1, eri, ecore, lab = _h4()
    norb, nelec = h1.shape[0], mol.nelectron
    m1 = cas_determinants(norb, nelec, 2, 4, 2, lab, 2)
    ecc = MkMRCC(h1, eri, norb, nelec, m1, rank=2, ecore=ecore, orb_labels=lab, verbose=0).kernel()[0]
    e = ICMRCC(h1, eri, norb, nelec, 2, 4, 2, rank=2, ecore=ecore, orb_labels=lab, target_label=2,
               spectators=False, verbose=0).kernel()[0]
    print('H4 M_s=1 determinant, no spectators, rank 2: %.10f  CCSD %.10f  diff %.2e' % (e, ecc, e - ecc))
    assert abs(e - ecc) < 1e-8


def test_sparse_hamiltonian():
    from socutils.fci import zfci
    from socutils.mrcc.dethamil import sparse_hamiltonian
    from socutils.mrcc.mkmrcc_det import determinants
    mol, h1, eri, ecore, lab = _h4()
    norb, nelec = h1.shape[0], mol.nelectron
    dets = determinants(norb, nelec)
    H0 = zfci.make_hmat(h1.astype(complex), eri.astype(complex), norb, nelec)
    sel = np.arange(0, len(dets), 5)
    err = abs(sparse_hamiltonian(h1, eri, dets[sel]).toarray() - H0[np.ix_(sel, sel)]).max()
    print('sparse_hamiltonian vs zfci.make_hmat on %d determinants: %.2e' % (len(sel), err))
    assert err < 1e-12


if __name__ == '__main__':
    test_single_reference()
    test_full_rank_is_fci()
    test_triplet_components()
    test_single_reference_no_spectators()
    test_sparse_hamiltonian()
