'''The tensor Mk-MRCC (socutils.mrcc.mkmrcc, ranks 2 and 3) against the
determinant-space one (socutils.mrcc.mkmrcc_det) of the same rank:

  * the operator algebra: wedge / exp_components against products of
    determinant-space excitation operators
  * one reference: rank 2 == GCCSD, rank 3 == brute-force CCSDT
  * H4 CAS(2,2) M_s = 0, closed- and open-shell roots, ranks 2 and 3
  * spinor X2C H2O, CAS(2e, 4 spinors), ranks 2 and 3
  * Heff: heff_direct == the residual form for nearby references (random
    amplitudes); H4 CAS(4,4) M_s = 0, references up to four-fold apart,
    rank 2 == mkmrcc_det

    python mrcc/test/test_mkmrcc_tensor.py   (SOCUTILS_ENV selects the checkout under test)
'''
import os, sys, itertools
sys.path.insert(0, os.environ.get('SOCUTILS_ENV', os.path.expanduser('~/apps/socutils-git-env')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import scipy.sparse
from pyscf import scf, cc
from socutils.mrcc import mkmrcc, mkmrcc_det, interface
from socutils.mrcc.mkmrcc_det import cas_determinants, _apply_string
from test_mkmrcc_det import h2o, h4, spinorb_integrals
from test_mkmrcc_spinor import spinor_scf, casci


def _operator(det_solver, mu, tensors):
    '''The determinant-space matrix of the excitation operator of reference mu
    with tensors [None, X_1, X_2, ..] (rank k <= len - 1).'''
    ref = det_solver.refs_tensor[mu]
    n = len(det_solver.dets)
    op = scipy.sparse.csr_matrix((n, n), dtype=complex)
    for k in range(1, len(tensors)):
        for holes in itertools.combinations(range(ref.nocc), k):
            for parts in itertools.combinations(range(ref.nvir), k):
                x = tensors[k][holes + parts]
                if x == 0:
                    continue
                hg = [ref.occ[i] for i in holes]
                pg = [ref.vir[a] for a in parts]
                hm = sum(1 << p for p in hg)
                pm = sum(1 << p for p in pg)
                d = det_solver.dets
                sel = np.nonzero(((d & hm) == hm) & ((d & pm) == 0))[0]
                new, s = _apply_string(d[sel], hg, pg[::-1])
                op = op + scipy.sparse.csr_matrix((x * s, (det_solver.index(new), sel)), shape=(n, n))
    return op


def test_operator_algebra():
    '''exp(D) from the tensor recursion == exp of the operator matrix, applied to |mu>.'''
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    model = cas_determinants(norb, nelec, ncore=2, ncas=4, nelecas=2)
    ten = mkmrcc.MkMRCC(h1, eri, norb, nelec, model, rank=3, verbose=0)
    det = mkmrcc_det.MkMRCC(h1, eri, norb, nelec, model, rank=1, verbose=0)
    det.refs_tensor = ten.refs
    rng = np.random.default_rng(1)
    mu = 2
    ref = ten.refs[mu]
    D = [None]
    for k in (1, 2):
        x = rng.normal(size=ref.mask[k].shape) * 0.3
        if k == 1:
            D.append(x.astype(complex))
        else:
            D.append((x - x.transpose(1, 0, 2, 3) - x.transpose(0, 1, 3, 2) + x.transpose(1, 0, 3, 2)).astype(complex))
    C = mkmrcc.exp_components(D, 4)
    op = _operator(det, mu, D)
    phi = np.zeros(len(det.dets), dtype=complex)
    phi[det.model_idx[mu]] = 1
    ref_vec = mkmrcc_det._expm_apply(op, phi)
    vec = _operator(det, mu, C) @ phi + phi
    err = np.abs(vec - ref_vec).max()
    print('exp(D1 + D2) |mu>, tensor recursion vs operator matrix: max error %.2e' % err)
    assert err < 1e-12


def test_single_reference():
    from socutils.cc import _ccsdt_bruteforce as bf
    mol, mf = h2o()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf, nfrozen=1)
    norb, nelec = h1.shape[0], mol.nelectron - 2
    ref = [(1 << nelec) - 1]
    e2 = mkmrcc.MkMRCC(h1, eri, norb, nelec, ref, rank=2, ecore=ecore, verbose=0).kernel()[0]
    gmf = scf.addons.convert_to_ghf(mf)
    ecc = cc.GCCSD(gmf, frozen=2).run(conv_tol=1e-11, verbose=0).e_tot
    print('tensor rank 2, one reference: %.10f   GCCSD %.10f   diff %.2e' % (e2, ecc, e2 - ecc))
    assert abs(e2 - ecc) < 1e-8
    e3 = mkmrcc.MkMRCC(h1, eri, norb, nelec, ref, rank=3, ecore=ecore, verbose=0).kernel()[0]
    g = (eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)).astype(complex)
    fock = h1 + np.einsum('piqi->pq', g[:, :nelec, :, :nelec])
    et, *_ = bf.kernel(fock, g, nelec, norb, np.real(np.diag(fock)), conv_tol=1e-12)
    ehf = np.einsum('ii', h1[:nelec, :nelec]) + 0.5 * np.einsum('ijij', g[:nelec, :nelec, :nelec, :nelec])
    et = ehf.real + ecore + et
    print('tensor rank 3, one reference: %.10f   CCSDT %.10f   diff %.2e' % (e3, et, e3 - et))
    assert abs(e3 - et) < 1e-8


def test_h4():
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    model = cas_determinants(norb, nelec, ncore=2, ncas=4, nelecas=2, orb_labels=lab, target_label=0)
    closed = [m for m in model if (m >> 2) & 3 in (0, 3)]
    ci_closed = np.array([1.0 if m in closed else 0.0 for m in sorted(model)])
    for name, ci0 in (('closed-shell', ci_closed), ('open-shell', None)):
        for rank in (2, 3):
            kw = dict(rank=rank, ecore=ecore, orb_labels=lab, verbose=0)
            mt = mkmrcc.MkMRCC(h1, eri, norb, nelec, model, **kw)
            et = mt.kernel(ci0=ci0)[0]
            md = mkmrcc_det.MkMRCC(h1, eri, norb, nelec, model, **kw)
            ed = md.kernel(ci0=ci0)[0]
            print('H4 CAS(2,2) %s root rank %d: tensor %.10f  det %.10f  diff %.2e  conv %s %s'
                  % (name, rank, et, ed, et - ed, mt.converged, md.converged))
            assert mt.converged and abs(et - ed) < 1e-8


def test_spinor_cas():
    mol, mf = spinor_scf()
    mc = casci(mf, 4, 2)
    for rank in (2, 3):
        mt = interface.from_cas(mc, rank=rank, nfrozen=2, solver='tensor', verbose=0)
        et = mt.kernel()[0]
        md = interface.from_cas(mc, rank=rank, nfrozen=2, solver='det', verbose=0)
        ed = md.kernel()[0]
        print('spinor CAS(2e,4) rank %d: tensor %.10f  det %.10f  diff %.2e  conv %s %s'
              % (rank, et, ed, et - ed, mt.converged, md.converged))
        assert mt.converged and abs(et - ed) < 1e-8


def test_heff_direct():
    '''heff_direct against the residual form of Heff, random amplitudes.'''
    from socutils.mrcc.mkmrcc import _residuals
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    model = cas_determinants(norb, nelec, ncore=2, ncas=4, nelecas=2)
    rng = np.random.default_rng(7)
    for rank in (2, 3):
        mk = mkmrcc.MkMRCC(h1, eri, norb, nelec, model, rank=rank, verbose=0)
        t = []
        for ref in mk.refs:
            tm = ref.zeros(rank)
            for k in range(1, rank + 1):
                x = rng.normal(size=tm[k].shape) + 1j * rng.normal(size=tm[k].shape)
                # antisymmetrize over the holes and over the particles
                y = 0
                for po in itertools.permutations(range(k)):
                    for pv in itertools.permutations(range(k)):
                        y = y + mkmrcc._parity(po) * mkmrcc._parity(pv) * x.transpose(list(po) + [k + q for q in pv])
                tm[k] = 0.05 * np.where(ref.mask[k], y, 0)
            t.append(tm)
        res = [_residuals(mk.refs[mu].eris, t[mu], rank) for mu in range(len(mk.refs))]
        h = mk.heff(t, res)
        err = 0.0
        for mu in range(len(mk.refs)):
            for nu in range(len(mk.refs)):
                if mu != nu:
                    err = max(err, abs(mk.heff_direct(mu, nu, t[nu]) - h[mu, nu]))
        print('rank %d: Heff direct vs residual form, random amplitudes: max error %.2e (max |Heff| %.2e)'
              % (rank, err, np.abs(h - np.diag(np.diag(h))).max()))
        assert err < 1e-12


def test_distant_references():
    '''H4 CAS(4,4) M_s = 0: references up to four-fold apart, Heff partly
    from heff_direct; rank 2 against the determinant-space solver.'''
    mol, mf = h4()
    h1, eri, ecore, eps, lab = spinorb_integrals(mf)
    norb, nelec = h1.shape[0], mol.nelectron
    model = cas_determinants(norb, nelec, ncore=0, ncas=8, nelecas=4, orb_labels=lab, target_label=0)
    kw = dict(rank=2, ecore=ecore, orb_labels=lab, verbose=0)
    mt = mkmrcc.MkMRCC(h1, eri, norb, nelec, model, **kw)
    kmax = max(k for k, idx, s in mt._exc.values())
    et = mt.kernel()[0]
    md = mkmrcc_det.MkMRCC(h1, eri, norb, nelec, model, **kw)
    ed = md.kernel()[0]
    print('H4 CAS(4,4) M_s=0 (%d references, up to %d-fold apart) rank 2: tensor %.10f  det %.10f  '
          'diff %.2e  conv %s %s' % (len(model), kmax, et, ed, et - ed, mt.converged, md.converged))
    assert kmax > 2 and mt.converged and abs(et - ed) < 1e-8


if __name__ == '__main__':
    test_operator_algebra()
    test_single_reference()
    test_h4()
    test_spinor_cas()
    test_heff_direct()
    test_distant_references()
