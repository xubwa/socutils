#
# State-specific Mukherjee multireference coupled cluster (Mk-MRCC) of
# arbitrary excitation rank, in the explicit determinant space of the
# correlated spin-orbitals (spinors).
#
# Jeziorski-Monkhorst ansatz: one cluster operator per reference determinant
# Phi_mu of a complete model space,
#
#     Psi = sum_mu c_mu exp(T_mu) Phi_mu,
#
# T_mu containing the excitations of rank 1..n out of Phi_mu whose target is
# not a model-space determinant (no internal amplitudes).  The Mk-MRCC
# equations (Mahapatra, Datta, Mukherjee 1999; Evangelista, Allen, Schaefer
# 2007) are, for every reference mu and every excited determinant q of it,
#
#     R^mu_q = c_mu <q| e^{-T_mu} H e^{T_mu} |mu>
#              + sum_{nu != mu} Heff_{mu nu} c_nu <q| e^{-T_mu} e^{T_nu} |mu>  = 0,
#
#     Heff_{mu nu} = <mu| H e^{T_nu} |nu>,      sum_nu Heff_{mu nu} c_nu = E c_mu.
#
# Everything is evaluated with matrices in the determinant space (the
# exponentials of the nilpotent excitation operators applied to vectors), so
# the equations hold exactly for any rank n: there is no hand-derived algebra
# to get wrong.  For one reference the equations are single-reference CC of
# rank n (CCSD, CCSDT, ...); for the full rank they give full CI.  The cost
# grows with the determinant space: small systems, reference values and the
# validation of tensor implementations.
#
# Conventions: a determinant is an integer bitmask over the correlated
# spin-orbitals; the Hamiltonian is pyscf's spinor FCI matrix
# (socutils.fci.zfci.make_hmat, chemists' integrals (pq|rs)) in the order of
# pyscf.fci.cistring strings.  The fermion signs of the excitation operators
# here count the occupied orbitals below an index; pyscf's count those above.
# For a fixed number of electrons the two determinant bases differ by one
# overall sign (-1)^(N(N-1)/2), so the matrix of H is the same in both.
#
# The excitation operator X^mu_q of reference mu and target q (holes h_1 <
# h_2 < ..., particles p_1 < p_2 < ...) is  s * a+_{p..} .. a+_{p1} a_{h..} .. a_{h1}
# applied in that order, with s chosen so that X^mu_q |mu> = +|q>; then
# T_mu |mu> = sum_q t^mu_q |q>.
#

import itertools
import numpy as np
import scipy.sparse
from pyscf import lib
from pyscf.lib import logger
from pyscf.fci import cistring


# ---------------------------------------------------------------------------
# determinants and fermion signs (vectorized over arrays of bitmasks)

def _popcount(x):
    return np.bitwise_count(np.asarray(x, dtype=np.int64)).astype(np.int64)


def _sign_below(dets, p):
    '''(-1)^(number of occupied orbitals with index < p), elementwise.'''
    low = np.int64((1 << p) - 1)
    return 1 - 2 * (_popcount(dets & low) & 1)


def _apply_string(dets, holes, parts):
    '''Apply  a+_{parts[-1]} .. a+_{parts[0]} a_{holes[-1]} .. a_{holes[0]}
    (annihilations first, in the order given, then creations) to an array
    of determinants that contain all holes and none of the particles.
    Returns (new determinants, signs).'''
    d = dets.copy()
    sgn = np.ones(len(d), dtype=np.int64)
    for h in holes:
        sgn *= _sign_below(d, h)
        d &= ~np.int64(1 << h)
    for p in parts:
        sgn *= _sign_below(d, p)
        d |= np.int64(1 << p)
    return d, sgn


def _occ(mask, norb):
    return [p for p in range(norb) if (mask >> p) & 1]


def determinants(norb, nelec):
    '''The determinants (bitmasks) in the order of pyscf's FCI strings.'''
    return np.asarray(cistring.make_strings(range(norb), nelec), dtype=np.int64)


# ---------------------------------------------------------------------------
# excitation operators of one reference

class _Excitations:
    '''The excitations of rank 1..rank out of the reference determinant ref
    whose targets are not in the model space, and the sparse pattern of
    their operators over the whole determinant space.

    Attributes:
        target  : index (in dets) of the excited determinant q of each excitation
        rank    : excitation rank of each
        rows, cols, sgn, qid : the nonzero elements X_q[rows, cols] = sgn of
                  all operators together, qid the excitation they belong to;
                  T = sum_q t_q X_q is then a sparse matrix with data sgn * t[qid]
    '''

    def __init__(self, ref, dets, space, norb, rank, internal):
        occ = _occ(int(ref), norb)
        vir = [p for p in range(norb) if p not in occ]
        targets, ranks = [], []
        rows, cols, sgns, qids = [], [], [], []
        nq = 0
        for k in range(1, rank + 1):
            for holes in itertools.combinations(occ, k):
                hmask = 0
                for h in holes:
                    hmask |= 1 << h
                for parts in itertools.combinations(vir, k):
                    pmask = 0
                    for p in parts:
                        pmask |= 1 << p
                    tgt = (int(ref) & ~hmask) | pmask
                    if tgt in internal or not space.contains(tgt):
                        continue
                    # the sign that makes X_q |ref> = +|q>
                    _, s_ref = _apply_string(np.array([ref], dtype=np.int64), holes, parts)
                    s_ref = int(s_ref[0])
                    # every determinant the operator does not annihilate
                    sel = np.nonzero(((dets & hmask) == hmask) & ((dets & pmask) == 0))[0]
                    new, s = _apply_string(dets[sel], holes, parts)
                    rows.append(space.index(new))
                    cols.append(sel)
                    sgns.append(s * s_ref)
                    qids.append(np.full(len(sel), nq, dtype=np.int64))
                    targets.append(space.index(np.array([tgt], dtype=np.int64))[0])
                    ranks.append(k)
                    nq += 1
        self.nq = nq
        self.target = np.asarray(targets, dtype=np.int64)
        self.rank = np.asarray(ranks, dtype=np.int64)
        if nq:
            self.rows = np.concatenate(rows)
            self.cols = np.concatenate(cols)
            self.sgn = np.concatenate(sgns).astype(np.float64)
            self.qid = np.concatenate(qids)
        else:
            self.rows = self.cols = self.qid = np.zeros(0, dtype=np.int64)
            self.sgn = np.zeros(0)
        self.ndet = len(dets)

    def operator(self, t):
        '''T = sum_q t_q X_q as a sparse (ndet, ndet) matrix.'''
        return scipy.sparse.csr_matrix((self.sgn * t[self.qid], (self.rows, self.cols)),
                                       shape=(self.ndet, self.ndet))


def _expm_apply(op, vec, tol=0.0):
    '''exp(op) vec for a nilpotent op (the series terminates).'''
    out = vec.copy()
    term = vec.copy()
    n = 0
    while True:
        n += 1
        term = op @ term / n
        if not np.any(term) or np.abs(term).max() <= tol:
            break
        out = out + term
        if n > 64:
            raise RuntimeError('exp(T) series did not terminate: T is not nilpotent')
    return out


# ---------------------------------------------------------------------------
# DIIS that tolerates linearly dependent error vectors (redundant amplitudes,
# e.g. Mk-MRCC of full rank): the subspace problem is solved with a
# pseudo-inverse instead of a plain linear solve.

class _DIIS:
    def __init__(self, space=8):
        self.space = space
        self.x = []
        self.e = []

    def update(self, x, err):
        self.x.append(x.copy())
        self.e.append(err.copy())
        if len(self.x) > self.space:
            self.x.pop(0)
            self.e.pop(0)
        n = len(self.x)
        if n < 2:
            return x
        b = np.zeros((n + 1, n + 1), dtype=complex)
        b[0, 1:] = b[1:, 0] = 1
        for i in range(n):
            for j in range(i + 1):
                b[i + 1, j + 1] = np.vdot(self.e[i], self.e[j])
                b[j + 1, i + 1] = b[i + 1, j + 1].conjugate()
        scale = max(abs(b[k, k]) for k in range(1, n + 1))
        if scale == 0:
            return x
        b[1:, 1:] /= scale
        rhs = np.zeros(n + 1, dtype=complex)
        rhs[0] = 1
        c = np.linalg.pinv(b, rcond=1e-14) @ rhs
        return sum(c[i + 1] * self.x[i] for i in range(n))


def model_eig(heff, c_old, root=0):
    '''The eigenvector of Heff followed: the root of largest overlap with
    c_old, or the root `root` in energy order without it (right
    eigenvectors; Heff is not Hermitian).  Phase: the largest coefficient
    real positive; norm 1.'''
    e, v = np.linalg.eig(heff)
    if c_old is None:
        k = np.argsort(e.real)[root]
    else:
        ov = np.abs(v.conj().T @ c_old) / np.linalg.norm(v, axis=0)
        k = int(np.argmax(ov))
    c = v[:, k]
    j = int(np.argmax(np.abs(c)))
    c = c * (abs(c[j]) / c[j]) / np.linalg.norm(c)
    return e[k], c


# ---------------------------------------------------------------------------
# the solver

class MkMRCC(lib.StreamObject):
    '''Mk-MRCC of excitation rank `rank` (1: S, 2: SD, 3: SDT, ...) in the
    determinant space of `norb` correlated spin-orbitals with `nelec`
    electrons.

    Args:
        h1e  : (norb, norb) one-electron Hamiltonian of the correlated orbitals
               (frozen core folded in)
        eri  : (norb,)*4 two-electron integrals, chemists' notation (pq|rs)
        norb, nelec : correlated spin-orbitals and electrons
        model_dets : the reference determinants (bitmasks), a complete model
               space (e.g. the CAS determinants of one symmetry)
        rank : excitation rank of the cluster operators
        ecore : constant energy (core + nuclear repulsion)

    Attributes after kernel():
        e_tot, e_corr (= e_tot minus the energy of the model-space CI root),
        c (model-space coefficients), t (list of amplitude vectors, one per
        reference), converged
    '''

    conv_tol = 1e-10            # on the energy
    conv_tol_residual = 1e-8    # largest |R / (c D)| (the amplitude step)
    max_cycle = 200
    diis_space = 8
    root = 0                    # the model-space CI root followed
    ctol = 1e-6                 # references with |c_mu| < ctol * max|c| get no amplitude step
                                # (zero by symmetry: their amplitudes do not enter the energy)

    def __init__(self, h1e, eri, norb, nelec, model_dets, rank=2, ecore=0.0,
                 hmat=None, orb_labels=None, verbose=logger.NOTE, stdout=None):
        '''orb_labels: additive symmetry labels of the spin-orbitals / spinors
        (e.g. 2 m_s, 2 m_j) conserved by H.  The determinant space and the
        excitations are then those of the label sum of the model space;
        without them excitations into other symmetry sectors are kept (their
        amplitudes are zero, but a determinant of another sector degenerate
        with E, e.g. an M_s = +-1 triplet component, gives a 0/0 step).
        hmat, if given, is over all determinants of `determinants(norb, nelec)`.'''
        import sys
        self.verbose = verbose
        self.stdout = stdout if stdout is not None else sys.stdout
        self.norb = norb
        self.nelec = nelec
        self.rank = rank
        self.ecore = ecore
        dets = determinants(norb, nelec)
        self.model_dets = np.asarray(sorted(int(m) for m in model_dets), dtype=np.int64)
        if hmat is None:
            from socutils.fci import zfci
            hmat = zfci.make_hmat(np.asarray(h1e, dtype=complex), np.asarray(eri, dtype=complex),
                                  norb, nelec)
        hmat = scipy.sparse.csr_matrix(hmat)
        if orb_labels is not None:
            lab = np.asarray(orb_labels)
            def label(m):
                return sum(lab[p] for p in _occ(int(m), norb))
            target = label(self.model_dets[0])
            assert all(label(m) == target for m in self.model_dets), \
                'model determinants of different symmetry'
            sel = np.array([i for i, m in enumerate(dets) if label(m) == target], dtype=np.int64)
            dets = dets[sel]
            hmat = hmat[sel][:, sel]
        self.dets = dets
        order = np.argsort(self.dets)
        self._sorted = self.dets[order]
        self._order = order
        self.hmat = hmat.tocsr()
        self.hdiag = np.real(self.hmat.diagonal())
        self.model_idx = self.index(self.model_dets)
        internal = set(int(m) for m in self.model_dets)
        self.exc = [_Excitations(m, self.dets, self, norb, rank, internal)
                    for m in self.model_dets]
        self.e_tot = None
        self.converged = False

    def index(self, masks):
        '''Positions of determinants (bitmasks) in self.dets.'''
        masks = np.atleast_1d(np.asarray(masks, dtype=np.int64))
        pos = np.searchsorted(self._sorted, masks)
        if np.any(pos >= len(self._sorted)) or np.any(self._sorted[np.minimum(pos, len(self._sorted) - 1)] != masks):
            raise KeyError('determinant not in the determinant space')
        return self._order[pos]

    def contains(self, mask):
        pos = np.searchsorted(self._sorted, mask)
        return pos < len(self._sorted) and self._sorted[pos] == mask

    # ---- the pieces of the equations

    def _unit(self, i):
        v = np.zeros(len(self.dets), dtype=complex)
        v[i] = 1.0
        return v

    def heff(self, tops):
        '''Heff[mu, nu] = <mu| H exp(T_nu) |nu>.'''
        M = len(self.model_dets)
        h = np.zeros((M, M), dtype=complex)
        for nu in range(M):
            w = self.hmat @ _expm_apply(tops[nu], self._unit(self.model_idx[nu]))
            h[:, nu] = w[self.model_idx]
        return h

    def residuals(self, t, c, heff):
        '''R^mu_q for all references (list of vectors over their excitations).'''
        M = len(self.model_dets)
        tops = [self.exc[mu].operator(t[mu]) for mu in range(M)]
        res = []
        for mu in range(M):
            ex = self.exc[mu]
            phi = self._unit(self.model_idx[mu])
            # c_mu <q| e^{-T_mu} H e^{T_mu} |mu>
            v = _expm_apply(-tops[mu], self.hmat @ _expm_apply(tops[mu], phi)) * c[mu]
            # sum_{nu != mu} Heff_{mu nu} c_nu <q| e^{-T_mu} e^{T_nu} |mu>
            for nu in range(M):
                if nu == mu:
                    continue
                v += heff[mu, nu] * c[nu] * _expm_apply(-tops[mu], _expm_apply(tops[nu], phi))
            res.append(v[ex.target])
        return res

    def _model_eig(self, heff, c_old):
        return model_eig(heff, c_old, self.root)

    def kernel(self, t0=None, ci0=None):
        '''ci0: a model-space vector; the model-space CI root of largest overlap
        with it is followed (default: the root `root` in energy order).'''
        log = logger.new_logger(self, self.verbose)
        M = len(self.model_dets)
        nq = [ex.nq for ex in self.exc]
        log.info('Mk-MRCC rank %d: %d correlated spin-orbitals, %d electrons, %d determinants, '
                 '%d references, %s amplitudes', self.rank, self.norb, self.nelec, len(self.dets),
                 M, nq)
        # the model-space CI (bare Heff with T = 0) gives the start
        hmod = self.hmat[self.model_idx][:, self.model_idx].toarray()
        e0, c = self._model_eig(hmod, None if ci0 is None else np.asarray(ci0, dtype=complex))
        self.e_cas = e0.real
        log.info('model-space CI root %d: E = %.12f', self.root, e0.real + self.ecore)
        if t0 is None:
            t = [np.zeros(n, dtype=complex) for n in nq]
        else:
            t = [np.asarray(x, dtype=complex).copy() for x in t0]
        # the diagonal of dR^mu_q / dt^mu_q: c_mu (<q|H|q> - <mu|H|mu> + Heff_mumu - E);
        # its <mu|H|mu> - <q|H|q> part (Epstein-Nesbet) is fixed, the rest is
        # updated every cycle
        den0 = [self.hdiag[self.model_idx[mu]] - self.hdiag[self.exc[mu].target] for mu in range(M)]
        adiis = _DIIS(self.diis_space)
        e_old = None
        self.converged = False
        for it in range(self.max_cycle):
            tops = [self.exc[mu].operator(t[mu]) for mu in range(M)]
            heff = self.heff(tops)
            e, c = self._model_eig(heff, c)
            res = self.residuals(t, c, heff)
            cmin = self.ctol * np.abs(c).max()
            den = [den0[mu] + (e - heff[mu, mu]) for mu in range(M)]
            step = [res[mu] / (c[mu] * den[mu]) if abs(c[mu]) > cmin else np.zeros_like(res[mu])
                    for mu in range(M)]
            if it == 0:
                nskip = int(np.sum(np.abs(c) <= cmin))
                if nskip:
                    log.info('%d references with |c| <= %.1e max|c| (no amplitude step): |c| = %s',
                             nskip, self.ctol, np.array2string(np.abs(c), precision=3))
            smax = max([np.abs(s).max() if s.size else 0.0 for s in step])
            de = 0.0 if e_old is None else (e - e_old).real
            log.info('cycle %3d  E = %.12f  dE = % .3e  max|dt| = %.3e  Im E = %.1e',
                     it + 1, e.real + self.ecore, de, smax, e.imag)
            if e_old is not None and abs(de) < self.conv_tol and smax < self.conv_tol_residual:
                self.converged = True
                e_old = e
                break
            e_old = e
            tnew = np.concatenate([t[mu] + step[mu] for mu in range(M)]) if sum(nq) else np.zeros(0)
            if sum(nq):
                tnew = adiis.update(tnew, np.concatenate(step))
            off = 0
            for mu in range(M):
                t[mu] = tnew[off:off + nq[mu]]
                off += nq[mu]
        self.t = t
        self.c = c
        self.e_tot = e_old.real + self.ecore
        self.e_corr = e_old.real - self.e_cas
        log.note('Mk-MRCC rank %d  E = %.12f  E_corr = %.12f  converged %s',
                 self.rank, self.e_tot, self.e_corr, self.converged)
        return self.e_tot, self.c, self.t


# ---------------------------------------------------------------------------
# model spaces

def cas_determinants(norb, nelec, ncore, ncas, nelecas, orb_labels=None, target_label=None):
    '''The determinants of a complete active space inside `norb` correlated
    spin-orbitals: orbitals 0..ncore-1 occupied, ncore..ncore+ncas-1 the
    active ones with nelecas electrons, the rest empty.  With orb_labels
    (additive symmetry labels per orbital, e.g. 2 m_j) only those whose label
    sum equals target_label are kept (a complete model space of one symmetry).
    '''
    assert ncore + nelecas == nelec
    core = 0
    for p in range(ncore):
        core |= 1 << p
    out = []
    for occ in itertools.combinations(range(ncore, ncore + ncas), nelecas):
        m = core
        for p in occ:
            m |= 1 << p
        if orb_labels is not None and target_label is not None:
            if sum(orb_labels[p] for p in _occ(m, norb)) != target_label:
                continue
        out.append(m)
    return out
