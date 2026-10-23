#
# Internally contracted multireference coupled cluster (ic-MRCC) of arbitrary
# excitation rank, in the explicit determinant space of the correlated
# spin-orbitals (spinors): reference values for tensor implementations.
#
#     Psi = exp(T) Psi_0,   Psi_0 = sum_I c_I Phi_I  (a CAS state of one symmetry),
#
#     T = sum_mu t_mu X_mu,  X_mu = a+_{p1} .. a+_{pk} a_{qk} .. a_{q1},  k = 1..n,
#
# creators p in active + virtual, annihilators q in core + active, label
# conserving, all of them except the purely active ones (those rotate within
# the CAS and are the job of the c_I).  Every X_mu moves electrons up the
# ladder core -> active -> virtual, so T is nilpotent and exp(+-T) applied to a
# vector is a finite series; the X_mu do not commute (active indices), and the
# BCH series of e^{-T} H e^{T} is not truncated: here it is never expanded,
# H_bar Psi_0 = e^{-T} (H (e^{T} Psi_0)) is evaluated exactly.
#
# The contracted functions X_mu Psi_0 are linearly dependent.  With the metric
# S = V^+ V, V = [X_mu Psi_0], its eigenvalues below s_thresh dropped (from
# V V^+, whose nonzero spectrum is the same), the orthonormal excitations are
# Y_kappa = sum_mu X_mu Z_mu,kappa with Y_kappa Psi_0 = W_kappa, the
# eigenvectors of V V^+, and T = sum_kappa tau_kappa Y_kappa (t = Z tau).  Equations
# (Evangelista, Gauss 2011; Hanauer, Koehn 2011):
#
#     <Psi_0| Y_kappa^+ e^{-T} H e^{T} |Psi_0> = 0,
#     sum_J <Phi_I| e^{-T} H e^{T} |Phi_J> c_J = E c_I     (reference relaxation),
#
# relax = 'full': the c_I follow from the second equation in every iteration
#                 (Psi_0, the metric and Z change with them); exact at full rank;
#         'once': T solved with the CASCI Psi_0 fixed, the CAS problem of
#                 H_bar solved once at the end (e_tot relaxed, e_unrelaxed kept);
#         'none': Psi_0 = the CASCI root, E = <Psi_0| H_bar |Psi_0>.
#
# The excitation manifold is complete for each rank, hence invariant under
# any unitary transformation that maps each orbital space onto itself: in the
# non-relativistic limit (spin rotations) the components of a multiplet stay
# degenerate at every rank, unlike the Jeziorski-Monkhorst (Mk) ansatz.
#

import itertools
import numpy as np
import scipy.sparse
from pyscf import lib
from pyscf.lib import logger
from socutils.mrcc.mkmrcc_det import (_apply_string, _occ, determinants, _expm_apply, _DIIS,
                                      model_eig, cas_determinants)


class _Operators:
    '''The excitation operators X_mu and their sparse pattern over the
    determinant space (as mkmrcc_det._Excitations, for general strings).'''

    def __init__(self, dets, space, ncore, ncas, norb, rank, orb_labels, spectators=True):
        core = list(range(ncore))
        act = list(range(ncore, ncore + ncas))
        vir = list(range(ncore + ncas, norb))
        cre_set, ann_set = act + vir, core + act
        lab = None if orb_labels is None else np.asarray(orb_labels)
        rows, cols, sgns, qids = [], [], [], []
        self.strings = []
        nq = 0
        for k in range(1, rank + 1):
            for Q in itertools.combinations(ann_set, k):
                for P in itertools.combinations(cre_set, k):
                    if all(p in act for p in P) and all(q in act for q in Q):
                        continue
                    if not spectators and set(P) & set(Q):
                        continue
                    if lab is not None and lab[list(P)].sum() != lab[list(Q)].sum():
                        continue
                    qm = sum(1 << q for q in Q)
                    pm = sum(1 << p for p in P)
                    sel = np.nonzero(((dets & qm) == qm) & ((dets & ~np.int64(qm) & pm) == 0))[0]
                    if len(sel) == 0:
                        continue
                    new, s = _apply_string(dets[sel], list(Q), list(P)[::-1])
                    inside = space.member(new)
                    if not inside.any():
                        continue
                    sel, new, s = sel[inside], new[inside], s[inside]
                    rows.append(space.index(new))
                    cols.append(sel)
                    sgns.append(s)
                    qids.append(np.full(len(sel), nq, dtype=np.int64))
                    self.strings.append((Q, P))
                    nq += 1
        self.nq = nq
        self.ndet = len(dets)
        self.rows = np.concatenate(rows)
        self.cols = np.concatenate(cols)
        self.sgn = np.concatenate(sgns).astype(np.float64)
        self.qid = np.concatenate(qids)

    def operator(self, t):
        return scipy.sparse.csr_matrix((self.sgn * t[self.qid], (self.rows, self.cols)),
                                       shape=(self.ndet, self.ndet))

    def apply_all(self, vec):
        '''V[:, mu] = X_mu vec, a sparse (ndet, nq) matrix.'''
        return scipy.sparse.csr_matrix((self.sgn * vec[self.cols], (self.rows, self.qid)),
                                       shape=(self.ndet, self.nq))


class ICMRCC(lib.StreamObject):
    '''ic-MRCC of excitation rank `rank` in the determinant space of `norb`
    correlated spin-orbitals with `nelec` electrons; Psi_0 a CAS state of the
    orbitals ncore .. ncore + ncas - 1 with nelecas electrons (orbitals below
    occupied).

    Args:
        h1e, eri : one-electron Hamiltonian (frozen core folded in) and
            chemists' (pq|rs) of the correlated orbitals
        orb_labels, target_label : additive symmetry labels of the orbitals
            and the label sum of the state (determinant space, CAS and
            excitations restricted to it)
        relax : 'full', 'once' or 'none' (see the module header)
        spectators : keep the operators with an index both created and
            annihilated (a+_a a+_t a_t a_i, ...)
        op_symmetry : restrict the operators and the determinant space to
            the symmetry of the state (False: all of them, e.g. spin flips)
        dets : an explicit determinant space (bitmasks; e.g. the symmetry
            sectors of several states), closed under the symmetries of H;
            hmat, if given, is over these; operators that leave it are
            dropped

    Attributes after kernel(): e_tot (relaxed unless relax = 'none'),
    e_unrelaxed (relax = 'once'), e_cas, c, t, converged
    '''

    conv_tol = 1e-10
    conv_tol_residual = 1e-8
    max_cycle = 200
    diis_space = 8
    root = 0
    s_thresh = 1e-8             # metric eigenvalues kept

    def __init__(self, h1e, eri, norb, nelec, ncore, ncas, nelecas, rank=2, ecore=0.0,
                 orb_labels=None, target_label=None, relax='full', hmat=None,
                 spectators=True, op_symmetry=True, dets=None, verbose=logger.NOTE, stdout=None):
        import sys
        assert relax in ('full', 'once', 'none')
        self.verbose = verbose
        self.stdout = stdout if stdout is not None else sys.stdout
        self.norb, self.nelec, self.rank, self.ecore, self.relax = norb, nelec, rank, ecore, relax
        self.cas_dets = np.asarray(sorted(cas_determinants(norb, nelec, ncore, ncas, nelecas,
                                                           orb_labels, target_label)), dtype=np.int64)
        if dets is not None:
            dets = np.asarray(dets, dtype=np.int64)
            if hmat is None:
                from socutils.mrcc.dethamil import sparse_hamiltonian
                hmat = sparse_hamiltonian(h1e, eri, dets)
            orb_labels_space = None
        else:
            dets = determinants(norb, nelec)
            orb_labels_space = orb_labels if op_symmetry else None
        if hmat is None:
            from socutils.fci import zfci
            hmat = zfci.make_hmat(np.asarray(h1e, dtype=complex), np.asarray(eri, dtype=complex),
                                  norb, nelec)
        hmat = scipy.sparse.csr_matrix(hmat)
        if orb_labels_space is not None:
            lab = np.asarray(orb_labels)
            target = sum(lab[p] for p in _occ(int(self.cas_dets[0]), norb))
            sel = np.array([i for i, m in enumerate(dets)
                            if sum(lab[p] for p in _occ(int(m), norb)) == target], dtype=np.int64)
            dets = dets[sel]
            hmat = hmat[sel][:, sel]
        self.dets = dets
        self._order = np.argsort(dets)
        self._sorted = dets[self._order]
        self.hmat = hmat.tocsr()
        if orb_labels_space is None:
            # an explicit space (or none): the CAS determinants inside it
            self.cas_dets = self.cas_dets[self.member(self.cas_dets)]
        self.cas_idx = self.index(self.cas_dets)
        self.ops = _Operators(dets, self, ncore, ncas, norb, rank,
                              orb_labels if op_symmetry else None, spectators)
        self.e_tot = None
        self.converged = False

    def member(self, masks):
        masks = np.asarray(masks, dtype=np.int64)
        pos = np.minimum(np.searchsorted(self._sorted, masks), len(self._sorted) - 1)
        return self._sorted[pos] == masks

    def index(self, masks):
        masks = np.atleast_1d(np.asarray(masks, dtype=np.int64))
        pos = np.searchsorted(self._sorted, masks)
        if np.any(pos >= len(self._sorted)) or np.any(self._sorted[np.minimum(pos, len(self._sorted) - 1)] != masks):
            raise KeyError('determinant not in the determinant space')
        return self._order[pos]

    # ---- pieces

    def _psi0(self, c):
        v = np.zeros(len(self.dets), dtype=complex)
        v[self.cas_idx] = c
        return v

    def _hbar(self, top, vec):
        return _expm_apply(-top, self.hmat @ _expm_apply(top, vec))

    def heff(self, top):
        '''<Phi_I| e^{-T} H e^{T} |Phi_J> over the CAS determinants.'''
        M = len(self.cas_idx)
        h = np.zeros((M, M), dtype=complex)
        for J in range(M):
            h[:, J] = self._hbar(top, self._psi0(np.eye(M)[J]))[self.cas_idx]
        return h

    def _basis(self, psi0):
        '''V = [X_mu Psi_0]; the orthonormal contracted functions W (columns of
        V V^+ with eigenvalue s > s_thresh; the nonzero spectrum of the metric
        S = V^+ V) and Z = V^+ W s^-1, so that Y_kappa Psi_0 = (V Z)_kappa = W_kappa.'''
        V = self.ops.apply_all(psi0)
        G = (V @ V.conj().T).toarray()
        s, W = np.linalg.eigh(G)
        keep = s > self.s_thresh
        W, s = W[:, keep], s[keep]
        Z = (V.conj().T @ W) / s
        return V, W, Z

    def _project(self, V, W, Z, t):
        '''t restricted to the span of the Y_kappa: Z W^+ V t.'''
        return Z @ (W.conj().T @ (V @ t))

    def kernel(self, t0=None, ci0=None):
        log = logger.new_logger(self, self.verbose)
        hcas = self.hmat[self.cas_idx][:, self.cas_idx].toarray()
        e_cas, c = model_eig(hcas, None if ci0 is None else np.asarray(ci0, dtype=complex), self.root)
        self.e_cas = e_cas.real
        log.info('ic-MRCC rank %d (relax %s): %d determinants, %d CAS determinants, %d operators',
                 self.rank, self.relax, len(self.dets), len(self.cas_idx), self.ops.nq)
        log.info('CASCI root %d: E = %.12f', self.root, e_cas.real + self.ecore)
        t = np.zeros(self.ops.nq, dtype=complex) if t0 is None else np.asarray(t0, dtype=complex).copy()
        adiis = _DIIS(self.diis_space)
        e_old = None
        self.converged = False
        for it in range(self.max_cycle):
            psi0 = self._psi0(c)
            V, W, Z = self._basis(psi0)
            t = self._project(V, W, Z, t)                  # T within the span of the Y_kappa
            top = self.ops.operator(t)
            if self.relax == 'full':
                e, c = model_eig(self.heff(top), c)
                psi0 = self._psi0(c)
                V, W, Z = self._basis(psi0)
                t = self._project(V, W, Z, t)
                top = self.ops.operator(t)
            hb = self._hbar(top, psi0)
            if self.relax != 'full':
                e = np.vdot(psi0, hb)
            r = W.conj().T @ hb
            # diagonal of the Jacobian: <Y_kappa Psi_0| H - E |Y_kappa Psi_0>
            d = np.einsum('ik,ik->k', W.conj(), self.hmat @ W - e * W).real
            step = -r / d
            smax = np.abs(step).max() if step.size else 0.0
            de = 0.0 if e_old is None else (e - e_old).real
            log.info('cycle %3d  E = %.12f  dE = % .3e  max|dtau| = %.3e  n(Y) = %d  Im E = %.1e',
                     it + 1, e.real + self.ecore, de, smax, Z.shape[1], e.imag)
            if e_old is not None and abs(de) < self.conv_tol and smax < self.conv_tol_residual:
                self.converged = True
                e_old = e
                break
            e_old = e
            dt = Z @ step
            t = adiis.update(t + dt, dt)
        self.t, self.c = t, c
        e_fin = e_old
        if self.relax == 'once':
            self.e_unrelaxed = e_old.real + self.ecore
            e_fin, self.c = model_eig(self.heff(self.ops.operator(t)), c)
        self.e_tot = e_fin.real + self.ecore
        self.e_corr = e_fin.real - self.e_cas
        log.note('ic-MRCC rank %d (relax %s)  E = %.12f  E_corr = %.12f  converged %s',
                 self.rank, self.relax, self.e_tot, self.e_corr, self.converged)
        return self.e_tot, self.c, self.t
