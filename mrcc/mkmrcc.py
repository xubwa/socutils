#
# State-specific Mukherjee MRCC (Mk-MRCC) with amplitude tensors, for any
# excitation rank n that has a single-reference residual backend:
# n = 2 (Mk-MRCCSD, socutils.cc.zccsd) and n = 3 (Mk-MRCCSDT, socutils.cc.zccsdt).
#
# The equations are those of mkmrcc_det (see there):
#
#     R^mu_q = c_mu <q| e^{-T_mu} H e^{T_mu} |mu>
#              + sum_{nu != mu} Heff_{mu nu} c_nu <q| e^{-T_mu} e^{T_nu} |mu>  = 0,
#     Heff_{mu nu} = <mu| H e^{T_nu} |nu>.
#
# Only the first term depends on the rank-specific CC algebra; it is the
# single-reference residual of reference mu, taken from the backend.  The rest
# is written once for every rank, in terms of excitation-operator tensors:
#
#   * a rank-k excitation operator out of a reference is the tensor X[i1..ik,
#     a1..ak] (antisymmetric in the i's and in the a's), the operator
#     (1/k!)^2 sum X[I, A] a+_a1 .. a+_ak a_ik .. a_i1  (pyscf's convention;
#     orbital indices are local to the reference: its occupied ones, then its
#     virtual ones, each in increasing order of the correlated spinors);
#   * the product of two excitation operators of the same reference is the
#     shuffle-antisymmetrized outer product of their tensors (wedge);
#   * the rank-k components C_k of exp(D) for D = D_1 + D_2 + ... follow from
#     k C_k = sum_j j D_j C_{k-j}, C_0 = 1 (the D_j commute);
#   * coupling term: T_nu acting on |mu> keeps only its amplitudes whose holes
#     are occupied and whose particles are empty in mu (the common amplitudes);
#     these are excitations out of mu and commute with T_mu, so
#     e^{-T_mu} e^{T_nu} |mu> = e^{D} |mu>, D = T_nu(common) - T_mu;
#   * Heff_{mu nu} = <mu| e^{T_nu} Hbar_nu |nu> = <mu| e^{T_nu} sum_r Rhat_r |nu>,
#     with Rhat_r the operator of the backend residual <p|Hbar_nu|nu> of rank r
#     (r = 0: the energy), when mu is at most an n-fold excitation of nu.
#     Heff is not truncated: for references further apart it is evaluated
#     directly, Heff_{mu nu} = sum_p <mu|H|p> <p|e^{T_nu}|nu> over mu and its
#     single and double excitations p (Slater-Condon), with the coefficients
#     of e^{T_nu}|nu> summed element by element over the set partitions of
#     the excitation (heff_direct).
#
# Internal amplitudes (target in the model space) and, with orbital labels,
# amplitudes that change the symmetry are held at zero.  The tensors are full
# (no packing): a reference implementation, validated against mkmrcc_det.
#

import functools
import itertools
import types
import numpy as np
from pyscf import lib
from pyscf.lib import logger
from socutils.mrcc.mkmrcc_det import _apply_string, _occ, _popcount, _DIIS, model_eig


# ---------------------------------------------------------------------------
# excitation-operator tensors

def _parity(perm):
    p = 0
    for a in range(len(perm)):
        for b in range(a + 1, len(perm)):
            p += perm[a] > perm[b]
    return 1 - 2 * (p & 1)


def _shuffles(k, j):
    '''(sign, axes) of the (j, k - j) shuffles: out[i] += sign * X[i_S, i_notS]
    is out += sign * X.transpose(axes).'''
    out = []
    for S in itertools.combinations(range(k), j):
        perm = list(S) + [d for d in range(k) if d not in S]
        out.append((_parity(perm), np.argsort(perm)))
    return out


def wedge(A, j, B, l):
    '''The tensor of the product of the rank-j and rank-l excitation operators
    with tensors A and B (rank 0: a scalar).'''
    if j == 0:
        return A * B
    if l == 0:
        return B * A
    k = j + l
    X = np.multiply.outer(A, B)
    # axes occ(A) vir(A) occ(B) vir(B) -> occ(A) occ(B) vir(A) vir(B)
    X = X.transpose(list(range(j)) + list(range(2 * j, 2 * j + l))
                    + list(range(j, 2 * j)) + list(range(2 * j + l, 2 * k)))
    out = 0
    sh = _shuffles(k, j)
    for so, qo in sh:
        for sv, qv in sh:
            out = out + (so * sv) * X.transpose(list(qo) + [k + q for q in qv])
    return out


def exp_components(D, kmax):
    '''[C_0, .., C_kmax] of exp(D_1 + D_2 + ...), D = [None, D_1, D_2, ...].'''
    C = [1.0]
    for k in range(1, kmax + 1):
        acc = 0
        for j in range(1, min(k, len(D) - 1) + 1):
            acc = acc + j * wedge(D[j], j, C[k - j], k - j)
        C.append(acc / k)
    return C


# ---------------------------------------------------------------------------
# single-reference residual backends: R_0 = <mu|Hbar|mu>, R_k = <mu_k|Hbar|mu>
# for k = 1..n, as full tensors.  The socutils update functions return
# t + R / D for the denominators D of eris.mo_energy; with mo_energy 0 for the
# occupied and 1 for the virtual spinors, D_k = -k exactly, whatever the Fock
# matrix of the reference (non-canonical, open shell).

def _make_eris(g, fock, nocc):
    '''The integral blocks the socutils CC update functions read, from the
    full antisymmetrized <pq||rs> and the Fock matrix of one reference.'''
    from socutils.cc import zccsd
    eris = zccsd._PhysicistsERIs()
    o, v = slice(0, nocc), slice(nocc, g.shape[0])
    eris.nocc = nocc
    eris.fock = fock
    eris.mo_energy = np.r_[np.zeros(nocc), np.ones(g.shape[0] - nocc)]
    eris.oooo = g[o, o, o, o]
    eris.ooov = g[o, o, o, v]
    eris.oovv = g[o, o, v, v]
    eris.ovov = g[o, v, o, v]
    eris.ovvo = g[o, v, v, o]
    eris.ovvv = g[o, v, v, v]
    eris.vvvv = g[v, v, v, v]
    eris._ccsdt_g = g
    return eris


_CC = types.SimpleNamespace(level_shift=0.0)


def _residuals(eris, t, rank):
    nocc = eris.nocc
    fov = eris.fock[:nocc, nocc:]
    oovv = eris.oovv
    r0 = (np.einsum('ia,ia', fov, t[1]) + 0.25 * np.einsum('ijab,ijab', oovv, t[2])
          + 0.5 * np.einsum('ia,jb,ijab', t[1], t[1], oovv))
    if rank == 2:
        from socutils.cc import zccsd
        new = (None,) + zccsd.update_amps(_CC, t[1], t[2], eris)
    elif rank == 3:
        from socutils.cc import zccsdt
        t1n, t2n, t3n = zccsdt.update_amps(_CC, t[1], t[2], t[3], eris)
        nvir = t[1].shape[1]
        new = (None, t1n, t2n, zccsdt.unpack_t3(t3n, nocc, nvir) if t3n.ndim == 1 else t3n)
    else:
        raise NotImplementedError('no single-reference residual of rank %d' % rank)
    return [r0] + [-k * (new[k] - t[k]) for k in range(1, rank + 1)]


# ---------------------------------------------------------------------------
# one reference

class _Reference:

    def __init__(self, det, norb, h1, g, rank, model, orb_labels):
        self.det = int(det)
        self.occ = _occ(self.det, norb)
        self.vir = [p for p in range(norb) if p not in self.occ]
        nocc, nvir = len(self.occ), len(self.vir)
        self.nocc, self.nvir = nocc, nvir
        perm = np.array(self.occ + self.vir)
        gl = g[np.ix_(perm, perm, perm, perm)]
        hl = h1[np.ix_(perm, perm)]
        o = slice(0, nocc)
        fock = hl + np.einsum('piqi->pq', gl[:, o, :, o])
        self.e_ref = np.einsum('ii', hl[o, o]) + 0.5 * np.einsum('ijij', gl[o, o, o, o])
        self.eris = _make_eris(gl, fock, nocc)
        eo = fock.diagonal()[:nocc].real
        ev = fock.diagonal()[nocc:].real
        # orbital-energy denominators and the masks of the free amplitudes
        occbit = np.array([1 << p for p in self.occ], dtype=np.int64)
        virbit = np.array([1 << p for p in self.vir], dtype=np.int64)
        lab = None if orb_labels is None else np.asarray(orb_labels)
        model = np.asarray(model, dtype=np.int64)
        self.den = [None]
        self.mask = [None]
        for k in range(1, rank + 1):
            shape = (nocc,) * k + (nvir,) * k
            d = np.zeros(shape)
            tgt = np.full(shape, self.det, dtype=np.int64)
            dlab = np.zeros(shape)
            ok = np.ones(shape, dtype=bool)
            for a in range(k):
                ax = [1] * (2 * k)
                ax[a] = nocc
                d = d + eo.reshape(ax)
                tgt = tgt - occbit.reshape(ax)
                if lab is not None:
                    dlab = dlab - lab[self.occ].reshape(ax)
                ax = [1] * (2 * k)
                ax[k + a] = nvir
                d = d - ev.reshape(ax)
                tgt = tgt + virbit.reshape(ax)
                if lab is not None:
                    dlab = dlab + lab[self.vir].reshape(ax)
                for b in range(a):
                    for off, n in ((0, nocc), (k, nvir)):
                        ax = [1] * (2 * k)
                        ax[off + a] = n
                        ax2 = [1] * (2 * k)
                        ax2[off + b] = n
                        ok = ok & (np.arange(n).reshape(ax) != np.arange(n).reshape(ax2))
            ok = ok & ~np.isin(tgt, model) & (dlab == 0)
            self.den.append(d)
            self.mask.append(ok)

    def zeros(self, rank):
        return [None] + [np.zeros(m.shape, dtype=complex) for m in self.mask[1:rank + 1]]


def _map(src, dst_occ, dst_vir):
    '''Positions of the spinors src (global labels) in the occupied list
    dst_occ and the virtual list dst_vir of another reference (or the pad
    position len(...) when absent).'''
    po = {p: i for i, p in enumerate(dst_occ)}
    pv = {p: i for i, p in enumerate(dst_vir)}
    return (np.array([po.get(p, len(dst_occ)) for p in src[0]]),
            np.array([pv.get(p, len(dst_vir)) for p in src[1]]))


# ---------------------------------------------------------------------------
# coefficients of e^T |nu> one determinant at a time (Heff of distant references)

def _sign_strings(dets, holes, parts):
    '''a+_{A_1} .. a+_{A_r} a_{I_r} .. a_{I_1} |det> = s |new>, row by row
    (holes, parts: (N, r) arrays of spinor labels).  Returns (new, s).'''
    d = np.array(dets, dtype=np.int64)
    s = np.ones(len(d), dtype=np.int64)
    one = np.int64(1)
    for col in range(holes.shape[1]):
        h = holes[:, col]
        s *= 1 - 2 * (_popcount(d & ((one << h) - 1)) & 1)
        d &= ~(one << h)
    for col in range(parts.shape[1] - 1, -1, -1):
        p = parts[:, col]
        s *= 1 - 2 * (_popcount(d & ((one << p) - 1)) & 1)
        d |= one << p
    return d, s


def _bits(x, r, norb):
    '''The r set bits of each mask in x, increasing: an (N, r) array.'''
    out = np.zeros((len(x), r), dtype=np.int64)
    cnt = np.zeros(len(x), dtype=np.int64)
    for p in range(norb):
        has = ((x >> p) & 1).astype(bool)
        out[has, cnt[has]] = p
        cnt[has] += 1
    return out


@functools.lru_cache(maxsize=None)
def _exp_patterns(r, n):
    '''The terms of the rank-r coefficient of exp(T_1 + .. + T_n): a set
    partition of the r hole positions into blocks of size <= n, a matching
    partition of the particle positions, each block one amplitude.  Returns
    [(sign, ((hole positions, particle positions), ...)), ...].'''
    def partitions(items):
        if not items:
            yield []
            return
        first, rest = items[0], items[1:]
        for size in range(min(n, len(items))):
            for comb in itertools.combinations(rest, size):
                left = [x for x in rest if x not in comb]
                for p in partitions(left):
                    yield [(first,) + comb] + p

    def assign(sizes, avail):
        if not sizes:
            yield []
            return
        for comb in itertools.combinations(avail, sizes[0]):
            left = [x for x in avail if x not in comb]
            for p in assign(sizes[1:], left):
                yield [comb] + p

    out = []
    for hb in partitions(list(range(r))):
        for pb in assign([len(b) for b in hb], list(range(r))):
            sign = _parity([x for b in hb for x in b]) * _parity([x for b in pb for x in b])
            out.append((sign, tuple(zip(hb, pb))))
    return out


def _exp_elements(t, iloc, aloc, n):
    '''The coefficients C_r[I, A] of e^T for the rows of iloc / aloc
    ((N, r) local hole / particle indices, each row increasing).'''
    r = iloc.shape[1]
    if r == 0:
        return np.ones(len(iloc), dtype=complex)
    acc = np.zeros(len(iloc), dtype=complex)
    for sign, blocks in _exp_patterns(r, n):
        term = sign
        for hb, pb in blocks:
            term = term * t[len(hb)][tuple(iloc[:, h] for h in hb) + tuple(aloc[:, p] for p in pb)]
        acc += term
    return acc


# ---------------------------------------------------------------------------
# the solver

class MkMRCC(lib.StreamObject):
    '''Mk-MRCC with amplitude tensors, excitation rank 2 (SD) or 3 (SDT);
    any complete model space (Heff between references further apart than
    the rank from heff_direct).
    Same arguments and attributes as mkmrcc_det.MkMRCC; t is a list (one per
    reference) of [None, t1, t2, ...] in the local orbital order of the
    reference (its occupied, then its virtual correlated spinors).'''

    conv_tol = 1e-10
    conv_tol_residual = 1e-8
    max_cycle = 200
    diis_space = 8
    root = 0
    ctol = 1e-6

    def __init__(self, h1e, eri, norb, nelec, model_dets, rank=2, ecore=0.0,
                 orb_labels=None, verbose=logger.NOTE, stdout=None):
        import sys
        self.verbose = verbose
        self.stdout = stdout if stdout is not None else sys.stdout
        self.norb = norb
        self.nelec = nelec
        self.rank = rank
        self.ecore = ecore
        self.model_dets = np.asarray(sorted(int(m) for m in model_dets), dtype=np.int64)
        h1 = np.asarray(h1e, dtype=complex)
        eri = np.asarray(eri, dtype=complex)
        g = eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)      # <pq||rs>
        self._h1 = h1
        self._g = g
        self.refs = [_Reference(m, norb, h1, g, rank, self.model_dets, orb_labels)
                     for m in self.model_dets]
        M = len(self.refs)
        # the excitation of mu out of nu: rank, local holes / particles in nu, sign
        self._exc = {}
        for mu, rm in enumerate(self.refs):
            for nu, rn in enumerate(self.refs):
                if mu == nu:
                    continue
                holes = [p for p in rn.occ if p not in rm.occ]
                parts = [p for p in rm.occ if p not in rn.occ]
                k = len(holes)
                new, s = _apply_string(np.array([rn.det], dtype=np.int64), holes, parts[::-1])
                assert int(new[0]) == rm.det
                idx = tuple(rn.occ.index(p) for p in holes) + tuple(rn.vir.index(p) for p in parts)
                self._exc[mu, nu] = (k, idx, int(s[0]))
        # where the spinors of mu sit in nu (for the common amplitudes)
        self._maps = {(mu, nu): _map((self.refs[mu].occ, self.refs[mu].vir),
                                     self.refs[nu].occ, self.refs[nu].vir)
                      for mu in range(M) for nu in range(M) if mu != nu}
        self.e_tot = None
        self.converged = False

    # ---- the pieces of the equations

    def _common(self, mu, nu, t_nu):
        '''T_nu restricted to the excitations out of mu, as tensors of mu.'''
        mo, mv = self._maps[mu, nu]
        out = [None]
        for k in range(1, self.rank + 1):
            tp = np.pad(t_nu[k], [(0, 1)] * (2 * k))
            out.append(tp[np.ix_(*([mo] * k + [mv] * k))])
        return out

    def heff(self, t, res):
        '''Heff[mu, nu] = <mu| e^{T_nu} Hbar_nu |nu>, res[nu] = [R_0, R_1, ..].'''
        M = len(self.refs)
        h = np.zeros((M, M), dtype=complex)
        for nu in range(M):
            h[nu, nu] = self.refs[nu].e_ref + res[nu][0]
            C = None
            for mu in range(M):
                if mu == nu:
                    continue
                k, idx, s = self._exc[mu, nu]
                if k > self.rank:
                    h[mu, nu] = self.heff_direct(mu, nu, t[nu])
                    continue
                if C is None:
                    C = exp_components(t[nu], self.rank)
                w = 0
                for r in range(0, k + 1):
                    rr = h[nu, nu] if r == 0 else res[nu][r]
                    w = w + wedge(C[k - r], k - r, rr, r)
                h[mu, nu] = s * w[idx]
        return h

    def heff_direct(self, mu, nu, t_nu):
        '''Heff[mu, nu] = sum_p <mu|H|p> <p|e^{T_nu}|nu>, p = mu and its single
        and double excitations (any distance between mu and nu).'''
        rm, rn = self.refs[mu], self.refs[nu]
        occ, vir = np.array(rm.occ), np.array(rm.vir)
        f = self._h1 + sum(self._g[:, m, :, m] for m in rm.occ)
        groups = [(np.zeros((1, 0), dtype=np.int64), np.zeros((1, 0), dtype=np.int64),
                   np.array([rm.e_ref]))]
        J, B = np.meshgrid(occ, vir, indexing='ij')
        groups.append((J.reshape(-1, 1), B.reshape(-1, 1), f[J, B].ravel()))
        oi, oj = np.triu_indices(len(occ), 1)
        vi, vj = np.triu_indices(len(vir), 1)
        J = np.repeat(np.stack([occ[oi], occ[oj]], 1), len(vi), axis=0)
        B = np.tile(np.stack([vir[vi], vir[vj]], 1), (len(oi), 1))
        groups.append((J, B, self._g[J[:, 0], J[:, 1], B[:, 0], B[:, 1]]))
        loc_o = np.full(self.norb, -1, dtype=np.int64)
        loc_o[rn.occ] = np.arange(rn.nocc)
        loc_v = np.full(self.norb, -1, dtype=np.int64)
        loc_v[rn.vir] = np.arange(rn.nvir)
        nu_det = np.int64(rn.det)
        out = 0
        for holes, parts, val in groups:
            # <mu|H|p> for |p> = s X |mu>  (X = a+_b a+_c a_k a_j)
            p, s_mu = _sign_strings(np.full(len(val), rm.det, dtype=np.int64), holes, parts)
            hmp = s_mu * val
            # <p|e^{T_nu}|nu>, p as an excitation of nu
            hx = nu_det & ~p
            px = p & ~nu_det
            rk = _popcount(hx)
            for r in np.unique(rk):
                sel = np.nonzero(rk == r)[0]
                I = _bits(hx[sel], r, self.norb)
                A = _bits(px[sel], r, self.norb)
                new, s_nu = _sign_strings(np.full(len(sel), nu_det), I, A)
                assert np.all(new == p[sel])
                c = s_nu * _exp_elements(t_nu, loc_o[I], loc_v[A], self.rank)
                out = out + np.dot(hmp[sel], c)
        return out

    def residuals(self, t, c, heff, res):
        '''R^mu_k for all references and ranks, masked to the free amplitudes.'''
        M = len(self.refs)
        out = []
        for mu in range(M):
            r = [None] + [c[mu] * res[mu][k] for k in range(1, self.rank + 1)]
            for nu in range(M):
                if nu == mu:
                    continue
                D = self._common(mu, nu, t[nu])
                D = [None] + [D[k] - t[mu][k] for k in range(1, self.rank + 1)]
                C = exp_components(D, self.rank)
                for k in range(1, self.rank + 1):
                    r[k] = r[k] + heff[mu, nu] * c[nu] * C[k]
            for k in range(1, self.rank + 1):
                r[k] = np.where(self.refs[mu].mask[k], r[k], 0)
            out.append(r)
        return out

    def _pack(self, t):
        return np.concatenate([t[mu][k][self.refs[mu].mask[k]]
                               for mu in range(len(self.refs)) for k in range(1, self.rank + 1)])

    def _unpack(self, vec):
        t, off = [], 0
        for ref in self.refs:
            tm = ref.zeros(self.rank)
            for k in range(1, self.rank + 1):
                n = int(ref.mask[k].sum())
                tm[k][ref.mask[k]] = vec[off:off + n]
                off += n
            t.append(tm)
        return t

    def kernel(self, t0=None, ci0=None):
        '''ci0: a model-space vector; the model-space CI root of largest overlap
        with it is followed (default: the root `root` in energy order).'''
        log = logger.new_logger(self, self.verbose)
        M = len(self.refs)
        nfree = [[int(ref.mask[k].sum()) for k in range(1, self.rank + 1)] for ref in self.refs]
        log.info('Mk-MRCC (tensors) rank %d: %d correlated spinors, %d electrons, %d references, '
                 'free amplitudes per reference and rank %s', self.rank, self.norb, self.nelec, M, nfree)
        t = [ref.zeros(self.rank) for ref in self.refs] if t0 is None else \
            [[None] + [np.asarray(x, dtype=complex).copy() for x in tm[1:]] for tm in t0]
        res = [_residuals(self.refs[mu].eris, [None] + [x * 0 for x in t[mu][1:]], self.rank)
               for mu in range(M)]
        hmod = self.heff([ref.zeros(self.rank) for ref in self.refs], res)
        e0, c = model_eig(hmod, None if ci0 is None else np.asarray(ci0, dtype=complex), self.root)
        self.e_cas = e0.real
        log.info('model-space CI root %d: E = %.12f', self.root, e0.real + self.ecore)
        adiis = _DIIS(self.diis_space)
        e_old = None
        self.converged = False
        for it in range(self.max_cycle):
            res = [_residuals(self.refs[mu].eris, t[mu], self.rank) for mu in range(M)]
            heff = self.heff(t, res)
            e, c = model_eig(heff, c)
            r = self.residuals(t, c, heff, res)
            cmin = self.ctol * np.abs(c).max()
            step = []
            for mu in range(M):
                sm = [None]
                for k in range(1, self.rank + 1):
                    if abs(c[mu]) > cmin:
                        d = self.refs[mu].den[k] + (e - heff[mu, mu])
                        sm.append(np.where(self.refs[mu].mask[k], r[mu][k] / (c[mu] * d), 0))
                    else:
                        sm.append(np.zeros_like(r[mu][k]))
                step.append(sm)
            svec = self._pack(step)
            smax = np.abs(svec).max() if svec.size else 0.0
            de = 0.0 if e_old is None else (e - e_old).real
            log.info('cycle %3d  E = %.12f  dE = % .3e  max|dt| = %.3e  Im E = %.1e',
                     it + 1, e.real + self.ecore, de, smax, e.imag)
            if e_old is not None and abs(de) < self.conv_tol and smax < self.conv_tol_residual:
                self.converged = True
                e_old = e
                break
            e_old = e
            if svec.size:
                t = self._unpack(adiis.update(self._pack(t) + svec, svec))
        self.t = t
        self.c = c
        self.e_tot = e_old.real + self.ecore
        self.e_corr = e_old.real - self.e_cas
        log.note('Mk-MRCC (tensors) rank %d  E = %.12f  E_corr = %.12f  converged %s',
                 self.rank, self.e_tot, self.e_corr, self.converged)
        return self.e_tot, self.c, self.t
