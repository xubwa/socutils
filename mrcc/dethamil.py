#
# The Hamiltonian matrix over a given list of determinants (bitmasks over the
# spinors), sparse, by the Slater-Condon rules: for spaces that are a small
# part of the full CI space (symmetry sectors, excitation-limited spaces),
# where socutils.fci.zfci.make_hmat (all determinants, dense) cannot be used.
#
# Same matrix as zfci.make_hmat restricted to the list (the sign convention of
# mkmrcc_det: a determinant is the product of its creators in increasing
# order; the two conventions give the same matrix for a fixed electron number).
#

import itertools
import numpy as np
import scipy.sparse
from socutils.mrcc.mkmrcc_det import _apply_string


def sparse_hamiltonian(h1e, eri, dets):
    '''H[i, j] = <dets[i]| H |dets[j]> for the determinants `dets` (int64
    bitmasks), h1e and chemists' (pq|rs) over the spinors.  Elements that
    leave the list are dropped (H is exact on the list only if the list is
    closed under the symmetries that H conserves).'''
    dets = np.asarray(dets, dtype=np.int64)
    n = h1e.shape[0]
    h1 = np.asarray(h1e, dtype=complex)
    eri = np.asarray(eri, dtype=complex)
    g = eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)          # <pq||rs>
    order = np.argsort(dets)
    srt = dets[order]

    def index(new):
        pos = np.searchsorted(srt, new)
        pos = np.minimum(pos, len(srt) - 1)
        ok = srt[pos] == new
        return order[pos], ok

    occ = ((dets[:, None] >> np.arange(n)) & 1).astype(float)          # (ndet, n)
    rows, cols, vals = [], [], []
    # diagonal
    a = np.einsum('ijij->ij', g)
    diag = occ @ np.diag(h1) + 0.5 * np.einsum('di,ij,dj->d', occ, a, occ)
    rows.append(np.arange(len(dets))); cols.append(np.arange(len(dets))); vals.append(diag)
    # singles p -> r
    for p in range(n):
        for r in range(n):
            if p == r:
                continue
            sel = np.nonzero(((dets >> p) & 1).astype(bool) & ~((dets >> r) & 1).astype(bool))[0]
            if len(sel) == 0:
                continue
            new, s = _apply_string(dets[sel], [p], [r])
            idx, ok = index(new)
            if not ok.any():
                continue
            sel, idx, s = sel[ok], idx[ok], s[ok]
            v = h1[r, p] + occ[sel] @ np.einsum('kk->k', g[r, :, p, :]) - g[r, p, p, p]
            rows.append(idx); cols.append(sel); vals.append(s * v)
    # doubles (p<q) -> (r<s), disjoint
    for p, q in itertools.combinations(range(n), 2):
        has = ((dets >> p) & 1).astype(bool) & ((dets >> q) & 1).astype(bool)
        if not has.any():
            continue
        for r, s_ in itertools.combinations(range(n), 2):
            if r in (p, q) or s_ in (p, q):
                continue
            val = g[r, s_, p, q]
            if val == 0:
                continue
            sel = np.nonzero(has & ~((dets >> r) & 1).astype(bool) & ~((dets >> s_) & 1).astype(bool))[0]
            if len(sel) == 0:
                continue
            new, s = _apply_string(dets[sel], [p, q], [s_, r])
            idx, ok = index(new)
            if not ok.any():
                continue
            rows.append(idx[ok]); cols.append(sel[ok]); vals.append(s[ok] * val)
    return scipy.sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                                   shape=(len(dets), len(dets)))
