#
# Ensemble-GNO multireference coupled cluster (prototype).
#
#   rho = sum_K w_K |Psi_K><Psi_K|, Psi_K CAS states of one ensemble closed under the symmetries
#   (the components of a multiplet with equal weights);
#   H = E0 + {f} + {v} in the generalized normal order (Kutzelnigg-Mukherjee) of rho;
#   T = sum t {X}, all one- and two-body excitation operators except the purely active ones;
#   amplitudes: the components of H_bar = e^{-T} H e^{T} on the excitation operators vanish
#   (many-body conditions; BCH series to commutator order m, from mrcc/ensgno/generate.py);
#   energies: the purely active part of H_bar (at most two-body), diagonalized in the CAS.
#
# Conventions: here f[p,q] is the coefficient of a+_p a_q and g[p,q,r,s] = <pq||rs>; wickd's tensors
# are x^{upper}_{lower} with the upper indices annihilated, so the compiled code is given f.T and
# g.transpose(2,3,0,1); amplitudes and residuals t[annihilated..., created...]
# (t[i,j,a,b]: 1/4 t a+_a a+_b a_j a_i); the k-body density
# gamma_k[p1..pk, q1..qk] = <a+_p1 .. a+_pk a_qk .. a_q1>, the cumulants lambda_k likewise (also wickd's);
# gamma = exp(lambda) in the Grassmann (antisymmetrized) product (mrcc.mkmrcc.exp_components).
#

import importlib
import itertools
import numpy as np
from socutils.mrcc.mkmrcc import exp_components
from socutils.mrcc.mkmrcc_det import _apply_string, _DIIS


class Blocks:
    '''A full tensor addressed by space letters: X['vc'] = X[V, C].'''

    def __init__(self, full, slices):
        self.full = full
        self.slices = slices
        self._cache = {}

    def __getitem__(self, key):
        x = self._cache.get(key)
        if x is None:
            x = self._cache[key] = np.ascontiguousarray(self.full[np.ix_(*[self.slices[c] for c in key])])
        return x


def active_rdms(vecs, weights, nact, nelec, kmax):
    '''Ensemble k-body densities (k = 1..kmax) over the active spinors from CAS vectors in the
    determinant basis of `active_dets(nact, nelec)`.'''
    dets = active_dets(nact, nelec)
    index = {int(d): i for i, d in enumerate(dets)}
    out = []
    for k in range(1, kmax + 1):
        g = np.zeros((nact,) * (2 * k), dtype=complex)
        if k <= nelec:
            for P in itertools.permutations(range(nact), k):
                for Q in itertools.permutations(range(nact), k):
                    # <a+_P1 .. a+_Pk a_Qk .. a_Q1>
                    ok = np.ones(len(dets), dtype=bool)
                    val = 0
                    for vec, w in zip(vecs, weights):
                        acc = 0
                        for j, d in enumerate(dets):
                            if vec[j] == 0:
                                continue
                            qm = sum(1 << q for q in Q)
                            if (int(d) & qm) != qm:
                                continue
                            rest = int(d) & ~qm
                            if any((rest >> p) & 1 for p in P):
                                continue
                            new, s = _apply_string(np.array([d], dtype=np.int64), list(Q), list(P)[::-1])
                            i = index.get(int(new[0]))
                            if i is not None:
                                acc += np.conj(vec[i]) * vec[j] * s[0]
                        val += w * acc
                    g[P + Q] = val
        out.append(g)
    return out


def active_dets(nact, nelec):
    return np.array(sorted(sum(1 << p for p in occ) for occ in itertools.combinations(range(nact), nelec)),
                    dtype=np.int64)


def cumulants(gammas):
    '''lambda_1 .. lambda_k from gamma_1 .. gamma_k (gamma = exp(lambda), Grassmann product).'''
    lam = [None]
    for k, g in enumerate(gammas, start=1):
        if k == 1:
            lam.append(g.copy())
            continue
        C = exp_components(lam + [np.zeros_like(g)], k)
        lam.append(g - C[k])
    return lam[1:]


class EnsembleGNO:
    '''Prototype solver.

    Args:
        h1, eri : correlated spinors (frozen core folded in), chemists' (pq|rs)
        ncore, nact : core and active spinors (the virtual ones follow)
        nelecas : active electrons
        vecs, weights : the ensemble CAS states (vectors over active_dets(nact, nelecas))
        order : BCH commutator order of the generated equations (module eqs_m{order})
    '''

    def __init__(self, h1, eri, ncore, nact, nelecas, vecs, weights, order=2):
        self.eqs = importlib.import_module('socutils.mrcc.ensgno.eqs_m%d' % order)
        n = h1.shape[0]
        self.n, self.ncore, self.nact, self.nelecas = n, ncore, nact, nelecas
        sl = {'c': np.arange(0, ncore), 'a': np.arange(ncore, ncore + nact), 'v': np.arange(ncore + nact, n)}
        self.sl = sl
        g = (eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)).astype(complex)   # <pq||rs>
        h1 = np.asarray(h1, dtype=complex)
        kmax = max(1, max(int(x[6:]) for x in self.eqs.TENSORS if x.startswith('lambda')))
        gam = active_rdms(vecs, weights, nact, nelecas, kmax)
        lam = cumulants(gam)
        self.rdm = {'gamma1': Blocks(gam[0], {'a': np.arange(nact)}),
                    'eta1': Blocks(np.eye(nact) - gam[0], {'a': np.arange(nact)})}
        for k in range(2, kmax + 1):
            self.rdm['lambda%d' % k] = Blocks(lam[k - 1], {'a': np.arange(nact)})
        # full one-body density
        G = np.zeros((n, n), dtype=complex)
        G[np.ix_(sl['c'], sl['c'])] = np.eye(ncore)
        G[np.ix_(sl['a'], sl['a'])] = gam[0]
        self.gamma_full = G
        f = h1 + np.einsum('pqrs,qs->pr', g, G)
        a = sl['a']
        self.E0 = (np.einsum('pr,pr', h1, G) + 0.5 * np.einsum('pqrs,pr,qs', g, G, G)
                   + 0.25 * np.einsum('pqrs,pqrs', g[np.ix_(a, a, a, a)], lam[1] if kmax >= 2 else 0)).real
        self.fock = f
        self.f = Blocks(f.T.copy(), sl)
        self.v = Blocks(g.transpose(2, 3, 0, 1).copy(), sl)
        self.fdiag = f.diagonal().real
        # amplitude blocks: key = lower spaces + upper spaces
        self.tkeys = ['ca', 'cv', 'av', 'ccaa', 'caaa', 'ccav', 'caav', 'aaav', 'ccvv', 'cavv', 'aavv']
        self.shapes = {k: tuple(len(sl[c]) for c in k) for k in self.tkeys}

    # ---- amplitudes

    def zeros(self):
        return {k: np.zeros(self.shapes[k], dtype=complex) for k in self.tkeys}

    def residual(self, t):
        r = self.eqs.residual(self.f, self.v, t, self.rdm)
        return {k: np.zeros(self.shapes[k], dtype=complex) + r.get('r' + k, 0) for k in self.tkeys}

    def denominators(self):
        '''Diagonal of the Jacobian of the residual block: the orbital-energy difference times the
        prefactor of the block in wickd's operator (1/k! for k equal spaces among the annihilated,
        and among the created, indices: 'cc|vv' -> 1/4, 'ca|vv' -> 1/2).'''
        from math import factorial
        d = {}
        for k in self.tkeys:
            nb = len(k) // 2
            e = 0
            for pos, c in enumerate(k):
                ax = [1] * len(k)
                ax[pos] = len(self.sl[c])
                ed = self.fdiag[self.sl[c]].reshape(ax)
                e = e + (ed if pos < nb else -ed)
            pref = 1.0
            for part in (k[:nb], k[nb:]):
                for c in set(part):
                    pref /= factorial(part.count(c))
            d[k] = pref * e
        return d

    def antisymmetrize(self, t):
        '''Antisymmetrize the blocks with two equal lower or upper spaces.'''
        out = {}
        for k, x in t.items():
            if len(k) == 4:
                if k[0] == k[1]:
                    x = 0.5 * (x - x.transpose(1, 0, 2, 3))
                if k[2] == k[3]:
                    x = 0.5 * (x - x.transpose(0, 1, 3, 2))
            out[k] = x
        return out

    def _pack(self, t):
        return np.concatenate([t[k].ravel() for k in self.tkeys])

    def _unpack(self, vec):
        t, off = {}, 0
        for k in self.tkeys:
            n = int(np.prod(self.shapes[k]))
            t[k] = vec[off:off + n].reshape(self.shapes[k])
            off += n
        return t

    def kernel(self, t=None, conv_tol=1e-9, max_cycle=200, verbose=True):
        t = self.zeros() if t is None else t
        d = self.denominators()
        adiis = _DIIS(8)
        self.converged = False
        for it in range(max_cycle):
            r = self.antisymmetrize(self.residual(t))
            step = {k: r[k] / d[k] for k in self.tkeys}
            for k in self.tkeys:
                step[k][~np.isfinite(step[k])] = 0
            s = self._pack(step)
            rmax = np.abs(self._pack(r)).max()
            if verbose:
                print('cycle %3d  max|r| %.3e' % (it + 1, rmax), flush=True)
            if rmax < conv_tol:
                self.converged = True
                break
            t = self._unpack(adiis.update(self._pack(t) + s, s))
        self.t = t
        return t

    # ---- effective Hamiltonian

    def heff(self, t):
        '''The purely active part of H_bar as an ordinary operator: (constant, h1, h2), with
        H_eff = const + sum h1[p,q] a+_p a_q + 1/4 sum h2[p,q,r,s] a+_p a+_q a_s a_r.'''
        r = self.eqs.heff(self.f, self.v, t, self.rdm)
        na = self.nact
        r0 = complex(np.sum(r.get('r', 0)))
        # wickd r^{p}_{q} a+_q a_p, 1/4 r^{pq}_{rs} a+_r a+_s a_q a_p  ->  coefficients of a+_p a_q, a+_p a+_q a_s a_r
        r1 = (np.zeros((na, na), dtype=complex) + r.get('raa', 0)).T
        r2 = (np.zeros((na,) * 4, dtype=complex) + r.get('raaaa', 0)).transpose(2, 3, 0, 1)
        # wickd's two-body component carries the 1/(2!2!) of its operator: antisymmetrized
        # average of the raw output, times 4
        r2 = r2 - r2.transpose(1, 0, 2, 3) - r2.transpose(0, 1, 3, 2) + r2.transpose(1, 0, 3, 2)
        g1 = self.rdm['gamma1'].full
        lam2 = self.rdm['lambda2'].full if 'lambda2' in self.rdm else np.zeros((na,) * 4)
        gg = np.einsum('pr,qs->pqrs', g1, g1) - np.einsum('ps,qr->pqrs', g1, g1)
        const = self.E0 + r0 - np.einsum('pq,pq', r1, g1) + 0.25 * np.einsum('pqrs,pqrs', r2, gg - lam2)
        h1 = r1 - np.einsum('pqrs,pr->qs', r2, g1)
        return const, h1, r2

    def cas_energies(self, t, labels=None):
        '''Eigenvalues (sorted) and right eigenvectors of H_eff in the CAS; with `labels` (one
        symmetry label per active determinant, conserved by H_eff) block by block, so that
        degenerate roots of different symmetry are not mixed.'''
        H, dets = self.cas_hamiltonian(t)
        if labels is None:
            w, v = np.linalg.eig(H)
        else:
            labels = np.asarray(labels)
            w = np.zeros(len(dets), dtype=complex)
            v = np.zeros((len(dets), len(dets)), dtype=complex)
            off = 0
            for lab in np.unique(labels):
                sel = np.nonzero(labels == lab)[0]
                wl, vl = np.linalg.eig(H[np.ix_(sel, sel)])
                w[off:off + len(sel)] = wl
                v[sel, off:off + len(sel)] = vl
                off += len(sel)
        order = np.argsort(w.real)
        return w[order], v[:, order], dets

    def cas_hamiltonian(self, t):
        const, h1, h2 = self.heff(t)
        dets = active_dets(self.nact, self.nelecas)
        idx = {int(d): i for i, d in enumerate(dets)}
        M = len(dets)
        H = np.eye(M, dtype=complex) * const
        for j, d in enumerate(dets):
            for p, q in itertools.product(range(self.nact), repeat=2):
                if not (int(d) >> q) & 1 or ((int(d) & ~(1 << q)) >> p) & 1:
                    continue
                new, s = _apply_string(np.array([d], dtype=np.int64), [q], [p])
                H[idx[int(new[0])], j] += h1[p, q] * s[0]
            for p, qq in itertools.permutations(range(self.nact), 2):
                for r_, s_ in itertools.permutations(range(self.nact), 2):
                    m = (1 << r_) | (1 << s_)
                    if (int(d) & m) != m:
                        continue
                    rest = int(d) & ~m
                    if (rest >> p) & 1 or (rest >> qq) & 1:
                        continue
                    new, s = _apply_string(np.array([d], dtype=np.int64), [r_, s_], [qq, p])
                    H[idx[int(new[0])], j] += 0.25 * h2[p, qq, r_, s_] * s[0]
        return H, dets
