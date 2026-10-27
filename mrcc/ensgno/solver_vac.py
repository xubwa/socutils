#
# Ensemble-GNO MRCC with the equations in the vacuum normal order of the core determinant
# (mrcc/ensgno/generate_vac.py): the same method as solver.py (the components of H_bar on the
# excitation operators in the generalized normal order of the ensemble vanish), evaluated
# without cumulants.
#
#   vacuum-ordered string :S: = sum over sets U of j active creators and j active annihilators
#       of S:  sign(U) * Gamma_j[U] * {S \ U}_gamma,
#   Gamma_j the j-body reduced density matrix of the ensemble (zero for j > number of active
#   electrons).  So the generalized-normal-order component of H_bar on a block K is
#       sum_j 1/(j!)^2 * sign * contraction of the vacuum component on K plus j active pairs
#       with Gamma_j,
#   and the effective Hamiltonian in the CAS is the scalar plus the purely active vacuum
#   components (vacuum order is the plain order for the active spinors).
#
# T is parametrized in the vacuum normal order: the same operators as in the generalized
# normal order (the change of order maps each excitation block onto excitation blocks of
# equal or lower rank), hence the same solution.
#

import itertools
import numpy as np
from math import factorial
from socutils.mrcc.ensgno.solver import Blocks, active_rdms, active_dets, _DIIS
from socutils.mrcc.mkmrcc_det import _apply_string

ORDER = {'c': 0, 'a': 1, 'v': 2}


def _parity(perm):
    p = 0
    for i in range(len(perm)):
        for j in range(i + 1, len(perm)):
            p += perm[i] > perm[j]
    return 1 - 2 * (p & 1)


def load_terms(path):
    '''Terms file of generate_vac.py -> python module source (residual, heff) in the format of
    the eqs modules (exact rationals written as full-precision floats), for factorize.py.'''
    funcs = {'residual': [], 'heff': []}
    for line in open(path):
        kind, lhs, num, den, script, ops = line.rstrip('\n').split('\t')
        funcs[kind].append((lhs, int(num) / int(den), script, ops))
    out = ['import numpy as np', '', "TENSORS = ['gamma1']", '']
    for fn, terms in funcs.items():
        out.append('def %s(f, v, t, rdm):' % fn)
        out.append('    r = {}')
        for lhs, c, script, ops in terms:
            out.append("    r.setdefault('%s', 0)" % lhs)
            out.append("    r['%s'] = r['%s'] + %r * np.einsum(\"%s\",%s,optimize=True)" % (lhs, lhs, c, script, ops))
        out.append('    return r')
        out.append('')
    return '\n'.join(out) + '\n'


def _pref(lo, up):
    p = 1.0
    for part in (lo, up):
        for s in set(part):
            p /= factorial(part.count(s))
    return p


def fold_terms(path, rank, jmax):
    '''Terms file of generate_vac.py -> module source whose residual() returns the components
    in the generalized normal order directly: every term on a vacuum block with j extra active
    pairs becomes terms on the excitation block, contracted with Gamma_j (one term for every
    choice of the contracted active positions, weight 1 / (number of choices); the residual is
    antisymmetrized afterwards), so that the high-rank vacuum blocks are never formed.'''
    from math import comb
    funcs = {'residual': [], 'heff': []}
    letters_pool = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    for line in open(path):
        kind, lhs, num, den, script, ops = line.rstrip('\n').split('\t')
        c = int(num) / int(den)
        if kind == 'heff':
            funcs['heff'].append((lhs, c, script, ops))
            continue
        key2 = lhs[1:]
        nb = len(key2) // 2
        lo2, up2 = key2[:nb], key2[nb:]
        ins, out = script.split('->')
        alo_all = [i for i, x in enumerate(lo2) if x == 'a']
        aup_all = [i for i, x in enumerate(up2) if x == 'a']
        for j in range(0, min(jmax, len(alo_all), len(aup_all)) + 1):
            if nb - j < 1:
                continue
            for Slo in itertools.combinations(alo_all, j):
                for Sup in itertools.combinations(aup_all, j):
                    rest_lo = [i for i in range(nb) if i not in Slo]
                    rest_up = [i for i in range(nb) if i not in Sup]
                    lo, up = ''.join(lo2[i] for i in rest_lo), ''.join(up2[i] for i in rest_up)
                    if nb - j > rank or not any(x != 'a' for x in lo + up):
                        continue
                    seq = [('C', i) for i in range(nb)] + [('A', i) for i in reversed(range(nb))]
                    target = [('C', i) for i in Sup] + [('A', i) for i in reversed(Slo)] + \
                             [('C', i) for i in rest_up] + [('A', i) for i in reversed(rest_lo)]
                    sign = _parity([seq.index(y) for y in target])
                    w = sign * _pref(lo, up) / _pref(lo2, up2) / factorial(j) ** 2 / (comb(len(alo_all), j) * comb(len(aup_all), j))
                    if j == 0:
                        funcs['residual'].append(('r' + lo + up, c, script, ops))
                        continue
                    olo, oup = out[:nb], out[nb:]
                    gam = ''.join(oup[i] for i in Sup) + ''.join(olo[i] for i in Slo)
                    newout = ''.join(olo[i] for i in rest_lo) + ''.join(oup[i] for i in rest_up)
                    funcs['residual'].append(('r' + lo + up, c * w, ins + ',' + gam + '->' + newout,
                                              ops + ',Gamma%d["%s"]' % (j, 'a' * (2 * j))))
    out = ['import numpy as np', '', "TENSORS = ['Gamma1', 'Gamma2', 'Gamma3']", '']
    for fn, terms in funcs.items():
        out.append('def %s(f, v, t, rdm):' % fn)
        out.append('    Gamma1, Gamma2, Gamma3 = rdm.get("Gamma1"), rdm.get("Gamma2"), rdm.get("Gamma3")')
        out.append('    r = {}')
        for lhs, cc, script, ops in terms:
            out.append("    r.setdefault('%s', 0)" % lhs)
            out.append("    r['%s'] = r['%s'] + %r * np.einsum(\"%s\",%s,optimize=True)" % (lhs, lhs, cc, script, ops))
        out.append('    return r')
        out.append('')
    return '\n'.join(out) + '\n'


class EnsembleVac:
    '''Same arguments as solver.EnsembleGNO; eqs: an imported equation module (vacuum order);
    maxext: the T blocks with at most maxext core and maxext virtual indices (the module must be
    generated with the same restriction, generate_vac.py).'''

    def __init__(self, h1, eri, ncore, nact, nelecas, vecs, weights, eqs, rank=2, jmax=2, maxext=None):
        self.eqs = eqs
        n = h1.shape[0]
        self.n, self.ncore, self.nact, self.nelecas, self.rank = n, ncore, nact, nelecas, rank
        self.jmax = min(jmax, nelecas)
        sl = {'c': np.arange(0, ncore), 'a': np.arange(ncore, ncore + nact), 'v': np.arange(ncore + nact, n)}
        self.sl = sl
        g = (eri.transpose(0, 2, 1, 3) - eri.transpose(0, 2, 3, 1)).astype(complex)
        h1 = np.asarray(h1, dtype=complex)
        c = sl['c']
        fvac = h1 + np.einsum('piqi->pq', g[:, c][:, :, :, c])
        self.E_vac = (np.einsum('ii', h1[np.ix_(c, c)]) + 0.5 * np.einsum('ijij', g[np.ix_(c, c, c, c)])).real
        self.f = Blocks(fvac.T.copy(), sl)
        self.v = Blocks(g.transpose(2, 3, 0, 1).copy(), sl)
        self.Gam = [np.ones(())] + active_rdms(vecs, weights, nact, nelecas, max(1, self.jmax))
        # T is parametrized in the generalized normal order (the Jacobian of solver.py) and
        # converted to the vacuum order: {S} = sum_U sign kappa_U :S \ U:, kappa = exp(-lambda)
        from socutils.mrcc.ensgno.solver import cumulants
        from socutils.mrcc.mkmrcc import exp_components
        kmax = rank
        gam = active_rdms(vecs, weights, nact, nelecas, kmax)
        lam = cumulants(gam)
        self.kappa = exp_components([None] + [-x for x in lam], kmax)
        # preconditioner: the generalized Fock matrix of the ensemble
        G = np.zeros((n, n), dtype=complex)
        G[np.ix_(c, c)] = np.eye(ncore)
        G[np.ix_(sl['a'], sl['a'])] = self.Gam[1]
        self.fdiag = (h1 + np.einsum('pqrs,qs->pr', g, G)).diagonal().real
        self.tkeys = []
        for k in range(1, rank + 1):
            for up in itertools.combinations_with_replacement('va', k):
                for lo in itertools.combinations_with_replacement('ca', k):
                    if set(up) == {'a'} and set(lo) == {'a'}:
                        continue
                    if maxext is not None and (lo.count('c') > maxext or up.count('v') > maxext):
                        continue
                    self.tkeys.append(''.join(sorted(lo, key=ORDER.get)) + ''.join(sorted(up, key=ORDER.get)))
        self.shapes = {k: tuple(len(sl[x]) for x in k) for k in self.tkeys}
        # Gamma_1, Gamma_2 always (zero beyond the number of active electrons): the folded
        # equations refer to both
        self.rdm = {'Gamma%d' % j: Blocks(self.Gam[j] if j < len(self.Gam) else np.zeros((nact,) * (2 * j), dtype=complex),
                                          {'a': np.arange(nact)}) for j in range(1, 3)}

    # ---- residual: vacuum components -> components in the generalized normal order

    def _convert(self, rv, key):
        '''GNO component of block key (annihilated + created spaces) from the vacuum components.'''
        nb = len(key) // 2
        lo, up = key[:nb], key[nb:]
        out = np.zeros(self.shapes[key], dtype=complex)
        for j in range(0, self.jmax + 1):
            lo2 = ''.join(sorted(lo + 'a' * j, key=ORDER.get))
            up2 = ''.join(sorted(up + 'a' * j, key=ORDER.get))
            x = rv.get('r' + lo2 + up2)
            if x is None:
                continue
            x = np.zeros(tuple(len(self.sl[s]) for s in lo2 + up2), dtype=complex) + x
            # wickd's raw components are not antisymmetric within groups of equal spaces;
            # antisymmetrize (average) before picking the contracted positions
            x = self.antisymmetrize({lo2 + up2: x})[lo2 + up2]
            if j == 0:
                out += x
                continue
            k2 = len(lo2)
            # contracted positions: the last j active annihilated and the last j active created
            alo = [i for i, s in enumerate(lo2) if s == 'a'][-j:]
            aup = [i for i, s in enumerate(up2) if s == 'a'][-j:]
            rest_lo = [i for i in range(k2) if i not in alo]
            rest_up = [i for i in range(k2) if i not in aup]
            # operator string: C(up2[0]) .. C(up2[k2-1]) A(lo2[k2-1]) .. A(lo2[0]); bring
            # [C(aup) A(alo reversed)] to the front, the rest after it in the same pattern
            seq = [('C', i) for i in range(k2)] + [('A', i) for i in reversed(range(k2))]
            target = [('C', i) for i in aup] + [('A', i) for i in reversed(alo)] + \
                     [('C', i) for i in rest_up] + [('A', i) for i in reversed(rest_lo)]
            sign = _parity([seq.index(y) for y in target])
            letters = 'abcdefghijklmnopqrst'
            lo_l = [letters[i] for i in range(k2)]
            up_l = [letters[10 + i] for i in range(k2)]
            gam = ''.join(up_l[i] for i in aup) + ''.join(lo_l[i] for i in alo)
            res = ''.join(lo_l[i] for i in rest_lo) + ''.join(up_l[i] for i in rest_up)
            expr = ''.join(lo_l) + ''.join(up_l) + ',' + gam + '->' + res
            # wickd's block tensors carry the prefactor of their operator (1/n! per group of
            # equal spaces): raw(K) = pref(K) Y_K, raw(K+) = pref(K+) X_K+, Y_K = sum X Gamma_j / (j!)^2
            ratio = _pref(lo, up) / _pref(lo2, up2)
            out += sign * ratio / factorial(j) ** 2 * np.einsum(expr, x, self.Gam[j])
        return out

    def to_vacuum(self, t):
        '''Amplitudes of T in the generalized normal order -> the same operator in the vacuum
        order (wickd's amplitudes are full coefficients, the operator prefactor is separate).'''
        out = {k: t[k].copy() for k in self.tkeys}
        for key in self.tkeys:
            nb = len(key) // 2
            lo, up = key[:nb], key[nb:]
            na_lo, na_up = lo.count('a'), up.count('a')
            for j in range(1, min(na_lo, na_up) + 1):
                alo = [i for i, x in enumerate(lo) if x == 'a'][-j:]
                aup = [i for i, x in enumerate(up) if x == 'a'][-j:]
                rest_lo = [i for i in range(nb) if i not in alo]
                rest_up = [i for i in range(nb) if i not in aup]
                if not rest_lo:
                    continue
                key2 = ''.join(lo[i] for i in rest_lo) + ''.join(up[i] for i in rest_up)
                if key2 not in out:          # purely active: not an excitation operator
                    continue
                seq = [('C', i) for i in range(nb)] + [('A', i) for i in reversed(range(nb))]
                target = [('C', i) for i in aup] + [('A', i) for i in reversed(alo)] + \
                         [('C', i) for i in rest_up] + [('A', i) for i in reversed(rest_lo)]
                sign = _parity([seq.index(y) for y in target])
                letters = 'abcdefghijklmnopqrst'
                lo_l = [letters[i] for i in range(nb)]
                up_l = [letters[10 + i] for i in range(nb)]
                kap = ''.join(up_l[i] for i in aup) + ''.join(lo_l[i] for i in alo)
                res = ''.join(lo_l[i] for i in rest_lo) + ''.join(up_l[i] for i in rest_up)
                expr = ''.join(lo_l) + ''.join(up_l) + ',' + kap + '->' + res
                out[key2] = out[key2] + sign / factorial(j) ** 2 * np.einsum(expr, t[key], self.kappa[j])
        return out

    def _extra(self, tv):
        '''Further tensors of the equation modules (none here; see solver_pt2.py).'''
        return {}

    def residual(self, t):
        tv = self.to_vacuum(t)
        rv = self.eqs.residual(self.f, self.v, tv, self.rdm, **self._extra(tv))
        if getattr(self.eqs, 'TENSORS', None) and 'Gamma1' in self.eqs.TENSORS:     # folded
            return {k: np.zeros(self.shapes[k], dtype=complex) + rv.get('r' + k, 0) for k in self.tkeys}
        return {k: self._convert(rv, k) for k in self.tkeys}

    def denominators(self):
        d = {}
        for k in self.tkeys:
            nb = len(k) // 2
            e = 0
            for pos, s in enumerate(k):
                ax = [1] * len(k)
                ax[pos] = len(self.sl[s])
                ed = self.fdiag[self.sl[s]].reshape(ax)
                e = e + (ed if pos < nb else -ed)
            pref = 1.0
            for part in (k[:nb], k[nb:]):
                for s in set(part):
                    pref /= factorial(part.count(s))
            d[k] = pref * e
        return d

    def antisymmetrize(self, t):
        out = {}
        for k, x in t.items():
            nb = len(k) // 2
            for part_off in (0, nb):
                part = k[part_off:part_off + nb]
                for s in set(part):
                    pos = [part_off + i for i, y in enumerate(part) if y == s]
                    if len(pos) < 2:
                        continue
                    acc = 0
                    perms = list(itertools.permutations(pos))
                    for p in perms:
                        ax = list(range(len(k)))
                        for a_, b_ in zip(pos, p):
                            ax[a_] = b_
                        acc = acc + _parity([pos.index(y) for y in p]) * x.transpose(ax)
                    x = acc / len(perms)
            out[k] = x
        return out

    def kernel(self, t=None, conv_tol=1e-9, max_cycle=200, verbose=True, callback=None):
        '''callback(cycle, t, max|r|) after every cycle (checkpoints, monitoring).'''
        t = {k: np.zeros(self.shapes[k], dtype=complex) for k in self.tkeys} if t is None else t
        d = self.denominators()
        pack = lambda x: np.concatenate([x[k].ravel() for k in self.tkeys])
        def unpack(vec):
            out, off = {}, 0
            for k in self.tkeys:
                m = int(np.prod(self.shapes[k]))
                out[k] = vec[off:off + m].reshape(self.shapes[k]); off += m
            return out
        adiis = _DIIS(8)
        self.converged = False
        for it in range(max_cycle):
            r = self.antisymmetrize(self.residual(t))
            step = {k: np.where(np.isfinite(r[k] / d[k]), r[k] / d[k], 0) for k in self.tkeys}
            rmax = np.abs(pack(r)).max()
            if verbose:
                print('cycle %3d  max|r| %.3e' % (it + 1, rmax), flush=True)
            if callback is not None:
                callback(it + 1, t, rmax)
            if rmax < conv_tol:
                self.converged = True
                break
            s = pack(step)
            t = unpack(adiis.update(pack(t) + s, s))
        self.t = t
        return t

    def cas_hamiltonian(self, t):
        tv = self.to_vacuum(t)
        r = self.eqs.heff(self.f, self.v, tv, self.rdm, **self._extra(tv))
        na = self.nact
        const = self.E_vac + complex(np.sum(r.get('r', 0)))
        h1 = (np.zeros((na, na), dtype=complex) + r.get('raa', 0)).T
        r2 = (np.zeros((na,) * 4, dtype=complex) + r.get('raaaa', 0)).transpose(2, 3, 0, 1)
        h2 = r2 - r2.transpose(1, 0, 2, 3) - r2.transpose(0, 1, 3, 2) + r2.transpose(1, 0, 3, 2)
        dets = active_dets(na, self.nelecas)
        idx = {int(dd): i for i, dd in enumerate(dets)}
        H = np.eye(len(dets), dtype=complex) * const
        for j, dd in enumerate(dets):
            for p, q in itertools.product(range(na), repeat=2):
                if not (int(dd) >> q) & 1 or ((int(dd) & ~(1 << q)) >> p) & 1:
                    continue
                new, s = _apply_string(np.array([dd], dtype=np.int64), [q], [p])
                H[idx[int(new[0])], j] += h1[p, q] * s[0]
            for p, qq in itertools.permutations(range(na), 2):
                for r_, s_ in itertools.permutations(range(na), 2):
                    m = (1 << r_) | (1 << s_)
                    if (int(dd) & m) != m or (((int(dd) & ~m) >> p) & 1) or (((int(dd) & ~m) >> qq) & 1):
                        continue
                    new, s = _apply_string(np.array([dd], dtype=np.int64), [r_, s_], [qq, p])
                    H[idx[int(new[0])], j] += 0.25 * h2[p, qq, r_, s_] * s[0]
        return H, dets

    def cas_energies(self, t, labels=None):
        H, dets = self.cas_hamiltonian(t)
        labels = np.zeros(len(dets), dtype=int) if labels is None else np.asarray(labels)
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
