#
# Fock-space reference for the ensemble-GNO equations (small orbital spaces only).
#
# All operators are matrices over the full Fock space of n spin-orbitals (spinors), dimension
# 2^n.  The generalized normal order (Kutzelnigg-Mukherjee) of a string with respect to the
# ensemble density rho is built from the cumulant expansion
#
#     A = sum over partitions of the string into contraction blocks and an uncontracted rest:
#         sign * prod(block value) * {rest},
#
# a block being one creator with one annihilator (value gamma) or j creators with j
# annihilators (value lambda_j), with the creator standing left of the annihilator in a pair
# (the contraction a+ a -> gamma; a a+ is not a contraction of a normal-ordered string).
# {A} follows recursively from the strings of lower rank.  Then T = sum t {X},
# H_bar = sum_k ad_T^k(H)/k!, k <= m, is exact, and the components of H_bar on the
# normal-ordered strings are read off by a linear solve in the space of operators.
#
# Used to check the wickd-generated equations element by element (any T rank, any m).
#

import itertools
import numpy as np
from socutils.mrcc.mkmrcc_det import _apply_string


def fock_ops(n):
    '''Annihilators a_p as dense matrices over the 2^n Fock states (bitmask order), with the
    sign convention of mkmrcc_det (occupied orbitals below p).'''
    dim = 1 << n
    ops = []
    for p in range(n):
        a = np.zeros((dim, dim))
        for d in range(dim):
            if (d >> p) & 1:
                s = 1 - 2 * (bin(d & ((1 << p) - 1)).count('1') & 1)
                a[d & ~(1 << p), d] = s
        ops.append(a)
    return ops


def string(ops, cre, ann):
    '''a+_{cre[0]} .. a+_{cre[-1]} a_{ann[-1]} .. a_{ann[0]}'''
    m = np.eye(ops[0].shape[0])
    for q in ann:                       # rightmost first: a_{ann[0]} acts first
        m = ops[q] @ m
    for p in reversed(cre):
        m = ops[p].T @ m
    return m


def rdm(ops, rho, k):
    '''gamma_k[p1..pk, q1..qk] = Tr(rho a+_p1 .. a+_pk a_qk .. a_q1).'''
    n = len(ops)
    g = np.zeros((n,) * (2 * k), dtype=complex)
    for P in itertools.product(range(n), repeat=k):
        if len(set(P)) < k:
            continue
        for Q in itertools.product(range(n), repeat=k):
            if len(set(Q)) < k:
                continue
            g[P + Q] = np.trace(rho @ string(ops, P, Q))
    return g


def _parity(seq):
    p = 0
    for i in range(len(seq)):
        for j in range(i + 1, len(seq)):
            p += seq[i] > seq[j]
    return 1 - 2 * (p & 1)


class GNO:
    '''Normal-ordered strings {a+_P a_Q} with respect to rho, cached.'''

    def __init__(self, ops, rho, kmax):
        from socutils.mrcc.ensgno.solver import cumulants
        self.ops = ops
        self.n = len(ops)
        gam = [rdm(ops, rho, k) for k in range(1, kmax + 1)]
        self.lam = cumulants(gam)               # lambda_1 = gamma_1, lambda_2, ...
        self.cache = {}

    def __call__(self, cre, ann):
        key = (tuple(cre), tuple(ann))
        if key in self.cache:
            return self.cache[key]
        A = string(self.ops, cre, ann)
        k = len(cre)
        # subtract every term with at least one contraction block
        for size_sets in self._blockings(k):
            for blocks in size_sets:
                val, rest_c, rest_a, sign = self._value(cre, ann, blocks)
                if val == 0:
                    continue
                A = A - sign * val * self(rest_c, rest_a)
        self.cache[key] = A
        return A

    def _blockings(self, k):
        '''All ways to pick contraction blocks: lists of (creator positions, annihilator
        positions), at least one block, blocks disjoint, unordered.'''
        out = []
        def rec(cfree, afree, start_blocks):
            yield start_blocks
            if not cfree:
                return
            first = min(cfree) if not start_blocks else None
            for j in range(1, len(cfree) + 1):
                for cs in itertools.combinations(cfree, j):
                    if start_blocks and min(cs) < min(start_blocks[-1][0]):
                        continue
                    for as_ in itertools.combinations(afree, j):
                        yield from rec([c for c in cfree if c not in cs], [a for a in afree if a not in as_],
                                       start_blocks + [(cs, as_)])
        res = [b for b in rec(list(range(k)), list(range(k)), []) if b]
        return [res]

    def _value(self, cre, ann, blocks):
        '''Value of the contraction blocks and the sign that brings the string
        a+_cre[0] .. a+_cre[k-1] a_ann[k-1] .. a_ann[0] into
        (block 1)(block 2) .. (rest), each block a+_.. a_.. in the same form.'''
        val = 1.0
        for cs, as_ in blocks:
            j = len(cs)
            lam = self.lam[j - 1]
            val = val * lam[tuple(cre[c] for c in cs) + tuple(ann[a] for a in as_)]
        used_c = [c for cs, _ in blocks for c in cs]
        used_a = [a for _, as_ in blocks for a in as_]
        rest_c = [c for c in range(len(cre)) if c not in used_c]
        rest_a = [a for a in range(len(ann)) if a not in used_a]
        # write the string as one sequence of operators and compute the permutation sign
        k = len(cre)
        seq = [('c', i) for i in range(k)] + [('a', i) for i in reversed(range(k))]
        target = []
        for cs, as_ in blocks:
            target += [('c', c) for c in cs] + [('a', a) for a in reversed(as_)]
        target += [('c', c) for c in rest_c] + [('a', a) for a in reversed(rest_a)]
        perm = [seq.index(x) for x in target]
        return val, [cre[c] for c in rest_c], [ann[a] for a in rest_a], _parity(perm)


def components(O, basis):
    '''Coefficients c of O = c0 * 1 + sum c_mu basis_mu (basis: list of matrices), least squares
    in the space of operators (exact when O lies in the span).'''
    M = np.stack([np.eye(O.shape[0]).ravel()] + [b.ravel() for b in basis], axis=1)
    c, *_ = np.linalg.lstsq(M, O.ravel(), rcond=None)
    return c
