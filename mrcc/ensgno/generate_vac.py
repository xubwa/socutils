'''Generate the ensemble-GNO MRCC equations in the vacuum normal order of the core determinant.

The active and virtual spinors are both unoccupied in the vacuum (the closed-shell core), so
Wick's theorem has no cumulants and the equations stay compact.  T is parametrized in the
vacuum normal order (it spans the same operators as in the generalized normal order of the
ensemble); the components of H_bar on the generalized normal-ordered excitation operators,
which define the method, follow from the vacuum-ordered components and the active reduced
density matrices of the ensemble (mrcc/ensgno/solver_vac.py), and the effective Hamiltonian in
the CAS is the scalar and purely active part.

For T up to rank n, the vacuum-ordered components needed are
    excitation blocks (annihilated in c, a; created in a, v; not purely active) of rank <= n + J,
        whose extra rank comes from active pairs (J = 2 for two active electrons),
    purely active blocks of rank <= 2 and the scalar.
Coefficients are exact rationals (wickd's rhs_factor).  The BCH series is split into nested
commutators with one T block each, so that every wickd contraction stays small; the terms are
written as lines (function, lhs, numerator, denominator, einsum script, operands) to OUTFILE.

python generate_vac.py M RANK OUTFILE [NPROC] [J] [MAXEXT]

MAXEXT: keep only the T blocks and residual components with at most MAXEXT core indices among the
annihilated and at most MAXEXT virtual indices among the created ones (MAXEXT = 2 with RANK = 3:
the singles and doubles relative to the CAS, including the rank-3 blocks with active indices,
without the triple excitations out of the CAS).
'''
import sys, time, itertools, multiprocessing
from fractions import Fraction

sys.path.insert(0, '/home/xwang405/apps/wickd-py')

RANK, J, MAXEXT = 2, 2, None   # set from the command line below (the workers are forked and inherit them)


def blocks(rank):
    out = []
    for k in range(1, rank + 1):
        for up in itertools.combinations_with_replacement('va', k):
            for lo in itertools.combinations_with_replacement('ca', k):
                if set(up) == {'a'} and set(lo) == {'a'}:
                    continue
                if MAXEXT is not None and (lo.count('c') > MAXEXT or up.count('v') > MAXEXT):
                    continue
                out.append(' '.join([x + '+' for x in up] + list(lo)))
    return out


def wanted(key):
    '''key 'annihilated|created' (wickd).'''
    lo, up = key.split('|')
    if not lo and not up:
        return 'heff'
    if set(lo + up) <= {'a'}:
        return 'heff' if len(lo) <= 2 else None
    if any(x == 'v' for x in lo) or any(x == 'c' for x in up):
        return None
    if MAXEXT is not None and (lo.count('c') > MAXEXT or up.count('v') > MAXEXT):
        return None
    nlo_a, nup_a = lo.count('a'), up.count('a')
    k = len(lo)
    # reduces to an excitation block of rank <= RANK after contracting j <= J active pairs,
    # keeping at least one non-active index
    for j in range(0, min(J, nlo_a, nup_a) + 1):
        if k - j <= RANK and (k - j) >= 1:
            return 'residual'
    return None


def setup():
    import wickd as w
    w.reset_space()
    w.add_space('c', 'fermion', 'occupied', list('ijklmnop'))
    w.add_space('a', 'fermion', 'unoccupied', list('uvwxyzst'))
    w.add_space('v', 'fermion', 'unoccupied', list('abcdefgh'))
    wt = w.WickTheorem()
    wt.set_single_threaded(True)
    return w, wt


def work(seq):
    '''seq: tuple of T block indices for one nested commutator [..[[H, T_a], T_b]..].'''
    w, wt = setup()
    bl = blocks(RANK)
    H = w.utils.gen_op('f', 1, 'cav', 'cav') + w.utils.gen_op('v', 2, 'cav', 'cav')
    expr = H
    for b in seq:
        expr = w.commutator(expr, w.op('t', [bl[b]]))
    fac = Fraction(1, 1)
    for k in range(1, len(seq) + 1):
        fac /= k
    res = wt.contract(expr, 0, 2 * (RANK + J))
    lines = []
    for key, eqs in res.to_manybody_equations('r').items():
        kind = wanted(key)
        if kind is None:
            continue
        for eq in eqs:
            rf = eq.rhs_factor
            rf = rf() if callable(rf) else rf
            num, den = [int(x) for x in str(rf).replace('rational(', '').replace(')', '').split(',')] \
                if 'rational' in str(rf) else Fraction(str(rf)).as_integer_ratio()
            q = Fraction(num, den) * fac
            code = eq.compile('einsum')
            lhs = code.split('+=')[0].strip()
            script = code.split('np.einsum("', 1)[1].split('"', 1)[0]
            ops = code.split('",', 1)[1].rsplit(',optimize', 1)[0]
            lines.append('%s\t%s\t%d\t%d\t%s\t%s' % (kind, lhs, q.numerator, q.denominator, script, ops))
    return seq, lines


if __name__ == '__main__':
    M = int(sys.argv[1]); RANK = int(sys.argv[2]); OUT = sys.argv[3]
    NPROC = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    J = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    MAXEXT = int(sys.argv[6]) if len(sys.argv) > 6 else None
    t0 = time.time()
    nb = len(blocks(RANK))
    seqs = [()] + [s for m in range(1, M + 1) for s in itertools.product(range(nb), repeat=m)]
    print('%d T blocks, %d nested commutators' % (nb, len(seqs)), flush=True)
    n = 0
    with open(OUT, 'w') as f, multiprocessing.Pool(NPROC) as pool:
        for i, (seq, lines) in enumerate(pool.imap_unordered(work, seqs, chunksize=1)):
            for l in lines:
                f.write(l + '\n')
            n += len(lines)
            if (i + 1) % max(1, len(seqs) // 20) == 0:
                print('  %d/%d commutators, %d terms, %.0f s' % (i + 1, len(seqs), n, time.time() - t0), flush=True)
    print('done: %d terms in %.0f s -> %s' % (n, time.time() - t0, OUT), flush=True)
