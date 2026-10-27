'''Terms of the perturbative triples correction (T) on top of the ensemble-GNO (2,2), vacuum order of
the core determinant (as generate_vac.py).

    X3  = the rank-3 components (generalized normal order) of [H, T]  (T: the converged rank <= 2
          amplitudes; only the two-electron part of H gives rank 3)
    T3  : [F, T3]_3 = -X3, F the generalized Fock operator of the ensemble (blocks cc, aa, vv)
    dH_eff = 1/2 (P X3+ T3 P + h.c.)

Three term files are written (lines as generate_vac.py):
    OUT_x3.tsv   residual lines of [H, T_b] for every T block of rank <= 2 (folded later; the
                 rank-3 components are X3)
    OUT_f3.tsv   residual lines of [F, T_b] for every T block of rank <= 3 (T3 in the vacuum order
                 has lower-rank parts)
    OUT_e.tsv    purely active components (heff lines) of L_b T_c, L = X3+ (tensor l, blocks
                 up + lo of the T blocks), every pair of blocks of rank <= 3
    OUT_d3.tsv   residual lines of [H_D, T_b] for every T block of rank <= 3, H_D the Dyall
                 Hamiltonian (F: one-body blocks cc, aa, vv; W: two-body block aaaa)
    OUT_y.tsv    [H, T_b] for every T block of rank <= 3 (T3 in the vacuum order has lower-rank
                 parts): heff lines (P [H, T3] P) and the residual
                 lines that fold to rank <= 2 (the lower-rank components of [H, T3], projected with
                 the de-excitation operator T+ of rank <= 2 in the (1 + T+) [H, T3] form of the
                 correction)

python generate_t.py OUT [NPROC] [PARTS]   (PARTS: comma list of x3, f3, d3, e, y; all by default)
'''
import sys, time, multiprocessing
from fractions import Fraction

sys.path.insert(0, '/home/xwang405/apps/wickd-py')
from socutils.mrcc.ensgno import generate_vac as gv


def dagger(blk):
    toks = blk.split()
    up = [x[0] for x in toks if x.endswith('+')]
    lo = [x for x in toks if not x.endswith('+')]
    return ' '.join([x + '+' for x in lo] + list(up))


def wanted_res(key):
    '''GNO residual components of rank <= 3 (after folding <= 2 active pairs), not purely active.'''
    lo, up = key.split('|')
    if not lo or set(lo + up) <= {'a'}:
        return None
    if any(x == 'v' for x in lo) or any(x == 'c' for x in up):
        return None
    k = len(lo)
    for j in range(0, min(2, lo.count('a'), up.count('a')) + 1):
        if 1 <= k - j <= 3:
            return 'residual'
    return None


def wanted_res2(key):
    '''GNO residual components of rank <= 2 (after folding <= 2 active pairs), not purely active.'''
    lo, up = key.split('|')
    if not lo or set(lo + up) <= {'a'}:
        return None
    if any(x == 'v' for x in lo) or any(x == 'c' for x in up):
        return None
    k = len(lo)
    for j in range(0, min(2, lo.count('a'), up.count('a')) + 1):
        if 1 <= k - j <= 2:
            return 'residual'
    return None


def wanted_heff(key):
    lo, up = key.split('|')
    if not lo and not up:
        return 'heff'
    if set(lo + up) <= {'a'} and len(lo) <= 2:
        return 'heff'
    return None


def lines_of(res, keep, fac=Fraction(1)):
    out = []
    for key, eqs in res.to_manybody_equations('r').items():
        kind = keep(key)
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
            out.append('%s\t%s\t%d\t%d\t%s\t%s' % (kind, lhs, q.numerator, q.denominator, script, ops))
    return out


def work(job):
    what, b, c = job
    w, wt = gv.setup()
    b3 = gv.blocks(3)
    if what == 'x3':
        H = w.utils.gen_op('f', 1, 'cav', 'cav') + w.utils.gen_op('v', 2, 'cav', 'cav')
        res = wt.contract(w.commutator(H, w.op('t', [b3[b]])), 0, 10)
        return what, lines_of(res, wanted_res)
    if what == 'f3':
        F = w.op('F', ['c+ c', 'a+ a', 'v+ v'])
        res = wt.contract(w.commutator(F, w.op('t', [b3[b]])), 0, 10)
        return what, lines_of(res, wanted_res)
    if what == 'd3':
        HD = w.op('F', ['c+ c', 'a+ a', 'v+ v']) + w.utils.gen_op('W', 2, 'a', 'a')
        res = wt.contract(w.commutator(HD, w.op('t', [b3[b]])), 0, 10)
        return what, lines_of(res, wanted_res)
    if what == 'y':
        H = w.utils.gen_op('f', 1, 'cav', 'cav') + w.utils.gen_op('v', 2, 'cav', 'cav')
        res = wt.contract(w.commutator(H, w.op('t', [b3[b]])), 0, 10)
        return what, lines_of(res, lambda k: wanted_heff(k) or wanted_res2(k))
    L = w.op('l', [dagger(b3[b])])
    res = wt.contract(L @ w.op('t', [b3[c]]), 0, 4)
    return what, lines_of(res, wanted_heff)


if __name__ == '__main__':
    OUT = sys.argv[1]
    NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    PARTS = sys.argv[3].split(',') if len(sys.argv) > 3 else ['x3', 'f3', 'd3', 'e', 'y']
    gv.RANK, gv.J = 3, 2
    t0 = time.time()
    b3 = gv.blocks(3)
    nb2 = sum(1 for x in b3 if len(x.split()) <= 4)
    jobs = [('x3', b, None) for b in range(len(b3)) if len(b3[b].split()) <= 4]
    jobs += [('f3', b, None) for b in range(len(b3))]
    jobs += [('e', b, c) for b in range(len(b3)) for c in range(len(b3))]
    jobs += [('d3', b, None) for b in range(len(b3))]
    jobs += [('y', b, None) for b in range(len(b3))]
    jobs = [j for j in jobs if j[0] in PARTS]
    out = {p: [] for p in PARTS}
    with multiprocessing.Pool(NPROC) as pool:
        for what, lines in pool.imap_unordered(work, jobs, chunksize=1):
            out[what] += lines
    for k, ls in out.items():
        open('%s_%s.tsv' % (OUT, k), 'w').write('\n'.join(ls) + '\n')
        print('%s_%s.tsv: %d lines' % (OUT, k, len(ls)), flush=True)
    print('%d blocks (%d of rank <= 2), %.0f s' % (len(b3), nb2, time.time() - t0), flush=True)
