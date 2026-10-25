'''Generate the second-order (PT2) truncation of the ensemble-GNO MRCC, vacuum normal order of the
core determinant (as generate_vac.py).

H = H0 + V with H0 one of
    fock  : F, the generalized Fock operator of the ensemble, blocks cc, aa, vv only
    dyall : F (blocks cc, vv) + the active Hamiltonian (f aa: one-body part dressed by the core,
            and v aaaa), the zeroth-order Hamiltonian of NEVPT2
The first-order amplitudes T (excitation blocks to doubles) solve the linear equations
    ( H + [H0, T] ) on the excitation operators of the generalized normal order = 0,
and the effective Hamiltonian in the CAS is P Hbar(2) P with
    nh   : Hbar(2) = H + [H, T] + 1/2 [[H0, T], T]                (e^T: not Hermitian)
    herm : Hbar(2) = H + [H, A] + 1/2 [[H0, A], A],  A = T - T+   (e^A unitary: Hermitian)
(the parts of [H0, T] are of the excitation class of T, so P [H0, T] P = 0 and the first-order
term of H_eff is P V P).  The tensor of H0 is F (blocks of F only), that of T+ is u: u[up + lo]
= t[lo + up]* with the index groups swapped.

Two term files are written, OUT_nh.tsv and OUT_herm.tsv, with the same residual lines.

python generate_pt2.py H0 OUT [NPROC]       (H0: fock or dyall)
'''
import sys, time, itertools, multiprocessing
from fractions import Fraction

sys.path.insert(0, '/home/xwang405/apps/wickd-py')

MODE = sys.argv[1]; OUT = sys.argv[2]
NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 1
RANK, J = 2, 2
assert MODE in ('fock', 'dyall')

from socutils.mrcc.ensgno.generate_vac import blocks, setup


def wanted(key):
    '''key 'annihilated|created' (wickd) -> 'residual', 'heff' or None (as generate_vac).'''
    lo, up = key.split('|')
    if not lo and not up:
        return 'heff'
    if set(lo + up) <= {'a'}:
        return 'heff' if len(lo) <= 2 else None
    if any(x == 'v' for x in lo) or any(x == 'c' for x in up):
        return None
    nlo_a, nup_a = lo.count('a'), up.count('a')
    k = len(lo)
    for j in range(0, min(J, nlo_a, nup_a) + 1):
        if 1 <= k - j <= RANK:
            return 'residual'
    return None


def dagger(blk):
    '''T block string 'v+ a+ c a' -> the block string of its adjoint.'''
    toks = blk.split()
    up = [x[0] for x in toks if x.endswith('+')]
    lo = [x for x in toks if not x.endswith('+')]
    return ' '.join([x + '+' for x in lo] + list(up))


def h0(w):
    if MODE == 'fock':
        return w.op('F', ['c+ c', 'a+ a', 'v+ v'])
    return w.op('F', ['c+ c', 'v+ v']) + w.op('f', ['a+ a']) + w.op('v', ['a+ a+ a a'])


def work(job):
    '''job: (what, seq) with what in 'res', 'nh', 'herm' and seq the T blocks (signed: index
    nb + b stands for -T+ of block b in 'herm').'''
    what, seq = job
    w, wt = setup()
    bl = blocks(RANK)
    nb = len(bl)
    H = w.utils.gen_op('f', 1, 'cav', 'cav') + w.utils.gen_op('v', 2, 'cav', 'cav')
    H0 = h0(w)
    def amp(b):
        return w.op('t', [bl[b]]) if b < nb else w.op('u', [dagger(bl[b - nb])])
    sign = Fraction(1)
    for b in seq:
        if b >= nb:
            sign = -sign
    if what == 'res':
        expr = H if not seq else w.commutator(H0, amp(seq[0]))
        fac = Fraction(1)
    elif len(seq) == 0:
        expr, fac = H, Fraction(1)
    elif len(seq) == 1:
        expr, fac = w.commutator(H, amp(seq[0])), Fraction(1)
    else:
        expr, fac = w.commutator(w.commutator(H0, amp(seq[0])), amp(seq[1])), Fraction(1, 2)
    res = wt.contract(expr, 0, 2 * (RANK + J))
    lines = []
    for key, eqs in res.to_manybody_equations('r').items():
        kind = wanted(key)
        if kind is None or (what == 'res') != (kind == 'residual'):
            continue
        for eq in eqs:
            rf = eq.rhs_factor
            rf = rf() if callable(rf) else rf
            num, den = [int(x) for x in str(rf).replace('rational(', '').replace(')', '').split(',')] \
                if 'rational' in str(rf) else Fraction(str(rf)).as_integer_ratio()
            q = Fraction(num, den) * fac * sign
            code = eq.compile('einsum')
            lhs = code.split('+=')[0].strip()
            script = code.split('np.einsum("', 1)[1].split('"', 1)[0]
            ops = code.split('",', 1)[1].rsplit(',optimize', 1)[0]
            lines.append('%s\t%s\t%d\t%d\t%s\t%s' % (kind, lhs, q.numerator, q.denominator, script, ops))
    return what, lines


if __name__ == '__main__':
    t0 = time.time()
    nb = len(blocks(RANK))
    jobs = [('res', ())] + [('res', (b,)) for b in range(nb)]
    jobs += [('nh', ())] + [('nh', (b,)) for b in range(nb)] + [('nh', s) for s in itertools.product(range(nb), repeat=2)]
    allb = range(2 * nb)
    jobs += [('herm', ())] + [('herm', (b,)) for b in allb] + [('herm', s) for s in itertools.product(allb, repeat=2)]
    print('%d T blocks, %d commutators' % (nb, len(jobs)), flush=True)
    res, nh, herm = [], [], []
    with multiprocessing.Pool(NPROC) as pool:
        for i, (what, lines) in enumerate(pool.imap_unordered(work, jobs, chunksize=1)):
            {'res': res, 'nh': nh, 'herm': herm}[what].extend(lines)
            if (i + 1) % max(1, len(jobs) // 10) == 0:
                print('  %d/%d commutators, %.0f s' % (i + 1, len(jobs), time.time() - t0), flush=True)
    for tag, hl in (('nh', nh), ('herm', herm)):
        with open('%s_%s.tsv' % (OUT, tag), 'w') as f:
            for l in res + hl:
                f.write(l + '\n')
        print('%s_%s.tsv: %d residual + %d heff terms' % (OUT, tag, len(res), len(hl)), flush=True)
    print('done in %.0f s' % (time.time() - t0), flush=True)
