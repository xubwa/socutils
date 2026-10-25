'''First-order equations of the ensemble PT2 with the Dyall zeroth-order Hamiltonian, projected on
the ensemble instead of imposed on the operator components (generate_pt2.py):

    Tr( rho X_mu+ (H + [H_D, T]) ) = 0      for every excitation operator X_mu of T,

rho the ensemble density.  [H_D, T] has three-body components (the two-electron part of the
active Hamiltonian in H_D), which the operator conditions of generate_pt2.py drop; here they enter
through the reduced density matrices.  For a single state this is the first-order equation of
PC-NEVPT2 (H_D Psi = E0 Psi), for an ensemble of degenerate states that of multi-state PC-NEVPT2
with one first-order operator T for all of them.  The vacuum-order excitation operators span the
same space as the generalized normal-ordered ones, so they serve as projectors.

wickd gives the purely active components of L (H + [H_D, T]), L = sum_mu l_mu X_mu+ (vacuum
order); the trace is r + raa[a, c] Gamma1[c, a] + raaaa[a, b, c, d] Gamma2[c, d, a, b] (the
component tensors annihilated indices first; Gamma_k[created, annihilated]), and the residual of
amplitude block lo + up is its derivative by l[up + lo], indices brought to the order lo + up.
Up to Gamma2: exact for two active electrons.

python generate_pt2p.py OUT.py [NPROC]     -> module source with residual(f, v, t, rdm, F=..)
'''
import sys, time, multiprocessing, re
from fractions import Fraction

sys.path.insert(0, '/home/xwang405/apps/wickd-py')
from socutils.mrcc.ensgno.generate_vac import blocks, setup

RANK = 2


def dagger(blk):
    '''T block string 'v+ a+ c a' -> the block string of its adjoint (as generate_pt2.py).'''
    toks = blk.split()
    up = [x[0] for x in toks if x.endswith('+')]
    lo = [x for x in toks if not x.endswith('+')]
    return ' '.join([x + '+' for x in lo] + list(up))


def work(job):
    b, c = job          # projector block b; c: None for H, else the T block of [H_D, T_c]
    w, wt = setup()
    bl = blocks(RANK)
    H = w.utils.gen_op('f', 1, 'cav', 'cav') + w.utils.gen_op('v', 2, 'cav', 'cav')
    HD = w.op('F', ['c+ c', 'v+ v']) + w.op('f', ['a+ a']) + w.op('v', ['a+ a+ a a'])
    L = w.op('l', [dagger(bl[b])])
    expr = L @ (H if c is None else w.commutator(HD, w.op('t', [bl[c]])))
    res = wt.contract(expr, 0, 4)
    lines = []
    for key, eqs in res.to_manybody_equations('r').items():
        lo, up = key.split('|')
        if set(lo + up) - {'a'} or len(lo) > 2:
            continue
        for eq in eqs:
            rf = eq.rhs_factor
            rf = rf() if callable(rf) else rf
            num, den = [int(x) for x in str(rf).replace('rational(', '').replace(')', '').split(',')] \
                if 'rational' in str(rf) else Fraction(str(rf)).as_integer_ratio()
            code = eq.compile('einsum')
            script = code.split('np.einsum("', 1)[1].split('"', 1)[0]
            ops = code.split('",', 1)[1].rsplit(',optimize', 1)[0]
            lines.append((len(lo), Fraction(num, den), script, ops))
    return lines


def to_residual(k, q, script, ops):
    '''One trace term -> one term of the residual (derivative by l).'''
    ins, out = script.split('->')
    ins = ins.split(',')
    names = re.findall(r'(\w+\["\w*"\])', ops)
    il = [i for i, n in enumerate(names) if n.startswith('l[')]
    assert len(il) == 1
    i = il[0]
    lkey = re.search(r'\["(\w*)"\]', names[i]).group(1)
    nb = len(lkey) // 2
    lsub = ins[i]
    ins2, names2 = ins[:i] + ins[i + 1:], names[:i] + names[i + 1:]
    if k == 1:
        ins2.append(out[1] + out[0]); names2.append('Gamma1["aa"]')
    elif k == 2:
        ins2.append(out[2:] + out[:2]); names2.append('Gamma2["aaaa"]')
    amp = lkey[nb:] + lkey[:nb]
    return 'r' + amp, q, ','.join(ins2) + '->' + lsub[nb:] + lsub[:nb], ','.join(names2)


if __name__ == '__main__':
    OUT = sys.argv[1]
    NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    t0 = time.time()
    nb = len(blocks(RANK))
    jobs = [(b, None) for b in range(nb)] + [(b, c) for b in range(nb) for c in range(nb)]
    terms = []
    with multiprocessing.Pool(NPROC) as pool:
        for lines in pool.imap_unordered(work, jobs, chunksize=1):
            terms += [to_residual(*x) for x in lines]
    src = ['import numpy as np', '', "TENSORS = ['Gamma1', 'Gamma2']", '',
           'def residual(f, v, t, rdm, **extra):',
           '    Gamma1, Gamma2 = rdm.get("Gamma1"), rdm.get("Gamma2")', '    r = {}']
    for lhs, q, script, ops in terms:
        src.append("    r.setdefault('%s', 0)" % lhs)
        src.append("    r['%s'] = r['%s'] + %r * np.einsum(\"%s\",%s,optimize=True)" % (lhs, lhs, float(q), script, ops))
    src += ['    return r', '']
    open(OUT, 'w').write('\n'.join(src) + '\n')
    print('%d jobs, %d residual terms, %.0f s -> %s' % (len(jobs), len(terms), time.time() - t0, OUT), flush=True)
