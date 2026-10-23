'''Factorize a generated equation module (eqs_m{m}.py) into shared pairwise intermediates.

Every term  coeff * einsum(subs, X1[b1], X2[b2], ...)  is split into pairwise contractions (the
order chosen by numpy's greedy einsum path with the block dimensions of the system); each
pairwise contraction is put in a canonical form (operands sorted, indices relabelled by first
appearance, kept indices in canonical order) and computed once for all terms that contain it;
the last contractions of terms that coincide are merged by adding their coefficients.  The
output module has the same interface (residual, heff, TENSORS); intermediates are evaluated
lazily in dependency order.  Independent of the generator: any list of einsum terms in this
form can be factorized.

python factorize.py eqs_m2.py eqs_m2_fact.py NC NA NV
'''
import re
import sys
import collections
import numpy as np

TERM = re.compile(r"r\['(\w+)'\] = r\['\w+'\] \+ (-?[0-9.eE+-]+) \* np\.einsum\(\"([^\"]+)\",(.*?),optimize=True\)")
OPND = re.compile(r'(\w+)\["(\w*)"\]')


def parse(src):
    '''{function name: [(lhs, coeff, inputs [(name, block, subs)], out subs)]}'''
    funcs = {}
    cur = None
    for line in src.splitlines():
        m = re.match(r'def (\w+)\(', line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
            continue
        m = TERM.search(line)
        if m and cur:
            lhs, coeff, subs, ops = m.groups()
            ins, out = subs.split('->')
            ins = ins.split(',')
            operands = OPND.findall(ops)
            assert len(operands) == len(ins)
            funcs[cur].append((lhs, float(coeff), [(n, b, s) for (n, b), s in zip(operands, ins)], out))
    return funcs


def canonical(ops, out):
    '''Canonical form of a contraction of operands ops [(key, subs)] into out: relabel indices by
    first appearance after sorting the operands by (key, pattern).  Returns (canon key, map from
    canonical letters to the original ones).'''
    def pattern(s):
        seen = {}
        return ''.join(seen.setdefault(c, chr(97 + len(seen))) for c in s)
    order = sorted(range(len(ops)), key=lambda i: (ops[i][0], pattern(ops[i][1])))
    rel = {}
    for i in order:
        for c in ops[i][1]:
            if c not in rel:
                rel[c] = chr(97 + len(rel))
    cops = tuple((ops[i][0], ''.join(rel[c] for c in ops[i][1])) for i in order)
    cout = ''.join(sorted(rel[c] for c in out))
    back = {v: k for k, v in rel.items()}
    return (cops, cout), back


def factorize(funcs, dims):
    inter = {}            # canon key -> (name, canon ops, canon out, space string)
    lines = {}            # function -> accumulations
    for fn, terms in funcs.items():
        acc = collections.OrderedDict()
        for lhs, coeff, ins, out in terms:
            space = {}
            for name, block, subs in ins:
                for c, sp in zip(subs, block):
                    space[c] = sp
            # operands: (key, subs); key of a raw tensor is name["block"]
            ops = [('%s["%s"]' % (n, b), s) for n, b, s in ins]
            while len(ops) > 2:
                shapes = [np.empty([dims[space[c]] for c in s], dtype=np.int8) for _, s in ops]
                expr = ','.join(s for _, s in ops) + '->' + out
                path = np.einsum_path(expr, *shapes, optimize='greedy')[0]
                step = sorted(path[1])
                i, j = (step[0], step[1]) if len(step) >= 2 else (0, 1)
                rest = ''.join(s for k, (_, s) in enumerate(ops) if k not in (i, j)) + out
                pair_idx = set(ops[i][1]) | set(ops[j][1])
                kept = ''.join(sorted(c for c in pair_idx if c in rest))
                (cops, cout), back = canonical([ops[i], ops[j]], kept)
                key = (cops, cout)
                if key not in inter:
                    sp = ''.join(space[back[c]] for c in cout)
                    inter[key] = ('I%d' % len(inter), cops, cout, sp)
                name = inter[key][0]
                newsubs = ''.join(back[c] for c in cout)
                ops = [o for k, o in enumerate(ops) if k not in (i, j)] + [(name, newsubs)]
                for c, sp in zip(cout, inter[key][3]):
                    space[back[c]] = sp
            (cops, cout), back = canonical(ops, out)
            # final contraction: canonical operands -> this lhs with this output order
            outsubs = ''.join({v: k for k, v in back.items()}[c] for c in out) if out else ''
            k = (lhs, cops, outsubs)
            acc[k] = acc.get(k, 0.0) + coeff
        lines[fn] = acc
    return inter, lines


def emit(inter, lines, tensors):
    out = ['# factorized by mrcc/ensgno/factorize.py; do not edit', 'import numpy as np', '',
           'TENSORS = %r' % tensors, '']
    out.append('INTER = {')
    for key, (name, cops, cout, sp) in inter.items():
        expr = ','.join(s for _, s in cops) + '->' + cout
        out.append('    %r: (%r, %r),' % (name, expr, [k for k, _ in cops]))
    out.append('}')
    out.append('''

class _Lazy(dict):
    def __init__(self, env):
        super().__init__()
        self.env = env
    def get_operand(self, key):
        if key.startswith('I'):
            return self[key]
        return eval(key, {}, self.env)
    def __missing__(self, key):
        expr, ops = INTER[key]
        val = np.einsum(expr, *[self.get_operand(k) for k in ops], optimize=True)
        self[key] = val
        return val

''')
    for fn, acc in lines.items():
        out.append('def %s(f, v, t, rdm):' % fn)
        out.append('    env = dict(f=f, v=v, t=t, gamma1=rdm.get("gamma1"), eta1=rdm.get("eta1"),')
        out.append('               lambda2=rdm.get("lambda2"), lambda3=rdm.get("lambda3"), lambda4=rdm.get("lambda4"),')
        out.append('               lambda5=rdm.get("lambda5"), Gamma1=rdm.get("Gamma1"), Gamma2=rdm.get("Gamma2"),')
        out.append('               Gamma3=rdm.get("Gamma3"))')
        out.append('    X = _Lazy(env)')
        out.append('    r = {}')
        for (lhs, cops, outsubs), coeff in acc.items():
            if coeff == 0:
                continue
            expr = ','.join(s for _, s in cops) + '->' + outsubs
            args = ', '.join(('X[%r]' % k) if k.startswith('I') else ('X.get_operand(%r)' % k) for k, _ in cops)
            out.append('    r[%r] = r.get(%r, 0) + %.12g * np.einsum(%r, %s, optimize=True)' % (lhs, lhs, coeff, expr, args))
        out.append('    return r')
        out.append('')
    return '\n'.join(out) + '\n'


if __name__ == '__main__':
    src = open(sys.argv[1]).read()
    dims = {'c': int(sys.argv[3]), 'a': int(sys.argv[4]), 'v': int(sys.argv[5])}
    tensors = eval(re.search(r'TENSORS = (.*)', src).group(1))
    funcs = parse(src)
    inter, lines = factorize(funcs, dims)
    open(sys.argv[2], 'w').write(emit(inter, lines, tensors))
    nterms = sum(len(t) for t in funcs.values())
    nfinal = sum(len(a) for a in lines.values())
    print('%d terms -> %d intermediates + %d final contractions' % (nterms, len(inter), nfinal))
