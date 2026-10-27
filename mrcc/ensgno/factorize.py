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


EXHAUSTIVE = False     # True: per-term exhaustive order (fewest operations); measured slower
                       # on O2 DZ (3,2) than the greedy choice, which shares more intermediates
SHARE_MAX = 1e9        # bytes (complex128 at the dimensions given): larger intermediates are not
                       # shared between terms but computed for their one use and released, so that
                       # they are never alive together (O2 DZ (3,3): 2.8 TB of shared ones otherwise)


def _greedy_pair(ops, out, space, dims, limit):
    '''Prefer results no larger than `limit` (the largest raw operand or the result of the
    term: the (3,3) terms otherwise build 8- and 10-index intermediates of 35 - 60 GB on O2 DZ),
    then pairs that share an index; among them the fewest operations (product of the
    dimensions of all their indices), then the smallest result; an outer product only when
    nothing else is left.'''
    best = None
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            si, sj = ops[i][1], ops[j][1]
            rest = ''.join(s for k, (_, s) in enumerate(ops) if k not in (i, j)) + out
            union = set(si) | set(sj)
            flops = 1
            for c in union:
                flops *= dims[space[c]]
            size = 1
            for c in union:
                if c in rest:
                    size *= dims[space[c]]
            score = (size > limit, 0 if set(si) & set(sj) else 1, flops, size)
            if best is None or score < best[0]:
                best = (score, i, j)
    return best[1], best[2]


def _greedy_sequence(ops, out, space, dims, limit):
    '''The greedy pairwise sequence of _greedy_pair and the size of its largest intermediate.'''
    cur, seq, peak = [s for _, s in ops], [], 0
    while len(cur) > 2:
        i, j = _greedy_pair([(None, x) for x in cur], out, space, dims, limit)
        rest = ''.join(x for k, x in enumerate(cur) if k not in (i, j)) + out
        kept = ''.join(sorted(c for c in set(cur[i]) | set(cur[j]) if c in rest))
        peak = max(peak, int(np.prod([dims[space[c]] for c in kept])))
        cur = [x for k, x in enumerate(cur) if k not in (i, j)] + [kept]
        seq.append((i, j))
    return seq, peak


def _best_sequence(subs, out, space, dims, peak_first=False):
    '''Pairwise contraction sequence [(i, j), ...] (indices into the current operand list, the
    contracted pair replaced by its result at the end) with the fewest operations, or with
    peak_first the smallest largest intermediate (then the fewest operations).'''
    def size(idx):
        n = 1
        for c in idx:
            n *= dims[space[c]]
        return n
    best = [None]
    def rec(cur, seq, flops, peak):
        if best[0] is not None and ((peak, flops) if peak_first else (flops,)) > \
                ((best[0][1], best[0][0]) if peak_first else (best[0][0],)):
            return
        if len(cur) <= 2:
            last = size(set(cur[0]) | set(cur[1])) if len(cur) == 2 else 0
            key = (peak, flops + last) if peak_first else (flops + last, peak)
            if best[0] is None or key < ((best[0][1], best[0][0]) if peak_first else best[0][:2]):
                best[0] = (flops + last, peak, list(seq))
            return
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                rest = ''.join(x for k, x in enumerate(cur) if k not in (i, j)) + out
                union = set(cur[i]) | set(cur[j])
                kept = ''.join(sorted(c for c in union if c in rest))
                nxt = [x for k, x in enumerate(cur) if k not in (i, j)] + [kept]
                rec(nxt, seq + [(i, j)], flops + size(union), max(peak, size(kept)))
    rec(list(subs), [], 0, 0)
    return best[0][2]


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
            # the order of the pairwise contractions: exhaustive over all sequences (at most a
            # few dozen for the 3- and 4-operand terms), fewest total operations, then the
            # smallest largest intermediate
            limit = max(int(np.prod([dims[space[c]] for c in s_])) for _, s_ in ops + [(None, out)])
            if EXHAUSTIVE and len(ops) > 2:
                plan = _best_sequence([s_ for _, s_ in ops], out, space, dims)
            else:
                # greedy; where it has to exceed the limit, the sequence with the smallest
                # largest intermediate (a term of four or five operands: a few hundred sequences)
                plan, peak = _greedy_sequence(ops, out, space, dims, limit)
                if peak > limit:
                    plan = _best_sequence([s_ for _, s_ in ops], out, space, dims, peak_first=True)
            while len(ops) > 2:
                i, j = plan.pop(0)
                rest = ''.join(s for k, (_, s) in enumerate(ops) if k not in (i, j)) + out
                pair_idx = set(ops[i][1]) | set(ops[j][1])
                kept = ''.join(sorted(c for c in pair_idx if c in rest))
                (cops, cout), back = canonical([ops[i], ops[j]], kept)
                sp = ''.join(space[back[c]] for c in cout)
                key = (cops, cout)
                if 16 * np.prod([dims[x] for x in sp]) > SHARE_MAX:
                    key = (cops, cout, len(inter))      # not shared
                if key not in inter:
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


def _group(acc):
    '''Sum before contracting: final contractions that share one operand (and the target block,
    output order and index pattern) are merged into one contraction of that operand with the
    weighted sum of the others; single-operand terms with the same target and pattern are
    summed.  Yields (kind, lhs, out, fixed operand, varying subs, [(key, coeff)]).'''
    entries = [(lhs, cops, out, c) for (lhs, cops, out), c in acc.items() if c != 0]
    singles = collections.defaultdict(list)
    pairs = []
    for lhs, cops, out, c in entries:
        if len(cops) == 1:
            singles[(lhs, out, cops[0][1])].append((cops[0][0], c))
        else:
            pairs.append((lhs, cops, out, c))
    gkey = lambda e, i: (e[0], e[2], e[1][i], e[1][1 - i][1])
    cnt = collections.Counter()
    for e in pairs:
        cnt[gkey(e, 0)] += 1
        cnt[gkey(e, 1)] += 1
    groups = collections.defaultdict(list)
    for e in pairs:
        k0, k1 = gkey(e, 0), gkey(e, 1)
        k, i = (k0, 0) if cnt[k0] >= cnt[k1] else (k1, 1)
        groups[k].append((e[1][1 - i][0], e[3]))
    for (lhs, out, subs), members in singles.items():
        yield 1, lhs, out, None, subs, members
    for (lhs, out, fixed, var_subs), members in groups.items():
        yield 2, lhs, out, fixed, var_subs, members


_LC_SRC = """
def _lc(*cx):
    # c0 x0 + c1 x1 + .. with one new array (an expression would hold two temporaries of the
    # full size besides the result), the further terms added in slices of the first axis
    out = np.multiply(cx[0], cx[1])
    for c, x in zip(cx[2::2], cx[3::2]):
        for i in range(out.shape[0]):
            out[i] += c * x[i]
    return out


def _es(expr, a, b, limit=2 ** 31):
    # np.einsum of two operands; a second operand above limit elements is cut along its first
    # index that stays in the output (einsum would otherwise copy it whole into the order of
    # its matrix product)
    ins, out = expr.split('->')
    sa, sb = ins.split(',')
    cut = [k for k, x in enumerate(sb) if x in out and x not in sa]
    if b.size <= limit or not cut:
        return np.einsum(expr, a, b, optimize=True)
    k = cut[0]
    pos = out.index(sb[k])
    step = max(1, int(b.shape[k] * limit / b.size))
    res = None
    for i0 in range(0, b.shape[k], step):
        part = np.einsum(expr, a, b[(slice(None),) * k + (slice(i0, i0 + step),)], optimize=True)
        if res is None:
            shape = list(part.shape)
            shape[pos] = b.shape[k]
            res = np.empty(shape, dtype=np.result_type(a, b))
        res[(slice(None),) * pos + (slice(i0, i0 + step),)] = part
    return res

"""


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
    # intermediates computed on first use and released after their last use (reference
    # counts of the function, USES_*)
    def __init__(self, env, uses):
        super().__init__()
        self.env = env
        self.left = dict(uses)
    def get_operand(self, key):
        if key.startswith('I'):
            return self[key]
        return eval(key, {}, self.env)
    def __missing__(self, key):
        expr, ops = INTER[key]
        val = np.einsum(expr, *[self.get_operand(k) for k in ops], optimize=True)
        self[key] = val
        self.release([k for k in ops if k.startswith('I')])
        return val
    def release(self, keys):
        for k in keys:
            self.left[k] -= 1
            if self.left[k] == 0:
                self.pop(k, None)


''' + _LC_SRC)
    deps = {name: [k for k, _ in cops if k.startswith('I')] for name, cops, _, _ in inter.values()}
    for fn, acc in lines.items():
        groups = list(_group(acc))
        uses = collections.Counter()
        need = set()
        for kind, lhs, outsubs, fixed, var_subs, members in groups:
            for k in ([fixed[0]] if fixed else []) + [k for k, _ in members]:
                if k.startswith('I'):
                    uses[k] += 1
                    need.add(k)
        stack = list(need)
        while stack:                      # intermediates needed through dependencies
            k = stack.pop()
            for d in deps[k]:
                uses[d] += 1
                if d not in need:
                    need.add(d)
                    stack.append(d)
        out.append('USES_%s = %r' % (fn, dict(uses)))
        out.append('def %s(f, v, t, rdm, **extra):' % fn)
        out.append('    env = dict(f=f, v=v, t=t, gamma1=rdm.get("gamma1"), eta1=rdm.get("eta1"),')
        out.append('               lambda2=rdm.get("lambda2"), lambda3=rdm.get("lambda3"), lambda4=rdm.get("lambda4"),')
        out.append('               lambda5=rdm.get("lambda5"), Gamma1=rdm.get("Gamma1"), Gamma2=rdm.get("Gamma2"),')
        out.append('               Gamma3=rdm.get("Gamma3"))')
        out.append('    env.update(extra)       # further tensors (zeroth-order Hamiltonian, T+, ..)')
        out.append('    X = _Lazy(env, USES_%s)' % fn)
        out.append('    r = {}')
        for kind, lhs, outsubs, fixed, var_subs, members in groups:
            arg = lambda k: ('X[%r]' % k) if k.startswith('I') else ('X.get_operand(%r)' % k)
            used = [k for k in ([fixed[0]] if fixed else []) + [k for k, _ in members] if k.startswith('I')]
            ssum = ' + '.join('%r * %s' % (c, arg(k)) for k, c in members) if len(members) == 1 else \
                '_lc(%s)' % ', '.join('%r, %s' % (c, arg(k)) for k, c in members)
            if kind == 1:
                out.append('    r[%r] = r.get(%r, 0) + np.einsum(%r, %s)' % (lhs, lhs, var_subs + '->' + outsubs, ssum))
            else:
                expr = fixed[1] + ',' + var_subs + '->' + outsubs
                out.append('    r[%r] = r.get(%r, 0) + _es(%r, %s, %s)'
                           % (lhs, lhs, expr, arg(fixed[0]), ssum))
            if used:
                out.append('    X.release(%r)' % used)
        out.append('    return r')
        out.append('')
    return '\n'.join(out) + '\n'


def memory_profile(path, dims, top=8):
    """Check of an emitted module without running it: the size of every intermediate (complex
    128) and the largest live set of intermediates along the evaluation order of _Lazy with
    the USES_ reference counts, for each function.  Returns the report as text."""
    inter, uses, bodies, fn = {}, {}, {}, None
    for line in open(path):
        if line.startswith("    'I"):
            m = re.match(r"    '(I\d+)': \('([^']*)', (\[.*\])\),", line)
            inter[m.group(1)] = (m.group(2), eval(m.group(3)))
        elif line.startswith('USES_'):
            name, val = line.split('=', 1)
            uses[name.strip()[5:]] = eval(val)
        elif line.startswith('def '):
            fn = re.match(r'def (\w+)\(', line).group(1)
            bodies[fn] = []
        elif fn is not None and line.startswith('    '):
            bodies[fn].append(line)
    space, size = {}, {}
    def sp(key):
        if not key.startswith('I'):
            return re.search(r'\["(\w*)"\]', key).group(1)
        if key not in space:
            expr, ops = inter[key]
            ins, out = expr.split('->')
            letter = {}
            for o, s in zip(ops, ins.split(',')):
                letter.update(zip(s, sp(o)))
            space[key] = ''.join(letter[c] for c in out)
            size[key] = 16 * int(np.prod([dims[letter[c]] for c in out]))
        return space[key]
    for k in sorted(inter, key=lambda x: int(x[1:])):     # operands precede their users
        sp(k)
    GB = 1e9
    rep = ['%d intermediates: > 1 GB %d, > 10 GB %d, largest:' % (
        len(size), sum(x > GB for x in size.values()), sum(x > 10 * GB for x in size.values()))]
    for k, x in sorted(size.items(), key=lambda y: -y[1])[:top]:
        rep.append('  %-8s %-10s %8.2f GB  %s' % (k, space[k], x / GB, inter[k][0]))
    for f, body in bodies.items():
        if f not in uses:
            continue
        left, live, cur, peak = dict(uses[f]), {}, [0], [0, []]
        def rel(k):
            left[k] = left.get(k, 0) - 1
            if left[k] == 0 and k in live:
                cur[0] -= live.pop(k)
        def compute(k):
            if k in live:
                return
            ops = [o for o in inter[k][1] if o.startswith('I')]
            for o in ops:
                compute(o)
            live[k] = size[k]
            cur[0] += size[k]
            if cur[0] > peak[0]:
                peak[0], peak[1] = cur[0], sorted(live, key=lambda y: -live[y])[:3]
            for o in ops:
                rel(o)
        for line in body:
            if 'X.release(' in line:
                for k in eval(line.split('X.release(', 1)[1].rsplit(')', 1)[0]):
                    rel(k)
                continue
            for k in re.findall(r"(?:get_operand\(|X\[)'(I\d+)'", line):
                compute(k)
        rep.append('%s: peak live intermediates %.2f GB (largest then: %s)' % (
            f, peak[0] / GB, ', '.join('%s %s %.2f GB' % (k, space[k], size[k] / GB) for k in peak[1])))
    return '\n'.join(rep)


def rewrite_sums(path):
    """An emitted module from before _lc and _es: the sums of operands written as expressions replaced
    by _lc calls, the einsums of two operands of the final lines by _es, the helpers added; the file
    is replaced atomically.  Returns the number of lines changed."""
    import os
    src = open(path).read()
    if 'def _es(' in src:
        return 0
    if 'def _lc(' in src:
        a = src.index('\ndef _lc(')
        b = src.index('\nUSES_', a)
        src = src[:a] + src[b:]
    src = src.replace('\n\nUSES_', '\n\n' + _LC_SRC + '\nUSES_', 1)
    src, n0 = re.subn(r"\+ np\.einsum\(('[^']*,[^']*->[^']*', .*), optimize=True\)$", r"+ _es(\1)", src, flags=re.M)
    term = r"-?[0-9.e+-]+ \* (?:X\['I\d+'\]|X\.get_operand\('[^']*'\))"
    terms = r"%s(?: \+ %s)+" % (term, term)
    def lc(text):
        return '_lc(%s)' % ', '.join(x.replace(' * ', ', ', 1) for x in text.split(' + '))
    src, n1 = re.subn(r"\((%s)\)" % terms, lambda m: lc(m.group(1)), src)
    src, n2 = re.subn(r"(np\.einsum\('[^']*', )(%s)\)" % terms, lambda m: m.group(1) + lc(m.group(2)) + ')', src)
    tmp = path + '.tmp'
    open(tmp, 'w').write(src)
    os.replace(tmp, path)
    return n0 + n1 + n2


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

