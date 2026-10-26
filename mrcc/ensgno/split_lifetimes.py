'''Shorten the lifetimes of shared intermediates in an emitted module (factorize.emit).

_Lazy keeps an intermediate from its first to its last use; a shared intermediate used by final
contractions far apart in the evaluation order stays alive in between, and thousands of them
together set the peak memory (O2 DZ (3,3): 1.7 TB).  Here the uses of every intermediate are
split into clusters, consecutive uses at most WINDOW final contractions apart; each cluster gets
its own copy (computed at its first use, released after its last), at the price of recomputing
it.  Parents first: the uses of an intermediate are the final contractions that name it and the
evaluations of the copies of its parents, so the dependencies are split consistently.  Only the
function residual is rewritten; the copies get new names I<n> after the last one.

python split_lifetimes.py IN.py OUT.py WINDOW NC NA NV
prints the peak live memory (factorize.memory_profile) and the operation count before and after.
'''
import re
import sys
import collections
import numpy as np

INTER_LINE = re.compile(r"    '(I\d+)': \('([^']*)', (\[.*\])\),")
REF = re.compile(r"X\['(I\d+)'\]")


def read(path):
    head, inter, tail_lines = [], collections.OrderedDict(), []
    funcs = collections.OrderedDict()           # name -> (uses line index, body lines)
    lines = open(path).read().split('\n')
    i = 0
    while not lines[i].startswith('INTER = {'):
        head.append(lines[i]); i += 1
    i += 1
    while lines[i] != '}':
        m = INTER_LINE.match(lines[i])
        inter[m.group(1)] = (m.group(2), eval(m.group(3)))
        i += 1
    i += 1
    rest = lines[i:]
    return head, inter, rest


def flops(expr, ops, space, dims):
    ins = expr.split('->')[0].split(',')
    letter = {}
    for o, s in zip(ops, ins):
        letter.update(zip(s, space_of(o, space)))
    return int(np.prod([dims[letter[c]] for c in set(''.join(ins))]))


def space_of(key, space):
    if key.startswith('I'):
        return space[key]
    return re.search(r'\["(\w*)"\]', key).group(1)


def spaces(inter):
    space = {}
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
        return space[key]
    for k in sorted(inter, key=lambda x: int(x[1:])):
        sp(k)
    return space


def split(inter, body, window):
    '''body: the lines of residual after its header.  Returns (new inter entries, new body,
    new USES dict, evaluations before and after as {name: count}).'''
    finals = [i for i, l in enumerate(body) if REF.search(l) and 'X.release' not in l]
    pos_of_line = {li: p for p, li in enumerate(finals)}
    direct = collections.defaultdict(list)
    for p, li in enumerate(finals):
        for k in set(REF.findall(body[li])):
            direct[k].append(p)
    deps = {k: [o for o in ops if o.startswith('I')] for k, (_, ops) in inter.items()}
    # every intermediate reached from residual
    reach, stack = set(direct), list(direct)
    while stack:
        k = stack.pop()
        for d in deps[k]:
            if d not in reach:
                reach.add(d); stack.append(d)
    order = sorted(reach, key=lambda x: -int(x[1:]))           # parents before their operands
    nxt = max(int(k[1:]) for k in inter) + 1
    need = collections.defaultdict(list)       # intermediate -> positions where a copy is needed
    for k, ps in direct.items():
        need[k] += ps
    copies = {}                                # intermediate -> [(first, last, name)]
    for k in order:
        ps = sorted(need[k])
        clusters = [[ps[0]]]
        for p in ps[1:]:
            if p - clusters[-1][-1] > window:
                clusters.append([p])
            else:
                clusters[-1].append(p)
        out = []
        for j, c in enumerate(clusters):
            if j == 0:
                name = k
            else:
                name = 'I%d' % nxt; nxt += 1
            out.append((c[0], c[-1], name))
            for d in deps[k]:
                need[d].append(c[0])           # the copy is evaluated at its first use
        copies[k] = out

    def copy_at(k, p):
        for first, last, name in copies[k]:
            if first <= p <= last:
                return name
        raise RuntimeError('no copy of %s at %d' % (k, p))

    new_inter = {}
    uses = collections.Counter()
    for k in order:
        expr, ops = inter[k]
        for first, last, name in copies[k]:
            new_ops = [copy_at(o, first) if o.startswith('I') else o for o in ops]
            new_inter[name] = (expr, new_ops)
            for o in new_ops:
                if o.startswith('I'):
                    uses[o] += 1
    new_body = list(body)
    for li in finals:
        p = pos_of_line[li]
        names = {k: copy_at(k, p) for k in set(REF.findall(body[li]))}
        new_body[li] = REF.sub(lambda m: "X['%s']" % names[m.group(1)], body[li])
        for k, n in names.items():
            uses[n] += 1
        # the release that follows
        r = li + 1
        if r < len(body) and 'X.release(' in body[r]:
            keys = eval(body[r].split('X.release(', 1)[1].rsplit(')', 1)[0])
            new_body[r] = '    X.release(%r)' % [names[k] for k in keys]
    before = {k: 1 for k in reach}
    after = {n: 1 for k in order for _, _, n in copies[k]}
    return new_inter, new_body, dict(uses), copies, before, after


def main():
    src, dst, window = sys.argv[1], sys.argv[2], int(sys.argv[3])
    dims = dict(zip('cav', [int(x) for x in sys.argv[4:7]]))
    head, inter, rest = read(src)
    # locate the residual function and its USES line
    iu = next(i for i, l in enumerate(rest) if l.startswith('USES_residual'))
    idef = next(i for i, l in enumerate(rest) if l.startswith('def residual'))
    iend = next(i for i in range(idef + 1, len(rest)) if rest[i].startswith('    return r'))
    ibody = next(i for i in range(idef, iend) if rest[i].startswith('    r = {}')) + 1
    body = rest[ibody:iend]
    new_inter, new_body, uses, copies, before, after = split(inter, body, window)
    merged = collections.OrderedDict(inter)
    for k, v in new_inter.items():
        merged[k] = v
    out = head + ['INTER = {'] + ['    %r: (%r, %r),' % (k, e, o) for k, (e, o) in merged.items()] + ['}']
    rest = list(rest)
    rest[iu] = 'USES_residual = %r' % uses
    rest[ibody:iend] = new_body
    open(dst, 'w').write('\n'.join(out + rest))
    space = spaces(merged)
    f0 = sum(flops(*inter[k], space, dims) for k in before)
    f1 = sum(flops(*merged[k], space, dims) for k in after)
    split_count = sum(len(c) > 1 for c in copies.values())
    print('window %d: %d of %d intermediates split, %d evaluations (were %d), intermediate '
          'operations x %.2f' % (window, split_count, len(before), len(after), len(before), f1 / f0), flush=True)
    sys.path.insert(0, '/home/xwang405/apps/socutils-git-mkmrcc-env')
    from socutils.mrcc.ensgno import factorize as F
    print(F.memory_profile(dst, dims, top=3), flush=True)


if __name__ == '__main__':
    main()
