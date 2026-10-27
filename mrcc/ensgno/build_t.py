'''generate_t.py -> fold -> factorize, the three modules of the (T) correction:
eqs_t_x3_fact.py (residual: rank-3 components of [H, T2]), eqs_t_f3_fact.py (residual: [F, T]), eqs_t_d3_fact.py (residual: [H_D, T]),
eqs_t_e_fact.py (heff: P L T P), eqs_t_y_fact.py (heff and residual of rank <= 2: [H, T3]), with the
memory check of each.
python build_t.py NC NA NV NPROC'''
import sys, os, subprocess, time, re
from socutils.mrcc.ensgno.solver_vac import fold_terms
from socutils.mrcc.ensgno import factorize as F
NC, NA, NV, NP = [int(x) for x in sys.argv[1:5]]
here = os.path.dirname(os.path.abspath(__file__))
stem = os.path.join(here, 'terms_t')
t0 = time.time()
PARTS = ('x3', 'f3', 'd3', 'e', 'y')
missing = [p for p in PARTS if not os.path.exists('%s_%s.tsv' % (stem, p))]
if missing:
    subprocess.check_call([sys.executable, os.path.join(here, 'generate_t.py'), stem, str(NP), ','.join(missing)])
dims = {'c': NC, 'a': NA, 'v': NV}
for part in PARTS:
    if os.path.exists(os.path.join(here, 'eqs_t_%s_fact.py' % part)):
        continue
    src = fold_terms('%s_%s.tsv' % (stem, part), 3, 2)
    funcs = F.parse(src)
    inter, lines = F.factorize(funcs, dims)
    out = os.path.join(here, 'eqs_t_%s_fact.py' % part)
    open(out, 'w').write(F.emit(inter, lines, ['Gamma1', 'Gamma2']))
    print('%s: %d folded terms -> %d intermediates, %.0f s -> %s' % (
        part, sum(len(t) for t in funcs.values()), len(inter), time.time() - t0, out), flush=True)
    print(F.memory_profile(out, dims, top=3), flush=True)
