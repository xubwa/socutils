'''generate_vac.py -> fold the RDM conversion into the terms -> factorize, for one (rank, m):
python build_eqs.py M RANK NC NA NV NPROC   ->  eqs_vac_m{M}_r{RANK}_fact.py (+ the .tsv terms), then the
(M not a number, e.g. pt2fock_herm: the terms file terms_vac_m{M}_r{RANK}.tsv must exist, see
generate_pt2.py)
memory check of the emitted module (largest intermediates, peak live set; factorize.memory_profile)'''
import sys, os, subprocess, time
from socutils.mrcc.ensgno.solver_vac import fold_terms
from socutils.mrcc.ensgno import factorize as F
import re
M = sys.argv[1]
R, NC, NA, NV, NP = [int(x) for x in sys.argv[2:7]]
here = os.path.dirname(os.path.abspath(__file__))
tsv = os.path.join(here, 'terms_vac_m%s_r%d.tsv' % (M, R))
t0 = time.time()
if not os.path.exists(tsv):
    subprocess.check_call([sys.executable, os.path.join(here, 'generate_vac.py'), str(M), str(R), tsv, str(NP)])
src = fold_terms(tsv, R, 2)
funcs = F.parse(src)
inter, lines = F.factorize(funcs, {'c': NC, 'a': NA, 'v': NV})
out = os.path.join(here, 'eqs_vac_m%s_r%d_fact.py' % (M, R))
tensors = eval(re.search(r'TENSORS = (.*)', src).group(1))
open(out, 'w').write(F.emit(inter, lines, tensors))
nterms = sum(len(t) for t in funcs.values())
print('(%d,%s): %d folded terms -> %d intermediates + %d final contractions, %.0f s -> %s'
      % (R, M, nterms, len(inter), sum(len(a) for a in lines.values()), time.time() - t0, out), flush=True)
print(F.memory_profile(out, {'c': NC, 'a': NA, 'v': NV}), flush=True)
