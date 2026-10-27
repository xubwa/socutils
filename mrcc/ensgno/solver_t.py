'''Perturbative triples (T) on the converged ensemble-GNO (2,2) (equations of generate_t.py):

    X3 = [H, T]_3 (rank-3 components in the generalized normal order),
    [H0, T3]_3 = -X3   (H0 = F, the generalized Fock matrix of the ensemble, blocks cc, aa, vv, or
                        the Dyall Hamiltonian: F in cc and vv, the core-dressed one-body and the
                        two-body operator within the active spinors),

for all rank-3 blocks (those with active indices and the triple excitations out of the CAS), and two
forms of the correction to H_eff:

    'lagrangian' (default): dH_eff = 1/2 (P (1 + T+) [H, T3] P + h.c.), T+ the de-excitation operator
        of the rank <= 2 amplitudes and [H, T3] its components of rank <= 2: the change of the
        Lagrangian P H_bar P + Lambda R with Lambda = T+ when T3 solves its equation (the Lambda3 term
        vanishes then).  P [H, T3] P is not zero with active indices (third order for the blocks with
        four non-active indices).  For no active orbitals this is E4_T + E5_ST of CCSD(T) (and E5_DT
        with a Fock matrix that is not diagonal).
    'x3': dH_eff = 1/2 (P X3+ T3 P + h.c.), Lambda3 = T3+; for no active orbitals the E4_T energy.
'''
import itertools
from math import factorial
import numpy as np
from socutils.mrcc.ensgno.solver import Blocks
from socutils.mrcc.ensgno.solver_vac import EnsembleVac, _DIIS


def _pref(key):
    nb = len(key) // 2
    p = 1.0
    for part in (key[:nb], key[nb:]):
        for s in set(part):
            p /= factorial(part.count(s))
    return p


class _Space3(EnsembleVac):
    '''Rank-3 bookkeeping (blocks, conversion to the vacuum order, denominators) with extra tensors.'''

    extra = {}

    def _extra(self, tv):
        return self.extra


def triples(h1, eri, ncore, nact, nelecas, vecs, weights, t2, eqs_x3, eqs_f3, eqs_e, eqs_y=None,
            conv_tol=1e-9, max_cycle=200, verbose=True, which='all', zeroth='fock'):
    '''Returns (dH, info): dH the Hermitized correction to H_eff over the CAS determinants (the
    order of solver_vac.EnsembleVac.cas_hamiltonian) in the 'lagrangian' form (the 'x3' form if
    eqs_y is None), info a dict of diagnostics with the Hermitized parts in info['parts']:
    'x3' (P X3+ T3 P), 'p' (P [H, T3] P), 'l1' and 'l2' (P T+ [H, T3] P with the rank-1 and the
    rank-2 amplitudes of T); 'lagrangian' = p + l1 + l2.
    which: 'all' rank-3 blocks, 'external' (3 core or 3 virtual indices: the triple excitations
    out of the CAS) or 'semi' (the others, with active indices on both sides).
    zeroth: 'fock' (eqs_f3 the module of [F, T]) or 'dyall' (eqs_f3 the module of [H_D, T]).'''
    s = _Space3(h1, eri, ncore, nact, nelecas, vecs, weights, eqs_x3, rank=3)
    def external(k):
        return k[:3].count('c') == 3 or k[3:].count('v') == 3
    keys3 = [k for k in s.tkeys if len(k) == 6 and
             (which == 'all' or (which == 'external') == external(k))]
    zero = {k: np.zeros(s.shapes[k], dtype=complex) for k in s.tkeys}
    # X3: rank-3 components of [H, T2]
    t = dict(zero); t.update({k: t2[k] for k in t2})
    rv = eqs_x3.residual(s.f, s.v, s.to_vacuum(t), s.rdm)
    xr = s.antisymmetrize({k: zero[k] + rv.get('r' + k, 0) for k in keys3})
    # zeroth order: the generalized Fock matrix of the ensemble, blocks cc, aa, vv
    a = s.sl['a']
    fvac = s.f.full.T
    vfull = s.v.full
    fgam = fvac + np.einsum('rvpu,uv->pr', vfull[:, a][:, :, :, a], s.Gam[1])
    F0 = np.zeros_like(fgam)
    for sp in 'cav':
        ix = np.ix_(s.sl[sp], s.sl[sp])
        F0[ix] = fgam[ix]
    if zeroth == 'dyall':
        ix = np.ix_(a, a)
        F0[ix] = fvac[ix]
        s.extra = {'F': Blocks(F0.T.copy(), s.sl), 'W': s.v}
    else:
        s.extra = {'F': Blocks(F0.T.copy(), s.sl)}
    d = s.denominators()
    pack = lambda x: np.concatenate([x[k].ravel() for k in keys3])
    def unpack(vec):
        out, off = {}, 0
        for k in keys3:
            m = int(np.prod(s.shapes[k]))
            out[k] = vec[off:off + m].reshape(s.shapes[k]); off += m
        return out
    def residual(t3):
        full = dict(zero); full.update(t3)
        rf = eqs_f3.residual(s.f, s.v, s.to_vacuum(full), s.rdm, **s.extra)
        return s.antisymmetrize({k: zero[k] + rf.get('r' + k, 0) + xr[k] for k in keys3})
    t3 = {k: zero[k].copy() for k in keys3}
    adiis = _DIIS(8)
    converged = False
    for it in range(max_cycle):
        r = residual(t3)
        rmax = np.abs(pack(r)).max()
        if verbose:
            print('(T) cycle %3d  max|r| %.3e' % (it + 1, rmax), flush=True)
        if rmax < conv_tol:
            converged = True
            break
        # the same Jacobi step as EnsembleVac.kernel (the Jacobian of [F, T] is about -d)
        st = pack({k: np.where(np.isfinite(r[k] / d[k]), r[k] / d[k], 0) for k in keys3})
        t3 = unpack(adiis.update(pack(t3) + st, st))
    herm = lambda m: 0.5 * (m + m.conj().T)
    def dagger(tv):
        out = {}
        for k, v in tv.items():
            nb = len(k) // 2
            out[k[nb:] + k[:nb]] = np.conj(v).transpose(list(range(nb, 2 * nb)) + list(range(nb)))
        return out
    def heff(eqs, l, amps):
        s.eqs = eqs
        s.extra = {} if l is None else {'l': l}
        full = dict(zero); full.update(amps)
        H, dets = s.cas_hamiltonian(full)
        return H - s.E_vac * np.eye(len(dets))
    # L = X3+ in the vacuum order (X3 as an operator: amplitudes x = raw component / prefactor)
    dx = heff(eqs_e, dagger(s.to_vacuum({**zero, **{k: xr[k] / _pref(k) for k in keys3}})), t3)
    parts = {'x3': herm(dx)}
    info = dict(converged=converged, cycles=it + 1, nonhermiticity=np.abs(dx - dx.conj().T).max(),
                t3max=max((np.abs(t3[k]).max() for k in keys3 if t3[k].size), default=0.0))
    if eqs_y is None:
        info['parts'] = parts
        return parts['x3'], info
    # P [H, T3] P and the components of [H, T3] of rank <= 2 (as an operator)
    parts['p'] = herm(heff(eqs_y, None, t3))
    keys2 = [k for k in s.tkeys if len(k) <= 4]
    full = dict(zero); full.update(t3)
    rv = eqs_y.residual(s.f, s.v, s.to_vacuum(full), s.rdm)
    yr = s.antisymmetrize({k: zero[k] + rv.get('r' + k, 0) for k in keys2})
    y = {k: yr[k] / _pref(k) for k in keys2}
    for n, name in ((2, 'l1'), (4, 'l2')):
        tn = dict(zero); tn.update({k: t2[k] for k in t2 if len(k) == n})
        parts[name] = herm(heff(eqs_e, dagger(s.to_vacuum(tn)), y))
    parts['lagrangian'] = parts['p'] + parts['l1'] + parts['l2']
    info['parts'] = parts
    return parts['lagrangian'], info
