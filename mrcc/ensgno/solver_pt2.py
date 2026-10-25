'''Second-order truncation of the ensemble-GNO MRCC (equations of generate_pt2.py).

Same arguments as solver_vac.EnsembleVac (rank 2) and h0 = 'fock' or 'dyall', which must match
the module: the first-order amplitudes solve linear equations (kernel), the effective
Hamiltonian in the CAS is P Hbar(2) P (cas_hamiltonian, cas_energies).  The tensors besides
f, v, t: F, the generalized Fock matrix of the ensemble without its off-diagonal blocks (cc, aa,
vv; the module of 'dyall' uses cc and vv only), and u, the amplitudes of T+ (vacuum order),
u[up + lo] = t[lo + up]* with the two index groups swapped.
'''
import numpy as np
from socutils.mrcc.ensgno.solver import Blocks
from socutils.mrcc.ensgno.solver_vac import EnsembleVac


class EnsemblePT2(EnsembleVac):

    def __init__(self, h1, eri, ncore, nact, nelecas, vecs, weights, eqs, h0='fock'):
        super().__init__(h1, eri, ncore, nact, nelecas, vecs, weights, eqs, rank=2)
        assert h0 in ('fock', 'dyall')
        self.h0 = h0
        a = self.sl['a']
        fvac = self.f.full.T
        vfull = self.v.full                       # vfull[r, s, p, q] = <pq||rs>
        # generalized Fock of the ensemble: F_pr = f(vac)_pr + sum_uv <pu||rv> Gamma1[u, v]
        fgam = fvac + np.einsum('rvpu,uv->pr', vfull[:, a][:, :, :, a], self.Gam[1])
        F0 = np.zeros_like(fgam)
        for s in 'cav':
            ix = np.ix_(self.sl[s], self.sl[s])
            F0[ix] = fgam[ix]
        self.fgam = fgam
        self.F0 = Blocks(F0.T.copy(), self.sl)

    def _extra(self, tv):
        u = {}
        for k, x in tv.items():
            nb = len(k) // 2
            u[k[nb:] + k[:nb]] = np.conj(x).transpose(list(range(nb, 2 * nb)) + list(range(nb)))
        return {'F': self.F0, 'u': u}


class EnsemblePT2P(EnsemblePT2):
    '''Dyall zeroth order, first-order equations projected on the ensemble (generate_pt2p.py):
    eqs_res the module of the projected residual, eqs the module of the effective Hamiltonian
    (mpt2dyall_nh or mpt2dyall_herm).  The equations are linear; kernel solves them with GMRES,
    preconditioned by the orbital-energy denominators scaled block by block to the residual.'''

    def __init__(self, h1, eri, ncore, nact, nelecas, vecs, weights, eqs, eqs_res):
        super().__init__(h1, eri, ncore, nact, nelecas, vecs, weights, eqs, h0='dyall')
        self.eqs_res = eqs_res

    def residual(self, t):
        tv = self.to_vacuum(t)
        rv = self.eqs_res.residual(self.f, self.v, tv, self.rdm, **self._extra(tv))
        return {k: np.zeros(self.shapes[k], dtype=complex) + rv.get('r' + k, 0) for k in self.tkeys}

    def kernel(self, t=None, conv_tol=1e-9, max_cycle=500, verbose=True, callback=None):
        from scipy.sparse.linalg import gmres, LinearOperator
        keys, shapes = self.tkeys, self.shapes
        sizes = [int(np.prod(shapes[k])) for k in keys]
        def pack(x):
            return np.concatenate([x[k].ravel() for k in keys])
        def unpack(vec):
            out, off = {}, 0
            for k, m in zip(keys, sizes):
                out[k] = vec[off:off + m].reshape(shapes[k]); off += m
            return out
        zero = {k: np.zeros(shapes[k], dtype=complex) for k in keys}
        b = pack(self.antisymmetrize(self.residual(zero)))
        def jac(x):
            return pack(self.antisymmetrize(self.residual(self.antisymmetrize(unpack(x))))) - b
        # block scales of the denominators: one probe per block
        d = self.denominators()
        rng = np.random.default_rng(1)
        dvec = []
        for k, m in zip(keys, sizes):
            x = {kk: np.zeros(shapes[kk], dtype=complex) for kk in keys}
            x[k] = rng.normal(size=shapes[k]) + 0j
            x = self.antisymmetrize(x)
            y = unpack(jac(pack(x)))[k]
            dx = d[k] * x[k]
            sc = np.vdot(dx, y).real / max(np.vdot(dx, dx).real, 1e-300)
            dvec.append((sc * d[k]).ravel())
        dvec = np.concatenate(dvec)
        dvec[np.abs(dvec) < 1e-8] = 1.0
        n = len(b)
        A = LinearOperator((n, n), matvec=jac, dtype=complex)
        Minv = LinearOperator((n, n), matvec=lambda x: x / dvec, dtype=complex)
        it = [0]
        def cb(res):
            it[0] += 1
        x, info = gmres(A, -b, M=Minv, rtol=conv_tol, atol=0, restart=100, maxiter=max_cycle, callback=cb,
                        callback_type='pr_norm')
        t = self.antisymmetrize(unpack(x))
        rmax = np.abs(jac(pack(t)) + b).max()
        self.converged = info == 0
        if verbose:
            print('GMRES: info %d, %d iterations, max|r| %.2e' % (info, it[0], rmax), flush=True)
        self.t = t
        return t
