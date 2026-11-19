'''
Orbital gradient of the PC-NEVPT2 second-order energy at fixed CI vectors for large
external spaces, real or complex orbitals (the derivation and the references with all
amplitudes in memory are in zmr.reference.orbital_gradient: gradient_general).

The derivatives with respect to the three-index integrals are kept as holomorphic blocks
G_h[P, x, y] (E real, written with v and conj(v); half of the real-orbital derivative);
the full derivative has the block (y, x) = conj(G_h)^T as well, and

    M = X - X^+ + (Fock chains),   X = sum_P conj(B_P) G_P,

dE2 = sum_rq M[r, q] K[r, q] for orbitals C (1 + K), K anti-Hermitian.

For a derivative G[P, a, i] = dE/dB[P, a, i] of the core-virtual block of the three-index
integrals, its part of the gradient sum_P B[P] (G[P] + G[P]^T) is

    T1[r, i] = sum_{P a} B[P, r, a] G[P, a, i]    (any r: through the AO vectors, the
                                                    virtual index of G back-transformed,
                                                    so no B[P, r, a] block is formed)
    T2[r, a] = sum_{P i} B[P, r, i] G[P, a, i]    (B[P, r, i]: cd_pc of the source)

at the cost of one exchange-type build (N_aux N_ao^2 n_core).
'''

import numpy
from pyscf import lib as pyscf_lib


def ao_back(eris, gam, space='v', out_space='c', rows=None):
    '''T1[r, i] = sum_{P x} B[P, r, x] G[P, x, i] for all orbitals r (or the orbitals rows,
    e.g. frozen ones), G[P, x, i] with x in space (back-transformed to the AO basis) and i
    in out_space, from the AO vectors of the factorized source, block by block.'''
    fn = eris.eri_fn
    c_all = fn.components(eris.mo_coeff if rows is None else rows)
    c_x = fn.components(eris.coeff(space))
    nao = fn.nao
    ni = gam.shape[2]
    y = [numpy.zeros((nao, ni), dtype=numpy.result_type(gam, *c_x)) for _ in c_x]
    for p0, p1, packed in fn.loop(nao * ni):
        ao = pyscf_lib.unpack_tril(numpy.asarray(packed))         # (np, nao, nao)
        g = gam[p0:p1]
        for k, cx in enumerate(c_x):
            x = numpy.einsum('mx,Pxi->Pmi', cx, g, optimize=True)  # (np, nao, ni)
            y[k] += numpy.einsum('Pnm,Pmi->ni', ao, x, optimize=True)
    return sum(c.conj().T @ yk for c, yk in zip(c_all, y))


def ccvv(ctx, kramers=True):
    '''(E, D_cc, D_vv, G_h) of ccvv from the native kernel: G_h[P, a, i] = holomorphic
    dE/dB[P, a, i] = -sum_jb conj(t[ij, ab]) B[P, b, j].  With Kramers pairs
    (eris.time_reversal, kramers) the core orbitals j of one member of every pair only, the
    others from time reversal: E twice, D + Theta conj(D) Theta^+, and
    G + Theta_v conj(G) Theta_c^+ (the relation of B itself).'''
    from socutils.zmr.lib import kernels
    from socutils.zmr.uc import classes
    jlist = None
    if kramers and classes.kramers_pairs(ctx) is not None:
        sp = ctx.sp
        tr = ctx.eris.time_reversal
        core = tr.subset(numpy.arange(sp.ncore))
        th_c = core.matrix()
        th_v = tr.subset(numpy.arange(sp.ncore + sp.nact, sp.nmo)).matrix()
        jlist = core.representatives()
    res = kernels.d_ccvv(ctx.eris.cd_block('vc'), ctx.eps_v, ctx.eps_c, jlist=jlist, gamma=True)
    if res is None:
        raise NotImplementedError('needs libzmr')
    e, dcc, dvv, gam = res
    if jlist is not None:
        e = 2 * e
        dcc = dcc + th_c @ dcc.conj() @ th_c.conj().T
        dvv = dvv + th_v @ dvv.conj() @ th_v.conj().T
        gam = gam + numpy.einsum('ab,Lbj,ij->Lai', th_v, gam.conj(), th_c.conj(), optimize=True)
    # dcc.T: zmr.uc.density.ccvv; the kernel's gamma is twice the holomorphic derivative
    return e, dcc.T, dvv, 0.5 * gam


# ----------------------------------------------------------------------
# all classes

def _b_all(eris, space):
    '''B[P, r, x] for all orbitals r and x in the core or active space.'''
    return eris.cd_pc if space == 'c' else eris.cd_pa


def _t_block(eris, space, gm, rows=None):
    '''T[r, q] = sum_{P, s in space} B[P, r, s] gm[P, s, q] for all orbitals r, or for
    the orbitals rows (coefficients) outside the correlated space.'''
    if space == 'v':
        return ao_back(eris, gm, 'v', rows=rows)
    if rows is None:
        b = _b_all(eris, space)
    else:
        cx = eris.coeff(space)
        b = numpy.asarray(eris.eri_fn.pair(rows, cx)).reshape(-1, rows.shape[1], cx.shape[1])
    return numpy.einsum('Prs,Psq->rq', b, gm, optimize=True)


def explicit_c(eris, gam, x, y, frozen=None):
    '''X = sum_P conj(B_P) G_P for the holomorphic block G_h = gam[P, x, y] and its
    conjugate block (y, x): X[:, y] = conj(T_x(conj(G_h))), X[:, x] = conj(T_y(G_h^T)).
    For real orbitals explicit_block(gam).  frozen: coefficients of orbitals outside the
    correlated space (frozen core), whose rows are put first ((nf + n, n)).'''
    sp = eris.spaces
    n = sp.nmo
    nf = 0 if frozen is None else frozen.shape[1]
    out = numpy.zeros((nf + n, n), dtype=numpy.complex128)
    gam = numpy.asarray(gam)
    gc = numpy.ascontiguousarray(gam.conj())
    gt = numpy.ascontiguousarray(gam.transpose(0, 2, 1))
    out[nf:, sp.slice(y)] += _t_block(eris, x, gc).conj()
    out[nf:, sp.slice(x)] += _t_block(eris, y, gt).conj()
    if nf:
        out[:nf, sp.slice(y)] += _t_block(eris, x, gc, rows=frozen).conj()
        out[:nf, sp.slice(x)] += _t_block(eris, y, gt, rows=frozen).conj()
    return out


def _add(gams, key, value):
    gams[key] = gams[key] + value if key in gams else value


def gammas_from_antisym(eris, labels, a, gams):
    '''The three-index derivative blocks of dE/d<pr||qs> = A[p, r, q, s] (labels p, r, q, s;
    <pr||qs> = (pq|rs) - (ps|rq)), added to gams {(x, y): G[P, x, y]}.'''
    lp, lr, lq, ls = labels
    b = eris.cd_block
    # (pq|rs) with dE/d(pq|rs) = A[p, r, q, s]
    _add(gams, (lp, lq), numpy.einsum('prqs,Prs->Ppq', a, b(lr + ls), optimize=True))
    _add(gams, (lr, ls), numpy.einsum('prqs,Ppq->Prs', a, b(lp + lq), optimize=True))
    # (ps|rq) with dE/d(ps|rq) = -A[p, r, q, s]
    _add(gams, (lp, ls), -numpy.einsum('prqs,Prq->Pps', a, b(lr + lq), optimize=True))
    _add(gams, (lr, lq), -numpy.einsum('prqs,Pps->Prq', a, b(lp + ls), optimize=True))


def _pairs(v, delta, mu, tts, s, rhos):
    '''(c, l, r) of zmr.uc.density.pair_amplitudes with u^J = v t^J^T by BLAS (tts[J] =
    t[J]^T), the targets rhos (L, J, J): c (J, e, k), l and r (L, J, e, k).'''
    from socutils.zmr.lib import linalg as la
    u = numpy.array([la.gemm(v, tj) for tj in tts])
    d = delta[None, :, None] + mu[None, None, :] - s[:, None, None]
    c = u / d
    if len(tts) == 1:
        w = rhos[:, 0, 0][:, None, None, None]
        return c, u[None] * (w.conj() / d[None]), w * c[None]
    l = numpy.tensordot(rhos.conj(), u, axes=(1, 0)) / d[None]
    return c, l, numpy.tensordot(rhos, c, axes=(2, 0))


def _herm(x):
    return 0.5 * (x + x.conj().T)


def _external_pass(name, pt, ctx, gams, state, max_memory, rho):
    '''One pass over cavv (segments of b) or ccav (segments of j): the density blocks,
    dE/dB into gams (cavv: dE/d(ai|bt) = -W[a, i, b, t], W = -sum_J (l^J + r^J) t^J, all
    a != b, into (v, c) and (v, a); ccav: dE/d(ai|tj) = W[a, i, j, t], all i != j, into
    (v, c) and (a, c)), the active part (b, g, traces) and the accumulated Q matrices of
    the CI gradient (zmr.reference.ci_gradient.QAccumulator).  rho: the target
    sum_IJ rho_IJ h2_IJ (zmr.uc.density.model_spaces); rho (L, J, J): every target at once
    (the integrals and the amplitudes of the states once), gams a list of L dicts.
    Returns ([(blocks, b, g, traces)] per target, acc).'''
    from socutils.zmr.lib import linalg as la
    from socutils.zmr.reference import ci_gradient as cg
    from socutils.zmr.uc import classes, density
    pclass = classes.CLASS_BY_NAME[name]
    b, mu, t, s, rho_, states = density.model_spaces(pt, pclass, state, rho)
    rhos, _ = density.stack_levels(rho_)
    nl, nj = len(rhos), len(states)
    sp = ctx.sp
    nc, na, nv = sp.ncore, sp.nact, sp.nvirt
    nk = len(mu)
    ev, ec = numpy.asarray(ctx.eps_v), numpy.asarray(ctx.eps_c)
    bvc = numpy.ascontiguousarray(ctx.eris.cd_block('vc'))      # (P, a, i)
    other = 'va' if name == 'cavv' else 'ac'
    bx = numpy.ascontiguousarray(ctx.eris.cd_block(other))      # (P, b, t) or (P, t, j)
    naux = bvc.shape[0]
    left = bvc.reshape(naux, nv * nc)
    right = bx.reshape(naux, -1)
    tts = [numpy.ascontiguousarray(tj.T) for tj in t]
    acc = cg.QAccumulator(pt, pclass, t, s, rho_, states)
    c16 = numpy.complex128
    gj = numpy.zeros((nl, nj, nk, nk), dtype=c16)
    g_vc = numpy.zeros((nl, naux, nv, nc), dtype=c16)
    g_x = numpy.zeros((nl,) + bx.shape, dtype=c16)
    dcc = numpy.zeros((nl, nc, nc), dtype=c16)
    dvv = numpy.zeros((nl, nv, nv), dtype=c16)
    nseg = nv if name == 'cavv' else nc
    # the cavv labels (a, i, b) with all a != b (1/2 each), ccav (a, i, j) all i != j
    fvv, fcc = (1.0, 0.5) if name == 'cavv' else (0.5, 1.0)
    for p0, p1 in density._segments(nseg, nv * nc * max(na, (2 * nl * nj + nj + 1) * nk),
                                    max_memory):
        npart = p1 - p0
        if name == 'cavv':
            bseg = numpy.ascontiguousarray(bx[:, p0:p1]).reshape(naux, npart * na)
            m1 = la.gemm(left, bseg, 'T', 'N').reshape(nv, nc, npart, na)
            m2 = la.gemm(numpy.ascontiguousarray(bvc[:, p0:p1]).reshape(naux, npart * nc),
                         right, 'T', 'N').reshape(npart, nc, nv, na)
            v = numpy.ascontiguousarray(m2.transpose(2, 1, 0, 3) - m1).reshape(-1, na)
            delta = (ev[:, None, None] - ec[None, :, None] + ev[None, None, p0:p1]).reshape(-1)
            sign = 1.0                                               # dE/d(ai|bt) = -W
        else:
            bseg = numpy.ascontiguousarray(bx[:, :, p0:p1])         # (P, t, j)
            m1 = la.gemm(left, bseg.reshape(naux, na * npart), 'T', 'N').reshape(nv, nc, na, npart)
            m2 = la.gemm(numpy.ascontiguousarray(bvc[:, :, p0:p1]).reshape(naux, nv * npart),
                         right, 'T', 'N').reshape(nv, npart, na, nc)
            v = numpy.ascontiguousarray(m1.transpose(0, 1, 3, 2) - m2.transpose(0, 3, 1, 2)
                                        ).reshape(-1, na)            # (a i j, t)
            delta = (ev[:, None, None] - ec[None, :, None] - ec[None, None, p0:p1]).reshape(-1)
            sign = -1.0                                              # dE/d(ai|tj) = W
        del m1, m2
        c, l, r = _pairs(v, delta, mu, tts, s, rhos)
        acc.add(c, l, v, delta, 0.5)
        if name == 'cavv':
            bjt = None
        else:
            bjt = numpy.ascontiguousarray(bseg.transpose(0, 2, 1)).reshape(naux, npart * na)
        for lv in range(nl):
            x = 0
            for j in range(nj):
                gj[lv, j] += 0.5 * la.gemm(c[j], l[lv, j].conj(), 'T', 'N')
                c4 = c[j].reshape(nv, nc, npart, nk)
                l4 = l[lv, j].reshape(nv, nc, npart, nk)
                dvv[lv] += fvv * la.gemm(l4.reshape(nv, -1).conj(), c4.reshape(nv, -1), 'N', 'T')
                dcc[lv] -= fcc * la.gemm(
                    numpy.ascontiguousarray(l4.transpose(1, 0, 2, 3)).reshape(nc, -1).conj(),
                    numpy.ascontiguousarray(c4.transpose(1, 0, 2, 3)).reshape(nc, -1), 'N', 'T')
                # holomorphic: 1/2 conj(l + r) t (half of the real-orbital (l + r) t)
                x = x + la.gemm(0.5 * (l[lv, j] + r[lv, j]).conj(), t[j])
            xm = (sign * x).reshape(nv * nc, npart * na)
            if name == 'cavv':
                g_vc[lv] += la.gemm(bseg, xm, 'N', 'T').reshape(naux, nv, nc)
                g_x[lv][:, p0:p1] += la.gemm(left, xm).reshape(naux, npart, na)
            else:
                g_vc[lv] += la.gemm(bjt, xm, 'N', 'T').reshape(naux, nv, nc)
                g_x[lv][:, :, p0:p1] += la.gemm(left, xm).reshape(naux, npart, na).transpose(0, 2, 1)
        del c, l, r, v
    res = []
    for lv in range(nl):
        _add(gams[lv], ('v', 'c'), g_vc[lv])
        _add(gams[lv], ('v', 'a') if name == 'cavv' else ('a', 'c'), g_x[lv])
        g = gj[lv].sum(axis=0)
        traces = [(numpy.trace(y), j) for y, j in zip(gj[lv], states)]
        # a hole index: the transpose of sum conj(l_i) c_i' (see zmr.uc.density.ccvv)
        blocks = {'cc': _herm(dcc[lv].T), 'vv': _herm(dvv[lv]),
                  'aa': density._active_block(pt, pclass, b, g, traces)}
        res.append((blocks, b, g, traces))
    return res, acc


def active_two_body(pt, pclass, b, g, state=0, traces=None):
    '''dE/d(tu|vw) of a class through H_act = ... + 1/2 sum (tu|vw) t^+ v^+ w u in the
    first-order space and in the zeroth-order energy, (na,) * 4, holomorphic: 1/4 [sum_m
    w_m Gamma(b y_m) - sum_J tr(g^J) Gamma(Psi_J)] with g = sum_m w_m y_m y_m^+.'''
    from socutils.zmr.active import rdm as active_rdm
    from socutils.zmr.uc import density
    act = pt.active_space
    ntarget = act.target(pt.nelec, pclass.dn)
    na = act.norb
    w, y = numpy.linalg.eigh(0.5 * (g + g.conj().T))
    keep = abs(w) > 1e-14 * max(1.0, float(abs(w).max()) if len(w) else 1.0)
    d2 = numpy.zeros((na,) * 4, dtype=numpy.complex128)
    if keep.any() and ntarget >= 2:
        vecs = numpy.ascontiguousarray(b @ y[:, keep])
        for m, wm in enumerate(w[keep]):
            d2 += wm * active_rdm.make_rdm(act, vecs[:, m], ntarget, 2, bra=0, ket=0)
    if traces is None:
        traces = [(numpy.trace(g), state)]
    if pt.nelec >= 2:
        for tr, j in density.share_traces(pt, traces):
            d2 -= tr * active_rdm.make_rdm(act, pt.civecs[:, [j]], pt.nelec, 2, bra=0, ket=0)
    # holomorphic: dE = Re sum 1/2 d2 d(tu|vw)
    return 0.25 * d2


def ccvv_states_reference(pt, ctx, rho):
    '''ccvv of several model states in one Python pass over its labels: ([(D_aa, b, g,
    traces)] per target (zmr.uc.density.ccvv_active), g[n, J] of the CI gradient
    (zmr.reference.ci_gradient.class_g)); the reference of ccvv_states.'''
    from socutils.zmr.reference import ci_gradient as cg
    from socutils.zmr.uc import classes, density
    pclass = classes.CLASS_BY_NAME['ccvv']
    b, mu, t, s, rho_, states = density.model_spaces(pt, pclass, rho=rho)
    rhos, single = density.stack_levels(rho_)
    nl, nj, nk = len(rhos), len(states), len(mu)
    acc = cg.QAccumulator(pt, pclass, t, s, rho_, states)
    gj = numpy.zeros((nl, nj, nk, nk), dtype=numpy.complex128)
    for delta, v in pclass.blocks(ctx):
        _, c, l, _ = density.pair_amplitudes(delta, v, mu, t, s, rhos)
        for lv in range(nl):
            for j in range(nj):
                gj[lv, j] += c[j].T @ l[lv, j].conj()
        acc.add(c, l if not single else l[0], v, delta)
    act = []
    for x in gj:
        g = x.sum(axis=0)
        traces = [(numpy.trace(y), j) for y, j in zip(x, states)]
        act.append((density._active_block(pt, pclass, b, g, traces), b, g, traces))
    return act, acc.g()


def ccvv_states(pt, ctx, rho):
    '''ccvv_states_reference from the native kernel: a ccvv label e carries a scalar v_e and
    its denominator delta_e only, and the first-order space is the model space, so every
    quantity is a combination of

        F1(x)    = sum_e |v_e|^2 / (delta_e + x),
        F2(x, y) = sum_e |v_e|^2 / ((delta_e + x)(delta_e + y))
                 = (F1(x) - F1(y)) / (y - x)   (x != y),   sum |v|^2 / (delta + x)^2   (x = y)

    at x = mu_k - s_J (zmr.lib.kernels.w12_ccvv, one pass over the core pairs, Kramers pairs
    halved): with a^J_k = t[J, k], tau_k = sum_I conj(rho_IJ) a^I_k, P = pinv(T)^T,

        g^J[k, k']   = a_k conj(tau_k') F2(x_k, x_k'),
        Q_K^J        = P^+ diag(conj tau) F2 diag(a) P,     Q_S^J likewise with
        G2[k, k']    = F1(x_k) - (x_k' + s_J) F2(x_k, x_k') for the denominators,
        tau_J        = sum S * Q_K^J.'''
    from socutils.zmr.lib import kernels
    from socutils.zmr.reference import ci_gradient as cg
    from socutils.zmr.uc import classes, density
    pclass = classes.CLASS_BY_NAME['ccvv']
    b, mu, t, s, rho_, states = density.model_spaces(pt, pclass, rho=rho)
    rhos, single = density.stack_levels(rho_)
    nl, nj, nk = len(rhos), len(states), len(mu)
    a = t[:, :, 0]                                              # (J, k)
    x = mu[None, :] - numpy.asarray(s)[:, None]                 # (J, k)
    pairs = classes.kramers_pairs(ctx)
    res = kernels.w12_ccvv(ctx.eris.cd_block('vc'), ctx.eps_v, ctx.eps_c, x.ravel(), pairs=pairs)
    if res is None:
        return ccvv_states_reference(pt, ctx, rho)
    f1 = res[0].reshape(nj, nk)
    d2 = res[1].reshape(nj, nk)
    f2 = numpy.empty((nj, nk, nk))
    for j in range(nj):
        dx = x[j][None, :] - x[j][:, None]                       # x_k' - x_k
        near = abs(dx) < 1e-7 * max(1.0, abs(x[j]).max())
        f2[j] = numpy.where(near, 0.5 * (d2[j][:, None] + d2[j][None, :]),
                            (f1[j][:, None] - f1[j][None, :]) / numpy.where(near, 1.0, dx))
    acc = cg.QAccumulator(pt, pclass, t, s, rho_, states)
    p = acc.tp                                                  # (k, A), A = the states
    gj = numpy.zeros((nl, nj, nk, nk), dtype=numpy.complex128)
    for j in range(nj):
        r1 = (a[j] * f1[j]) @ p                                 # sum_e conj(v) Y_R
        g2 = f1[j][:, None] - (x[j][None, :] + s[j]) * f2[j]
        for lv, rho_l in enumerate(rhos):
            tau = rho_l[:, j].conj() @ a                        # (k,)
            gj[lv, j] = a[j][:, None] * tau.conj()[None, :] * f2[j].T
            m = p.conj().T @ (tau.conj()[:, None] * f2[j] * a[j][None, :]) @ p
            mg = p.conj().T @ (tau.conj()[:, None] * g2 * a[j][None, :]) @ p
            yv = p.conj().T @ (tau.conj() * f1[j])
            acc.q_s[lv] += rho_l[:, j][:, None] * r1[None, :] - mg
            acc.q_s[lv][:, j] += yv
            acc.q_k[lv] += m
            acc.tau[lv, j] += numpy.vdot(acc.smat.conj(), m)
    act = []
    for xg in gj:
        g = xg.sum(axis=0)
        traces = [(numpy.trace(y), j) for y, j in zip(xg, states)]
        act.append((density._active_block(pt, pclass, b, g, traces), b, g, traces))
    return act, acc.g()


def derivatives(pt, state=0, max_memory=4000, rho=None, frozen_coeff=None):
    '''One pass over the classes of a finished PC-NEVPT2 of one model state: the
    unrelaxed density (quasi-canonical orbitals), the orbital gradient at fixed CI vector
    (quasi-canonical orbitals), and the vector g of the CI gradient, dE2 = 2 <dPsi|g>
    (determinants of the spinor sector; zmr.reference.ci_gradient).  rho: instead of one
    state the target sum_IJ rho_IJ h2_IJ of a multi-state PC-NEVPT2 (union contraction;
    a level: rho_IJ = conj(c_I) c_J), g the vectors g[J] of all states; rho (L, J, J):
    several targets (all levels) in the same pass, a list of the results.  Real orbitals.
    Returns {'d', 'grad', 'g_ci', 'u'}: grad the anti-Hermitian M with dE2 = sum M K for
    orbitals C (1 + K) in the quasi-canonical orbitals (zmr.reference.orbital_gradient.
    gradient_general; for real orbitals pack(M - M^T) is the PySCF gradient).
    frozen_coeff: the AO coefficients of the frozen-core orbitals folded into the
    integrals (pt.eris0.hcore_ao); grad is then over the frozen orbitals (first) and the
    quasi-canonical correlated ones: its frozen rows and columns are the rotations of the
    frozen orbitals into the correlated ones.'''
    from socutils.zmr.reference import ci_gradient as cg
    from socutils.zmr.reference import orbital_gradient as og
    from socutils.zmr.uc import classes, density
    qc = pt.quasi_canonical
    eris = qc.eris
    sp = eris.spaces
    ctx = density.context(pt)
    n = sp.nmo
    c16 = numpy.complex128
    levels = rho is not None and numpy.ndim(rho) == 3
    nl = len(rho) if levels else 1

    def per_level(x):
        return list(x) if levels else [x]
    d_gen = [numpy.zeros((n, n), dtype=c16) for _ in range(nl)]
    d_core = [numpy.zeros((n, n), dtype=c16) for _ in range(nl)]
    gams = [{} for _ in range(nl)]
    x_aa = [numpy.zeros((sp.nact,) * 4, dtype=c16) for _ in range(nl)]
    nstate = 1 if rho is None else pt.civecs.shape[1]
    g_ci = numpy.zeros((nl, nstate, pt.civecs.shape[0]), dtype=c16)
    _, dcc, dvv, g_ccvv = ccvv(ctx)
    # ccvv: its energy times tr(rho) for model states that diagonalize H_act (tr(rho) = 1
    # for a level, 0 for an off-diagonal element of the matrix of a multiplet)
    traces = [1.0] * nl if rho is None else [numpy.trace(x) for x in per_level(rho)]
    for lv in range(nl):
        d_gen[lv] += traces[lv] * density.assemble(sp, {'cc': dcc, 'vv': dvv})
        _add(gams[lv], ('v', 'c'), traces[lv] * g_ccvv)
    if rho is not None:
        # several model states: ccvv also through H_act and the CI vectors
        pclass = classes.CLASS_BY_NAME['ccvv']
        act_ccvv, g_ccvv_ci = ccvv_states(pt, ctx, rho)
        for lv, (d_aa, b, g, traces) in enumerate(act_ccvv):
            d_core[lv] += density.assemble(sp, {'aa': d_aa})
            x_aa[lv] += active_two_body(pt, pclass, b, g, traces=traces)
        g_ci += numpy.reshape(g_ccvv_ci, g_ci.shape)
    for name in density._LABELS:
        pclass = classes.CLASS_BY_NAME[name]
        if name in ('cavv', 'ccav'):
            res, acc = _external_pass(name, pt, ctx, gams, state, max_memory, rho)
            g_ci += numpy.reshape(acc.g(), g_ci.shape)
            dblks = [x[0] for x in res]
            act = [x[1:] for x in res]
        else:
            dblks = per_level(density.class_reference(pt, ctx, name, state, rho)[1])
            wb = per_level(og._w_blocks(pt, ctx, pclass, state, rho, holo=True))
            for lv, (blocks, _, _, _) in enumerate(wb):
                gammas_from_antisym(eris, *og._scatter_c(name, ctx, blocks), gams[lv])
            act = [x[1:] for x in wb]
            g_ci += numpy.reshape(cg.class_g(pt, ctx, name, state, rho), g_ci.shape)
        for lv in range(nl):
            for lab, x in dblks[lv].items():
                target = d_gen[lv] if lab in ('cc', 'vv') else d_core[lv]
                target += density.assemble(sp, {lab: x})
            b, g, traces = act[lv]
            x_aa[lv] += active_two_body(pt, pclass, b, g, state, traces)
    baa = eris.cd_block('aa')
    gam_gen = numpy.zeros((n, n), dtype=c16)
    gam_gen[sp.slice('c'), sp.slice('c')] = numpy.eye(sp.ncore)
    gam_gen[sp.slice('a'), sp.slice('a')] = numpy.asarray(pt.gamma)
    gam_core = numpy.zeros((n, n), dtype=c16)
    gam_core[sp.slice('c'), sp.slice('c')] = numpy.eye(sp.ncore)
    nf = 0 if frozen_coeff is None else frozen_coeff.shape[1]
    if nf:
        # the Fock chains over all orbitals: the frozen ones occupied in both Fock matrices
        c_full = numpy.hstack([frozen_coeff, eris.mo_coeff])

        def pad(x, occ):
            out = numpy.zeros((nf + n, nf + n), dtype=c16)
            out[nf:, nf:] = x
            if occ:
                out[:nf, :nf] = numpy.eye(nf)
            return out

        def fock_full(dm):
            return c_full.conj().T @ (eris.hcore_ao + eris.veff_fn(dm)) @ c_full
        cc = eris.coeff('c')
        f_gen_full = fock_full(eris._dm(pt.gamma))
        f_core_full = fock_full(cc @ cc.conj().T)
        g_gen_full, g_core_full = pad(gam_gen, True), pad(gam_core, True)
    out = []
    for lv in range(nl):
        _add(gams[lv], ('a', 'a'), numpy.einsum('tuvw,Pvw->Ptu',
                                                x_aa[lv] + x_aa[lv].transpose(2, 3, 0, 1), baa))
        xm = numpy.zeros((nf + n, nf + n), dtype=c16)
        for (x, y), gam in gams[lv].items():
            xm[:, nf:] += explicit_c(eris, gam, x, y, frozen=frozen_coeff)
        if nf:
            m_gen, w_full = og._fock_m(eris, pad(d_gen[lv], False), g_gen_full, f_gen_full,
                                       return_y=True, c=c_full)
            m_core = og._fock_m(eris, pad(d_core[lv], False), g_core_full, f_core_full,
                                c=c_full)
            w_gen = w_full[nf:, nf:]
        else:
            # the generalized Fock matrix of the denominators and the core Fock matrix are known
            m_gen, w_gen = og._fock_m(eris, d_gen[lv], gam_gen, qc.fock, return_y=True)
            m_core = og._fock_m(eris, d_core[lv], gam_core, ctx.fcore)
        grad = xm - xm.conj().T + m_gen + m_core
        if rho is None:
            g_ci[lv, 0] += cg.fock_g(pt, ctx, d_gen[lv], state, w=w_gen)
        else:
            g_ci[lv] += cg.fock_g(pt, ctx, d_gen[lv], w=w_gen, states=range(nstate))
        out.append({'d': d_gen[lv] + d_core[lv], 'grad': grad,
                    'g_ci': g_ci[lv, 0] if rho is None else g_ci[lv], 'u': numpy.asarray(qc.u)})
    return out if levels else out[0]


def gradient(pt, state=0, max_memory=4000):
    '''(dE2/dK in the quasi-canonical orbitals of pt, u) at fixed CI vector, all classes,
    without MO four-index arrays or virtual-virtual three-index blocks (derivatives).'''
    out = derivatives(pt, state, max_memory)
    return out['grad'], out['u']
