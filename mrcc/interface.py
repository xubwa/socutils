'''Mk-MRCC from a socutils spinor CASCI / CASSCF object.

The correlated orbitals are mo_coeff[:, nfrozen:nfrozen + ncorr]: the frozen
core is folded into the one-electron Hamiltonian, and the model space is the
complete active space of the CASCI object inside them (its inactive orbitals
doubly ... i.e. fully occupied, its active spinors with nelecas electrons).
'''
import copy
import numpy as np
from socutils.mrcc import mkmrcc, mkmrcc_det
from socutils.mrcc.mkmrcc_det import cas_determinants


def correlated_integrals(mc, nfrozen, ncorr, mo_coeff=None):
    '''h1 (frozen core folded in), chemists' (pq|rs) and the constant energy
    (core + nuclear repulsion) of the spinors nfrozen .. nfrozen + ncorr - 1,
    through the CASCI object's own h1e_for_cas / ao2mo (direct or DF).'''
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    sub = copy.copy(mc)
    sub.ncore = nfrozen
    sub.ncas = ncorr
    h1, ecore = sub.h1e_for_cas(mo_coeff, ncas=ncorr, ncore=nfrozen)
    eri = np.asarray(sub.ao2mo(mo_coeff)).reshape((ncorr,) * 4)
    return np.asarray(h1), eri, float(np.real(ecore))


def from_cas(mc, rank, nfrozen=0, ncorr=None, mo_coeff=None, orb_labels=None, target_label=None,
             solver='tensor', **kwargs):
    '''Mk-MRCC object of excitation rank `rank` for the active space of mc.

    Args:
        mc : socutils.mcscf CASCI / CASSCF (spinor) object
        rank : 1 S, 2 SD, 3 SDT, ...
        nfrozen : frozen core spinors (<= mc.ncore)
        ncorr : correlated spinors (default: all from nfrozen on)
        orb_labels, target_label : additive symmetry labels of the correlated
            spinors (e.g. 2 m_j) and the label sum of the model-space
            determinants (complete model space of one symmetry); None: all
            CAS determinants
        solver : 'tensor' (mkmrcc, rank 2 or 3) or 'det' (mkmrcc_det, any
            rank, in the determinant space; reference values)
    '''
    if mo_coeff is None:
        mo_coeff = mc.mo_coeff
    nmo = mo_coeff.shape[1]
    if ncorr is None:
        ncorr = nmo - nfrozen
    ncore, ncas, nelecas = mc.ncore, mc.ncas, mc.nelecas
    if not isinstance(nelecas, (int, np.integer)):
        nelecas = int(sum(nelecas))
    assert nfrozen <= ncore and ncore + ncas <= nfrozen + ncorr
    nelec = ncore - nfrozen + nelecas
    h1, eri, ecore = correlated_integrals(mc, nfrozen, ncorr, mo_coeff)
    model = cas_determinants(ncorr, nelec, ncore - nfrozen, ncas, nelecas, orb_labels, target_label)
    cls = {'tensor': mkmrcc.MkMRCC, 'det': mkmrcc_det.MkMRCC}[solver]
    return cls(h1, eri, ncorr, nelec, model, rank=rank, ecore=ecore, orb_labels=orb_labels, **kwargs)
