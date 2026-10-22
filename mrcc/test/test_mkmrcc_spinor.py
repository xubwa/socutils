'''Mk-MRCC on spinors from a socutils X2C spinor SCF / CASCI (socutils.mrcc.interface):

  * one reference (the SCF determinant), rank 2  ==  socutils ZCCSD with the same frozen core
  * full rank, CAS model space                    ==  spinor FCI of the correlated orbitals
  * rank 2 / 3 with a CAS(2e, 4 spinors) model space: printed (no reference value)

    python mrcc/test/test_mkmrcc_spinor.py   (SOCUTILS_ENV selects the checkout under test)
'''
import os, sys
sys.path.insert(0, os.environ.get('SOCUTILS_ENV', os.path.expanduser('~/apps/socutils-git-env')))
import numpy as np
from pyscf import gto
from pyscf.x2c import x2c
from socutils.scf import spinor_hf
from socutils.mcscf import zcasci
from socutils.fci import zfci
from socutils.cc import zccsd
from socutils.mrcc import interface


def spinor_scf():
    mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587', basis='sto-3g', verbose=0)
    mf = spinor_hf.RHF(mol)
    mf.with_x2c = x2c.SpinorX2CHelper(mol)
    mf.conv_tol = 1e-12
    mf.kernel()
    h = mf.get_hcore()
    mf.get_hcore = lambda *args, **kwargs: h
    return mol, mf


def casci(mf, ncas, nelecas):
    mc = zcasci.CASCI(mf, ncas, nelecas)
    mc.fcisolver = zfci.FCISolver(mf.mol)
    mc.verbose = 0
    return mc


def test_single_reference_zccsd():
    mol, mf = spinor_scf()
    nfrozen = 2
    # a "CAS" with no active electrons: the model space is the SCF determinant alone
    mc = casci(mf, 0, 0)
    mc.ncore = mol.nelectron
    mk = interface.from_cas(mc, rank=2, nfrozen=nfrozen, solver='det', verbose=0)
    e, _, _ = mk.kernel()
    mycc = zccsd.ZCCSD(mf, frozen=nfrozen)
    mycc.conv_tol = 1e-11
    mycc.verbose = 0
    ecc = mycc.kernel()[0]
    print('spinor, one reference, rank 2: %.10f   ZCCSD %.10f   diff %.2e' % (e, mf.e_tot + ecc, e - mf.e_tot - ecc))
    assert abs(e - mf.e_tot - ecc) < 1e-8


def test_full_rank_cas_is_fci():
    mol, mf = spinor_scf()
    nfrozen = 2
    nmo = mf.mo_coeff.shape[1]
    nelec = mol.nelectron - nfrozen
    mc = casci(mf, 4, 2)                     # HOMO and LUMO Kramers pairs
    mk = interface.from_cas(mc, rank=nelec, nfrozen=nfrozen, solver='det', verbose=0)
    e, c, _ = mk.kernel()
    full = casci(mf, nmo - nfrozen, nelec)
    efci = full.kernel()[0]
    print('spinor, CAS(2e,4) model space (%d references), full rank: %.10f   FCI %.10f   diff %.2e'
          % (len(mk.model_dets), e, efci, e - efci))
    assert abs(e - efci) < 1e-8
    for rank in (2, 3):
        mk = interface.from_cas(mc, rank=rank, nfrozen=nfrozen, solver='det', verbose=0)
        e, c, _ = mk.kernel()
        print('spinor, CAS(2e,4) rank %d: E = %.10f  E - FCI = % .3e  converged %s' % (rank, e, e - efci, mk.converged))


if __name__ == '__main__':
    test_single_reference_zccsd()
    test_full_rank_cas_is_fci()
