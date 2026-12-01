import os

from rdworks import Mol
from rdworks.xtb.wrapper import GFN2xTB
from rdworks.data.test.example import drugs

import pytest


def _xtb_capabilities() -> tuple[bool, bool, bool, bool]:
    """(found, cpcmx, optimize, ready) for the external GFN2-xTB program.

    GFN2xTB() sets OMP_NUM_THREADS='<n>,1' and other variables in os.environ; restore the
    environment so this collection-time check does not leak into other tests' subprocesses.
    """
    saved = dict(os.environ)
    try:
        xtb = GFN2xTB()
        found = xtb.is_xtb_ready()  # `xtb` on PATH
        cpcmx = found and xtb.is_cpcmx_ready()  # `xtb --cpcmx` solvation works
        optimize = found and xtb.is_optimize_ready()  # geometry optimization works
        ready = found and xtb.is_ready()  # xtb, cpx, CPCM-X, and optimization
    finally:
        os.environ.clear()
        os.environ.update(saved)
    return found, cpcmx, optimize, ready


# These tests need the external GFN2-xTB program (`xtb`, and `cpx` for CPCM-X), which is
# not a Python dependency. Skip, rather than fail, when it is missing or broken.
XTB_FOUND, XTB_CPCMX, XTB_OPTIMIZE, XTB_READY = _xtb_capabilities()

NOT_FOUND = "xtb executable not found on PATH"


def _requires(available: bool, what: str):
    """skipif marker whose reason names the actual cause (missing xtb or missing feature)."""
    return pytest.mark.skipif(
        not available, reason=NOT_FOUND if not XTB_FOUND else f"{what} is not available with this xtb"
    )


pytestmark = pytest.mark.skipif(not XTB_FOUND, reason=NOT_FOUND)
requires_cpcmx = _requires(XTB_CPCMX, "CPCM-X solvation (xtb --cpcmx)")
requires_optimize = _requires(XTB_OPTIMIZE, "geometry optimization (xtb --opt)")
requires_ready = _requires(XTB_READY, "cpx, CPCM-X, or geometry optimization")

@pytest.fixture(scope="module")
def acetaminophen():
    """Acetaminophen with MMFF94-optimized, deduplicated conformers sorted by energy."""
    name = "Acetaminophen"
    mol = Mol(drugs[name], name).make_confs(n=4).optimize_confs()
    return mol.drop_confs(similar=True, verbose=True).sort_confs()


@requires_ready
def test_xtb_wrapper(acetaminophen):
    conf = acetaminophen.confs[0].copy()
    gfn2xtb = GFN2xTB(conf.rdmol)

    assert gfn2xtb.is_xtb_ready() == True
    assert gfn2xtb.is_cpx_ready() == True
    assert gfn2xtb.is_cpcmx_ready() == True
    assert gfn2xtb.is_ready() == True
    assert gfn2xtb.version() is not None

    print("GFN2xTB.singlepoint()")
    outdict = gfn2xtb.singlepoint()
    print(outdict)
    print()


@requires_cpcmx
def test_singlepoint(acetaminophen):
    conf = acetaminophen.confs[0].copy()

    print("number of atoms=", conf.natoms)

    gfn2xtb = GFN2xTB(conf.rdmol)

    print("GFN2xTB.singlepoint()")
    outdict = gfn2xtb.singlepoint()
    print(outdict)
    print()

    print("GFN2xTB.singlepoint(water='gbsa')")
    outdict = gfn2xtb.singlepoint(water="gbsa")
    print(outdict)
    print()

    print("GFN2xTB.singlepoint(water='alpb')")
    outdict = gfn2xtb.singlepoint(water="alpb")
    print(outdict)
    print()

    print("GFN2xTB.singlepoint(water='cpcmx')")
    outdict = gfn2xtb.singlepoint(water="cpcmx")
    print(outdict)
    print()


@requires_optimize
def test_optimize(acetaminophen):
    conf = acetaminophen.confs[0].copy()
    print("GFN2xTB.optimize()")
    outdict = GFN2xTB(conf.rdmol).optimize(verbose=True)
    print(outdict)
    print()


@requires_cpcmx
def test_singlepoint_confs_concurrency(acetaminophen):
    mol = acetaminophen.copy()
    print("Mol.singlepoint_confs with xTB/cpcmx")
    mol = mol.compute(max_workers=4, progress=True).singlepoint_confs(
        calculator="xTB", water="cpcmx"
    )


@requires_optimize
def test_optimize_confs_concurrency(acetaminophen):
    mol = acetaminophen.copy()
    print("Mol.optimize_confs with xTB/alpb")
    mol = mol.compute(max_workers=4, progress=True).optimize_confs(
        calculator="xTB", water="alpb"
    )


@requires_cpcmx
def test_esp(acetaminophen):
    conf = acetaminophen.confs[0].copy()
    print("GFN2xTB.esp()")
    outdict = GFN2xTB(conf.rdmol).esp_volumetric(max_iterations=500, water="cpcmx")
    print(outdict)
    print()
