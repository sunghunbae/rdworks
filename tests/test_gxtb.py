"""Tests for the g-xTB wrapper (rdworks.xtb.gxtb).

The calculation tests need the g-xtb build of `xtb` (https://github.com/grimme-lab/g-xtb)
as $GXTB_EXEC or `xtb` on PATH; they are skipped otherwise.
"""

import os

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from rdworks.conf import Conf
from rdworks.xtb import gxtb
from rdworks.xtb.gxtb import GxTB, xtb_class
from rdworks.xtb.wrapper import GFN2xTB


def _gxtb_ready() -> bool:
    # GFN2xTB/GxTB set OMP_* variables in os.environ; don't leak them into other tests
    saved = dict(os.environ)
    try:
        return GxTB().is_ready()
    finally:
        os.environ.clear()
        os.environ.update(saved)


GXTB_READY = _gxtb_ready()
requires_gxtb = pytest.mark.skipif(not GXTB_READY, reason="g-xTB (xtb --gxtb) not available")


@pytest.fixture
def water():
    mol = Chem.AddHs(Chem.MolFromSmiles("O"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    return mol


@pytest.fixture
def acetate():
    mol = Chem.AddHs(Chem.MolFromSmiles("CC(=O)[O-]"))
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)
    return mol


@pytest.fixture(autouse=True)
def _restore_environ():
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


def test_xtb_class_names():
    assert xtb_class("xTB") is GFN2xTB and xtb_class("GFN2-xTB") is GFN2xTB
    assert xtb_class("g-xTB") is GxTB and xtb_class("gxtb") is GxTB
    assert xtb_class("MMFF") is None and xtb_class(object()) is None
    assert issubclass(GxTB, GFN2xTB)  # a drop-in replacement


def test_water_options():
    assert gxtb._water_options(None) == []
    assert gxtb._water_options("gbe") == ["--gbe", "water"]
    assert gxtb._water_options("COSMO") == ["--cosmo", "water"]
    # GFN2-xTB names are substituted: g-xTB has no ALPB/GBSA, and ignores CPCM-X
    assert gxtb._water_options("alpb") == gxtb._water_options("gbsa") == ["--gbe", "water"]
    assert gxtb._water_options("cpcmx") == ["--cosmo", "water"]
    with pytest.raises(ValueError):
        gxtb._water_options("smd")


def test_find_gxtb(tmp_path, monkeypatch):
    exe = tmp_path / "xtb"
    monkeypatch.setenv("GXTB_EXEC", str(exe))
    assert gxtb.find_gxtb() == exe.resolve().as_posix()
    assert gxtb.find_gxtb(tmp_path / "other") == (tmp_path / "other").resolve().as_posix()
    # a program that does not run g-xTB is not ready
    assert not GxTB(xtb_exec=tmp_path / "missing").is_ready()


@requires_gxtb
def test_singlepoint(water, acetate):
    sp = GxTB(water).singlepoint()
    assert sp.natoms == 3 and sp.charge == 0 and sp.Gsolv is None
    assert -48000 < sp.PE < -47900  # about -76.44 Eh
    assert sum(sp.charges) == pytest.approx(0.0, abs=1e-4)
    assert sp.charges[0] < 0 and set(sp.wbo) == {(0, 1), (0, 2)}
    ion = GxTB(acetate).singlepoint(water="gbe")
    assert ion.charge == -1 and sum(ion.charges) == pytest.approx(-1.0, abs=1e-4)
    assert ion.Gsolv < -20  # electrostatic solvation of an anion (kcal/mol)


@requires_gxtb
def test_optimize(water):
    start = GxTB(water).singlepoint().PE
    opt = GxTB(water).optimize()
    assert opt.PE <= start + 1e-6
    assert opt.geometry.GetNumAtoms() == 3
    assert GxTB(water).optimize(water="cosmo").PE != pytest.approx(opt.PE, abs=1e-3)


@requires_gxtb
def test_esp_not_supported(water):
    with pytest.raises(NotImplementedError):
        GxTB(water).esp_surface_points()


@requires_gxtb
def test_conf_calculator(water):
    conf = Conf(water)
    conf.singlepoint("g-xTB")
    e0 = conf.props["E_tot(kcal/mol)"]
    conf.optimize("g-xTB")
    assert conf.props["Converged"] and conf.props["E_tot(kcal/mol)"] <= e0 + 1e-6
