"""Tests for AIMNet2 energies and optimizations (rdworks.torsion.aimnet2)."""

import ase
import numpy as np
import pytest

pytest.importorskip("aimnet")
pytest.importorskip("torch_sim")

from aimnet.calculators.aimnet2ase import AIMNet2ASE  # noqa: E402

import rdworks.units  # noqa: E402
from rdworks import Mol  # noqa: E402
from rdworks.torsion import aimnet2  # noqa: E402
from rdworks.torsion import torsion_drive  # noqa: E402


@pytest.fixture(scope="module")
def biphenyl():
    conf = Mol(molecule="c1ccccc1-c1ccccc1", name="biphenyl").make_confs(n=1).confs[0]
    ijkl = conf.get_torsion_angle_atoms()[0]
    # start away from the planar saddle point, which an unconstrained optimizer may not leave
    conf.set_torsion_angle(*ijkl, 60.0)
    return conf, ijkl


def test_is_supported():
    assert aimnet2.is_supported("AIMNet2")
    assert aimnet2.is_supported("aimnet2-b973c")
    assert not aimnet2.is_supported("MMFF94")
    assert not aimnet2.is_supported("Sage")
    assert not aimnet2.is_supported(None)


@pytest.mark.parametrize(
    "smiles", ["c1ccccc1-c1ccccc1", "C[NH3+]", "CC(=O)[O-]"], ids=["neutral", "cation", "anion"]
)
def test_singlepoint_matches_ase_calculator(smiles):
    conf = Mol(molecule=smiles, name="m").make_confs(n=1).confs[0]
    out = aimnet2.singlepoint(conf, "AIMNet2")
    assert out is conf
    atoms = ase.Atoms(symbols=conf.symbols, positions=conf.positions)
    atoms.calc = AIMNet2ASE(aimnet2._get_calculator("AIMNet2", None), charge=conf.charge)
    ref = rdworks.units.ev2kcalpermol * float(np.ravel(atoms.get_potential_energy())[0])
    assert out.props["E_tot(kcal/mol)"] == pytest.approx(ref, abs=1e-3)


def test_optimize(biphenyl):
    conf, _ = biphenyl
    work = conf.copy()
    out = aimnet2.optimize(work, "AIMNet2")
    assert out is work  # optimized in place, like Conf.optimize()
    assert out.props["Converged"]
    assert out.props["E_tot(kcal/mol)"] < out.props["E_tot_init(kcal/mol)"]
    assert not np.allclose(out.positions, conf.positions)
    E_check = aimnet2.singlepoint(out.copy(), "AIMNet2").props["E_tot(kcal/mol)"]
    assert E_check == pytest.approx(out.props["E_tot(kcal/mol)"], abs=1e-3)


def test_constrained_optimize(biphenyl):
    conf, ijkl = biphenyl
    before = conf.positions.copy()
    for angle in (-150.0, 0.0, 45.0, 90.0):
        opt = aimnet2.constrained_optimize(conf, "AIMNet2", ijkl, angle)
        assert opt is not conf
        assert opt.props["Converged"]
        assert opt.get_torsion_angle(*ijkl) == pytest.approx(angle, abs=0.5)
        # reported energy excludes the torsion restraint
        E_check = aimnet2.singlepoint(opt.copy(), "AIMNet2").props["E_tot(kcal/mol)"]
        assert E_check == pytest.approx(opt.props["E_tot(kcal/mol)"], abs=1e-3)
    np.testing.assert_allclose(conf.positions, before)  # input is not modified


def test_invalid_inputs(biphenyl):
    conf, _ = biphenyl
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        aimnet2.optimize(conf.copy(), "AIMNet2", optimizer="adam")
    with pytest.raises(ValueError, match="Unsupported AIMNet2 model"):
        aimnet2.singlepoint(conf.copy(), "MMFF94")


def test_conf_methods_dispatch_to_aimnet2(biphenyl):
    conf, _ = biphenyl
    E = conf.copy().singlepoint("AIMNet2").props["E_tot(kcal/mol)"]
    assert E == pytest.approx(aimnet2.singlepoint(conf.copy()).props["E_tot(kcal/mol)"], abs=1e-6)
    out = conf.copy().optimize("AIMNet2")
    assert out.props["Converged"]
    assert out.props["E_tot(kcal/mol)"] < out.props["E_tot_init(kcal/mol)"]
    with pytest.raises(ValueError, match="gas phase"):
        conf.copy().singlepoint("AIMNet2", water="gbsa")
    with pytest.raises(ValueError, match="gas phase"):
        conf.copy().optimize("AIMNet2", water="alpb")


def test_torsion_drive_with_aimnet2(biphenyl):
    conf, _ = biphenyl
    work = conf.copy()
    torsion_drive(work, calculator="AIMNet2", simplify=False, interval=30.0)
    (profile,) = work.props["torsion"]
    assert profile["angle"] == [-180.0 + 30.0 * g for g in range(12)]
    E = dict(zip(profile["angle"], profile["E_rel(kcal/mol)"]))
    assert min(E.values()) == 0.0
    # biphenyl symmetry: E(t) = E(-t) = E(180 - t)
    for a in E:
        for b in (-a, 180.0 - a):
            b = (b + 180.0) % 360.0 - 180.0  # wrap to [-180, 180)
            assert E[a] == pytest.approx(E[b], abs=0.1)
    # twisted minimum (any symmetry-equivalent grid point); planar and perpendicular barriers
    assert abs(min(E, key=E.get)) not in (0.0, 90.0, 180.0)
    assert E[0.0] > 0.5 and E[90.0] > 0.5


def test_torsion_scan_with_aimnet2(biphenyl):
    conf, _ = biphenyl
    work = conf.copy()
    work.torsion_scan("AIMNet2", simplify=False, interval=60.0)
    (profile,) = work.props["torsion"]
    assert len(profile["angle"]) == len(profile["E_rel(kcal/mol)"]) == 6
    assert min(profile["E_rel(kcal/mol)"]) == 0.0
