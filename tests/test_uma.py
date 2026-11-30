"""Tests for UMA energies and optimizations (rdworks.torsion.uma).

The plumbing tests replace the UMA calculator with ASE's EMT so they run without fairchem
or the gated UMA checkpoints. The model tests need fairchem-core and Hugging Face access to
facebook/UMA (e.g. the HF_TOKEN environment variable); otherwise they are skipped.
"""

import ase
import numpy as np
import pytest

from ase.calculators.emt import EMT

import rdworks.units
import rdworks.torsion.wavefront as wavefront
from rdworks import Mol
from rdworks.torsion import torsion_drive, uma


@pytest.fixture(scope="module")
def biphenyl():
    conf = Mol(molecule="c1ccccc1-c1ccccc1", name="biphenyl").make_confs(n=1).confs[0]
    ijkl = conf.get_torsion_angle_atoms()[0]
    conf.set_torsion_angle(*ijkl, 60.0)  # start away from the planar saddle point
    return conf, ijkl


@pytest.fixture
def emt(monkeypatch):
    """Replace the UMA calculator with ASE's EMT (plumbing only, not physical)."""
    monkeypatch.setattr(uma, "_get_calculator", lambda model, task, device: EMT())


# --- plumbing (no fairchem, no checkpoints) ---------------------------------------------------


def test_is_supported_and_resolve_model():
    assert uma.is_supported("UMA") and uma.is_supported("uma-s-1p2p1-ft-d4rev")
    assert not uma.is_supported("AIMNet2") and not uma.is_supported("Sage")
    assert not uma.is_supported(None)
    assert uma.resolve_model("UMA") == "uma-s-1p2p1-ft-d4rev"
    assert uma.resolve_model("UMA-M-1P1") == "uma-m-1p1"
    with pytest.raises(ValueError, match="Unsupported UMA model"):
        uma.resolve_model("MMFF94")


def test_charge_and_spin_are_passed():
    conf = Mol(molecule="C[NH3+]", name="methylammonium").make_confs(n=1).confs[0]
    atoms = uma._create_atoms(EMT(), conf)
    assert atoms.info == {"charge": 1, "spin": 1}


def test_singlepoint_and_optimize(emt, biphenyl):
    conf, _ = biphenyl
    E = uma.singlepoint(conf.copy()).props["E_tot(kcal/mol)"]
    atoms = ase.Atoms(symbols=conf.symbols, positions=conf.positions)
    atoms.calc = EMT()
    assert E == pytest.approx(rdworks.units.ev2kcalpermol * atoms.get_potential_energy())
    work = conf.copy()
    out = uma.optimize(work, max_iter=300)
    assert out is work
    assert out.props["E_tot(kcal/mol)"] < out.props["E_tot_init(kcal/mol)"]
    assert not np.allclose(out.positions, conf.positions)
    with pytest.raises(ValueError, match="Unsupported optimizer"):
        uma.optimize(conf.copy(), optimizer="adam")


def test_constrained_optimize_holds_angle(emt, biphenyl):
    conf, ijkl = biphenyl
    before = conf.positions.copy()
    # EMT is not parameterized for organics: keep to small rotations from the 60 deg start
    for angle in (45.0, 60.0, 75.0):
        opt = uma.constrained_optimize(conf, "UMA", ijkl, angle, max_iter=300)
        assert opt is not conf
        assert opt.props["Converged"]
        assert opt.get_torsion_angle(*ijkl) == pytest.approx(angle, abs=0.01)
        # FixInternals adds no energy: the reported energy is that of the final geometry
        E_check = uma.singlepoint(opt.copy()).props["E_tot(kcal/mol)"]
        assert E_check == pytest.approx(opt.props["E_tot(kcal/mol)"])
    np.testing.assert_allclose(conf.positions, before)  # input is not modified


def test_constraint_failure_is_not_converged(emt, monkeypatch, biphenyl):
    conf, ijkl = biphenyl

    def fail(*args, **kwargs):
        raise ValueError("FixInternals.adjust_positions did not converge.")

    monkeypatch.setattr(uma, "_run_optimizer", fail)
    opt = uma.constrained_optimize(conf, "UMA", ijkl, 30.0)
    assert opt.props["Converged"] is False
    assert np.isfinite(opt.props["E_tot(kcal/mol)"])
    assert opt.get_torsion_angle(*ijkl) == pytest.approx(30.0, abs=0.01)  # unrelaxed start

    def other(*args, **kwargs):
        raise ValueError("something else")

    monkeypatch.setattr(uma, "_run_optimizer", other)
    with pytest.raises(ValueError, match="something else"):  # unrelated errors propagate
        uma.constrained_optimize(conf, "UMA", ijkl, 30.0)


def test_dispatch_from_conf_and_scans(emt, monkeypatch, biphenyl):
    conf, ijkl = biphenyl
    E = conf.copy().singlepoint("UMA").props["E_tot(kcal/mol)"]
    assert E == pytest.approx(uma.singlepoint(conf.copy()).props["E_tot(kcal/mol)"])
    assert conf.copy().optimize("UMA", max_iter=300).props["Converged"]
    with pytest.raises(ValueError, match="gas phase"):
        conf.copy().singlepoint("UMA", water="gbsa")
    with pytest.raises(ValueError, match="gas phase"):
        conf.copy().optimize("UMA", water="alpb")
    # torsion_scan relaxes each grid point with uma.optimize()
    work = conf.copy()
    work.torsion_scan("UMA", simplify=False, interval=60.0)
    assert len(work.props["torsion"][0]["angle"]) > 0
    # torsion_drive delegates its constrained optimizations to uma.constrained_optimize()
    calls = []
    monkeypatch.setattr(uma, "constrained_optimize", lambda *a, **k: calls.append(a[1]) or a[0].copy())
    wavefront.constrained_optimize(conf, "UMA", ijkl, 30.0)
    assert calls == ["UMA"]


# --- real UMA model (needs fairchem-core and Hugging Face access) ---------------------------


@pytest.fixture(scope="module")
def uma_calculator():
    pytest.importorskip("fairchem.core")
    try:
        return uma._get_calculator("UMA", "omol", None)
    except OSError as e:  # gated checkpoint without Hugging Face access (HTTP 401/403)
        pytest.skip(f"UMA checkpoint not accessible: {e.__class__.__name__}")


def test_uma_singlepoint_matches_fairchem(uma_calculator, biphenyl):
    conf, _ = biphenyl
    E = uma.singlepoint(conf.copy()).props["E_tot(kcal/mol)"]
    atoms = ase.Atoms(symbols=conf.symbols, positions=conf.positions)
    atoms.info.update(charge=0, spin=1)
    atoms.calc = uma_calculator
    assert E == pytest.approx(rdworks.units.ev2kcalpermol * atoms.get_potential_energy(), abs=1e-4)


def test_uma_constrained_optimize(uma_calculator, biphenyl):
    conf, ijkl = biphenyl
    for angle in (0.0, 45.0, 90.0):
        opt = uma.constrained_optimize(conf, "UMA", ijkl, angle)
        assert opt.props["Converged"]
        assert opt.get_torsion_angle(*ijkl) == pytest.approx(angle, abs=0.01)


def test_uma_torsion_drive(uma_calculator, biphenyl):
    conf, _ = biphenyl
    work = conf.copy()
    torsion_drive(work, calculator="UMA", simplify=False, interval=30.0)
    (profile,) = work.props["torsion"]
    assert profile["angle"] == [-180.0 + 30.0 * g for g in range(12)]
    E = dict(zip(profile["angle"], profile["E_rel(kcal/mol)"]))
    for a in E:  # biphenyl symmetry: E(t) = E(-t) = E(180 - t)
        for b in (-a, 180.0 - a):
            b = (b + 180.0) % 360.0 - 180.0
            assert E[a] == pytest.approx(E[b], abs=0.1)
    assert abs(min(E, key=E.get)) not in (0.0, 90.0, 180.0)  # twisted minimum
