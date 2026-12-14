"""Tests for the protomer pipeline (rdworks.unipka.proton).

Pipeline logic runs with the mock backend and a fake Uni-pKa predictor. The model
tests need unipkainfer and a cached checkpoint (set UNIPKA_MODEL_DIR, or use the
unipkainfer default directory); otherwise they are skipped.
"""

import csv
import math
import os
from pathlib import Path

import pytest
from rdkit import Chem

from rdworks.unipka import proton as P


def _half_charge_pkas(states, lo=0.0, hi=14.0, step=0.01):
    """pH values where the mean charge crosses a half-integer."""
    out, prev = [], None
    n = int(round((hi - lo) / step))
    for i in range(n + 1):
        pH = lo + i * step
        pops, _ = P.populations(states, pH)
        q = sum(s.charge * p for s, p in zip(states, pops))
        if prev is not None:
            out += [pH for h in (1.5, 0.5, -0.5, -1.5) if (prev - h) * (q - h) < 0]
        prev = q
    return out


def test_microstate_charge_computed_once():
    assert P.Microstate("CC(=O)[O-]", -1, 1.0).charge == -1
    assert P.Microstate("C[NH3+]", 1, -1.0, charge=1).charge == 1
    with pytest.raises(ValueError):
        P.Microstate("C1CC", 0, 0.0)


def test_standardize():
    mol = P.standardize("CC(=O)[O-].[Na+]")
    assert Chem.MolToSmiles(mol) == "CC(=O)O"
    assert P.standardize("C1CC") is None


def test_populations_half_at_pka():
    pka = 4.5
    states = [
        P.Microstate("CC(=O)O", 0, 0.0),
        P.Microstate("CC(=O)[O-]", -1, P._ln10kt(298.15) * pka),
    ]
    pops, grel = P.populations(states, pka)
    assert pops == pytest.approx([0.5, 0.5])
    assert min(grel) == 0.0
    assert P.populations(states, pka + 1)[0][1] == pytest.approx(10 / 11)


def test_mock_backend_piperazine_coupled_sites():
    states = P.MockBackend().microstates(P.standardize("C1CNCCN1"))
    pkas = _half_charge_pkas(states)
    assert len(pkas) == 2
    # symmetric sites collapse to one canonical SMILES, so no statistical factor
    assert pkas[1] == pytest.approx(9.5, abs=0.05)
    assert 5.0 < pkas[0] < 7.0  # electrostatic penalty lowers pKa2


def test_select_states_filters():
    ln = P._ln10kt(298.15)
    states = [
        P.Microstate("NCCN", 0, 0.0),
        P.Microstate("[NH3+]CCN", 1, -ln * 9.0),
        P.Microstate("[NH3+]CC[NH3+]", 2, -ln * 15.0),
    ]
    kept, flags, cov = P.select_states(states, pH=7.4, max_abs_charge=1)
    assert [k["charge"] for k in kept] == [1, 0]
    assert sum(k["pop_renorm"] for k in kept) == pytest.approx(1.0)
    assert flags == [] and cov > 0.9
    kept, flags, _ = P.select_states(states, pH=2.0, max_abs_charge=1)
    assert kept[0]["charge"] == 2 and "dominant_state_overcharged" in flags
    _, flags, _ = P.select_states(states, pH=7.4, max_states=0, min_coverage=0.99)
    assert "low_coverage" in flags


def test_unipka_conversion_reproduces_pka():
    # Uni-pKa standard free energies (kT) of acetic acid / acetate from the fold-1 model
    ms = P.unipka_to_microstates([("CC(=O)O", 0), ("CC(=O)[O-]", -1)], [-7.442929, -11.642598])
    pka = (-11.642598 + 7.442929) / math.log(10) + P.UNIPKA_PH_REFERENCE
    assert ms[0].dg0 == 0.0 and ms[1].n_h == -1
    assert ms[1].dg0 == pytest.approx(P._ln10kt(298.15) * pka)
    assert P.populations(ms, pka)[0] == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError):
        P.unipka_to_microstates([("CC(=O)O", 0)], [0.0, 1.0])


class _FakeUniPka(P.UniPkaBackend):
    """UniPkaBackend with the model replaced: G = -ln(10) * (pKa-like score) per charge."""

    def __init__(self, fail_on=None, **kw):
        self.min_formal_charge, self.max_formal_charge = -2, 2
        self.protomer_rule, self.max_microstates = "default", 256
        self.drop_unreasonable = kw.get("drop_unreasonable", True)
        self.fail_on = fail_on
        self.calls = 0

    def free_energies(self, smiles):
        self.calls += 1
        if self.fail_on and any(self.fail_on in s for s in smiles):
            raise RuntimeError("model failure")
        return [-2.0 * Chem.GetFormalCharge(Chem.MolFromSmiles(s)) for s in smiles]


def test_unipka_backend_batches_and_filters():
    b = _FakeUniPka()
    mols = [P.standardize(s) for s in ("C1CNCCN1", "CC(=O)O")]
    out = b.microstates_batch(mols)
    assert b.calls == 1  # one model call per batch
    pip = {m.smiles for m in out[0]}
    assert out[0][0].smiles == "C1CNCCN1" and out[0][0].dg0 == 0.0
    assert not any("[N-]" in s for s in pip)  # aliphatic amide anions dropped
    assert "C1C[NH2+]CC[NH2+]1" in pip
    assert "CC([O-])=[OH+]" not in {m.smiles for m in out[1]}
    keep_all = _FakeUniPka(drop_unreasonable=False).microstates(mols[0])
    assert any("[N-]" in m.smiles for m in keep_all)


def test_prepare_states_isolates_failures():
    b = _FakeUniPka(fail_on="S")
    recs = [("acid", "CC(=O)O"), ("thiol", "CCS"), ("bad", "C1CC"), ("amine", "CCN")]
    rows, failed = P.prepare_states(recs, b, batch_size=10)
    assert {r["id"] for r in rows} == {"acid", "amine"}
    reasons = {name: why for name, _, why in failed}
    assert reasons["bad"] == "parse_failed"
    assert reasons["thiol"].startswith("backend_error:")
    assert all(r["state"] == i for i, r in enumerate(x for x in rows if x["id"] == "acid"))


def test_get_backend():
    assert isinstance(P.get_backend("mock"), P.MockBackend)
    with pytest.raises(ValueError):
        P.get_backend("nope")


def test_conformers_worker_returns_plain_data():
    mol, ranked = P.conformers(("CC(=O)[O-]", 5, 42, 0.5))
    assert mol.GetNumConformers() >= 1 and ranked
    energies = [e for _, e, _ in ranked]
    assert energies == sorted(energies)
    assert {ff for *_, ff in ranked} == {"MMFF94"}


def test_cli_end_to_end_mock(tmp_path):
    inp = tmp_path / "mols.smi"
    inp.write_text("# comment\nCC(=O)O acetic\nC1CNCCN1 piperazine\nC1CC broken\n")
    prefix = tmp_path / "out"
    rc = P.main(["-i", str(inp), "-o", str(prefix), "--backend", "mock",
                 "--n-confs", "3", "--nproc", "1"])  # fmt: skip
    assert rc == 0
    rows = list(csv.DictReader(open(f"{prefix}_states.csv")))
    assert {r["id"] for r in rows} == {"acetic", "piperazine"}
    assert next(r for r in rows if r["id"] == "acetic")["smiles"] == "CC(=O)[O-]"
    failed = list(csv.reader(open(f"{prefix}_failed.csv")))
    assert failed[1][:2] == ["broken", "C1CC"]
    sdf = [m for m in Chem.SDMolSupplier(f"{prefix}_confs.sdf", removeHs=False)]
    assert sdf and all(m.HasProp("pop_renorm") and m.HasProp("ff_energy") for m in sdf)
    assert {m.GetProp("parent_id") for m in sdf} == {"acetic", "piperazine"}


# ---------------------------------------------------------------- real model
def _model_dir():
    unipkainfer = pytest.importorskip("unipkainfer")
    d = Path(os.environ.get("UNIPKA_MODEL_DIR") or unipkainfer.default_model_dir())
    if not (d / "fold_1" / "checkpoint_best.pt").is_file():
        pytest.skip(f"no cached Uni-pKa checkpoint in {d}")
    return d


@pytest.fixture(scope="module")
def unipka_backend():
    return P.UniPkaBackend(model_dir=_model_dir(), gpu=False, nthreads=4)


@pytest.mark.parametrize(
    "smiles, expected",
    [("CC(=O)O", 4.76), ("c1ccncc1", 5.23), ("Oc1ccccc1", 9.99), ("CN", 10.63)],
)
def test_unipka_model_pka(unipka_backend, smiles, expected):
    states = unipka_backend.microstates(P.standardize(smiles))
    pkas = _half_charge_pkas(states)
    assert min(abs(p - expected) for p in pkas) < 0.6


def test_unipka_model_piperazine(unipka_backend):
    states = unipka_backend.microstates(P.standardize("C1CNCCN1"))
    assert {s.charge for s in states} == {0, 1, 2}
    pkas = _half_charge_pkas(states)
    assert pkas == pytest.approx([5.35, 9.73], abs=0.6)
