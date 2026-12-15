"""Tests for the protomer pipeline (rdworks.proton).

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

from rdworks import proton as P
from rdworks.proton import backends, model, pipeline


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
        P.Microstate("CC(=O)[O-]", -1, model._ln10kt(298.15) * pka),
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
    ln = model._ln10kt(298.15)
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
    assert ms[1].dg0 == pytest.approx(model._ln10kt(298.15) * pka)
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
    acetic = {m.smiles for m in out[1]}
    assert not any("[OH+]" in s or "[OH2+]" in s for s in acetic)  # O-protonated cations
    assert {"CC(=O)O", "CC(=O)[O-]"} <= acetic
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


def test_pkasso_conversion_reproduces_populations():
    # acetic acid at pH 5 with pKa 4.76: neutral 1/(1+10^0.24), anion 10^0.24/(1+10^0.24)
    r = 10 ** (5.0 - 4.76)
    pops = [("CC(=O)[O-]", -1, r / (1 + r)), ("CC(=O)O", 0, 1 / (1 + r)), ("CC(=O)[OH2+]", 1, 0.0)]
    ms = P.pkasso_to_microstates(pops, pH=5.0, input_charge=0, reference="CC(=O)O")
    assert [m.smiles for m in ms] == ["CC(=O)O", "CC(=O)[O-]"]  # input first, zero pops dropped
    assert ms[0].dg0 == 0.0 and ms[1].n_h == -1 and ms[1].charge == -1
    assert ms[1].dg0 == pytest.approx(model._ln10kt(298.15) * 4.76)
    assert P.populations(ms, 5.0)[0] == pytest.approx([1 / (1 + r), r / (1 + r)])
    assert P.populations(ms, 4.76)[0] == pytest.approx([0.5, 0.5])
    # input state not returned: the lowest dg0 becomes the reference
    ms = P.pkasso_to_microstates(pops[:1], pH=5.0, input_charge=0, reference="CC(=O)O")
    assert len(ms) == 1 and ms[0].dg0 == 0.0
    assert P.pkasso_to_microstates([("C", 0, 0.0)], 7.0, 0) == []


class _FakePkasso(P.PkassoBackend):
    """PkassoBackend with pKasso replaced by fixed populations."""

    def __init__(self, pH=7.4, table=None):
        self.pH, self.table = pH, table or {}

    def populations_at_pH(self, smiles):
        if smiles not in self.table:
            raise RuntimeError("pKasso failed: unknown")
        return self.table[smiles]


def test_pkasso_backend_with_prepare_states():
    table = {"CCN": [("CC[NH3+]", 1, 0.999), ("CCN", 0, 0.001)]}
    rows, failed = P.prepare_states([("ethylamine", "CCN"), ("thiol", "CCS")], _FakePkasso(table=table))
    assert [r["smiles"] for r in rows] == ["CC[NH3+]"]  # 0.001 < min_pop
    assert rows[0]["pop_raw"] == pytest.approx(0.999)
    assert failed[0][0] == "thiol" and failed[0][2].startswith("backend_error:")


def test_conformers_worker_returns_plain_data():
    mol, ranked = pipeline.conformers(("CC(=O)[O-]", 5, 42, 0.5))
    assert mol.GetNumConformers() >= 1 and ranked
    energies = [e for _, e, _ in ranked]
    assert energies == sorted(energies)
    assert {ff for *_, ff in ranked} == {"MMFF94"}


def test_cli_end_to_end_mock(tmp_path):
    inp = tmp_path / "mols.smi"
    inp.write_text("# comment\nCC(=O)O acetic\nC1CNCCN1 piperazine\nC1CC broken\n")
    prefix = tmp_path / "out"
    rc = pipeline.main(["-i", str(inp), "-o", str(prefix), "--backend", "mock",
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


# ---------------------------------------------------------------- PDF report
def test_report_curves_and_macrostates():
    from rdworks.proton import report

    acetic = P.MockBackend().microstates(Chem.MolFromSmiles("CC(=O)O"))
    grid = report.ph_grid()
    assert grid[0] == 0.0 and grid[-1] == 14.0 and len(grid) == 281
    for pops in report.population_curves(acetic, grid):
        assert math.isclose(sum(pops), 1.0)
    # mock carboxylic acid pKa 4.5: average charge -0.5 at pH 4.5
    (q,) = report.average_charge(acetic, [P.MockBackend.PKA_ACID])
    assert math.isclose(q, -0.5, abs_tol=1e-6)
    macro = report.macrostate_populations(acetic, 6.5)
    assert list(macro) == [-1, 0] and math.isclose(macro[-1], 1 / (1 + 10**-2.0))
    img = report._drawing("CC(=O)[O-]")
    assert img is not None and img.ndim == 3 and img[..., :3].min() < 0.5  # something drawn


def test_report_cli_mock(tmp_path):
    inp = tmp_path / "mols.smi"
    inp.write_text("CC(=O)O acetic\nC1CNCCN1 piperazine\nC1CC broken\n")
    pdf = tmp_path / "report.pdf"
    rc = pipeline.main(["-i", str(inp), "-o", str(tmp_path / "out"), "--backend", "mock",
                        "--no-3d", "--report", str(pdf)])  # fmt: skip
    assert rc == 0
    assert pdf.read_bytes().startswith(b"%PDF")


def test_microstates_cli_report(tmp_path, monkeypatch, capsys):
    from rdworks.proton import cli

    monkeypatch.setattr(backends, "get_backend", lambda name, **kw: P.MockBackend())
    inp = tmp_path / "mols.smi"
    inp.write_text("CC(=O)O acetic\nC1CNCCN1 piperazine\n")
    pdf = tmp_path / "ms.pdf"
    assert cli.main(["microstates", str(inp), "--report", str(pdf)]) == 0
    rows = _read_csv(capsys.readouterr().out)  # comma-separated on stdout
    assert {r["id"] for r in rows} == {"acetic", "piperazine"}
    assert pdf.read_bytes().startswith(b"%PDF")


def test_import_rdworks_is_lazy():
    import subprocess
    import sys

    code = ("import sys, rdworks.proton.cli; "
            "print(sorted(m for m in ('pandas', 'scipy', 'ase', 'networkx', 'matplotlib') "
            "if m in sys.modules))")  # fmt: skip
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
    import rdworks

    assert rdworks.Mol is __import__("rdworks.mol", fromlist=["Mol"]).Mol
    with pytest.raises(AttributeError):
        rdworks.NoSuchName


def test_write_report_pages(tmp_path):
    from rdworks.proton import report

    mock = P.MockBackend()
    ensembles = [(n, s, mock.microstates(Chem.MolFromSmiles(s)))
                 for n, s in [("acetic", "CC(=O)O"), ("piperazine", "C1CNCCN1")]]  # fmt: skip
    ensembles.append(("empty", "C", []))  # molecules without states are skipped
    # 4 pages (microstates, populations, ionizable sites, macrostate) per molecule
    assert report.write_report(ensembles, tmp_path / "r.pdf") == 8


def test_report_ionizable_sites():
    from rdworks.proton import report

    mock = P.MockBackend()
    grid = report.ph_grid(step=0.01)

    def site_pkas(smiles):
        states = mock.microstates(Chem.MolFromSmiles(smiles))
        sites, q = report.ionizable_sites(states)
        assert all(c is not None for c in q)
        curves = report.site_charge_curves(states, q, grid)
        ref = Chem.MolFromSmiles(states[0].smiles)
        return {report._site_label(ref, s): report.half_crossings(grid, [c[k] for c in curves])
                for k, s in enumerate(sites)}  # fmt: skip

    # the two carboxylate oxygens are one site, titrating at the mock acid pKa
    (acid,) = site_pkas("CC(=O)O").items()
    assert acid[0].count("O") == 2 and acid[1] == pytest.approx([P.MockBackend.PKA_ACID], abs=0.01)
    # GABA: one amine and one carboxylate site; their charges sum to the net charge
    gaba = site_pkas("NCCCC(=O)O")
    assert sorted(k[0] for k in gaba) == ["N", "O"] and all(len(v) == 1 for v in gaba.values())
    states = mock.microstates(Chem.MolFromSmiles("NCCCC(=O)O"))
    _, q = report.ionizable_sites(states)
    assert all(sum(c) == s.charge for c, s in zip(q, states))
    # a single neutral state has no ionizable site
    assert report.ionizable_sites(mock.microstates(Chem.MolFromSmiles("CCO")))[0] == []
    assert report.half_crossings([0.0, 1.0, 2.0], [1.0, 0.0, -1.0]) == [0.5, 1.5]


def test_prepare_states_collects_ensembles():
    ensembles = []
    rows, failed = pipeline.prepare_states(
        [("acetic", "CC(=O)O"), ("broken", "C1CC")], P.MockBackend(), ensembles=ensembles
    )
    assert [(n, s) for n, s, _ in ensembles] == [("acetic", "CC(=O)O")]
    assert {st.smiles for st in ensembles[0][2]} == {"CC(=O)O", "CC(=O)[O-]"}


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


# ---------------------------------------------------------------- rdworks CLI
from rdworks.proton import cli  # noqa: E402


def test_select_states_asymmetric_charge_window():
    ln = model._ln10kt(298.15)
    states = [  # acid pKa 4, base pKa 9: anion and zwitterion-like states at pH 7.4
        P.Microstate("NCC(=O)O", 0, 0.0),
        P.Microstate("NCC(=O)[O-]", -1, ln * 4.0),
        P.Microstate("[NH3+]CC(=O)O", 1, -ln * 9.0),
        P.Microstate("[NH3+]CC(=O)[O-]", 0, ln * 4.0 - ln * 9.0),
    ]
    kept, flags, _ = P.select_states(states, 7.4, min_pop=0.0, cum_pop=1.0,
                                     min_charge=0, max_charge=1)  # fmt: skip
    assert all(0 <= k["charge"] <= 1 for k in kept[1:]) and flags == []
    assert -1 not in {k["charge"] for k in kept}
    with pytest.raises(ValueError):
        P.select_states(states, 7.4, min_charge=1, max_charge=0)


def test_cli_parser_defaults():
    a = cli.build_parser().parse_args(["microstates", "mols.smi"])
    assert (a.max_states, a.min_pop, a.pH, a.max_charge, a.min_charge) == (4, 0.3, 7.4, 1, -1)
    assert a.func is cli.microstates


@pytest.mark.parametrize("bad", [["--min-pop", "1.5"], ["--max-states", "0"]])
def test_cli_rejects_bad_options(bad, capsys):
    with pytest.raises(SystemExit) as exc:
        cli.build_parser().parse_args(["microstates", "mols.smi", *bad])
    assert exc.value.code == 2


@pytest.fixture
def mock_cli_backend(monkeypatch):
    calls = {}

    def fake_get_backend(name, **kw):
        calls.update(name=name, **kw)
        return P.MockBackend()

    monkeypatch.setattr(backends, "get_backend", fake_get_backend)
    return calls


def _read_csv(text):
    return list(csv.DictReader(text.splitlines()))


def test_cli_microstates_mock(tmp_path, capsys, mock_cli_backend):
    smi = tmp_path / "mols.smi"
    smi.write_text("CC(=O)O acetic\nC1CNCCN1 piperazine\nC1CC broken\n")
    assert cli.main(["microstates", str(smi)]) == 0
    rows = _read_csv(capsys.readouterr().out)
    assert list(rows[0]) == cli.OUTPUT_COLUMNS
    by_id = {}
    for r in rows:
        by_id.setdefault(r["id"], []).append(r)
    assert set(by_id) == {"acetic", "piperazine"}
    assert [r["smiles"] for r in by_id["acetic"]] == ["CC(=O)[O-]"]
    for r in rows:
        assert -1 <= int(r["charge"]) <= 1 or "dominant_state_overcharged" in r["flags"]
        assert r["state"] == "0" or float(r["population"]) >= 0.3
    # pKasso (MolGpKa) is the default model, evaluated at the target pH
    assert mock_cli_backend == {"name": "pkasso", "pH": 7.4, "nthreads": 0}


def test_cli_microstates_unipka_backend_options(tmp_path, capsys, mock_cli_backend):
    smi = tmp_path / "mols.smi"
    smi.write_text("CC(=O)O acetic\n")
    assert cli.main(["microstates", str(smi), "--backend", "unipka", "--device", "cpu"]) == 0
    assert mock_cli_backend["name"] == "unipka" and mock_cli_backend["gpu"] is False
    # enumeration always covers at least -2..+2; the window only filters the selection
    assert (mock_cli_backend["min_formal_charge"], mock_cli_backend["max_formal_charge"]) == (-2, 2)


def test_cli_microstates_pkasso_backend_options(tmp_path, capsys, mock_cli_backend):
    smi = tmp_path / "mols.smi"
    smi.write_text("CC(=O)O acetic\n")
    assert cli.main(["microstates", str(smi), "--backend", "pkasso", "--pH", "5.5",
                     "--threads", "2"]) == 0  # fmt: skip
    assert mock_cli_backend == {"name": "pkasso", "pH": 5.5, "nthreads": 2}


def test_cli_microstates_options_and_output_file(tmp_path, mock_cli_backend):
    smi = tmp_path / "mols.smi"
    smi.write_text("NCCCC(=O)O gaba\n")
    out = tmp_path / "out.csv"
    args = ["microstates", str(smi), "--pH", "2.0", "--min-pop", "0.01", "--max-states", "2",
            "--min-charge", "0", "--max-charge", "3", "-o", str(out), "--backend", "unipka"]  # fmt: skip
    assert cli.main(args) == 0
    rows = list(csv.DictReader(open(out)))  # .csv -> comma-separated
    assert 1 <= len(rows) <= 2 and rows[0]["charge"] == "1"  # cation dominates at pH 2
    assert all(0 <= int(r["charge"]) <= 3 for r in rows)
    assert mock_cli_backend["max_formal_charge"] == 3


def test_cli_microstates_errors(tmp_path, mock_cli_backend):
    with pytest.raises(SystemExit) as exc:
        cli.main(["microstates", str(tmp_path / "missing.smi")])
    assert exc.value.code == 2
    smi = tmp_path / "mols.smi"
    smi.write_text("CCO\n")
    with pytest.raises(SystemExit) as exc:
        cli.main(["microstates", str(smi), "--min-charge", "1", "--max-charge", "0"])
    assert exc.value.code == 2
    smi.write_text("C1CC broken\n")
    assert cli.main(["microstates", str(smi)]) == 1  # nothing could be processed


def test_console_script_is_declared():
    import tomllib

    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text())["project"]["scripts"]
    assert scripts["rdworks"] == "rdworks.proton.cli:main"


def test_package_layout():
    # the package re-exports the public API of its modules
    assert P.Microstate is model.Microstate and P.populations is model.populations
    assert P.get_backend is backends.get_backend and P.PkassoBackend is backends.PkassoBackend
    assert P.prepare_states is pipeline.prepare_states
    assert set(P.__all__) <= set(dir(P))


# ---------------------------------------------------------------- real pKasso (MolGpKa) model
@pytest.fixture(scope="module")
def pkasso_backend():
    pytest.importorskip("pkasso")
    return P.PkassoBackend(pH=7.4, nthreads=1)


@pytest.mark.parametrize("smiles, expected", [("CC(=O)O", 4.76), ("c1ccncc1", 5.23), ("CN", 10.63)])
def test_pkasso_model_pka(smiles, expected):
    pytest.importorskip("pkasso")
    # evaluate near the expected pKa so both states are within pKasso's cutoff
    states = P.PkassoBackend(pH=expected, nthreads=1).microstates(P.standardize(smiles))
    pkas = _half_charge_pkas(states, lo=0.005)  # off-grid: MolGpKa pKas have 2 decimals
    assert min(abs(p - expected) for p in pkas) < 1.0


def test_pkasso_model_matches_pkasso_at_other_pH(pkasso_backend):
    mol = P.standardize("NCC(=O)O")
    states = pkasso_backend.microstates(mol)
    assert states[0].smiles == "NCC(=O)O" and states[0].dg0 == 0.0
    at_pH3 = P.PkassoBackend(pH=3.0, nthreads=1).populations_at_pH("NCC(=O)O")
    direct = {s: p for s, _, p in at_pH3}
    pops, _ = P.populations(states, 3.0)
    for s, p in zip(states, pops):
        assert p == pytest.approx(direct.get(s.smiles, 0.0), abs=1e-3)


def test_pkasso_backend_import_without_syntax_warning(tmp_path):
    # svgutils (imported by pkasso) warns when compiled; PkassoBackend hides it.
    # A fresh bytecode cache forces the compile; -W error turns any leak into a failure.
    import subprocess
    import sys

    pytest.importorskip("pkasso")
    env = {**os.environ, "PYTHONPYCACHEPREFIX": str(tmp_path / "pycache")}
    env.pop("PYTHONDONTWRITEBYTECODE", None)
    code = "from rdworks.proton import PkassoBackend; PkassoBackend()"
    out = subprocess.run([sys.executable, "-W", "error::SyntaxWarning", "-c", code],
                         env=env, capture_output=True, text=True)  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert "SyntaxWarning" not in out.stderr


def test_cli_microstates_pkasso_model(tmp_path, capsys):
    pytest.importorskip("pkasso")
    smi = tmp_path / "mols.smi"
    smi.write_text("CC(=O)O acetic\nC1CNCCN1 piperazine\n")
    assert cli.main(["microstates", str(smi), "--backend", "pkasso", "--threads", "1"]) == 0
    top = {r["id"]: r for r in _read_csv(capsys.readouterr().out) if r["state"] == "0"}
    assert top["acetic"]["smiles"] == "CC(=O)[O-]"
    assert top["piperazine"]["smiles"] == "C1C[NH2+]CCN1"


def test_cli_microstates_unipka_model(tmp_path, capsys):
    model_dir = _model_dir()
    smi = tmp_path / "mols.smi"
    smi.write_text("CC(=O)O acetic\nC1CNCCN1 piperazine\n")
    common = ["microstates", str(smi), "--model-dir", str(model_dir), "--device", "cpu"]
    assert cli.main(common) == 0
    top = {r["id"]: r for r in _read_csv(capsys.readouterr().out) if r["state"] == "0"}
    assert top["acetic"]["smiles"] == "CC(=O)[O-]"
    assert top["piperazine"]["smiles"] == "C1C[NH2+]CCN1"
    # pH 3 is ~1.6 units below the acetic acid pKa: ~98% neutral, no O-protonated states
    assert cli.main([*common, "--pH", "3", "--min-pop", "0.001", "--max-charge", "2"]) == 0
    acetic = [r for r in _read_csv(capsys.readouterr().out) if r["id"] == "acetic"]
    assert acetic[0]["smiles"] == "CC(=O)O" and float(acetic[0]["population"]) > 0.95
    assert not any("[OH" in r["smiles"] for r in acetic)
