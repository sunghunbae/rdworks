"""Protomer-ensemble preparation for virtual screening (rdworks.proton).

Stages:
    1. Standardize (cleanup, largest organic fragment, neutralize, stereo).
    2. Microstate free energies from a pKa backend (rdworks.proton.backends:
       Uni-pKa, pKasso/MolGpKa, or a mock).
    3. Boltzmann populations at the target pH (rdworks.proton.model).
    4. Filters: population cutoff, cumulative coverage, max states, max |net charge|.
    5. Per-state 3D conformers (ETKDGv3 + MMFF94, UFF fallback), written to SDF.

Usage:
    python -m rdworks.proton -i mols.smi -o out --pH 7.4                   # pKasso (MolGpKa)
    python -m rdworks.proton -i mols.smi -o out --pH 7.4 --backend unipka  # Uni-pKa
    python -m rdworks.proton -i mols.smi -o out --report out.pdf           # + PDF report
    (mols.smi: "SMILES name" per line, or a CSV with columns smiles,id)
"""

from __future__ import annotations

import argparse
import csv
import functools
import itertools
import logging
import math
import multiprocessing
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

from rdworks.proton.backends import PkaBackend, get_backend
from rdworks.proton.model import MOLECULE_ERRORS, Microstate, populations

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Stage 1: standardization
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _standardizers():
    return (
        rdMolStandardize.LargestFragmentChooser(preferOrganic=True),
        rdMolStandardize.Uncharger(),
    )


def standardize(smiles: str) -> Chem.Mol | None:
    """Cleanup, keep the largest organic fragment, neutralize, and assign stereo.

    Tautomer canonicalization is deliberately omitted: it can change the input
    form the pKa model expects.

    Args:
        smiles (str): input SMILES.

    Returns:
        Chem.Mol | None: standardized molecule, or None if it cannot be parsed.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    chooser, uncharger = _standardizers()
    try:
        mol = rdMolStandardize.Cleanup(mol)
        mol = chooser.choose(mol)
        mol = uncharger.uncharge(mol)
    except (ValueError, RuntimeError):  # RDKit sanitization errors are ValueErrors
        return None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol


# --------------------------------------------------------------------------
# Stages 3-4: populations (rdworks.proton.model) and filters
# --------------------------------------------------------------------------
def select_states(
    states: Sequence[Microstate],
    pH: float,
    T: float = 298.15,
    min_pop: float = 0.02,
    cum_pop: float = 0.98,
    max_states: int = 4,
    max_abs_charge: int = 1,
    min_coverage: float = 0.9,
    *,
    min_charge: int | None = None,
    max_charge: int | None = None,
) -> tuple[list[dict], list[str], float]:
    """Select the states to dock.

    * The dominant state is always kept (flagged if outside the charge window).
    * Other states need min_charge <= charge <= max_charge and population >= min_pop;
      the window defaults to -max_abs_charge..+max_abs_charge.
    * Selection stops at max_states or once cum_pop of the raw ensemble is covered.

    Returns:
        tuple[list[dict], list[str], float]: kept states (sorted by population, with
        pop_raw and pop_renorm), flags, and the population coverage of the kept states.
    """
    lo = -max_abs_charge if min_charge is None else min_charge
    hi = max_abs_charge if max_charge is None else max_charge
    if lo > hi:
        raise ValueError(f"min_charge ({lo}) > max_charge ({hi})")
    pops, grel = populations(states, pH, T)
    ranked = sorted(zip(states, pops, grel), key=lambda x: -x[1])
    kept, cum, flags = [], 0.0, []
    for rank, (s, p, g) in enumerate(ranked):
        if rank == 0:
            if not lo <= s.charge <= hi:
                flags.append("dominant_state_overcharged")
        else:
            if len(kept) >= max_states or cum >= cum_pop:
                break
            if not lo <= s.charge <= hi or p < min_pop:
                continue
        kept.append(dict(smiles=s.smiles, charge=s.charge, n_h=s.n_h, pop_raw=p, dg_rel=g))
        cum += p
    if cum < min_coverage:
        flags.append("low_coverage")
    for k in kept:
        k["pop_renorm"] = k["pop_raw"] / cum
    return kept, flags, cum


def _chunks(items: Iterable, size: int) -> Iterator[list]:
    it = iter(items)
    while chunk := list(itertools.islice(it, size)):
        yield chunk


def _score(backend: PkaBackend, parsed: list, T: float, failed: list) -> list:
    """Microstates of a batch; on error, retry one molecule at a time to isolate it."""
    if not parsed:
        return []
    try:
        return list(zip(parsed, backend.microstates_batch([m for *_, m in parsed], T)))
    except MOLECULE_ERRORS as exc:
        if len(parsed) == 1:
            name, smi, _ = parsed[0]
            logger.warning("%s: pKa backend failed: %s", name, exc)
            failed.append((name, smi, f"backend_error:{exc}"))
            return []
        logger.info("batch of %d failed (%s); retrying one by one", len(parsed), exc)
        return [r for item in parsed for r in _score(backend, [item], T, failed)]


def prepare_states(
    records: Iterable[tuple[str, str]],
    backend: PkaBackend,
    pH: float = 7.4,
    T: float = 298.15,
    min_pop: float = 0.02,
    cum_pop: float = 0.98,
    max_states: int = 4,
    max_abs_charge: int = 1,
    min_coverage: float = 0.9,
    batch_size: int = 64,
    *,
    min_charge: int | None = None,
    max_charge: int | None = None,
    ensembles: list | None = None,
) -> tuple[list[dict], list[tuple[str, str, str]]]:
    """Stages 1-4 for (name, SMILES) records.

    Runs in the calling process (a GPU model must not be forked); the backend is
    called once per `batch_size` molecules. `min_charge`/`max_charge` set an
    asymmetric charge window (see `select_states`). If `ensembles` is a list, the
    (name, input SMILES, all microstates) of each scored molecule are appended to it
    (e.g. for `rdworks.proton.report.write_report`).

    Returns:
        tuple[list[dict], list[tuple[str, str, str]]]: state rows and (name, SMILES, reason)
        of the molecules that failed.
    """
    rows, failed = [], []
    for chunk in _chunks(records, max(1, batch_size)):
        parsed = []
        for name, smi in chunk:
            mol = standardize(smi)
            if mol is None:
                failed.append((name, smi, "parse_failed"))
            else:
                parsed.append((name, smi, mol))
        for (name, smi, _), states in _score(backend, parsed, T, failed):
            if not states:
                failed.append((name, smi, "no_microstates"))
                continue
            if ensembles is not None:
                ensembles.append((name, smi, states))
            kept, flags, cov = select_states(
                states, pH, T, min_pop, cum_pop, max_states, max_abs_charge, min_coverage,
                min_charge=min_charge, max_charge=max_charge,
            )  # fmt: skip
            for j, k in enumerate(kept):
                k.update(id=name, input_smiles=smi, state=j, coverage=cov, flags=";".join(flags))
                rows.append(k)
    return rows, failed


# --------------------------------------------------------------------------
# Stage 5: conformers
# --------------------------------------------------------------------------
def conformers(task: tuple[str, int, int, float]) -> tuple[Chem.Mol | None, list[tuple[int, float, str]]]:
    """Embed (ETKDGv3) and minimize (MMFF94, else UFF) the conformers of one state.

    Runs in worker processes, so it returns plain data (RDKit properties would not
    survive pickling without changing global RDKit settings).

    Args:
        task (tuple[str, int, int, float]): SMILES, number of conformers, seed, RMS prune threshold.

    Returns:
        tuple[Chem.Mol | None, list[tuple[int, float, str]]]: the molecule with Hs and all
        conformers, and (conformer id, energy in kcal/mol, force field) sorted by energy.
    """
    smiles, n_confs, seed, rms = task
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, []
    mol = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    ps.pruneRmsThresh = rms
    ps.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol, n_confs, ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, n_confs, ps))
    if not cids:
        return mol, []
    if AllChem.MMFFHasAllMoleculeParams(mol):
        res, ff = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000), "MMFF94"
    elif AllChem.UFFHasAllMoleculeParams(mol):
        res, ff = AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=2000), "UFF"
    else:
        res, ff = [(0, math.nan)] * len(cids), "none"
    ranked = sorted(zip(cids, (e for _, e in res)), key=lambda x: (math.isnan(x[1]), x[1]))
    return mol, [(cid, float(e), ff) for cid, e in ranked]


def write_conformers(
    rows: Sequence[dict],
    path: str | Path,
    n_confs: int = 20,
    seed: int = 42,
    rms_prune: float = 0.5,
    nproc: int = 4,
) -> int:
    """Stage 5: write conformers of the selected states to an SDF file.

    Returns:
        int: number of conformers written.
    """
    tasks = [(r["smiles"], n_confs, seed, rms_prune) for r in rows]
    n = 0
    writer = Chem.SDWriter(str(path))
    pool = None
    try:
        if nproc > 1 and len(tasks) > 1:
            # spawn, not fork: the parent may hold a (CUDA) torch model and its threads
            pool = multiprocessing.get_context("spawn").Pool(nproc)
            chunksize = max(1, min(8, len(tasks) // (4 * nproc)))
            results = pool.imap(conformers, tasks, chunksize=chunksize)
        else:
            results = map(conformers, tasks)
        for r, (mol, ranked) in zip(rows, results):
            for rank, (cid, energy, ff) in enumerate(ranked):
                m = Chem.Mol(mol, False, cid)
                m.SetProp("_Name", f"{r['id']}_s{r['state']}_c{rank}")
                m.SetProp("parent_id", str(r["id"]))
                m.SetIntProp("state", r["state"])
                m.SetIntProp("conf_rank", rank)
                m.SetIntProp("net_charge", r["charge"])
                m.SetDoubleProp("pop_renorm", r["pop_renorm"])
                m.SetDoubleProp("pop_raw", r["pop_raw"])
                m.SetDoubleProp("ff_energy", energy)
                m.SetProp("ff", ff)
                m.SetProp("flags", r["flags"])
                writer.write(m)
                n += 1
    finally:
        writer.close()
        if pool is not None:
            pool.close()
            pool.join()
    return n


# --------------------------------------------------------------------------
# I/O + driver
# --------------------------------------------------------------------------
STATE_COLUMNS = [
    "id", "state", "smiles", "charge", "n_h", "pop_raw", "pop_renorm",
    "dg_rel", "coverage", "flags", "input_smiles",
]  # fmt: skip


def read_input(path: str | Path) -> Iterator[tuple[str, str]]:
    """(name, SMILES) from a CSV (columns smiles, id) or a 'SMILES name' file."""
    path = str(path)
    with open(path, newline="") as fh:
        if path.endswith(".csv"):
            for i, r in enumerate(csv.DictReader(fh)):
                smi = r.get("smiles") or r.get("SMILES")
                if smi:
                    yield r.get("id") or r.get("name") or f"mol{i}", smi
        else:
            for i, line in enumerate(fh):
                parts = line.split()
                if parts and not parts[0].startswith("#"):
                    yield (parts[1] if len(parts) > 1 else f"mol{i}"), parts[0]


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m rdworks.proton",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--out-prefix", default="protomers")
    ap.add_argument("--backend", choices=["mock", "pkasso", "unipka"], default="pkasso",
                    help="pKa model: pkasso (MolGpKa, MIT; default) or unipka (CC BY-NC weights)")  # fmt: skip
    ap.add_argument("--pH", type=float, default=7.4)
    ap.add_argument("--temp", type=float, default=298.15)
    ap.add_argument("--min-pop", type=float, default=0.02)
    ap.add_argument("--cum-pop", type=float, default=0.98)
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--max-states", type=int, default=4)
    ap.add_argument("--max-abs-charge", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64, help="molecules per model call")
    ap.add_argument("--report", default=None, metavar="PDF",
                    help="also write a PDF report: every microstate (2D drawing, SMILES, "
                         "populations at pH 1.2/6.5/7.4, population vs pH) and the "
                         "macrostate (average charge vs pH)")  # fmt: skip
    g = ap.add_argument_group("Uni-pKa")
    g.add_argument("--model-dir", default=None, help="checkpoint cache directory")
    g.add_argument("--folds", type=int, nargs="+", default=[1], help="model folds (0-4) to average")
    g.add_argument("--device", choices=["auto", "cpu", "gpu"], default="auto")
    g.add_argument("--charge-range", type=int, nargs=2, default=[-2, 2], metavar=("MIN", "MAX"),
                   help="net charges enumerated")  # fmt: skip
    g.add_argument("--protomer-rule", choices=["default", "simple"], default="default")
    g.add_argument("--max-microstates", type=int, default=256)
    c = ap.add_argument_group("conformers")
    c.add_argument("--n-confs", type=int, default=20)
    c.add_argument("--rms-prune", type=float, default=0.5)
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--nproc", type=int, default=4)
    c.add_argument("--no-3d", action="store_true", help="only write the state table")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    """Command-line entry point; writes <prefix>_states.csv, _failed.csv, _confs.sdf,
    and the --report PDF."""
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    RDLogger.DisableLog("rdApp.*")  # application-level choice, not done on import

    kw = {}
    if a.backend == "pkasso":
        kw = {"pH": a.pH}
    if a.backend == "unipka":
        kw = dict(
            model_dir=a.model_dir,
            folds=a.folds,
            gpu={"auto": None, "cpu": False, "gpu": True}[a.device],
            min_formal_charge=a.charge_range[0],
            max_formal_charge=a.charge_range[1],
            protomer_rule=a.protomer_rule,
            max_microstates=a.max_microstates,
        )
    backend = get_backend(a.backend, **kw)
    ensembles = [] if a.report else None
    rows, failed = prepare_states(
        read_input(a.input), backend, a.pH, a.temp, a.min_pop, a.cum_pop,
        a.max_states, a.max_abs_charge, a.min_coverage, a.batch_size,
        ensembles=ensembles,
    )  # fmt: skip

    with open(f"{a.out_prefix}_states.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=STATE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(f"{a.out_prefix}_failed.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("id", "smiles", "reason"), *failed])
    logger.info(
        "%d protomer states from %d molecules; %d failed",
        len(rows), len({r["id"] for r in rows}), len(failed),
    )  # fmt: skip

    if a.report:
        from rdworks.proton.report import write_report  # matplotlib only when needed

        note = f"pKa model: {a.backend}; T = {a.temp:g} K"
        if a.backend == "pkasso":
            note += (f"; pKasso states evaluated at pH {a.pH:g}, populations at other pH "
                     "from their free energies")  # fmt: skip
        n_pages = write_report(ensembles, a.report, pH=a.pH, T=a.temp, note=note)
        logger.info("%d-page report of %d molecules written to %s",
                    n_pages, len(ensembles), a.report)  # fmt: skip

    if not a.no_3d:
        n = write_conformers(
            rows, f"{a.out_prefix}_confs.sdf", a.n_confs, a.seed, a.rms_prune, a.nproc
        )
        logger.info("%d conformers written to %s_confs.sdf", n, a.out_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
