#!/usr/bin/env python
"""Protomer-ensemble preparation for virtual screening.

Stages:
    1. Standardize (cleanup, largest organic fragment, neutralize, stereo).
    2. Microstate free energies from a pKa backend (Uni-pKa or a mock).
    3. Boltzmann populations at the target pH.
    4. Filters: population cutoff, cumulative coverage, max states, max |net charge|.
    5. Per-state 3D conformers (ETKDGv3 + MMFF94, UFF fallback), written to SDF.

Free-energy convention (what a backend returns):
    Each microstate i has
        n_h: protons gained (+) or lost (-) relative to the input state
        dg0: free energy (kcal/mol) of the input -> state i reaction at pH 0
             (proton activity = 1); the input state has dg0 = 0 and n_h = 0.
    At a given pH, G_i(pH) = dg0_i + n_h_i * RT ln(10) * pH.
    Check: for HA <-> A- + H+ with HA as the input, A- has n_h = -1 and
    dg0 = +RT ln(10) pKa, so G_HA(pH) = G_A-(pH) exactly when pH = pKa.

Uni-pKa backend:
    Microstates are enumerated with `rdworks.microstate.StateNetwork` (Uni-pKa
    protonation templates) and scored with the Uni-pKa free-energy model from
    `unipkainfer` (`pip install rdworks[unipka]`). The model returns dimensionless
    standard free energies G_i (units of kT at 298.15 K) whose pH dependence is
    G_i + n_i ln(10) (pH - 6.4579), 6.4579 being the mean of its training pKa
    targets; the backend converts them to the convention above. The checkpoint
    (~570 MB) is downloaded from Hugging Face on first use. The weights were
    trained on the IUPAC Dissociation Constants dataset (CC BY-NC 4.0), so
    commercial use needs additional permission from the rights holders.

Usage:
    python -m rdworks.unipka.proton -i mols.smi -o out --pH 7.4 --backend unipka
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
from dataclasses import dataclass
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

logger = logging.getLogger(__name__)

R_KCAL = 0.0019872041  # kcal/(mol K)
LN10 = math.log(10.0)
# Uni-pKa free energies are referenced to the mean pKa of its training targets:
# G_i(pH) / kT = G_i + n_i ln(10) (pH - UNIPKA_PH_REFERENCE), as in pkasso.
UNIPKA_PH_REFERENCE = 6.457855284082695

# errors that skip one molecule instead of stopping a campaign
_MOLECULE_ERRORS = (ValueError, RuntimeError, KeyError, IndexError)


def _ln10kt(T: float) -> float:
    return R_KCAL * T * LN10


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class Microstate:
    """One protonation microstate.

    Attributes:
        smiles (str): canonical isomeric SMILES of the protomer.
        n_h (int): protons gained (+) or lost (-) relative to the input state.
        dg0 (float): free energy (kcal/mol) at pH 0 relative to the input state.
        charge (int | None): net formal charge; computed from `smiles` once if not given.
    """

    smiles: str
    n_h: int
    dg0: float
    charge: int | None = None

    def __post_init__(self) -> None:
        if self.charge is None:
            mol = Chem.MolFromSmiles(self.smiles)
            if mol is None:
                raise ValueError(f"invalid microstate SMILES: {self.smiles}")
            self.charge = Chem.GetFormalCharge(mol)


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
# Stage 2: pKa backends
# --------------------------------------------------------------------------
class PkaBackend:
    """Base class of pKa backends; see the free-energy convention in the module docstring."""

    def microstates(self, mol: Chem.Mol, T: float = 298.15) -> list[Microstate]:
        """Microstates of one molecule; the first one is the input state."""
        raise NotImplementedError

    def microstates_batch(
        self, mols: Sequence[Chem.Mol], T: float = 298.15
    ) -> list[list[Microstate]]:
        """Microstates of several molecules (override to batch model calls)."""
        return [self.microstates(mol, T) for mol in mols]


def unipka_to_microstates(
    states: Sequence[tuple[str, int]],
    free_energies: Sequence[float],
    T: float = 298.15,
) -> list[Microstate]:
    """Convert Uni-pKa standard free energies to the convention of this module.

    Args:
        states (Sequence[tuple[str, int]]): (SMILES, formal charge); the first is the input state.
        free_energies (Sequence[float]): Uni-pKa standard free energies (kT) of `states`.
        T (float): temperature (K). Uni-pKa energies are for 298.15 K; other temperatures
            only rescale kT.

    Returns:
        list[Microstate]: microstates with n_h and dg0 (kcal/mol) relative to the input.
    """
    if len(states) != len(free_energies):
        raise ValueError(f"{len(states)} states but {len(free_energies)} free energies")
    if not states:
        return []
    kt = R_KCAL * T
    q0, g0 = states[0][1], free_energies[0]
    out = []
    for (smiles, charge), g in zip(states, free_energies):
        n_h = charge - q0
        dg0 = kt * ((g - g0) - n_h * LN10 * UNIPKA_PH_REFERENCE)
        out.append(Microstate(smiles, n_h, dg0, charge))
    return out


class UniPkaBackend(PkaBackend):
    """Uni-pKa (https://github.com/dptech-corp/Uni-pKa) through `unipkainfer`.

    Microstates come from `rdworks.microstate.StateNetwork` (Uni-pKa protonation
    templates, no tautomers); free energies come from the Uni-pKa model, which is
    loaded once per process and called once per batch of molecules.

    Args:
        model_dir (str | Path | None): checkpoint cache; defaults to the unipkainfer user data dir.
        folds (Sequence[int]): model folds (0-4) to average. Defaults to (1,).
        gpu (bool | None): True/False to force GPU/CPU; None uses CUDA when available.
        nthreads (int | None): RDKit threads for the model's conformers (0 = all).
        min_formal_charge (int): lowest net charge enumerated. Defaults to -2.
        max_formal_charge (int): highest net charge enumerated. Defaults to +2.
        protomer_rule (str): 'default' or 'simple' Uni-pKa templates.
        max_microstates (int): molecules with more microstates fail (cost guard).
        drop_unreasonable (bool): drop enumerated states outside the model's training
            domain (`rdworks.microstate.UnreasonablePatterns`, matched with explicit Hs,
            plus amide anions on sp3-only nitrogens such as piperazine [N-], and
            O-protonated cations such as C=[OH+] or [OH2+]); the model otherwise assigns
            them spuriously low free energies. Defaults to True.
    """

    _OUT_OF_DOMAIN = (
        # aliphatic amide anion: [N-] bonded only to sp3 carbons / H (pKa ~ 35)
        Chem.MolFromSmarts("[N-;!$(N~[!CX4;!#1])]"),
        # O-protonated cation (protonated carbonyl, acid, alcohol, ether; pKa < 0)
        Chem.MolFromSmarts("[O+;!H0]"),
    )

    def __init__(
        self,
        model_dir: str | Path | None = None,
        folds: Sequence[int] = (1,),
        gpu: bool | None = None,
        nthreads: int | None = None,
        min_formal_charge: int = -2,
        max_formal_charge: int = 2,
        protomer_rule: str = "default",
        max_microstates: int = 256,
        drop_unreasonable: bool = True,
    ) -> None:
        try:
            import unipkainfer
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "the Uni-pKa backend needs unipkainfer: pip install 'rdworks[unipka]'"
            ) from exc
        kw = {"folds": tuple(folds), "gpu": gpu}
        if model_dir is not None:
            kw["model_dir"] = Path(model_dir)
        if nthreads is not None:
            kw["nthreads"] = nthreads
        self.config = unipkainfer.UnipkaFreeEnergyConfig(**kw)
        self._predict = unipkainfer.predict_standard_free_energies
        self.min_formal_charge = min_formal_charge
        self.max_formal_charge = max_formal_charge
        self.protomer_rule = protomer_rule
        self.max_microstates = max_microstates
        self.drop_unreasonable = drop_unreasonable

    def is_unreasonable(self, smiles: str) -> bool:
        """True if a microstate is outside the domain the Uni-pKa model was trained on."""
        from rdworks.microstate import UnreasonablePatterns

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return True
        molh = Chem.AddHs(mol)  # several patterns need explicit [#1]
        patterns = (*UnreasonablePatterns, *self._OUT_OF_DOMAIN)
        return any(molh.HasSubstructMatch(p) for p in patterns)

    def enumerate(self, mol: Chem.Mol) -> list[tuple[str, int]]:
        """(canonical SMILES, charge) of the microstates; the first is the input state."""
        from rdworks.microstate import StateNetwork

        net = StateNetwork().build(
            Chem.MolToSmiles(mol),
            min_formal_charge=self.min_formal_charge,
            max_formal_charge=self.max_formal_charge,
            protomer_rule=self.protomer_rule,
        )
        states = [(st.key, st.charge) for st in net.visited_states]
        if self.drop_unreasonable:  # never drop the input state (reference)
            states = states[:1] + [s for s in states[1:] if not self.is_unreasonable(s[0])]
        if len(states) > self.max_microstates:
            raise ValueError(
                f"{len(states)} microstates exceed max_microstates={self.max_microstates}"
            )
        return states

    def free_energies(self, smiles: Sequence[str]) -> list[float]:
        """Uni-pKa standard free energies (kT) in the order of `smiles`."""
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        df = self._predict(mols, config=self.config)
        g = [float(x) for x in df["standard_free_energy"]]
        if len(g) != len(smiles):
            raise RuntimeError(f"Uni-pKa returned {len(g)} energies for {len(smiles)} states")
        return g

    def microstates(self, mol: Chem.Mol, T: float = 298.15) -> list[Microstate]:
        return self.microstates_batch([mol], T)[0]

    def microstates_batch(
        self, mols: Sequence[Chem.Mol], T: float = 298.15
    ) -> list[list[Microstate]]:
        groups = [self.enumerate(mol) for mol in mols]
        flat = [smiles for group in groups for smiles, _ in group]
        if not flat:
            return [[] for _ in mols]
        energies = iter(self.free_energies(flat))
        return [
            unipka_to_microstates(group, [next(energies) for _ in group], T)
            for group in groups
        ]


class MockBackend(PkaBackend):
    """
    Toy ensemble for testing the pipeline logic only (not for production).
    Detects aliphatic amines (intrinsic pKa 9.5) and carboxylic acids (4.5),
    enumerates all site subsets, and adds a distance-dependent electrostatic
    penalty between like charges so that coupled sites behave sensibly
    (e.g. piperazine pKa1 ~ 9.5, pKa2 ~ 6).
    """

    BASE = Chem.MolFromSmarts(
        "[NX3;!$(N-[#6]=[#7,#8,#16]);!$(N-a);!$(N-[!#6;!#1]);!$(N-C#N)]"
    )
    ACID = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")
    PKA_BASE, PKA_ACID, W_PK = 9.5, 4.5, 3.5  # W in pK units for d<=4 bonds
    MAX_SITES = 8

    def microstates(self, mol, T: float = 298.15) -> list[Microstate]:
        ln10kt = R_KCAL * T * math.log(10)
        sites = [(m[0], +1, self.PKA_BASE) for m in mol.GetSubstructMatches(self.BASE)]
        sites += [(m[2], -1, self.PKA_ACID) for m in mol.GetSubstructMatches(self.ACID)]
        sites = sites[: self.MAX_SITES]
        dm = Chem.GetDistanceMatrix(mol)
        out: dict[str, Microstate] = {}
        for k in range(len(sites) + 1):
            for subset in itertools.combinations(sites, k):
                rw = Chem.RWMol(mol)
                dg, n_h = 0.0, 0
                for idx, sign, pka in subset:
                    a = rw.GetAtomWithIdx(idx)
                    if sign > 0:  # protonate amine
                        a.SetFormalCharge(1)
                        a.SetNumExplicitHs(a.GetTotalNumHs() + 1)
                        dg -= ln10kt * pka
                        n_h += 1
                    else:         # deprotonate acid
                        a.SetFormalCharge(-1)
                        a.SetNumExplicitHs(0)
                        dg += ln10kt * pka
                        n_h -= 1
                    a.SetNoImplicit(True)
                for (i, si, _), (j, sj, _) in itertools.combinations(subset, 2):
                    w = self.W_PK * ln10kt * 4.0 / max(dm[i][j], 4.0)
                    dg += w if si == sj else -0.5 * w
                try:
                    Chem.SanitizeMol(rw)
                except ValueError:  # MolSanitizeException subclasses ValueError
                    continue
                smi = Chem.MolToSmiles(rw)
                out[smi] = Microstate(smi, n_h, dg)
        return list(out.values())


def get_backend(name: str, **kw) -> PkaBackend:
    """Backend by name: 'unipka' (keyword arguments go to UniPkaBackend) or 'mock'."""
    if name == "mock":
        return MockBackend()
    if name == "unipka":
        return UniPkaBackend(**kw)
    raise ValueError(f"unknown pKa backend: {name!r}")


# --------------------------------------------------------------------------
# Stage 3: populations
# --------------------------------------------------------------------------
def populations(
    states: Sequence[Microstate], pH: float, T: float = 298.15
) -> tuple[list[float], list[float]]:
    """Boltzmann populations and free energies (kcal/mol, relative to the lowest) at pH."""
    kt = R_KCAL * T
    ln10kt = _ln10kt(T)
    g = [s.dg0 + s.n_h * ln10kt * pH for s in states]
    gmin = min(g)
    w = [math.exp(-(gi - gmin) / kt) for gi in g]
    z = sum(w)
    return [wi / z for wi in w], [gi - gmin for gi in g]


# --------------------------------------------------------------------------
# Stage 4: filters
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
    except _MOLECULE_ERRORS as exc:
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
) -> tuple[list[dict], list[tuple[str, str, str]]]:
    """Stages 1-4 for (name, SMILES) records.

    Runs in the calling process (a GPU model must not be forked); the backend is
    called once per `batch_size` molecules. `min_charge`/`max_charge` set an
    asymmetric charge window (see `select_states`).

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
        prog="python -m rdworks.unipka.proton",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--out-prefix", default="protomers")
    ap.add_argument("--backend", choices=["mock", "unipka"], default="unipka")
    ap.add_argument("--pH", type=float, default=7.4)
    ap.add_argument("--temp", type=float, default=298.15)
    ap.add_argument("--min-pop", type=float, default=0.02)
    ap.add_argument("--cum-pop", type=float, default=0.98)
    ap.add_argument("--min-coverage", type=float, default=0.9)
    ap.add_argument("--max-states", type=int, default=4)
    ap.add_argument("--max-abs-charge", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64, help="molecules per model call")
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
    """Command-line entry point; writes <prefix>_states.csv, _failed.csv, and _confs.sdf."""
    a = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    RDLogger.DisableLog("rdApp.*")  # application-level choice, not done on import

    kw = {}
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
    rows, failed = prepare_states(
        read_input(a.input), backend, a.pH, a.temp, a.min_pop, a.cum_pop,
        a.max_states, a.max_abs_charge, a.min_coverage, a.batch_size,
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

    if not a.no_3d:
        n = write_conformers(
            rows, f"{a.out_prefix}_confs.sdf", a.n_confs, a.seed, a.rms_prune, a.nproc
        )
        logger.info("%d conformers written to %s_confs.sdf", n, a.out_prefix)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
