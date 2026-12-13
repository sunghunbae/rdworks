#!/usr/bin/env python
"""
Protomer-ensemble preparation for virtual screening.

Stages
  1. Standardize (largest fragment, cleanup, neutralize)
  2. Microstate free energies from a pKa backend (Uni-pKa adapter or a mock)
  3. Boltzmann populations at the target pH
  4. Filters: population cutoff, cumulative coverage, max states, max |net charge|
  5. Per-state 3D conformers (ETKDGv3 + MMFF), written to SDF

Free-energy convention (this is what a backend must return)
  Each microstate i has
    n_h : number of protons gained (+) or lost (-) relative to the neutral input
    dg0 : free energy (kcal/mol) of the neutral -> state i reaction at pH 0
          (proton activity = 1), relative to the input state (dg0 = 0, n_h = 0)
  At a given pH:   G_i(pH) = dg0_i + n_h_i * RT*ln(10) * pH
  Check: for HA <-> A- + H+, the A- -> HA state has dg0 = -RT*ln(10)*pKa, and
  G_HA(pH) = G_A-(pH) exactly when pH = pKa.

Usage
  python protomer_pipeline.py -i mols.smi -o out --pH 7.4 --backend mock
  (mols.smi: "SMILES name" per line, or a CSV with columns smiles,id)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
from dataclasses import dataclass
from multiprocessing import Pool

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
Chem.SetDefaultPickleProperties(Chem.PropertyPickleOptions.AllProps)

R_KCAL = 0.0019872041  # kcal/(mol K)


# --------------------------------------------------------------------------
# Data model
# --------------------------------------------------------------------------
@dataclass
class Microstate:
    smiles: str          # canonical isomeric SMILES of the protomer
    n_h: int             # protons gained (+) / lost (-) vs the neutral input
    dg0: float           # kcal/mol at pH 0, relative to the neutral input

    @property
    def charge(self) -> int:
        return Chem.GetFormalCharge(Chem.MolFromSmiles(self.smiles))


# --------------------------------------------------------------------------
# Stage 1: standardization
# --------------------------------------------------------------------------
def standardize(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    mol = rdMolStandardize.Cleanup(mol)
    mol = rdMolStandardize.LargestFragmentChooser(preferOrganic=True).choose(mol)
    mol = rdMolStandardize.Uncharger().uncharge(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    return mol
    # Tautomer canonicalization is deliberately omitted: it can change the
    # input form the pKa model expects. Add rdMolStandardize.TautomerEnumerator
    # here if your protocol requires it.


# --------------------------------------------------------------------------
# Stage 2: pKa backends
# --------------------------------------------------------------------------
class UniPkaBackend:
    """
    Adapter for Uni-pKa (github.com/dptech-corp/Uni-pKa).

    Uni-pKa enumerates protonation microstates from acid/base templates and
    predicts their free energies. Wire its output into the Microstate
    convention above inside `microstates()`. I have not pinned the repo's
    current Python API here, so check its inference entry point and adapt the
    marked block. If it only gives you per-state free energies in other units
    or a different reference, convert them to kcal/mol relative to the neutral
    input at pH 0 as defined at the top of this file.
    """

    def __init__(self, model_path: str | None = None, device: str = "cuda"):
        self.model_path = model_path
        self.device = device
        # ---- ADAPT: load the Uni-pKa model once here ----

    def microstates(self, mol) -> list[Microstate]:
        smi = Chem.MolToSmiles(mol)
        # ---- ADAPT: call Uni-pKa, get [(protomer_smiles, free_energy), ...] ----
        raise NotImplementedError(
            "Connect Uni-pKa microstate enumeration/free energies here "
            f"(input: {smi})"
        )


class MockBackend:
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
                except Exception:
                    continue
                smi = Chem.MolToSmiles(rw)
                out[smi] = Microstate(smi, n_h, dg)
        return list(out.values())


def get_backend(name: str, **kw):
    if name == "mock":
        return MockBackend()
    if name == "unipka":
        return UniPkaBackend(**kw)
    raise ValueError(name)


# --------------------------------------------------------------------------
# Stage 3: populations
# --------------------------------------------------------------------------
def populations(states: list[Microstate], pH: float, T: float = 298.15):
    kt = R_KCAL * T
    ln10kt = kt * math.log(10)
    g = [s.dg0 + s.n_h * ln10kt * pH for s in states]
    gmin = min(g)
    w = [math.exp(-(gi - gmin) / kt) for gi in g]
    z = sum(w)
    return [wi / z for wi in w], [gi - gmin for gi in g]


# --------------------------------------------------------------------------
# Stage 4: filters
# --------------------------------------------------------------------------
def select_states(states, pH, T=298.15, min_pop=0.02, cum_pop=0.98,
                  max_states=4, max_abs_charge=1):
    """
    Returns (kept, flags). kept is a list of dicts sorted by population.
    - The dominant state is always kept (flagged if over the charge cap).
    - Other states must have |charge| <= max_abs_charge and pop >= min_pop.
    - Selection stops at max_states or once cum_pop of the raw ensemble is covered.
    """
    pops, grel = populations(states, pH, T)
    ranked = sorted(zip(states, pops, grel), key=lambda x: -x[1])
    kept, cum, flags = [], 0.0, []
    for rank, (s, p, g) in enumerate(ranked):
        chg = s.charge
        if rank == 0:
            if abs(chg) > max_abs_charge:
                flags.append("dominant_state_overcharged")
        else:
            if len(kept) >= max_states or cum >= cum_pop:
                break
            if abs(chg) > max_abs_charge or p < min_pop:
                continue
        kept.append(dict(smiles=s.smiles, charge=chg, n_h=s.n_h,
                         pop_raw=p, dg_rel=g))
        cum += p
    if cum < 0.9:
        flags.append("low_coverage")
    for k in kept:
        k["pop_renorm"] = k["pop_raw"] / cum
    return kept, flags, cum


# --------------------------------------------------------------------------
# Stage 5: conformers
# --------------------------------------------------------------------------
def conformers(task):
    smiles, n_confs, seed, rms = task
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    ps.pruneRmsThresh = rms
    ps.numThreads = 1
    cids = list(AllChem.EmbedMultipleConfs(mol, n_confs, ps))
    if not cids:
        ps.useRandomCoords = True
        cids = list(AllChem.EmbedMultipleConfs(mol, n_confs, ps))
    if not cids:
        return smiles, []
    out = []
    if AllChem.MMFFHasAllMoleculeParams(mol):
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=2000, numThreads=1)
        energies = [e for _, e in res]
    else:
        energies = [float("nan")] * len(cids)
    order = sorted(range(len(cids)), key=lambda i: energies[i]
                   if energies[i] == energies[i] else 0.0)
    for rank, i in enumerate(order):
        m = Chem.Mol(mol, False, cids[i])
        m.SetDoubleProp("mmff_energy", float(energies[i]))
        m.SetIntProp("conf_rank", rank)
        out.append(m)
    return smiles, out


# --------------------------------------------------------------------------
# I/O + driver
# --------------------------------------------------------------------------
def read_input(path):
    if path.endswith(".csv"):
        with open(path) as fh:
            for i, r in enumerate(csv.DictReader(fh)):
                yield r.get("id") or f"mol{i}", r["smiles"]
    else:
        with open(path) as fh:
            for i, line in enumerate(fh):
                parts = line.split()
                if parts:
                    yield (parts[1] if len(parts) > 1 else f"mol{i}"), parts[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-i", "--input", required=True)
    ap.add_argument("-o", "--out-prefix", default="protomers")
    ap.add_argument("--backend", choices=["mock", "unipka"], default="unipka")
    ap.add_argument("--pH", type=float, default=7.4)
    ap.add_argument("--temp", type=float, default=298.15)
    ap.add_argument("--min-pop", type=float, default=0.02)
    ap.add_argument("--cum-pop", type=float, default=0.98)
    ap.add_argument("--max-states", type=int, default=4)
    ap.add_argument("--max-abs-charge", type=int, default=1)
    ap.add_argument("--n-confs", type=int, default=20)
    ap.add_argument("--rms-prune", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nproc", type=int, default=4)
    ap.add_argument("--no-3d", action="store_true", help="only write the state table")
    a = ap.parse_args()

    backend = get_backend(a.backend)
    rows, tasks, failed = [], [], []

    # Stages 1-4 run in the main process (a GPU model should not be forked).
    for name, smi in read_input(a.input):
        mol = standardize(smi)
        if mol is None:
            failed.append((name, smi, "parse_failed"))
            continue
        try:
            states = backend.microstates(mol)
        except NotImplementedError:
            raise
        except Exception as e:  # keep the campaign going; fall back to neutral
            failed.append((name, smi, f"backend_error:{e}"))
            continue
        if not states:
            failed.append((name, smi, "no_microstates"))
            continue
        kept, flags, cov = select_states(
            states, a.pH, a.temp, a.min_pop, a.cum_pop,
            a.max_states, a.max_abs_charge)
        for j, k in enumerate(kept):
            k.update(id=name, input_smiles=smi, state=j, coverage=cov,
                     flags=";".join(flags))
            rows.append(k)
            tasks.append((name, j, (k["smiles"], a.n_confs, a.seed, a.rms_prune)))

    cols = ["id", "state", "smiles", "charge", "n_h", "pop_raw", "pop_renorm",
            "dg_rel", "coverage", "flags", "input_smiles"]
    with open(f"{a.out_prefix}_states.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    with open(f"{a.out_prefix}_failed.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("id", "smiles", "reason"), *failed])
    print(f"{len(rows)} protomer states from {len({r['id'] for r in rows})} molecules; "
          f"{len(failed)} failed")

    if a.no_3d:
        return

    # Stage 5: conformers in parallel
    lookup = {(t[0], t[1]): r for t, r in zip(tasks, rows)}
    writer = Chem.SDWriter(f"{a.out_prefix}_confs.sdf")
    with Pool(a.nproc) as pool:
        results = pool.imap(conformers, [t[2] for t in tasks], chunksize=8)
        for (name, j, _), (_, confs) in zip(tasks, results):
            r = lookup[(name, j)]
            for m in confs:
                m.SetProp("_Name", f"{name}_s{j}_c{m.GetIntProp('conf_rank')}")
                m.SetProp("parent_id", name)
                m.SetIntProp("state", j)
                m.SetIntProp("net_charge", r["charge"])
                m.SetDoubleProp("pop_renorm", r["pop_renorm"])
                m.SetDoubleProp("pop_raw", r["pop_raw"])
                m.SetProp("flags", r["flags"])
                writer.write(m)
    writer.close()


if __name__ == "__main__":
    main()
