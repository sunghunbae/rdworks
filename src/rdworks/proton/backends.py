"""pKa backends: microstates and their free energies (rdworks.proton).

Every backend returns `Microstate` objects in the convention of `rdworks.proton.model`.

Uni-pKa backend (`UniPkaBackend`, 'unipka'):
    Microstates are enumerated with `rdworks.microstate.StateNetwork` (Uni-pKa
    protonation templates) and scored with the Uni-pKa free-energy model from
    `unipkainfer` (`pip install rdworks[unipka]`). The model returns dimensionless
    standard free energies G_i (units of kT at 298.15 K) whose pH dependence is
    G_i + n_i ln(10) (pH - 6.4579), 6.4579 being the mean of its training pKa
    targets; the backend converts them to the convention above. The checkpoint
    (~570 MB) is downloaded from Hugging Face on first use. The weights were
    trained on the IUPAC Dissociation Constants dataset (CC BY-NC 4.0), so
    commercial use needs additional permission from the rights holders.

pKasso backend (`PkassoBackend`, 'pkasso'):
    Microstates and their populations at the target pH come from pKasso
    (https://github.com/bindresearch/pkasso, MIT) in its MolGpKa mode, whose
    micro-pKa model weights ship with pkasso under the MIT license
    (`pip install rdworks[pkasso]`). pKasso enumerates its own microstates
    (including tautomers); the backend converts the populations at the target pH
    to the free-energy convention, which reproduces pKasso's populations at
    every pH for the states it returns. pKasso's Uni-pKa and mixed modes use the
    CC BY-NC weights and are deliberately not exposed.

Mock backend (`MockBackend`, 'mock'): a toy model for testing the pipeline.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Sequence
from pathlib import Path

from rdkit import Chem

from rdworks.proton.model import LN10, MOLECULE_ERRORS, R_KCAL, Microstate, _ln10kt

# Uni-pKa free energies are referenced to the mean pKa of its training targets:
# G_i(pH) / kT = G_i + n_i ln(10) (pH - UNIPKA_PH_REFERENCE), as in pkasso.
UNIPKA_PH_REFERENCE = 6.457855284082695


class PkaBackend:
    """Base class of pKa backends; see the free-energy convention in rdworks.proton.model."""

    def microstates(self, mol: Chem.Mol, T: float = 298.15) -> list[Microstate]:
        """Microstates of one molecule; the first one is the input state."""
        raise NotImplementedError

    def microstates_batch(
        self, mols: Sequence[Chem.Mol], T: float = 298.15
    ) -> list[list[Microstate]]:
        """Microstates of several molecules (override to batch model calls)."""
        return [self.microstates(mol, T) for mol in mols]


# --------------------------------------------------------------------------
# Uni-pKa
# --------------------------------------------------------------------------
def unipka_to_microstates(
    states: Sequence[tuple[str, int]],
    free_energies: Sequence[float],
    T: float = 298.15,
) -> list[Microstate]:
    """Convert Uni-pKa standard free energies to the convention of rdworks.proton.model.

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


# --------------------------------------------------------------------------
# pKasso (MolGpKa)
# --------------------------------------------------------------------------
def pkasso_to_microstates(
    states: Sequence[tuple[str, int, float]],
    pH: float,
    input_charge: int,
    T: float = 298.15,
    reference: str | None = None,
) -> list[Microstate]:
    """Convert microstate populations at one pH to the convention of rdworks.proton.model.

    With G_i(pH) = dg0_i + n_h_i RT ln(10) pH and populations p_i = exp(-G_i / RT) / Z,
    dg0_i = -RT ln(p_i) - n_h_i RT ln(10) pH up to a common constant, so the returned
    microstates reproduce the populations at `pH` exactly and follow
    Henderson-Hasselbalch at other pH values.

    Args:
        states (Sequence[tuple[str, int, float]]): (SMILES, net charge, population at `pH`).
            States with zero population are dropped.
        pH (float): pH of the populations.
        input_charge (int): net charge of the input state; n_h = charge - input_charge.
        T (float): temperature (K).
        reference (str | None): SMILES of the input state. If it is among `states`, it is
            returned first with dg0 = 0; otherwise the lowest dg0 is set to 0.

    Returns:
        list[Microstate]: microstates with n_h and dg0 (kcal/mol).
    """
    kt = R_KCAL * T
    ln10kt = _ln10kt(T)
    out = []
    for smiles, charge, pop in states:
        if not pop > 0.0:
            continue
        n_h = charge - input_charge
        out.append(Microstate(smiles, n_h, -kt * math.log(pop) - n_h * ln10kt * pH, charge))
    if not out:
        return []
    idx = next((i for i, s in enumerate(out) if s.smiles == reference), None)
    if idx is not None:
        out.insert(0, out.pop(idx))
    offset = out[0].dg0 if idx is not None else min(s.dg0 for s in out)
    for s in out:
        s.dg0 -= offset
    return out


class PkassoBackend(PkaBackend):
    """pKasso (https://github.com/bindresearch/pkasso) with its MolGpKa micro-pKa model.

    pKasso and the MolGpKa weights it ships are MIT-licensed, so this backend can be
    used commercially, unlike the Uni-pKa weights (CC BY-NC 4.0). pKasso enumerates
    the microstates (protonation states and tautomers) and returns their populations
    at `pH`; `pkasso_to_microstates()` converts them to free energies. pKasso drops
    states above its free-energy cutoff (30 kT) and keeps at most `max_states`, so
    use the same `pH` here and in `prepare_states()` for the most complete ensemble.

    Args:
        pH (float): pH at which pKasso evaluates the ensemble. Defaults to 7.4.
        nthreads (int): RDKit and PyTorch threads (0 = pKasso default, all cores).
        tautomer_search (bool): let pKasso enumerate tautomers. Defaults to True.
        max_states (int): maximum number of microstates per molecule. Defaults to 20.
        **options: other `pkasso.main.pKasso` options (e.g. `num_confs`). `model` and
            `cutoff_export` are set by this backend.
    """

    def __init__(
        self,
        pH: float = 7.4,
        nthreads: int = 0,
        tautomer_search: bool = True,
        max_states: int = 20,
        **options,
    ) -> None:
        try:
            # pkasso imports svgutils, whose compose.py has an invalid escape sequence
            # ('\.' in a non-raw string): Python 3.12+ warns (SyntaxWarning) whenever it
            # compiles that file, i.e. on the first import and whenever .pyc files are not
            # cached. pkasso's own filter for it does not apply to compile-time warnings.
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", message=r"invalid escape sequence", category=SyntaxWarning
                )
                from pkasso.main import pKasso
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "the pKasso backend needs pkasso: pip install 'rdworks[pkasso]'"
            ) from exc
        if not math.isfinite(pH):
            raise ValueError(f"pH must be finite, got {pH}")
        self._pkasso = pKasso
        self.pH = pH
        self.options = {
            **options,
            "nthreads": nthreads,
            "tautomer_search": tautomer_search,
            "max_states_combined": max_states,
            "model": {"molgpka": {}},  # MIT weights only; not the CC BY-NC Uni-pKa modes
            "cutoff_export": 0.0,  # return every state pKasso evaluates
        }

    def populations_at_pH(self, smiles: str) -> list[tuple[str, int, float]]:
        """pKasso's (SMILES, net charge, population) at `self.pH`."""
        try:
            result = self._pkasso(smiles, **self.options).run_single(pH=self.pH)
        except MOLECULE_ERRORS:
            raise
        except Exception as exc:  # pKasso/MolGpKa errors: fail this molecule only
            raise RuntimeError(f"pKasso failed: {exc}") from exc
        return [(ms.smiles, int(ms.q), float(ms.freq)) for ms in result.microstates]

    def microstates(self, mol: Chem.Mol, T: float = 298.15) -> list[Microstate]:
        smiles = Chem.MolToSmiles(mol)
        return pkasso_to_microstates(
            self.populations_at_pH(smiles), self.pH, Chem.GetFormalCharge(mol), T,
            reference=smiles,
        )  # fmt: skip


# --------------------------------------------------------------------------
# Mock
# --------------------------------------------------------------------------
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
        ln10kt = _ln10kt(T)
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
    """Backend by name: 'unipka' (UniPkaBackend), 'pkasso' (PkassoBackend), or 'mock'.

    Keyword arguments go to the backend class.
    """
    if name == "mock":
        return MockBackend()
    if name == "unipka":
        return UniPkaBackend(**kw)
    if name == "pkasso":
        return PkassoBackend(**kw)
    raise ValueError(f"unknown pKa backend: {name!r}")
