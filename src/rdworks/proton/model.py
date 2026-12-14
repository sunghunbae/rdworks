"""Microstate data model and Boltzmann populations (rdworks.proton).

Free-energy convention (what a pKa backend returns):
    Each microstate i has
        n_h: protons gained (+) or lost (-) relative to the input state
        dg0: free energy (kcal/mol) of the input -> state i reaction at pH 0
             (proton activity = 1); the input state has dg0 = 0 and n_h = 0.
    At a given pH, G_i(pH) = dg0_i + n_h_i * RT ln(10) * pH.
    Check: for HA <-> A- + H+ with HA as the input, A- has n_h = -1 and
    dg0 = +RT ln(10) pKa, so G_HA(pH) = G_A-(pH) exactly when pH = pKa.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from rdkit import Chem

R_KCAL = 0.0019872041  # kcal/(mol K)
LN10 = math.log(10.0)

# errors that skip one molecule instead of stopping a campaign
MOLECULE_ERRORS = (ValueError, RuntimeError, KeyError, IndexError)


def _ln10kt(T: float) -> float:
    return R_KCAL * T * LN10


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
