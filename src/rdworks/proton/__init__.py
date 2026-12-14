"""Protomer ensembles at a target pH (rdworks.proton).

Modules:
    model     `Microstate`, the free-energy convention, and Boltzmann `populations()`
    backends  pKa backends: `UniPkaBackend`, `PkassoBackend`, `MockBackend`, `get_backend()`
    pipeline  standardization, state selection, `prepare_states()`, conformers, and the
              `python -m rdworks.proton` pipeline command
    cli       the `rdworks microstates` command

The pKa models are optional: `pip install rdworks[unipka]` (unipkainfer; CC BY-NC 4.0
weights) or `pip install rdworks[pkasso]` (pKasso with MolGpKa; MIT).
"""

from rdworks.proton.backends import (
    UNIPKA_PH_REFERENCE,
    MockBackend,
    PkaBackend,
    PkassoBackend,
    UniPkaBackend,
    get_backend,
    pkasso_to_microstates,
    unipka_to_microstates,
)
from rdworks.proton.model import Microstate, populations
from rdworks.proton.pipeline import (
    prepare_states,
    read_input,
    select_states,
    standardize,
    write_conformers,
)

__all__ = [
    "UNIPKA_PH_REFERENCE",
    "Microstate",
    "MockBackend",
    "PkaBackend",
    "PkassoBackend",
    "UniPkaBackend",
    "get_backend",
    "pkasso_to_microstates",
    "populations",
    "prepare_states",
    "read_input",
    "select_states",
    "standardize",
    "unipka_to_microstates",
    "write_conformers",
]
