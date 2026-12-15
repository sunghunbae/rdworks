import importlib
import logging
from importlib.metadata import PackageNotFoundError, version

import rdkit

# The public classes are imported on first use (PEP 562), so `import rdworks` and the
# `rdworks` command (rdworks.proton) don't pay for pandas, scipy, ase, and networkx
# up front. `from rdworks import Mol` and `rdworks.Mol` work as before.
_LAZY = {
    "Conf": "rdworks.conf",
    "Mol": "rdworks.mol",
    "MolLibr": "rdworks.mollibr",
    "State": "rdworks.microstate",
    "StateEnsemble": "rdworks.microstate",
    "StateNetwork": "rdworks.microstate",
    "MatchedSeries": "rdworks.scaffold.matchedseries",
}

__all__ = list(_LAZY)


def __getattr__(name: str):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value  # cache: later lookups skip __getattr__
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


try:
    __version__ = version("rdworks")
except PackageNotFoundError:
    __version__ = "unknown"

__rdkit_version__ = rdkit.rdBase.rdkitVersion

# Library logging best practice: attach only a NullHandler and leave levels,
# handlers and formatting to the application. RDKit's own log level is also
# left to the user, e.g. ``from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")``.
# To see rdworks messages: ``logging.basicConfig(level=logging.INFO)``.
logging.getLogger(__name__).addHandler(logging.NullHandler())