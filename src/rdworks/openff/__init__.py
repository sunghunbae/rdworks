"""Amber GAFF/GAFF2 and OpenFF (Parsley, Sage, Rosemary) force fields with OpenMM.

Single points and (constrained) geometry optimizations used by `Conf.singlepoint()`,
`Conf.optimize()`, `torsion_scan()`, and `torsion_drive()` for
`calculator='GAFF'`, `'GAFF2'`, `'Parsley'`, `'Sage'`, or `'Rosemary'`.

Optional dependencies: `pip install rdworks[openff]`; GAFF/GAFF2 also need conda-forge
`openmmforcefields` and `ambertools`. Third-party packages are imported only when a
calculation runs, so this package imports without them.

Submodules:
    openforcefield: implementation (`singlepoint`, `optimize`, `constrained_optimize`, ...)
"""

from rdworks.openff.openforcefield import (
    FORCEFIELDS,
    constrained_optimize,
    is_supported,
    optimize,
    resolve_forcefield,
    singlepoint,
)

__all__ = [
    "FORCEFIELDS",
    "constrained_optimize",
    "is_supported",
    "optimize",
    "resolve_forcefield",
    "singlepoint",
]
