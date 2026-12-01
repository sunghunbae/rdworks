"""UMA machine-learned interatomic potential (https://github.com/facebookresearch/fairchem).

Single points and (constrained) geometry optimizations with ASE used by
`Conf.singlepoint()`, `Conf.optimize()`, `torsion_scan()`, and `torsion_drive()` for
`calculator='UMA'` (= 'uma-s-1p2p1-ft-d4rev' with the 'omol' task) or another UMA model name.

Optional dependency: `pip install rdworks[uma]` (`fairchem-core`); the checkpoints need
Hugging Face access to facebook/UMA. Third-party packages are imported only when a
calculation runs, so this package imports without them.

Submodules:
    uma: implementation (`singlepoint`, `optimize`, `constrained_optimize`, ...)
"""

from rdworks.uma.uma import (
    DEFAULT_MODEL,
    DEFAULT_TASK,
    OPTIMIZERS,
    constrained_optimize,
    is_supported,
    optimize,
    resolve_model,
    singlepoint,
)

__all__ = [
    "DEFAULT_MODEL",
    "DEFAULT_TASK",
    "OPTIMIZERS",
    "constrained_optimize",
    "is_supported",
    "optimize",
    "resolve_model",
    "singlepoint",
]
