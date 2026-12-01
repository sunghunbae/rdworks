"""AIMNet2 neural network potential (https://github.com/isayevlab/aimnetcentral).

Single points and (constrained) geometry optimizations with TorchSim used by
`Conf.singlepoint()`, `Conf.optimize()`, `torsion_scan()`, and `torsion_drive()` for
`calculator='AIMNet2'` or another AIMNet2 model name (e.g. 'AIMNet2-B973c').

Optional dependencies: `pip install rdworks[aimnet2]` (`aimnet`, `torch-sim-atomistic`).
Third-party packages are imported only when a calculation runs, so this package imports
without them.

Submodules:
    aimnet2: implementation (`singlepoint`, `optimize`, `constrained_optimize`, ...)
"""

from rdworks.aimnet2.aimnet2 import (
    OPTIMIZERS,
    constrained_optimize,
    is_supported,
    optimize,
    singlepoint,
)

__all__ = [
    "OPTIMIZERS",
    "constrained_optimize",
    "is_supported",
    "optimize",
    "singlepoint",
]
