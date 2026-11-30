"""Torsion utilities: rotatable-bond detection, torsion fragmentation, and torsion scans.

Submodules:
    atom_indices:  rotatable-bond (dihedral a-b-c-d) detection
    fragment:      torsion fragment creation around a rotatable bond
    sp_relaxation: torsion energy scans; they take an `rdworks.Conf` and store potential
                   energy profiles in `conf.props['torsion']` (`Conf` methods of the
                   same names delegate here)
    wavefront:     TorsionDrive torsion scans (wavefront propagation of constrained
                   optimizations, https://doi.org/10.1063/5.0009232); same output format
    openforcefield: GAFF/GAFF2/OpenFF (Parsley, Sage, Rosemary) single points and (constrained)
                   optimizations with OpenMM (optional dependencies: rdworks[openff]);
                   use `from rdworks.torsion import openforcefield` (not re-exported)
    aimnet2:       AIMNet2 neural network potential single points and (constrained)
                   optimizations with TorchSim (optional dependencies: rdworks[aimnet2]);
                   use `from rdworks.torsion import aimnet2` (not re-exported)
    uma:           UMA (fairchem) single points and (constrained) optimizations with ASE
                   (optional dependencies: rdworks[uma]); use `from rdworks.torsion import uma`
                   (not re-exported)
    plot:          plot data from torsion scan results

The public functions are re-exported here, so `from rdworks.torsion import ...`
keeps working as before the split.
"""

from rdworks.torsion.atom_indices import get_torsion_angle_atom_indices
from rdworks.torsion.fragment import create_torsion_fragment
from rdworks.torsion.sp_relaxation import torsion_energy_profile, torsion_scan
from rdworks.torsion.wavefront import constrained_optimize, torsion_drive_profile, torsion_drive
from rdworks.torsion.plot import get_torsion_plot_data

__all__ = [
    "get_torsion_angle_atom_indices",
    "create_torsion_fragment",
    "torsion_energy_profile",
    "torsion_scan",
    "constrained_optimize",
    "torsion_drive_profile",
    "torsion_drive",
    "get_torsion_plot_data",
]