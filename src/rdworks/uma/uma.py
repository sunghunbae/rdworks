"""Energies and geometry optimizations with the UMA machine-learned interatomic potential.

UMA (Universal Model for Atoms): https://github.com/facebookresearch/fairchem (`fairchem-core`).
Energies and forces come from `fairchem.core.FAIRChemCalculator` (an ASE calculator);
(constrained) geometry optimizations run with ASE optimizers, and torsion angles are held
with `ase.constraints.FixInternals`.

These functions follow `Conf.singlepoint()`, `Conf.optimize()`, and
`rdworks.torsion.wavefront.constrained_optimize()` (same props, same return values), so they
can be used for torsion scans and torsion drives.

Models (`model`, case-insensitive):
    'UMA'                    -> 'uma-s-1p2p1-ft-d4rev' (default)
    any fairchem model name  -> e.g. 'uma-s-1p2p1', 'uma-m-1p1', 'uma-s-1p2p1-ft-r2scan'
Task (`task`): 'omol' (molecules; default), 'omat', 'oc20', 'odac', or 'omc'.

With the 'omol' task, the molecular charge (`conf.charge`) and spin multiplicity (`conf.spin`)
are passed to the model. Calculations are in the gas phase. Calculators are cached per model,
task, and device, so repeated calls (e.g. a torsion scan) load the model only once.

UMA checkpoints are gated on Hugging Face (https://huggingface.co/facebook/UMA): accept the
license there and authenticate, e.g. with the `HF_TOKEN` environment variable or
`huggingface-cli login`, before the first use. Install the optional dependencies with
`pip install rdworks[uma]`.
"""

import functools
import logging

import ase
import numpy as np

from typing import TYPE_CHECKING

import rdworks.units

if TYPE_CHECKING:
    # only for type hints; a runtime import would be circular (rdworks.conf imports rdworks.torsion)
    from rdworks.conf import Conf

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "uma-s-1p2p1-ft-d4rev"
DEFAULT_TASK = "omol"
OPTIMIZERS = ("FIRE", "LBFGS", "BFGS")


def is_supported(calculator) -> bool:
    """Whether `calculator` names a UMA model handled by this module.

    Args:
        calculator (str | Callable): calculator passed to torsion scans (name or ASE calculator).

    Returns:
        bool: True for strings starting with 'UMA' (case-insensitive), e.g. 'UMA' or
            'uma-s-1p2p1-ft-d4rev'.
    """
    return isinstance(calculator, str) and calculator.lower().startswith("uma")


def resolve_model(model: str) -> str:
    """Returns the fairchem model name ('UMA' -> 'uma-s-1p2p1-ft-d4rev').

    Raises:
        ValueError: if `model` is not a UMA model name.
    """
    if not is_supported(model):
        raise ValueError(f"Unsupported UMA model: {model!r} (e.g. 'UMA', {DEFAULT_MODEL!r})")
    return DEFAULT_MODEL if model.lower() == "uma" else model.lower()


@functools.lru_cache(maxsize=4)
def _get_calculator(model: str, task: str, device: str | None):
    """Loads (and caches) a FAIRChemCalculator."""
    try:
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
    except ImportError as e:
        raise ImportError("UMA calculations need fairchem-core: pip install rdworks[uma]") from e
    name = resolve_model(model)
    if name not in pretrained_mlip.available_models:
        raise ValueError(
            f"Unknown UMA model: {name!r} (available: {', '.join(pretrained_mlip.available_models)})"
        )
    predict_unit = pretrained_mlip.get_predict_unit(name, device=device)
    return FAIRChemCalculator(predict_unit, task_name=task)


def _create_atoms(calc, conf: "Conf") -> ase.Atoms:
    """ASE Atoms of `conf` with charge and spin multiplicity (read by the 'omol' task)."""
    atoms = ase.Atoms(symbols=conf.symbols, positions=conf.positions)
    # FAIRChemCalculator silently uses spin=0 if `spin` is missing, so always set both
    atoms.info["charge"] = int(conf.charge)
    atoms.info["spin"] = int(conf.spin)
    atoms.calc = calc
    return atoms


def _energy(atoms: ase.Atoms) -> float:
    """Potential energy in kcal/mol."""
    return rdworks.units.ev2kcalpermol * float(np.ravel(atoms.get_potential_energy())[0])


def _run_optimizer(atoms: ase.Atoms, fmax: float, max_iter: int, optimizer: str) -> bool:
    """Runs an ASE optimizer in place; returns whether the max atomic force is below `fmax`."""
    import ase.optimize

    name = optimizer.upper()
    if name not in OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer: {optimizer!r} (choose {', '.join(OPTIMIZERS)})")
    getattr(ase.optimize, name)(atoms, logfile=None).run(fmax=fmax, steps=max_iter)
    # get_forces() returns forces projected onto any constraints
    return bool(np.linalg.norm(atoms.get_forces(), axis=1).max() < fmax)


def singlepoint(
    conf: "Conf",
    model: str = "UMA",
    task: str = DEFAULT_TASK,
    device: str | None = None,
    ) -> "Conf":
    """Get potential energy and set `E_tot(kcal/mol)` in the conf.props.

    Args:
        conf (Conf): conformer.
        model (str, optional): 'UMA' (= 'uma-s-1p2p1-ft-d4rev') or a fairchem model name.
            Defaults to 'UMA'.
        task (str, optional): UMA task. Defaults to 'omol'.
        device (str | None, optional): 'cpu' or 'cuda'. Defaults to None (CUDA if available).

    Returns:
        Conf: `conf` with `E_tot(kcal/mol)` in its props.
    """
    atoms = _create_atoms(_get_calculator(model, task, device), conf)
    conf.props.update({"E_tot(kcal/mol)": _energy(atoms)})

    return conf


def optimize(
    conf: "Conf",
    model: str = "UMA",
    fmax: float = 0.05,
    max_iter: int = 1000,
    optimizer: str = "FIRE",
    task: str = DEFAULT_TASK,
    device: str | None = None,
    ) -> "Conf":
    """Optimize 3D geometry with an ASE optimizer.

    Args:
        conf (Conf): conformer; its coordinates are updated.
        model (str, optional): 'UMA' (= 'uma-s-1p2p1-ft-d4rev') or a fairchem model name.
            Defaults to 'UMA'.
        fmax (float, optional): convergence limit of the max atomic force in eV/Angstrom.
            Defaults to 0.05.
        max_iter (int, optional): max optimizer steps. Defaults to 1000.
        optimizer (str, optional): ASE optimizer: 'FIRE', 'LBFGS', or 'BFGS'. Defaults to 'FIRE'.
        task (str, optional): UMA task. Defaults to 'omol'.
        device (str | None, optional): 'cpu' or 'cuda'. Defaults to None (CUDA if available).

    Returns:
        Conf: `conf` with `E_tot_init(kcal/mol)`, `E_tot(kcal/mol)`, and `Converged` in its props.
    """
    atoms = _create_atoms(_get_calculator(model, task, device), conf)
    PE_start = _energy(atoms)
    converged = _run_optimizer(atoms, fmax, max_iter, optimizer)
    conf.sync(atoms.get_positions())
    conf.props.update(
        {
            "E_tot_init(kcal/mol)": PE_start,  # energy before optimization
            "E_tot(kcal/mol)": _energy(atoms),  # energy after optimization
            "Converged": converged,  # True or False
        }
    )

    return conf


def constrained_optimize(
    conf: "Conf",
    model: str,
    indices: tuple[int, ...],
    angle: float,
    fmax: float = 0.05,
    max_iter: int = 1000,
    optimizer: str = "FIRE",
    task: str = DEFAULT_TASK,
    device: str | None = None,
    ) -> "Conf":
    """Optimize a copy of `conf` with the torsion angle `indices` held at `angle`.

    Args:
        conf (Conf): starting conformer (not modified).
        model (str): 'UMA' (= 'uma-s-1p2p1-ft-d4rev') or a fairchem model name.
        indices (tuple[int, ...]): atom indices (i,j,k,l) of the torsion angle.
        angle (float): target torsion angle in degrees.
        fmax (float, optional): convergence limit of the max atomic force in eV/Angstrom.
            Defaults to 0.05.
        max_iter (int, optional): max optimizer steps. Defaults to 1000.
        optimizer (str, optional): ASE optimizer: 'FIRE', 'LBFGS', or 'BFGS'. Defaults to 'FIRE'.
        task (str, optional): UMA task. Defaults to 'omol'.
        device (str | None, optional): 'cpu' or 'cuda'. Defaults to None (CUDA if available).

    Returns:
        Conf: optimized copy with `E_tot(kcal/mol)` and `Converged` in its props. The torsion
            is held exactly by `FixInternals`, which adds no energy term.
    """
    from ase.constraints import FixInternals

    (i, j, k, l) = indices
    work = conf.copy()
    work.set_torsion_angle(i, j, k, l, angle)  # atoms bonded to `l` move.

    calc = _get_calculator(model, task, device)
    atoms = _create_atoms(calc, work)
    # ASE measures dihedrals in [0, 360)
    atoms.set_constraint(FixInternals(dihedrals_deg=[[angle % 360.0, [i, j, k, l]]]))
    try:
        converged = _run_optimizer(atoms, fmax, max_iter, optimizer)
    except ValueError as e:
        # FixInternals raises ValueError when it cannot restore the constraint after a bad
        # step; report this grid point as not converged instead of aborting the whole scan
        if "FixInternals" not in str(e):
            raise
        logger.warning("constrained optimization of %s at %.1f deg failed: %s", indices, angle, e)
        # keep the unrelaxed starting geometry and its (finite) energy
        work.props.update({"E_tot(kcal/mol)": _energy(_create_atoms(calc, work)), "Converged": False})
        return work
    work.sync(atoms.get_positions())
    work.props.update(
        {
            "E_tot(kcal/mol)": _energy(atoms),  # FixInternals adds no energy term
            "Converged": converged,
        }
    )

    return work
