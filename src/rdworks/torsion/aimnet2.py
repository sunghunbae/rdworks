"""Energies and geometry optimizations with the AIMNet2 neural network potential.

AIMNet2: https://github.com/isayevlab/aimnetcentral (`aimnet` package). Energies come from
`aimnet.calculators.AIMNet2Calculator`; (constrained) geometry optimizations run with TorchSim
(`torch-sim-atomistic`) through `aimnet.calculators.aimnet2torchsim.AIMNet2TorchSim`.

These functions follow `Conf.singlepoint()`, `Conf.optimize()`, and
`rdworks.torsion.wavefront.constrained_optimize()` (same props, same return values), so they
can be used for torsion scans and torsion drives.

Models (`model`, case-insensitive): any AIMNet2 registry name or alias, for example
    'AIMNet2'         -> 'aimnet2-wb97m-d3_0' (wB97M-D3; default)
    'AIMNet2-B973c'   -> 'aimnet2-b973c-d3_0' (B97-3c)
    'AIMNet2-2025'    -> 'aimnet2-b973c-2025-d3_0'
    'AIMNet2-NSE'     -> 'aimnet2-nse_0' (open-shell; uses `conf.spin` as multiplicity)
Model files are downloaded on first use and cached by `aimnet`.

Molecular charge (`conf.charge`) and, for NSE models, spin multiplicity (`conf.spin`) are
passed to the model. Calculations are in the gas phase. AIMNet2 calculators are cached per
model and device, so repeated calls (e.g. a torsion scan) load the model only once.

Install the optional dependencies with `pip install rdworks[aimnet2]`.
"""

import functools
import logging
import math
import warnings

import ase
import numpy as np

from typing import TYPE_CHECKING

import rdworks.units

if TYPE_CHECKING:
    # only for type hints; a runtime import would be circular (rdworks.conf imports rdworks.torsion)
    from rdworks.conf import Conf

logger = logging.getLogger(__name__)

OPTIMIZERS = ("fire", "lbfgs", "bfgs", "gradient_descent")


def is_supported(calculator) -> bool:
    """Whether `calculator` names an AIMNet2 model handled by this module.

    Args:
        calculator (str | Callable): calculator passed to torsion scans (name or ASE calculator).

    Returns:
        bool: True for strings starting with 'AIMNet2' (case-insensitive), e.g. 'AIMNet2',
            'AIMNet2-B973c', or 'aimnet2-wb97m-d3_1'.
    """
    return isinstance(calculator, str) and calculator.lower().startswith("aimnet2")


@functools.lru_cache(maxsize=8)
def _get_calculator(model: str, device: str | None):
    """Loads (and caches) an AIMNet2Calculator."""
    if not is_supported(model):
        raise ValueError(f"Unsupported AIMNet2 model: {model!r} (e.g. 'AIMNet2', 'AIMNet2-B973c')")
    try:
        from aimnet.calculators import AIMNet2Calculator
    except ImportError as e:
        raise ImportError(
            "AIMNet2 calculations need aimnet and torch-sim-atomistic: pip install rdworks[aimnet2]"
        ) from e
    return AIMNet2Calculator(model.lower(), device=device)


def _energy(calc, conf: "Conf", positions: np.ndarray | None = None) -> float:
    """AIMNet2 potential energy in kcal/mol at `positions` (Angstrom; default: conf.positions)."""
    import torch

    coord = conf.positions if positions is None else positions
    data = {
        "coord": torch.as_tensor(np.asarray(coord), dtype=torch.float32, device=calc.device),
        "numbers": torch.as_tensor(
            [atom.GetAtomicNum() for atom in conf.rdmol.GetAtoms()], dtype=torch.int64, device=calc.device
        ),
        "charge": torch.tensor(float(conf.charge), device=calc.device),
    }
    if calc.is_nse:
        data["mult"] = torch.tensor(float(conf.spin), device=calc.device)
    results = calc(data, forces=False)
    return rdworks.units.ev2kcalpermol * float(results["energy"].detach().reshape(-1)[0])


def _create_state(calc, conf: "Conf"):
    """TorchSim state (float32, no cell) of `conf` with its charge and spin multiplicity."""
    import torch
    import torch_sim as ts

    atoms = ase.Atoms(symbols=conf.symbols, positions=conf.positions)
    state = ts.initialize_state(atoms, device=torch.device(calc.device), dtype=torch.float32)
    state.system_extras["charge"] = torch.tensor([float(conf.charge)], device=state.device)
    state.system_extras["mult"] = torch.tensor([float(conf.spin)], device=state.device)
    return state


def _dihedral(positions, i: int, j: int, k: int, l: int):
    """Torsion angle i-j-k-l in radians (same sign convention as RDKit), differentiable."""
    import torch

    b0 = positions[i] - positions[j]
    b1 = positions[k] - positions[j]
    b2 = positions[l] - positions[k]
    b1 = b1 / torch.linalg.norm(b1)
    v = b0 - torch.dot(b0, b1) * b1
    w = b2 - torch.dot(b2, b1) * b1
    return torch.atan2(torch.dot(torch.linalg.cross(b1, v), w), torch.dot(v, w))


@functools.lru_cache(maxsize=1)
def _restrained_model_class():
    """AIMNet2TorchSim subclass with a harmonic torsion restraint (created lazily)."""
    import torch
    from aimnet.calculators.aimnet2torchsim import AIMNet2TorchSim

    class TorsionRestrainedAIMNet2(AIMNet2TorchSim):
        """AIMNet2 energy + 0.5 * k * (phi - phi0)^2 for one torsion angle (single system)."""

        def __init__(self, base_calc, indices: tuple[int, ...], angle: float, k: float) -> None:
            super().__init__(base_calc)
            self._indices = tuple(indices)
            self._phi0 = math.radians(angle)
            self._k = k  # eV/rad^2

        def forward(self, state, **kwargs):
            results = super().forward(state, **kwargs)
            with torch.enable_grad():
                positions = state.positions.detach().to(results["forces"].dtype).requires_grad_(True)
                delta = _dihedral(positions, *self._indices) - self._phi0
                delta = torch.atan2(torch.sin(delta), torch.cos(delta))  # wrap to [-pi, pi]
                restraint = 0.5 * self._k * delta**2
                (gradient,) = torch.autograd.grad(restraint, positions)
            results["energy"] = results["energy"] + restraint.detach().to(results["energy"].dtype)
            results["forces"] = results["forces"] - gradient
            return results

    return TorsionRestrainedAIMNet2


def _run_optimizer(state, model_interface, fmax: float, max_iter: int, optimizer: str):
    """Runs a TorchSim optimization; returns (final state, converged)."""
    import torch_sim as ts

    if optimizer not in OPTIMIZERS:
        raise ValueError(f"Unsupported optimizer: {optimizer!r} (choose {', '.join(OPTIMIZERS)})")
    convergence_fn = ts.generate_force_convergence_fn(fmax)  # max atomic force in eV/Angstrom
    with warnings.catch_warnings():
        # reaching max_iter is reported through `Converged`
        warnings.filterwarnings("ignore", message=".*maximum number of steps.*")
        final = ts.optimize(
            state,
            model_interface,
            optimizer=ts.Optimizer(optimizer),
            convergence_fn=convergence_fn,
            max_steps=max_iter,
        )
    converged = bool(convergence_fn(final)[0])
    return final, converged


def singlepoint(
    conf: "Conf",
    model: str = "AIMNet2",
    device: str | None = None,
    ) -> "Conf":
    """Get potential energy and set `E_tot(kcal/mol)` in the conf.props.

    Args:
        conf (Conf): conformer.
        model (str, optional): AIMNet2 model name or alias. Defaults to 'AIMNet2'.
        device (str | None, optional): 'cpu', 'cuda', ... Defaults to None (CUDA if available).

    Returns:
        Conf: `conf` with `E_tot(kcal/mol)` in its props.
    """
    calc = _get_calculator(model, device)
    conf.props.update({"E_tot(kcal/mol)": _energy(calc, conf)})

    return conf


def optimize(
    conf: "Conf",
    model: str = "AIMNet2",
    fmax: float = 0.05,
    max_iter: int = 1000,
    optimizer: str = "fire",
    device: str | None = None,
    ) -> "Conf":
    """Optimize 3D geometry with TorchSim.

    Args:
        conf (Conf): conformer; its coordinates are updated.
        model (str, optional): AIMNet2 model name or alias. Defaults to 'AIMNet2'.
        fmax (float, optional): convergence limit of the max atomic force in eV/Angstrom
            (same units as ASE). Defaults to 0.05.
        max_iter (int, optional): max optimizer steps. Defaults to 1000.
        optimizer (str, optional): TorchSim optimizer: 'fire', 'lbfgs', 'bfgs', or
            'gradient_descent'. Defaults to 'fire'.
        device (str | None, optional): 'cpu', 'cuda', ... Defaults to None (CUDA if available).

    Returns:
        Conf: `conf` with `E_tot_init(kcal/mol)`, `E_tot(kcal/mol)`, and `Converged` in its props.
    """
    from aimnet.calculators.aimnet2torchsim import AIMNet2TorchSim

    calc = _get_calculator(model, device)
    PE_start = _energy(calc, conf)
    final, converged = _run_optimizer(
        _create_state(calc, conf), AIMNet2TorchSim(calc), fmax, max_iter, optimizer
    )
    conf.sync(final.positions.detach().cpu().double().numpy())
    conf.props.update(
        {
            "E_tot_init(kcal/mol)": PE_start,  # energy before optimization
            "E_tot(kcal/mol)": _energy(calc, conf),  # energy after optimization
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
    force_constant: float = 1.0e3,
    optimizer: str = "fire",
    device: str | None = None,
    ) -> "Conf":
    """Optimize a copy of `conf` with the torsion angle `indices` held at `angle`.

    Args:
        conf (Conf): starting conformer (not modified).
        model (str): AIMNet2 model name or alias, e.g. 'AIMNet2'.
        indices (tuple[int, ...]): atom indices (i,j,k,l) of the torsion angle.
        angle (float): target torsion angle in degrees.
        fmax (float, optional): convergence limit of the max atomic force in eV/Angstrom.
            Defaults to 0.05.
        max_iter (int, optional): max optimizer steps. Defaults to 1000.
        force_constant (float, optional): force constant of the harmonic torsion restraint
            in kcal/mol/rad^2. Defaults to 1.0e3.
        optimizer (str, optional): TorchSim optimizer. Defaults to 'fire'.
        device (str | None, optional): 'cpu', 'cuda', ... Defaults to None (CUDA if available).

    Returns:
        Conf: optimized copy with `E_tot(kcal/mol)` (energy without the restraint) and
            `Converged` in its props.
    """
    (i, j, k, l) = indices
    work = conf.copy()
    work.set_torsion_angle(i, j, k, l, angle)  # atoms bonded to `l` move.

    calc = _get_calculator(model, device)
    restrained = _restrained_model_class()(
        calc, indices, angle, force_constant / rdworks.units.ev2kcalpermol
    )
    final, converged = _run_optimizer(_create_state(calc, work), restrained, fmax, max_iter, optimizer)
    work.sync(final.positions.detach().cpu().double().numpy())
    work.props.update(
        {
            "E_tot(kcal/mol)": _energy(calc, work),  # energy without the torsion restraint
            "Converged": converged,
        }
    )

    return work
