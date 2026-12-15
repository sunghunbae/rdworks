"""g-xTB wrapper (rdworks.xtb.gxtb).

g-xTB (Grimme lab, 2025) is a general-purpose extended tight-binding method that is
more accurate than GFN2-xTB. It runs with the `xtb` program built by the g-xtb project
(https://github.com/grimme-lab/g-xtb/releases, a modified xtb 6.7.1) and the `--gxtb`
flag. `GxTB` has the interface of `rdworks.xtb.wrapper.GFN2xTB` (`singlepoint()`,
`optimize()`, readiness checks), so it can replace it; `GFN2xTB` is unchanged.

Differences from GFN2-xTB with that program (g-xtb v2.0.1):

* no `xtbout.json`: the total energy is read from the output, the partial charges from
  the `charges` file, the Wiberg bond orders from `wbo`;
* solvation: only the electrostatic GBE (`--gbe`) and ddCOSMO (`--cosmo`) models; ALPB and
  GBSA stop with an error and CPCM-X is silently ignored. `water='alpb'` or `'gbsa'` uses
  GBE and `water='cpcmx'` uses ddCOSMO instead. `Gsolv` is the difference between the
  solvated and the gas-phase energy (electrostatic only);
* no electrostatic potential output (`--esp`).

The program is looked up as `xtb_exec`, then the `GXTB_EXEC` environment variable, then
`xtb` on PATH (which must then be the g-xtb build). The g-xtb release binaries are
GPL-3.0 licensed; rdworks only runs them as a separate program.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

from rdkit import Chem

from rdworks.xtb.wrapper import GFN2xTB, hartree2kcalpermol

logger = logging.getLogger(__name__)

# water solvation models of g-xTB, and the models used for the GFN2-xTB names
WATER_MODELS = {
    "gbe": ["--gbe", "water"],  # generalized Born, electrostatic only
    "cosmo": ["--cosmo", "water"],  # ddCOSMO, electrostatic only
}
_WATER_SUBSTITUTES = {"alpb": "gbe", "gbsa": "gbe", "cpcmx": "cosmo"}

_TOTAL_ENERGY = re.compile(r"\|\s*TOTAL ENERGY\s+(?P<Eh>[-+]?\d+\.\d+)\s+Eh\s*\|")

_H2O_XYZ = "\n".join([
    "3", "",
    "O   0.000000   0.000000  -0.389355",
    "H   0.000000   0.762987   0.194678",
    "H   0.000000  -0.762987   0.194678",
])  # fmt: skip


def find_gxtb(xtb_exec: str | Path | None = None) -> str | None:
    """Path of the g-xTB capable `xtb`: `xtb_exec`, $GXTB_EXEC, or `xtb` on PATH."""
    if xtb_exec is not None:
        return Path(xtb_exec).resolve().as_posix()
    if os.environ.get("GXTB_EXEC"):
        return Path(os.environ["GXTB_EXEC"]).resolve().as_posix()
    return shutil.which("xtb")


@functools.lru_cache(maxsize=None)
def _supports_gxtb(xtb_exec: str) -> bool:
    """Whether `xtb_exec --gxtb` runs a water single point (cached per executable)."""
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            Path(temp_dir, "h2o.xyz").write_text(_H2O_XYZ)
            proc = subprocess.run(
                [xtb_exec, "h2o.xyz", "--gxtb", "--sp"],
                cwd=temp_dir, capture_output=True, text=True, encoding="utf-8", timeout=120,
            )  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0 and _TOTAL_ENERGY.search(proc.stdout) is not None


def _water_options(water: str | None) -> list[str]:
    if water is None:
        return []
    model = water.lower()
    if model in _WATER_SUBSTITUTES:
        logger.info("g-xTB has no %s solvation; using %s instead",
                    model, _WATER_SUBSTITUTES[model])  # fmt: skip
        model = _WATER_SUBSTITUTES[model]
    if model not in WATER_MODELS:
        raise ValueError(
            f"unsupported g-xTB water model {water!r}: choose from {sorted(WATER_MODELS)} "
            f"(or {sorted(_WATER_SUBSTITUTES)}, which are substituted)"
        )
    return WATER_MODELS[model]


class GxTB(GFN2xTB):
    """g-xTB calculations with the same interface as `GFN2xTB`.

    Args:
        molecule (Chem.Mol | None): 3D molecule.
        ncores (int | None): OpenMP threads. Defaults to None (all cores).
        xtb_exec (str | Path | None): g-xtb `xtb` program. Defaults to $GXTB_EXEC, then
            `xtb` on PATH.
    """

    method = "g-xTB"

    def __init__(
        self,
        molecule: Chem.Mol | None = None,
        ncores: int | None = None,
        xtb_exec: str | Path | None = None,
    ):
        super().__init__(molecule, ncores=ncores, xtb_exec=find_gxtb(xtb_exec))
        self.cpx_exec = None  # CPCM-X is not available with g-xTB

    def is_xtb_ready(self) -> bool:
        """True if the program exists and runs g-xTB (`--gxtb`)."""
        return self.xtb_exec is not None and _supports_gxtb(self.xtb_exec)

    def is_optimize_ready(self) -> bool:
        return self.is_xtb_ready()

    def is_cpx_ready(self) -> bool:
        return False

    def is_cpcmx_ready(self) -> bool:
        return False

    def is_ready(self) -> bool:
        """True if g-xTB single points and optimizations can run."""
        return self.is_xtb_ready()

    def _run(self, options: list[str], verbose: bool, label: str):
        """Run g-xTB on the molecule; (stdout, energy in Eh, charges, wbo, workdir files)."""
        with tempfile.TemporaryDirectory() as temp_dir:
            workdir = Path(temp_dir)
            (workdir / "geometry.xyz").write_text(self.to_xyz())
            cmd = [self.xtb_exec, "geometry.xyz", "-c", str(self.charge), "--gxtb", *options]
            if verbose:
                logger.info("%s() %s", label, " ".join(cmd))
            proc = subprocess.run(cmd, cwd=temp_dir, capture_output=True, text=True,
                                  encoding="utf-8")  # fmt: skip
            energies = _TOTAL_ENERGY.findall(proc.stdout)
            if proc.returncode != 0 or not energies:
                logger.warning("g-xTB %s failed (exit code %d): %s", label, proc.returncode,
                               proc.stderr.strip()[-500:])  # fmt: skip
                return None
            charges_path = workdir / "charges"
            charges = ([float(x) for x in charges_path.read_text().split()]
                       if charges_path.is_file() else None)  # fmt: skip
            wbo_path = workdir / "wbo"
            wbo = self.load_wbo(wbo_path) if wbo_path.is_file() else {}
            opt_path = workdir / "xtbopt.xyz"
            geometry = self.load_xyz(opt_path) if opt_path.is_file() else None
            # the last TOTAL ENERGY is the final one (after an optimization)
            return float(energies[-1]), charges, wbo, geometry

    def singlepoint(self, water: str | None = None, verbose: bool = False) -> SimpleNamespace:
        """g-xTB single point energy, like `GFN2xTB.singlepoint()`.

        Args:
            water (str | None): water solvation model, 'gbe' or 'cosmo' (electrostatic
                only); 'alpb'/'gbsa' use 'gbe', 'cpcmx' uses 'cosmo'. Defaults to None.
            verbose (bool): log the command line.

        Returns:
            SimpleNamespace(natoms, charge, PE (kcal/mol), Gsolv (kcal/mol or None),
            charges, wbo); an empty SimpleNamespace if g-xTB failed.
        """
        result = self._run(["--sp", *_water_options(water)], verbose, "singlepoint")
        if result is None:
            return SimpleNamespace()
        energy, charges, wbo, _ = result
        PE = energy * hartree2kcalpermol
        Gsolv = None
        if water is not None:
            gas = self._run(["--sp"], verbose, "singlepoint")
            if gas is not None:
                Gsolv = PE - gas[0] * hartree2kcalpermol
        return SimpleNamespace(natoms=self.natoms, charge=self.charge, PE=PE, Gsolv=Gsolv,
                               charges=charges, wbo=wbo)  # fmt: skip

    def optimize(self, water: str | None = None, verbose: bool = False) -> SimpleNamespace:
        """g-xTB geometry optimization (ANCopt, level 'normal'), like `GFN2xTB.optimize()`.

        Args:
            water (str | None): water solvation model, as in `singlepoint()`.
            verbose (bool): log the command line.

        Returns:
            SimpleNamespace(natoms, charge, PE (kcal/mol), charges, wbo, geometry); an empty
            SimpleNamespace if g-xTB failed.
        """
        result = self._run(["-o", "normal", *_water_options(water)], verbose, "optimize")
        if result is None or result[3] is None:
            return SimpleNamespace()
        energy, charges, wbo, geometry = result
        return SimpleNamespace(natoms=self.natoms, charge=self.charge,
                               PE=energy * hartree2kcalpermol, charges=charges, wbo=wbo,
                               geometry=geometry)  # fmt: skip

    def esp_surface_points(self, *args, **kwargs):
        raise NotImplementedError("g-xTB does not write the electrostatic potential; use GFN2xTB")

    def esp_volumetric(self, *args, **kwargs):
        raise NotImplementedError("g-xTB does not write the electrostatic potential; use GFN2xTB")


# calculator names accepted by Conf.singlepoint()/optimize() (case-insensitive)
XTB_CALCULATORS = {"xtb": GFN2xTB, "gfn2-xtb": GFN2xTB, "g-xtb": GxTB, "gxtb": GxTB}


def xtb_class(calculator) -> type[GFN2xTB] | None:
    """`GFN2xTB` for 'xTB'/'GFN2-xTB', `GxTB` for 'g-xTB'/'gxTB', else None."""
    if isinstance(calculator, str):
        return XTB_CALCULATORS.get(calculator.lower())
    return None
