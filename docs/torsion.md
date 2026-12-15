## Torsion Scans

`rdworks.torsion` finds rotatable torsions, builds torsion fragments, and calculates torsion
energy profiles. Two scan methods store the same profile format in `props['torsion']`, a
list of dicts with `indices`, `angle`, `E_rel(kcal/mol)`, and `torsion_angle_idx` (plus
`frag` and `frag_indices` when the torsion is scanned on a fragment, `simplify=True`).

| Method | What it does | Where results go |
| --- | --- | --- |
| `torsion_scan()` (also `Conf.torsion_scan()`, `Mol.torsion_scan()`) | sets each torsion angle and relaxes the whole structure; fast, but the angle drifts during relaxation | `conf.props['torsion']` (`mol.props['torsion']` for `Mol`) |
| `torsion_drive()` | TorsionDrive ([Qiu et al. 2020](https://doi.org/10.1063/5.0009232)): constrained optimizations on a periodic grid with wavefront propagation, so each grid point keeps the lowest energy reachable from its neighbors | `conf.props['torsion']` |

```py
from rdworks import Mol
from rdworks.torsion import torsion_drive, get_torsion_plot_data

mol = Mol("CC(=O)Nc1ccc(O)cc1", "acetaminophen").make_confs(n=10).optimize_confs().sort_confs()

# relaxed scan of the first conformer
mol = mol.torsion_scan(calculator="MMFF94", interval=20.0)

# TorsionDrive of one torsion with the OpenFF Sage force field
conf = mol.confs[0]
conf.get_torsion_angle_atoms()  # [(5, 4, 3, 1)]
conf = torsion_drive(conf, calculator="Sage", torsion_angle_idx=0, interval=15.0)
plot_data = get_torsion_plot_data(conf.props["torsion"])  # {'idx', 'angle', 'E_rel(kcal/mol)'}
```

## Calculators

The same `calculator` values work in `Conf.singlepoint()`, `Conf.optimize()`,
`Mol.optimize_confs()`, `torsion_scan()`, and `torsion_drive()`:

| `calculator` | Module | Install |
| --- | --- | --- |
| `'MMFF94'`, `'MMFF94s'`, `'UFF'` | RDKit | included |
| ASE calculator object | ASE | the calculator's own package |
| `'xTB'` (not in `torsion_drive()`) | `rdworks.xtb` | `xtb` executable on `PATH` |
| `'g-xTB'` (not in `torsion_drive()`) | `rdworks.xtb.gxtb` | g-xtb build of `xtb` as `$GXTB_EXEC` or on `PATH` |
| `'Parsley'`, `'Sage'`, `'Rosemary'`, `'GAFF'`, `'GAFF2'` | `rdworks.openff` (OpenMM) | `pip install "rdworks[openff]"`; GAFF also needs conda-forge `openmmforcefields ambertools` |
| `'AIMNet2'`, `'AIMNet2-B973c'`, ... | `rdworks.aimnet2` (TorchSim) | `pip install "rdworks[aimnet2]"` |
| `'UMA'` (= `uma-s-1p2p1-ft-d4rev`, `omol` task), ... | `rdworks.uma` (fairchem, ASE) | `pip install "rdworks[uma]"` and Hugging Face access to facebook/UMA |

GAFF/OpenFF, AIMNet2, and UMA calculations are in the gas phase; passing `water` with
them raises `ValueError`. Each of these modules provides `singlepoint()`, `optimize()`, and
`constrained_optimize()` with the same props and return values as `Conf.singlepoint()`,
`Conf.optimize()`, and `rdworks.torsion.wavefront.constrained_optimize()`.

!!! note "Convergence"
    `fmax` is the max atomic force in eV/Å for ASE, GAFF/OpenFF, AIMNet2, and UMA (the RDKit
    force fields use their own convergence criteria). For soft, coupled torsions
    (e.g. diphenyl ether) a loose `fmax` can under-relax neighboring torsions and make
    `torsion_drive()` slow; tighten `fmax` rather than raising `energy_decrease_thresh`,
    which can give wrong profiles.

## API

::: rdworks.torsion.sp_relaxation
    handler: python
    options:
        show_source: false

::: rdworks.torsion.wavefront
    handler: python
    options:
        show_source: false

::: rdworks.openff.openforcefield
    handler: python
    options:
        show_source: false

::: rdworks.aimnet2.aimnet2
    handler: python
    options:
        show_source: false

::: rdworks.uma.uma
    handler: python
    options:
        show_source: false

::: rdworks.torsion.atom_indices
    handler: python
    options:
        show_source: false

::: rdworks.torsion.fragment
    handler: python
    options:
        show_source: false

::: rdworks.torsion.plot
    handler: python
    options:
        show_source: false
