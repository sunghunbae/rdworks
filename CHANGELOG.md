# Change Log

## 0.75.0 (Dec 15, 2026)
- documented g-xTB installation (README "Installing g-xTB" and the new `docs/xtb.md` page with the `rdworks.xtb` API)
- added g-xTB support next to the unchanged GFN2-xTB wrapper: `rdworks.xtb.gxtb.GxTB` (a `GFN2xTB` subclass with the same `singlepoint()`/`optimize()` interface) runs the g-xtb build of `xtb` (`--gxtb`; `$GXTB_EXEC` or `xtb` on PATH), and `Conf.singlepoint()`/`optimize()` (and `torsion_scan()`) accept `calculator='g-xTB'` (= `'gxTB'`; `'GFN2-xTB'` is an alias of `'xTB'`). Water models: `'gbe'` and `'cosmo'` (electrostatic only); `'gbsa'`/`'alpb'` use `'gbe'` and `'cpcmx'` uses `'cosmo'`; `Gsolv` is the solvated minus gas-phase energy. No ESP output. `rdworks.xtb.gxtb.xtb_class()` maps calculator names to the wrapper class
- `PkassoBackend` silences the `SyntaxWarning: invalid escape sequence '\.'` from svgutils (a pkasso dependency), which Python 3.12+ printed whenever it compiled `svgutils/compose.py` (first run, or every run without a bytecode cache); the filter applies only while pkasso is imported
- the PDF report (`--report`) has an ionizable-sites page per molecule: the atoms whose formal charge differs between the microstates (mapped through the heavy-atom skeleton, so tautomers map too; symmetry-equivalent atoms form one site), highlighted on a reference microstate, with the charge of each site vs pH, a table of site charges at pH 1.2, 6.5, and 7.4, and the site pKa values (pH where a site charge crosses a half-integer). New `rdworks.proton.report.ionizable_sites()`, `site_charge_curves()`, and `half_crossings()`
- `rdworks microstates` gained `--report out.pdf` (the same PDF report as `python -m rdworks.proton --report`) and now writes comma-separated (CSV) output to stdout and `-o` (it was tab-separated unless the file name ended in .csv)
- faster start of the `rdworks` command: `import rdworks` no longer imports `Conf`, `Mol`, `MolLibr`, `State*`, and `MatchedSeries` (with pandas, scipy, ase, networkx) up front; they load on first use (`from rdworks import Mol` and `rdworks.Mol` work as before). `rdworks microstates --help` takes ~0.6 s instead of ~4 s
- the pixi activation sets `PYTHONPYCACHEPREFIX=$CONDA_PREFIX/.pycache` instead of `PYTHONDONTWRITEBYTECODE=1`: the PyPI wheels (torch, torch-geometric, pkasso) ship without .pyc, so turning the bytecode cache off recompiled them on every start. A 4-molecule `rdworks microstates` run takes ~6 s instead of ~15 s (after the first run fills the cache)
- the pixi `default` environment (`pixi install`, `pixi shell`, `pixi run` without `-e`) now has the same features as `all` (every optional calculator) and is solved with it, so it is identical to `all` and, like it, available for Linux x86-64 and macOS 14+ on Apple silicon only; use `-e test` or `-e dev` for the core package on other platforms. `pixi.lock` regenerated (only `default` and `all` change)
- added a PDF report to the protomer pipeline: `python -m rdworks.proton ... --report out.pdf` (`rdworks.proton.report.write_report`) writes, per molecule, every enumerated microstate (2D drawing, SMILES, net charge), a table of microstate populations at pH 1.2, 6.5, and 7.4, population vs pH curves (one color per microstate), and the macrostate (average charge vs pH, population of each net charge). `prepare_states()` gained the keyword-only `ensembles` list that collects (name, input SMILES, microstates) of each scored molecule. Uses matplotlib (installed with `ase`)
- the default pKa model of `rdworks microstates` and `python -m rdworks.proton` is now pKasso with MolGpKa (`--backend pkasso`, MIT-licensed code and weights) instead of Uni-pKa (CC BY-NC 4.0 weights); use `--backend unipka` for Uni-pKa. The `rdworks` command now needs the `pkasso` extra by default. Added the pixi `pkasso` environment (Linux x86-64 and aarch64, macOS on Apple silicon, Windows; rdkit >= 2026.3.2, pandas < 3, Python < 3.14) and the `pkasso` feature to the `all` environment; `pixi.lock` now locks the `pkasso` environment and the updated `all` environment (the other environments are unchanged), and `uv.lock` adds `pkasso` and the previously missing `unipkainfer`, which moves the locked rdkit from 2025.9.3 to 2026.9.3
- added the pKasso backend for protomer ensembles: `rdworks.proton.PkassoBackend` (`get_backend("pkasso")`, `rdworks microstates --backend pkasso [--threads N]`, `python -m rdworks.proton --backend pkasso`) runs pKasso with the MolGpKa micro-pKa model, whose code and weights are MIT-licensed (commercial use allowed, unlike the CC BY-NC Uni-pKa weights). pKasso enumerates the microstates (including tautomers) and their populations at the target pH; `pkasso_to_microstates()` converts them to the module's free-energy convention, which reproduces pKasso's populations at other pH values. New optional dependency: `pip install rdworks[pkasso]` (`pkasso>=0.6.5`). `src/rdworks/proton/LICENSES.md` documents pKasso and MolGpKa
- the protomer package is `rdworks.proton` (named `rdworks.unipka` before release), split into `rdworks.proton.model` (`Microstate`, `populations()`), `rdworks.proton.backends` (`UniPkaBackend`, `PkassoBackend`, `MockBackend`, `get_backend()`), `rdworks.proton.pipeline` (standardization, selection, conformers, the pipeline command), and `rdworks.proton.cli`; the public names are re-exported from `rdworks.proton`
- added the `rdworks` command (console script `rdworks.proton.cli:main`): `rdworks microstates input.smi` reports the most likely microstate(s) of each SMILES at a pH with the Uni-pKa model as a tab-separated table (stdout or `-o`); options `--max-states` (default 4), `--min-pop` (0.3), `--pH` (7.4), `--max-charge` (+1), `--min-charge` (-1), `--model-dir`, `--device`, `--batch-size`, `--verbose`. Microstates are enumerated over at least net charges -2..+2 and the charge window only filters the reported states
- `rdworks.proton.select_states()` and `prepare_states()` accept an asymmetric charge window (`min_charge=`, `max_charge=`; default -`max_abs_charge`..+`max_abs_charge`)
- `UniPkaBackend(drop_unreasonable=True)` also drops O-protonated cations (`[O+;!H0]`, e.g. C=[OH+] or [OH2+]); the model gave them up to 10% population at pH 3 (acetic acid), and acetic acid at pH 3 is now 97.7% neutral as its predicted pKa of 4.64 implies
- added `rdworks.proton` for protomer ensembles at a target pH: standardization, microstate free energies from a pKa backend, Boltzmann populations, state selection (population cutoff, cumulative coverage, max states, max net charge; `select_states(min_coverage=)` flags `low_coverage`), and ETKDGv3 conformers minimized with MMFF94 (UFF fallback) written to SDF (`write_conformers()`, `ff`/`ff_energy` properties). `UniPkaBackend` enumerates microstates with `rdworks.microstate.StateNetwork` (Uni-pKa templates) and scores them with the Uni-pKa free-energy model from `unipkainfer`, batched per `prepare_states(batch_size=)`; its dimensionless energies are converted with the model's pH reference (`UNIPKA_PH_REFERENCE = 6.4579`), which reproduces pKa values such as acetic acid 4.64, pyridine 5.27, phenol 9.95, and piperazine 5.69/9.88. `drop_unreasonable=True` (default) removes enumerated states outside the model's training domain (`UnreasonablePatterns` matched with explicit Hs, and amide anions on sp3-only nitrogens), which the model otherwise scores spuriously low. `MockBackend` is a toy backend for testing. Command line: `python -m rdworks.proton -i mols.smi -o out --pH 7.4`; the conformer workers use the `spawn` start method, and importing the module leaves RDKit logging and pickling settings unchanged. New optional dependency: `pip install rdworks[unipka]` (`unipkainfer`), or the pixi `unipka` environment; the checkpoint is downloaded from Hugging Face on first use, and its weights are CC BY-NC 4.0 (commercial use needs permission). This replaces the unreleased `rdworks/cli/proton.py`
- added the pixi `all` environment with every optional calculator (`openff`, `aimnet2`, `uma`, `unipka`) for Linux x86-64 and macOS 14+ on Apple silicon; it pins the conda-forge `pytorch` to 2.13 and `setuptools` below 81 for `fairchem-core`, and the `unipka` feature keeps the conda-forge `pandas` below 3 for `unipkainfer`. `pixi.lock` now locks the `unipka` and `all` environments; the other environments are unchanged
- moved `rdworks.io`, `rdworks.readers`, `rdworks.writers`, `rdworks.xml`, and `rdworks.view` into the `rdworks.io` package (`rdworks.io.io`, `rdworks.io.readers`, `rdworks.io.writers`, `rdworks.io.xml`, `rdworks.io.view`). `from rdworks.io import read_sdf, to_sdf, ...` keeps working (names are forwarded lazily, PEP 562); imports from `rdworks.readers`, `rdworks.writers`, `rdworks.xml`, and `rdworks.view` must change to the `rdworks.io.*` modules
- moved `rdworks.scaffold`, `rdworks.rgroup`, and `rdworks.matchedseries` into the `rdworks.scaffold` package (`rdworks.scaffold.scaffold`, `rdworks.scaffold.rgroup`, `rdworks.scaffold.matchedseries`). `from rdworks.scaffold import breakup, scaffold_tree, ...` and `rdworks.MatchedSeries` keep working; imports from `rdworks.rgroup` and `rdworks.matchedseries` must change to `rdworks.scaffold.rgroup` and `rdworks.scaffold.matchedseries` (the package does not import them itself, to avoid a circular import with `rdworks.mol`)
- removed the batch-calculator interface: `rdworks.batch` (`Batch`, `prepare_batches()`), `rdworks.conf.batch_singlepoint()`, `batch_optimize()`, `DummyBatchSinglePointer`, `DummyBatchOptimizer`, `MolLibr.to_batches()`, and the `batchsize_atoms` argument of `Mol.make_confs()`, `Mol.singlepoint_confs()`, and `Mol.optimize_confs()` (passing it now raises `TypeError`); it served the external `batchopt` package, which is not on PyPI. ASE calculator objects still work and run one conformer at a time; AIMNet2 (`calculator='AIMNet2'`) is supported natively
- removed the `NMRCLUST`, `BitQT`, `DynamicTreeCut`, and `AutoGraph` clustering methods (and the unused `RCKmeans`) with the `rdworks.cluster` package; `Mol.cluster_confs()` supports `QT` (default), `Butina`, and `DQT`, and other names raise `NotImplementedError`. In a benchmark the removed methods crashed (`BitQT` with current `bitarray`) or merged distinct conformations (clusters up to 3.6 A across, often a single cluster). `centroid_medoid()` moved to `rdworks.utils`, and `bitarray` is no longer a dependency
- removed the `batchopt` example from the README
- the GAFF/OpenFF, AIMNet2, and UMA calculators are top-level packages `rdworks.openff`, `rdworks.aimnet2`, and `rdworks.uma` (implementations in `rdworks.openff.openforcefield`, `rdworks.aimnet2.aimnet2`, `rdworks.uma.uma`; each package re-exports `singlepoint()`, `optimize()`, `constrained_optimize()`, and `is_supported()`); they were briefly under `rdworks.torsion` during this release cycle, and `rdworks.torsion.openforcefield`, `.aimnet2`, and `.uma` no longer exist
- docs: replaced `docs/utils.md` (copied networkx `Graph` notes) with the `rdworks.utils` and `rdworks.units` API, and fixed all 50 mkdocs/griffe docstring warnings, so `mkdocs build --strict` passes: parameter names now match the signatures (`StateNetwork.set_energies(dG)`, `StateNetwork.get_population(ph_values)`, `Mol.has_substr(substr)`, `fix_decimals_in_list(in_list)`, `fix_decimals_in_dict(in_dict)`, `orient_rgroup_to_attachment(rgroup_mol, scaffold_orientations)`), stale `fmax`/`max_iter` removed from `Mol.singlepoint_confs()`, `compute()` options documented under "Other Parameters", `name (type) :` typos fixed, return annotations added to three `matchedseries` functions, and the `rgroup.connect_core_and_chains` example now renders as code
- docs: added the Torsion page (`docs/torsion.md`: scan methods, calculators, and API for `rdworks.torsion` submodules), synced `docs/index.md` with README.md, replaced the stale README torsion example (`calculate_sp_torsion_energies`) with `torsion_scan()`/`torsion_drive()` examples, added a calculator usage example, and fixed outdated `Mol.torsion_scan()`/`Conf.torsion_scan()` docstrings (default `interval` is 20.0; no `batchsize_atoms` argument)
- added `rdworks.uma` with `singlepoint()`, `optimize()`, and `constrained_optimize()` for the fairchem UMA machine-learned interatomic potential (https://github.com/facebookresearch/fairchem): `FAIRChemCalculator` with the `uma-s-1p2p1-ft-d4rev` model and `omol` task by default, ASE optimizers (FIRE by default; `'LBFGS'`, `'BFGS'`), torsions held exactly with `ase.constraints.FixInternals`; uses `conf.charge` and `conf.spin`. `Conf.singlepoint()`, `Conf.optimize()`, `torsion_scan()`, and `torsion_drive()` accept `calculator='UMA'` or another UMA model name. New optional dependency: `pip install rdworks[uma]` (`fairchem-core`), or the pixi `uma` environment; the checkpoints need Hugging Face access to facebook/UMA
- added `rdworks.aimnet2` with `singlepoint()`, `optimize()`, and `constrained_optimize()` for the AIMNet2 neural network potential (https://github.com/isayevlab/aimnetcentral): energies from `AIMNet2Calculator`, (constrained) optimizations with TorchSim through `AIMNet2TorchSim` (FIRE by default; `optimizer='lbfgs'`, `'bfgs'`, or `'gradient_descent'`); the torsion is held by a harmonic restraint whose energy is excluded from `E_tot(kcal/mol)`; uses `conf.charge` and, for NSE models, `conf.spin`. `Conf.singlepoint()`, `Conf.optimize()`, `torsion_scan()`, and `torsion_drive()` accept `calculator='AIMNet2'` or another AIMNet2 model name (e.g. `'AIMNet2-B973c'`). New optional dependencies: `pip install rdworks[aimnet2]` (`aimnet`, `torch-sim-atomistic`), or the pixi `aimnet2` environment
- `Conf.singlepoint()` and `Conf.optimize()` accept the GAFF/OpenFF force fields (`'GAFF'`, `'GAFF2'`, `'Parsley'`, `'Sage'`, `'Rosemary'`) and AIMNet2 models; passing `water` with them raises `ValueError` (gas phase only)
- fixed `torsion_drive()` with RDKit force fields occasionally failing with "no (converged) energy data": the RDKit minimizer in `rdworks.torsion.wavefront.constrained_optimize()` could stall without converging (about 0.5% of constrained starts), so the first grid point of a scan was dropped; the minimizer now restarts every 200 iterations within `max_iter`
- added `rdworks.openff` with `singlepoint()`, `optimize()`, and `constrained_optimize()` for Amber GAFF/GAFF2 and OpenFF Parsley/Sage/Rosemary force fields (OpenMM, gas phase; NAGL AM1-BCC charges by default, `charge_method='am1bcc'` with AmberTools); props and return values follow `Conf.singlepoint()`, `Conf.optimize()`, and `rdworks.torsion.wavefront.constrained_optimize()`. `torsion_scan()` and `torsion_drive()` accept `calculator='GAFF'`, `'GAFF2'`, `'Parsley'`, `'Sage'`, or `'Rosemary'`. New optional dependencies: `pip install rdworks[openff]`, or the pixi `openff` environment (adds conda-forge `openmmforcefields` and `ambertools` for GAFF)
- added TorsionDrive torsion scans (`rdworks.torsion.wavefront`, https://doi.org/10.1063/5.0009232): `torsion_drive(conf, calculator, ...)` scans each torsion on a periodic grid by wavefront propagation of torsion-constrained optimizations (MMFF94, MMFF94s, UFF, or ASE calculators) and stores profiles in `conf.props['torsion']` in the same format as `torsion_scan()`; `constrained_optimize()` and `torsion_drive_profile()` are also exported from `rdworks.torsion`
- split `rdworks.torsion` into a package: `rdworks.torsion.atom_indices` (rotatable-bond detection), `rdworks.torsion.fragment` (torsion fragments), `rdworks.torsion.sp_relaxation` (torsion energy scans), and `rdworks.torsion.plot` (plot data); all public functions are re-exported from `rdworks.torsion`, so existing imports keep working
- changed `import rdworks` to only attach a `logging.NullHandler` to the `rdworks` logger (no handler, level or format is set) and to no longer change RDKit's log level; configure output with `logging.basicConfig(level=logging.INFO)` and silence RDKit with `RDLogger.DisableLog("rdApp.*")`
- replaced all bare `except:` and swallowed `except Exception` blocks with specific exception types (original errors are chained with `from e`); unrelated programming errors are no longer hidden
- replaced diagnostic `print()` calls with module loggers (`logging.getLogger(__name__)`), including `verbose=True` output of `breakup()` and `StateNetwork.build()` (now `INFO` level)
- fixed `Mol.qed()` reporting a descriptor calculation error as "unknown property"
- changed report methods to return a `str` instead of printing: `Mol.report_stereo()`, `Mol.report_props()`, `State.info()`, `StateEnsemble.info()`, `StateNetwork.info()`, and `DescriptiveDraw.show_styles()`; use `print(mol.report_props())` to display (text is unchanged except the `edeges` typo in `StateNetwork.info()`)
- added `MolLibr.report_duplicates()` returning the duplicates report as a `str`; `MolLibr.unique(report=True)` now logs it at `INFO` level instead of printing
- added pixi workspace and conda package build (`pixi build`) configuration to `pyproject.toml`
- `complete_stereoisomers()` and `complete_tautomers()` live in `rdworks.complete`, which imports `Mol` and `MolLibr` at module level; `rdworks.stereoisomers` and `rdworks.tautomers` keep only the RDKit-level helpers (`can_have_stereo()`, the enumerators) plus lazy aliases, so `from rdworks.stereoisomers import complete_stereoisomers` and `from rdworks.tautomers import complete_tautomers` still work
- fixed `can_have_stereo()` missing E/Z double bonds (e.g. 2-butene, imines, enols), which undercounted `complete_tautomers()` results
- fixed `complete_stereoisomers()` modifying the input `Mol` (name and stereochemistry)
- fixed `complete_tautomers()` dropping the name when a single result remains
- changed `make_confs()` in `Mol` to take explicit `calculator`, `water`, `batchsize_atoms`, `seed`, `prune_rms`, and `verbose` arguments
```py
m = m.make_confs(n=50, calculator='UFF', seed=42, prune_rms=0.5)
```
- fixed `make_confs()` crashing with `verbose=True` or `calculator=...`, unsupported `method` (e.g. `CONFORGE`), `n < 1`, or failed embedding
- changed `make_confs()` to fall back to UFF when MMFF94 has no parameters (e.g. B, Se, metals) and to keep existing conformers if it fails
- replaced shared `Mol.ETKDG_params` with `Mol.etkdg_params()`, which builds fresh multi-threaded ETKDGv3 parameters per call
- fixed `Conf.singlepoint()` raising an unclear `AttributeError` when a force field cannot be set up
- fixed `sort_confs()` crashing with `verbose=True` and a `calculator`
- fixed `drop_confs(cluster=True)` not dropping non-centroid conformers
- fixed `cluster_confs(method='DQT')` torsion difference wrapping and RMS normalization
- fixed `Mol.__hash__` to be consistent with `__eq__` (InChIKey), and `__eq__` with non-`Mol` objects
- fixed `is_matching()` ignoring descriptor bounds of 0 and stripping `~`/`!` beyond the leading marker
- removed broken `Mol.__next__` (iterate with `for conf in mol`)
- `align_confs()`, `draw()`, and `has_substr()` now raise `ValueError` for invalid input
- fixed `Mol()` from a 3D `Chem.Mol` with explicit hydrogens dropping a single conformer and crashing with multiple conformers (`clean_2d()` now returns one `Chem.Mol` per 3D conformer)
- fixed `desalt_smiles()` returning non-canonical SMILES, so a salt and its free form now give the same `Mol.smiles`
- fixed `desalt_smiles()` silently dropping invalid fragments and rejecting ring closures across `.` (e.g. `C1.C1`); invalid SMILES raise `ValueError`
- fixed `generate_inchi_key()` returning `None` when InChI is unavailable (e.g. dummy atoms); it returns `""` and `Mol` equality falls back to canonical SMILES
- `standardize()` now raises `ValueError` for invalid SMILES and `TypeError` for unsupported input
- fixed `SyntaxWarning` (invalid escape sequence) in `xtb/wrapper.py`
- fixed stale `Conf.positions` and `Conf.molblock` after `optimize()`, `sync()`, or `set_torsion_angle()`, which made ASE calculations, `serialize()` (including `Mol.serialize()`), `to_xyz()`, `to_geometry()`, and `to_turbomole()` use the old geometry; both are now properties computed from the current coordinates
- fixed `Conf.COG` and `Conf.Rg` always raising `AttributeError`
- fixed `Conf()` sharing the input `Chem.Mol` (coordinate changes moved the caller's molecule); the input is now copied and `name` is set on it
- `Conf()` now raises `ValueError` for an invalid MolBlock (previously not raised) and for input without exactly one conformer
- fixed `Conf.has_acceptable_bond_lengths()` always returning `False` by comparing with bond-order-adjusted covalent radii instead of van der Waals radii
- fixed `prepare_batches()` creating an empty batch when a conformer exceeds `batchsize_atoms`
- fixed `batch_singlepoint()` and `batch_optimize()` losing conformer names and props (stale energy and cluster props are dropped); a mismatched result count raises `RuntimeError`
- changed `str(Conf)` to show the SMILES instead of the object address
- fixed `calculate_fingerprints()` crashing on `rdworks.Mol` input; it now accepts `rdworks.Mol` and `rdkit.Chem.Mol`, and Morgan fingerprints use `rdFingerprintGenerator` (same bits as the deprecated `GetMorganFingerprintAsBitVect()`)
- fixed `MolLibr.pick_diverse()`, which always failed: it passed `rdworks.Mol` objects to the fingerprint function and a distance function to `LazyBitVectorPick()`, and would have kept the first `n` molecules instead of the picked ones
```py
libr = libr.pick_diverse(10, seed=0, fp_type='morgan')
```
- fixed `MolLibr` slicing (`libr[a:b]`) renaming the original library's molecules to `entry.N` and resetting compute settings
- fixed `MolLibr()` renaming the `rdworks.Mol` objects passed to it; only libraries with no named molecules are named `entry.1`, `entry.2`, ...
- fixed `MolLibr()` adding `None` for `rdworks.Conf` input and silently duplicating the previous molecule for unsupported input, which now raises `TypeError`
- fixed `MolLibr ==` returning `True` when one library is a subset of the other
- fixed `MolLibr` `-`, `-=`, `&`, and `&=` returning molecules in an arbitrary order that varied between Python sessions; results now keep the library order
- fixed `MolLibr.to_html()` always raising `AttributeError`; it embeds an SVG depiction and the name of each molecule
- fixed `MolLibr.to_batches()` creating an empty batch when a conformer exceeds `batchsize_atoms`; charges are now taken from each conformer
- removed broken `MolLibr.__next__` (iterate with `for mol in libr`)
- added shared writers `to_geometry()`, `to_xyz()`, `to_turbomole()`, `to_sdf()`, `to_png()`, `to_svg()`, `to_df()`, and `to_csv()` to `rdworks.io`; they accept `Conf`, `Mol`, `MolLibr`, or `rdkit.Chem.Mol`, and the `to_*` methods of `Conf`, `Mol`, and `MolLibr` now call them (existing calls keep working)
```py
import rdworks.io as rwio
rwio.to_xyz(libr, path='confs.xyz')   # same as libr.to_xyz(path='confs.xyz')
rwio.to_sdf(mol, confs=True)          # same as mol.to_sdf(confs=True)
```
- added `to_geometry()`, `to_xyz()` (all conformers), `to_turbomole()`, `to_df()`, and `to_csv()` to `Mol`; `to_xyz()` to `MolLibr`; and `to_df()` and `to_csv()` to `Conf`
- added an optional `path` to `to_xyz()`, `to_sdf()`, `to_png()`, and `to_svg()` of `Conf` and `Mol` and to `MolLibr.to_svg()`; `MolLibr.to_sdf()` returns SDF strings when `path` is omitted
- fixed `to_turbomole(bohr=True)` writing the `$coord` (Bohr) header with Angstrom values; coordinates are now converted (`units.angstrom2bohr` added)
- changed the XYZ comment line to the conformer name (was blank), so frames of multi-conformer XYZ files are identifiable
- changed `MolLibr.to_png(filename)` to also return the image after saving it
- changed `to_df()` column order to `name`, `smiles`, then properties in first-seen order (previously varied between Python sessions)
- `rdworks.io` no longer imports `Conf`, `Mol`, and `MolLibr` at module level (avoids a circular import); the readers import them when called
- fixed per-site charges (micro-pKa, `get_plot_data_pH_vs_site_charge()`) mixing different atoms: microstates rebuilt from canonical SMILES number atoms differently from the initial state, so all states are now mapped onto the initial state (`microstate.atom_index_map()`) and site indices refer to the atoms of the input SMILES
- fixed `StateNetwork.build()` adding the initial molecule twice (double-counting its population) when the input SMILES is not canonical; `State` equality, hashing, `StateEnsemble.drop()`, and graph nodes now use the canonical SMILES (`State.key`)
- fixed `beta_constant()` returning kT instead of 1/kT; the default temperature is now 298.15 K (was 278.15 K)
- fixed `Boltzmann_weights()` and `Boltzmann_weighted_average()` rejecting integer lists
- fixed `State.update()` and `State.deserialize()` duplicating ionizable site names; `State` is now hashable
- fixed tautomers dropping the charge limits and protomer/tautomer rules of their state, and a non-canonical input SMILES being returned as its own tautomer
- fixed `QupkakeMicrostates.get_populations()` always raising `UnboundLocalError` and `QupkakeMicrostates.populate()` calling a nonexistent `Conf.potential_energy()`
- `StateEnsemble.get_plot_data_pH_vs_charge()` accepts a list of pH values; `InflectionDetector` raises `ValueError` for fewer than 5 points
- fixed `render_matrix_grid()` (used by `MolLibr.to_svg()` and `to_png()`) ignoring `atom_index`, `redraw`, and `coordgen`
- fixed `view.rescale()` always raising `AttributeError` (`np.float`) and scaling about the wrong center; it now scales about the centroid
- `view.rotation_matrix()` and `view.rotate()` raise `ValueError` for an invalid axis (previously returned None)
- fixed `DescriptiveDraw.set_style()` and `draw()` style overrides changing the styles of all instances; `draw()` now accepts an empty `circles` list and an integer `r`, and raises `ValueError` for an unknown style
- fixed `DescriptiveDraw` colours (RGB divided by 255 instead of 256)
- `rgroup.most_common` and `rgroup.most_common_in_NP` are no longer hardcoded; they are loaded lazily from `data/Rgroups.json` on first access (values unchanged)
- fixed `connect_core_and_chains()` crashing with `AttributeError` on invalid input SMILES (it returns `None` as documented) and on a bare dummy atom with no neighbor, and `expand_rgroup()` crashing in `MolLibr.rename()` when a combination cannot be connected (e.g. pentavalent carbon); failed combinations are now skipped with a message
- removed broken `MatchedSeries.__next__` (iterate with `for s in series`) and fixed the `template_coord2D` attribute typo (`template_coords2D` was never set)
- fixed `MatchedSeries` helpers (`get_attachment_orientation()`, `calculate_bond_length()`, `get_average_bond_length()`, `standardize_rgroup_scales()`, `template()`) computing 2D coordinates in-place on the input molecules; an unknown `sort_props` entry raises `ValueError` instead of crashing with `TypeError` during sorting
- fixed `breakup()` terminating the whole batch as soon as a parent has only one ring or is fully fused (later parents were skipped) and removing the fusion bond between the first two shared atoms of the parent instead of the fusion bond of the 3-membered ring being removed (epoxides/aziridines fused next to another fusion generated wrong scaffolds)
- fixed `rigid_fragment_indices()` and `BRICS_fragment_indices()` dropping the atoms at one end of each cut bond and returning empty groups; both now partition all heavy atoms via connected components (replacing the broken `depth_first_search()`)
- fixed `remove_exocyclic()` raising `ValueError` (empty bond indices) for acyclic molecules and for ring systems connected only through linkers; it is now equivalent to `MurckoScaffold.GetScaffoldForMol()`
- fixed `mollibr.py` and `microstate.py` importing `Conf`/`Mol` from the `rdworks` package instead of their defining modules, which made `MolLibr`, `MatchedSeries`, `rgroup`, and the microstate classes depend on the import order in `rdworks/__init__.py`; added `tests/test_import_structure.py` to check that every submodule imports on its own
- split `rdworks.io` into `rdworks.readers` (`read_*`, `merge_csv`; imports `Conf`, `Mol`, and `MolLibr` at module level) and `rdworks.writers` (`to_*`; imports none of them and dispatches on a `_rdworks_kind` class attribute), removing the function-level imports that worked around the circular import; `rdworks.io` re-exports both, so existing imports keep working
- fixed `utils.compute()` passing each argument tuple as a single argument in its process-pool path, so `read_smi()`, `read_sdf()`, `read_csv()`, and `read_mae()` failed for `max_workers > 1`
- added an import-linter layers contract (`[tool.importlinter]` in `pyproject.toml`, run by `lint-imports` and `tests/test_import_structure.py`) that keeps lower modules from importing higher ones; made `rdworks.cluster` a regular package (added `__init__.py`) so the contract covers it
- moved `Batch` and `prepare_batches()` from `rdworks.conf` to the new low-level `rdworks.batch` (`rdworks.conf` re-exports both), so `rdworks.torsion` imports it at module level instead of importing `rdworks.conf` inside two functions; this removes the last circular import between `conf` and `torsion`
- fixed `Pandas4Warning` from `centroid_betweenness()` (`rdworks.cluster.autograph`) under pandas 3: it no longer calls `DataFrame.sort_values(inplace=True)`, which pandas 3 deprecates (PDEP-8)

## 0.73.1 (Nov 25, 2025)
- created separate `batch.py`
- added concurrency to `singlepoint_confs()` in `Mol`
- added `calculate_sp_torsion_energies()` for single-point based torsion energies in `Mol` and `Conf`
- added concurrency to `optimize_confs()` in `Mol`
```py
m = m.make_confs(n=50).compute(max_workers=4, chunksize=2, progress=True)
m = m.optimize_confs(calculator='xTB', water='alpb')
```

## 0.72.7 (Nov 18, 2025)
- added `to_geometry()` to `Conf`
- added electrostatic potential surface calculation to `Conf` and `Mol`
- changed `get_geometric_SASA()` to a property `.SASA` in `Conf`
- changed `get_geometric_SASA()` to `get_SASA()` in `Mol`

## 0.71.3 (Nov 12, 2025)
- added `get_geometric_SASA()` to `Conf` and `Mol` (3D conformer-dependent solvent accessible surface area)
- added check a torsion angle atoms are in a ring for macrocycles at `get_torsion_angle_atom_indices()`
 
## 0.70.3 (Nov 7, 2025)
- fixed `get_charge_groups_per_site()`
  
## 0.70.2 (Nov 3, 2025)
- fixed micro- and macro-pKa calculations
- added micro- and macro-pKa tests

## 0.69.0 (Oct 27, 2025)
- added `DescriptiveDraw` class to `view.py`
- modified `Mol.align_confs()`, `Mol.cluster_confs()`, and `Mol.drop_confs()` for introducing spyrmsd symmetry-aware rmsd. 
- removed `altair` and `seaborn` dependencies

## 0.68.1 (Oct 20, 2025)
- added `pick_diverse()` to `MolLibr` class
- restructured `utils.py`
- renamed `display.py` as `view.py` and `readin.py` as `fileio.py`

## 0.67.3 (Oct 19, 2025)
- dictionary data are revised to have string key in `torsion_key` related functions to 
  avoid type change of key durin gJSON-serialization/deserialization.
  
## 0.67.2 (Oct 16, 2025)
- revised `serialize()` and `deserialize()` in `microstate.py`
- added `sort()` to `StateEnsemble` class to sort states by population(s) at given pH(s).
- revised `serialize()`, `deserialize()`, `compress_string()` and `decompress_string()` in the `utils.py`  

## 0.66.2 (Oct 15, 2025)
- added `serialize()` and `deserialize()` to `State`, `StateEnsemble`, and `StateNetwork` classes
- added `get_population()`, `get_micro_pKa()`, `get_macro_pKa()`, `get_pH_population_chart()` to `StateEnsemble`  class.
- made `StateNetwork` class call the `StateEnsemble` class methods for above functions.
- added `trim()` to `StateEnsemble` and `StateNetwork` classes
  
## 0.65.2 (Oct 12, 2025)
- added `Boltzmann_weights()`, `beta_constant()` at `microstate.py`
- revised `Boltzmann_weighted_average()` to take list or np.ndarray

## 0.64.2 (Oct 10, 2025)
- renamed functions and added @property decorators for `Conf` and `Mol`
- splitted `test_basic.py` into `test_conf.py`, `test_mol.py`, and `test_mollibr.py`
- revised serialize and deserialize functions for `Conf` and `Mol`
- cleaned up batch related functions
  
## 0.63.3 (Oct 8, 2025)
- added `networkx` dependency
  
## 0.63.2 (Oct 5, 2025)
- added `notebook/` documentation 
- added `State.energy`

## 0.62.1 (Oct 3, 2025)
- removed `mendeleev` dependency; replaced by rdkit.Chem.GetPeriodicTable()
- added `altair` dependency for `StateNetwork.population_chart()`
   
## 0.61.5 (Oct 3, 2025)
- added `State`, `StateEnsemble`, and `StateNetwork` classes to `microstate.py`
  
## 0.60.1 (Sep 6, 2025)
- added `to_molblock()` in `Mol`
- `Mol.serialize()` contains `rdmol`
  
## 0.59.3 (Sep 5, 2025)
- changed to default `compressed=True` in `serialize()` and `deserialize()` functions.

## 0.59.2 (Aug 30, 2025)
- fixed calculator(batch.rdmols, **kwargs).run() instead of calculator(batch.rdmols).run(**kwargs)

## 0.59.1 (Aug 28, 2025)
- added `prep_confs_batches()` in `conf.py`
- added `batch_optimize()` in `conf.py`
- added `batch_singlepoint()` in `conf.py`
- added `Mol.singlepoint()` that runs `batch_singlepoint()` if `batchsize_atoms` is set.
- renamed `Conf.potential_energy()` to `Conf.singlepoint()`

## 0.58.1 (Aug 27, 2025)
- added `Conf.torsion_energies_batch()` to use BatchOptimze
  
## 0.57.1 (July 24, 2025)
- reorient R-group such that attachment vector between scaffold and R-group align
- `MatchedSeries.report()` writes HTML files.
  
## 0.56.1 (July 23, 2025)
- maintain stereochemistry during tautomer enumeration
   
## 0.55.1 (July 23, 2025)
- put `complete_stereoisomers()` and `complete_tautomers()` in `complete.py`
- debugged `conf.py`:` data['angle'].append(conf.props['angle'])`
  
## 0.54.1 (July 11, 2025)
- removed `pka.py`
- changed APIs of `MicroStates()` class
- added `encoding='utf-8'` to the subprocess in the xtb wrapper

## 0.53.1 (July 2, 2025)
- added `count_stereoisomers()` to `Mol()` class
- moved `complete_stereoisomers()` from `stereoisomers.py` to `workflow.py`
- moved `complete_tautomers()` from `tautomers.py` to `workflow.py`
- 
## 0.52.1
- added `MicroStates()` class
- added `-c` charge option to the `GFNxTB()` subprocess.run()
- added `charge()` method to the `Conf()` class
- removed `cpx()` method from the `GFNxTB()` class
- added `tempfile` to the file I/O tests
  
## 0.51.1
- added `protonate()` and `deprotonate()` to `Conf()` class
- added `from_molblock()` to `Mol()` class
  
## 0.50.1
- added `optimize` test in `GFN2xTB()` class

## 0.49.1
- added `calculator` as a `**kwargs` key in some functions including `drop_confs()`
  
## 0.48.1
- revised `IonizedStates()` class for the pKa prediction
- reorganized `tests/`
  
## 0.47.1
- added `**kwargs` option to `sort_confs()` and `optimize_confs()` in `Mol()` class.
- fixed `GFN2xTB().singlepoint()` output handling in the `Conf().potential_energy()`

## 0.44.1
- added `to_turbomole_coord()` to `Conf()` and `GFN2xTB()` classes that generates strings of the TurboMole `coord` file.
- added `is_cpcmx_ready()` to `GFN2xTB()` class to check `--cpcmx` option is available in xtb.
added `is_cpx_ready()` to `GFN2xTB()` class to check `cpx` is accessible in the system.
- added the `CPCM-X` method to `GFN2xTB()` class.

## 0.43.2
- fixed processing of `GFN2xTB().optimize()` return value (SimpleNamespace)
  
## 0.43.1
- added `to_smi()` to `Conf()`. SMILES containing explicit hydrogens.

## 0.42.1
- added boolean outputs (`frag_created` and `wbo_filtered`) to `torsion.create_torsion_fragment()`: 
    `(frag_rdmol, frag_indices, frag_created, wbo_filtered) = create_torsion_fragment(rdmol, indices)`

## 0.41.1
- added `compressed` option to `Conf.__init__()` for molblock string

## 0.40.2
- fixed `Conf.__init__()` to initialize with molblock string
- `Chem.MolFromMolBlock(sanitize=False, removeHs=False, strictParsing=True)`

## 0.40.1
- added a dictionary `drugs` in `testdata.py`
- added `compress_string()` and `decompress_string()` to `utils.py`
- added `compressed(default: False)` argument to `serialize()` and `deserialize()` of `Conf` and `Mol`
- added `compressed(default: False)` argument to `Conf.to_molblock()`
  
## 0.39.1
- added `torsion_energies_one()` to `Conf`
- fixed `serialize()` and `deserialize()`
  
## 0.38.1
- added `generate_inchi_key()` to `rdworks.std`
  
## 0.37.1
- added `torsion_energies()` to `Conf` (and use it in `Mol`)
- added `torsion_atoms()` to `Conf`
- added rdDepictor.Compute2DCoords(mol) to `std.clean_2d()`

## 0.36.4
- fixed `create_torsion_fragment()` for small molecule that does not need fragmentation
- fixed `CONFORGE` tempfile issue
  
## 0.28
- added an option to torsion profile that uses a fragment instead of the full molecule.
- adopted `mendeleev` package to handle periodic table elements such as radii

## 0.27
- added xtb.wrapper singlepoint and optimize
- migrate from including external pytorch dependent pacakges: aimnet2 and auto3d
- support AIMNet2 through ASE calculator
- migrate from ANI-2x to AIMNet2
- renamed .is_nn_applicable() as .nnp_ready() with default model
- changed `decimal_places` to `decimals`
- changed conformer generation methods `RDKit_ETKDG` to `ETKDG` and `CDPL_CONFORGE` to `CONFORGE`
- renamed .serialize() as .dumps()
- added MolBlock interface for Conf: Conf(<molblockstring>) and Conf.to_molblock()
- added MolLibr.align_drawing()
- added Mol.rotate_drawing()
