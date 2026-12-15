# RDWORKS

rdworks is inspired by pandas. 
Many rdworks functions work like pandas and can be chained into a workflow.


## Installation

rdworks requires Python 3.12 or later.

```sh
$ pip install rdworks

# or build from the source
$ pip install git+https://github.com/sunghunbae/rdworks.git

# or if you use uv package/project manager
$ uv add rdworks

# or if you use pixi (rdworks is on PyPI, not conda-forge; see "Installation with pixi" below)
$ pixi add --pypi rdworks
```

The core package covers compound libraries, stereoisomers, tautomers, conformers,
microstates, and torsion scans with the RDKit force fields (`MMFF94`, `MMFF94s`, `UFF`)
or any ASE calculator.

### Optional extras

`pip install rdworks` installs only the core dependencies (about 400 MB). The extra
calculators are optional dependency groups ("extras") that are installed only when named in
brackets. The extras are new since the last PyPI release (0.74.1), which does not define
them: until the next release, install the extras from the source repository (pip only warns
`rdworks 0.74.1 does not provide the extra` and installs the core package):

| Extra | Enables | Installs |
| --- | --- | --- |
| `openff` | `'Parsley'`, `'Sage'`, `'Rosemary'` (and `'GAFF'`, `'GAFF2'` with AmberTools, see below) | `openmm`, `openff-toolkit`, `openff-interchange`, `openff-forcefields`, `openff-nagl`, `openff-nagl-models` (PyTorch via `openff-nagl`) |
| `aimnet2` | `'AIMNet2'`, `'AIMNet2-B973c'`, ... | `aimnet`, `torch-sim-atomistic` (PyTorch) |
| `uma` | `'UMA'` and other fairchem UMA models | `fairchem-core` (PyTorch) |
| `unipka` | Uni-pKa microstate free energies for protomer ensembles (`rdworks.proton`) | `unipkainfer` (PyTorch) |
| `pkasso` | pKasso with MolGpKa for protomer ensembles (`rdworks.proton`, backend `'pkasso'`); MIT-licensed code and weights | `pkasso` (PyTorch, PyTorch Geometric) |

```sh
# one extra, several extras, or all five, from the source repository
$ pip install "rdworks[pkasso] @ git+https://github.com/sunghunbae/rdworks.git"
$ pip install "rdworks[openff,aimnet2] @ git+https://github.com/sunghunbae/rdworks.git"
$ pip install "rdworks[openff,aimnet2,uma,pkasso,unipka] @ git+https://github.com/sunghunbae/rdworks.git"

# from PyPI, once a release with the extras is published
$ pip install "rdworks[openff,aimnet2,uma,pkasso,unipka]"

# uv
$ uv add "rdworks[pkasso] @ git+https://github.com/sunghunbae/rdworks.git"

# add an extra later to an existing installation
$ pip install "rdworks[aimnet2] @ git+https://github.com/sunghunbae/rdworks.git"
```

Each extra pulls in PyTorch, about 4 GB with the default CUDA build on Linux (see
[CPU or GPU build of PyTorch](#cpu-or-gpu-build-of-pytorch)). Without an extra, rdworks still
imports and runs; asking for one of its calculators raises an `ImportError`. The `rdworks`
command (`rdworks microstates`) and `python -m rdworks.proton` need the `pkasso` extra for
their default pKa model (or `unipka` with `--backend unipka`); the PDF report of
`python -m rdworks.proton --report` needs no extra (matplotlib comes with `ase`).

Some calculators need more than a Python package:

* `'GAFF'`/`'GAFF2'`: the `openff` extra plus `openmmforcefields` and `ambertools`, which are
  conda-forge only: `conda install -c conda-forge openmmforcefields ambertools`.
* `'xTB'`: the `xtb` executable on `PATH`, e.g. `conda install -c conda-forge xtb`; there is no
  pip extra for it.
* `'g-xTB'`: the g-xtb build of `xtb` (a modified xtb 6.7.1, GPL-3.0) from the
  [g-xtb releases](https://github.com/grimme-lab/g-xtb/releases), as `$GXTB_EXEC` or as `xtb` on
  `PATH`. It also runs GFN2-xTB, so it can serve both calculators. See
  [Installing g-xTB](#installing-g-xtb).
* `'UMA'`: Hugging Face access to the gated UMA checkpoints (see below).
* pKasso (the default pKa model of `rdworks.proton`): pKasso and its MolGpKa weights are
  MIT-licensed and ship with the `pkasso` package; it needs rdkit >= 2026.03.02.
* Uni-pKa (`--backend unipka`): the checkpoint (about 570 MB) is downloaded from Hugging
  Face on first use. Its weights were trained on the IUPAC Dissociation Constants dataset
  (CC BY-NC 4.0), so commercial use needs additional permission from the rights holders.

All five extras can be installed into one environment: they resolve together on Python 3.12
and 3.13 (`fairchem-core` sets torch 2.13 and numpy < 2.5; `pkasso` sets rdkit >= 2026.03.02).
GAFF/GAFF2 is the exception on Windows, where `ambertools` is not available.

### Installation with pixi

[pixi](https://pixi.sh) manages conda-forge and PyPI packages in one per-project
environment with a lock file. That fits rdworks well: GAFF/GAFF2 (`openmmforcefields`,
`ambertools`) and xTB are conda-forge only, while the `aimnet2`, `uma`, `pkasso`, and
`unipka` extras are PyPI only. rdworks itself is published on PyPI, so add it with `--pypi`:

```sh
# install pixi (Linux, macOS); on Windows:
#   powershell -ExecutionPolicy ByPass -c "irm -useb https://pixi.sh/install.ps1 | iex"
$ curl -fsSL https://pixi.sh/install.sh | sh

# a new project with Python from conda-forge
$ pixi init myproject && cd myproject
$ pixi add "python>=3.12"

# optional: take the core dependencies from conda-forge instead of PyPI;
# pixi then uses these conda packages to satisfy rdworks' PyPI requirements
$ pixi add rdkit ase networkx numpy pandas pillow scipy tqdm

# rdworks from PyPI (or from the source repository)
$ pixi add --pypi rdworks
$ pixi add --pypi "rdworks @ git+https://github.com/sunghunbae/rdworks.git"

# use the environment
$ pixi run python my_workflow.py
$ pixi shell                       # activate it in the current shell
```

Optional calculators with pixi:

```sh
# OpenFF and GAFF/GAFF2: take everything from conda-forge (ambertools is not built for Windows)
$ pixi add openmm openff-toolkit openff-interchange openff-forcefields \
           openff-nagl openff-nagl-models openmmforcefields ambertools

# xTB executable (conda-forge)
$ pixi add xtb

# AIMNet2, UMA, pKasso, Uni-pKa: PyPI-only extras (from the source repository until a
# PyPI release defines the extras)
$ pixi add --pypi "rdworks[aimnet2,uma,pkasso,unipka] @ git+https://github.com/sunghunbae/rdworks.git"
$ pixi run rdworks microstates mols.smi   # the CLI needs the pkasso extra (default model)
```

UMA still needs Hugging Face access (see [Optional calculators](#optional-calculators)). You
can set `HF_TOKEN`, and other variables, per project in `pixi.toml`:

```toml
[activation.env]
HF_TOKEN = "<your Hugging Face token>"   # or export it in your shell instead
# Needed when the project lives on a filesystem that rejects __pycache__ writes,
# e.g. the Databricks /Workspace filesystem: keep the bytecode cache in the environment.
# (Avoid PYTHONDONTWRITEBYTECODE: PyPI wheels such as torch ship without .pyc, so every
# start would recompile them, several seconds for the pKa models.)
PYTHONPYCACHEPREFIX = "$CONDA_PREFIX/.pycache"
```

PyTorch with pixi:

* If PyTorch comes only from the PyPI extras, pixi installs the PyPI wheel (the CUDA build on
  Linux). To get the CPU wheel, point `torch` at the PyTorch index in `pixi.toml`:

  ```toml
  [pypi-dependencies]
  torch = { version = "==2.13.0", index = "https://download.pytorch.org/whl/cpu" }
  ```

* If a conda-forge package brings PyTorch (for example `openff-nagl` above), pixi uses that
  conda `pytorch` for the PyPI extras too. Choose the build with `pixi add pytorch-cpu` or
  `pixi add pytorch-gpu` (declare CUDA with `[system-requirements] cuda = "12"`), and pin
  `pytorch = "2.13.*"` when you also use the `uma` extra (`fairchem-core` needs torch 2.13,
  numpy < 2.5, and setuptools < 81), as the repository's `all` (and `default`) environment does.

Notes:

* Commit `pixi.toml` and `pixi.lock`; `pixi install` then recreates the same environment on
  another machine.
* The optional calculators support fewer platforms than the core package; see the platform
  table in [Development with pixi](#development-with-pixi).
* To work on rdworks itself, use the workspace defined in the repository
  ([Development with pixi](#development-with-pixi)) instead of adding rdworks to your own
  project. There, `pixi install` and `pixi shell` use the `default` environment, which is
  the same as `all` (every optional calculator; Linux x86-64 and macOS 14+ on Apple silicon).

### Optional calculators

`Conf.singlepoint()`, `Conf.optimize()`, `torsion_scan()`, and `torsion_drive()` accept
the calculators below once their dependencies are installed:

| `calculator` | What it is | Install |
| --- | --- | --- |
| `'MMFF94'`, `'MMFF94s'`, `'UFF'` | RDKit force fields | included |
| ASE calculator object | any ASE calculator | the calculator's own package |
| `'xTB'` | GFN2-xTB (supports `water='gbsa'` or `'alpb'`) | `xtb` executable on `PATH`, e.g. `conda install -c conda-forge xtb` |
| `'g-xTB'` (= `'gxTB'`) | g-xTB, `rdworks.xtb.gxtb.GxTB` (supports `water='gbe'` or `'cosmo'`, electrostatic only; `'gbsa'`/`'alpb'` use `'gbe'`, `'cpcmx'` uses `'cosmo'`) | g-xtb build of `xtb` as `$GXTB_EXEC` or on `PATH` |
| `'Parsley'`, `'Sage'`, `'Rosemary'` | OpenFF force fields with OpenMM | `pip install "rdworks[openff]"` |
| `'GAFF'`, `'GAFF2'` | Amber GAFF/GAFF2 with OpenMM | `rdworks[openff]` plus `conda install -c conda-forge openmmforcefields ambertools` |
| `'AIMNet2'`, `'AIMNet2-B973c'`, ... | AIMNet2 neural network potential; optimizations with TorchSim | `pip install "rdworks[aimnet2]"` |
| `'UMA'` (= `uma-s-1p2p1-ft-d4rev`), or another UMA model name | fairchem UMA machine-learned potential, `omol` task for molecules; optimizations with ASE | `pip install "rdworks[uma]"` and Hugging Face access to the UMA checkpoints (see below) |

UMA checkpoints are gated. Request access at https://huggingface.co/facebook/UMA, then
authenticate before the first calculation, for example:

```sh
$ export HF_TOKEN=<your Hugging Face token>
# or
$ huggingface-cli login
```

Notes:

* GAFF/GAFF2 and OpenFF calculations run in the gas phase and use OpenFF NAGL AM1-BCC
  partial charges by default. With AmberTools installed, the functions in
  `rdworks.openff` also accept `charge_method='am1bcc'`.
* AIMNet2 and UMA model files are downloaded on first use, and both use a CUDA GPU when
  available.
* UMA uses the molecule's charge (`conf.charge`) and spin multiplicity (`conf.spin`) with the
  `omol` task. `rdworks.uma` functions also accept `task=` and `optimizer=`
  (`'FIRE'`, `'LBFGS'`, `'BFGS'`).
* `torsion_drive()` runs TorsionDrive (https://doi.org/10.1063/5.0009232): constrained
  optimizations on a periodic grid with wavefront propagation. It supports every
  calculator above except `'xTB'` and `'g-xTB'`.

### Installing g-xTB

g-xTB is not on conda-forge or PyPI. It runs with the `xtb` program built by the g-xtb
project (a modified xtb 6.7.1, statically linked, no parameter files needed), which is
published as release archives for Linux (x86-64), macOS (Apple silicon and Intel), and
Windows at https://github.com/grimme-lab/g-xtb/releases. For the v2.0.1 release on Linux:

```sh
$ V=v2.0.1
$ F=xtb-6.7.1-gxtb-140526-linux-x86_64.tar.xz   # macOS: ...-macos-arm64.tar.gz or
                                                #   ...-macos-x86_64.tar.gz; Windows: ...-windows-x86_64.zip
$ curl -fsSLO https://github.com/grimme-lab/g-xtb/releases/download/$V/$F
$ curl -fsSLO https://github.com/grimme-lab/g-xtb/releases/download/$V/$F.sha256
$ sha256sum -c $F.sha256                        # macOS: shasum -a 256 -c $F.sha256
$ tar -xf $F                                    # creates xtb-6.7.1/bin/{xtb,cpx}
```

Then tell rdworks where it is. Either set `GXTB_EXEC`, which keeps a separate GFN2-xTB
`xtb` (e.g. from conda-forge) on `PATH` for `'xTB'`:

```sh
$ export GXTB_EXEC=$PWD/xtb-6.7.1/bin/xtb
```

or put the g-xtb `bin` directory first on `PATH`; its `xtb` (with `cpx`) runs both
`'g-xTB'` and `'xTB'` (GFN2-xTB, including CPCM-X):

```sh
$ export PATH=$PWD/xtb-6.7.1/bin:$PATH
```

In a pixi project, set it once in the manifest instead (`[activation.env]` in `pixi.toml`,
or `[tool.pixi.activation.env]` in `pyproject.toml`):

```toml
[activation.env]
GXTB_EXEC = "/path/to/xtb-6.7.1/bin/xtb"
```

Check the installation:

```sh
$ $GXTB_EXEC --version                          # * xtb version 6.7.1 ...
$ python -c "from rdworks.xtb.gxtb import GxTB; print(GxTB().is_ready())"   # True
```

```py
from rdworks.xtb.gxtb import GxTB

results = GxTB(conf.rdmol).singlepoint(water="gbe")   # PE, Gsolv (kcal/mol), charges, wbo
conf.optimize("g-xTB")                                # or through Conf/Mol
```

The g-xtb binaries are GPL-3.0 licensed (see `src/rdworks/xtb/LICENSES.md`); rdworks runs
them as a separate program and does not redistribute them.

### CPU or GPU build of PyTorch

The `openff`, `aimnet2`, `uma`, `pkasso`, and `unipka` extras install PyTorch (`openff` through the NAGL
charge model). On Linux, the default PyTorch wheel from PyPI is the CUDA (GPU) build, which with its
NVIDIA libraries takes about 4 GB; on macOS and Windows the default is already the CPU build.
The CPU and GPU builds share the package name `torch` and differ only by the package index they
come from, so choose the build with the installer before or while installing rdworks:

```sh
# pip: install the CPU build of torch first, then rdworks keeps it
$ pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
$ pip install "rdworks[openff,aimnet2,uma,pkasso,unipka]"

# uv: select the build with --torch-backend (cpu, auto, cu126, cu128, cu130, ...)
$ uv pip install "rdworks[openff,aimnet2,uma,pkasso,unipka]" --torch-backend=cpu
```

To switch an existing environment, replace torch with the same version from the other index:

```sh
# GPU -> CPU
$ pip uninstall -y torch
$ pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu

# CPU -> GPU (pick the index that matches your CUDA driver, e.g. cu126 or cu130);
# this also installs the NVIDIA libraries the GPU build needs
$ pip uninstall -y torch
$ pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
```

Notes:

* `fairchem-core` (the `uma` extra) requires `torch~=2.13.0`; keep torch at 2.13.x when
  switching builds. Without `uma`, `aimnet` needs torch >= 2.10, `openff-nagl` torch >= 2.6,
  and `pkasso` and `unipkainfer` torch >= 2.2.
* After switching from GPU to CPU, pip leaves the `nvidia-*` and `triton` packages installed
  (about 2.7 GB); uninstall them or start from a fresh environment.
* rdworks code is the same for both builds: AIMNet2 and UMA use a CUDA GPU when one is
  available and the CPU otherwise. The functions in `rdworks.aimnet2` and
  `rdworks.uma` also take `device='cpu'` or `'cuda'` to choose explicitly.

### Running the tests

The tests are in the source repository, not in the installed package. pytest and the other
development tools (`import-linter`, `ruff`, `black`, `mkdocs`, ...) are in the `dev`
dependency group of `pyproject.toml`, which pip and uv install separately from the extras:

```sh
$ git clone https://github.com/sunghunbae/rdworks.git
$ cd rdworks

# pip: editable install, then the dev tools (--group needs a recent pip; upgrade pip if it is unknown)
$ pip install -e .
$ pip install --group dev          # or only: pip install pytest import-linter
$ pytest

# to also run the optional-calculator tests, install the extras too
$ pip install -e ".[openff,aimnet2,uma,pkasso,unipka]"
$ pytest

# uv (installs the dev group by default)
$ uv run pytest                     # core only
$ uv run --all-extras pytest        # with every extra
$ uv run --extra aimnet2 pytest     # with one extra
```

Tests whose dependencies are missing are skipped, not failed:

| Tests | Skipped unless |
| --- | --- |
| `tests/test_openforcefield.py` | the `openff` extra is installed |
| GAFF/GAFF2 cases in `tests/test_openforcefield.py` | `openmmforcefields` is installed and `antechamber` (AmberTools) is on `PATH` |
| `tests/test_aimnet2.py` | the `aimnet2` extra is installed |
| real-model tests in `tests/test_uma.py` | the `uma` extra is installed and the UMA checkpoints are accessible (`HF_TOKEN`); the other UMA tests run without it |
| real-model tests in `tests/test_proton.py` | the `unipka` extra is installed and the Uni-pKa checkpoint is already cached (in `UNIPKA_MODEL_DIR` or the `unipkainfer` default directory); the other protomer tests run without it |
| pKasso model tests in `tests/test_proton.py` | the `pkasso` extra is installed |
| import-layering check in `tests/test_import_structure.py` | `import-linter` is installed |
| `tests/test_xtb.py` | the `xtb` executable is on `PATH`; tests that use CPCM-X solvation or geometry optimization also need those to work with your `xtb` build |
| g-xTB calculation tests in `tests/test_gxtb.py` | the g-xtb build of `xtb` is `$GXTB_EXEC` or on `PATH` (`xtb --gxtb` works) |

The torsion fragment tests in `tests/test_torsion.py` run either way: without `xtb`,
`create_torsion_fragment()` skips its xTB bond-order filter and the tests check that it reports
`wbo_filtered=False`.

### Development with pixi

`pyproject.toml` also defines a [pixi](https://pixi.sh) workspace (conda-forge) with one
environment per extra and an `all` environment with every extra; the `openff` and `all`
environments also bring the conda-only GAFF dependencies (`openmmforcefields`, `ambertools`).
The `default` environment (`pixi install`, `pixi shell`, `pixi run` without `-e`) is the
same as `all`; use `-e test` or `-e dev` for the core package only:

```sh
$ git clone https://github.com/sunghunbae/rdworks.git && cd rdworks
$ pixi install                     # default environment (= all)
$ pixi shell                       # activate it (every optional calculator)
$ pixi shell -e dev                # activate the dev environment (pytest, ruff, black, mkdocs, ...)
$ pixi run -e test test            # run the test suite (core)
$ pixi run -e test lint-imports    # check the import layering contract
$ pixi run -e openff test          # with OpenFF and GAFF/GAFF2 (openmmforcefields, ambertools)
$ pixi run -e aimnet2 test         # with AIMNet2 and TorchSim
$ pixi run -e uma test             # with fairchem UMA (needs HF_TOKEN for the model tests)
$ pixi run -e pkasso test          # with pKasso (MolGpKa), the default pKa model
$ pixi run -e unipka test          # with Uni-pKa (unipkainfer)
$ pixi run -e all test             # with every optional calculator
$ pixi run -e dev lint             # ruff check src tests
$ pixi run -e dev format           # black src tests
$ pixi run -e dev docs             # build the documentation (mkdocs build -> site/)
$ pixi run -e dev docs-serve       # preview the documentation locally
$ pixi build                       # build a conda package (.conda)
```

In these environments rdworks is the conda package built from the checkout
(`rdworks = { path = "." }`), so rerun `pixi install` (or any `pixi run`) after changing
`pyproject.toml`. The `aimnet2`, `uma`, `pkasso`, `unipka`, and `dev` features are generated from the
matching `[project.optional-dependencies]` and `[dependency-groups]` and installed from PyPI.

The `dev` and `test` environments are locked for Linux (x86-64, aarch64), macOS
(Intel, Apple silicon), and Windows. The optional-calculator environments are limited by the
platforms their dependencies are built for:

| Environment | Platforms | Not available because |
| --- | --- | --- |
| `openff` | Linux x86-64 and aarch64, macOS | `ambertools` is not built for Windows |
| `aimnet2` | Linux x86-64, macOS on Apple silicon, Windows | no PyTorch >= 2.10 for Intel macOS; `warp-lang` needs glibc >= 2.34 on Linux aarch64 |
| `uma` | Linux x86-64, macOS 14+ on Apple silicon, Windows | same as `aimnet2`; PyTorch 2.13 needs macOS 14 |
| `pkasso` | Linux x86-64 and aarch64, macOS on Apple silicon, Windows | same as `unipka`; Python is kept below 3.14 and rdkit at >= 2026.03.2 for `pkasso` |
| `unipka` | Linux x86-64 and aarch64, macOS on Apple silicon, Windows | the last Intel-macOS PyTorch (2.2.2) is built for numpy 1.x |
| `all` | Linux x86-64, macOS 14+ on Apple silicon | the platforms all of the above support |
| `default` | Linux x86-64, macOS 14+ on Apple silicon | same as `all` |

## Usage

### Process Compound Library

```py
from rdworks import MolLibr

# initialize the library
libr = MolLibr(drug_smiles[:5], drug_names[:5])
libr = MolLibr([Chem.MolFromSmiles(_) for _ in drug_smiles[5:10]], drug_names[5:10])
libr = MolLibr([Mol(smi, name) for smi, name in zip(drug_smiles[10:15], drug_names[10:15])])

# libr will be changed by +=, -=, &= operators
libr += other_libr

# remove redundant compounds
libr_unique = libr.unique()

# select compounds satisfying ZINC druglike rules
drug_like_libr = libr.drop("~ZINC_druglike") 

# select compounds CNS compliant
cns_compliant_libr = libr.drop("~CNS") 
cns_compliant_libr = libr.drop("CNS", invert=True)

# select compounds compliant to a custom rule defined in a xml file
custom_rule_compliant_libr = libr.drop(custom_rul_xml_path, invert=True)

# select neural network potential applicable compounds
ani_2x_applicable_libr = libr.nnp_ready("ANI-2x", progress=False)

# select compounds similar to query with a threshold
sim = libr.similar(query_Mol, threshold=0.2)
```

### Complete Stereoisomers

```py
from rdworks import Mol, MolLibr
from rdworks.complete import complete_stereoisomers

mol = Mol(cmpd.smiles)
stereoisomers = complete_stereoisomers(mol)
```

### Complete Tautomers

```py
from rdworks.complete import complete_tautomers

m = Mol("Oc1c(cccc3)c3nc2ccncc12", "tautomer")
libr = complete_tautomers(m)
assert libr.count() == 3
expected_names = ["tautomer.1", "tautomer.2", "tautomer.3"]
names = [_.name for _ in libr]
assert names == expected_names
expected_canonical_smiles = [
    "O=c1c2c[nH]ccc-2nc2ccccc12",
    "O=c1c2ccccc2[nH]c2ccncc12",
    "Oc1c2ccccc2nc2ccncc12",
]
canonical_smiles = [_.smiles for _ in libr]
difference = set(expected_canonical_smiles) - set(canonical_smiles)
assert len(difference) == 0
```

### Protomer Ensembles at a Target pH

`rdworks.proton` enumerates protonation microstates, scores them with a pKa model, and
keeps the populated states at a target pH for docking or virtual screening. Two models
are available; pKasso is the default:

| Backend | Model | Install | License of the model weights |
| --- | --- | --- | --- |
| `PkassoBackend` (`'pkasso'`, default) | pKasso with MolGpKa micro-pKa (pKasso enumerates the states, including tautomers) | `rdworks[pkasso]` | MIT |
| `UniPkaBackend` (`'unipka'`) | Uni-pKa templates and free energies | `rdworks[unipka]` | CC BY-NC 4.0: commercial use needs permission |

See `src/rdworks/proton/LICENSES.md` for the licenses of both models. The package is split
into `rdworks.proton.model` (`Microstate`, `populations()`), `rdworks.proton.backends`
(`UniPkaBackend`, `PkassoBackend`, `MockBackend`, `get_backend()`), `rdworks.proton.pipeline`
(standardization, state selection, `prepare_states()`, conformers), and `rdworks.proton.cli`
(the `rdworks` command); the public names are importable from `rdworks.proton`.

```py
from rdworks.proton import PkassoBackend, UniPkaBackend, prepare_states, write_conformers

# MIT-licensed; populations are evaluated at this pH (use the same pH below)
backend = PkassoBackend(pH=7.4)
# or Uni-pKa (CC BY-NC weights); gpu=None: CUDA when available
# backend = UniPkaBackend()
rows, failed = prepare_states([("piperazine", "C1CNCCN1")], backend, pH=7.4)
# rows: one dict per kept state (smiles, charge, pop_raw, pop_renorm, flags, ...)
write_conformers(rows, "protomers_confs.sdf", n_confs=20)
```

The `rdworks` command reports the most likely microstate(s) of each SMILES in a .smi file
('SMILES [name]' per line) as a comma-separated table (stdout, or `-o out.csv`);
`--report out.pdf` also writes the PDF report described below:

```sh
$ rdworks microstates mols.smi                  # pKasso, pH 7.4, up to 4 states, population >= 0.3, charge -1..+1
$ rdworks microstates mols.smi --pH 3 --max-states 2 --min-pop 0.1 --min-charge 0 --max-charge 2
$ rdworks microstates mols.smi --threads 4      # pKasso CPU threads (default: all cores)
$ rdworks microstates mols.smi --backend unipka # Uni-pKa (CC BY-NC weights) instead of pKasso
$ rdworks microstates mols.smi -o out.csv --report out.pdf  # + PDF report
$ rdworks microstates --help
```

The most populated state is always reported (flagged `dominant_state_overcharged` if its
charge is outside the window, `low_coverage` if the reported states cover less than 90% of
the population). pKasso enumerates its own states (up to 20 per molecule within 30 kT);
with Uni-pKa, microstates are enumerated over at least net charges -2..+2. Either way the
populations account for states outside the charge window.

The full pipeline, with 3D conformers, writes `<prefix>_states.csv`, `<prefix>_failed.csv`,
and `<prefix>_confs.sdf`; `--report out.pdf` adds a PDF report with, per molecule, every
microstate (2D drawing, SMILES, populations at pH 1.2, 6.5, and 7.4, population vs pH), the
ionizable atom sites (charge of each site vs pH, site charges at pH 1.2, 6.5, and 7.4, and
the site pKa values where a site charge crosses a half-integer; symmetry-equivalent atoms
such as the two carboxylate oxygens form one site), and the macrostate (average charge vs
pH, population of each net charge):

```sh
$ python -m rdworks.proton -i mols.smi -o out --pH 7.4                   # pKasso
$ python -m rdworks.proton -i mols.smi -o out --pH 7.4 --backend unipka  # Uni-pKa
$ python -m rdworks.proton -i mols.smi -o out --report out.pdf           # + PDF report
```

### Generate Conformer

```py
from rdworks import Mol


mol = Mol(smiles, name)
mol = mol.make_confs(n=n, method='ETKDG')  # ranked by MMFF94 single-point energies
mol = mol.optimize_confs()                 # MMFF94 by default
# remove similar conformers (RMSD <0.3) [and stereo-flipped conformers by default]
mol = mol.drop_confs(similar=True, similar_rmsd=0.3)
# optionally re-optimize with another calculator, e.g. 'Sage', 'AIMNet2', or 'UMA'
mol = mol.optimize_confs(calculator='AIMNet2')
mol = mol.sort_confs().rename()
# cluster aligned conformers: 'QT' (default), 'Butina', or 'DQT' (torsion angles)
mol = mol.align_confs().cluster_confs(method='QT', threshold=1.0, sort='energy')
```

### Serialize/deserialize Molecule or Conformer

`Mol` and `Conf` objects have `serialize()` and `deserialize()` functions to
exchange and reproduce the exact objects.

```py
from rdworks import Conf


mol_serialized = mol.serialize()
lowest_energy_conf_serialized = mol.confs[0].serialize() 
# lowest energy conformer
# serialized conformer is regular string can be easily exchanged
conf = Conf().deserialize(lowest_energy_conf_serialized)
```

### Calculate Energies and Optimize Geometries

`calculator` can be any of the calculators listed under
[Optional calculators](#optional-calculators).

```py
from rdworks import Mol


mol = Mol("CC(=O)Nc1ccc(O)cc1", "acetaminophen").make_confs(n=10)
mol = mol.optimize_confs(calculator="MMFF94")   # or 'Sage', 'GAFF2', 'AIMNet2', 'UMA', ...
mol = mol.sort_confs()

conf = mol.confs[0]
conf.singlepoint("AIMNet2")                       # sets conf.props['E_tot(kcal/mol)']
conf.optimize("Sage", fmax=0.05)                 # sets 'E_tot_init(kcal/mol)', 'E_tot(kcal/mol)', 'Converged'
```

### Profile Torsion Angle Energies

Two scan methods store the same profile format, a list of dicts with `indices`, `angle`,
`E_rel(kcal/mol)`, and `torsion_angle_idx` (plus `frag` and `frag_indices` when the
torsion is scanned on a fragment, `simplify=True`):

* `torsion_scan()` sets each torsion angle and relaxes the whole structure. It is fast, but
  the torsion angle drifts during relaxation.
* `torsion_drive()` runs TorsionDrive (https://doi.org/10.1063/5.0009232): constrained
  optimizations on a periodic grid with wavefront propagation, so each grid point keeps
  the lowest energy reachable from its neighbors and the scan has no hysteresis.

```py
from rdworks.torsion import torsion_drive, get_torsion_plot_data


# torsion_scan on the first (lowest-energy) conformer; results in mol.props['torsion']
mol = mol.torsion_scan(calculator="MMFF94", interval=20.0)
plot_data = mol.to_plot_data_torsion_angle_vs_energy()   # {'idx', 'angle', 'E_rel(kcal/mol)'}

# TorsionDrive on a conformer; results in conf.props['torsion']
conf = mol.confs[0]
conf.get_torsion_angle_atoms()                   # [(5, 4, 3, 1)]: atom indices of each rotatable torsion
conf = torsion_drive(conf, calculator="Sage", torsion_angle_idx=0, interval=15.0)
plot_data = get_torsion_plot_data(conf.props["torsion"])
results = conf.serialize()
```

The notebook `notebook/torsion_forcefield_comparison` compares Sage, GAFF2, and MMFF94
torsion profiles with AIMNet2.

### Generate Microstates

Microstates are molecular states that have defined protonation states. 
A molecule exists as an ensemble of microstates at a given pH condition.

```py
import logging
import math
import numpy as np
from rdworks import State, StateNetwork


logger = logging.getLogger(__name__)
original_state = State(smiles=smiles)
num_ionizable_sites = len(original_state.sites)
logger.info(f"found {num_ionizable_sites} ionizable sites.")
state_net = StateNetwork()

if num_ionizable_sites > 6:
    state_net.build(smiles=smiles,
                    max_formal_charge=3,
                    protomer_rule='simple',
                    tautomer_rule=None)
else:
    state_net.build(smiles=smiles,
                    max_formal_charge=3,
                    protomer_rule='default',
                    tautomer_rule=None)

state_ens = state_net.get_state_ensemble()
logger.info(f'generated {state_ens.size()} microstates.')
```

### Calculate Microstate Population with External dG Predictor

```py
from unipka.deltaG import UniMolFreeEnergy


dG_dict = dG_predictor.predict([st.smiles for st in state_ens])

# set state energies via Uni-pKa model
# Uni-pka model specific variable for pH dependent deltaG
# Training might be conducted with a dataset in which raw pKa values
# were subtracted by the mean value (TRANSLATE_PH), 6.504894871171601.
dG = [dG_dict[st.smiles] for st in state_ens]
state_ens.set_energies(dG, ref_ph=6.504894871171601)

ph_values = np.linspace(-2, 16, 180)
p = state_ens.get_population(ph_values, C=math.log(10), beta=1.0)
state_ens = state_ens.trim(p, threshold=0.05)

# representative state(s) at pH 7.4, a subset of state_ens
ph_74 = np.array([7.4])
p_74 = state_ens.get_population(ph_74)
# p_74.shape == (self.size(), pH.shape[0] or number of pH)
ph74_pop = {state_idx: p.item() for state_idx, p in enumerate(p_74)}
dictdata = {
    'ensemble' : state_ens.serialize(), # str
    'ph74_pop' : ph74_pop, # dict
    }
```
