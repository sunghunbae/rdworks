# Third-party licenses

rdworks is released under the MIT License (`LICENSE` in the repository root). This folder
holds the licenses of third-party material that rdworks **redistributes**: data files
copied or adapted from other projects and shipped inside the `rdworks` package.

Optional calculators that rdworks only imports or runs (AIMNet2, OpenFF, OpenMM,
AmberTools, UMA, Uni-pKa, pKasso, xtb) are not redistributed. Their licenses are
summarized in one `LICENSES.md` per origin (`openmm/` and `ambertools/` hold only that file):

* `src/rdworks/aimnet2/LICENSES.md`: AIMNet2 (`aimnet`), TorchSim
* `src/rdworks/ambertools/LICENSES.md`: AmberTools (`antechamber`, `parmchk2`, `sqm`),
  GAFF/GAFF2 parameters
* `src/rdworks/openff/LICENSES.md`: OpenFF Toolkit, Interchange, NAGL, NAGL models (CC BY 4.0),
  OpenFF force fields (CC BY 4.0)
* `src/rdworks/openmm/LICENSES.md`: OpenMM, openmmforcefields
* `src/rdworks/uma/LICENSES.md`: fairchem-core, UMA checkpoints (FAIR Chemistry License)
* `src/rdworks/proton/LICENSES.md`: unipkainfer, Uni-pKa, Uni-pKa model weights (CC BY-NC 4.0); pKasso and MolGpKa (MIT)
* `src/rdworks/xtb/LICENSES.md`: xtb (LGPL-3.0-or-later)

## Redistributed material

| Files in `src/rdworks/` | Origin | License | License file |
| --- | --- | --- | --- |
| `data/ionized/smarts_pattern.csv`, `data/ionized/simple_smarts_pattern.csv` (used by `microstate.py`) | Protonation templates adapted from Uni-pKa, https://github.com/dptech-corp/Uni-pKa | Apache-2.0 | `Uni-pKa-Apache-2.0.txt` |
| `data/ChEMBL_Walters/alert_collection.csv` and the `*.xml` files generated from it | Structural alerts from rd_filters, https://github.com/PatWalters/rd_filters | MIT, Copyright (c) 2018 Patrick Walters | `rd_filters-MIT.txt` |
| `data/tautomer/smirks_transform_all.txt` (used by `tautomers.py`) | 86 tautomer SMIRKS rules from MolTaut, https://github.com/xundrug/moltaut | GPL-2.0 | `MolTaut-GPL-2.0.txt` |

Apache-2.0 notice for the Uni-pKa templates: the two CSV files are adapted from the Uni-pKa
enumerator templates (modified by the rdworks authors), copyright the Uni-pKa authors,
and are licensed under the Apache License, Version 2.0. The Uni-pKa repository has no
NOTICE file.

## Open issues

* **MolTaut (GPL-2.0).** The MolTaut repository is licensed under GPL-2.0, which is not
  compatible with distributing a derived work under the MIT License only. If
  `smirks_transform_all.txt` is copied from MolTaut (rather than taken from the original
  publication, Dhaked et al., J. Chem. Inf. Model. 2020,
  https://doi.org/10.1021/acs.jcim.9b01080), then either distribute that file under
  GPL-2.0 and keep it separable from the MIT code, get permission from the MolTaut authors,
  or replace it with rules taken directly from the publication.
* **Journal articles.** `data/Baell2010_PAINS/`, `data/Brenk2008_Dundee/`, and
  `data/Hann1999_Glaxo/` contain PDF files that appear to be copies of the cited journal
  articles and their supporting information. They are usually copyrighted by the
  publishers, and none of the licenses above covers them. Consider removing the PDFs and
  citing the articles instead. The SMARTS filters derived from these papers can stay, with
  their citations.
* **Packaging.** These files are in the source repository. For wheels and sdists to
  carry them too, list them in `pyproject.toml` (for example in `license-files`).

## Attribution only (no material redistributed)

* `torsion/wavefront.py` implements the TorsionDrive algorithm and cites Qiu et al.,
  J. Chem. Phys. 152, 244116 (2020). The reference implementation, torsiondrive
  (https://github.com/lpwgroup/torsiondrive), is MIT-licensed, Copyright (c) 2016-2025
  Regents of the University of California.
* `tautomers.py` also uses RDKit's built-in `TautomerEnumerator`; RDKit is a regular
  dependency installed under its own license.
