# Third-party licenses: AmberTools

This folder holds license notices only; it contains no code. AmberTools programs are run by
`rdworks.openff` in two cases:

* `'GAFF'` and `'GAFF2'`: openmmforcefields' `GAFFTemplateGenerator` (see
  `../openmm/LICENSES.md`) runs `antechamber` (GAFF atom types) and `parmchk2` (GAFF/GAFF2
  parameters).
* `charge_method='am1bcc'` (any force field): the OpenFF Toolkit computes AM1-BCC charges
  with `antechamber` and `sqm` (semi-empirical AM1). The default `charge_method='nagl'`
  uses the OpenFF NAGL model instead and needs no AmberTools (see `../openff/LICENSES.md`).

AmberTools must be installed separately from conda-forge
(`conda install -c conda-forge ambertools`); there is no pip extra for it. rdworks does not
redistribute AmberTools code or GAFF parameter files.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| AmberTools (`ambertools`) | `antechamber`, `parmchk2`, `sqm` | mostly GPL; some components LGPL (e.g. `sander`), public domain, or other open-source licenses. conda-forge metadata (AmberTools 26): GPL-3.0-or-later AND LGPL-3.0-or-later AND BSD-3-Clause AND MIT | https://ambermd.org/AmberTools.php |
| GAFF / GAFF2 parameters | small-molecule force field parameters (through `parmchk2`) | distributed with AmberTools under its licenses | https://ambermd.org/antechamber/gaff.html |

AmberTools describes itself as "free of charge, and its components are mostly released
under the GNU General Public License (GPL). A few components are included that are in the
public domain or which have other, open-source, licenses. The sander program has the LGPL
license." (https://ambermd.org/AmberTools.php). The license files of the conda-forge
package are `AmberTools/LICENSE` and the packmol license in `packmol_memgen`.

AmberTools programs run as separate executables (started by openmmforcefields or the
OpenFF Toolkit); rdworks does not link to them. The GPL governs copying, modifying, and
distributing the programs, not running them, so it permits use of any kind, including
commercial use. If you redistribute AmberTools itself (for example in a container image),
follow the licenses of its components.

## Citation

D.A. Case, et al., AmberTools. J. Chem. Inf. Model. 63, 6183-6191 (2023).

J. Wang, R.M. Wolf, J.W. Caldwell, P.A. Kollman, D.A. Case, Development and testing of a
general Amber force field. J. Comput. Chem. 25, 1157-1174 (2004).
