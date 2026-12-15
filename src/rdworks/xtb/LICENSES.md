# Third-party licenses: `rdworks.xtb`

`rdworks.xtb` runs the `xtb` program as a separate executable (`subprocess`) and parses its
output files. It contains no xtb source code, does not link against the xtb library, and
rdworks does not redistribute the `xtb` executable: install it yourself, for example
`conda install -c conda-forge xtb` or `pixi add xtb`. The files under `example/` are
sample inputs and outputs of xtb runs.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| xtb (GFN2-xTB) | single points, optimizations, solvation (GBSA/ALPB, CPCM-X) | LGPL-3.0-or-later | https://github.com/grimme-lab/xtb |
| g-xtb build of xtb (g-xTB, `rdworks.xtb.gxtb`) | g-xTB single points, optimizations, solvation (GBE, ddCOSMO) | GPL-3.0 (g-xtb repository) | https://github.com/grimme-lab/g-xtb |

The g-xtb release binaries are distributed under the GPL-3.0 of the g-xtb repository. As
with xtb, rdworks only runs them as a separate program and does not redistribute them; if
you redistribute a g-xtb binary, follow the GPL-3.0 (license text and corresponding source).

From the xtb README:

```text
`xtb` is free software: you can redistribute it and/or modify it under
the terms of the GNU Lesser General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

`xtb` is distributed in the hope that it will be useful,
but without any warranty; without even the implied warranty of
merchantability or fitness for a particular purpose.  See the
GNU Lesser General Public License for more details.
```

The license texts are in the xtb repository (`COPYING`, `COPYING.LESSER`) and at
https://www.gnu.org/licenses/lgpl-3.0.html. If you redistribute an `xtb` binary together
with rdworks, for example in a container image, include those license files and offer the
corresponding xtb source as the LGPL requires.

If you use xtb in published work, cite the references listed in the xtb repository.
