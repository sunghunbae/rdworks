# Third-party licenses: `rdworks.openff`

This subpackage contains no code copied from the projects below. It imports them at run
time when the optional `openff` extra is installed. rdworks does not redistribute their
code, force field files, or charge models: the package manager installs them. Your use of
these packages is governed by their own licenses, reproduced or referenced below.

This file covers the Open Force Field Initiative components only. The other components
that `rdworks.openff` uses have their own notices:

* OpenMM and openmmforcefields: `../openmm/LICENSES.md`
* AmberTools (GAFF/GAFF2 parameters, `antechamber`, `parmchk2`, `sqm`):
  `../ambertools/LICENSES.md`

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| OpenFF Toolkit (`openff-toolkit`) | molecules, SMIRNOFF force fields | MIT | https://github.com/openforcefield/openff-toolkit |
| OpenFF Interchange (`openff-interchange`) | force field parameterization to OpenMM | MIT | https://github.com/openforcefield/openff-interchange |
| OpenFF NAGL (`openff-nagl`) | AM1-BCC partial charges from a graph neural network | MIT | https://github.com/openforcefield/openff-nagl |
| OpenFF NAGL models (`openff-nagl-models`) | NAGL model file (`openff-gnn-am1bcc-*.pt`) | CC-BY-4.0 | https://github.com/openforcefield/openff-nagl-models |
| OpenFF force fields (`openff-forcefields`) | Parsley, Sage, Rosemary `.offxml` files | CC-BY-4.0 | https://github.com/openforcefield/openff-forcefields |

Attribution (CC-BY-4.0): the Parsley, Sage, and Rosemary force fields and the NAGL
AM1-BCC model are works of the Open Force Field Initiative ("Copyright (c) 2016, Open
Forcefield Group" and "Copyright (c) 2023, Open Forcefield Group", licensed under the
Creative Commons Attribution 4.0 International License,
https://creativecommons.org/licenses/by/4.0/). rdworks uses them unmodified, by name.
Cite the force field releases you use (for example, the Zenodo DOI of the Sage release).

CC BY 4.0 permits commercial use; its conditions (attribution, noting modifications, no
additional restrictions) apply when you share the files. The `LICENSE` files of
`openff-forcefields` and `openff-nagl-models` contain the standard CC BY 4.0 legal code,
and their PyPI and conda-forge metadata say CC-BY-4.0. The license badge in the
openff-nagl-models README is labelled "CC-BY-NC-SA-4.0" but links to the CC BY 4.0 deed;
the `LICENSE` file is the authoritative statement.

## OpenFF Toolkit

```text
MIT License

Copyright (c) 2016-2019 Open Force Field Initiative
```

## OpenFF Interchange

```text
MIT License

Copyright (c) 2020 Open Force Field Initiative
```

## OpenFF NAGL

```text
MIT License

Copyright (c) 2022 Lily Wang
```

The OpenFF Toolkit, OpenFF Interchange, and OpenFF NAGL copyright notices above are each followed by this MIT permission notice:

```text
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
