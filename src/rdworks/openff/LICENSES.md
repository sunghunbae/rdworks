# Third-party licenses: `rdworks.openff`

This subpackage contains no code copied from the projects below. It imports them at run
time when the optional `openff` extra (and, for GAFF/GAFF2, `openmmforcefields` and
`ambertools` from conda-forge) is installed. rdworks does not redistribute their code,
force field files, or charge models: the package manager installs them. Your use of these
packages is governed by their own licenses, reproduced or referenced below.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| OpenMM (`openmm`) | energies, forces, minimization | MIT (API, Reference and CPU platforms); LGPL-3.0 (CUDA and OpenCL platforms) | https://github.com/openmm/openmm |
| OpenFF Toolkit (`openff-toolkit`) | molecules, SMIRNOFF force fields | MIT | https://github.com/openforcefield/openff-toolkit |
| OpenFF Interchange (`openff-interchange`) | force field parameterization to OpenMM | MIT | https://github.com/openforcefield/openff-interchange |
| OpenFF NAGL (`openff-nagl`) | AM1-BCC partial charges from a graph neural network | MIT | https://github.com/openforcefield/openff-nagl |
| OpenFF NAGL models (`openff-nagl-models`) | NAGL model file (`openff-gnn-am1bcc-*.pt`) | CC-BY-4.0 | https://github.com/openforcefield/openff-nagl-models |
| OpenFF force fields (`openff-forcefields`) | Parsley, Sage, Rosemary `.offxml` files | CC-BY-4.0 | https://github.com/openforcefield/openff-forcefields |
| openmmforcefields | GAFF/GAFF2 template generator | MIT | https://github.com/openmm/openmmforcefields |
| AmberTools (`ambertools`) | GAFF/GAFF2 parameters, `antechamber`, `sqm` | multiple open-source licenses (see AmberTools) | https://ambermd.org/AmberTools.php |

Attribution (CC-BY-4.0): the Parsley, Sage, and Rosemary force fields and the NAGL
AM1-BCC model are works of the Open Force Field Initiative ("Copyright (c) 2016, Open
Forcefield Group" and "Copyright (c) 2023, Open Forcefield Group", licensed under the
Creative Commons Attribution 4.0 International License,
https://creativecommons.org/licenses/by/4.0/). rdworks uses them unmodified, by name.
Cite the force field releases you use (for example, the Zenodo DOI of the Sage release).

## OpenMM

```text
Portions copyright © 2008-2025 Stanford University and the Authors.

The OpenMM API, the Reference Platform, and the CPU platform may be used under
the terms of the MIT License:

Permission is hereby granted, free of charge, to any person obtaining
a copy of this software and associated documentation files (the
"Software"), to deal in the Software without restriction, including
without limitation the rights to use, copy, modify, merge, publish,
distribute, sublicense, and/or sell copies of the Software, and to
permit persons to whom the Software is furnished to do so, subject
to the following conditions:

The above copyright notice and this permission notice shall be included
in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
IN NO EVENT SHALL THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE
LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

The CUDA Platform and OpenCL Platform may be used under the terms of the GNU
Lesser General Public License.
```

The full OpenMM license, including its third-party components, is at
https://github.com/openmm/openmm/blob/master/docs-source/licenses/Licenses.txt.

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

## openmmforcefields

```text
MIT License

Copyright (c) 2016-2019 by
    Chodera lab // Memorial Sloan Kettering Cancer Center
    Pande group // Stanford University
```

The OpenFF Toolkit, OpenFF Interchange, OpenFF NAGL, and openmmforcefields copyright
notices above are each followed by this MIT permission notice:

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
