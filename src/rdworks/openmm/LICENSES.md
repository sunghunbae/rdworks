# Third-party licenses: OpenMM and openmmforcefields

This folder holds license notices only; it contains no code. `rdworks.openff` uses OpenMM
for energies, forces, and minimization, and openmmforcefields for the GAFF/GAFF2 template
generator. Both are imported at run time when the optional `openff` extra (OpenMM) and the
conda-forge `openmmforcefields` package are installed. rdworks does not redistribute their
code or force field files. OpenFF components are listed in `../openff/LICENSES.md`, and
AmberTools (GAFF/GAFF2 parameters, `antechamber`, `sqm`) in `../ambertools/LICENSES.md`.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| OpenMM (`openmm`) | energies, forces, minimization | MIT (API, Reference and CPU platforms); LGPL-3.0 (CUDA and OpenCL platforms). conda-forge metadata: LGPL-3.0-or-later | https://github.com/openmm/openmm |
| openmmforcefields | GAFF/GAFF2 template generator (`GAFFTemplateGenerator`) | MIT (code) | https://github.com/openmm/openmmforcefields |

openmmforcefields also ships OpenMM `.xml` conversions of AMBER and CHARMM biopolymer force
fields (`openmmforcefields/ffxml/amber`, `openmmforcefields/ffxml/charmm`). Those files
derive from AmberTools and the CHARMM36 release of the MacKerell lab, not from the
openmmforcefields authors, so the MIT license of its code does not necessarily cover them;
rdworks does not use them. GAFF/GAFF2 parameters come from AmberTools' `parmchk2` output
(see `../ambertools/LICENSES.md`).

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

## openmmforcefields

```text
MIT License

Copyright (c) 2016-2019 by
    Chodera lab // Memorial Sloan Kettering Cancer Center
    Pande group // Stanford University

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
