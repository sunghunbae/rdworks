# Third-party licenses: `rdworks.aimnet2`

This subpackage contains no code copied from the projects below. It imports them at run
time when the optional `aimnet2` extra is installed (`pip install "rdworks[aimnet2]"`).
rdworks does not redistribute their code or model files: pip installs the packages, and
`aimnet` downloads the AIMNet2 model files on first use. Your use of these packages and
model files is governed by their own licenses, reproduced or referenced below.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| AIMNet2 (`aimnet`) | energies, forces, model files | MIT | https://github.com/isayevlab/aimnetcentral |
| TorchSim (`torch-sim-atomistic`) | (constrained) geometry optimizations | MIT | https://github.com/TorchSim/torch-sim |

Both packages also install PyTorch, which has its own license (https://github.com/pytorch/pytorch).
If you use AIMNet2 in published work, cite it as the aimnetcentral repository asks.

## AIMNet2 (`aimnet`)

```text
MIT License

Copyright (c) 2024, Roman Zubatyuk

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

## TorchSim (`torch-sim-atomistic`)

```text
The MIT License (MIT)
Copyright 2025 Radical AI

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
