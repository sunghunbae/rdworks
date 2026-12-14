# Third-party licenses: `rdworks.uma`

This subpackage contains no code copied from the projects below. It imports `fairchem-core`
at run time when the optional `uma` extra is installed (`pip install "rdworks[uma]"`).
rdworks does not redistribute fairchem code or UMA model weights.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| fairchem-core | `FAIRChemCalculator`, model loading | MIT | https://github.com/facebookresearch/fairchem |
| UMA model checkpoints (e.g. `uma-s-1p2p1-ft-d4rev`) | trained model weights | FAIR Chemistry License v1 and the FAIR Chemistry Acceptable Use Policy | https://huggingface.co/facebook/UMA |

## UMA model checkpoints: FAIR Chemistry License

The UMA checkpoints are gated. Before the first use you must accept the FAIR Chemistry
License on https://huggingface.co/facebook/UMA and authenticate (e.g. `HF_TOKEN`).
fairchem downloads the checkpoint to your machine under your own acceptance of that
license; rdworks only names the model. The license is granted by Meta Platforms, Inc. (or
Meta Platforms Ireland Limited in the EEA and Switzerland). Among its terms:

* use must comply with applicable laws (including trade control laws) and with the FAIR
  Chemistry Acceptable Use Policy, which the license incorporates;
* if you distribute the model weights or derivative works, you may do so only under the
  same license and must provide a copy of it to the recipient;
* if you publish results obtained with the materials, you must acknowledge their use in
  the publication.

This summary is not the license. The full text is at
https://huggingface.co/facebook/UMA/blob/main/LICENSE.

## fairchem-core

```text
MIT License

Copyright (c) Meta, Inc. and its affiliates.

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
