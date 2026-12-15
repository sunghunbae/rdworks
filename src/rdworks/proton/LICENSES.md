# Third-party licenses: `rdworks.proton`

`rdworks.proton` scores protonation microstates with one of two optional pKa models:

| Backend | Model | Install | Code license | Weights license | Commercial use |
| --- | --- | --- | --- | --- | --- |
| `PkassoBackend` (`'pkasso'`, default) | MolGpKa through pKasso | `pip install "rdworks[pkasso]"` | MIT | MIT | allowed by the licenses (see the training-data note below) |
| `UniPkaBackend` (`'unipka'`) | Uni-pKa through `unipkainfer` | `pip install "rdworks[unipka]"` | Apache-2.0 AND MIT | CC BY-NC 4.0 | needs permission from the rights holders |

This subpackage contains no code copied from Uni-pKa, `unipkainfer`, pKasso, or MolGpKa; it
imports `unipkainfer` or `pkasso` at run time. rdworks does not redistribute any model
weights.

## Uni-pKa backend

`unipkainfer` downloads the Uni-pKa checkpoint from Hugging Face on first use.

The microstates themselves are enumerated by `rdworks.microstate.StateNetwork` with
protonation SMARTS templates adapted from Uni-pKa and shipped in
`rdworks/data/ionized/` (`smarts_pattern.csv`, `simple_smarts_pattern.csv`). Those files
are redistributed under the Apache License 2.0; see `licenses/README.md` and
`licenses/Uni-pKa-Apache-2.0.txt` in the source repository.

| Component | Used for | License | Source |
| --- | --- | --- | --- |
| `unipkainfer` | Uni-pKa inference runtime | Apache-2.0 AND MIT (code derived from Uni-pKa under Apache-2.0, and from Uni-Mol and Uni-Core under MIT) | https://pypi.org/project/unipkainfer/ |
| Uni-pKa | model and protonation templates | Apache-2.0 | https://github.com/dptech-corp/Uni-pKa |
| Uni-pKa model weights (Hugging Face `bindresearch/pkasso_unipka`) | trained checkpoint | CC-BY-NC-4.0 | https://huggingface.co/bindresearch/pkasso_unipka |

### Model weights: non-commercial

The Uni-pKa model weights distributed for `unipkainfer` are licensed CC BY-NC 4.0
(https://creativecommons.org/licenses/by-nc/4.0/). They were trained on the IUPAC
Dissociation Constants dataset (J. Zheng & O. Lafontant-Joseph, IUPAC/Dissociation-Constants
v2.3d, Zenodo, https://doi.org/10.5281/zenodo.19112621, CC BY-NC 4.0). Commercial use of
the model weights is not authorised without additional permission from the relevant rights
holders. This applies to every use of the `unipka` backend, including
`rdworks microstates --backend unipka`. The default backend, `pkasso`, does not use these
weights.

### Citation

W. Luo, et al., Bridging machine learning and thermodynamics for accurate pKa prediction.
JACS Au 4, 3451-3465 (2024).

## pKasso (MolGpKa) backend

`PkassoBackend` (`--backend pkasso`) runs pKasso in its MolGpKa mode. pKasso (`pkasso` on
PyPI) bundles an adapted copy of the MolGpKa inference code (`pkasso/external/molgpka`) and
the MolGpKa model weights (`pkasso/data/weight_acid.pth`, `weight_base.pth`) in its
MIT-licensed package. The backend always passes `model={"molgpka": {}}` and never selects
pKasso's `unipka` or `mixed` models, which load the CC BY-NC Uni-pKa weights above.

| Component | Used for | License | Copyright notice | Source |
| --- | --- | --- | --- | --- |
| pKasso (`pkasso` >= 0.6.5) | microstate and tautomer enumeration, populations at a pH | MIT | Copyright (c) 2025-Present Bind Research | https://github.com/bindresearch/pkasso |
| MolGpKa | graph-convolutional micro-pKa model (code adapted in, and weights shipped with, `pkasso`) | MIT | Copyright (c) 2017-Present OpenNMT (as written in the upstream `LICENSE.md`) | https://github.com/Xundrug/MolGpKa |

Both are licensed under the MIT License:

> Permission is hereby granted, free of charge, to any person obtaining a copy of this
> software and associated documentation files (the "Software"), to deal in the Software
> without restriction, including without limitation the rights to use, copy, modify, merge,
> publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons
> to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or
> substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
> INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
> PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE
> FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
> DEALINGS IN THE SOFTWARE.

### Training data

The MIT licenses cover the code and the weights. According to the MolGpKa README, its
training set was prepared from the ChEMBL database, whose data are licensed CC BY-SA 3.0.
Whether that affects a given use of the trained weights is a legal question; check it for
your use case.

### Citation

X. Pan, H. Wang, C. Li, J. Z. H. Zhang, C. Ji, MolGpka: a web server for small molecule
pKa prediction using a graph-convolutional neural network. J. Chem. Inf. Model. 61,
3159-3165 (2021). https://doi.org/10.1021/acs.jcim.1c00075
