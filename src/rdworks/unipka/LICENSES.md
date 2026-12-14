# Third-party licenses: `rdworks.unipka`

`rdworks.unipka` scores protonation microstates with the Uni-pKa free-energy model through
the `unipkainfer` package (optional `unipka` extra, `pip install "rdworks[unipka]"`). This
subpackage contains no code copied from Uni-pKa or `unipkainfer`; it imports `unipkainfer`
at run time, and `unipkainfer` downloads the model checkpoint from Hugging Face on first
use. rdworks does not redistribute the model weights.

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

## Model weights: non-commercial

The Uni-pKa model weights distributed for `unipkainfer` are licensed CC BY-NC 4.0
(https://creativecommons.org/licenses/by-nc/4.0/). They were trained on the IUPAC
Dissociation Constants dataset (J. Zheng & O. Lafontant-Joseph, IUPAC/Dissociation-Constants
v2.3d, Zenodo, https://doi.org/10.5281/zenodo.19112621, CC BY-NC 4.0). Commercial use of
the model weights is not authorised without additional permission from the relevant rights
holders. This applies to every use of the `unipka` backend, including the
`rdworks microstates` command.

## Citation

W. Luo, et al., Bridging machine learning and thermodynamics for accurate pKa prediction.
JACS Au 4, 3451-3465 (2024).
