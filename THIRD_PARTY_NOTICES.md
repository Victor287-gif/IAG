# Third-party notices

This is a modified OpenPI source distribution. It is not an official release of any upstream project. Citation is additional to, and does not replace, licensing obligations. Existing copyright and attribution headers are retained.

| Component / use | Source | Terms and retained notice |
|---|---|---|
| OpenPI source, client and evaluation example | https://github.com/Physical-Intelligence/openpi | Apache-2.0; complete root `LICENSE`; upstream README retained as `UPSTREAM_README.md` |
| Gemma / PaliGemma model family | https://ai.google.dev/gemma/terms | `LICENSE_GEMMA.txt` retained from OpenPI; checkpoint users must observe applicable model terms; no weights distributed |
| Big Vision derived Gemma, SigLIP and model utilities | https://github.com/google-research/big_vision | Apache-2.0; source copyright headers retained; root Apache license included |
| Hugging Face Transformers derived PyTorch model support retained from OpenPI | https://github.com/huggingface/transformers | Apache-2.0; original Google and Hugging Face headers retained; this release's IAG entry point uses JAX only |
| LIBERO evaluation API | https://github.com/Lifelong-Robot-Learning/LIBERO | MIT; complete `LICENSE_LIBERO` retained, including 2023 Lifelong Robot Learning copyright; benchmark itself downloaded externally |
| robosuite quaternion conversion in `examples/libero/main.py::_quat2axisangle` | https://github.com/ARISE-Initiative/robosuite/tree/eafb81f54ffc104f905ee48a16bb15f059176ad3 | MIT; exact license included as `LICENSE_ROBOSUITE`; function source permalink retained in code |
| LIBERO-Plus external evaluation API and assets | https://github.com/sylvestf/LIBERO-plus | No root license was found in the selected source snapshot. Not vendored or relicensed. Installation fetches the official repository separately; follow its terms and asset conditions |

IAG adaptations are identified in `SOURCE_PROVENANCE.json`, and prominent modification notices are added to changed source files. This distribution retains OpenPI's Apache-2.0 license rather than replacing upstream licensing with MIT. No benchmark assets, datasets, weights, or dependency wheels are bundled. Third-party models and independently installed software remain governed by their own terms.

## Installed dependencies and research acknowledgments

Please also credit the projects used by the implementation and evaluation: OpenPI / π0 / π0.5, LIBERO, LIBERO-Plus, Big Vision / SigLIP, Gemma / PaliGemma, LeRobot, Hugging Face Transformers, JAX, Flax, Orbax, MuJoCo, robosuite, BDDL, NumPy, SciPy, OpenCV, Pillow, ImageIO, PyTorch, Wand / ImageMagick, scikit-image, OpenUSD, uv, and the other dependencies in the lock files. `CITATIONS.md` links the primary project citation sources. `DEPENDENCIES.json` enumerates packages and versions represented by both lock files, including transitive dependencies, with package source links.

The dependency list is an attribution inventory, not a claim that every installed dependency has an identical license. Redistribution of an environment, container image, dataset or checkpoint requires checking those artifacts' own license texts and notices. This repository distributes source code and installation instructions only.
