# Validation record (2026-12-05)

Release scope: inter (default), intra, inter+intra; LIBERO and LIBERO-Plus evaluation wrappers. No ablation snapshots, real-robot deployment, data, checkpoints or historical result files are included.

## Checks performed

- CPU-only CLI unit tests: default inter has history scale > 0 and intra scale = 0; all three modes; unsupported mode, invalid step window, negative scale and nonfinite controls rejected; checkpoint required for serving; π0 config defaults checked.
- Server27 temporary-directory CPU model smoke test, using the existing OpenPI inference environment and a separate copy of release source: π0 and π0.5 each run inter, intra and inter+intra, with random tiny language models and a test-only tiny SigLIP encoder. All six produce finite `(1, 2, 8)` actions, and the methods are not all numerically identical. No production source, installed environment, weights or training jobs were changed.
- Evaluation dependency resolution: uv resolved the Python 3.10 Linux input to a pinned requirements file, with Torch 2.5.1+cpu to support LIBERO-Plus `torch.load(weights_only=False)`. Resolution alone does not prove installability of every system library or simulator behavior.

## Not established by these checks

- Fresh installation of the complete inference or simulator environment.
- Successful inference with a full trained checkpoint or compatibility with every upstream checkpoint.
- Full LIBERO / LIBERO-Plus rollouts, aggregate benchmark success rates, or reproduction of paper results.
- Real-robot deployment or fine-tuned real-robot weights (outside this release).

The release corrects the π0.5 action token offset from the research backup (no continuous state token in its suffix), restores π0 config defaults, and isolates benchmark configuration. These changes are documented so subsequent reproduction can account for them. Default hyperparameters are research snapshot settings, not independently verified optimal settings.

Run `python scripts/check_release.py` to verify the delivered manifest, absence of weight/archive files and credential markers. Run `python -m unittest discover -s tests -v` for the CLI contract. `tests/smoke_model.py` requires the full inference dependencies and is intentionally separate from the lightweight unit suite.
