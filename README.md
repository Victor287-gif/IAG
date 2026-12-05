<div align="center">

<h1 align="center">From Hesitation to Decision:<br>Guiding Robotic Actions through Introspective Attention Dynamics</h1>

**🎉🎉 Accepted at AAAI 2027! See you at Montreal~**

**Introspective Attention Guidance (IAG)**

A training-free inference method for vision-language-action models.

[Overview](#overview) · [Installation](#installation) · [Hyperparameters](#hyperparameters) · [Evaluation](#evaluation) · [中文版](README.zh-CN.md)

</div>

![IAG pipeline: refining action generation through inter-step consistency and intra-step self-sharpening.](assets/pipeline.png)

## Overview

**IAG** refines robotic actions through the attention dynamics of a frozen, pre-trained VLA model. During action denoising, IAG constructs attention-based energy functions and uses their gradients to guide the action latent, without additional training or model parameter updates.

This repository provides three inference modes for **JAX π0 / π0.5**, together with evaluation code for **LIBERO** and **LIBERO-Plus**:

| Method | Attention guidance | CLI option |
|---|---|---|
| **Inter — default** | Aligns current attention with a sharpened reference from the preceding denoising step. | `--method inter` |
| Intra | Sharpens the current step's attention distribution. | `--method intra` |
| Inter + Intra | Combines cross-step consistency and within-step self-sharpening. | `--method inter+intra` |

Guidance uses the final attention layer and computes image-attention distributions separately for the two LIBERO cameras. The inter-step reference is initialized for each action chunk and propagated within its denoising loop.

## Installation

The policy server and simulator run in separate environments on **Linux**. The policy server uses Python ≥3.11 and CUDA 12; the evaluation environments use Python 3.10. Install [uv](https://docs.astral.sh/uv/) and Git before proceeding.

From the repository root:

```bash
# Policy server
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen

# Install the benchmark(s) you want to evaluate
bash scripts/setup_benchmark.sh libero
bash scripts/setup_benchmark.sh liberoplus
```

Each benchmark is installed at a fixed revision in its own environment. See [benchmark setup](docs/benchmark_setup.md) for resource downloads and LIBERO-Plus system dependencies.

## Quick Start

Provide an OpenPI **JAX checkpoint** matching the selected model configuration. The checkpoint directory should contain `params/` and normalization statistics under `assets/`. Weights are not included; obtain them from [OpenPI](https://github.com/Physical-Intelligence/openpi) or use your own compatible checkpoint.

Start the policy server in one terminal:

```bash
# Default method: inter. Default model configuration: pi05_libero.
uv run python scripts/serve_iag.py   \
  --checkpoint /path/to/pi05_libero_checkpoint
```

Run the simulator in another terminal on the same machine:

```bash
bash scripts/evaluate.sh libero libero_10
```

The server listens on `127.0.0.1:8000` by default. For π0, select `--config pi0_libero` and supply the matching π0 checkpoint. The IAG entry point supports JAX checkpoints; PyTorch/LeRobot checkpoints are not supported by this entry point.

## Hyperparameters

Configure **guidance strength**, **attention sharpening**, and the **guidance window** when starting the policy server:

| Hyperparameter | CLI option | Default | Effect |
|---|---|---|---|
| Guidance strength / energy weights | `--inter-scale`, `--intra-scale` | Inter: `0.3`; intra: `0.1` when enabled | Scales each energy term's gradient contribution. Method selection automatically sets the unused term to zero. |
| Sharpening coefficient **τ** | `--temperature T` | `T=0.1`, equivalent to `τ=10` | Targets use `softmax(logits / T)`, equivalently `softmax(τ × logits)`. Smaller positive `T` gives a sharper target. |
| Guidance window **N** | `--guidance-steps N` | **`3`** | Applies guidance during the **last N denoising steps**. Requires `0 ≤ N ≤ --num-steps`. |

The sampler uses **10 denoising steps** by default (`--num-steps 10`). With `--guidance-steps 3`, the first seven steps run without guidance and the last three use guidance.

### Energy weights and λ

The implementation computes:

```text
E = intra_scale × E_intra + inter_scale × E_inter
```

For the combined method, the paper's form `E_intra + λ E_inter` corresponds to **λ = inter_scale / intra_scale**, with `intra_scale` setting the overall gradient scale. For example, `--intra-scale 0.1 --inter-scale 0.3` gives `λ=3`. Scaling both coefficients changes the overall guidance strength while keeping λ fixed. Inter-only inference sets `intra_scale=0` and uses no mixing ratio.

### Configuration examples

**Inter only — the default method:**

```bash
uv run python scripts/serve_iag.py   \
  --checkpoint /path/to/pi05_libero_checkpoint   \
  --method inter   \
  --inter-scale 0.3   \
  --temperature 0.1   \
  --guidance-steps 3
```

**Intra only:**

```bash
uv run python scripts/serve_iag.py   \
  --checkpoint /path/to/pi05_libero_checkpoint   \
  --method intra   \
  --intra-scale 0.1   \
  --temperature 0.1   \
  --guidance-steps 3
```

**Inter + Intra:**

```bash
uv run python scripts/serve_iag.py   \
  --checkpoint /path/to/pi05_libero_checkpoint   \
  --method inter+intra   \
  --inter-scale 0.3   \
  --intra-scale 0.1   \
  --temperature 0.1   \
  --guidance-steps 3
```

Inspect the effective configuration without loading a model:

```bash
python scripts/serve_iag.py --method inter --dry-run
```

## Evaluation

Start the policy server with your chosen method and hyperparameters, then run the evaluation client in a second terminal.

| Benchmark | Command | Default rollouts per task |
|---|---|---|
| LIBERO | `bash scripts/evaluate.sh libero libero_10` | `50` |
| LIBERO-Plus | `bash scripts/evaluate.sh liberoplus libero_10` | `1` |

Evaluate all four main suites:

```bash
# Replace libero with liberoplus to evaluate LIBERO-Plus.
for suite in libero_spatial libero_object libero_goal libero_10; do
  bash scripts/evaluate.sh libero "$suite"
done
```

Additional options are forwarded to the evaluation client:

```bash
IAG_RUN_NAME=inter-seed7 bash scripts/evaluate.sh libero libero_10 --seed 7 --port 8000 --num-trials-per-task 50
```

Logs, rollout videos and end-effector trajectories are written to:

```text
results/<benchmark>/<suite>/<run-name>/
├── eval.log
├── videos/
└── traj/
```

Run names default to a timestamp. Use a unique `IAG_RUN_NAME` for each configuration to retain its outputs. Evaluation defaults to EGL rendering (`MUJOCO_GL=egl`) and replans every 10 environment steps. LIBERO and LIBERO-Plus use separate environments and configuration paths.

## Code Structure

```text
src/openpi/models/pi0.py       # IAG energy functions and guided action sampling
src/openpi/models/gemma.py     # Attention-logit extraction
scripts/serve_iag.py           # Method selection and hyperparameter configuration
scripts/setup_benchmark.sh    # Pinned benchmark installation
scripts/evaluate.sh           # Isolated benchmark evaluation
examples/libero/main.py       # Rollouts, videos, trajectories and metrics
```

## Acknowledgments and License

Our implementation builds on [OpenPI](https://github.com/Physical-Intelligence/openpi). We thank the authors of [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [Big Vision](https://github.com/google-research/big_vision), [Gemma](https://ai.google.dev/gemma), [LeRobot](https://github.com/huggingface/lerobot), [Transformers](https://github.com/huggingface/transformers), [robosuite](https://github.com/ARISE-Initiative/robosuite), [MuJoCo](https://github.com/google-deepmind/mujoco), and the other dependencies supporting this work.

Please cite the relevant upstream work when using this code, including permissively licensed projects. References are collected in [CITATIONS.md](CITATIONS.md).

This distribution retains OpenPI's [Apache-2.0 license](LICENSE), the upstream [Gemma terms](LICENSE_GEMMA.txt), and applicable copyright notices. MIT notices for [LIBERO](LICENSE_LIBERO) and the [robosuite-derived code](LICENSE_ROBOSUITE) are included. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for component attribution and [DEPENDENCIES.json](DEPENDENCIES.json) for the dependency inventory. Benchmarks and assets are obtained separately from their official sources and remain subject to their respective terms.
