<div align="center">

<h1 align="center">From Hesitation to Decision:<br>Guiding Robotic Actions through Introspective Attention Dynamics</h1>

**🎇accepted at AAAI 2027**

**Introspective Attention Guidance (IAG)**

面向视觉—语言—动作模型的免训练推理方法

[方法介绍](#方法介绍) · [环境安装](#环境安装) · [超参数配置](#超参数配置) · [评测](#评测) · [致谢与许可](#致谢与许可)

</div>

![IAG 方法流程：通过步间一致性与步内自锐化引导动作生成](assets/pipeline.png)

## 方法介绍

**内省注意力引导（Introspective Attention Guidance，IAG）**利用预训练 VLA 模型内部的注意力动态优化机器人动作。在动作去噪过程中，IAG 构建基于注意力的能量函数，通过能量梯度引导动作隐变量更新，无需额外训练，也不更新模型参数。

本仓库提供适用于 **JAX π0 / π0.5** 的三种推理方法，以及 **LIBERO** 和 **LIBERO-Plus** 评测代码：

| 方法 | 引导方式 | 命令行参数 |
|---|---|---|
| **Inter（默认）** | 将当前注意力分布与上一去噪步的锐化参考分布对齐，促进步间一致性。 | `--method inter` |
| Intra | 对当前去噪步的注意力分布进行自锐化。 | `--method intra` |
| Inter + Intra | 同时使用步间一致性与步内自锐化引导。 | `--method inter+intra` |

引导使用最后一层注意力，并分别计算 LIBERO 两个摄像头对应的图像注意力分布。Inter 的历史参考在每个动作块开始采样时初始化，随后在该动作块的去噪循环内逐步传递。

## 环境安装

策略服务端与仿真评测端在 **Linux** 上使用独立环境运行。策略服务端使用 Python ≥3.11 和 CUDA 12，评测环境使用 Python 3.10。请先安装 [uv](https://docs.astral.sh/uv/) 和 Git。

在仓库根目录执行：

```bash
# 安装策略服务端环境
GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen

# 按需安装评测环境
bash scripts/setup_benchmark.sh libero
bash scripts/setup_benchmark.sh liberoplus
```

两套 benchmark 分别使用固定版本和独立环境。资源下载与 LIBERO-Plus 系统依赖见[评测环境说明](docs/benchmark_setup.md)。

## 快速开始

准备与模型配置匹配的 OpenPI **JAX checkpoint**。权重目录应包含 `params/`，以及 `assets/` 下的归一化统计。本仓库不包含权重，可从 [OpenPI](https://github.com/Physical-Intelligence/openpi) 获取，或使用自己的兼容 checkpoint。

在第一个终端启动策略服务端：

```bash
# 默认使用 inter 方法，模型配置为 pi05_libero
uv run python scripts/serve_iag.py \
  --checkpoint /path/to/pi05_libero_checkpoint
```

在同一台机器的第二个终端启动仿真评测：

```bash
bash scripts/evaluate.sh libero libero_10
```

服务端默认监听 `127.0.0.1:8000`。使用 π0 时，添加 `--config pi0_libero` 并提供匹配的 π0 checkpoint。当前 IAG 推理入口支持 JAX checkpoint，不支持 PyTorch/LeRobot 格式的权重。

## 超参数配置

启动策略服务端时，可配置三类超参数：**引导强度、注意力锐化程度、引导步数**。

| 超参数 | 命令行参数 | 默认值 | 作用 |
|---|---|---|---|
| 引导强度／能量权重 | `--inter-scale`、`--intra-scale` | Inter 为 `0.3`；启用 Intra 时为 `0.1` | 控制各能量项的梯度贡献；所选方法不使用的项会自动置零。 |
| 锐化系数 **τ** | `--temperature T` | `T=0.1`，对应 `τ=10` | 目标分布为 `softmax(logits / T)`，等价于 `softmax(τ × logits)`。正温度 `T` 越小，目标分布越尖锐。 |
| 引导步数 **N** | `--guidance-steps N` | `3` | 在**最后 N 个去噪步**施加引导，须满足 `0 ≤ N ≤ --num-steps`。 |

总去噪步数默认为 **10**（`--num-steps 10`）。因此，`--guidance-steps 3` 表示前 7 步不施加引导，最后 3 步启用引导。

### 能量权重与 λ 的对应关系

代码使用以下加权能量：

```text
E = intra_scale × E_intra + inter_scale × E_inter
```

对于组合方法，论文中 `E_intra + λ E_inter` 的写法对应 **λ = inter_scale / intra_scale**，而 `intra_scale` 同时控制整体梯度尺度。例如，`--intra-scale 0.1 --inter-scale 0.3` 对应 `λ=3`。将两个权重同比例放大，会保持 λ 不变，同时增强整体引导。单独使用 Inter 时，`intra_scale=0`，无需设置混合比例。

### 三种方法的配置示例

**仅使用 Inter（默认）：**

```bash
uv run python scripts/serve_iag.py \
  --checkpoint /path/to/pi05_libero_checkpoint \
  --method inter \
  --inter-scale 0.3 \
  --temperature 0.1 \
  --guidance-steps 3
```

**仅使用 Intra：**

```bash
uv run python scripts/serve_iag.py \
  --checkpoint /path/to/pi05_libero_checkpoint \
  --method intra \
  --intra-scale 0.1 \
  --temperature 0.1 \
  --guidance-steps 3
```

**同时使用 Inter + Intra：**

```bash
uv run python scripts/serve_iag.py \
  --checkpoint /path/to/pi05_libero_checkpoint \
  --method inter+intra \
  --inter-scale 0.3 \
  --intra-scale 0.1 \
  --temperature 0.1 \
  --guidance-steps 3
```

查看最终生效的配置，无需加载模型：

```bash
python scripts/serve_iag.py --method inter --dry-run
```

## 评测

先按所选方法与超参数启动策略服务端，再在第二个终端执行对应评测命令。

| 评测基准 | 命令 | 每个任务默认评测次数 |
|---|---|---|
| LIBERO | `bash scripts/evaluate.sh libero libero_10` | `50` |
| LIBERO-Plus | `bash scripts/evaluate.sh liberoplus libero_10` | `1` |

评测四个主要任务集：

```bash
# 将 libero 替换为 liberoplus 即可评测 LIBERO-Plus
for suite in libero_spatial libero_object libero_goal libero_10; do
  bash scripts/evaluate.sh libero "$suite"
done
```

可以继续追加评测参数，例如设置随机种子、端口与评测次数：

```bash
IAG_RUN_NAME=inter-seed7 bash scripts/evaluate.sh libero libero_10 --seed 7 --port 8000 --num-trials-per-task 50
```

日志、评测视频和末端执行器轨迹保存在：

```text
results/<benchmark>/<suite>/<run-name>/
├── eval.log
├── videos/
└── traj/
```

实验名称默认使用时间戳，也可以通过 `IAG_RUN_NAME` 指定。不同配置请使用不同名称，避免覆盖输出。评测默认采用 EGL 渲染（`MUJOCO_GL=egl`），每执行 10 个环境步重新规划一次动作。LIBERO 与 LIBERO-Plus 使用独立的环境和配置路径。

## 代码结构

```text
src/openpi/models/pi0.py       # IAG 能量函数与动作引导采样
src/openpi/models/gemma.py     # 提取注意力 logits
scripts/serve_iag.py           # 方法选择与超参数配置
scripts/setup_benchmark.sh    # 安装固定版本的评测基准
scripts/evaluate.sh           # 使用独立环境运行评测
examples/libero/main.py       # 仿真评测、视频、轨迹与指标记录
```

## 致谢与许可

本项目基于 [OpenPI](https://github.com/Physical-Intelligence/openpi) 实现。感谢 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus), [Big Vision](https://github.com/google-research/big_vision), [Gemma](https://ai.google.dev/gemma), [LeRobot](https://github.com/huggingface/lerobot), [Transformers](https://github.com/huggingface/transformers), [robosuite](https://github.com/ARISE-Initiative/robosuite), [MuJoCo](https://github.com/google-deepmind/mujoco) 及其他依赖项目的作者与维护者对本工作的支持。

使用本代码时，请引用相关上游工作，包括采用宽松开源许可的项目。引用信息汇总于 [CITATIONS.md](CITATIONS.md)。

本仓库保留 OpenPI 的 [Apache-2.0 许可证](LICENSE)、上游 [Gemma 条款](LICENSE_GEMMA.txt)及相关版权声明，同时保留 [LIBERO](LICENSE_LIBERO) 和 [robosuite 衍生代码](LICENSE_ROBOSUITE)的 MIT 许可声明。组件来源与许可说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)，依赖清单见 [DEPENDENCIES.json](DEPENDENCIES.json)。评测基准与资源需从官方来源单独获取，并遵守各自条款。
