> **Exploration branch** · For the paper implementation and setup instructions, use
> [main](https://github.com/1e12Leon/RemoteZero/tree/main).
>
> This branch preserves the original development snapshot from `fb2d67e`, including
> the SAPO recipe, composite verifier, earlier rewards and bundled Swift source.
> The scripts use machine-specific paths and were developed against different
> environments. The numbers below are reported in the paper and have not been
> reproduced with these experimental defaults.

<div align="center">

# RemoteZero: Geospatial Reasoning with Zero Labels

[Liang Yao (姚亮)](https://multimodality.group/author/%E5%A7%9A%E4%BA%AE/)
<sup>1</sup>,
[Fan Liu (刘凡)](https://multimodality.group/author/%E5%88%98%E5%87%A1/)
<sup>1,✉</sup>,
Shengxiang Xu<sup>2</sup>,
[Chuanyi Zhang (张传一)](https://ai.hhu.edu.cn/2023/0809/c17670a264073/page.htm)
<sup>1</sup>,
Rui Min<sup>1</sup>,
[Shimin Di (邸世民)](https://cs.seu.edu.cn/shimindi/main.htm)
<sup>2</sup>,
Yuhui Zheng (郑钰辉)<sup>1</sup>

<sup>1</sup>Hohai University &nbsp;&nbsp; <sup>2</sup>Southeast University

<sup>*</sup>Equal contribution &nbsp;&nbsp; <sup>✉</sup>Corresponding author


</div>

## Overview

Geospatial reasoning asks a model to locate regions that satisfy an implicit, functional request in an Earth observation image. Unlike ordinary object detection, the query may not name a visual category directly; the model must jointly interpret the user intent, spatial constraints, and scene evidence.

RemoteZero is a label-free reinforcement learning framework for this setting. It replaces the usual reward computed from human-annotated boxes with semantic verification by a multimodal large language model (MLLM). A policy generates a candidate region, the region is cropped with local context, and a verifier scores whether the crop satisfies the query. The resulting intrinsic reward is used for GRPO optimization without coordinate labels or human-written reasoning traces.

The framework also supports iterative self-evolution: after an initial round, a frozen copy of the previous policy becomes the verifier for the next round. This lets the system continue improving as the pool of unlabeled Earth observation queries grows.

## Method

For an image `I` and query `Q`, RemoteZero runs the following Generate-Crop-Verify loop:

1. The policy MLLM generates a reasoning trace and one or more candidate boxes `b = [x1, y1, x2, y2]` in normalized `[0, 1000]` coordinates.
2. Each candidate box is converted to a local image crop. The implementation adds a small margin so that nearby roads, terrain, and other contextual cues remain visible.
3. A verifier MLLM estimates the probability that the crop is semantically compatible with `Q`.
4. The verification score is regularized with an area penalty and used as the intrinsic reward for GRPO.

The reward described in the paper is:

```text
r(b, Q) = max(0, s(V(T(I, b), Q))
              - lambda * max(0, Area(b) / Area(I) - tau))
```

Here `s` is the verifier score, `T` is padded cropping, `lambda` controls the area penalty, and `tau` is the acceptable area ratio. The default standard implementation uses a 10% crop expansion, an area-penalty weight of `0.5`, and an area threshold of `0.2`; these values can be changed in the reward plugin or through the Composite variant's environment variables.

## Repository structure

- `server.py`: single-image verifier service at `POST /verify`.
- `server_composite.py`: optional verifier service at `POST /verify_batch` for the composite full-image/highlighted-crop view.
- `custom/custom_plugin.py`: standard `self_verify_reward` and output-format reward.
- `custom/custom_plugin_composite.py`: optional `composite_self_verify_reward` implementation.
- `custom/remotezero_trace.py`: crop, verification, reward, and trace utilities.
- `RemoteZero_DAPO.sh`: Qwen3-VL GRPO training recipe; the current script uses the SAPO loss option.
- `RemoteZero_SelfEvolution.sh`: standard iterative self-evolution recipe.
- `RemoteZero_CompositeSelfEvolution.sh`: composite-view self-evolution recipe.
- `scripts/visualize_remotezero_trace.py`: visualize saved training traces.

Checkpoints and datasets are not included in this repository.

## Installation

The code is built on [ms-swift](https://github.com/modelscope/ms-swift) and uses PyTorch, Transformers, PEFT/LoRA, FastAPI, and PIL. Create an environment with Python 3.10 and install a PyTorch build compatible with your CUDA version first.

```shell
git clone https://github.com/1e12Leon/RemoteZero.git
cd RemoteZero

conda create -n remotezero python=3.10 -y
conda activate remotezero

# Install a CUDA-compatible PyTorch build for your machine first.
# Then install RemoteZero and its ms-swift dependencies.
pip install -e .
```

The training scripts use DeepSpeed ZeRO-2. Install DeepSpeed if it is not already available:

```shell
pip install deepspeed
```

`RemoteZero_SelfEvolution.sh` and `RemoteZero_CompositeSelfEvolution.sh` default to `flash_attn`; replace `--attn_impl flash_attn` with `--attn_impl sdpa` if FlashAttention is unavailable.

## Data preparation

The paper uses:

- **EarthReason** for implicit geospatial reasoning.
- **DIOR-RSVG** for visual grounding.
- **RRSIS-D** for referring expression segmentation.

For training, prepare the EarthReason/RemoteZero JSON files and make sure every image path is readable by both the training process and the verifier service. The reward plugin recognizes common image fields such as `raw_image`, `image_path`, `img_path`, `image`, and `images`, and common query fields such as `query`, `prompt`, `text`, `instruction`, and `question`.

The model output should follow this structure:

```text
<think>Reason about the query and the image.</think>
<answer>[[x1, y1, x2, y2]]</answer>
```

`<thinking>...</thinking>` is also accepted. Coordinates are normalized to `[0, 1000]`; `[]` can be used when no candidate box is predicted. The parser also accepts a single box written as `[x1, y1, x2, y2]`.

## Quick start

### 1. Start the verifier

Run the verifier on a GPU that is not used by the policy trainer. `server.py` listens on port `8000`.

```shell
MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct \
CUDA_VISIBLE_DEVICES=0 \
python server.py
```

`MODEL_PATH` may point to a base model or a merged checkpoint compatible with the `qwen3_vl` model type. The verifier returns a soft score based on the probability of the final `Yes` decision; the reward plugin falls back to parsing the textual answer when token log-probabilities are unavailable.

### 2. Train the policy

Before running a recipe, edit its environment activation command and the `MODEL_NAME`, `DATA_PATH`, and `OUTPUT_DIR` variables. Also update `CUDA_VISIBLE_DEVICES`, `NPROC_PER_NODE`, and the attention implementation for your hardware.

```shell
# Standard GRPO-based training recipe.
bash RemoteZero_DAPO.sh

# Iterative self-evolution with the previous policy as verifier.
bash RemoteZero_SelfEvolution.sh
```

The paper's main configuration uses Qwen3-VL-8B-Instruct, LoRA, bf16, GRPO, four generations per prompt, and DeepSpeed ZeRO-2. The published experiments use eight GPUs; the included shell files are project-specific experiment configurations and should be adapted before use.

For paper-style self-evolution, use the previous round's merged policy checkpoint in two places: initialize the next policy through `MODEL_NAME`, and load the same checkpoint as the frozen verifier through `MODEL_PATH`. Keep the verifier service fixed for the whole round, then repeat with the newly trained checkpoint.

### 3. Optional composite verifier

The composite variant presents the verifier with the full image and a highlighted padded crop side by side. Start the batch verifier and run the matching training recipe:

```shell
MODEL_PATH=/path/to/Qwen3-VL-8B-Instruct \
CUDA_VISIBLE_DEVICES=0 \
python server_composite.py

# In a second terminal, after editing the paths and GPU settings:
bash RemoteZero_CompositeSelfEvolution.sh
```

Useful options include `REMOTEZERO_COMPOSITE_AREA_WEIGHT`, `REMOTEZERO_COMPOSITE_AREA_THRESHOLD`, `REMOTEZERO_COMPOSITE_CROP_EXPAND_RATIO`, and `REMOTEZERO_COMPOSITE_COORD_MODE`.

## Training trace

Tracing is disabled by default. Enable it to save the policy completion, predicted boxes, overlay image, crops, verifier response, area penalty, and final reward as `trace.jsonl` plus image assets:

```shell
REMOTEZERO_TRACE_ENABLE=1 \
REMOTEZERO_TRACE_DIR=outputs/remotezero_train_trace \
REMOTEZERO_TRACE_SAMPLE_RATE=0.05 \
REMOTEZERO_TRACE_MAX_RECORDS=200 \
bash RemoteZero_SelfEvolution.sh
```

When tracing is enabled and `REMOTEZERO_TRACE_SAMPLE_RATE` is omitted, the standard plugin records every eligible sample. To inspect the saved records:

```shell
python scripts/visualize_remotezero_trace.py \
  --trace-dir outputs/remotezero_train_trace
```

For the composite recipe, use `REMOTEZERO_COMPOSITE_TRACE_ENABLE=1` and set `REMOTEZERO_COMPOSITE_TRACE_DIR` if a separate output directory is desired.

## Results from the paper

RemoteZero is evaluated on EarthReason using `Acc@0.5`, and on downstream spatial prediction tasks using precision/IoU metrics.

| Setting | Result |
| --- | ---: |
| EarthReason, external verifier, test `Acc@0.5` | 65.05% |
| EarthReason, 6th self-evolution round, test `Acc@0.5` | **71.29%** |
| Visual grounding, `Pr@0.5` / `mIoU` | 76.0 / 68.9 |
| Referring segmentation via RemoteZero boxes + SAM2, `Pr@0.5` / `mIoU` | 75.3 / 65.4 |

The final EarthReason result surpasses the strongest supervised baseline in the paper by 3.18 percentage points without using human-provided coordinate labels for policy optimization. On a fixed training set, self-evolution improves test `Acc@0.5` from 63.19% in the first round to 71.29% in the sixth round; expanding the unlabeled query pool continues to provide gains.

The current repository focuses on training, verification, reward computation, and trace inspection. Benchmark-specific evaluation data and scripts are not bundled.

## Acknowledgements

This project is built on [ms-swift](https://github.com/modelscope/ms-swift), [Qwen-VL](https://github.com/QwenLM/Qwen3-VL), GRPO, LoRA, and DeepSpeed. We thank the authors of [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) and the EarthReason benchmark for their contributions to remote sensing visual reasoning.

## Citation

If you find RemoteZero useful, please cite:

```bibtex
@article{yao2026remotezero,
  title   = {RemoteZero: Geospatial Reasoning with Zero Labels},
  author  = {Liang Yao and Fan Liu and Shengxiang Xu and Chuanyi Zhang and Rui Min and Shimin Di and Yuhui Zheng},
  year    = {2026}
}
```

## Contact

For questions or collaboration, please contact [yaoliang@hhu.edu.cn](mailto:yaoliang@hhu.edu.cn).
