# Training and evaluating RemoteZero

[RemoteZero](../README.md) · [中文指南](usage_CN.md)

## Installation

Use a clean Linux environment for distributed training. Install matching CUDA builds of PyTorch and torchvision first, for example torch 2.8.0 and torchvision 0.23.0. Then install the [ms-swift 4.3.2](https://pypi.org/project/ms-swift/4.3.2/) training stack and the verifier dependencies.

```bash
git clone https://github.com/1e12Leon/RemoteZero.git
cd RemoteZero
conda create -n remotezero python=3.12 -y
conda activate remotezero
# Install torch and torchvision for your CUDA runtime here.
python -m pip install -r requirements.txt
```

Use a fresh environment if you previously installed an editable copy of the bundled Swift fork. The launcher uses `python3 -m swift.cli.main` from the active environment. Set `PYTHON` if your interpreter has a different name.

## Data

Use a JSON array or a JSONL file with **one image and one user query per record**. Paths are absolute or relative to the dataset file. A training record in `data/train.jsonl` can look like this.

```json
{"images":["images/001.jpg"],"messages":[{"role":"user","content":"<image>Where could an emergency helicopter land?"}]}
```

The launcher also accepts `image_path` and `query`. It writes a clean `queries.jsonl` containing the image path and the user query. It excludes assistant answers, target coordinates, masks and other annotations. Use the training split only. Each eight-device rollout needs 12 distinct dataset entries. The sampler skips the incomplete final group after shuffling. Swift resamples overlong prompts with `truncation_strategy=delete`.

## Training and self-evolution

Preview all seven stages without a dataset, GPU or model download. Only Pillow and requests are needed for this step. The device list describes the planned run, so the preview also works when `CUDA_VISIBLE_DEVICES` is empty.

```bash
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl --dry-run \
    --policy-devices 0,1,2,3,4,5,6,7
```

Start the full run on a single host.

```bash
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl \
    --output-dir outputs/remotezero --policy-devices 0,1,2,3,4,5,6,7
```

- **Round 0** initializes the policy from `Qwen/Qwen3-VL-8B-Instruct` and uses an independent frozen copy as the default external verifier (§4.3). Supply local paths or Hugging Face model IDs with `--model` and `--external-verifier`. To select the 72B verifier associated with 65.05% in Table 4, pass `--external-verifier Qwen/Qwen2.5-VL-72B-Instruct` and allocate sufficient verifier memory.
- **Rounds 1–6** load the preceding merged checkpoint into both the trainable policy and a separate, frozen verifier. The launcher checks the verifier's reported model path before training, stops the service after the round, and merges the final LoRA adapter. The final policy is in `outputs/remotezero/round-6/merged`.
- By default the policy uses `CUDA_VISIBLE_DEVICES` or devices 0–7. The verifier shares the first policy GPU. Reserve enough memory for both models or set `--verifier-devices` to an independent device list. The launcher manages its own loopback server on port 8000. Use `--port` to change it.
- To run only initialization, use `--last-round 0`. To continue after a successful merge, use the same output directory with `--start-round 1 --last-round 6`. Existing round directories are protected from overwrites. Move an incomplete round directory aside before retrying it.
- For the fixed-data study use the same training file throughout. To run a growing pool as in Fig. 4, supply cumulative files of 100, 200, 400, 800, 1600 and 3200 queries in separate invocations with `--start-round k --last-round k` for each corresponding self-evolution round. The exact sampled subsets are unavailable.

| Setting | Value |
| --- | --- |
| Policy optimization | GRPO, LoRA, bf16, DeepSpeed ZeRO-2 |
| Epochs per stage / learning rate | 10 / 5e-6 |
| Per-device batch / gradient accumulation | 6 / 8 |
| Generations per query / temperature | 4 / 0.9 |
| Sequence budget / image pixel cap | 2048 tokens / 802,816 pixels |

Swift treats `max_length` as a prompt limit in GRPO, so the launcher budgets 1536 prompt tokens including the image and 512 completion tokens. It uses LoRA rank 8 and alpha 16 on language linear layers, a frozen vision backbone and projector, and the system instruction in [prompt.txt](../prompt.txt). The token split, LoRA settings and verifier placement are implementation choices.

## Reward

The policy returns a short explanation and a single region.

```text
<think>The marked landing pad is clear of nearby buildings.</think>
<answer>[250,250,750,750]</answer>
```

Coordinates are XYXY in [0, 1000], normalized separately by image width and height. The parser accepts a single flat box or one nested box. The verifier sees only the padded crop and the user query. It returns the probability of the first answer token `Yes` under the full vocabulary softmax.

```text
area = (x2 - x1) * (y2 - y1) / 1_000_000
reward = P(Yes | crop, query) - lambda * max(0, area - tau)
```

Only the original prediction contributes to the penalty. Negative rewards are retained, and there is no additional format bonus. For the example above, a verifier probability of 0.8 gives 0.775 with the defaults.

| Environment variable | Default | Meaning |
| --- | ---: | --- |
| `REMOTEZERO_CROP_EXPAND_RATIO` | 0.15 | Fraction of box width or height added on each side before clipping to image bounds |
| `REMOTEZERO_AREA_WEIGHT` | 0.5 | Penalty coefficient λ |
| `REMOTEZERO_AREA_THRESHOLD` | 0.2 | Area fraction τ |

The coefficient and threshold retain the project defaults. Set the weight to 0 for the verifier-only ablation or the expansion ratio to 0 for strict cropping. The paper defines the reward for one valid region. This implementation assigns invalid, empty, multiple or unsupported predictions the lower bound `-lambda * (1 - tau)`, normally −0.4. Crops with aspect ratio above 200 are unsupported. Missing input data and verifier errors stop training.

## Evaluation

For EarthReason and DIOR-RSVG add a single normalized `bbox` array to each evaluation record. For RRSIS-D supply a `mask` path and a SAM2 checkpoint compatible with Transformers. Only the image and query enter the policy. SAM2 sees the original unpadded prediction, with no segmentation fine-tuning.

```bash
python scripts/evaluate.py --dataset data/test.jsonl \
    --model outputs/remotezero/round-6/merged --output outputs/test_predictions.jsonl

python scripts/evaluate.py --dataset data/rrsis.jsonl \
    --model /path/to/grounding/merged --sam2 /path/to/sam2

python scripts/evaluate.py --dataset outputs/test_predictions.jsonl --from-completions
```

The last command scores saved answers on CPU without loading model weights. A minimal JSONL record for `--from-completions` contains the target box and the model output.

```json
{"bbox":[250,250,750,750],"completion":"<answer>[250,250,750,750]</answer>"}
```

Use `--mask-mode` to compare precomputed `predicted_mask` and `mask` files. Binary masks use nonzero foreground and matching dimensions. The evaluator reports the percentage of queries with IoU ≥ 0.5 (Acc&#64;0.5 or Pr&#64;0.5) and mean IoU. Invalid predictions stay in the denominator with IoU 0. It does not compute benchmark-specific gIoU.

## Diagnostics

Set `REMOTEZERO_TRACE_ENABLE=1` during training to save `trace.jsonl`, predicted-box overlays, crops, verifier scores and penalties under each training output. Optional settings include `REMOTEZERO_TRACE_SAMPLE_RATE`, `REMOTEZERO_TRACE_MAX_RECORDS` and `REMOTEZERO_TRACE_DIR`.

To score an individual completion outside training, start a separate verifier and then run the trace command in another terminal.

```bash
MODEL_PATH=Qwen/Qwen3-VL-8B-Instruct python server.py
```

```bash
python scripts/visualize_remotezero_trace.py --image data/images/001.jpg \
    --query "Where could an emergency helicopter land?" --skip-infer \
    --completion '<answer>[250,250,750,750]</answer>' --output-dir outputs/trace
```

Run the unit tests with `python -m unittest discover -s tests -v`. The lightweight tests require Pillow and requests. Tests for Torch, FastAPI and SAM2 run when their dependencies are installed. In a training environment, `python -m tests.smoke_cpu` runs two offline GRPO updates, a LoRA merge and inference with a tiny random model and a constrained test vocabulary.
