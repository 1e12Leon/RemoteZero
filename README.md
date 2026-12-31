<p align="center">
  <a href="https://remotefamily.github.io/RemoteZero.html"><img src="assets/remotezero.svg" width="100%" alt="RemoteZero: Geospatial Reasoning with Zero Labels · AAAI 2027"></a>
</p>

<p align="center">
  <a href="https://multimodality.group/author/%E5%A7%9A%E4%BA%AE/"><b>Liang&nbsp;Yao</b></a><sup>1,2</sup> &nbsp;
  <a href="https://multimodality.group/author/%E5%88%98%E5%87%A1/"><b>Fan&nbsp;Liu</b></a><sup>1,2,✉︎</sup> &nbsp;
  <a href="https://xushengxianggg.github.io/"><b>Shengxiang&nbsp;Xu</b></a><sup>3</sup> &nbsp;
  <a href="https://ai.hhu.edu.cn/2023/0809/c17670a264073/page.htm"><b>Chuanyi&nbsp;Zhang</b></a><sup>1</sup> &nbsp;
  <a href="https://multimodality.group/author/%E9%97%B5%E9%94%90/"><b>Rui&nbsp;Min</b></a><sup>1</sup> &nbsp;
  <a href="https://cs.seu.edu.cn/shimindi/main.htm"><b>Shimin&nbsp;Di</b></a><sup>3</sup> &nbsp;
  <b>Yuhui&nbsp;Zheng</b><sup>4</sup>
</p>

<p align="center">
  <sup>1</sup> Hohai University &nbsp; <sup>2</sup> Key Laboratory of Water Big Data Technology of Ministry of Water Resources<br>
  <sup>3</sup> Southeast University &nbsp; <sup>4</sup> Nanjing University of Posts and Telecommunications<br>
  &nbsp;<sub>✉︎ Corresponding author &nbsp; · &nbsp; <a href="README_CN.md">中文</a></sub>
</p>

<p align="center">
  <a href="https://remotefamily.github.io/RemoteZero.html"><img src="assets/project.svg" alt="Project page" height="36"></a>
  <a href="https://arxiv.org/abs/2605.04451"><img src="assets/paper.svg" alt="Paper" height="36"></a>
  <a href="#results"><img src="assets/results.svg" alt="Results" height="36"></a>
  <a href="#citation"><img src="assets/citation.svg" alt="Citation" height="36"></a>
  <a href="#quick-start"><img src="assets/start.svg" alt="Quick start" height="36"></a>
</p>

![Where could a rescue helicopter land? The verifier accepts the marked helipad in the clearing, yielding a reward of 0.988. Adapted from Figure 5.](assets/helipad.webp)

A rescue team asks where to land a helicopter in a forest. The question never mentions a helipad. To answer it, the model has to connect the team's goal to a small yellow **H** in the clearing.

**RemoteZero** learns to locate regions in satellite images using only images and questions. It reaches **71.29% test Acc&#64;0.5** on EarthReason without using human-annotated boxes or reasoning traces for policy training.

## How does RemoteZero learn without box labels?

![RemoteZero proposes four regions, verifies each padded crop and uses the rewards for GRPO. Each new round uses the previous policy as its frozen verifier.](assets/overview.png)

1. **Propose a region.** For each image and question, the policy samples four answers. Each answer gives a short explanation and one bounding box.
2. **Check the evidence.** A frozen verifier sees the question and a crop with 15% padding on each side. Its probability of answering `Yes` rewards relevant evidence. An area penalty discourages boxes that cover most of the scene.
3. **Learn from the scores.** GRPO compares the four rewards to update the policy. An external verifier scores the initial round. In each of the next six rounds, a frozen copy of the previous policy serves as the verifier.

## Results

On EarthReason, RemoteZero leads the supervised RemoteReasoner by **3.18 percentage points** in test Acc&#64;0.5. A prediction counts as correct when its intersection over union with the target box is at least 0.5.

| EarthReason | Val Acc&#64;0.5 | Test Acc&#64;0.5 | Val gIoU | Test gIoU |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-VL-8B | 43.88 | 48.10 | 41.03 | 44.69 |
| RemoteReasoner | 66.51 | 68.11 | **67.04** | **69.29** |
| RemoteZero (external verifier) | 65.38 | 65.05 | 58.10 | 57.95 |
| **RemoteZero (round 6)** | **69.96** | **71.29** | 61.54 | 61.70 |

The external verifier row uses Qwen2.5-VL-72B. The training script defaults to Qwen3-VL-8B for initialization. See the [verifier settings](docs/usage.md#training-and-self-evolution) to select a model.

### Does self-evolution keep helping?

<p align="center">
  <img src="assets/self-evolution.png" width="48%" alt="On a fixed set of queries, EarthReason test accuracy rises from 63.19% to 71.29% and begins to level off.">
  <img src="assets/continual.png" width="48%" alt="With twice as many training queries at each stage, both verifier scores and test accuracy keep rising.">
</p>

With a fixed training set (left), test Acc&#64;0.5 rises from **63.19% to 71.29%** over six rounds. The last round adds 0.52 points. In a separate study (right), doubling the query pool at each stage keeps both verification scores and test accuracy climbing.

<details>
<summary><b>Visual grounding and referring segmentation</b></summary>

| Dataset | Task | Pr&#64;0.5 | mIoU |
| :--- | :--- | ---: | ---: |
| DIOR-RSVG | Visual grounding | 76.0 | 68.9 |
| RRSIS-D | Referring segmentation with SAM2 | 75.3 | 65.4 |

For segmentation, the predicted box prompts a frozen SAM2 model on the original image.

</details>

## Quick start

Preview the full training schedule on a CPU. This command prints the launch plan without reading the dataset or downloading model weights.

```bash
git clone https://github.com/1e12Leon/RemoteZero.git
cd RemoteZero
python3 -m pip install Pillow requests
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl --dry-run \
    --policy-devices 0,1,2,3,4,5,6,7
```

For training, [install the GPU dependencies](docs/usage.md#installation) and prepare `data/train.jsonl` with one image and question per line. Image paths resolve relative to the file. The default eight-GPU setup needs at least 12 records.

```json
{"image_path":"images/001.jpg","query":"Where could a rescue helicopter land?"}
```

```bash
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl --output-dir outputs/remotezero
```

The final model is saved to `outputs/remotezero/round-6/merged`. The [training guide](docs/usage.md) covers [resuming a run](docs/usage.md#training-and-self-evolution), [reward settings](docs/usage.md#reward), [evaluation](docs/usage.md#evaluation) and [diagnostics](docs/usage.md#diagnostics).

The paper reports the scores above. This repository includes code and CPU tests. You will need to supply the data and model weights.

## Citation

```bibtex
@inproceedings{yao2027remotezero,
  title     = {RemoteZero: Geospatial Reasoning with Zero Labels},
  author    = {Liang Yao and Fan Liu and Shengxiang Xu and Chuanyi Zhang and Rui Min and Shimin Di and Yuhui Zheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

RemoteZero builds on [ms-swift](https://github.com/modelscope/ms-swift), [Qwen-VL](https://github.com/QwenLM/Qwen3-VL), GRPO and LoRA. We thank the authors of [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) and EarthReason.

Contact [Liang Yao](mailto:yaoliang@hhu.edu.cn) for questions about the project.

For alternative training recipes, see [Other attempts](https://github.com/1e12Leon/RemoteZero/tree/other-attempts).
