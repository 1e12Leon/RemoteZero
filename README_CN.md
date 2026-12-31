<p align="center">
  <a href="https://remotefamily.github.io/RemoteZero.html"><img src="assets/remotezero.svg" width="100%" alt="RemoteZero: Geospatial Reasoning with Zero Labels · AAAI 2027"></a>
</p>

<p align="center">
  <a href="https://multimodality.group/author/%E5%A7%9A%E4%BA%AE/"><b>姚亮</b></a><sup>1,2</sup> &nbsp;
  <a href="https://multimodality.group/author/%E5%88%98%E5%87%A1/"><b>刘凡</b></a><sup>1,2,✉︎</sup> &nbsp;
  <a href="https://xushengxianggg.github.io/"><b>徐圣翔</b></a><sup>3</sup> &nbsp;
  <a href="https://ai.hhu.edu.cn/2023/0809/c17670a264073/page.htm"><b>张传一</b></a><sup>1</sup> &nbsp;
  <a href="https://multimodality.group/author/%E9%97%B5%E9%94%90/"><b>闵锐</b></a><sup>1</sup> &nbsp;
  <a href="https://cs.seu.edu.cn/shimindi/main.htm"><b>邸世民</b></a><sup>3</sup> &nbsp;
  <b>郑钰辉</b><sup>4</sup>
</p>

<p align="center">
  <sup>1</sup> Hohai University &nbsp; <sup>2</sup> Key Laboratory of Water Big Data Technology of Ministry of Water Resources<br>
  <sup>3</sup> Southeast University &nbsp; <sup>4</sup> Nanjing University of Posts and Telecommunications<br>
  &nbsp;<sub>✉︎ 通讯作者 &nbsp; · &nbsp; <a href="README.md">English</a></sub>
</p>

<p align="center">
  <a href="https://remotefamily.github.io/RemoteZero.html"><img src="assets/project.svg" alt="项目主页" height="36"></a>
  <a href="https://arxiv.org/abs/2605.04451"><img src="assets/paper.svg" alt="论文" height="36"></a>
  <a href="#实验结果"><img src="assets/results.svg" alt="实验结果" height="36"></a>
  <a href="#引用"><img src="assets/citation.svg" alt="引用" height="36"></a>
  <a href="#快速上手"><img src="assets/start.svg" alt="快速上手" height="36"></a>
</p>

![救援直升机可以在哪里降落？林间空地上的黄色 H 标出了停机坪。验证器给出 Yes，奖励为 0.988。改编自论文图 5。](assets/helipad.webp)

救援队想知道，直升机可以在这片树林的哪里降落？问题里没有出现“停机坪”三个字，模型需要自己把救援需求和林间空地上的黄色 **H** 联系起来。

**RemoteZero** 只用遥感图像和问题来学习定位。训练策略模型时无需人工标注的目标框或推理过程，在 EarthReason 测试集上达到 **71.29% 的 Acc&#64;0.5**。

## 没有标注框，模型如何学习定位？

![RemoteZero 为每个问题生成四个候选答案，验证器为外扩后的裁剪图打分，GRPO 据此更新策略。下一轮用冻结的上一轮策略做验证器。](assets/overview.png)

1. **提出候选区域。** 给定一张图像和一个问题，策略模型采样四个答案。每个答案都包含一段简短的推理和一个目标框。
2. **验证局部证据。** 将预测框向四周各外扩 15%，把裁剪图和问题交给冻结的验证器。验证器回答 `Yes` 的概率越高，奖励就越高。面积惩罚可以抑制过大的预测框。
3. **根据得分更新策略。** GRPO 比较四个候选答案的奖励，更新策略模型。初始阶段由外部验证器打分，随后六轮自进化都用上一轮策略的冻结副本做验证器。

## 实验结果

在 EarthReason 测试集上，RemoteZero 的 Acc&#64;0.5 比有监督方法 RemoteReasoner 高 **3.18 个百分点**。当预测框和标注框的交并比达到 0.5 时，计为一次正确定位。

| EarthReason | 验证集 Acc&#64;0.5 | 测试集 Acc&#64;0.5 | 验证集 gIoU | 测试集 gIoU |
| :--- | ---: | ---: | ---: | ---: |
| Qwen3-VL-8B | 43.88 | 48.10 | 41.03 | 44.69 |
| RemoteReasoner | 66.51 | 68.11 | **67.04** | **69.29** |
| RemoteZero（外部验证器） | 65.38 | 65.05 | 58.10 | 57.95 |
| **RemoteZero（第 6 轮）** | **69.96** | **71.29** | 61.54 | 61.70 |

表中外部验证器为 Qwen2.5-VL-72B。脚本默认在初始阶段使用 Qwen3-VL-8B，切换方式见[训练与自进化](docs/usage_CN.md#训练与自进化)。

### 增加自进化轮次，还能提高准确率吗？

<p align="center">
  <img src="assets/self-evolution.png" width="48%" alt="使用固定训练集时，EarthReason 测试集准确率从 63.19% 升至 71.29%，后期增幅逐渐减小。">
  <img src="assets/continual.png" width="48%" alt="每轮训练问题数翻倍时，验证器得分和测试集准确率都持续提升。">
</p>

固定训练集时（左图），第一轮到第六轮的测试集 Acc&#64;0.5 从 **63.19% 提升到 71.29%**，最后一轮提高了 0.52 个百分点。另一组实验中（右图），每轮把训练问题的总数翻倍，验证器得分和测试集准确率都在后期继续提升。

<details>
<summary><b>视觉定位与指代表达分割</b></summary>

| 数据集 | 任务 | Pr&#64;0.5 | mIoU |
| :--- | :--- | ---: | ---: |
| DIOR-RSVG | 视觉定位 | 76.0 | 68.9 |
| RRSIS-D | 指代表达分割 | 75.3 | 65.4 |

分割任务直接使用预测框作为提示，由冻结的 SAM2 在原图上生成掩码。

</details>

## 快速上手

用 CPU 即可预览完整的训练流程。以下命令只打印启动计划，无需准备数据集或下载模型权重。

```bash
git clone https://github.com/1e12Leon/RemoteZero.git
cd RemoteZero
python3 -m pip install Pillow requests
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl --dry-run \
    --policy-devices 0,1,2,3,4,5,6,7
```

正式训练前，先[安装 GPU 训练依赖](docs/usage_CN.md#安装与快速检查)，再准备 `data/train.jsonl`。每行包含一张图像和一个问题，图像相对路径以数据文件所在目录为准。默认八卡配置至少需要 12 条样本。

```json
{"image_path":"images/001.jpg","query":"Where could a rescue helicopter land?"}
```

```bash
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl --output-dir outputs/remotezero
```

最终模型保存在 `outputs/remotezero/round-6/merged`。[训练与评测指南](docs/usage_CN.md)介绍了如何[从已完成的轮次继续训练](docs/usage_CN.md#训练与自进化)、[调整奖励](docs/usage_CN.md#验证奖励)和[评测与追踪预测结果](docs/usage_CN.md#评测和追踪)。

以上指标来自论文。本仓库提供代码和 CPU 测试，训练数据和模型权重需另行准备。

## 引用

```bibtex
@inproceedings{yao2027remotezero,
  title     = {RemoteZero: Geospatial Reasoning with Zero Labels},
  author    = {Liang Yao and Fan Liu and Shengxiang Xu and Chuanyi Zhang and Rui Min and Shimin Di and Yuhui Zheng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## 致谢

RemoteZero 基于 [ms-swift](https://github.com/modelscope/ms-swift)、[Qwen-VL](https://github.com/QwenLM/Qwen3-VL)、GRPO 和 LoRA 构建。感谢 [RemoteSAM](https://github.com/1e12Leon/RemoteSAM) 和 EarthReason 的作者。

如有问题，请联系[姚亮](mailto:yaoliang@hhu.edu.cn)。更多训练方案见[其他尝试](https://github.com/1e12Leon/RemoteZero/tree/other-attempts)。
