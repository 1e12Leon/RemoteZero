# RemoteZero 论文实现

[English](README.md) · [其他尝试](https://github.com/1e12Leon/RemoteZero/tree/other-attempts)

RemoteZero 根据遥感图像和用户问题定位满足需求的区域。例如，用户询问哪里适合紧急医疗转运，模型需要从图中找到直升机停机坪。策略模型生成一个候选框，冻结的验证模型判断裁剪图能否满足用户需求，GRPO 使用验证分数和面积惩罚更新策略。训练奖励不依赖人工标注框。

`main` 对应论文第 3 节的方法、第 4.1 节的训练配置和表 3 的 15% 外扩设置。原有 SAPO、拼接视图验证器、其他奖励实验以及旧版 Swift 源码保存在 `other-attempts`。仓库不包含训练数据、原始实验日志或论文权重。

## 安装与快速检查

多卡训练建议使用干净的 Linux 环境，先安装与 CUDA 匹配的 PyTorch 和 torchvision，例如 torch 2.8.0 和 torchvision 0.23.0。若安装过仓库旧版的可编辑包，请使用新环境，以免导入旧版 Swift。

```bash
git clone https://github.com/1e12Leon/RemoteZero.git
cd RemoteZero
conda create -n remotezero python=3.12 -y
conda activate remotezero
# 按机器的 CUDA 环境安装 torch 和 torchvision
python -m pip install -r requirements.txt
```

训练入口使用 [ms-swift 4.3.2](https://pypi.org/project/ms-swift/4.3.2/)、Transformers 4.57.6 和 TRL 0.26.2。在已安装依赖的环境中，可先执行以下 CPU 检查。

```bash
python -m unittest discover -s tests -v
python -m tests.smoke_cpu
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl --dry-run
```

单元测试覆盖奖励、异常处理、输入隔离、训练参数、轮次切换和评测。仅安装 Pillow 和 requests 也能运行轻量测试及预览命令，缺少依赖的模型和服务测试会跳过。第二条命令需要完整训练框架，使用随机初始化的微型 Qwen3-VL、合成图像和两个受控候选框，离线检查两步 GRPO、冻结验证器、LoRA 合并和重新推理。第三条命令只打印计划，不读取数据、不启动服务。

## 数据准备

训练文件支持 JSON 数组和 JSONL。每条记录包含一张本地图片和一个用户问题。路径可以是绝对路径，也可以相对于数据文件所在目录。下面是一条训练样本。

```json
{"images":["images/001.jpg"],"messages":[{"role":"user","content":"<image>Where could an emergency helicopter land?"}]}
```

也可以使用 `image_path` 和 `query`。启动器会把图片路径和用户问题写入 `queries.jsonl`，不传入原有助手回答、坐标、掩码等字段。请使用独立训练集。默认八卡每批需要 12 条问题，采样器在每个 epoch 随机打乱后会跳过不足一批的尾部样本。对超过提示长度上限的输入，Swift 按 `truncation_strategy=delete` 重新采样。

## 训练与自进化

```bash
bash RemoteZero_SelfEvolution.sh --dataset data/train.jsonl \
    --output-dir outputs/remotezero --policy-devices 0,1,2,3,4,5,6,7
```

- **第 0 轮**使用外部验证器训练初始策略。默认策略和独立加载的冻结验证器均为 Qwen3-VL-8B-Instruct。可以通过 `--model` 和 `--external-verifier` 指定本地目录或 Hugging Face 模型 ID。表 4 中测试集 65.05% 对应的外部验证器是 `Qwen/Qwen2.5-VL-72B-Instruct`，需要额外考虑显存。
- **第 1 至 6 轮**从同一份上一轮合并权重分别初始化可训练策略和冻结验证器。启动器检查服务返回的模型路径，完成本轮后关闭验证器并合并最后一个 LoRA checkpoint。最终模型保存在 `outputs/remotezero/round-6/merged`。
- 默认策略设备使用 `CUDA_VISIBLE_DEVICES`，未设置时为 0 至 7。验证器默认与策略共用第一张卡。显存不足时可用 `--verifier-devices` 指定独立设备列表。启动器自动管理本机 8000 端口的服务，端口可通过 `--port` 修改。
- 只运行初始化时加 `--last-round 0`。已有第 0 轮合并权重时，保持输出根目录不变，加 `--start-round 1 --last-round 6`。已有轮次目录不会被覆盖，中断后重跑该轮前需先移走未完成的目录。
- 固定数据实验使用同一训练文件。若按图 4 逐轮扩充数据，可分别准备含 100、200、400、800、1600、3200 个问题的累积文件，每次用 `--start-round k --last-round k` 只执行对应的自进化轮次。仓库未提供原实验的抽样清单。

| 设置 | 数值 |
| --- | --- |
| 算法与精度 | GRPO、LoRA、bf16、DeepSpeed ZeRO-2 |
| 每阶段 epoch / 学习率 | 10 / 5e-6 |
| 单卡 batch / 梯度累积 | 6 / 8 |
| 每个问题采样数 / 温度 | 4 / 0.9 |
| 总序列上限 / 图像像素上限 | 2048 / 802816 |

论文未规定序列预算拆分。当前 Swift 在 GRPO 下用 `max_length` 限制提示长度，因此分配 1536 个输入 token（含图像）和 512 个生成 token。LoRA 采用 rank 8、alpha 16，作用于语言模型线性层，冻结视觉骨干和投影层。具体提示词见 [prompt.txt](prompt.txt)。这些参数细分与显卡分配属于实现选择。

## 验证奖励

策略输出简短说明和单个框。横纵坐标分别归一化到 0 至 1000，按左上角、右下角排序。

```text
<think>The marked landing pad is clear of nearby buildings.</think>
<answer>[250,250,750,750]</answer>
```

验证器只看到外扩后的局部图像和用户问题。直接读取首个回答位置在完整词表上的 Yes 概率，不附加格式奖励。按论文式 (7)、(9) 使用原始预测框计算惩罚，并保留负值。

```text
area = (x2 - x1) * (y2 - y1) / 1_000_000
reward = P(Yes | crop, query) - lambda * max(0, area - tau)
```

上例中原始面积占比为 0.25，若验证概率为 0.8，按默认参数得分为 0.775。

| 环境变量 | 默认值 | 作用 |
| --- | ---: | --- |
| `REMOTEZERO_CROP_EXPAND_RATIO` | 0.15 | 每侧按框宽或框高外扩，裁剪时限制在图像边界内 |
| `REMOTEZERO_AREA_WEIGHT` | 0.5 | 面积惩罚系数 λ |
| `REMOTEZERO_AREA_THRESHOLD` | 0.2 | 面积阈值 τ |

λ 和 τ 沿用原仓库默认值。将权重设为 0 可做仅验证奖励的消融，将外扩设为 0 可做严格裁剪消融。论文只定义单个有效框的奖励。空框、多框、越界、解析失败或裁剪后长宽比超过 200 的预测统一取理论下界 `-lambda * (1 - tau)`，默认为 −0.4。缺少输入或验证服务异常时中止训练。

## 评测和追踪

EarthReason 和 DIOR-RSVG 的评测记录需增加同一坐标系的单个 `bbox` 数组。RRSIS-D 使用 `mask` 路径。冻结的 SAM2 接收预测框对应的原始像素坐标，不使用外扩框，真值掩码只参与评测。

```bash
python scripts/evaluate.py --dataset data/test.jsonl \
    --model outputs/remotezero/round-6/merged --output outputs/test_predictions.jsonl

python scripts/evaluate.py --dataset data/rrsis.jsonl \
    --model /path/to/grounding/merged --sam2 /path/to/sam2

python scripts/evaluate.py --dataset outputs/test_predictions.jsonl --from-completions
```

已有预测掩码时使用 `--mask-mode`，每条记录包括 `mask` 和 `predicted_mask`。两张图应同尺寸，非零值表示前景。脚本按 IoU ≥ 0.5 统计单目标命中率，并计算 mIoU。无效预测按 0 分计入。未对基准专用的 gIoU 作假设。

训练时设置 `REMOTEZERO_TRACE_ENABLE=1`，即可记录原图、预测框、裁剪图、验证分数及面积惩罚。可选 `REMOTEZERO_TRACE_SAMPLE_RATE`、`REMOTEZERO_TRACE_MAX_RECORDS` 和 `REMOTEZERO_TRACE_DIR`。单独验证一个预测时，可在两个终端分别启动验证器和追踪脚本，示例见 [英文说明](README.md#diagnostics)。

| 论文报告的结果 | 指标 | 数值 |
| --- | --- | ---: |
| EarthReason 外部验证器 | Test Acc@0.5 | 65.05% |
| EarthReason 第六轮自进化 | Test Acc@0.5 | **71.29%** |
| DIOR-RSVG 视觉定位 | Pr@0.5 / mIoU | 76.0 / 68.9 |
| RRSIS-D 预测框与 SAM2 | Pr@0.5 / mIoU | 75.3 / 65.4 |

本分支已用 CPU 单元测试和微型模型验证代码流程，未完成正式数据上的八卡训练和论文指标复现。论文作者及引用信息见 [README](README.md#citation)。
