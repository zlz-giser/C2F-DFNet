# C2F-DFNet

**面向混合粒度无人机影像分割的粗到细双编码器网络**

曾令钊 · 四川农业大学资源学院 · 地理信息科学专业

<p align="center">
  <img src="./badges.svg" width="691" alt="Python 3.10 · PyTorch 2.8 · LoveDA 7 classes · UAV 42 classes · Test mIoU 46.93%">
</p>

[GeoSeg 在线演示](https://inclined-planarian-d8ceia1a86b43-1398035809.tcloudbaseapp.com/) · [下载源码](./C2F-DFNet.zip) · [工程目录](#工程目录) · [English](./README.md)

我们把在 LoveDA 七类任务上训练的两个编码器迁移到无人机影像上，识别 42 个二级地类。即使一部分像素只标注到“耕地”，模型也能利用这些标注，同时学习区分水田、旱地等细类。

![航拍影像、真实标注与预测对比](./segmentation.jpg)

*图 1　从左到右依次为航拍原图、人工标注和模型预测。果园和林地之间的农村道路在弯道处仍然连续，靠近上边缘的位置预测偏窄。*

## 模型架构

[![C2F-DFNet V6 双编码器模型架构图](./architecture.png)](./architecture.png)

*图 2　点击查看高清原图。图 a 给出完整推理流程，图 b 至 d 分别展示上下文解码、空间门控和父类校准。*

| 模块 | 具体作用 |
|---|---|
| 双编码器 | DINOv3 提取整幅影像的语义信息，SegFormer-B4 补充道路、沟渠和地块边缘等局部细节。两路输入各自使用预训练时的归一化参数。 |
| 跨粒度初始化 | 根据地类对应关系，将 LoveDA 的 7 类分类器权重组合成 42 类辅助分类器的初始权重。 |
| 多尺度解码 | 金字塔池化（PPM）在不同范围内汇总周围信息，特征金字塔（FPN）将这些信息与更清晰的特征图融合。空间门控决定每个位置保留多少细节。 |
| 层次监督 | 12 个父类约束 42 个细类。父类信息可以改变不同大类的相对得分，同时保持同一大类内部的概率比例。 |

[![无人机影像在两个编码器和解码器中的特征变化](./features.png)](./features.png)

*图 3　验证样例 UAV_06410 在两个编码器和解码器中的特征图。各图分别调整了亮度范围，颜色反映图内相对响应强度。标注图中的灰色区域缺少细类标注。*

### 混合粒度监督

一个父类只对应一个细类时，训练时可直接使用该细类。若只知道某个像素属于耕地，就把水田、水浇地和旱地的预测概率加起来计算损失。

```math
\mathcal{L}_{\mathrm{coarse}}=-\frac{1}{|\Omega_c|}\sum_{i\in\Omega_c}\log\left(\sum_{k\in\mathcal{C}(y_i)}P_{i,k}\right)
```

### 父类校准

父类分支直接预测大类概率，细类分支也可以把同一大类下的概率相加。两者出现分歧时，模型按 0.20 的系数调整该组所有细类的得分，保留组内排序。

```math
\widetilde{Z}_{i,c}=Z_{i,c}+0.20\left(\log q_{i,\pi(c)}-\log\sum_{k\in\mathcal{C}(\pi(c))} P_{i,k}\right)
```

<details>
<summary>展开查看分类器初始化、双路归一化、门控融合与联合损失</summary>

分类器初始化时加入少量随机扰动，区分初始映射相同的细类。

```math
W_{\mathrm{init}}=MW_{\mathrm{src}}+\epsilon,\qquad M\in\mathbb{R}^{42\times7},\qquad\epsilon_{ij}\sim\mathcal{N}(0,0.01^2)
```

将卫星影像标准化后的输入转换到 SegFormer 需要的数值范围。

```math
x_{\mathrm{im}}=x_{\mathrm{sat}}\frac{\sigma_{\mathrm{sat}}}{\sigma_{\mathrm{im}}}+\frac{\mu_{\mathrm{sat}}-\mu_{\mathrm{im}}}{\sigma_{\mathrm{im}}}
```

在原图四分之一的分辨率上，用门控权重筛选局部细节，再与语义特征拼接。

```math
G=\sigma(\mathrm{Conv}_{1\times1}([S,D])),\qquad F=[S,D\odot G]
```

将辅助分支得分按 0.35 的比例加到主分支得分中。

```math
Z_{\mathrm{fine}}=Z_{\mathrm{refined}}+0.35\,Z_{\mathrm{aux}}
```

训练联合使用细类交叉熵、Dice、Lovász、粗标注、父类和辅助分支六项损失。

```math
\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+0.60\mathcal{L}_{\mathrm{Dice}}+0.65\mathcal{L}_{\mathrm{Lovasz}}+0.25(\mathcal{L}_{\mathrm{coarse}}+\mathcal{L}_{\mathrm{parent}}+\mathcal{L}_{\mathrm{aux}})
```

</details>

## 实验结果

八个地区的 7,201 张影像按同地点和近重复关系归为 6,931 组，再按组划分为训练集 5,040 张、验证集 1,080 张和测试集 1,081 张。训练集中有一张影像没有有效标注。

| 数据集 | 推理方式 | 二级 mIoU | 像素准确率 | 宏平均 F1 | 一级 mIoU |
|---|---|---:|---:|---:|---:|
| 验证集 | 单视角 | 44.62% | 65.96% | 58.49% | 62.71% |
| 验证集 | 双视角 | 44.81% | 66.20% | 58.65% | 63.13% |
| 测试集 | 双视角 | **46.93%** | **67.16%** | **61.66%** | **62.83%** |

按单视角验证集 mIoU 选择第 28 轮 EMA 权重。双视角推理将水平翻转图的预测翻回原方向，再与原图预测逐像素取平均。测试集第 31 类的并集为空，因此 41 类计入二级 mIoU。

![细类测试混淆矩阵](./confusion.png)

*图 4　行表示真实类别，列表示预测类别。全部细类误分像素中，58.98% 跨越了一级地类。茶园 IoU 为 83.70%，农村道路为 43.03%，其他林地为 9.84%。*

## 训练过程

![32 轮验证指标及交叉熵曲线](./training.png)

*图 5　竖线表示训练阶段的切换。表中记录同一次训练的不同阶段，无法单独量化解冻带来的收益。*

| 轮次 | DINOv3 训练方式 | 最佳轮次 | 验证 mIoU |
|---|---|---:|---:|
| 1–3 | 冻结全部 24 个块 | 3 | 25.38% |
| 4–12 | 解冻后 12 个块 | 12 | 42.76% |
| 13–26 | 全量微调 | 24 | 44.54% |
| 27–32 | 保持全量微调，提高难类采样频率 | 28 | **44.62%** |

靠近输入的层使用更小的学习率，以减少对预训练特征的扰动。

```math
\mathrm{LR}(\ell)=\mathrm{LR}_{\mathrm{top}}\cdot 0.90^{24-\ell},\qquad 1\leq\ell\leq24
```

## 工程目录

解压 [C2F-DFNet.zip](./C2F-DFNet.zip) 后的主要文件如下。完整权重另行提供。

```text
C2F-DFNet/
├── configs/                    # 地类层级与模型配置
├── data/metadata/              # 数据划分与影像记录
├── demo/                       # GeoSeg 演示说明
├── docs/                       # 架构图与数据准备说明
├── examples/                   # 航拍样例、标注与参考结果
├── figures/                    # 架构图、特征图和评估图表
├── geoseg/                     # 模型、损失函数、训练与评估
│   ├── model_v6.py             # 双编码器与门控解码器
│   ├── loss_v6.py              # 混合粒度监督
│   └── train_v6.py             # 渐进式微调
├── pretraining/                # LoveDA 训练脚本
├── results/                    # 训练日志与各地类指标
├── scripts/                    # 数据准备与结果校验
├── third_party/                # 第三方许可
├── weights/                    # 权重说明与校验值
├── train.py                    # 训练 V6
├── predict.py                  # 单图预测
├── evaluate.py                 # 模型评估
├── requirements.txt            # 推理依赖
├── requirements-train.txt      # 训练依赖
└── REPRODUCE.md                # 完整复现说明
```

## 快速复现

下载源码包，在下载目录使用 Python 3.10 运行以下命令。校验脚本从已有混淆矩阵重算指标，无需 GPU 和模型权重。

```bash
python -m zipfile -e C2F-DFNet.zip .
cd C2F-DFNet
python scripts/verify.py
```

如需重新推理，请单独获取第 28 轮权重并放入 `weights/geoseg_v6.pt`。以下两条预测命令分别用于自带样例和自选影像。

```bash
python -m pip install -r requirements.txt
python predict.py --device cpu
python predict.py --image your_image.jpg --tta --output outputs/custom
```

<details>
<summary>完整评估与训练命令</summary>

完整无人机数据及权重需单独获取。按 `docs/dataset.md` 准备数据，将 `data.zip` 替换为实际路径。

```bash
python scripts/prepare_data.py data.zip
python evaluate.py --split val
python evaluate.py --split val --tta
python evaluate.py --split test --tta --plots
```

重新训练需要支持 BF16 的 CUDA 环境，并将 `loveda_dinov3.pt` 与 `loveda_segformer_b4.pt` 放到 `weights/` 目录。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-train.txt
python scripts/prepare_data.py --verify-only
python train.py --smoke-test
python train.py --workers 8
python evaluate.py --split test --tta --checkpoint outputs/train/best.pt
```

</details>

