<h1 align="center">C2F-DFNet</h1>

<p align="center"><strong>Coarse-to-Fine Dual-Foundation Network for Mixed-Granularity UAV Land-Cover Semantic Segmentation</strong></p>

<p align="center">
  <strong>Lingzhao Zeng · 曾令钊</strong><br>
  Geographic Information Science · College of Resources · Sichuan Agricultural University
</p>

<p align="center">
  <img src="./badges.svg" width="691" alt="Python 3.10 · PyTorch 2.8 · LoveDA 7 classes · UAV 42 classes · Test mIoU 46.93%">
</p>

<p align="center">
  <a href="https://inclined-planarian-d8ceia1a86b43-1398035809.tcloudbaseapp.com/"><strong>GeoSeg Demo</strong></a> &nbsp;·&nbsp;
  <a href="./C2F-DFNet.zip">Source Code</a> &nbsp;·&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="#project-structure">Project Structure</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="./README.zh-CN.md">中文版</a>
</p>

C2F-DFNet transfers two encoders trained on **7 LoveDA classes** to **42 UAV land-use classes**. The model can learn from a pixel labeled simply as cropland alongside pixels labeled as paddy fields or dry farmland. On 1,081 held-out UAV images, the V6 model achieves **46.93% fine-class mIoU** and **62.83% parent-class mIoU**.

![UAV crop, ground truth and V6 prediction for orchard, forest and rural road](./segmentation.jpg)

*Figure 1. From left to right, RGB input, reference mask and V6 prediction. This 448 × 320 validation crop shows a narrow rural road separating an orchard from woodland. The prediction follows the bend but narrows the road near the upper edge.*

## Architecture

[![V6 dual-encoder architecture, context fusion, gated refinement and hierarchical calibration](./architecture.png)](./architecture.png)

*Figure 2. C2F-DFNet (V6). Panel (a) traces the full prediction path. Panels (b)–(d) detail the context decoder, the spatial gate and the parent-class correction. Click the figure to inspect the full-resolution diagram.*

| Module | Design | Role |
|---|---|---|
| Dual encoders | DINOv3 ViT-L/16 and SegFormer MiT-B4 | Encode scene context and fine spatial detail with separate input normalization. |
| Semantic transfer | A 42 × 7 mapping of LoveDA classifier weights | Initialize related target classes from a common source, then learn their differences. |
| Multi-scale decoder | Pyramid pooling at 1/16, a feature pyramid at 1/8 and gated fusion at 1/4 | Combine field-scale context with local evidence along boundaries. |
| Hierarchical supervision | 12 parent classes and 42 fine classes | Use coarse labels in training and calibrate fine scores within the class hierarchy. |

### Feature maps

[![Validation scene 06410 with labels, prediction, gate weights and intermediate encoder and decoder features](./features.png)](./features.png)

*Figure 3. The same scene through both encoders and the decoder. The diagonal road is visible at several depths. Each response map uses its own intensity scale. Bright regions indicate strong feature responses within that map. Gray areas in the reference lack fine labels.*

### Learning from mixed labels

A coarse label with one possible subclass can be converted to a fine label during training. When multiple subclasses are possible, the loss rewards their combined probability. For example, a cropland label supplies evidence for the group while leaving the choice of crop type open.

```math
\mathcal{L}_{\mathrm{coarse}}=-\frac{1}{|\Omega_c|}\sum_{i\in\Omega_c}\log\left(\sum_{k\in\mathcal{C}(y_i)}P_{i,k}\right)
```

Here, $\Omega_c$ denotes pixels with ambiguous coarse labels and $\mathcal{C}(y_i)$ contains the fine classes compatible with the label at pixel $i$.

### Sibling-preserving parent calibration

Let $q_{i,p}$ be the probability assigned to parent $p$ by the parent head. The fine head supplies a second estimate by summing its child probabilities. The model adjusts each child logit using the difference between these estimates in log space.

```math
\widetilde{Z}_{i,c}=Z_{i,c}+0.20\left(\log q_{i,\pi(c)}-\log\sum_{k\in\mathcal{C}(\pi(c))} P_{i,k}\right)
```

Every child of the same parent receives the same offset. At the calibration step, this preserves the odds between siblings, such as paddy fields and dry farmland.

<details>
<summary><strong>Classifier initialization, feature fusion and loss equations</strong></summary>

The 42-class auxiliary head starts from a weighted combination of the seven LoveDA classifiers. A small perturbation separates subclasses with identical source mappings.

```math
W_{\mathrm{init}}=MW_{\mathrm{src}}+\epsilon,\qquad M\in\mathbb{R}^{42\times7},\qquad\epsilon_{ij}\sim\mathcal{N}(0,0.01^2)
```

Each encoder receives the normalization used during its pretraining.

```math
x_{\mathrm{im}}=x_{\mathrm{sat}}\frac{\sigma_{\mathrm{sat}}}{\sigma_{\mathrm{im}}}+\frac{\mu_{\mathrm{sat}}-\mu_{\mathrm{im}}}{\sigma_{\mathrm{im}}}
```

At quarter resolution, the gate weights detail features $D$ at each location and channel before concatenation with semantic features $S$.

```math
G=\sigma(\mathrm{Conv}_{1\times1}([S,D])),\qquad F=[S,D\odot G]
```

The refinement branch and the transferred auxiliary head contribute to the fine logits.

```math
Z_{\mathrm{fine}}=Z_{\mathrm{refined}}+0.35\,Z_{\mathrm{aux}}
```

Training combines fine-class cross-entropy, Dice and Lovász losses with three auxiliary terms.

```math
\mathcal{L}=\mathcal{L}_{\mathrm{CE}}+0.60\mathcal{L}_{\mathrm{Dice}}+0.65\mathcal{L}_{\mathrm{Lovasz}}+0.25(\mathcal{L}_{\mathrm{coarse}}+\mathcal{L}_{\mathrm{parent}}+\mathcal{L}_{\mathrm{aux}})
```

</details>

## Results

We grouped **7,201 image–mask pairs** from eight regions into **6,931 groups** using image identity, repeated locations and confirmed near-duplicates. Each group belongs to a single split. The split contains 5,040 training images, 1,080 validation images and 1,081 test images. One training image has no usable labels. The evaluation measures performance on held-out images from the pooled regions.

| Split | Inference | Fine mIoU ↑ | Pixel accuracy ↑ | Macro F1 ↑ | Parent mIoU ↑ |
|---|---|---:|---:|---:|---:|
| Validation | Single view | 44.62% | 65.96% | 58.49% | 62.71% |
| Validation | Flip TTA | 44.81% | 66.20% | 58.65% | 63.13% |
| **Test** | **Flip TTA** | **46.93%** | **67.16%** | **61.66%** | **62.83%** |

We selected the epoch 28 exponential moving average (EMA) checkpoint using single-view validation mIoU. Flip TTA averages the original probabilities with horizontally flipped predictions after spatial alignment. Class 31 has an empty union on the test set, so **41 of 42** classes contribute to test mIoU. Parent scores use the fine-label confusion matrix aggregated by parent class.

<details>
<summary><strong>Per-class performance and test confusion matrix</strong></summary>

| Class | IoU | Class | IoU |
|---|---:|---|---:|
| Tea plantation | 83.70% | Railway land | 68.47% |
| Paddy field | 73.27% | Rural road | 43.03% |
| Orchard | 71.76% | Other woodland | 9.84% |

![Test confusion matrix for the 42 fine classes](./confusion.png)

*Figure 4. Rows denote ground truth and columns denote predictions. Of all misclassified fine-label pixels, 58.98% cross a parent-class boundary. The model assigns 10.69% of ground-truth rural-road pixels to urban and village roads.*

</details>

## Training

![Validation metrics and training and validation cross-entropy over 32 epochs](./training.png)

*Figure 5. Validation metrics and cross-entropy over 32 epochs. Vertical lines mark stage changes. The lowest validation cross-entropy and the highest validation mIoU occur at different epochs.*

| Epochs | DINOv3 update policy | Best epoch | Best validation mIoU |
|---|---|---:|---:|
| 1–3 | Freeze all 24 blocks | 3 | 25.38% |
| 4–12 | Unfreeze the last 12 blocks | 12 | 42.76% |
| 13–26 | Fine-tune all 24 blocks | 24 | 44.54% |
| 27–32 | Keep all blocks trainable and increase sampling of difficult classes | 28 | **44.62%** |

The rows track successive stages of a single run. They cannot isolate the effect of unfreezing from the effect of additional training. For trainable DINOv3 blocks, layer-wise learning rate decay gives earlier blocks smaller updates.

```math
\mathrm{LR}(\ell)=\mathrm{LR}_{\mathrm{top}}\cdot 0.90^{24-\ell},\qquad 1\leq\ell\leq24
```

The original run used an RTX 5090 D, PyTorch 2.8.0 with CUDA 12.8, BF16, AdamW, an effective batch size of 8, 576 × 896 inputs and seed 42. The model has 377,945,376 parameters.

## Project structure

The source archive [C2F-DFNet.zip](./C2F-DFNet.zip) contains the following core files. Model weights are distributed separately.

```text
C2F-DFNet/
├── configs/                    # Class hierarchy and model settings
├── data/metadata/              # Split definitions and image records
├── demo/                       # GeoSeg demo guide
├── docs/                       # Architecture and dataset guide
├── examples/                   # UAV sample, mask and reference output
├── figures/                    # Architecture, features and evaluation plots
├── geoseg/                     # Model, loss, training and evaluation
│   ├── model_v6.py             # Dual encoders and gated decoder
│   ├── loss_v6.py              # Mixed-granularity supervision
│   └── train_v6.py             # Progressive fine-tuning
├── pretraining/                # LoveDA training scripts
├── results/                    # Logs and per-class metrics
├── scripts/                    # Data preparation and verification
├── third_party/                # Third-party licenses
├── weights/                    # Checkpoint guide and checksums
├── train.py                    # Train V6
├── predict.py                  # Run inference
├── evaluate.py                 # Evaluate a checkpoint
├── requirements.txt            # Inference dependencies
├── requirements-train.txt      # Training dependencies
└── REPRODUCE.md                # Reproduction guide
```

## Quick start

**Check the reported metrics without a GPU or checkpoint.** Download the [source archive](./C2F-DFNet.zip) and run the following commands with Python 3.10 from the download directory.

```bash
python -m zipfile -e C2F-DFNet.zip .
cd C2F-DFNet
python scripts/verify.py
```

The script checks the split and recomputes metrics from archived confusion matrices. To rerun predictions, obtain the checkpoints separately. The source archive contains a sample crop, labels, reference predictions, experiment records and SHA-256 checksums. Full UAV imagery and weights are distributed separately for authorized use.

| Checkpoint under `weights/` | Purpose |
|---|---|
| `geoseg_v6.pt` | V6 prediction and evaluation, epoch 28 |
| `loveda_dinov3.pt` | Initialize the DINOv3 branch, LoveDA epoch 14 |
| `loveda_segformer_b4.pt` | Initialize the MiT branch, LoveDA epoch 32 |

### Predict a single image

In a fresh Python environment, place `geoseg_v6.pt` under `weights/`. The first prediction uses the included crop. The second command accepts your own image.

```bash
python -m pip install -r requirements.txt
python predict.py --device cpu
python predict.py --image your_image.jpg --tta --output outputs/custom
```

The default output directory is `outputs/predict/`. Use `raw_ids.png` for the original class IDs 13–54 and `comparison.jpg` for visual inspection.

<details>
<summary><strong>Run evaluation and training on the full dataset</strong></summary>

Follow `docs/dataset.md` to prepare the authorized image and mask archive. Replace `data.zip` with its path.

```bash
python scripts/prepare_data.py data.zip
python evaluate.py --split val
python evaluate.py --split val --tta
python evaluate.py --split test --tta --plots
```

For training, use a separate CUDA environment with BF16 support and both LoveDA initialization checkpoints. The original run used approximately 23.5 GiB of peak GPU memory.

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-train.txt
python scripts/prepare_data.py --verify-only
python train.py --smoke-test
python train.py --workers 8
python evaluate.py --split test --tta --checkpoint outputs/train/best.pt
```

</details>

## Code and acknowledgements

The archive contains the model in `geoseg/model_v6.py`, mixed-label losses in `geoseg/loss_v6.py`, the training schedule in `geoseg/train_v6.py` and per-class test scores in `results/test_class_iou.csv`.

This project builds on [DINOv3](https://github.com/facebookresearch/dinov3), [SegFormer](https://github.com/NVlabs/SegFormer), [LoveDA](https://github.com/Junjue-Wang/LoveDA) and [PyTorch](https://pytorch.org/). The original third-party licenses are included in `third_party/`.

