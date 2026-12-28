# C2F-DFNet
Coarse-to-Fine Dual-Foundation Network for mixed-granularity UAV land-cover semantic segmentation.
<div align="center">

# C2F-DFNet

### Coarse-to-Fine Dual-Foundation Network for Mixed-Granularity UAV Land-Cover Semantic Segmentation

**Lingzhao Zeng**

College of Resources, Sichuan Agricultural University  
Geographic Information Science

[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
![Task](https://img.shields.io/badge/Task-Semantic%20Segmentation-00897B)
![Classes](https://img.shields.io/badge/Classes-42-7B61FF)
![mIoU](https://img.shields.io/badge/Test%20mIoU-46.93%25-success)

**[🌐 Online Demo](https://inclined-planarian-d8ceia1a86b43-1398035809.tcloudbaseapp.com/) · [📦 Source Code](./GeoSeg-Source.zip) · [📊 Results](#experimental-results) · [🚀 Quick Start](#quick-start)**

</div>

---

## Abstract

Fine-grained land-cover semantic segmentation from high-resolution unmanned aerial vehicle (UAV) imagery remains challenging due to discrepancies in semantic granularity, heterogeneous annotations, severe class imbalance, and the difficulty of preserving spatial boundaries.

We present **C2F-DFNet**, a coarse-to-fine dual-foundation network that transfers knowledge from the seven-class LoveDA benchmark to a fine-grained UAV land-use classification system comprising 42 secondary categories.

The proposed framework integrates the global semantic representation of **DINOv3 ViT-L/16** with the multi-scale spatial representation of **SegFormer-B4**. A hierarchical supervision mechanism exploits both coarse and fine annotations, while sibling-preserving parent calibration maintains relative probabilities among subclasses.

Experiments on 7,201 UAV images collected across eight regions achieve a secondary-level mIoU of **46.93%**, a primary-level mIoU of **62.83%**, and a pixel accuracy of **67.16%** on the held-out test set.

---

## Highlights

- **Dual-Foundation Collaborative Transfer**  
  Integrates global semantic representations and multi-scale local features through heterogeneous encoders with independent input normalization.

- **Cross-Granularity Semantic Initialization**  
  Transfers classification knowledge from seven source categories to 42 fine-grained target categories through a semantic mapping matrix.

- **Mixed-Granularity Hierarchical Supervision**  
  Jointly exploits coarse and fine annotations through marginal likelihood optimization and hierarchical probability calibration.

- **Progressive Fine-Tuning and Long-Tail Optimization**  
  Combines progressive backbone unfreezing, layer-wise learning rate decay, and adaptive sampling for difficult categories.

---

## Overall Architecture

C2F-DFNet consists of two heterogeneous encoders, a multi-scale context decoder, a gated detail fusion module, and a hierarchical calibration mechanism.

```mermaid
flowchart TD
    A[UAV RGB Image] --> B[Dual-Domain Normalization]

    B --> C[DINOv3 ViT-L/16]
    B --> D[SegFormer MiT-B4]

    C --> E[Pyramid Pooling Module]
    D --> E

    E --> F[Feature Pyramid Network]
    D --> F

    F --> G[Gated Detail Fusion]
    D --> G

    G --> H[42-Class Fine Prediction]
    D --> I[Semantic Transfer Head]
    I --> H

    E --> J[12-Class Parent Prediction]

    H --> K[Hierarchical Calibration]
    J --> K

    K --> L[Two-View Test-Time Augmentation]
    L --> M[Final Segmentation Map]

    style A fill:#DCEAF7,stroke:#3973AC,color:#000
    style C fill:#CFE8FF,stroke:#2979FF,color:#000
    style D fill:#CCF2E6,stroke:#00897B,color:#000
    style E fill:#FFF1CC,stroke:#E6A700,color:#000
    style F fill:#FFF1CC,stroke:#E6A700,color:#000
    style G fill:#FFE0D6,stroke:#E76F51,color:#000
    style K fill:#E9DEFF,stroke:#805AD5,color:#000
    style M fill:#B9E9D3,stroke:#00875A,color:#000
```

The detailed architecture figure and intermediate feature visualizations are available in the source package and the [interactive demonstration system](https://inclined-planarian-d8ceia1a86b43-1398035809.tcloudbaseapp.com/).

---

## Methodology

### 1. Dual-Domain Heterogeneous Encoders

DINOv3 and SegFormer-B4 are initialized from independently trained LoveDA checkpoints.

Their complementary representations provide both global semantic information and high-resolution spatial details.

| Component | Configuration |
|---|---|
| Semantic encoder | DINOv3 ViT-L/16 |
| Spatial encoder | SegFormer MiT-B4 |
| DINOv3 feature layers | 6, 12, 18, 24 |
| DINOv3 feature dimension | 1024 |
| MiT feature dimensions | 64, 128, 320, 512 |
| Decoder | PPM + FPN + Gated Fusion |
| Fine-grained classes | 42 |
| Supervised parent classes | 12 |
| Total parameters | 377.95 M |

Independent normalization is applied to preserve the input distributions of the two pretrained encoders.

$$
x_{\mathrm{im}} =
x_{\mathrm{sat}}
\frac{\sigma_{\mathrm{sat}}}{\sigma_{\mathrm{im}}}
+
\frac{\mu_{\mathrm{sat}}-\mu_{\mathrm{im}}}
{\sigma_{\mathrm{im}}}
$$

### 2. Cross-Granularity Semantic Projection

To transfer semantic knowledge from LoveDA to the target UAV dataset, we construct a semantic mapping matrix:

$$
\mathbf{M}\in\mathbb{R}^{42\times7}
$$

The target auxiliary classifier is initialized through:

$$
\mathbf{W}_{\mathrm{init}}
=
\mathbf{M}\mathbf{W}_{\mathrm{src}}+\epsilon
$$

where

$$
\epsilon\sim\mathcal{N}(0,0.01^2)
$$

This initialization provides semantic priors for fine-grained categories while allowing subsequent adaptation.

### 3. Multi-Scale Context and Gated Detail Fusion

The Pyramid Pooling Module (PPM) aggregates contextual information at multiple spatial scales using pooling bins of 1, 2, 3, and 6.

The Feature Pyramid Network (FPN) progressively integrates semantic and spatial features.

A learnable spatial gate controls the contribution of high-resolution details:

$$
\mathbf{G}=
\sigma\left(
\mathrm{Conv}_{1\times1}
([\mathbf{F}_{sem},\mathbf{F}_{det}])
\right)
$$

The fused representation is formulated as:

$$
\mathbf{F}_{out}=
[\mathbf{F}_{sem},
\mathbf{F}_{det}\odot\mathbf{G}]
$$

The final fine-grained prediction incorporates the transferred auxiliary branch:

$$
\mathbf{Z}_{fine}=
\mathbf{Z}_{main}+0.35\mathbf{Z}_{aux}
$$

### 4. Mixed-Granularity Hierarchical Supervision

The target dataset contains both primary-level and secondary-level annotations.

For coarse annotations with a unique corresponding subclass, the original label is promoted to its fine-grained counterpart during training.

For ambiguous coarse annotations, we optimize the marginal likelihood over all compatible subclasses:

$$
\mathcal{L}_{coarse}
=
-\frac{1}{|\Omega_c|}
\sum_{i\in\Omega_c}
\log\left(
\sum_{c\in\mathcal{C}(y_i)}
P_{i,c}
\right)
$$

This formulation enables the model to learn from partially labeled pixels without introducing artificial fine-grained labels.

### 5. Sibling-Preserving Parent Calibration

The parent prediction branch provides additional semantic constraints for fine-grained classification.

$$
\widetilde{Z}_{i,c}
=
Z_{i,c}
+
\alpha
\left(
\log P_{parent,\pi(c)}(i)
-
\log\sum_{k\in\mathcal{C}(\pi(c))}P_{i,k}
\right)
$$

where the calibration coefficient is set to:

$$
\alpha=0.20
$$

All subclasses belonging to the same parent category receive an identical logit offset, preserving their relative probabilities at the calibration stage.

---

## Training Strategy

### Progressive Fine-Tuning

We adopt a four-stage training schedule with three DINOv3 unfreezing states.

| Stage | Epochs | Training Strategy | Best Val mIoU |
|:---:|:---:|---|---:|
| I | 1–3 | Frozen DINOv3 | 25.38% |
| II | 4–12 | Unfreeze the last 12 blocks | 42.76% |
| III | 13–26 | Full-parameter fine-tuning | 44.54% |
| IV | 27–32 | Hard-class reinforcement | **44.62%** |

The reported values describe the best validation performance within each successive training stage.

Layer-wise learning rate decay (LLRD) is applied to the DINOv3 backbone:

$$
\mathrm{LR}(\ell)
=
\mathrm{LR}_{top}\cdot0.90^{24-\ell}
$$

Lower layers receive smaller learning rates to retain pretrained representations while higher layers adapt to fine-grained UAV imagery.

### Loss Function

The overall training objective combines six complementary loss terms.

$$
\begin{aligned}
\mathcal{L}_{total} ={}&
\mathcal{L}_{CE}
+0.60\mathcal{L}_{Dice}\\
&+0.65\mathcal{L}_{Lovasz}\\
&+0.25\mathcal{L}_{coarse}\\
&+0.25\mathcal{L}_{parent}\\
&+0.25\mathcal{L}_{aux}
\end{aligned}
$$

| Loss Component | Weight |
|---|---:|
| Fine-grained Cross Entropy | 1.00 |
| Soft Dice Loss | 0.60 |
| Lovász-Softmax Loss | 0.65 |
| Coarse Marginal Likelihood | 0.25 |
| Parent Classification Loss | 0.25 |
| MiT Auxiliary Loss | 0.25 |

---

## Dataset

### Source Dataset

**LoveDA** is used for remote sensing domain adaptation and semantic knowledge transfer.

- Urban and rural remote sensing imagery
- Seven semantic categories
- Independent DINOv3 and SegFormer-B4 training

### Target Dataset

The UAV dataset contains high-resolution aerial imagery with hierarchical land-use annotations collected across eight regions.

| Dataset Statistics | Value |
|---|---:|
| Total images | 7,201 |
| Geographic regions | 8 |
| Atomic location and duplicate groups | 6,931 |
| Training images | 5,040 |
| Validation images | 1,080 |
| Testing images | 1,081 |
| Fine-grained categories | 42 |
| Supervised parent categories | 12 |

The dataset is partitioned using grouped stratified sampling. Identical images, repeated locations, and identified near-duplicate samples are assigned to the same subset to reduce data leakage.

The evaluation measures generalization to held-out images within the pooled regional dataset.

---

## Experimental Results

### Quantitative Evaluation

| Evaluation Protocol | mIoU ↑ | Pixel Accuracy ↑ | Macro F1 ↑ | Parent mIoU ↑ |
|---|---:|---:|---:|---:|
| Validation | 44.62 | 65.96 | 58.49 | 62.71 |
| Validation + TTA | 44.81 | 66.20 | 58.65 | 63.13 |
| **Test + TTA** | **46.93** | **67.16** | **61.66** | **62.83** |

All metrics are reported in percentages.

The best checkpoint was selected at epoch 28 using single-view validation mIoU.

Test-time augmentation (TTA) averages the aligned probability distributions of the original and horizontally flipped images.

The test-set mIoU is calculated over 41 categories with non-empty unions. Category 31 is absent from both ground truth and predictions.

### Selected Per-Class Results

| Category | Test IoU (%) |
|---|---:|
| Higher Education Land | 94.86 |
| Tea Plantation | 83.70 |
| Paddy Field | 73.27 |
| Orchard | 71.76 |
| Railway Land | 68.47 |
| Industrial Land | 62.92 |
| Rural Residential Land | 62.52 |
| Tree-covered Forest | 59.11 |
| Rural Road | 43.03 |
| Other Forest Land | 9.84 |

The complete per-class evaluation results, confusion matrices, and training records are included in the source archive.

---

## Interactive Visualization

### [Launch GeoSeg Online Demo](https://inclined-planarian-d8ceia1a86b43-1398035809.tcloudbaseapp.com/)

GeoSeg provides an interactive visualization platform for exploring the segmentation framework and experimental results.

| Module | Description |
|---|---|
| LoveDA Segmentation | Seven-class remote sensing segmentation |
| UAV Segmentation | Fine-grained 42-class land-use segmentation |
| Model Architecture | Interactive intermediate feature visualization |
| Model Evolution | Architectural developments from V1 to V6 |
| Training Dynamics | Epoch-wise training and validation analysis |
| Performance Evaluation | Interactive class-wise IoU and loss curves |
| Error Analysis | Misclassification and long-tail analysis |
| Future Work | Potential architectural improvements |

---

## Quick Start

### 1. Download the Source Code

Download and extract the source archive.

**[Download GeoSeg-Source.zip](./GeoSeg-Source.zip)**

```bash
unzip GeoSeg-Source.zip
cd GeoSeg
```

### 2. Environment Setup

```bash
conda create -n geoseg python=3.10 -y
conda activate geoseg

pip install -r requirements.txt
```

### 3. Verify Experimental Results

The archived confusion matrices and training records can be verified without downloading model checkpoints.

```bash
python scripts/verify.py
```

### 4. Model Checkpoints

Place the corresponding checkpoints in the following directory.

```text
weights/
├── geoseg_v6.pt
├── loveda_dinov3.pt
├── loveda_segformer_b4.pt
└── SHA256SUMS
```

| Checkpoint | Purpose |
|---|---|
| geoseg_v6.pt | Inference and evaluation |
| loveda_dinov3.pt | DINOv3 transfer initialization |
| loveda_segformer_b4.pt | SegFormer-B4 transfer initialization |

Model checkpoints are distributed separately from the source archive.

### 5. Inference

Run inference on the provided example.

```bash
python predict.py --device cpu
```

Run inference on a custom UAV image.

```bash
python predict.py \
    --image example.jpg \
    --device cuda \
    --tta \
    --output outputs/prediction
```

### 6. Evaluation

Prepare the authorized UAV dataset.

```bash
python scripts/prepare_data.py data.zip
```

Evaluate the trained model.

```bash
python evaluate.py --split val

python evaluate.py --split val --tta

python evaluate.py --split test --tta --plots
```

### 7. Training

Install the training dependencies in a dedicated CUDA environment.

```bash
pip install -r requirements-train.txt

python train.py --smoke-test

python train.py --workers 8
```

---

## Repository Structure

```text
GeoSeg/
├── configs/                 # Model and dataset configurations
├── data/                    # Dataset metadata and split definitions
├── demo/                    # Interactive demonstration guide
├── docs/                    # Architecture and dataset documentation
├── examples/                # Sample images and reference predictions
├── geoseg/
│   ├── model_v6.py          # C2F-DFNet architecture
│   ├── network.py           # DINOv3 backbone
│   ├── s1_mit.py            # SegFormer-B4 encoder
│   ├── data_v6.py           # Dataset and sampling strategy
│   ├── loss_v6.py           # Mixed-granularity loss functions
│   ├── train_v6.py          # Progressive fine-tuning
│   ├── evaluation.py        # Evaluation metrics
│   └── s1_scene.py          # Whole-scene inference
├── pretraining/             # LoveDA training pipelines
├── results/                 # Experimental results
├── scripts/                 # Data preparation and verification
├── third_party/             # Third-party model implementations
├── weights/                 # Checkpoint directory
├── train.py                 # Training entry point
├── evaluate.py              # Evaluation entry point
├── predict.py               # Inference entry point
├── requirements.txt
└── README.md
```

---

## Implementation Details

| Parameter | Configuration |
|---|---|
| Framework | PyTorch 2.8.0 |
| Training GPU | NVIDIA GeForce RTX 5090 D |
| CUDA | 12.8 |
| Training precision | BF16 |
| Training resolution | 576 × 896 |
| Effective batch size | 8 |
| Optimizer | AdamW |
| Training epochs | 32 |
| Best checkpoint | Epoch 28 |
| Random seed | 42 |
| Layer-wise LR decay | 0.90 |
| Parent calibration coefficient | 0.20 |
| Auxiliary residual coefficient | 0.35 |
| Inference strategy | Horizontal Flip TTA |

---

## Limitations and Future Work

Despite the encouraging results, several challenges remain in fine-grained UAV semantic segmentation.

- **Long-tailed recognition** — Improving segmentation performance for underrepresented land-use categories.
- **Hierarchical classification** — Exploring coarse-to-fine conditional classification and hierarchical routing.
- **SegFormer adaptation** — Investigating stage-wise fine-tuning and parameter-efficient adaptation.
- **Joint training** — Exploring curriculum learning across primary and secondary annotations.
- **Cross-region generalization** — Evaluating robustness on geographically unseen regions.
- **Boundary refinement** — Improving the delineation of narrow roads, irrigation channels, and small agricultural facilities.

---

## Acknowledgements

This project builds upon the following research and open-source implementations.

- [DINOv3](https://github.com/facebookresearch/dinov3)
- [SegFormer](https://github.com/NVlabs/SegFormer)
- [LoveDA](https://github.com/Junjue-Wang/LoveDA)
- [PyTorch](https://github.com/pytorch/pytorch)

We gratefully acknowledge the contributions of their respective authors and maintainers.

---

## Data and Model Availability

The source code, experimental records, dataset split definitions, and evaluation scripts are provided for academic reproducibility.

The original UAV imagery and model checkpoints are distributed separately. Access to the complete dataset is subject to applicable data-sharing permissions.

Third-party components retain their respective licenses.

---

<div align="center">

**C2F-DFNet · GeoSeg**

Fine-Grained Remote Sensing Semantic Segmentation

Sichuan Agricultural University · 2026

[Online Demo](https://inclined-planarian-d8ceia1a86b43-1398035809.tcloudbaseapp.com/) | [Download Source Code](./GeoSeg-Source.zip)

</div>
