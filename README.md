<div align="center">

# ♛ Chess Attention

### A Plug-and-Play Directional and Diagonal Attention Module for Deep Neural Networks

*Submitted to VISAPP 2027*

[![Paper](https://img.shields.io/badge/Paper-VISAPP%202027-blue)](#citation)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A51.10-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

<img src="assets/receptive_field_pattern.png" width="720" alt="Rook, Queen and combined Chess Attention receptive patterns">

*(i) **Rook** looks along the row and column, (ii) **Queen** looks along both diagonals, (iii) together they cover all eight directions a chess queen can move.*

</div>

---

## 📖 Overview

Channel and spatial attention modules work very well for histopathology image analysis. However, most of them ignore the **directional and diagonal geometric structures** that are typical of H&E-stained tissue, such as elongated nuclear boundaries, gland lumina and diagonally oriented stromal fibers.

- **Channel-only** methods (SE, ECA) discard positional information entirely.
- **Isotropic spatial** modules (CBAM) encode position but not orientation.
- **Pixel-wise Self-Attention** can represent orientation, but its quadratic cost makes it impractical at every stage of a deep network.

**Chess Attention** embeds an explicit directional and diagonal prior into spatial attention. Inspired by how chess pieces move, it splits spatial context extraction into two complementary depthwise-convolutional branches:

| Branch | Chess analogy | What it sees | Kernels |
|---|---|---|---|
| ♜ **Rook** | Horizontal & vertical moves | The pixel's row and column | Depthwise `1×7` and `7×1` |
| ♛ **Queen** | Diagonal moves | The main and anti-diagonals | Depthwise `3×3`, initialized as `I₃` and `J₃` |

The two branches are gated independently, then fused. Together they span a queen's full eight-direction range **without any quadratic term in the spatial dimension**.

## ✨ Key Features

- 🔌 **Plug-and-play:** input and output are both `C × H × W`, so it drops into any stage of any CNN without changing tensor shapes.
- 🧭 **Explicit geometric inductive bias:** horizontal/vertical (Rook) + diagonal (Queen) coverage that none of SE, CBAM, ECA, Self-Attention or Coordinate Attention provides alone.
- 🎯 **Fixed-then-learnable diagonal prior:** Queen kernels start as the trace / anti-trace of local patches and stay fully trainable.
- ⚡ **Lightweight:** linear in spatial size; negligible overhead compared with pixel-wise self-attention.
- 🧪 **Validated on 10 backbones:** 5 classification and 5 segmentation architectures, across 4 H&E datasets.

---

## 🏗️ Architecture

### Overall module

<div align="center">
<img src="assets/chess_attention_overview.png" width="720" alt="Chess Attention block diagram">
</div>

The input feature map `X ∈ ℝ^(C×H×W)` passes through the Rook and Queen branches in parallel, producing `F_R` and `F_Q`. These are fused and projected through a `1×1` convolution, Batch Normalization and ReLU to give the output `Y`.

### Rook and Queen branches

<div align="center">
<img src="assets/rook_queen_branches.png" width="820" alt="Rook branch (a) and Queen branch (b)">
</div>

Both branches follow the same pattern: two directional depthwise filters → concatenation → `1×1` conv → BN → sigmoid → spatial gate, which is multiplied element-wise with the branch input.

### Equations

**Rook branch (row & column context)**

```
H_R = DWConv_1×7(X)          V_R = DWConv_7×1(X)
A_R = σ( BN( Conv_1×1( Concat(H_R, V_R) ) ) )
F_R = X ⊙ A_R
```

**Queen branch (diagonal context)**

```
D_1 = DWConv_3×3,↘(X; K_d1)   with K_d1 initialized to I₃  (main diagonal)
D_2 = DWConv_3×3,↙(X; K_d2)   with K_d2 initialized to J₃  (anti-diagonal)
A_Q = σ( BN( Conv_1×1( Concat(D_1, D_2) ) ) )
F_Q = X ⊙ A_Q
```

At initialization, the Queen filters compute the trace and anti-trace of each 3×3 patch `P`:
`d₁ = tr(P) = ⟨I₃, P⟩_F` and `d₂ = Σᵢ P_{i,4−i} = ⟨J₃, P⟩_F`.

**Fusion**

```
Y = ReLU( BN( Conv_1×1( F_R + F_Q ) ) )
```

> **Note:** there is no outer residual connection. Identity information is kept only through the multiplicative gates inside each branch (`X ⊙ A_R`, `X ⊙ A_Q`).

<details>
<summary><b>Matrix view of the Rook branch</b></summary>

Sliding the `1×7` filter across a row of width `W` is equivalent to multiplying the row by a banded Toeplitz matrix `T_h ∈ ℝ^(W×W)`:

```
(T_h)_{i,j} = w_{j−i+4}   if |j − i| ≤ 3
            = 0           otherwise
```

A matching `T_v ∈ ℝ^(H×H)` is applied down each column. So Rook only mixes pixels in the same row or column, and never mixes channels until the fusion step.

</details>

### How it differs from existing modules

| Module | Channel attention | Spatial attention | Directional (H/V) | Diagonal | Cost in spatial size |
|---|:---:|:---:|:---:|:---:|:---:|
| SE | ✅ | ❌ | ❌ | ❌ | Linear |
| ECA | ✅ | ❌ | ❌ | ❌ | Linear |
| CBAM | ✅ | ✅ (isotropic 7×7) | ❌ | ❌ | Linear |
| Self-Attention | — | ✅ (global) | implicit | implicit | **Quadratic** |
| Coordinate Attention | ✅ | ✅ (global row/col pooling) | ✅ | ❌ | Linear |
| **Chess Attention** | per-channel gates | ✅ (local, oriented) | ✅ | ✅ | Linear |

Compared with **Coordinate Attention**, Rook uses *local* 1×7 / 7×1 convolutions and gives a full-resolution, per-channel gate rather than a separable gate built from global row/column averages. This helps preserve small structures like nuclei. Compared with **CBAM**, Chess Attention gates each channel separately and restricts support to a cross (13 pixels for Rook) or an X (5 pixels for Queen) instead of a dense 49-pixel window.

---

## 💻 Usage

### Reference implementation (PyTorch)

A minimal implementation following Algorithm 1 of the paper:

```python
import torch
import torch.nn as nn


class RookAttention(nn.Module):
    """Row & column context via depthwise 1x7 and 7x1 convolutions."""

    def __init__(self, channels: int, k: int = 7):
        super().__init__()
        p = k // 2
        self.h = nn.Conv2d(channels, channels, (1, k), padding=(0, p), groups=channels, bias=False)
        self.v = nn.Conv2d(channels, channels, (k, 1), padding=(p, 0), groups=channels, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        a = self.gate(torch.cat([self.h(x), self.v(x)], dim=1))
        return x * a


class QueenAttention(nn.Module):
    """Diagonal context via depthwise 3x3 convs initialized to I3 and J3."""

    def __init__(self, channels: int):
        super().__init__()
        self.d1 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.d2 = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        with torch.no_grad():
            eye = torch.eye(3)                       # main diagonal  (K_d1 = I3)
            anti = torch.flip(eye, dims=[1])         # anti-diagonal  (K_d2 = J3)
            self.d1.weight.copy_(eye.expand(channels, 1, 3, 3))
            self.d2.weight.copy_(anti.expand(channels, 1, 3, 3))
        self.gate = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        a = self.gate(torch.cat([self.d1(x), self.d2(x)], dim=1))
        return x * a


class ChessAttention(nn.Module):
    """Chess Attention: Rook + Queen branches fused by 1x1 conv, BN, ReLU.

    Input and output shape: (B, C, H, W).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.rook = RookAttention(channels)
        self.queen = QueenAttention(channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.fuse(self.rook(x) + self.queen(x))


if __name__ == "__main__":
    x = torch.randn(2, 64, 128, 128)
    y = ChessAttention(64)(x)
    print(y.shape)  # torch.Size([2, 64, 128, 128])
```

### Plugging into a backbone

Insert the module right after the double-convolution (or residual) block at **every stage**: each encoder stage, the bottleneck and each decoder stage.

```python
# Y_stage = ChessAttention(ConvBlock(X_stage))
class EncoderStage(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = DoubleConv(in_ch, out_ch)
        self.attn = ChessAttention(out_ch)

    def forward(self, x):
        return self.attn(self.block(x))
```

For classification backbones, place it after each convolutional stage.

---

## 🧪 Experimental Setup

| Setting | Value |
|---|---|
| Hardware | Kaggle, 2 × NVIDIA Tesla T4 |
| Optimizer | Adam, initial LR `1e-4` |
| LR scheduler | ReduceLROnPlateau on validation loss (patience = 40) |
| Batch size | 8 |
| Epochs | 200 (classification), 100 (segmentation) |
| Seeds | 42, 99, 123 (results are mean ± sample std over 3 runs) |
| Baselines | SE, CBAM, ECA, Self-Attention, Coordinate Attention |

**Backbones**

- **Classification:** MobileNetV2, ResNet-50, DenseNet-121, GoogLeNet, ShuffleNetV2
- **Segmentation:** U-Net, ResUNet, TransUNet, Attention U-Net, V-Net

**Datasets**

| Task | Dataset | Metrics |
|---|---|---|
| Classification | BreakHis (40×) | Accuracy, Precision, Recall, F1 |
| Classification | LBC (liquid-based cytology Pap smear) | Accuracy, Precision, Recall, F1 |
| Segmentation | TNBC | Dice, IoU |
| Segmentation | MoNuSeg | Dice, IoU |

Only the attention module changes between runs; every other architectural detail and hyperparameter stays fixed.

---

## 📊 Results

**Bold** = best mean score per backbone.

### Classification: BreakHis-40×

Chess Attention gets the **best accuracy on all 5 backbones**, with gains of **+2.6** (GoogLeNet) to **+10.3** points (ShuffleNetV2) over the strongest baseline.

| Backbone | SE | CBAM | ECA | Self-Attn | CA | **Chess** |
|---|---|---|---|---|---|---|
| MobileNetV2 | 0.8200 | 0.8717 | 0.7883 | 0.8525 | 0.8100 | **0.8983** |
| ResNet-50 | 0.8367 | 0.8383 | 0.8125 | 0.8083 | 0.8242 | **0.8667** |
| DenseNet-121 | 0.7808 | 0.7842 | 0.7958 | 0.8500 | 0.8508 | **0.9050** |
| GoogLeNet | 0.6708 | 0.7717 | 0.6683 | 0.7458 | 0.7392 | **0.7975** |
| ShuffleNetV2 | 0.6758 | 0.7783 | 0.7442 | 0.7658 | 0.7008 | **0.8808** |

<sub>Accuracy, mean over 3 seeds. Chess std ≤ 0.005.</sub>

### Classification: LBC

Baselines are already above 0.92 here. Chess Attention is **best on 3 of 5 backbones** and second on the other two, within one standard deviation.

| Backbone | SE | CBAM | ECA | Self-Attn | CA | **Chess** |
|---|---|---|---|---|---|---|
| MobileNetV2 | 0.9655 | 0.9810 | 0.9603 | 0.9482 | 0.9464 | **0.9852** |
| ResNet-50 | 0.9655 | **0.9827** | 0.9585 | 0.9585 | 0.9689 | 0.9810 |
| DenseNet-121 | 0.9585 | 0.9689 | 0.9672 | 0.9758 | 0.9603 | **0.9889** |
| GoogLeNet | 0.9309 | 0.9482 | 0.9344 | 0.9551 | **0.9620** | 0.9568 |
| ShuffleNetV2 | 0.9274 | 0.9551 | 0.9309 | 0.9551 | 0.9586 | **0.9706** |

<sub>Accuracy, mean over 3 seeds.</sub>

<details>
<summary><b>Full classification results (Accuracy / Precision / Recall / F1, mean ± std)</b></summary>

#### BreakHis-40×

| Backbone | Attention | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| MobileNetV2 | SE | 0.8200±0.0050 | 0.8257±0.0044 | 0.8200±0.0050 | 0.8110±0.0051 |
| | CBAM | 0.8717±0.0038 | 0.8777±0.0033 | 0.8736±0.0056 | 0.8677±0.0037 |
| | ECA | 0.7883±0.0038 | 0.7947±0.0036 | 0.7883±0.0038 | 0.7765±0.0040 |
| | Self-Attn | 0.8525±0.0050 | 0.8618±0.0048 | 0.8525±0.0050 | 0.8483±0.0050 |
| | CA | 0.8100±0.0050 | 0.8118±0.0039 | 0.8100±0.0050 | 0.8008±0.0047 |
| | **Chess** | **0.8983±0.0038** | **0.9032±0.0038** | **0.8983±0.0038** | **0.8960±0.0037** |
| ResNet-50 | SE | 0.8367±0.0038 | 0.8377±0.0037 | 0.8367±0.0038 | 0.8294±0.0037 |
| | CBAM | 0.8383±0.0038 | 0.8396±0.0046 | 0.8383±0.0038 | 0.8310±0.0042 |
| | ECA | 0.8125±0.0050 | 0.8157±0.0046 | 0.8125±0.0050 | 0.7989±0.0051 |
| | Self-Attn | 0.8083±0.0038 | 0.8142±0.0035 | 0.8083±0.0038 | 0.7992±0.0039 |
| | CA | 0.8242±0.0038 | 0.8247±0.0033 | 0.8242±0.0038 | 0.8102±0.0031 |
| | **Chess** | **0.8667±0.0038** | **0.8722±0.0035** | **0.8667±0.0038** | **0.8613±0.0039** |
| DenseNet-121 | SE | 0.7808±0.0038 | 0.8036±0.0028 | 0.7808±0.0038 | 0.7713±0.0036 |
| | CBAM | 0.7842±0.0038 | 0.8061±0.0025 | 0.7842±0.0038 | 0.7746±0.0039 |
| | ECA | 0.7958±0.0038 | 0.8153±0.0030 | 0.7958±0.0038 | 0.7861±0.0039 |
| | Self-Attn | 0.8500±0.0050 | 0.8637±0.0046 | 0.8500±0.0050 | 0.8464±0.0051 |
| | CA | 0.8508±0.0038 | 0.8676±0.0033 | 0.8508±0.0038 | 0.8366±0.0044 |
| | **Chess** | **0.9050±0.0025** | **0.9165±0.0017** | **0.9050±0.0025** | **0.9038±0.0023** |
| GoogLeNet | SE | 0.6708±0.0038 | 0.7190±0.0023 | 0.6708±0.0038 | 0.6568±0.0037 |
| | CBAM | 0.7717±0.0038 | 0.7788±0.0033 | 0.7717±0.0038 | 0.7674±0.0040 |
| | ECA | 0.6683±0.0038 | 0.6928±0.0032 | 0.6683±0.0038 | 0.6561±0.0034 |
| | Self-Attn | 0.7458±0.0038 | 0.7710±0.0031 | 0.7458±0.0038 | 0.7450±0.0035 |
| | CA | 0.7392±0.0038 | 0.7648±0.0034 | 0.7392±0.0038 | 0.7245±0.0038 |
| | **Chess** | **0.7975±0.0050** | **0.8132±0.0042** | **0.7975±0.0050** | **0.7938±0.0048** |
| ShuffleNetV2 | SE | 0.6758±0.0038 | 0.6054±0.0065 | 0.6758±0.0038 | 0.6203±0.0048 |
| | CBAM | 0.7783±0.0038 | 0.7931±0.0034 | 0.7783±0.0038 | 0.7636±0.0040 |
| | ECA | 0.7442±0.0038 | 0.7674±0.0035 | 0.7442±0.0038 | 0.7164±0.0037 |
| | Self-Attn | 0.7658±0.0038 | 0.7656±0.0035 | 0.7658±0.0038 | 0.7395±0.0039 |
| | CA | 0.7008±0.0038 | 0.6313±0.0063 | 0.7008±0.0038 | 0.6556±0.0042 |
| | **Chess** | **0.8808±0.0038** | **0.8830±0.0038** | **0.8808±0.0038** | **0.8776±0.0039** |

#### LBC

| Backbone | Attention | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|
| MobileNetV2 | SE | 0.9655±0.0240 | 0.9738±0.0123 | 0.9655±0.0240 | 0.9657±0.0241 |
| | CBAM | 0.9810±0.0060 | 0.9836±0.0024 | 0.9810±0.0060 | 0.9814±0.0055 |
| | ECA | 0.9603±0.0196 | 0.9713±0.0108 | 0.9603±0.0196 | 0.9611±0.0204 |
| | Self-Attn | 0.9482±0.0226 | 0.9684±0.0081 | 0.9482±0.0226 | 0.9496±0.0221 |
| | CA | 0.9464±0.0130 | 0.9634±0.0019 | 0.9464±0.0130 | 0.9479±0.0132 |
| | **Chess** | **0.9852±0.0096** | **0.9877±0.0060** | **0.9852±0.0096** | **0.9855±0.0092** |
| ResNet-50 | SE | 0.9655±0.0196 | 0.9702±0.0127 | 0.9655±0.0196 | 0.9657±0.0195 |
| | CBAM | **0.9827±0.0079** | **0.9836±0.0073** | **0.9827±0.0079** | **0.9827±0.0078** |
| | ECA | 0.9585±0.0137 | 0.9652±0.0084 | 0.9585±0.0137 | 0.9591±0.0139 |
| | Self-Attn | 0.9585±0.0311 | 0.9689±0.0196 | 0.9585±0.0311 | 0.9589±0.0311 |
| | CA | 0.9689±0.0137 | 0.9731±0.0088 | 0.9689±0.0137 | 0.9693±0.0132 |
| | Chess | 0.9810±0.0150 | 0.9831±0.0124 | 0.9810±0.0150 | 0.9811±0.0147 |
| DenseNet-121 | SE | 0.9585±0.0226 | 0.9703±0.0048 | 0.9585±0.0226 | 0.9596±0.0213 |
| | CBAM | 0.9689±0.0090 | 0.9737±0.0001 | 0.9689±0.0090 | 0.9693±0.0078 |
| | ECA | 0.9672±0.0304 | 0.9786±0.0127 | 0.9672±0.0304 | 0.9681±0.0290 |
| | Self-Attn | 0.9758±0.0079 | 0.9779±0.0082 | 0.9758±0.0079 | 0.9762±0.0079 |
| | CA | 0.9603±0.0285 | 0.9724±0.0112 | 0.9603±0.0285 | 0.9609±0.0283 |
| | **Chess** | **0.9889±0.0053** | **0.9901±0.0043** | **0.9889±0.0053** | **0.9891±0.0052** |
| GoogLeNet | SE | 0.9309±0.0059 | 0.9475±0.0069 | 0.9309±0.0059 | 0.9329±0.0063 |
| | CBAM | 0.9482±0.0156 | 0.9589±0.0097 | 0.9482±0.0156 | 0.9491±0.0159 |
| | ECA | 0.9344±0.0079 | 0.9510±0.0039 | 0.9344±0.0079 | 0.9361±0.0081 |
| | Self-Attn | 0.9551±0.0079 | 0.9638±0.0050 | 0.9551±0.0079 | 0.9567±0.0079 |
| | CA | **0.9620±0.0130** | **0.9680±0.0093** | **0.9620±0.0130** | **0.9626±0.0125** |
| | Chess | 0.9568±0.0216 | 0.9645±0.0133 | 0.9568±0.0216 | 0.9571±0.0223 |
| ShuffleNetV2 | SE | 0.9274±0.0373 | 0.9541±0.0114 | 0.9274±0.0373 | 0.9315±0.0350 |
| | CBAM | 0.9551±0.0167 | 0.9676±0.0115 | 0.9551±0.0167 | 0.9575±0.0154 |
| | ECA | 0.9309±0.0441 | 0.9581±0.0202 | 0.9309±0.0441 | 0.9349±0.0417 |
| | Self-Attn | 0.9551±0.0079 | 0.9646±0.0045 | 0.9551±0.0079 | 0.9568±0.0079 |
| | CA | 0.9586±0.0363 | 0.9730±0.0175 | 0.9586±0.0363 | 0.9597±0.0352 |
| | **Chess** | **0.9706±0.0079** | **0.9777±0.0047** | **0.9706±0.0079** | **0.9717±0.0074** |

</details>

### Segmentation: TNBC & MoNuSeg

Chess Attention gets the **best Dice on 4 of 5 backbones on TNBC** (all except TransUNet) and **3 of 5 on MoNuSeg** (U-Net, ResUNet, V-Net).

| Dataset | Model | Metric | SE | CBAM | ECA | Self-Attn | CA | **Chess** |
|---|---|---|---|---|---|---|---|---|
| **TNBC** | U-Net | Dice | 0.8237±0.0046 | 0.8358±0.0044 | 0.8060±0.0099 | 0.8146±0.0031 | 0.8310±0.0042 | **0.8377±0.0036** |
| | | IoU | 0.7004±0.0068 | 0.7180±0.0065 | 0.6753±0.0139 | 0.6874±0.0047 | 0.7109±0.0063 | **0.7208±0.0054** |
| | ResUNet | Dice | 0.8260±0.0044 | 0.8219±0.0041 | 0.8120±0.0101 | 0.8059±0.0017 | 0.8132±0.0012 | **0.8301±0.0025** |
| | | IoU | 0.7036±0.0064 | 0.6977±0.0059 | 0.6839±0.0143 | 0.6752±0.0027 | 0.6854±0.0017 | **0.7096±0.0037** |
| | TransUNet | Dice | **0.8299±0.0047** | 0.8230±0.0035 | 0.8110±0.0199 | 0.8283±0.0054 | 0.8027±0.0014 | 0.8269±0.0019 |
| | | IoU | **0.7093±0.0069** | 0.6993±0.0050 | 0.6828±0.0283 | 0.7069±0.0078 | 0.6707±0.0024 | 0.7049±0.0028 |
| | Attn. U-Net | Dice | 0.8298±0.0039 | 0.8348±0.0044 | 0.8134±0.0085 | 0.8257±0.0042 | 0.8337±0.0044 | **0.8375±0.0034** |
| | | IoU | 0.7092±0.0057 | 0.7164±0.0065 | 0.6857±0.0120 | 0.7033±0.0061 | 0.7149±0.0065 | **0.7206±0.0053** |
| | V-Net | Dice | 0.7703±0.0019 | 0.7803±0.0011 | 0.7769±0.0026 | 0.7732±0.0018 | 0.7860±0.0024 | **0.7929±0.0022** |
| | | IoU | 0.6267±0.0025 | 0.6400±0.0020 | 0.6365±0.0034 | 0.6308±0.0028 | 0.6476±0.0034 | **0.6570±0.0031** |
| **MoNuSeg** | U-Net | Dice | 0.8010±0.0024 | 0.7892±0.0018 | 0.7924±0.0021 | 0.7986±0.0023 | 0.7915±0.0022 | **0.8058±0.0021** |
| | | IoU | 0.6683±0.0037 | 0.6521±0.0029 | 0.6564±0.0032 | 0.6650±0.0036 | 0.6536±0.0019 | **0.6750±0.0033** |
| | ResUNet | Dice | 0.7866±0.0023 | 0.7878±0.0013 | 0.7899±0.0017 | 0.7821±0.0017 | 0.7909±0.0014 | **0.7923±0.0011** |
| | | IoU | 0.6486±0.0036 | 0.6503±0.0025 | 0.6530±0.0028 | 0.6426±0.0029 | 0.6544±0.0024 | **0.6564±0.0020** |
| | TransUNet | Dice | **0.8018±0.0025** | 0.7827±0.0014 | 0.7913±0.0016 | 0.7970±0.0022 | 0.7864±0.0018 | 0.8003±0.0032 |
| | | IoU | **0.6695±0.0038** | 0.6432±0.0021 | 0.6549±0.0027 | 0.6628±0.0033 | 0.6485±0.0032 | 0.6673±0.0045 |
| | Attn. U-Net | Dice | 0.7725±0.0008 | 0.7852±0.0018 | 0.7956±0.0024 | **0.8042±0.0034** | 0.7690±0.0007 | 0.7976±0.0018 |
| | | IoU | 0.6303±0.0025 | 0.6465±0.0027 | 0.6608±0.0036 | **0.6728±0.0049** | 0.6250±0.0015 | 0.6636±0.0028 |
| | V-Net | Dice | 0.7685±0.0022 | 0.7696±0.0011 | 0.7547±0.0013 | 0.7710±0.0016 | 0.7583±0.0011 | **0.7816±0.0022** |
| | | IoU | 0.6243±0.0032 | 0.6257±0.0017 | 0.6062±0.0019 | 0.6276±0.0025 | 0.6108±0.0017 | **0.6417±0.0032** |

---

## 🔍 Qualitative Analysis: Grad-CAM

<div align="center">
<img src="assets/gradcam_comparison.png" width="900" alt="Grad-CAM comparison across attention mechanisms in U-Net">
</div>

Grad-CAM activations along the U-Net pathway (E1–E4, Bottleneck, D4–D1) for six attention mechanisms:

- **Shallow layers (E1–E2)** show similar texture-driven activations for all methods.
- **From E3 to the Bottleneck**, Chess Attention produces compact, high-intensity clusters tightly localized on structurally relevant tissue, and keeps this focus into the early decoder stages (D4–D3).
- **Coordinate Attention and ECA** show more fragmented, multi-hotspot patterns; **Self-Attention** spreads more broadly.
- **SE and CBAM** collapse into largely flat, low-activation maps, indicating weak localization.

This sharper, better-retained focus at the bottleneck matches Chess Attention's stronger quantitative segmentation results.

---

## ⚠️ Limitations

1. **Fixed receptive field:** Rook spans a 7-tap window and Queen a 3×3 diagonal neighborhood, so wider context is built up only across stages (unlike self-attention's single-layer global field).
2. **Channel-width overhead:** cost is dominated by the pointwise `1×1` convolutions, so it gets heavier than SE or ECA at large channel counts (though still far cheaper than pixel-wise self-attention).
3. **Fixed diagonal prior:** the Queen prior is specific to 3×3, 45° kernels and does not cover larger diagonal ranges or other orientations.

## 🚀 Future Work

- Learnable or multi-scale Rook/Queen receptive fields (e.g. dilated branches at {3, 5, 7, 9} taps) to adapt directional range per stage.
- A bottleneck variant that reduces channel width before each gating convolution (as in SE) to cut the dominant overhead.

---

## 📁 Repository Structure

```
Chess-Attention/
├── assets/
│   ├── chess_attention_overview.png
│   ├── rook_queen_branches.png
│   ├── receptive_field_pattern.png
│   └── gradcam_comparison.png
└── README.md
```

---

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{chessattention2027,
  title     = {Chess Attention: A Plug-and-Play Directional and Diagonal Attention Module for Deep Neural Networks},
  author    = {Sayan and Gouranga},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```

## 🙏 Acknowledgements

We thank the creators of the BreakHis, LBC, TNBC and MoNuSeg datasets, and the authors of SE, CBAM, ECA, Self-Attention and Coordinate Attention, whose work this module builds on and compares against.

## 📄 License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
