<div align="center">

<h1>SA-MoE: Score-Adaptive Mixture of Experts<br>with Knowledge Distillation for the XACLE Challenge 2027</h1>

Official implementation of our submitted systems for the [XACLE Challenge 2027](https://xacle.org/2027/index.html).

[![XACLE 2027](https://img.shields.io/badge/%F0%9F%A5%88%202nd%20Place-XACLE%20Challenge%202027-2F3640?style=flat&labelColor=6E7378)](https://xacle.org/2027/results.html)

<!-- [![Paper](https://img.shields.io/badge/arXiv-Paper-b31b1b.svg)]() -->
[![Technical Report](https://img.shields.io/badge/Technical%20Report-PDF-b31b1b)](https://xacle.org/2027/docs/paper/Takano_UTokyo_Takano_UTokyo.pdf)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-orange)](https://huggingface.co/ttakano398/sa-moe-xacle2027)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

</div>

## Overview

SA-MoE combines six experts with a score-adaptive gating module that adjusts the expert weights
according to a preliminary alignment score. Furthermore, SA-MoE serves as a teacher to improve the
audio-language model (ALM) experts through MoE knowledge distillation with pseudo-labeling of external
audio–text pairs.

<p align="center">
  <img src="docs/figures/overview.png" alt="Overview of SA-MoE" width="640">
</p>

### Submitted systems

| System | Model ID | What it is |
| --- | --- | --- |
| SA-MoE | `sa-moe` | Six experts + gating module |
| DistSA-MoE | `distsa-moe` | Distilled ALM experts + M2D-CLAP, FineLAP, KRR |
| DistQwen3 | `distqwen3` | Distilled Qwen3-Omni alone |
| **SA-MoE (w/ DistQwen3)** | `sa-moe-dq` | SA-MoE with Qwen3-Omni replaced by DistQwen3 (**best**) |

## Results

Evaluation results on the test set of the XACLE development dataset (3,000 pairs).
Dist. denotes MoE knowledge distillation.

| Model | Dist. | SRCC ↑ | LCC ↑ | KTAU ↑ | MSE ↓ |
| --- | :---: | :---: | :---: | :---: | :---: |
| AuroLA | | 0.709 | 0.741 | 0.524 | 2.50 |
| | ✓ | 0.723 | 0.760 | 0.536 | 2.26 |
| Audio Flamingo 3 | | 0.692 | 0.727 | 0.507 | 2.41 |
| | ✓ | 0.727 | 0.764 | 0.539 | 2.31 |
| Qwen3-Omni | | 0.696 | 0.723 | 0.510 | 2.81 |
| | ✓ (**DistQwen3**) | <ins>0.730</ins> | 0.769 | 0.540 | 2.21 |
| M2D-CLAP | | 0.619 | 0.660 | 0.445 | 2.92 |
| FineLAP | | 0.609 | 0.672 | 0.436 | 2.94 |
| KRR | | 0.654 | 0.701 | 0.472 | 2.63 |
| **SA-MoE** | | <ins>0.753</ins> | 0.788 | 0.564 | 2.13 |
| **DistSA-MoE** | ✓ (ALM experts) | <ins>0.750</ins> | 0.788 | 0.560 | 1.99 |
| **SA-MoE (w/ DistQwen3)** | ✓ (Qwen3-Omni) | **<ins>0.756</ins>** | **0.794** | **0.567** | **1.98** |

Retrained models (M2D-CLAP in step 3, or training from scratch) can score slightly differently, depending on the GPU setup.

## Quick start

### 1. Install

Create separate environments for the ALMs and the other models.

```bash
git clone https://github.com/ttakano398/sa-moe-xacle2027.git && cd sa-moe-xacle2027

python -m venv .venv-main && .venv-main/bin/pip install -r requirements/main.txt && .venv-main/bin/pip install -e . --no-deps
python -m venv .venv-alm  && .venv-alm/bin/pip install -r requirements/alm.txt   && .venv-alm/bin/pip install -e . --no-deps
source .venv-main/bin/activate      # run every command below in this environment
```

### 2. Download

Put the XACLE 2027 data (from the challenge organisers) in `data/` ([layout](#directory-layout)). Then:

```bash
bash scripts/download_pretrained.sh                                  # base models + M2D code (THIRD_PARTY.md)
hf download ttakano398/sa-moe-xacle2027 --local-dir checkpoints      # released checkpoints
python scripts/check.py                                              # check every file (SHA-256)
```

### 3. Train M2D-CLAP once

M2D-CLAP cannot be redistributed under its licence, so this step retrains it with the same recipe.
All systems except DistQwen3 need it.

```bash
python scripts/prepare.py
```

### 4. Run inference

```bash
python scripts/infer.py --model sa-moe-dq                # best system: test (+ evaluation if present)
python scripts/infer.py --model distqwen3                # single model, step 3 not needed
python scripts/infer.py --model sa-moe --expert af3      # one expert of a system
```

Outputs: `work/release/<model>/outputs/{test,evaluation}.csv` (2 decimals) and `test.metrics.json`.

From Python, for your own audio–caption pairs:

```python
from sa_moe import XACLEModel

model = XACLEModel.from_pretrained("sa-moe-dq")
scores = model.predict(["dog.wav", "rain.wav"], ["A dog barks twice", "Rain falls on a tin roof"])
```

<details>
<summary><b>GPU memory</b></summary>

| System / expert | Inference | M2D-CLAP training (step 3) | Training from scratch |
| --- | :---: | :---: | :---: |
| SA-MoE, DistSA-MoE, SA-MoE (w/ DistQwen3) | 80 GB | 24 GB | 80 GB |
| DistQwen3, Qwen3-Omni (`qwen3`) | 80 GB | – | 80 GB |
| AuroLA (`aurola`), Audio Flamingo 3 (`af3`) | 24 GB | – | 48 GB |
| M2D-CLAP (`m2d`) | 16 GB | 24 GB | 24 GB |
| FineLAP (`finelap`), KRR (`krr`) | 16 GB | – | 24 GB |

A system needs only as much memory as its largest expert.

</details>

<details>
<summary><b>Released files</b></summary>

[ttakano398/sa-moe-xacle2027](https://huggingface.co/ttakano398/sa-moe-xacle2027) holds three folders.
Each expert file is stored once, in the folder of the system that trained it.

| System | Folders it reads | Needs step 3 |
| --- | --- | :---: |
| SA-MoE | `SA-MoE/` | ✓ |
| DistSA-MoE | `DistSA-MoE/` (gate, AuroLA, AF3, Qwen3-Omni), `SA-MoE/` (FineLAP, KRR) | ✓ |
| DistQwen3 | `DistSA-MoE/qwen3.safetensors` | |
| SA-MoE (w/ DistQwen3) | `SA-MoE-DQ/` (gate), `SA-MoE/` (all but Qwen3-Omni), `DistSA-MoE/qwen3.safetensors` | ✓ |

Each folder holds `gate.json` and the trained expert parts (ALM LoRA + score heads, FineLAP LoRA +
audio projector, KRR regressor). Fold models are not released; inference does not need them.

To download one system only:

```bash
hf download ttakano398/sa-moe-xacle2027 --local-dir checkpoints --include "SA-MoE/*"
hf download ttakano398/sa-moe-xacle2027 --local-dir checkpoints --include "DistSA-MoE/qwen3.safetensors"   # DistQwen3
```

`--without m2d` (Python: `without=("m2d",)`) skips step 3 by rescaling the gate weights,
but only approximates the reported scores.

</details>

<a id="directory-layout"></a>
<details>
<summary><b>Directory layout</b></summary>

All commands run from the repository root.

```text
sa-moe-xacle2027/
├── checkpoints/                                  # released checkpoints (Hugging Face)
├── pretrained/                                   # pretrained models (download_pretrained.sh)
├── third_party/portable_m2d.py                   # M2D code (download_pretrained.sh)
├── data/
│   ├── XACLE_Challenge_2027_development_dataset/ # meta_data/, wav/{train,validation,test}/
│   ├── XACLE2027_evaluation_dataset/             # meta_data/evaluation.csv, wav/evaluation/ (optional)
│   ├── external/                                 # Clotho, WavCaps (distillation only)
│   └── external_pool/                            # built from them (docs/external_pool.md)
├── configs/  docs/  requirements/  scripts/  src/sa_moe/  tests/
└── work/                                         # outputs
```

</details>

## Training from scratch

```bash
python scripts/train.py --model sa-moe
python scripts/train.py --model distsa-moe
python scripts/train.py --model sa-moe-dq
python scripts/train.py --model sa-moe --gate published   # use the published q and T instead of searching
```

The distilled systems need the external pool ([docs/external_pool.md](docs/external_pool.md)).
Stopped runs resume. Outputs go to `work/scratch/`.

Single experts, workspaces and the code layout: [docs/advanced.md](docs/advanced.md).

## License

- Code: MIT ([LICENSE](LICENSE)). Parts derive from the XACLE 2027 baseline (MIT).
- Released weights: CC BY-NC 4.0, except the Audio Flamingo 3 adapters (NVIDIA OneWay Noncommercial
  License) and the Qwen3-Omni adapters (Apache-2.0). FineLAP's MIT terms also apply to the modified
  FineLAP projector. See the model card on Hugging Face.
- Pretrained models and datasets keep their own licences: [THIRD_PARTY.md](THIRD_PARTY.md).

## News

- **2026-12-18**: 🥈 Our system **SA-MoE (w/ DistQwen3)** won **2nd place** in the [XACLE Challenge 2027](https://xacle.org/2027/results.html)!

## Citation

TBD
