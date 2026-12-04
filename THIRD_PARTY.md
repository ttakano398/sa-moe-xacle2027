# Third-party code, models and data

Nothing listed here is included in this repository; each item is downloaded by the user.

## Code

| Item | Use | Licence |
| --- | --- | --- |
| [XACLE 2027 baseline](https://github.com/XACLE-Challenge/XACLE_2027_baselinemodel) | Data loading, SPO preparation and the training loop are adapted from it; `portable_m2d.py` is downloaded from it into `third_party/` ([commit ac0bb29](https://raw.githubusercontent.com/XACLE-Challenge/XACLE_2027_baselinemodel/ac0bb2997e7deefa0bece9d45b2299aabd6e32b8/models/m2d/vendor/portable_m2d.py)) | MIT |
| [SPO-CLAPScore](https://github.com/ttakano398/SPO-CLAPScore) | Listener screening, standardisation and the SPO loss follow its recipe (itself based on the first XACLE baseline) | MIT (XACLE notice) |
| FineLAP model code (in the Hugging Face snapshot) | Loaded with `trust_remote_code` from the SHA-256-checked local files | MIT |
| [Optuna](https://github.com/optuna/optuna) 4.5.0 | q/T search of the gating module (installed from PyPI, `requirements/main.txt`) | MIT |

## Pretrained models

| Model | Revision | Licence |
| --- | --- | --- |
| [Jazzcharles/AuroLA-rerank-7B](https://huggingface.co/Jazzcharles/AuroLA-rerank-7B) | cc85d3a3 | Not stated on the model card (built on Qwen2.5-Omni); check the terms yourself |
| [nvidia/audio-flamingo-3-hf](https://huggingface.co/nvidia/audio-flamingo-3-hf) | 7d4bae64 | NVIDIA OneWay Noncommercial License |
| [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | 26291f79 | Apache-2.0 |
| [AndreasXi/FineLAP](https://huggingface.co/AndreasXi/FineLAP) | b419aa22 | MIT |
| [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base) | e2da8e2f | MIT |
| [facebook/pe-a-frame-small](https://huggingface.co/facebook/pe-a-frame-small) | e5fc71c1 | Apache-2.0 |
| [M2D-CLAP 2025](https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip) (`m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025`) | v0.5.0 | NTT licence (see the M2D repository); Section 4(b) forbids redistribution, so neither the model nor weights fine-tuned from it are shared |

## Data

| Data | Use | Licence |
| --- | --- | --- |
| XACLE 2027 development / evaluation datasets | Training and evaluation | Obtained from the organisers; not redistributed |
| [Clotho v1](https://zenodo.org/records/3490684) | External pairs for the distilled experts (DistSA-MoE) | Captions: Tampere University notice (experimental, non-commercial use); audio: per-clip Creative Commons licences from Freesound |
| [WavCaps](https://huggingface.co/datasets/cvssp/WavCaps) SoundBible subset (revision 0930ec11) | External pairs for the distilled experts (DistSA-MoE) | Card: CC BY 4.0, academic use only; per-clip SoundBible terms |
| [AudioCaps](https://github.com/cdjkim/audiocaps) caption tables (commit d004db3) | Exclusion check when building the external pool (no effect on version 1, which uses no AudioCaps audio) | MIT (repository) |

This repository contains no audio, caption text or list of external clips. The external pool is rebuilt
from the pinned sources by `scripts/build_external_pool.py`; `configs/external_pool.json` holds only
SHA-256 digests to check it ([docs/external_pool.md](docs/external_pool.md)).

## Released weights

The released checkpoints (Hugging Face; folders `SA-MoE/`, `DistSA-MoE/` and `SA-MoE-DQ/`) contain only
weights trained by us: LoRA adapters and score heads for AuroLA, Audio Flamingo 3 and Qwen3-Omni, LoRA
adapters and the fine-tuned global audio projection of FineLAP, the KRR regressor (standardised Train
features and coefficients; no encoder weights) and the gating modules (`gate.json`). The Audio Flamingo 3
adapters are distributed under the NVIDIA OneWay Noncommercial License; the Qwen3-Omni adapters under
Apache-2.0 with a notice that they were modified (trained LoRA and score head); the rest under
CC BY-NC 4.0. The FineLAP projection is a modified FineLAP weight, so FineLAP's MIT terms also apply to it.
M2D-CLAP weights and fold models are not released.
