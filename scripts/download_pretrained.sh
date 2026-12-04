#!/usr/bin/env bash
# Download the pretrained models (pinned revisions) and portable_m2d.py into the README layout.
# Run from the repository root with an environment that has the `hf` CLI (huggingface_hub).
set -euo pipefail
cd "$(dirname "$0")/.."

hf download Jazzcharles/AuroLA-rerank-7B --revision cc85d3a3f93568da795dccd8c0d6c67bc3cdb027 --local-dir pretrained/alm/aurola-rerank-7b
hf download nvidia/audio-flamingo-3-hf --revision 7d4bae64ee29878af6504ae6f6bb3e40492838ad --local-dir pretrained/alm/audio-flamingo-3-hf
hf download Qwen/Qwen3-Omni-30B-A3B-Instruct --revision 26291f793822fb6be9555850f06dfe95f2d7e695 --local-dir pretrained/alm/qwen3-omni-30b-a3b-instruct
hf download AndreasXi/FineLAP --revision b419aa22947d29907a5567f21b81bf3b39a40449 --local-dir pretrained/finelap
hf download FacebookAI/roberta-base --revision e2da8e2f811d1448a5b465c236feacd80ffbac7b --local-dir pretrained/finelap_roberta
hf download facebook/pe-a-frame-small --revision e5fc71c1f0be50279f52f292390b589780079e13 --local-dir pretrained/pea_frame_small

# M2D-CLAP 2025 (GitHub release, not on Hugging Face)
if [ ! -f pretrained/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025/checkpoint-30.pth ]; then
  wget -O pretrained/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip https://github.com/nttcslab/m2d/releases/download/v0.5.0/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip
  unzip -o pretrained/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip -d pretrained/ && rm pretrained/m2d_clap_vit_base-80x1001p16x16p16kpBpTI-2025.zip
fi

# portable_m2d.py from the XACLE 2027 baseline
mkdir -p third_party
wget -O third_party/portable_m2d.py https://raw.githubusercontent.com/XACLE-Challenge/XACLE_2027_baselinemodel/ac0bb2997e7deefa0bece9d45b2299aabd6e32b8/models/m2d/vendor/portable_m2d.py

python scripts/check.py
