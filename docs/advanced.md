# Advanced use: training steps, workspaces, single experts and the code layout

## How a system is trained

1. **Folds.** Four leave-one-generator-pair-out folds (A–D) are built from the development data,
   respecting connected components of shared captions and identical audio. Their file hashes are
   checked against `configs/folds.json`.
2. **Experts.** Each expert is trained on the full training set and on each fold's training set.
   Neural experts keep the checkpoint with the best validation SRCC (early stopping); validation is
   never used to report results.
3. **Gating module.** The fold models score the Train rows they did not see (OOF bank). q and T are
   searched with Optuna on this bank (`--gate search`, the default) or taken from
   `configs/models/<model>.json` (`--gate published`), and the gate is refitted on the whole bank.
   A workspace keeps the mode it started with.
4. **Teacher (DistSA-MoE, DistQwen3, SA-MoE (w/ DistQwen3)).** SA-MoE's gate, refitted per fold, gives
   the cross-fitted Train teacher, and the external pairs get the teacher score of the same scope.
   Only the three ALM experts become students.
5. **Outputs.** The full-Train experts score test / evaluation, the gate combines them, and the
   scores are rounded to 2 decimals.

Stages are skipped when their outputs exist, and neural training resumes from `latest.pt`.

## Workspaces

| Folder | Commands | Experts |
| --- | --- | --- |
| `work/release/` | `prepare`, `infer` | Released checkpoints; M2D-CLAP trained here |
| `work/scratch/` | `train`, `train_expert` | All trained here |

The two never share predictions, gates or teachers. `--work <folder>` uses another folder; its
`workspace.json` (written on first use) records the paths and can be edited to point at data elsewhere.

An expert is stored in the folder of the system that trains it: DistSA-MoE reuses SA-MoE's M2D-CLAP,
FineLAP and KRR, and SA-MoE (w/ DistQwen3) reuses SA-MoE's experts and DistSA-MoE's Qwen3-Omni student
(`reuse` in `configs/models/<model>.json`). A reused expert is trained and scored once.

```text
work/scratch/                          (work/release/ is the same, without folds and teacher)
├── workspace.json
├── folds/<A-D>/meta_data/             fold metadata
├── features/<encoder>/<split>.pt      KRR features
├── <model>/                           sa-moe | distsa-moe | sa-moe-dq (| distqwen3: outputs only)
│   ├── experts/<expert>/<scope>/      training run (best_model.pt) or krr.pt, for the experts it owns
│   ├── predictions/<expert>/<scope>/<role>.csv
│   ├── bank.csv                       OOF bank (scratch)
│   ├── gate/gate.json, gate/search/   gating module and its q/T search (scratch)
│   └── outputs/<set>.csv, <set>.metrics.json, outputs/<expert>/<set>.csv (one expert)
├── sa-moe/teacher/                    train_teacher.csv, gate_<A-D>.json, external_teacher_<scope>.csv
└── queries/                           pairs given to XACLEModel.predict (release)
```

`<set>` is `test`, `evaluation`, or `query-<hash>` for the Python API. `<set>.metrics.json` (test only)
reports SRCC, LCC, Kendall's tau and MSE for the system and each expert, and SRCC per generator.

## One expert

```bash
python scripts/train_expert.py --model sa-moe --expert qwen3 --scope full   # or A, B, C, D
python scripts/train_expert.py --model distsa-moe --expert qwen3            # a student (builds the teacher first)
python scripts/train_expert.py --model sa-moe --expert m2d --limit 16       # smoke run
python scripts/train.py --model distqwen3                                   # DistQwen3: the full-Train student only
```

Experts: `aurola`, `af3`, `qwen3`, `m2d`, `finelap`, `krr`. A smoke run (`--limit N`) trains on the
first N rows in a separate folder (`<scope>-smoke<N>`) and may run on CPU. Students of `distsa-moe`
first build the SA-MoE teacher, which needs every SA-MoE expert on every fold and the external pool.
Recipes (learning rate, LoRA rank, epochs, prompt, …) are in `configs/experts/<expert>.json`.

## Code layout

| Path | Role |
| --- | --- |
| `scripts/*.py` | Entry points (`check`, `prepare`, `infer`, `train`, `train_expert`, `build_external_pool`) |
| `scripts/download_pretrained.sh` | Pretrained models and `portable_m2d.py` at pinned revisions |
| `src/sa_moe/api.py` | Python API (`XACLEModel`) |
| `src/sa_moe/__main__.py` | Command line behind the scripts |
| `src/sa_moe/pipeline.py` | `train`, `prepare`, `infer` |
| `src/sa_moe/mixture.py` | OOF bank, gate fitting and q/T search, scores of a set, distillation teacher |
| `src/sa_moe/gate.py` | Score-adaptive gating module (calibration, preliminary score, gating coefficient, Optuna search) |
| `src/sa_moe/experts.py` | Train one expert / score one set with it |
| `src/sa_moe/train.py` | Training loop and SPO loss |
| `src/sa_moe/models/` | M2D-CLAP, FineLAP and ALM experts |
| `src/sa_moe/krr.py` | KRR features and fit |
| `src/sa_moe/data.py` | Metadata, audio, SPO targets, teacher mixing |
| `src/sa_moe/folds.py` | Leave-one-generator-pair-out folds |
| `src/sa_moe/external.py` | External pool: fetch the pinned sources, build it deterministically, verify its digests |
| `src/sa_moe/workspace.py` | Model IDs, expert owners, paths, configs, released files |
| `src/sa_moe/assets.py` | `check`: SHA-256 of downloads |
| `configs/models/` | The three gated systems: experts, reuse, students, teacher, gate q/T |
| `configs/experts/` | Expert recipes |
| `configs/external_pool.json` | Pinned source versions and digests of the external pool |
| `configs/` | Pins of pretrained and released files, folds |
