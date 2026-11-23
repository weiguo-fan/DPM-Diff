# DPM-Diff

**Dual-Granularity Patch-Mamba Diffusion for Temporal Action Segmentation**

DPM-Diff segments precomputed I3D features using overlapping **P8/S4 video patches**, a Patch-Mamba encoder, and **P4/S4 single-class label diffusion** with a parallel bidirectional Mamba–conditional attention decoder. This repository contains the formal parallel models, not the CA-only ablations.

## Models and protocols

| Dataset | Encoder | Selected layers | Parallel decoder | Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| 50Salads | 6 layers, 64 channels | L4 / L6 | 4 layers, 24 channels | SR8, 8-offset fusion, Median30 |
| GTEA | 6 layers, 64 channels | L4 / L6 | 6 layers, 24 channels | SR1, purge3 |
| Breakfast | 8 layers, 256 channels | L4 / L6 / L8 | 8 layers, 128 channels | SR1, Median15 |

All models use DDIM25 with the formal per-video sampling seeds, prediction restoration, and dataset-specific supervision. We select one common epoch across folds using **Avg → F1@50 → earlier epoch**.

## 1. Get the code and all pretrained weights

**Git LFS is required.** The 65 formal inference checkpoints occupy approximately 1.05 GB in total. Git stores LFS pointers; Git LFS downloads the actual model files.

```bash
git lfs install
git clone https://github.com/fanaafan/DPM-Diff.git
cd DPM-Diff
git lfs pull
python verify_archive.py
```

While this repository is private, GitHub authentication with repository access is required. If the folder was cloned without Git LFS, install Git LFS and run `git lfs pull` inside it. An LFS pointer is not a usable PyTorch checkpoint.

There are **25 50Salads, 20 GTEA, and 20 Breakfast** checkpoints for seeds 41–45. See [the model list](trained_models/README.md) for epochs and paths. `trained_models/index.json` records SHA256, configuration, and fold/group metrics. No dataset, feature archive, optimizer state, or training log is included.

## 2. Install the Linux CUDA environment

Reference environment: Linux x86-64, Python 3.10.20, PyTorch 2.1.2+cu121, CUDA Toolkit 12.1, C++11 ABI off, RTX A6000 (`sm_86`). Windows supports repository management; the CUDA execution path is intended for Linux.

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python kernels/install.py
```

The build scripts currently target `sm_86`. Other GPU architectures require reviewing the build flags. `kernels/` contains Selective Scan, causal-conv1d, and the separate FP32 deterministic-backward recipe. See `environment_reference.json` and `kernels/scan_source_identity.json` for reference details.

**Validation status:** source/configuration checks and archived checkpoint identity checks are available. A fresh build of the bundled CUDA extensions and end-to-end execution from that fresh build have not yet been validated. Do not interpret this archive as a claim of verified cross-hardware bitwise training reproducibility.

## 3. Prepare data

Use the feature/annotation packages referenced by the [official DiffAct data instructions](https://github.com/Finspire13/DiffAct#data). Keep the original mapping and cross-validation splits; matching dataset names alone does not establish feature identity. RGB video decoding is not required by these entrypoints.

```text
datasets/
├── 50salads/
│   ├── features/<video>.npy
│   ├── groundTruth/<video>.txt
│   ├── mapping.txt
│   └── splits/{train,test}.splitN.bundle
├── gtea/          # same structure
└── breakfast/     # same structure
```

Features have 2048 channels. Pass the parent `datasets` folder to `--data-root`, not an individual dataset folder. 50Salads has five splits; GTEA and Breakfast have four.

## 4. Evaluate a pretrained model

Run from the repository root. The dataset/seed/split combination resolves the corresponding checkpoint and verifies its SHA256.

```bash
python evaluate.py --dataset 50salads --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python evaluate.py --dataset gtea --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python evaluate.py --dataset breakfast --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
```

Use `--weights PATH` to load an explicitly supplied compatible state dict. To check one video through the same formal DDIM/restoration path, append `--video-index 0`. The original test-list index remains the sampling seed. Generated results go under `runs/eval/seed42/<dataset>/S1/`.

## 5. Train and summarize

```bash
python train.py --dataset 50salads --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python summarize.py --dataset 50salads --seed 42
```

Training initializes from scratch; it does not load the archived pretrained checkpoint. Repeat the training command for each split. Generated files go under `runs/train/seed42/<dataset>/S1/`, with the formal experiment naming retained inside that directory. `--device` selects the physical CUDA GPU.

Without `--logs`, `summarize.py` reports archived common-epoch metrics from the model index. To select the common epoch from new formal training logs, pass the logs in split order:

```bash
python summarize.py --dataset gtea --seed 42 --logs S1.log S2.log S3.log S4.log
```

All folds must contain the complete formal evaluation grid. Fold standard deviations use `ddof=0`. Help is available through `python train.py --help`, `python evaluate.py --help`, and `python summarize.py --help` without loading CUDA dependencies.

## Source map

| Location | Purpose |
| :--- | :--- |
| `train.py`, `evaluate.py`, `summarize.py` | Public training, evaluation, and aggregation entrypoints |
| `entrypoints.py` | Portable configuration and checkpoint dispatch |
| `configs/seed*/<dataset>/S*.json` | Formal dataset/seed/split configurations |
| `engines/<dataset>/px4_model.py`, `patch_ops.py` | Video patch embedding and overlap-add recovery |
| `engines/<dataset>/replacement_model.py`, `v2_model.py` | Encoder blocks and GRN integration |
| `engines/<dataset>/mamba_decoder_model.py` | Parallel shared-weight bidirectional Mamba + CA decoder blocks |
| `engines/<dataset>/variant_model.py`, `qk_norm.py`, `strict_attention.py` | Head normalization and attention stabilization |
| `engines/<dataset>/patch_label_model.py` | P4 targets, condition alignment, losses, and DDIM sampling |
| `engines/<dataset>/dataset.py`, `main.py`, `utils.py` | Data loading, formal training/evaluation, restoration, and metrics |
| `engines/common/p0_vote.py` | Majority vote with the formal tie rule |
| `kernels/` | CUDA sources and build scripts |
| `trained_models/` | LFS checkpoints and public model metadata |
| `licenses/`, vendor `LICENSE` files | Upstream license notices |

Dataset-specific engines are intentionally retained: merging their supervision branches could change the formal experiments. There is no dependency on the original server's Python source tree.

## Attribution and licensing status

DiffAct-derived code is credited to [DiffAct](https://github.com/Finspire13/DiffAct) by Daochang Liu et al.; its MIT notice is retained in `licenses/DiffAct-MIT.txt`. Vendored Mamba source retains Apache-2.0, and causal-conv1d retains BSD-3-Clause notices in `kernels/third_party/`. Upstream notices do not by themselves specify the license for all new DPM-Diff code or weights. A repository-wide license for the new contributions and checkpoint redistribution terms remain to be designated by the authors. Paper citation metadata will be added when finalized.
