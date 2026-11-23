# DPM-Diff

DPM-Diff performs temporal action segmentation from precomputed I3D features. It uses an overlapping P8/S4 video-patch Mamba encoder and a parallel bidirectional Mamba / conditional-attention denoising decoder on P4/S4 label patches.

| Dataset | Model | Decoder depth | Official inference |
|---|---|---:|---|
| 50Salads | M1 | 4 | SR8, eight-offset fusion, Median30 |
| GTEA | G3 | 6 | SR1, purge3 |
| Breakfast | E8-D8 | 8 | SR1, Median15 |

All three use DDIM25 with the original per-video sampling seeds, patch expansion, sequence restoration and metrics. The frozen engines retain dataset-specific model and loss code.

## Repository layout

- `train.py`, `evaluate.py`, `summarize.py` are the public entrypoints.
- `configs/` holds the formal per-seed, per-split configurations.
- `engines/` contains the formal model, feature loader, training loop, DDIM inference, prediction restoration and scoring implementations.
- `kernels/` contains CUDA extension source and build scripts. `licenses/` and the vendor source retain upstream notices.
- `trained_models/` stores the weight index and any downloaded checkpoint files.

## Environment

The formal reference is Linux x86-64, Python 3.10.20, PyTorch 2.1.2+cu121, CUDA 12.1, C++11 ABI off, RTX A6000 (sm_86). Use a compatible NVIDIA driver, CUDA Toolkit 12.1 and C++ toolchain. Windows can store and inspect the repository. CUDA execution requires a compatible Linux environment.

```bash
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python kernels/install.py
```

The included CUDA source snapshot and private FP32 selective-scan backward recipe are under `kernels/`. `scan_source_identity.json` records the base scan source checksums. Compiled extensions are excluded from Git. The new build entrypoint has not been compiled in this archive. Binary and exact deterministic training equivalence of a fresh build require validation in the reference Linux environment.

## Data

Set `--data-root` to the directory containing the three lowercase dataset folders. Each folder contains `features/<video>.npy` (2048-channel I3D features), `groundTruth/<video>.txt`, `mapping.txt` and `splits/{train,test}.splitN.bundle`. Use the same feature extraction, label mapping and split lists as the formal experiments. Dataset files and features are managed separately.

## Train and evaluate

Run from the repository root. `--device` selects a physical CUDA GPU, and `--output-dir` is the root for generated configuration, checkpoints and predictions.

```bash
python train.py --dataset 50salads --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python evaluate.py --dataset 50salads --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python evaluate.py --dataset gtea --seed 42 --split 1 --data-root datasets --device 0 --video-index 0
python summarize.py --dataset breakfast --seed 42
```

Evaluation resolves the selected checkpoint by dataset, seed and split and verifies its hash. Use `--weights PATH` for an explicit compatible model state dict. `--video-index` exercises the same DDIM and restoration path on one test video while retaining its original sampling seed. Full split evaluation writes predictions and metrics. For new training, pass formal stdout logs in split order to `summarize.py --dataset ... --seed ... --logs S1.log S2.log ...`.

## Pretrained models

`trained_models/index.json` lists all slots. Weights follow `trained_models/seed42/50salads/S1.model`. The index records each fold's epoch, config, SHA256, and fold and group metrics. We select one shared epoch per dataset and seed using Avg, then F1@50, then the earlier epoch. Fold standard deviations use `ddof=0`. The local archive has all 65 checkpoints for seeds 41 through 45, including all 20 Breakfast folds. Private host paths and local weight files are excluded from Git.

## Attribution

The organization and DiffAct-derived code are based on [DiffAct](https://github.com/Finspire13/DiffAct) by Daochang Liu et al. See `licenses/DiffAct-MIT.txt`. Vendored Mamba and causal-conv1d source license texts are under `kernels/third_party/`.

