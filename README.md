# DPM-Diff

PyTorch code for DPM-Diff: dual-granularity patch diffusion for temporal action segmentation.

Video features are encoded as overlapping P8/S4 patches by a Patch-Mamba encoder. A parallel bidirectional Mamba and conditional-attention decoder performs diffusion on non-overlapping P4/S4 action-label patches.

## Setup

- Linux, Python 3.10, PyTorch 2.1.2, CUDA 12.x.
- A CUDA Toolkit with `nvcc` and a compatible C++ compiler is required.
- Install [Git LFS](https://git-lfs.com/) to download model weights.

```bash
git lfs install
git clone --branch refactor/paper-release https://github.com/weiguo-fan/DPM-Diff.git
cd DPM-Diff

conda create -n dpm-diff python=3.10 -y
conda activate dpm-diff
python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
MAX_JOBS=4 python kernels/install.py
```

The default CUDA architecture is `8.6` (RTX A6000). Set `TORCH_CUDA_ARCH_LIST` before building for another GPU; `MAX_JOBS` controls compiler parallelism. If the system compiler is newer than the CUDA Toolkit supports, select a compatible compiler, for example:

```bash
CC=gcc-12 CXX=g++-12 python kernels/install.py
```

## Data

Download the I3D features and annotations from [Zenodo](https://zenodo.org/records/3625992) or [MEGA](https://mega.nz/#!O6wXlSTS!wcEoDT4Ctq5HRq_hV-aWeVF1_JB3cacQBQqOLjCIbc8), as linked by [DiffAct](https://github.com/Finspire13/DiffAct#data). These packages are provided by [MS-TCN](https://github.com/yabufarha/ms-tcn) and [ASFormer](https://github.com/ChinaYi/ASFormer). Keep the original class mappings and train/test splits.

```text
datasets/
├── 50salads/
│   ├── features/
│   ├── groundTruth/
│   ├── mapping.txt
│   └── splits/
├── gtea/
│   ├── features/
│   ├── groundTruth/
│   ├── mapping.txt
│   └── splits/
└── breakfast/
    ├── features/
    ├── groundTruth/
    ├── mapping.txt
    └── splits/
```

Features are stored as `features/<video>.npy` with 2048 channels. Ground-truth labels are in `groundTruth/<video>.txt`; split lists are named `train.splitN.bundle` and `test.splitN.bundle`. Use `--data-root PATH` to specify the parent directory of the three datasets.

## Pretrained models

The repository provides 65 models for seeds 41–45: 25 for 50Salads, 20 for GTEA, and 20 for Breakfast. The complete download is approximately 1.05 GB.

```bash
git lfs pull
python verify_archive.py
```

Weights follow `trained_models/seed42/50salads/S1.model`. See the [checkpoint table](trained_models/README.md) for selected epochs and the [model index](trained_models/index.json) for configurations and results.

To avoid downloading all weights during cloning, prefix the clone command with `GIT_LFS_SKIP_SMUDGE=1`. Then download and verify only one group:

```bash
git lfs pull --include="trained_models/seed42/gtea/*.model"
python verify_archive.py --dataset gtea --seed 42
```

`python verify_archive.py --metadata-only` checks configurations and the model index without requiring weights or CUDA.

## Evaluation

Run a complete test split using the matching pretrained model:

```bash
python evaluate.py --dataset 50salads --seed 42 --split 1 --device 0
python evaluate.py --dataset gtea --seed 42 --split 1 --device 0
python evaluate.py --dataset breakfast --seed 42 --split 1 --device 0
```

Use `--weights PATH` for an explicitly supplied checkpoint, or `--video-index N` to evaluate one video at its original test-list index. Predictions and metrics are written to `runs/eval/seed{seed}/{dataset}/S{split}/`. Change the output root with `--output-dir PATH`.

| Dataset | Encoder layers × channels | Condition layers | Decoder layers × channels | Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| 50Salads | 6 × 64 | L4, L6 | 4 × 24 | SR8, eight offsets, Median30 |
| GTEA | 6 × 64 | L4, L6 | 6 × 24 | SR1, purge3 |
| Breakfast | 8 × 256 | L4, L6, L8 | 8 × 128 | SR1, Median15 |

All models use 25-step DDIM sampling. Dataset-specific supervision, prediction restoration, and metrics are implemented in the corresponding dataset profiles.

## Training

Train each split from scratch. For example:

```bash
python train.py --dataset 50salads --seed 42 --split 1 --device 0 2>&1 | tee S1.log
```

Available datasets are `50salads`, `gtea`, and `breakfast`; seeds are 41–45. 50Salads has five splits; the other datasets have four. Training outputs are saved below `runs/train/seed{seed}/{dataset}/S{split}/`. Training resumes from a compatible `latest.pt` when present in the selected output directory. Use a new `--output-dir` for a fresh run.

After all splits finish, summarize their logs in split order:

```bash
python summarize.py --dataset 50salads --seed 42 --logs S1.log S2.log S3.log S4.log S5.log
```

The logs must cover the complete evaluation schedule. One common epoch is selected by mean Avg, then F1@50, then the earlier epoch. Avg is the mean of F1@10, F1@25, F1@50, Edit, and Acc. Fold standard deviations use `ddof=0`.

To display pretrained model results without running evaluation:

```bash
python summarize.py --dataset breakfast --seed 42
```

To limit a training run, add `--epochs 1` to complete E0 only. Omitting this option uses the formal training budget.

## Code structure

```text
DPM-Diff/
├── train.py                 # Training entrypoint
├── evaluate.py              # Checkpoint evaluation
├── summarize.py             # Common-epoch selection and fold statistics
├── verify_archive.py        # Configuration and checkpoint checks
├── entrypoints.py           # CLI and path selection
├── configs/                 # Dataset, seed, and split settings
├── dpm_diff/
│   ├── model.py             # Shared model components and diffusion utilities
│   ├── patch_ops.py         # Video patches and normalized overlap-add
│   ├── p0_vote.py           # Label-patch majority voting
│   ├── shared_utils.py      # Metrics, configuration loading, and filters
│   ├── stable_boundary.py   # Boundary loss
│   ├── strict_attention.py  # Masked attention softmax
│   ├── deterministic_backend.py
│   └── profiles/
│       ├── 50salads/
│       ├── gtea/
│       └── breakfast/
├── third_party/             # Mamba and causal-conv1d Python interfaces
├── kernels/                 # CUDA sources and build scripts
├── trained_models/          # Git LFS weights and model index
├── licenses/
└── tests/
```

Start with `dpm_diff/model.py` for shared components and `dpm_diff/profiles/<dataset>/network.py` for the complete dataset model. Each `network.py` groups video-patch recovery, encoder construction, label-patch supervision, parallel Mamba–CA denoising, and the classification head in execution order.

Dataset profiles retain their data handling, seed setup, training loop, and checkpoint behavior in `dataset.py`, `utils.py`, `trainer.py`, and `runtime.py`. Breakfast additionally uses `health_monitor.py`. The public commands above select the appropriate profile automatically.

## Tests

```bash
python -m unittest discover -s tests
```

To compare a prepared reference checkout with the current implementation in the same Linux CUDA environment:

```bash
python tests/compare_reference.py --reference /path/to/reference \
  --dataset gtea --data-root /path/to/data --device 0
```

This checks seeds 41–45, a real-video prediction, patch edge cases, short optimizer trajectories, and checkpoint resume. It does not run a full training schedule.

## Acknowledgements

This code builds on [DiffAct](https://github.com/Finspire13/DiffAct), [Mamba](https://github.com/state-spaces/mamba), and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d). Their license notices are retained in `licenses/` and the third-party directories.

## License

A license for the new DPM-Diff code and model weights has not yet been specified.
