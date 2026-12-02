# DPM-Diff: Dual-Granularity Patch-Mamba Diffusion for Temporal Action Segmentation

PyTorch implementation of DPM-Diff.

**Gang Yan, Weiguo Fan, Shixin Cen**

DPM-Diff introduces dual-granularity patch representations and bidirectional Mamba into diffusion-based temporal action segmentation to improve segmentation performance while reducing computational cost.

[![Overall architecture of DPM-Diff](assets/Fig2.png)](assets/Fig2.pdf)

## Results

| Dataset   | F1@10 | F1@25 | F1@50 | Edit | Acc  | Avg  |
| --------- | ----- | ----- | ----- | ---- | ---- | ---- |
| 50Salads  | 90.9  | 89.9  | 85.8  | 86.5 | 89.4 | 88.5 |
| GTEA      | 94.0  | 93.4  | 86.4  | 91.5 | 83.2 | 89.7 |
| Breakfast | 82.1  | 77.9  | 67.6  | 80.3 | 78.0 | 77.2 |

All results are averaged over five random seeds (41–45) using 25-step DDIM sampling.

## Setup

- Recommended environment: Linux, Python 3.10, PyTorch 2.1.2, and CUDA 12.1.
- A CUDA Toolkit and a compatible C++ compiler are required to build the CUDA extensions.
- Install [Git LFS](https://git-lfs.com/) to download pretrained models.

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/weiguo-fan/DPM-Diff.git
cd DPM-Diff

conda create -n dpm-diff python=3.10 -y
conda activate dpm-diff

pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

MAX_JOBS=4 python kernels/install.py
```

The default CUDA architecture is `8.6` (RTX A6000). For other GPUs, set `TORCH_CUDA_ARCH_LIST` before building the extensions.

## Data

Download the I3D features and annotations for 50Salads, GTEA, and Breakfast provided by [MS-TCN](https://github.com/yabufarha/ms-tcn) and [ASFormer](https://github.com/ChinaYi/ASFormer):

[Download from MEGA](https://mega.nz/#!O6wXlSTS!wcEoDT4Ctq5HRq_hV-aWeVF1_JB3cacQBQqOLjCIbc8) | [Download from Zenodo](https://zenodo.org/records/3625992)

Extract the downloaded archive, rename the extracted data folder to `datasets`, and place it in the repository root:

```text
DPM-Diff/
└── datasets/
    ├── 50salads/
    ├── gtea/
    └── breakfast/
```

Each dataset should contain `features/`, `groundTruth/`, `splits/`, and `mapping.txt`.

## Pretrained Models

We provide 65 pretrained models covering all cross-validation splits of the three datasets with five random seeds.

| Dataset   | Splits | Seeds | Models |
| --------- | ------ | ----- | ------ |
| 50Salads  | 5      | 5     | 25     |
| GTEA      | 4      | 5     | 20     |
| Breakfast | 4      | 5     | 20     |

Download all pretrained models (approximately 1.05 GB):

```bash
git lfs pull
```

Alternatively, download models for a specific dataset and seed:

```bash
git lfs pull --include="trained_models/seed42/gtea/*.model"
```

See [Pretrained Models](trained_models/README.md) for checkpoint details and [Model Index](trained_models/index.json) for the corresponding configurations and evaluation results.

## Evaluation

Evaluate pretrained models using:

```bash
# 50Salads
python evaluate.py --dataset 50salads --seed 42 --split 1 --data-root datasets --device 0

# GTEA
python evaluate.py --dataset gtea --seed 42 --split 1 --data-root datasets --device 0

# Breakfast
python evaluate.py --dataset breakfast --seed 42 --split 1 --data-root datasets --device 0
```

The corresponding pretrained model is loaded automatically. To evaluate a custom checkpoint, specify `--weights PATH`.

To reproduce the results in the paper, evaluate all splits for each of the five random seeds and average the results across seeds.

## Training

Train DPM-Diff from scratch using:

```bash
python train.py --dataset 50salads --seed 42 --split 1 --data-root datasets --device 0 2>&1 | tee S1.log
```

- `--dataset`: `50salads`, `gtea`, or `breakfast`.
- `--seed`: 41–45.
- `--split`: 1–5 for 50Salads and 1–4 for GTEA and Breakfast.

Training configurations are available in `configs/`. Training automatically resumes from a compatible checkpoint if one exists in the output directory. Use a new `--output-dir` for a fresh run.

After training all splits, summarize the cross-validation results:

```bash
python summarize.py --dataset 50salads --seed 42 --logs S1.log S2.log S3.log S4.log S5.log
```

For each dataset and seed, a common epoch is selected across all folds according to Avg, followed by F1@50 and the earlier epoch in case of ties. Avg is the mean of F1@10, F1@25, F1@50, Edit, and Acc.

To display the archived results of pretrained models without running inference:

```bash
python summarize.py --dataset 50salads --seed 42
```

## Acknowledgements

Our implementation is based on [DiffAct](https://github.com/Finspire13/DiffAct), [Mamba](https://github.com/state-spaces/mamba), and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d). We thank the authors for making their code publicly available.

## License

Third-party license notices are retained in the corresponding directories. A release license for the new DPM-Diff code and pretrained models has not yet been specified.
