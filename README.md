# DPM-Diff

Dual-Granularity Patch-Mamba Diffusion for Temporal Action Segmentation

DPM-Diff uses overlapping video patches for feature encoding and non-overlapping, single-class label patches for diffusion. The encoder combines multi-scale depthwise convolution with bidirectional Mamba. The denoising decoder combines bidirectional Mamba and conditional attention in parallel.

## Setup

The experiments use Python 3.10.20, PyTorch 2.1.2, CUDA 12.1, and NVIDIA RTX A6000 GPUs on Linux.

```bash
git lfs install
git clone https://github.com/fanaafan/DPM-Diff.git
cd DPM-Diff
git lfs pull

python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python kernels/install.py
```

Install [Git LFS](https://git-lfs.com/) before cloning to download the model weights. The complete weight set is approximately 1.05 GB. Access to this private repository requires GitHub authentication.

The CUDA build scripts target `sm_86` with the C++11 ABI disabled. See `environment_reference.json` for the software versions. Breakfast Seed42 split 3 (E620) was evaluated on all 433 test videos using the repository entrypoint and existing experiment extensions. All six metrics matched the archived results exactly. A clean build of the supplied extension sources remains untested.

## Data

Download the I3D features and annotations linked in the [DiffAct data instructions](https://github.com/Finspire13/DiffAct#data), keeping the provided class mappings and splits. Arrange the data as follows:

```text
datasets/
├── 50salads/
│   ├── features/<video>.npy
│   ├── groundTruth/<video>.txt
│   ├── mapping.txt
│   └── splits/{train,test}.splitN.bundle
├── gtea/
│   └── ...
└── breakfast/
    └── ...
```

Inputs are 2048-dimensional features. `--data-root` points to the parent directory containing all three datasets. 50Salads uses five splits; GTEA and Breakfast use four.

## Pretrained models

Weights are provided for seeds 41–45: 25 models for 50Salads, 20 for GTEA, and 20 for Breakfast. See [trained_models/README.md](trained_models/README.md) for the selected epochs. Files follow this structure:

```text
trained_models/seed42/50salads/S1.model
trained_models/seed42/gtea/S1.model
trained_models/seed42/breakfast/S1.model
```

`trained_models/index.json` contains checkpoint hashes, configurations, and results. Check the downloaded weights with:

```bash
python verify_archive.py
```

## Evaluation

Choose a dataset, seed, and split. The evaluation script loads the matching checkpoint and checks its SHA256.

```bash
python evaluate.py --dataset 50salads --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python evaluate.py --dataset gtea --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
python evaluate.py --dataset breakfast --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
```

Use `--weights PATH` for another compatible state dictionary, or `--video-index 0` to evaluate a single test video. The video index follows the split's test list and is also used as the sampling seed. Results are saved under `runs/eval/seed{seed}/{dataset}/S{split}/`.

| Dataset | Encoder | Feature layers | Decoder | Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| 50Salads | 6 × 64 | L4, L6 | 4 × 24 | SR8, eight offsets, Median30 |
| GTEA | 6 × 64 | L4, L6 | 6 × 24 | SR1, purge3 |
| Breakfast | 8 × 256 | L4, L6, L8 | 8 × 128 | SR1, Median15 |

The encoder and decoder columns list depth × hidden dimension. All models use video P8/S4, label P4/S4, and DDIM25. The dataset-specific supervision and prediction restoration are retained in the corresponding engines.

## Training

```bash
python train.py --dataset 50salads --seed 42 --split 1 --data-root datasets --output-dir runs --device 0
```

Run each split separately. Training starts from random initialization and writes results under `runs/train/seed{seed}/{dataset}/S{split}/`. `--device` selects the CUDA GPU.

To summarize results from the pretrained model index:

```bash
python summarize.py --dataset 50salads --seed 42
```

For a new run, pass the training logs in split order:

```bash
python summarize.py --dataset gtea --seed 42 --logs S1.log S2.log S3.log S4.log
```

The logs must cover the complete evaluation schedule for every split. A common epoch is selected by mean Avg, then F1@50, then the earlier epoch. Reported fold standard deviations use `ddof=0`. Each entrypoint supports `--help`.

## Code

- `configs/`: dataset, seed, and split settings.
- `engines/<dataset>/px4_model.py`, `patch_ops.py`: video patch embedding and overlap-add recovery.
- `engines/<dataset>/replacement_model.py`, `v2_model.py`: encoder blocks and GRN.
- `engines/<dataset>/mamba_decoder_model.py`: parallel bidirectional Mamba and conditional attention blocks.
- `engines/<dataset>/patch_label_model.py`: label patches, condition alignment, losses, and DDIM sampling.
- `engines/<dataset>/variant_model.py`, `qk_norm.py`, `strict_attention.py`: output normalization and attention operations.
- `engines/<dataset>/dataset.py`, `main.py`, `utils.py`: data loading, training, prediction restoration, and metrics.
- `engines/common/p0_vote.py`: majority voting.
- `kernels/`: CUDA extension sources and build scripts.

## Acknowledgements

This implementation builds on [DiffAct](https://github.com/Finspire13/DiffAct), [Mamba](https://github.com/state-spaces/mamba), and [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d).

The upstream MIT, Apache-2.0, and BSD-3-Clause license notices are retained in `licenses/` and the third-party source directories. The authors have not yet designated a license for the new DPM-Diff contributions or model weights.
