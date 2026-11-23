# Formal pretrained models

All 65 inference state dictionaries are tracked using Git LFS. No optimizer or resume state is included. Each dataset/seed uses one common epoch across all its folds.

| Seed | 50Salads (5 folds) | GTEA (4 folds) | Breakfast (4 folds) |
| :--- | :--- | :--- | :--- |
| 41 | E2400 | E9300 | E980 |
| 42 | E3900 | E9200 | E620 |
| 43 | E2400 | E4500 | E880 |
| 44 | E2900 | E3400 | E960 |
| 45 | E4800 | E9700 | E740 |

## Paths

```text
trained_models/seed42/50salads/S1.model
trained_models/seed42/gtea/S1.model
trained_models/seed42/breakfast/S1.model
```

Replace the seed (41–45), dataset, and split as needed. See [index.json](index.json) for exact epochs, configuration references, byte sizes, SHA256 values, and metrics. Paths and private host details are not embedded in the public index.

## Download and verify

```bash
git lfs pull
python verify_archive.py
```

The full archive is about 1.05 GB. Verification reads each checkpoint and checks its SHA256 and size; it does not require CUDA or run inference. The index status `available` refers to the formal archived checkpoint, not proof that a given local clone has downloaded its LFS objects. Missing files or LFS pointers must be downloaded before evaluation.

For selective downloads, for example:

```bash
git lfs pull --include="trained_models/seed42/gtea/*.model"
```

Selective downloads are sufficient to evaluate those splits, but the full archive verification intentionally expects all 65 checkpoints.
