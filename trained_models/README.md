# Pretrained models

The 65 checkpoints are stored with Git LFS. Each dataset and seed uses the same selected epoch across its folds.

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

See [index.json](index.json) for configurations, file sizes, SHA256 hashes, and fold metrics.

## Download and verify

```bash
git lfs pull
python verify_archive.py
```

The complete download is approximately 1.05 GB. By default, verification checks the size and SHA256 of all 65 files without requiring CUDA. If a checkpoint is missing or is still an LFS pointer, run `git lfs pull` before evaluation.

For selective downloads, for example:

```bash
git lfs pull --include="trained_models/seed42/gtea/*.model"
```

Verify a downloaded subset with `python verify_archive.py --dataset gtea --seed 42`. Add `--split 1` to check a single model. Use `--metadata-only` to check the configurations and model index without downloading weights.
