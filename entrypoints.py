"""Configuration and checkpoint selection for training and evaluation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FOLDS = {"50salads": 5, "gtea": 4, "breakfast": 4}
CLASSES = {"50salads": 19, "gtea": 11, "breakfast": 48}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configuration(dataset, seed, split):
    if not 1 <= split <= FOLDS[dataset]:
        raise ValueError(f"{dataset} expects split 1 to {FOLDS[dataset]}")
    config = read(ROOT / "configs" / f"seed{seed}" / dataset / f"S{split}.json")
    if (config["dataset_name"], config["random_seed"], config["split_id"]) != (dataset, seed, split):
        raise ValueError("Configuration identity mismatch")
    return config


def model_record(dataset, seed, split):
    records = read(ROOT / "trained_models/index.json")["models"]
    identity = (dataset, seed, split)
    matches = [row for row in records if (row["dataset"], row["seed"], row["split"]) == identity]
    if len(matches) != 1:
        raise ValueError(f"{dataset} seed{seed} S{split}: invalid model index")
    return matches[0]


def pretrained(dataset, seed, split):
    meta = model_record(dataset, seed, split)
    if (meta["dataset"], meta["seed"], meta["split"]) != (dataset, seed, split):
        raise ValueError("Weight metadata identity mismatch")
    if meta["status"] != "available":
        raise ValueError(f"{dataset} seed{seed} S{split}: {meta['reason']}")
    path = ROOT / "trained_models" / f"seed{seed}" / dataset / f"S{split}.model"
    if meta["path"] != path.relative_to(ROOT).as_posix():
        raise ValueError(f"{dataset} seed{seed} S{split}: unexpected checkpoint path")
    identity = f"{dataset} seed{seed} S{split}"
    if not path.is_file():
        raise ValueError(f"{identity}: checkpoint missing at {path}; run git lfs pull")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        first = stream.read(1024)
        if first.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError(f"{identity}: checkpoint is an LFS pointer; run git lfs pull")
        digest.update(first)
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != meta["sha256"]:
        raise ValueError(f"{identity}: checkpoint SHA256 does not match the model index")
    return path


def cli(training):
    parser = argparse.ArgumentParser(description="Train DPM-Diff" if training else "Evaluate DPM-Diff with DDIM25")
    parser.add_argument("--dataset", required=True, choices=FOLDS)
    parser.add_argument("--seed", required=True, type=int, choices=range(41, 46))
    parser.add_argument("--split", required=True, type=int)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    if training:
        parser.add_argument("--epochs", type=int, help="Number of epochs from E0; defaults to the formal training budget")
    if not training:
        parser.add_argument("--weights", type=Path)
        parser.add_argument("--video-index", type=int, help="Evaluate one video at its original test-list index")
    args = parser.parse_args()
    try:
        if args.device < 0:
            raise ValueError("--device must be a non-negative CUDA index")
        if not training and args.video_index is not None and args.video_index < 0:
            raise ValueError("--video-index must be non-negative")
        if training and args.epochs is not None and args.epochs < 1:
            raise ValueError("--epochs must be positive")
        config = configuration(args.dataset, args.seed, args.split)
        if training and args.epochs is not None:
            config["num_epochs"] = args.epochs
        weight = None if training else args.weights or pretrained(args.dataset, args.seed, args.split)
        if weight is not None and not weight.is_file():
            raise ValueError(f"Checkpoint missing: {weight}")
        data = args.data_root.resolve() / args.dataset
        required = [data / "features", data / "groundTruth", data / "mapping.txt",
                    data / "splits" / f"test.split{args.split}.bundle"]
        if training:
            required.append(data / "splits" / f"train.split{args.split}.bundle")
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise ValueError("Missing dataset paths: " + ", ".join(missing))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    output = args.output_dir.resolve() / ("train" if training else "eval") / f"seed{args.seed}" / args.dataset / f"S{args.split}"
    output.mkdir(parents=True, exist_ok=True)
    config.update(root_data_dir=str(args.data_root.resolve()), result_dir=str(output))
    config_path = output / "run_config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    engine = ROOT / "dpm_diff" / "profiles" / args.dataset
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.device), PYTHONHASHSEED=str(args.seed),
               EXPERIMENT_SEED=str(args.seed), CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PATCH_MANUAL_LAUNCH="1", LDF_REPLACEMENT_MANUAL_LAUNCH="1",
               MAMBA_DECODER_VARIANT="M1", REPRO_REGULAR_GATHER="1",
               REPRO_SCAN_IMPLEMENTATION="private_store",
               REPRO_BACKEND="deterministic")
    paths = [engine, ROOT / "dpm_diff", ROOT / "third_party/mamba", ROOT / "third_party/causal-conv1d",
             ROOT / "dpm_diff"]
    env.pop("M1_CHECK_BASELINE", None)
    env["PYTHONPATH"] = os.pathsep.join(str(path) for path in paths)
    if training:
        command = [sys.executable, str(engine / "trainer.py"), "--config", str(config_path), "--device", "0"]
    else:
        command = [sys.executable, str(ROOT / "evaluate.py"), "--engine", str(config_path), str(weight.resolve())]
        if args.video_index is not None:
            command.append(str(args.video_index))
    return subprocess.run(command, cwd=engine, env=env).returncode
