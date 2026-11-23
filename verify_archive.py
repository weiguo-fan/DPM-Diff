
"""Check portable configuration, manifests, and archived weight identity without CUDA."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from entrypoints import FOLDS, ROOT, configuration, model_record, pretrained, read


def main():
    available = []
    pending = []
    for seed in range(41, 46):
        for dataset, count in FOLDS.items():
            for split in range(1, count + 1):
                c = configuration(dataset, seed, split)
                assert c["diffusion_params"]["sampling_timesteps"] == 25
                p = ROOT / "trained_models" / f"seed{seed}" / dataset / f"S{split}.model"
                record = model_record(dataset, seed, split)
                assert record["config"] == f"configs/seed{seed}/{dataset}/S{split}.json"
                assert (record["dataset"], record["seed"], record["split"]) == (dataset, seed, split)
                if record["status"] == "available":
                    weight = pretrained(dataset, seed, split)
                    assert weight.stat().st_size == record["size"]
                    available.append(record)
                else:
                    assert record["status"] == "pending" and not p.exists()
                    pending.append(record)
    assert {p.relative_to(ROOT).as_posix() for p in (ROOT / "trained_models").rglob("*.model")} == {x["path"] for x in available}
    index = read(ROOT / "trained_models/index.json")
    assert index["models"] == sorted(available + pending, key=lambda r: (r["seed"], r["dataset"], r["split"]))
    for path in ROOT.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")
    for folder in ("engines", "kernels"):
        for path in (ROOT / folder).rglob("*.py"):
            compile(path.read_bytes(), str(path), "exec")
    for script in ("train.py", "evaluate.py", "summarize.py"):
        subprocess.run([sys.executable, script, "--help"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    print(json.dumps({"slots": len(available) + len(pending), "available": len(available),
                      "pending": len(pending), "bytes": sum(x["size"] for x in available)}))


if __name__ == "__main__":
    main()

