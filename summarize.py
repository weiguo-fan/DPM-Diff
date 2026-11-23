"""Summarize cross-validation results from checkpoint metadata or training logs."""
import argparse
import json
from pathlib import Path
import math
import re
from statistics import mean, pstdev
from entrypoints import FOLDS, ROOT, configuration, model_record

KEYS = ("F1@10", "F1@25", "F1@50", "Edit", "Acc")


def history(path):
    rows = {}
    for epoch, metric, value in re.findall(
        r"Epoch (\d+) - decoder-agg-Test-(\S+) ([-+\d.eE]+)", path.read_text(encoding="utf-8", errors="replace")
    ):
        rows.setdefault(int(epoch), {})[metric] = float(value)
    return {e: dict(m, Avg=mean(m[k] for k in KEYS)) for e, m in rows.items()
            if all(k in m and math.isfinite(m[k]) for k in KEYS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=FOLDS)
    parser.add_argument("--seed", required=True, type=int, choices=range(41, 46))
    parser.add_argument("--logs", nargs="+", type=Path, help="Formal logs in S1...Sn order")
    a = parser.parse_args()
    n = FOLDS[a.dataset]
    if a.logs is None:
        rows = [model_record(a.dataset, a.seed, f)
                for f in range(1, n + 1)]
        if any(r["status"] != "available" for r in rows):
            parser.error("Full formal model group is pending")
        if len({r["epoch"] for r in rows}) != 1:
            parser.error("Inconsistent archived epoch")
        print(json.dumps({"epoch": rows[0]["epoch"], "metrics": rows[0]["group_metrics"], "ddof": 0}, indent=2))
        return
    if len(a.logs) != n:
        parser.error(f"Expected {n} ordered fold logs")
    hs = [history(path) for path in a.logs]
    common = set.intersection(*(set(h) for h in hs))
    c = configuration(a.dataset, a.seed, 1)
    if common != set(range(0, c["num_epochs"], c["log_freq"])):
        parser.error("Incomplete common epoch grid")
    def values(epoch, key):
        return [h[epoch][key] for h in hs]
    epoch = max(common, key=lambda e: (mean(values(e, "Avg")), mean(values(e, "F1@50")), -e))
    metrics = {k: {"mean": mean(values(epoch, k)), "std": pstdev(values(epoch, k))}
               for k in (*KEYS, "Avg")}
    print(json.dumps({"epoch": epoch, "metrics": metrics, "ddof": 0}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
