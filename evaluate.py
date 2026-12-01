"""Evaluate a checkpoint using the dataset-specific prediction and scoring code."""
import json
from pathlib import Path
import sys

from entrypoints import CLASSES, cli, read


def evaluate(config_file, weights, video_index=None):
    import numpy as np
    import torch
    from trainer import Trainer, formal_policy, set_random_seed
    from dataset import get_data_dict, VideoFeatureDataset

    from utils import load_config_file

    c = load_config_file(config_file)
    if not torch.cuda.is_available():
        raise RuntimeError("Evaluation requires the compatible Linux CUDA runtime described in README.md")
    device = torch.device("cuda:0")
    set_random_seed(c["random_seed"])
    formal_policy()
    data = Path(c["root_data_dir"]) / c["dataset_name"]
    mapping = np.loadtxt(data / "mapping.txt", dtype=str)
    count = CLASSES[c["dataset_name"]]
    if mapping.shape != (count, 2) or not np.array_equal(mapping[:, 0].astype(int), np.arange(count)):
        raise ValueError("mapping.txt must contain contiguous class IDs starting at 0 in row order")
    names = mapping[:, 1].tolist()
    if len(set(names)) != count:
        raise ValueError("mapping.txt contains duplicate class names")
    split = data / "splits" / f"test.split{c['split_id']}.bundle"
    videos = [v.split(".")[0] for v in split.read_text().split()]
    trainer = Trainer(dict(c["encoder_params"]), dict(c["decoder_params"]), dict(c["diffusion_params"]),
                      names, c["sample_rate"], c["temporal_aug"], c["set_sampling_seed"], c["postprocess"], device)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    trainer.model.load_state_dict(state, strict=True)
    trainer.model.to(device).eval()
    if video_index is not None and not 0 <= video_index < len(videos):
        raise ValueError("Video index outside test split")
    selected = videos if video_index is None else [videos[video_index]]
    labels = str(data / "groundTruth")
    dd = get_data_dict(str(data / "features"), labels, selected, names, c["sample_rate"],
                       c["temporal_aug"], c["boundary_smooth"])
    ds = VideoFeatureDataset(dd, len(names), mode="test")
    out = Path(c["result_dir"])
    if video_index is not None:
        class OriginalIndex:
            mode = "test"
            def __getitem__(self, index):
                if index != video_index:
                    raise IndexError(index)
                return ds[0]

        with torch.no_grad():
            video, pred, label = trainer.test_single_video(video_index, OriginalIndex(), "decoder-agg", device)
        if len(pred) != len(label) or not np.isfinite(np.asarray(pred)).all():
            raise RuntimeError("Invalid restored prediction")
        result = {"video": video, "length": len(pred), "video_index": video_index}
        (out / f"smoke-{video_index}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        result = {k: float(v) for k, v in trainer.test(ds, "decoder-agg", device, labels, str(out)).items()}
        result["Avg"] = sum(result.values()) / len(result)
        (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    if len(sys.argv) in (4, 5) and sys.argv[1] == "--engine":
        evaluate(*sys.argv[2:4], video_index=int(sys.argv[4]) if len(sys.argv) == 5 else None)
    else:
        raise SystemExit(cli(training=False))
