"""Build and install the three CUDA extensions used by the dataset engines."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if sys.platform != "linux":
        raise SystemExit("Use the Linux CUDA environment described in README.md")
    import torch
    from torch.utils.cpp_extension import CUDA_HOME
    if torch.version.cuda is None:
        raise SystemExit("Install the CUDA-enabled PyTorch build before building the extensions")
    if CUDA_HOME is None or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
        raise SystemExit("CUDA Toolkit not found: set CUDA_HOME to the directory containing bin/nvcc")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    out = build / "extensions"
    env = dict(os.environ, MAX_JOBS=os.environ.get("MAX_JOBS", "1"))
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    for setup in ("setup.py", "build_private.py"):
        subprocess.run([sys.executable, str(ROOT / "kernels" / setup), "build_ext",
                        "--build-lib", str(out), "--build-temp", str(build / Path(setup).stem)], cwd=build,
                       env=env, check=True)
    binaries = {}
    for name in ("selective_scan_cuda", "selective_scan_private_cuda", "causal_conv1d_cuda"):
        candidates = list(out.glob(f"{name}.*.so"))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one {name} extension in {out}; found {len(candidates)}")
        binaries[name] = candidates[0]
    subprocess.run([sys.executable, "-c",
                    "import sys, torch; sys.path.insert(0, sys.argv[1]); "
                    "import selective_scan_cuda, selective_scan_private_cuda, causal_conv1d_cuda",
                    str(out)], check=True)
    for name, binary in binaries.items():
        for dataset in ("50salads", "gtea", "breakfast"):
            for existing in (ROOT / "dpm_diff" / "profiles" / dataset).glob(f"{name}*.so"):
                if existing.name != binary.name:
                    raise RuntimeError(f"Remove incompatible extension first: {existing}")
            shutil.copy2(binary, ROOT / "dpm_diff" / "profiles" / dataset / binary.name)
    print("Installed Selective Scan, deterministic Scan backward, and causal-conv1d extensions")

if __name__ == "__main__":
    main()
