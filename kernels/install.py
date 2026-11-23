"""Build both extensions and copy only the compiled modules into each engine."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    if sys.platform != "linux":
        raise SystemExit("Use the Linux CUDA environment described in README.md")
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    out = build / "extensions"
    for setup in ("setup.py", "build_private.py"):
        subprocess.run([sys.executable, str(ROOT / "kernels" / setup), "build_ext",
                        "--build-lib", str(out)], cwd=build,
                       env=dict(os.environ, MAX_JOBS=os.environ.get("MAX_JOBS", "1")), check=True)
    for name in ("selective_scan_cuda", "selective_scan_private_cuda", "causal_conv1d_cuda"):
        (binary,) = out.glob(f"{name}*.so")
        for dataset in ("50salads", "gtea", "breakfast"):
            for existing in (ROOT / "engines" / dataset).glob(f"{name}*.so"):
                if existing.name != binary.name:
                    raise RuntimeError(f"Remove incompatible extension first: {existing}")
            shutil.copy2(binary, ROOT / "engines" / dataset / binary.name)

if __name__ == "__main__":
    main()
