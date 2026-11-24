"""Build standard CUDA ops from the included upstream source snapshot."""
import os
from pathlib import Path
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent / "third_party"
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.6")
SCAN = ROOT / "mamba/csrc/selective_scan"
CONV = ROOT / "causal-conv1d/csrc"
FLAGS = [
    "-O3", "-std=c++17", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__", "-U__CUDA_NO_BFLOAT162_CONVERSIONS__",
    "--expt-relaxed-constexpr", "--expt-extended-lambda", "--use_fast_math",
]

def extension(name, directory, sources):
    return CUDAExtension(name, [str(directory / f) for f in sources], include_dirs=[str(directory)],
                         extra_compile_args={"cxx": ["-O3", "-std=c++17"], "nvcc": FLAGS})

setup(name="dpm_diff_cuda_ops", ext_modules=[
    extension("selective_scan_cuda", SCAN, ["selective_scan.cpp", *(p.name for p in sorted(SCAN.glob("*.cu")))]),
    extension("causal_conv1d_cuda", CONV, ["causal_conv1d.cpp", *(p.name for p in sorted(CONV.glob("*.cu")))]),
], cmdclass={"build_ext": BuildExtension})
