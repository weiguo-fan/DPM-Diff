"""Compile a distinct, FP32 batch-one private-gradient backward extension only."""
import hashlib,json,os,re,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('MAX_JOBS','1')
prefix=Path(os.environ['CUDA_HOME']) if 'CUDA_HOME' in os.environ else None
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension,CUDAExtension

build=ROOT.parent/'build/private_scan';source=ROOT/'third_party/mamba/csrc/selective_scan'
if not build.exists():
    build.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(source,build)
    cpp=build/'selective_scan.cpp';s=cpp.read_text()
    a=re.search(r'std::vector<at::Tensor>\s*\nselective_scan_fwd\(',s).start()
    b=re.search(r'std::vector<at::Tensor>\s*\nselective_scan_bwd\(',s).start()
    s=s[:a]+s[b:]
    s=s.replace('    m.def("fwd", &selective_scan_fwd, "Selective scan forward");\n','')
    pattern=r'DISPATCH_ITYPE_FLOAT_AND_HALF_AND_BF16\(u.scalar_type\(\), "selective_scan_bwd", \[&\] \{\s*DISPATCH_WTYPE_FLOAT_AND_COMPLEX\(A.scalar_type\(\), "selective_scan_bwd", \[&\] \{\s*selective_scan_bwd_cuda<input_t, weight_t>\(params, stream\);\s*\}\);\s*\}\);'
    s,count=re.subn(pattern,'TORCH_CHECK(batch_size == 1 && n_groups == dim && input_type == at::ScalarType::Float && weight_type == at::ScalarType::Float, "Private-store backward supports batch-one per-channel groups FP32 only");\n    selective_scan_bwd_cuda<float, float>(params, stream);',s);assert count==1
    s=s.replace('torch::zeros_like(B, B.options().dtype(torch::kFloat32))','torch::empty_like(B, B.options().dtype(torch::kFloat32))')
    s=s.replace('torch::zeros_like(C, C.options().dtype(torch::kFloat32))','torch::empty_like(C, C.options().dtype(torch::kFloat32))');cpp.write_text(s)
    header=build/'selective_scan_bwd_kernel.cuh';s=header.read_text();changes=0
    for axis in ['B','C']:
        for value in [f'd{axis}_vals[i]',f'd{axis}_vals_f[i]']:
            old=f'gpuAtomicAdd(d{axis}_cur + i * kNThreads, {value});'
            assert old in s,old
            s=s.replace(old,f'd{axis}_cur[i * kNThreads] = {value};');changes+=1
    header.write_text(s)
    (build/'identity.json').write_text(json.dumps(dict(source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()},changed_atomic_sites=changes,reason='each expanded group has exactly one CTA writer; empty private gradients are fully assigned'),indent=2))
include=[str(build)]
if prefix is not None:
    include.extend(str(p) for p in (prefix/'targets/x86_64-linux/include',prefix/'include') if p.is_dir())
flags=['-O3','-std=c++17','-U__CUDA_NO_HALF_OPERATORS__','-U__CUDA_NO_HALF_CONVERSIONS__','-U__CUDA_NO_BFLOAT16_OPERATORS__','-U__CUDA_NO_BFLOAT16_CONVERSIONS__','-U__CUDA_NO_BFLOAT162_OPERATORS__','-U__CUDA_NO_BFLOAT162_CONVERSIONS__','--expt-relaxed-constexpr','--expt-extended-lambda','--use_fast_math','-gencode=arch=compute_86,code=sm_86','--threads','1']
setup(name='selective_scan_private_cuda',ext_modules=[CUDAExtension('selective_scan_private_cuda',[str(build/'selective_scan.cpp'),str(build/'selective_scan_bwd_fp32_real.cu')],include_dirs=include,extra_compile_args={'cxx':['-O3','-std=c++17'],'nvcc':flags})],cmdclass={'build_ext':BuildExtension.with_options(use_ninja=False)})
