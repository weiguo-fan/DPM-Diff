"""Batch-one FP32 Scan backward: private per-channel B/C gradients, fixed reduction.

The compiled extension and forward are unchanged. Broadcast B/C have zero group
stride, so inputs are not replicated. Native backward allocates dense private
gradients; one channel owns each group. Other atomic destinations have one writer
CTA for the actual batch-one RepeatB path. Refuse unsupported configurations.
"""
import torch
import selective_scan_cuda

_NATIVE=selective_scan_cuda.bwd
_ACTIVE=False
CALLS=0


def deterministic_bwd(*args,**kwargs):
    global CALLS
    if kwargs:raise ValueError('Expected the frozen positional Scan ABI')
    u,delta,A,B,C=args[:5]
    if u.shape[0]!=1 or u.dtype!=torch.float32 or A.dtype!=torch.float32:
        raise ValueError('Validated deterministic backend requires batch-one real FP32')
    if B.ndim!=4 or C.ndim!=4 or B.shape[1]!=1 or C.shape[1]!=1:
        raise ValueError('Validated RepeatB requires one shared variable B/C group')
    channels=u.shape[1]
    private_B=B.expand(-1,channels,-1,-1)
    private_C=C.expand(-1,channels,-1,-1)
    expanded=list(args);expanded[3]=private_B;expanded[4]=private_C
    import os
    native=_NATIVE
    if os.environ.get('REPRO_SCAN_IMPLEMENTATION')=='private_store':
        import selective_scan_private_cuda
        native=selective_scan_private_cuda.bwd
    result=list(native(*expanded))
    result[3]=result[3].sum(dim=1,keepdim=True)
    result[4]=result[4].sum(dim=1,keepdim=True)
    CALLS+=1
    return result


def activate():
    global _ACTIVE
    selective_scan_cuda.bwd=deterministic_bwd;_ACTIVE=True
    import os
    if os.environ.get('REPRO_REGULAR_GATHER')=='1':
        import regular_gather
        regular_gather.activate()


def deactivate():
    global _ACTIVE
    selective_scan_cuda.bwd=_NATIVE;_ACTIVE=False
    import sys
    if 'regular_gather' in sys.modules:sys.modules['regular_gather'].deactivate()
