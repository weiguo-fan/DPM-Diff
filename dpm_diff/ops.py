"""Patch operations, boundary targets, attention masks, and deterministic CUDA interfaces."""


import torch
from torch.nn import functional as F

def patches(x):
    # x [B,T,64], flatten in chronological position then channel order.
    t = x.shape[1]
    if t < 1: raise ValueError('Empty video')
    n = 1 + (max(t-8, 0)+3)//4
    full = (n-1)*4+8
    # Same right replication, using a deterministic broadcast-reduction backward.
    padded = torch.cat([x,x[:,-1:].expand(-1,full-t,-1)],1).transpose(1,2)
    return padded.unfold(-1,8,4).permute(0,2,3,1).reshape(x.shape[0],n,8*x.shape[-1])


def overlap_add(z, t):
    # Deterministic overlap-add without CUDA atomic scatter reductions.
    b,n,_,c = z.shape
    extent = n*4+7
    pieces=[]; counts=[]
    for j in range(8):
        v = torch.cat([z[:,:,j,:].unsqueeze(2), z.new_zeros(b,n,3,c)],2).reshape(b,n*4,c)
        pieces.append(F.pad(v,(0,0,j,extent-n*4-j)))
        v = torch.cat([z.new_ones(1,n,1,1), z.new_zeros(1,n,3,1)],2).reshape(1,n*4,1)
        counts.append(F.pad(v,(0,0,j,extent-n*4-j)))
    return torch.stack(pieces).sum(0)[:,:t]/torch.stack(counts).sum(0)[:,:t].clamp_min(1)




from collections import Counter
import numpy as np

def p4(y):
    out=np.empty_like(y);stats=Counter()
    for start in range(0,len(y),4):
        part=y[start:start+4];counts=Counter(map(int,part));maximum=max(counts.values())
        winner=next(int(v) for v in part if counts[int(v)]==maximum)
        out[start:start+len(part)]=winner
        stats['patches']+=1;stats['mixed']+=len(counts)>1
        stats['tie_2_2']+=len(part)==4 and sorted(counts.values())==[2,2]
        stats['tail']+=len(part)<4
    return out,stats


"""Strict local masked softmax; invalid keys never enter the denominator."""
import torch
CALLS=0

def strict_masked_softmax(scores, valid, dim=-1):
    global CALLS
    CALLS+=1
    valid=torch.broadcast_to(valid.to(device=scores.device,dtype=torch.bool),scores.shape)
    any_valid=valid.any(dim=dim,keepdim=True)
    masked=scores.masked_fill(~valid,-torch.inf)
    safe=torch.where(any_valid,masked,torch.zeros_like(masked))
    return safe.softmax(dim=dim).masked_fill(~valid,0.)


"""Exact boundary BCE in log space; previous prediction is stop-gradient."""
import torch

IMPLEMENTATION = 'fp32_logdomain_exclusive_complement_v1'

def boundary_elementwise(logits, target):
    if logits.shape[1] < 2:
        raise ValueError('Boundary requires at least two classes')
    lp = logits.float().log_softmax(1)
    current, previous = lp[:, :, 1:], lp[:, :, :-1].detach()
    if target.shape != (logits.shape[0], 1, logits.shape[-1]-1):
        raise ValueError('Boundary target/time-axis mismatch')
    top, indices = previous.max(1, keepdim=True)
    mask = torch.zeros_like(previous, dtype=torch.bool).scatter_(1, indices, True)
    shifted = (previous-top).exp()
    # Except for the maximum class, the complement contains an exact 1 term.
    # For the maximum class, explicitly exclude it before logsumexp instead.
    complement = (shifted.sum(1, keepdim=True)-shifted).clamp_min(torch.finfo(torch.float32).tiny)
    excluded = previous.masked_fill(mask, -torch.inf).logsumexp(1, keepdim=True)
    log_complement = torch.where(mask, excluded, top+complement.log())
    log_change = (current+log_complement).logsumexp(1, keepdim=True)
    log_same = (current+previous).logsumexp(1, keepdim=True)
    return -target.float()*log_change-(1-target.float())*log_same

def boundary_reference(logits, target):
    """Independent FP64 enumeration, validation only (quadratic class space)."""
    lp = logits.double().log_softmax(1)
    current, previous = lp[:, :, 1:], lp[:, :, :-1].detach()
    pairs = current[:, :, None]+previous[:, None, :]
    diagonal = torch.eye(logits.shape[1], dtype=torch.bool, device=logits.device)[None, :, :, None]
    change = pairs.masked_fill(diagonal, -torch.inf).flatten(1, 2).logsumexp(1, keepdim=True)
    same = (current+previous).logsumexp(1, keepdim=True)
    return -target.double()*change-(1-target.double())*same

def boundary_legacy(logits, target):
    q = logits.float().softmax(1)
    prediction = 1-torch.einsum('bicl,bcjl->bijl', q[:, None, :, 1:], q[:, :, None, :-1].detach()).squeeze(1)
    return torch.nn.functional.binary_cross_entropy(prediction, target.float(), reduction='none')



from utils import DATASET
import ast, inspect, textwrap


class RegularGather7(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dim,index,dilation):
        if dim!=2 or x.ndim!=3:raise ValueError('Only three-dimensional decoder temporal gathers along dimension 2 are supported')
        t=index.numel()//7
        if index.numel()!=t*7 or x.shape[-1]!=t+6*dilation:raise ValueError('Unexpected regular seven-point Decoder topology')
        ctx.t=t;ctx.dilation=dilation
        return torch.index_select(x,dim,index)

    @staticmethod
    def backward(ctx,g):
        global GATHER_CALLS
        b,c,_=g.shape;t=ctx.t;d=ctx.dilation;s=t+6*d
        # Inverse contributions are g[t=p-j*d,j]. Reverse j to represent the
        # diagonal by positive strides; zero padding excludes nonexistent queries.
        padded=F.pad(g.reshape(b,c,t,7).flip(-1),(0,0,6*d,6*d))
        strides=padded.stride()
        contributions=padded.as_strided((b,c,s,7),(strides[0],strides[1],strides[2],strides[3]+d*strides[2]))
        result=contributions.sum(-1);GATHER_CALLS+=1
        return result,None,None,None

class RegularGatherGeneral(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,dim,index,dilation,kernel):
        if dim!=2 or x.ndim!=3 or kernel not in (5,7):raise ValueError('Expected Decoder K5/K7 temporal gather')
        t=index.numel()//kernel
        if index.numel()!=t*kernel or x.shape[-1]!=t+(kernel-1)*dilation:raise ValueError('Unexpected regular Decoder topology')
        ctx.t=t;ctx.dilation=dilation;ctx.kernel=kernel
        return torch.index_select(x,dim,index)
    @staticmethod
    def backward(ctx,g):
        global GATHER_CALLS
        b,c,_=g.shape;t=ctx.t;d=ctx.dilation;k=ctx.kernel;s=t+(k-1)*d
        padded=F.pad(g.reshape(b,c,t,k).flip(-1),(0,0,(k-1)*d,(k-1)*d))
        strides=padded.stride()
        contributions=padded.as_strided((b,c,s,k),(strides[0],strides[1],strides[2],strides[3]+d*strides[2]))
        GATHER_CALLS+=1
        return contributions.sum(-1),None,None,None,None

GATHER_CALLS = 0
_ORIGINAL_ATTENTION = None

def regular_select(x, dim, index, dilation, kernel):
    if DATASET == '50salads':
        return RegularGather7.apply(x, dim, index, dilation)
    return RegularGatherGeneral.apply(x, dim, index, dilation, kernel)


def activate_gather():
    global _ORIGINAL_ATTENTION
    import model
    cls=model.MixedConvAttentionLayerV2
    if _ORIGINAL_ATTENTION is not None:return
    _ORIGINAL_ATTENTION=cls.attention
    tree=ast.parse(textwrap.dedent(inspect.getsource(cls.attention)))
    class Rewrite(ast.NodeTransformer):
        def visit_Call(self,node):
            node=self.generic_visit(node)
            if isinstance(node.func,ast.Attribute) and isinstance(node.func.value,ast.Name) and node.func.value.id=='torch' and node.func.attr=='index_select':
                node.func=ast.Name(id='_regular_select',ctx=ast.Load())
                node.args.extend([ast.Attribute(value=ast.Name(id='self',ctx=ast.Load()),attr=x,ctx=ast.Load()) for x in ['dilation','kernel_size']])
            return node
    namespace=dict(cls.attention.__globals__,_regular_select=regular_select)
    exec(compile(ast.fix_missing_locations(Rewrite().visit(tree)),'<deterministic-K5-K7-gather>','exec'),namespace)
    cls.attention=namespace['attention']

def deactivate_gather():
    global _ORIGINAL_ATTENTION
    if _ORIGINAL_ATTENTION is not None:
        import model
        model.MixedConvAttentionLayerV2.attention=_ORIGINAL_ATTENTION;_ORIGINAL_ATTENTION=None

import torch
import selective_scan_cuda

_NATIVE=selective_scan_cuda.bwd
_ACTIVE=False
SCAN_CALLS=0


def deterministic_bwd(*args,**kwargs):
    global SCAN_CALLS
    if kwargs:raise ValueError('Expected positional arguments for the Selective Scan backward interface')
    u,delta,A,B,C=args[:5]
    if u.shape[0]!=1 or u.dtype!=torch.float32 or A.dtype!=torch.float32:
        raise ValueError('Validated deterministic backend requires batch-one real FP32')
    if B.ndim!=4 or C.ndim!=4 or B.shape[1]!=1 or C.shape[1]!=1:
        raise ValueError('Batch-one FP32 Scan backward requires one shared variable B/C group')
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
    SCAN_CALLS+=1
    return result


def activate():
    global _ACTIVE
    selective_scan_cuda.bwd=deterministic_bwd;_ACTIVE=True
    import os
    if os.environ.get('REPRO_REGULAR_GATHER')=='1':
        activate_gather()


def deactivate():
    global _ACTIVE
    selective_scan_cuda.bwd=_NATIVE;_ACTIVE=False
    deactivate_gather()


QK_CALLS = 0

def normalize_qk(x):
    global QK_CALLS
    channels = 128 if DATASET == 'breakfast' else 24
    if x.ndim != 3 or x.shape[1] != channels:
        raise ValueError(f'Expected [B,{channels},N] projected Q/K')
    QK_CALLS += 1
    return F.layer_norm(x.transpose(1,2),(channels,),eps=1e-5).transpose(1,2)
