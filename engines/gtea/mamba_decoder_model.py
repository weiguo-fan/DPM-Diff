"""6-layer P4 denoising decoder with parallel bidirectional Mamba and conditional attention."""
import os
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from mamba_ssm.modules.mamba_origin import Mamba
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from causal_conv1d import causal_conv1d_fn
from model import MixedConvAttentionLayerV2
from patch_label_model import ASDiffusionModel as P4Base

import json
from pathlib import Path
_SPEC=json.loads((Path(__file__).parent/'experiment.json').read_text())
DEPTH=4 if os.environ.get('M1_CHECK_BASELINE')=='1' else _SPEC['decoder_layers']
DILATIONS=[1,1,2,4,8,16][:DEPTH]
CALLS={'decoder_scan24':0,'conditioned_scan':0}

def scan(m,hidden,delta_add=None):
    b,l,_=hidden.shape
    xz=F.linear(hidden,m.in_proj.weight,m.in_proj.bias).transpose(1,2)
    x,z=xz.chunk(2,dim=1)
    # Explicit time-contiguous layout selects regular causal-conv backward.
    x=x.contiguous();z=z.contiguous()
    assert x.stride(-1)==1
    x=causal_conv1d_fn(x=x,weight=m.conv1d.weight[:,0,:],bias=m.conv1d.bias,activation='silu')
    dbl=m.x_proj(rearrange(x,'b d l -> (b l) d'))
    dt,B,C=torch.split(dbl,[m.dt_rank,m.d_state,m.d_state],dim=-1)
    dt=rearrange(F.linear(dt,m.dt_proj.weight),'(b l) d -> b d l',b=b,l=l).contiguous()
    if delta_add is not None:dt=dt+delta_add
    B=rearrange(B,'(b l) s -> b s l',b=b,l=l).contiguous()
    C=rearrange(C,'(b l) s -> b s l',b=b,l=l).contiguous()
    y=selective_scan_fn(x,dt,-torch.exp(m.A_log.float()),B,C,m.D.float(),z=z,
                        delta_bias=m.dt_proj.bias.float(),delta_softplus=True,return_last_state=False)
    CALLS['decoder_scan24']+=1
    if delta_add is not None:CALLS['conditioned_scan']+=1
    return m.out_proj(y.transpose(1,2))

class MambaCALayer(MixedConvAttentionLayerV2):
    def forward(self,x,x_cross):
        xd=self.dropout(x);cd=self.dropout(x_cross)
        s=self.mamba_ln(xd.transpose(1,2))
        add=None
        if hasattr(self,'condition_projection'):
            add=(.2*torch.tanh(self.delta_gate))*self.condition_projection(
                F.layer_norm(cd.transpose(1,2),(128,),eps=1e-5)).transpose(1,2)
        fw=scan(self.mamba,s,add)
        bw=scan(self.mamba,s.flip(1),None if add is None else add.flip(-1)).flip(1)
        u=self.mamba_fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        if add is not None:
            # Detached values from this forward only; no additional Scan.
            self.delta_statistics={'gate':self.delta_gate.detach(),
                'correction_rms':add.detach().square().mean().sqrt(),
                'correction_max':add.detach().abs().max()}
        return x+self.ffn_block(self.norm(u+self.attention(xd,cd)))

class ASDiffusionModel(P4Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.module.layers=nn.ModuleList(list(self.decoder.module.layers)[:DEPTH])
        for i,(layer,d) in enumerate(zip(self.decoder.module.layers,DILATIONS)):
            layer.__class__=MambaCALayer
            del layer.conv_block
            layer.dilation=d;layer.padding=(layer.kernel_size//2)*d;layer.attn_indices=None
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420170+i)
                layer.mamba_ln=nn.LayerNorm(24,eps=1e-5)
                layer.mamba=Mamba(d_model=24,d_state=16,d_conv=4,expand=1,use_fast_path=False)
                layer.mamba_fusion=nn.Linear(48,24)
        self.conditional_delta=os.environ.get('MAMBA_DECODER_VARIANT','M1')=='M2'
        if self.conditional_delta:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420174)
                for layer in self.decoder.module.layers:
                    layer.condition_projection=nn.Linear(128,24,bias=False)
                    nn.init.trunc_normal_(layer.condition_projection.weight,std=.02)
                    layer.delta_gate=nn.Parameter(torch.zeros(()))

    def get_mechanism_statistics(self):
        rows=super().get_mechanism_statistics()
        for i,layer in enumerate(self.decoder.module.layers):
            if hasattr(layer,'delta_statistics'):
                row={'kind':'decoder_condition_delta','layer':i+1,
                     **{k:float(v) for k,v in layer.delta_statistics.items()}}
                p=layer.condition_projection.weight
                row['projection_gradient_norm']=None if p.grad is None else float(p.grad.detach().norm())
                rows.append(row)
        return rows

