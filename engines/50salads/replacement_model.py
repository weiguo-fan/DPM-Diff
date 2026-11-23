"""Six isolated LDF replacements. No model is constructed at import time."""
import json
from pathlib import Path
import torch
from torch import nn
from model import ASDiffusionModel as Baseline, SharedBiMambaBlock

ROOT=Path(__file__).resolve().parent
EXPECTED_PARAMETERS={'residual_ffn':1051878,'grn':1002726}


def valid_input(h, mask):
    if h.ndim!=3 or h.shape[1]!=64 or h.shape[2]<1:
        raise ValueError('Expected [B,64,T], T >= 1')
    valid=torch.ones_like(h[:,:1],dtype=torch.bool) if mask is None else mask.bool()
    if valid.shape!=h[:,:1].shape:
        raise ValueError('Mask must be [B,1,T]')
    return torch.where(valid,h,torch.zeros_like(h)),valid


def statistics(h,out,valid):
    with torch.no_grad():
        clean=h.detach();result=out.detach();n=(valid.sum()*h.shape[1]).clamp_min(1)
        return dict(scalars=torch.stack([clean.square().sum().div(n).sqrt(),
            result.square().sum().div(n).sqrt(),
            (result-clean).norm()/clean.norm().clamp_min(1e-30)]).detach())


class ResidualFFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1=nn.Conv1d(64,64,1,bias=True)
        self.act=nn.ReLU()
        self.fc2=nn.Conv1d(64,64,1,bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self.enabled=True
        self.last_statistics=None

    def forward(self,h,mask=None):
        clean,valid=valid_input(h,mask)
        if not self.enabled:
            self.last_statistics=None
            return clean
        out=torch.where(valid,clean+self.fc2(self.act(self.fc1(clean))),torch.zeros_like(clean))
        self.last_statistics=statistics(clean,out,valid)
        return out


class TemporalGRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma=nn.Parameter(torch.zeros(1,64,1))
        self.beta=nn.Parameter(torch.zeros(1,64,1))
        self.enabled=True
        self.last_statistics=None

    def forward(self,h,mask=None):
        clean,valid=valid_input(h,mask)
        if not self.enabled:
            self.last_statistics=None
            return clean
        # vector_norm has finite zero-input gradients; do not use a bare sqrt(sum).
        response=torch.linalg.vector_norm(clean,ord=2,dim=2,keepdim=True)
        normalized=response/(response.mean(dim=1,keepdim=True)+1e-6)
        out=torch.where(valid,clean+self.gamma*(clean*normalized)+self.beta,torch.zeros_like(clean))
        self.last_statistics=statistics(clean,out,valid)
        self.last_statistics.update(response=response.detach(),normalized_response=normalized.detach())
        return out


class ReplacementBlock(SharedBiMambaBlock):
    def forward(self,x):
        sequence=self.norm(self.local_frontend(x).transpose(1,2))
        forward=self.mamba(sequence)
        backward=torch.flip(self.mamba(torch.flip(sequence,[1])),[1])
        fused=self.fusion(torch.cat([forward,backward],dim=-1)).transpose(1,2)
        return x+self.dropout(self.replacement(fused))


class ASDiffusionModel(Baseline):
    def __init__(self,*args,replacement_mode=None,**kwargs):
        super().__init__(*args,**kwargs)
        mode=replacement_mode or json.loads((ROOT/'experiment.json').read_text())['replacement_mode']
        if mode not in EXPECTED_PARAMETERS:raise ValueError(mode)
        layers=self.encoder.encoder.layers
        if len(layers)!=6:raise ValueError('Expected six independent original Mamba layers')
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420084 if mode=='residual_ffn' else 420085)
            for layer in layers:
                if layer.residual_groupwise_ldf is None or layer.fusion is None:
                    raise ValueError('Expected original G8 LDF and concat-linear')
                layer.residual_groupwise_ldf=None
                layer.mamba_mode='bi'
                layer.replacement=ResidualFFN() if mode=='residual_ffn' else TemporalGRN()
                layer.__class__=ReplacementBlock
        self.replacement_mode=mode

    def set_replacement_enabled(self,enabled):
        for layer in self.encoder.encoder.layers:layer.replacement.enabled=bool(enabled)

    def get_mechanism_statistics(self):
        rows=[]
        for i,layer in enumerate(self.encoder.encoder.layers):
            module=layer.replacement;stat=module.last_statistics
            if stat is None:continue
            row=dict(layer=i+1,kind=self.replacement_mode,
                **dict(zip(['input_rms','output_rms','relative_correction_norm'],stat['scalars'].cpu().tolist())))
            if self.replacement_mode=='grn':
                row.update(gamma=module.gamma.detach().flatten().cpu().tolist(),
                    beta=module.beta.detach().flatten().cpu().tolist(),
                    response=stat['response'].squeeze(-1).cpu().tolist(),
                    normalized_response=stat['normalized_response'].squeeze(-1).cpu().tolist())
            rows.append(row)
        return rows
