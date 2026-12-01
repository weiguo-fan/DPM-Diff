"""Video patch embedding, six encoder blocks, and overlap-add feature recovery."""
import sys
from pathlib import Path
import torch
from torch import nn
for name in ['mamba','causal-conv1d']:
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'third_party'/name))
from model import ASDiffusionModel as Baseline, BiMambaEncoderModule
from patch_ops import patches, overlap_add


class PurePatchPath(nn.Module):
    def __init__(self):
        super().__init__();self.enabled=True;self.last_statistics=[];self.last_features={}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420122)
            self.embed=nn.Linear(512,64)
            self.decode4=nn.Linear(64,512)
            self.decode6=nn.Linear(64,512)
            for module in [self.embed,self.decode4,self.decode6]:
                nn.init.trunc_normal_(module.weight,std=.02);nn.init.zeros_(module.bias)

    def decode(self,p,t,layer):
        projection=self.decode4 if layer==4 else self.decode6
        pieces=projection(p.transpose(1,2)).reshape(p.shape[0],p.shape[2],8,64)
        frame=overlap_add(pieces,t).transpose(1,2)
        with torch.no_grad():
            # Neighboring windows overlap in four actual positions. Ignore cropped copies.
            n=pieces.shape[1]
            if n>1:
                valid=(torch.arange(n-1,device=p.device)[:,None]*4+torch.arange(4,8,device=p.device)[None])<t
                difference=(pieces[:,:-1,4:]-pieces[:,1:,:4]).square().mean(-1)
                disagreement=(difference*valid[None]).sum()/(valid.sum().clamp_min(1)*p.shape[0])
            else:disagreement=pieces.new_tensor(0.)
            positions=torch.arange(pieces.shape[1],device=p.device)[:,None]*4+torch.arange(8,device=p.device)[None]
            valid=positions<t
            counts=valid.sum(-1).clamp_min(1)
            average=(pieces*valid[None,:,:,None]).sum(2)/counts[None,:,None]
            variance=((pieces-average[:,:,None]).square().mean(-1)*valid[None]).sum()/(valid.sum().clamp_min(1)*p.shape[0])
            stats=dict(layer=layer,patch_tokens=p.shape[-1],frame_tokens=t,patch_rms=float(p.square().mean().sqrt()),restored_rms=float(frame.square().mean().sqrt()),within_patch_position_std=float(variance.sqrt()),overlap_disagreement_rms=float(disagreement.sqrt()))
            self.last_statistics.append(stats)
        if self.training and torch.is_grad_enabled():
            if p.requires_grad:p.register_hook(lambda g,row=stats:row.update(patch_gradient_rms=float(g.detach().square().mean().sqrt())))
            if frame.requires_grad:frame.register_hook(lambda g,row=stats:row.update(restored_gradient_rms=float(g.detach().square().mean().sqrt())))
        return frame

    def forward(self,x,layers,feature_layer_indices):
        self.last_statistics=[];self.last_features={}
        if feature_layer_indices is not None and any(i not in [3,5] for i in feature_layer_indices):
            raise ValueError('Pure Patch model exposes restored L4/L6 only')
        t=x.shape[-1];p=self.embed(patches(x.transpose(1,2))).transpose(1,2)
        if p.shape[-1]<2:
            raise ValueError('Native Mamba Patch chain length N=1 unsupported; no synthetic tokens or approximate scan')
        for i,layer in enumerate(layers):
            p=layer(p)
            if i==3 and feature_layer_indices is not None and 3 in feature_layer_indices:
                self.last_features[3]=self.decode(p,t,4)
            if i==5:self.last_features[5]=self.decode(p,t,6)
        final=self.last_features[5]
        features=None if feature_layer_indices is None else torch.cat([self.last_features[i] for i in feature_layer_indices],1)
        # Keep only detached diagnostic views after creating the returned graph.
        self.last_features={i:v.detach() for i,v in self.last_features.items()}
        return final if feature_layer_indices is None else (final,features)


class PurePatchEncoder(BiMambaEncoderModule):
    def forward(self,x,feature_layer_indices=None):
        if not self.patch_path.enabled:return super().forward(x,feature_layer_indices)
        return self.patch_path(x,self.layers,feature_layer_indices)


class ASDiffusionModel(Baseline):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        encoder=self.encoder.encoder
        if len(encoder.layers)!=6:raise ValueError('Expected six original independent blocks')
        encoder.patch_path=PurePatchPath();encoder.__class__=PurePatchEncoder

    def set_patch_enabled(self,enabled):self.encoder.encoder.patch_path.enabled=bool(enabled)

    def get_mechanism_statistics(self):return self.encoder.encoder.patch_path.last_statistics

    def get_position_statistics(self):return []
