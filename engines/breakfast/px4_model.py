import torch
from torch import nn
from model import ASDiffusionModel as Baseline,BiMambaEncoderModule
from patch_ops import patches,overlap_add

class PurePatchPath(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420220)
            self.embed=nn.Linear(2048,256)
            self.decode4=nn.Linear(256,2048)
            self.decode6=nn.Linear(256,2048)
            self.decode8=nn.Linear(256,2048)
            for m in [self.embed,self.decode4,self.decode6,self.decode8]:
                nn.init.trunc_normal_(m.weight,std=.02);nn.init.zeros_(m.bias)
    def decode(self,p,t,layer):
        z=getattr(self,'decode'+str(layer))(p.transpose(1,2)).reshape(p.shape[0],p.shape[-1],8,256)
        return overlap_add(z,t).transpose(1,2)
    def forward(self,x,layers,indices):
        t=x.shape[-1];p=self.embed(patches(x.transpose(1,2))).transpose(1,2)
        if p.shape[-1]<2:raise ValueError('Native Patch-Mamba requires N>=2; no synthetic tokens')
        features={}
        for i,layer in enumerate(layers):
            p=layer(p)
            if i in [3,5,7]:features[i]=self.decode(p,t,i+1)
        if indices is None:return features[7]
        if list(indices)!=[3,5,7]:raise ValueError('Expected Breakfast L4/L6/L8')
        return features[7],torch.cat([features[i] for i in indices],1)

class PurePatchEncoder(BiMambaEncoderModule):
    def forward(self,x,feature_layer_indices=None):
        return self.patch_path(x,self.layers,feature_layer_indices)

class ASDiffusionModel(Baseline):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        e=self.encoder.encoder
        if len(e.layers)!=8:raise ValueError('Expected eight independent encoder blocks')
        e.patch_path=PurePatchPath();e.__class__=PurePatchEncoder
    def get_mechanism_statistics(self):return []
