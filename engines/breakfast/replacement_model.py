import torch
from torch import nn
from model import SharedBiMambaBlock

class TemporalGRN(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.gamma=nn.Parameter(torch.zeros(1,channels,1))
        self.beta=nn.Parameter(torch.zeros(1,channels,1))
    def forward(self,x):
        response=torch.linalg.vector_norm(x,ord=2,dim=2,keepdim=True)
        normalized=response/(response.mean(1,keepdim=True)+1e-6)
        return x+self.gamma*(x*normalized)+self.beta

class ReplacementBlock(SharedBiMambaBlock):
    def forward(self,x):
        s=self.norm(self.local_frontend(x).transpose(1,2))
        fw=self.mamba(s);bw=self.mamba(s.flip(1)).flip(1)
        u=self.fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        return x+self.dropout(self.replacement(u))
