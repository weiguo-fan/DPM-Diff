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


