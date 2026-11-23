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
