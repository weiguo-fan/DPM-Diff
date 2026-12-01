"""Exact boundary BCE in log space; previous prediction is stop-gradient."""
import torch

IMPLEMENTATION = 'fp32_logdomain_exclusive_complement_v1'

def elementwise(logits, target):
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

def reference(logits, target):
    """Independent FP64 enumeration, validation only (quadratic class space)."""
    lp = logits.double().log_softmax(1)
    current, previous = lp[:, :, 1:], lp[:, :, :-1].detach()
    pairs = current[:, :, None]+previous[:, None, :]
    diagonal = torch.eye(logits.shape[1], dtype=torch.bool, device=logits.device)[None, :, :, None]
    change = pairs.masked_fill(diagonal, -torch.inf).flatten(1, 2).logsumexp(1, keepdim=True)
    same = (current+previous).logsumexp(1, keepdim=True)
    return -target.double()*change-(1-target.double())*same

def legacy(logits, target):
    q = logits.float().softmax(1)
    prediction = 1-torch.einsum('bicl,bcjl->bijl', q[:, None, :, 1:], q[:, :, None, :-1].detach()).squeeze(1)
    return torch.nn.functional.binary_cross_entropy(prediction, target.float(), reduction='none')

