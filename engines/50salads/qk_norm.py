"""Parameter-free projected Q/K channel normalization; V and score scale unchanged."""
from torch.nn import functional as F
CALLS=0
def normalize_qk(x):
    global CALLS
    if x.ndim!=3 or x.shape[1]!=24:raise ValueError('Expected [B,24,N] projected Q/K')
    CALLS+=1
    return F.layer_norm(x.transpose(1,2),(24,),eps=1e-5).transpose(1,2)
