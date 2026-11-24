"""Channel LayerNorm for projected queries and keys in 128-channel attention."""
from torch.nn import functional as F
CALLS=0
def normalize_qk(x):
 global CALLS
 if x.ndim!=3 or x.shape[1]!=128:raise ValueError('Expected [B,128,N] projected Q/K')
 CALLS+=1
 return F.layer_norm(x.transpose(1,2),(128,),eps=1e-5).transpose(1,2)
