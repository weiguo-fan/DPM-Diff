"""Original initialization and parameter-free channel normalization before logits."""
from torch import nn
from mamba_decoder_model import ASDiffusionModel as Original
class PatchChannelNorm(nn.Module):
    def __init__(self,channels):
        super().__init__();self.ln=nn.LayerNorm(channels,eps=1e-5,elementwise_affine=False)
    def forward(self,x):return self.ln(x.transpose(1,2)).transpose(1,2)
class ASDiffusionModel(Original):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.head_norm=PatchChannelNorm(args[1]['num_f_maps'])
        self.decoder.conv_out.register_forward_pre_hook(self._head_input)
    def _head_input(self,module,args):return (self.decoder.head_norm(args[0]),)
