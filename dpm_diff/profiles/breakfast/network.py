"""Formal dataset model, preserving construction order and checkpoint keys."""
# Encoder blocks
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

# Video patches and layer recovery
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

class _PatchVideoModel(Baseline):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        e=self.encoder.encoder
        if len(e.layers)!=8:raise ValueError('Expected eight independent encoder blocks')
        e.patch_path=PurePatchPath();e.__class__=PurePatchEncoder
    def get_mechanism_statistics(self):return []


# Encoder construction
Base = _PatchVideoModel

class _GRNVideoModel(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for layer in self.encoder.encoder.layers:
            assert layer.residual_groupwise_ldf is not None
            layer.residual_groupwise_ldf=None;layer.mamba_mode='bi'
            layer.replacement=TemporalGRN(256);layer.__class__=ReplacementBlock


# Label patches and diffusion
from stable_boundary import elementwise as boundary_elementwise
"""P4/S4 label diffusion and supervision with a P8/S4 video encoder."""
import numpy as np
import torch
from torch.nn import functional as F
BaseModel = _GRNVideoModel
from model import DecoderModel, denormalize
from dataset import get_boundary_seq
from scipy.ndimage import gaussian_filter1d
from p0_vote import p4

_LABEL_BASE_DILATIONS=(1,1,1,2,4,8,16,32)

def valid_lengths(t,device):
    if t<1:raise ValueError('Empty video')
    return (t-torch.arange(0,t,4,device=device)).clamp_max(4).float()

def pool_condition(x):
    t=x.shape[-1];weights=valid_lengths(t,x.device)
    padded=F.pad(x,(0,(-t)%4))
    return padded.reshape(x.shape[0],x.shape[1],-1,4).sum(-1)/weights[None,None]

def patch_targets(event_gt):
    if event_gt.shape[0]!=1 or event_gt.shape[1]!=48:raise ValueError('Breakfast batch1/48-class path required')
    labels=event_gt.argmax(1).detach().cpu().numpy()[0]
    expanded,_=p4(labels)
    compact=expanded[::4].copy()
    # Boundary targets use floating-point labels; a constant-class sequence
    # is objectively boundary-free and avoids its min(empty)/division by zero.
    if np.any(compact[1:]!=compact[:-1]):
        boundary=get_boundary_seq(compact.astype(np.float64),boundary_smooth=.75)
    else:boundary=np.zeros(len(compact),dtype=np.float64)
    labels=torch.from_numpy(compact).long().to(event_gt.device)[None]
    target=F.one_hot(labels,event_gt.shape[1]).permute(0,2,1)
    boundary=torch.from_numpy(boundary).float().to(event_gt.device)[None,None]
    return target,boundary,valid_lengths(event_gt.shape[-1],event_gt.device)

def decoder_losses(logits,target,boundary,weights,ce,mse,bce,soft_target=None):
    if ce.weight is not None:raise ValueError('Decoder CE must be unweighted')
    n=logits.shape[-1]
    if n!=target.shape[-1] or n!=len(weights):raise ValueError('Patch supervision length mismatch')
    if soft_target is None:raise ValueError('Frame Gaussian pooled soft CE target required')
    ce_values=-(soft_target*F.log_softmax(logits.float(),1)).sum(1)
    loss_ce=(ce_values*weights).sum()/weights.sum()
    if n<2:
        zero=logits.sum()*0
        return dict(decoder_ce_loss=loss_ce,decoder_mse_loss=zero,decoder_boundary_loss=zero)
    smooth=torch.clamp(mse(F.log_softmax(logits[:,:,1:],1),F.log_softmax(logits.detach()[:,:,:-1],1)),min=0,max=16)
    adjacent=weights[1:]
    loss_smooth=(smooth*adjacent[None,None]).sum()/(logits.shape[1]*adjacent.sum())
    loss_boundary=(boundary_elementwise(logits,boundary[:,:,1:])*adjacent[None,None]).sum()/adjacent.sum()
    return dict(decoder_ce_loss=loss_ce,decoder_mse_loss=loss_smooth,decoder_boundary_loss=loss_boundary)

class PatchLabelDecoder(DecoderModel):
    def prepare_condition(self,x):
        if self._cache_enabled:
            if self.training or torch.is_grad_enabled():raise RuntimeError('DDIM-only condition cache')
            if self._condition_cache is None:self._condition_cache=(x,pool_condition(x))
            elif self._condition_cache[0] is not x:raise RuntimeError('Condition changed during DDIM')
            return self._condition_cache[1]
        return pool_condition(x)

    def forward(self,x,t,event):
        condition=self.prepare_condition(x)
        if condition.shape[-1]!=event.shape[-1]:raise ValueError('Frame condition/Patch state alignment failure')
        return super().forward(condition,t,event)

class _PatchDiffusionModel(BaseModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.num_classes!=48:raise ValueError('Fixed Breakfast/48-class experiment')
        self.decoder.__class__=PatchLabelDecoder
        self.decoder._cache_enabled=False;self.decoder._condition_cache=None
        for layer,d in zip(self.decoder.module.layers,_LABEL_BASE_DILATIONS):
            layer.dilation=d;layer.padding=(layer.kernel_size//2)*d
            layer.conv_block[0].dilation=(d,);layer.conv_block[0].padding=((layer.kernel_size//2)*d,)
            layer.attn_indices=None
        self.last_patch_supervision=None

    def get_mechanism_statistics(self):
        rows=super().get_mechanism_statistics()
        if self.last_patch_supervision is not None:rows.append(dict(kind='patch_supervision',**self.last_patch_supervision))
        return rows

    def get_training_loss(self,video_feats,event_gt,boundary_gt,
                          encoder_ce_criterion,encoder_mse_criterion,encoder_boundary_criterion,
                          decoder_ce_criterion,decoder_mse_criterion,decoder_boundary_criterion,soft_label):
        if soft_label != 4:raise ValueError('Breakfast Encoder soft_label=4; Decoder hard Patch labels')
        if self.use_instance_norm:video_feats=self.ins_norm(video_feats)
        encoder_out,backbone_feats=self.encoder(video_feats,get_features=True)
        # Gaussian soft-label supervision for the encoder.
        soft_event_gt=torch.clone(event_gt).float().cpu().numpy()
        for i in range(soft_event_gt.shape[1]):
            soft_event_gt[0,i]=gaussian_filter1d(soft_event_gt[0,i],soft_label)
        soft_event_gt=torch.from_numpy(soft_event_gt).to(self.device)
        encoder_ce_loss=(-soft_event_gt*F.log_softmax(encoder_out,1)).sum(0).sum(0).mean()
        encoder_mse_loss=torch.clamp(encoder_mse_criterion(F.log_softmax(encoder_out[:,:,1:],dim=1),F.log_softmax(encoder_out.detach()[:,:,:-1],dim=1)),min=0,max=16).mean()
        target,patch_boundary,weights=patch_targets(event_gt)
        event_diffused,noise,t=self.prepare_targets(target)
        # Mask frame-wise conditions before pooling; diffusion states and decoder
        # supervision are constructed on the label-patch axis.
        event_out=self.forward(backbone_feats,t,event_diffused,event_gt,boundary_gt)
        terms=decoder_losses(event_out,target,patch_boundary,weights,decoder_ce_criterion,decoder_mse_criterion,decoder_boundary_criterion,soft_target=pool_condition(soft_event_gt))
        self.last_patch_supervision=dict(frame_length=event_gt.shape[-1],patch_length=target.shape[-1],tail_length=int(weights[-1].item()),ce_denominator=float(weights.sum().item()),adjacent_denominator=float(weights[1:].sum().item()),boundary_sigma=.75,noise_shape=list(noise.shape),losses={k:float(v.detach()) for k,v in terms.items()})
        return dict(encoder_ce_loss=encoder_ce_loss,encoder_mse_loss=encoder_mse_loss,encoder_boundary_loss=torch.tensor(0,device=self.device),**terms)

    @torch.no_grad()
    def ddim_sample(self,video_feats,seed=None):
        if self.decoder._cache_enabled:raise RuntimeError('Nested DDIM cache')
        self.decoder._cache_enabled=True
        try:return self._ddim_patch(video_feats,seed)
        finally:self.decoder._condition_cache=None;self.decoder._cache_enabled=False

    @torch.no_grad()
    def _ddim_patch(self,video_feats,seed=None):
        if self.use_instance_norm:video_feats=self.ins_norm(video_feats)
        encoder_out,backbone_feats=self.encoder(video_feats,get_features=True)
        generator=None
        if seed is not None:
            generator=torch.Generator(device=self.device);generator.manual_seed(int(seed))
        shape=(video_feats.shape[0],self.num_classes,(video_feats.shape[2]+3)//4)
        total_timesteps,sampling_timesteps,eta=self.num_timesteps,self.sampling_timesteps,self.ddim_sampling_eta
        times=torch.linspace(-1,total_timesteps-1,steps=sampling_timesteps+1)
        times=list(reversed(times.int().tolist()));time_pairs=list(zip(times[:-1],times[1:]))
        x_time=torch.randn(shape,device=self.device,generator=generator)
        for time,time_next in time_pairs:
            time_cond=torch.full((1,),time,device=self.device,dtype=torch.long)
            pred_noise,x_start=self.model_predictions(backbone_feats,x_time,time_cond)
            x_return=torch.clone(x_start)
            if time_next<0:
                x_time=x_start;continue
            alpha=self.alphas_cumprod[time];alpha_next=self.alphas_cumprod[time_next]
            sigma=eta*((1-alpha/alpha_next)*(1-alpha_next)/(1-alpha)).sqrt()
            c=(1-alpha_next-sigma**2).sqrt()
            noise=torch.randn(x_time.shape,device=self.device,dtype=x_time.dtype,generator=generator)
            x_time=x_start*alpha_next.sqrt()+c*pred_noise+sigma*noise
        x_return=denormalize(x_return,self.scale)
        return x_return.repeat_interleave(4,dim=-1)[:,:,:video_feats.shape[-1]]


# Parallel conditional denoising
"""8-layer P4 denoising decoder with parallel bidirectional Mamba and conditional attention."""
import os
import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange
from mamba_ssm.modules.mamba_origin import Mamba
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from causal_conv1d import causal_conv1d_fn
from model import MixedConvAttentionLayerV2
P4Base = _PatchDiffusionModel

CALLS={'decoder_scan24':0,'conditioned_scan':0}

def scan(m,hidden,delta_add=None):
    b,l,_=hidden.shape
    xz=F.linear(hidden,m.in_proj.weight,m.in_proj.bias).transpose(1,2)
    x,z=xz.chunk(2,dim=1)
    # Explicit time-contiguous layout selects regular causal-conv backward.
    x=x.contiguous();z=z.contiguous()
    assert x.stride(-1)==1
    x=causal_conv1d_fn(x=x,weight=m.conv1d.weight[:,0,:],bias=m.conv1d.bias,activation='silu')
    dbl=m.x_proj(rearrange(x,'b d l -> (b l) d'))
    dt,B,C=torch.split(dbl,[m.dt_rank,m.d_state,m.d_state],dim=-1)
    dt=rearrange(F.linear(dt,m.dt_proj.weight),'(b l) d -> b d l',b=b,l=l).contiguous()
    if delta_add is not None:dt=dt+delta_add
    B=rearrange(B,'(b l) s -> b s l',b=b,l=l).contiguous()
    C=rearrange(C,'(b l) s -> b s l',b=b,l=l).contiguous()
    y=selective_scan_fn(x,dt,-torch.exp(m.A_log.float()),B,C,m.D.float(),z=z,
                        delta_bias=m.dt_proj.bias.float(),delta_softplus=True,return_last_state=False)
    CALLS['decoder_scan24']+=1
    if delta_add is not None:CALLS['conditioned_scan']+=1
    return m.out_proj(y.transpose(1,2))

class MambaCALayer(MixedConvAttentionLayerV2):
    def forward(self,x,x_cross):
        xd=self.dropout(x);cd=self.dropout(x_cross)
        s=self.mamba_ln(xd.transpose(1,2))
        add=None
        if hasattr(self,'condition_projection'):
            add=(.2*torch.tanh(self.delta_gate))*self.condition_projection(
                F.layer_norm(cd.transpose(1,2),(128,),eps=1e-5)).transpose(1,2)
        fw=scan(self.mamba,s,add)
        bw=scan(self.mamba,s.flip(1),None if add is None else add.flip(-1)).flip(1)
        u=self.mamba_fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        if add is not None:
            # Detached values from this forward only; no additional Scan.
            self.delta_statistics={'gate':self.delta_gate.detach(),
                'correction_rms':add.detach().square().mean().sqrt(),
                'correction_max':add.detach().abs().max()}
        return x+self.ffn_block(self.norm(u+self.attention(xd,cd)))

class _ParallelDiffusionModel(P4Base):
    def __init__(self,*args,**kwargs):
        layers=int(args[2]['decoder_actual_layers'])
        super().__init__(*args,**kwargs)
        self.decoder.module.layers=nn.ModuleList(list(self.decoder.module.layers)[:layers])
        for i,(layer,d) in enumerate(zip(self.decoder.module.layers,[1,1,2,4,8,16,32,64][:layers])):
            layer.__class__=MambaCALayer
            del layer.conv_block
            layer.dilation=d;layer.padding=(layer.kernel_size//2)*d;layer.attn_indices=None
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420230+i)
                layer.mamba_ln=nn.LayerNorm(128,eps=1e-5)
                layer.mamba=Mamba(d_model=128,d_state=16,d_conv=4,expand=1,use_fast_path=False)
                layer.mamba_fusion=nn.Linear(256,128)
        self.conditional_delta=False

    def get_mechanism_statistics(self):
        rows=super().get_mechanism_statistics()
        for i,layer in enumerate(self.decoder.module.layers):
            if hasattr(layer,'delta_statistics'):
                row={'kind':'decoder_condition_delta','layer':i+1,
                     **{k:float(v) for k,v in layer.delta_statistics.items()}}
                p=layer.condition_projection.weight
                row['projection_gradient_norm']=None if p.grad is None else float(p.grad.detach().norm())
                rows.append(row)
        return rows



# Classification head
"""Original initialization and parameter-free channel normalization before logits."""
from torch import nn
Original = _ParallelDiffusionModel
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

