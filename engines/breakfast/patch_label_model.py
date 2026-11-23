from stable_boundary import elementwise as boundary_elementwise
"""P4/S4 single-label diffusion, with the unchanged P8/S4 GRN Encoder."""
import numpy as np
import torch
from torch.nn import functional as F
from v2_model import ASDiffusionModel as BaseModel
from model import DecoderModel, denormalize
from dataset import get_boundary_seq
from scipy.ndimage import gaussian_filter1d
from p0_vote import p4

DILATIONS=(1,1,1,2,4,8,16,32)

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
    # Exact original floating boundary target construction; constant-class case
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

class ASDiffusionModel(BaseModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.num_classes!=48:raise ValueError('Fixed Breakfast/48-class experiment')
        self.decoder.__class__=PatchLabelDecoder
        self.decoder._cache_enabled=False;self.decoder._condition_cache=None
        for layer,d in zip(self.decoder.module.layers,DILATIONS):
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
        # Exact existing GTEA Encoder soft-label branch, including its original reduction.
        soft_event_gt=torch.clone(event_gt).float().cpu().numpy()
        for i in range(soft_event_gt.shape[1]):
            soft_event_gt[0,i]=gaussian_filter1d(soft_event_gt[0,i],soft_label)
        soft_event_gt=torch.from_numpy(soft_event_gt).to(self.device)
        encoder_ce_loss=(-soft_event_gt*F.log_softmax(encoder_out,1)).sum(0).sum(0).mean()
        encoder_mse_loss=torch.clamp(encoder_mse_criterion(F.log_softmax(encoder_out[:,:,1:],dim=1),F.log_softmax(encoder_out.detach()[:,:,:-1],dim=1)),min=0,max=16).mean()
        target,patch_boundary,weights=patch_targets(event_gt)
        event_diffused,noise,t=self.prepare_targets(target)
        # Original Frame GT/boundary are passed ONLY to the unchanged Frame
        # condition masking; noisy event and all Decoder losses use Patch GT.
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
