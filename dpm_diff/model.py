from ops import normalize_qk, strict_masked_softmax
import copy
import math
import torch
import random
import numpy as np
import time as Time
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d

try:
    from mamba_ssm.modules.mamba_origin import Mamba
except ImportError as exc:
    raise ImportError(
        "DPM-Diff requires the vendored Mamba extension. "
        "Run python kernels/install.py before training or testing."
    ) from exc

# Modified from DiffusionDet and pytorch-diffusion-model

########################################################################################

def get_timestep_embedding(timesteps, embedding_dim): # for diffusion model
    # timesteps: batch,
    # out:       batch, embedding_dim
    """
    This matches the implementation in Denoising Diffusion Probabilistic Models:
    From Fairseq.
    Build sinusoidal embeddings.
    This matches the implementation in tensor2tensor, but differs slightly
    from the description in Section 3.5 of "Attention Is All You Need".
    """
    assert len(timesteps.shape) == 1

    half_dim = embedding_dim // 2
    emb = math.log(10000) / (half_dim - 1)
    emb = torch.exp(torch.arange(half_dim, dtype=torch.float32) * -emb)
    emb = emb.to(device=timesteps.device)
    emb = timesteps.float()[:, None] * emb[None, :]
    emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
    if embedding_dim % 2 == 1:  # zero pad
        emb = torch.nn.functional.pad(emb, (0,1,0,0))
    return emb

def swish(x):
    return x * torch.sigmoid(x)

def extract(a, t, x_shape):
    """extract the appropriate  t  index for a batch of indices"""
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))

def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule
    as proposed in https://openreview.net/forum?id=-NEXDKk8gZ
    """
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)

def normalize(x, scale): # [0,1] > [-scale, scale]
    x = (x * 2 - 1.) * scale
    return x

def denormalize(x, scale): #  [-scale, scale] > [0,1]
    x = ((x / scale) + 1) / 2  
    return x

######################################################################################

class BaseDiffusionModel(nn.Module):
    def __init__(self, encoder_params, decoder_params, diffusion_params, num_classes, device):
        super(BaseDiffusionModel, self).__init__()

        self.device = device
        self.num_classes = num_classes

        timesteps = diffusion_params['timesteps']
        betas = cosine_beta_schedule(timesteps)  # torch.Size([1000])
        alphas = 1. - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)

        self.sampling_timesteps = diffusion_params['sampling_timesteps']
        assert self.sampling_timesteps <= timesteps
        self.ddim_sampling_eta = diffusion_params['ddim_sampling_eta']
        self.scale = diffusion_params['snr_scale']

        self.register_buffer('betas', betas)
        self.register_buffer('alphas_cumprod', alphas_cumprod)
        self.register_buffer('alphas_cumprod_prev', alphas_cumprod_prev)

        # calculations for diffusion q(x_t | x_{t-1}) and others

        self.register_buffer('sqrt_alphas_cumprod', torch.sqrt(alphas_cumprod))
        self.register_buffer('sqrt_one_minus_alphas_cumprod', torch.sqrt(1. - alphas_cumprod))
        self.register_buffer('log_one_minus_alphas_cumprod', torch.log(1. - alphas_cumprod))
        self.register_buffer('sqrt_recip_alphas_cumprod', torch.sqrt(1. / alphas_cumprod))
        self.register_buffer('sqrt_recipm1_alphas_cumprod', torch.sqrt(1. / alphas_cumprod - 1))

        # calculations for posterior q(x_{t-1} | x_t, x_0)

        posterior_variance = betas * (1. - alphas_cumprod_prev) / (1. - alphas_cumprod)

        # above: equal to 1. / (1. / (1. - alpha_cumprod_tm1) + alpha_t / beta_t)

        self.register_buffer('posterior_variance', posterior_variance)

        # below: log calculation clipped because the posterior variance is 0 at the beginning of the diffusion chain

        self.register_buffer('posterior_log_variance_clipped', torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer('posterior_mean_coef1', betas * torch.sqrt(alphas_cumprod_prev) / (1. - alphas_cumprod))
        self.register_buffer('posterior_mean_coef2',
                             (1. - alphas_cumprod_prev) * torch.sqrt(alphas) / (1. - alphas_cumprod))

        ################################################################

        self.detach_decoder = diffusion_params['detach_decoder']
        self.cond_types = diffusion_params['cond_types']

        self.use_instance_norm = encoder_params['use_instance_norm']
        if self.use_instance_norm:
            self.ins_norm = nn.InstanceNorm1d(encoder_params['input_dim'], track_running_stats=False)

        decoder_params['input_dim'] = len([i for i in encoder_params['feature_layer_indices'] if i not in [-1, -2]]) * encoder_params['num_f_maps']
        if -1 in encoder_params['feature_layer_indices']: # -1 means "video feature"
            decoder_params['input_dim'] += encoder_params['input_dim']
        if -2 in encoder_params['feature_layer_indices']: # -2 means "encoder prediction"
            decoder_params['input_dim'] += self.num_classes

        decoder_params['num_classes'] = num_classes
        encoder_params['num_classes'] = num_classes
        encoder_params.pop('use_instance_norm')

        self.encoder = EncoderModel(**encoder_params)
        self.decoder = DecoderModel(**decoder_params)

    def predict_noise_from_start(self, x_t, t, x0):
        return (
            (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) /
            extract(self.sqrt_recipm1_alphas_cumprod, t, x_t.shape)
        )

    def q_sample(self, x_start, t, noise=None): # forward diffusion
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)

        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise
    
    def model_predictions(self, backbone_feats, x, t):

        x_m = torch.clamp(x, min=-1 * self.scale, max=self.scale) # [-scale, +scale]
        x_m = denormalize(x_m, self.scale)                        # [0, 1]

        assert(x_m.max() <= 1 and x_m.min() >= 0)
        x_start = self.decoder(backbone_feats, t, x_m.float()) # torch.Size([1, C, T])
        x_start = F.softmax(x_start, 1)
        assert(x_start.max() <= 1 and x_start.min() >= 0)

        x_start = normalize(x_start, self.scale)                              # [-scale, +scale]
        x_start = torch.clamp(x_start, min=-1 * self.scale, max=self.scale)
        
        pred_noise = self.predict_noise_from_start(x, t, x_start)

        return pred_noise, x_start
        

    def prepare_targets(self, event_gt):

        # event_gt: normalized [0, 1]

        assert(event_gt.max() <= 1 and event_gt.min() >= 0)

        t = torch.randint(0, self.num_timesteps, (1,), device=self.device).long()

        noise = torch.randn(size=event_gt.shape, device=self.device)

        x_start = (event_gt * 2. - 1.) * self.scale  #[-scale, +scale]

        # noise sample
        x = self.q_sample(x_start=x_start, t=t, noise=noise)

        x = torch.clamp(x, min=-1 * self.scale, max=self.scale)
        event_diffused = ((x / self.scale) + 1) / 2.           # normalized [0, 1]

        return event_diffused, noise, t

    
    def forward(self, backbone_feats, t, event_diffused, event_gt=None, boundary_gt=None): # only for train

        if self.detach_decoder:
            backbone_feats = backbone_feats.detach()

        assert(event_diffused.max() <= 1 and event_diffused.min() >= 0)
    
        cond_type = random.choice(self.cond_types)

        if cond_type == 'full':
            event_out = self.decoder(backbone_feats, t, event_diffused.float())
        
        elif cond_type == 'zero':
            event_out = self.decoder(torch.zeros_like(backbone_feats), t, event_diffused.float())
        
        elif cond_type == 'boundary05-':
            feature_mask = (boundary_gt < 0.5).float() # maybe try 0.1
            event_out = self.decoder(feature_mask * backbone_feats, t, event_diffused.float())

        elif cond_type == 'boundary03-':
            feature_mask = (boundary_gt < 0.3).float() # maybe try 0.1
            event_out = self.decoder(feature_mask * backbone_feats, t, event_diffused.float())

        elif cond_type == 'segment=1':
            event_gt = torch.argmax(event_gt, dim=1, keepdim=True).long() # 1, 1, T
            events = torch.unique(event_gt)
            random_event = np.random.choice(events.cpu().numpy())
            feature_mask = (event_gt != random_event).float()
            event_out = self.decoder(feature_mask * backbone_feats, t, event_diffused.float())

        elif cond_type == 'segment=2':
            event_gt = torch.argmax(event_gt, dim=1, keepdim=True).long() # 1, 1, T
            events = torch.unique(event_gt)
            random_event_1 = np.random.choice(events.cpu().numpy())
            random_event_2 = np.random.choice(events.cpu().numpy())
            feature_mask = (event_gt != random_event_1).float() * (event_gt != random_event_2).float()
            event_out = self.decoder(feature_mask * backbone_feats, t, event_diffused.float())

        else:
            raise Exception('Invalid Cond Type')

        return event_out





########################################################################################
# Encoder and Decoder are adapted from ASFormer. 
# Compared to ASFormer, the main difference is that this version applies attention in a similar manner as dilated temporal convolutions.
# This difference does not change performance evidently in preliminary experiments.


class MultiScaleDepthwiseFrontend(nn.Module):
    """Lightweight local temporal frontend used before the S6 sequence mixer."""

    def __init__(self, d_model):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Conv1d(d_model, d_model, kernel_size, padding=kernel_size // 2,
                      groups=d_model, bias=False)
            for kernel_size in (1, 3, 5)
        ])
        self.project = nn.Conv1d(d_model * len(self.branches), d_model, 1, bias=False)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.project(torch.cat([branch(x) for branch in self.branches], dim=1)))


class SingleDepthwiseFrontend(nn.Module):
    """Single-kernel local temporal baseline for the multi-scale frontend."""

    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1,
                              groups=d_model, bias=False)
        self.activation = nn.GELU()

    def forward(self, x):
        return self.activation(self.conv(x))


class MultiScaleDilatedDepthwiseFrontend(nn.Module):
    """Multi-scale dilated local temporal frontend placed immediately before Mamba."""

    def __init__(self, d_model, dilations=(1, 2, 4)):
        super().__init__()
        self.d_model = d_model
        self.dilations = tuple(dilations)
        self.branches = nn.ModuleList([
            nn.Conv1d(
                d_model, d_model, kernel_size=3, dilation=dilation, padding=dilation,
                groups=d_model, bias=False,
            ) for dilation in self.dilations
        ])
        self.project = nn.Conv1d(d_model * len(self.dilations), d_model, kernel_size=1, bias=False)
        self.activation = nn.GELU()

    def forward(self, x):
        """Map ``[B, D, T]`` to ``[B, D, T]`` without an internal residual path."""
        if x.ndim != 3 or x.shape[1] != self.d_model:
            raise AssertionError(f"Expected [B, {self.d_model}, T], got {tuple(x.shape)}")
        x_multi = torch.cat([branch(x) for branch in self.branches], dim=1)
        if x_multi.shape[-1] != x.shape[-1]:
            raise AssertionError('Dilated depthwise branches must preserve temporal length.')
        output = self.activation(self.project(x_multi))
        if output.shape != x.shape:
            raise AssertionError('MSDW-TCN frontend changed the input shape.')
        return output


class DirectionGate(nn.Module):
    """Learn a per-timestep direction weight for causal forward/backward features."""

    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Conv1d(d_model * 2, 1, kernel_size=1)

    def forward(self, forward, backward):
        gate_input = torch.cat([forward, backward], dim=-1).transpose(1, 2)
        return torch.sigmoid(self.proj(gate_input)).transpose(1, 2)


class BackwardDiagonalMask(nn.Module):
    """Approximate removal of backward self-information by shifting future context."""

    def forward(self, backward):
        return torch.cat([backward[:, 1:, :], torch.zeros_like(backward[:, :1, :])], dim=1)


class DiagonalFusionGate(nn.Module):
    """Produce per-timestep softmax weights for forward, backward, and fused features."""

    def __init__(self, d_model):
        super().__init__()
        self.proj = nn.Conv1d(d_model * 2, 3, kernel_size=1)

    def forward(self, forward, backward):
        gate_input = torch.cat([forward, backward], dim=-1).transpose(1, 2)
        return F.softmax(self.proj(gate_input).transpose(1, 2), dim=-1)


class ResidualGroupwiseLDF(nn.Module):
    """Baseline-initialized, groupwise forward/backward residual fusion.

    ``alpha`` starts at zero, making this module exactly equivalent to the
    established concat-linear fusion at initialization.  Directional weights
    are learned separately for each temporal position and channel group.
    """

    def __init__(self, d_model, group_count):
        super().__init__()
        if d_model % group_count != 0:
            raise ValueError(f"d_model={d_model} must be divisible by group_count={group_count}")
        self.d_model = d_model
        self.group_count = group_count
        self.channels_per_group = d_model // group_count
        self.gate = nn.Conv1d(d_model * 2, group_count * 2, kernel_size=1)
        self.alpha = nn.Parameter(torch.zeros(1))
        self.last_weights = None
        self.last_norms = None

    def forward(self, forward, backward, baseline):
        # [B, T, 2D] -> [B, T, G, 2], normalized over forward/backward.
        logits = self.gate(torch.cat([forward, backward], dim=-1).transpose(1, 2))
        weights = F.softmax(logits.transpose(1, 2).reshape(
            forward.shape[0], forward.shape[1], self.group_count, 2), dim=-1)
        forward_groups = forward.reshape(forward.shape[0], forward.shape[1], self.group_count,
                                         self.channels_per_group)
        backward_groups = backward.reshape(backward.shape[0], backward.shape[1], self.group_count,
                                           self.channels_per_group)
        directional = (weights[..., 0:1] * forward_groups + weights[..., 1:2] * backward_groups)
        directional = directional.reshape_as(baseline)
        fused = baseline + torch.tanh(self.alpha) * (directional - baseline)
        self.last_weights = weights.detach()
        self.last_norms = {
            "forward": forward.detach().norm(dim=-1).mean(),
            "backward": backward.detach().norm(dim=-1).mean(),
            "baseline": baseline.detach().norm(dim=-1).mean(),
            "directional": directional.detach().norm(dim=-1).mean(),
        }
        return fused


class SharedBiMambaBlock(nn.Module):
    """Temporal Mamba block supporting legacy Bi, uni, causal Bi, and adaptive fusion."""

    def __init__(self, d_model, d_state, d_conv, expand, dropout_rate,
                 fusion_type="average", local_frontend="none", mamba_mode="bi",
                 group_count=8, residual_ldf_enabled=False):
        super().__init__()
        if fusion_type not in {"average", "concat_linear"}:
            raise ValueError(f"Unsupported fusion_type: {fusion_type}")
        if local_frontend not in {
            "none", "single_depthwise", "multiscale_depthwise", "multiscale_dilated_depthwise",
        }:
            raise ValueError(f"Unsupported local_frontend: {local_frontend}")
        if mamba_mode not in {
            "bi", "uni", "causal_bi", "adaptive_causal",
            "diagonal_mask", "learnable_diagonal_fusion", "residual_groupwise_ldf",
        }:
            raise ValueError(f"Unsupported mamba_mode: {mamba_mode}")
        if mamba_mode == "adaptive_causal" and fusion_type != "average":
            raise ValueError("adaptive_causal uses DirectionGate and requires fusion_type='average'")
        if mamba_mode == "learnable_diagonal_fusion" and fusion_type != "concat_linear":
            raise ValueError("learnable_diagonal_fusion requires fusion_type='concat_linear'")
        if mamba_mode == "residual_groupwise_ldf" and fusion_type != "concat_linear":
            raise ValueError("residual_groupwise_ldf requires fusion_type='concat_linear'")
        if mamba_mode == "residual_groupwise_ldf" and not residual_ldf_enabled:
            raise ValueError("residual_groupwise_ldf requires mamba_residual_ldf_enabled=true")
        if local_frontend == "multiscale_depthwise":
            self.local_frontend = MultiScaleDepthwiseFrontend(d_model)
        elif local_frontend == "multiscale_dilated_depthwise":
            self.local_frontend = MultiScaleDilatedDepthwiseFrontend(d_model)
        elif local_frontend == "single_depthwise":
            self.local_frontend = SingleDepthwiseFrontend(d_model)
        else:
            self.local_frontend = nn.Identity()
        self.norm = nn.LayerNorm(d_model)
        self.mamba_mode = mamba_mode
        self.fusion_type = fusion_type
        if mamba_mode in {"bi", "uni", "diagonal_mask", "learnable_diagonal_fusion", "residual_groupwise_ldf"}:
            # Keep the legacy module name and construction unchanged for checkpoint compatibility.
            self.mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        else:
            self.forward_mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
            self.backward_mamba = Mamba(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
            )
        self.fusion = nn.Linear(d_model * 2, d_model) if (
            mamba_mode in {"bi", "causal_bi", "diagonal_mask", "residual_groupwise_ldf"} and fusion_type == "concat_linear"
        ) else None
        self.direction_gate = DirectionGate(d_model) if mamba_mode == "adaptive_causal" else None
        self.backward_diagonal_mask = BackwardDiagonalMask() if mamba_mode == "diagonal_mask" else None
        self.diagonal_fusion_gate = DiagonalFusionGate(d_model) if mamba_mode == "learnable_diagonal_fusion" else None
        self.diagonal_fusion = nn.Linear(d_model * 2, d_model) if mamba_mode == "learnable_diagonal_fusion" else None
        # Preserve the baseline RNG stream for all later encoder/decoder modules.
        # This permits a same-seed, alpha=0 equality check against concat-linear.
        if mamba_mode == "residual_groupwise_ldf":
            rng_state = torch.get_rng_state()
            self.residual_groupwise_ldf = ResidualGroupwiseLDF(d_model, group_count)
            torch.set_rng_state(rng_state)
        else:
            self.residual_groupwise_ldf = None
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        residual = x
        sequence = self.norm(self.local_frontend(x).transpose(1, 2))
        if self.mamba_mode == "uni":
            fused = self.mamba(sequence)
        elif self.mamba_mode in {"bi", "diagonal_mask", "learnable_diagonal_fusion", "residual_groupwise_ldf"}:
            forward = self.mamba(sequence)
            backward = torch.flip(self.mamba(torch.flip(sequence, dims=[1])), dims=[1])
            if self.mamba_mode == "bi":
                fused = 0.5 * (forward + backward) if self.fusion is None else self.fusion(torch.cat([forward, backward], dim=-1))
            elif self.mamba_mode == "diagonal_mask":
                backward = self.backward_diagonal_mask(backward)
                fused = 0.5 * (forward + backward) if self.fusion is None else self.fusion(torch.cat([forward, backward], dim=-1))
            elif self.mamba_mode == "residual_groupwise_ldf":
                baseline = self.fusion(torch.cat([forward, backward], dim=-1))
                fused = self.residual_groupwise_ldf(forward, backward, baseline)
            else:
                weights = self.diagonal_fusion_gate(forward, backward)
                fused_feature = self.diagonal_fusion(torch.cat([forward, backward], dim=-1))
                fused = (
                    weights[..., 0:1] * forward
                    + weights[..., 1:2] * backward
                    + weights[..., 2:3] * fused_feature
                )
        else:
            forward = self.forward_mamba(sequence)
            backward = torch.flip(self.backward_mamba(torch.flip(sequence, dims=[1])), dims=[1])
            if self.mamba_mode == "causal_bi":
                fused = 0.5 * (forward + backward) if self.fusion is None else self.fusion(torch.cat([forward, backward], dim=-1))
            else:
                alpha = self.direction_gate(forward, backward)
                fused = alpha * forward + (1.0 - alpha) * backward
        return residual + self.dropout(fused.transpose(1, 2))


class BiMambaEncoderModule(nn.Module):
    def __init__(self, num_layers, num_f_maps, d_state, d_conv, expand, dropout_rate,
                 share_across_layers=False, fusion_type="average", local_frontend="none",
                 mamba_mode="bi", group_count=8, residual_ldf_enabled=False):
        super().__init__()
        self.num_layers = num_layers
        block_args = (num_f_maps, d_state, d_conv, expand, dropout_rate, fusion_type, local_frontend,
                      mamba_mode, group_count, residual_ldf_enabled)
        self.share_across_layers = share_across_layers
        if share_across_layers:
            self.shared_layer = SharedBiMambaBlock(*block_args)
            self.layers = None
        else:
            self.layers = nn.ModuleList([SharedBiMambaBlock(*block_args) for _ in range(num_layers)])

    def forward(self, x, feature_layer_indices=None):
        features = []
        layers = [self.shared_layer] * self.num_layers if self.share_across_layers else self.layers
        for layer_id, layer in enumerate(layers):
            x = layer(x)
            if feature_layer_indices is not None and layer_id in feature_layer_indices:
                features.append(x)
        if feature_layer_indices is None:
            return x
        return x, torch.cat(features, dim=1) if features else None


class EncoderModel(nn.Module):
    def __init__(self, num_layers, num_f_maps, input_dim, num_classes, kernel_size, 
                 normal_dropout_rate, channel_dropout_rate, temporal_dropout_rate,
                 feature_layer_indices=None, mamba_d_state=16, mamba_d_conv=4,
                 mamba_expand=1, mamba_share_across_layers=False,
                 mamba_fusion_type="average", mamba_local_frontend="none",
                 mamba_mode="bi", mamba_group_count=8, mamba_residual_ldf_enabled=False):
        super(EncoderModel, self).__init__()
        
        self.num_classes = num_classes
        self.feature_layer_indices = feature_layer_indices
        
        self.dropout_channel = nn.Dropout2d(p=channel_dropout_rate)
        self.dropout_temporal = nn.Dropout2d(p=temporal_dropout_rate)
        
        self.conv_in = nn.Conv1d(input_dim, num_f_maps, 1)
        self.encoder = BiMambaEncoderModule(
            num_layers, num_f_maps, mamba_d_state, mamba_d_conv, mamba_expand,
            normal_dropout_rate, mamba_share_across_layers, mamba_fusion_type,
            mamba_local_frontend, mamba_mode, mamba_group_count, mamba_residual_ldf_enabled)
        self.conv_out = nn.Conv1d(num_f_maps, num_classes, 1)


    def forward(self, x, get_features=False):
        if get_features:
            assert(self.feature_layer_indices is not None and len(self.feature_layer_indices) > 0)
            features = []
            if -1 in self.feature_layer_indices:
                features.append(x)
            x = self.dropout_channel(x.unsqueeze(3)).squeeze(3)
            x = self.dropout_temporal(x.unsqueeze(3).transpose(1, 2)).squeeze(3).transpose(1, 2)
            x, feature = self.encoder(self.conv_in(x), feature_layer_indices=self.feature_layer_indices)
            if feature is not None:
                features.append(feature)
            out = self.conv_out(x)
            if -2 in self.feature_layer_indices:
                features.append(F.softmax(out, 1))
            return out, torch.cat(features, 1)
        else:
            x = self.dropout_channel(x.unsqueeze(3)).squeeze(3)
            x = self.dropout_temporal(x.unsqueeze(3).transpose(1, 2)).squeeze(3).transpose(1, 2)
            out = self.conv_out(self.encoder(self.conv_in(x), feature_layer_indices=None))
            return out



class DecoderModel(nn.Module):
    def __init__(self, input_dim, num_classes,
        num_layers, num_f_maps, time_emb_dim, kernel_size, dropout_rate):
        
        super(DecoderModel, self).__init__()

        self.time_emb_dim = time_emb_dim

        self.time_in = nn.ModuleList([
            torch.nn.Linear(time_emb_dim, time_emb_dim),
            torch.nn.Linear(time_emb_dim, time_emb_dim)
        ])

        self.conv_in = nn.Conv1d(num_classes, num_f_maps, 1)
        self.module = MixedConvAttModuleV2(num_layers, num_f_maps, input_dim, kernel_size, dropout_rate, time_emb_dim)
        self.conv_out =  nn.Conv1d(num_f_maps, num_classes, 1)


    def forward(self, x, t, event):

        time_emb = get_timestep_embedding(t, self.time_emb_dim)
        time_emb = self.time_in[0](time_emb)
        time_emb = swish(time_emb)
        time_emb = self.time_in[1](time_emb)

        fra = self.conv_in(event)
        fra = self.module(fra, x, time_emb)
        event_out = self.conv_out(fra)

        return event_out


class MixedConvAttModuleV2(nn.Module): # for decoder
    def __init__(self, num_layers, num_f_maps, input_dim_cross, kernel_size, dropout_rate, time_emb_dim=None):
        super(MixedConvAttModuleV2, self).__init__()

        if time_emb_dim is not None:
            self.time_proj = nn.Linear(time_emb_dim, num_f_maps)

        self.layers = nn.ModuleList([copy.deepcopy(
            MixedConvAttentionLayerV2(num_f_maps, input_dim_cross, kernel_size, 2 ** i, dropout_rate)
        ) for i in range(num_layers)])  #2 ** i
    
    def forward(self, x, x_cross, time_emb=None):

        if time_emb is not None:
            x = x + self.time_proj(swish(time_emb))[:,:,None]

        for layer in self.layers:
            x = layer(x, x_cross)

        return x


class MixedConvAttentionLayerV2(nn.Module):
    
    def __init__(self, d_model, d_cross, kernel_size, dilation, dropout_rate):
        super(MixedConvAttentionLayerV2, self).__init__()
        
        self.d_model = d_model
        self.d_cross = d_cross
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.dropout_rate = dropout_rate
        self.padding = (self.kernel_size // 2) * self.dilation 
        
        assert(self.kernel_size % 2 == 1)

        self.conv_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size, padding=self.padding, dilation=dilation),
        )

        self.att_linear_q = nn.Conv1d(d_model + d_cross, d_model, 1)
        self.att_linear_k = nn.Conv1d(d_model + d_cross, d_model, 1)
        self.att_linear_v = nn.Conv1d(d_model, d_model, 1)

        self.ffn_block = nn.Sequential(
            nn.Conv1d(d_model, d_model, 1),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, 1),
        )

        self.dropout = nn.Dropout(dropout_rate)
        self.norm = nn.InstanceNorm1d(d_model, track_running_stats=False)

        self.attn_indices = None


    def get_attn_indices(self, l, device):
            
        attn_indices = []
                
        for q in range(l):
            s = q - self.padding
            e = q + self.padding + 1
            step = max(self.dilation // 1, 1)  
            # 1  2  4   8  16  32  64  128  256  512  # self.dilation
            # 1  1  1   2  4   8   16   32   64  128  # max(self.dilation // 4, 1)  
            # 3  3  3 ...                             (k=3, //1)          
            # 3  5  5  ....                           (k=3, //2)
            # 3  5  9   9 ...                         (k=3, //4)
                        
            indices = [i + self.padding for i in range(s,e,step)]

            attn_indices.append(indices)
        
        attn_indices = np.array(attn_indices)
            
        self.attn_indices = torch.from_numpy(attn_indices).long()
        self.attn_indices = self.attn_indices.to(device)
        
        
    def attention(self, x, x_cross):
        
        if self.attn_indices is None:
            self.get_attn_indices(x.shape[2], x.device)
        else:
            if self.attn_indices.shape[0] < x.shape[2]:
                self.get_attn_indices(x.shape[2], x.device)
                                
        flat_indicies = torch.reshape(self.attn_indices[:x.shape[2],:], (-1,))
        
        x_q = self.att_linear_q(torch.cat([x, x_cross], 1))
        x_k = self.att_linear_k(torch.cat([x, x_cross], 1))
        x_v = self.att_linear_v(x)
        x_q = normalize_qk(x_q)
        x_k = normalize_qk(x_k)

        x_k = torch.index_select(
            F.pad(x_k, (self.padding, self.padding), 'constant', 0),
            2, flat_indicies)  
        x_v = torch.index_select(
            F.pad(x_v, (self.padding, self.padding), 'constant', 0), 
            2, flat_indicies)  
                        
        x_k = torch.reshape(x_k, (x_k.shape[0], x_k.shape[1], x_q.shape[2], self.attn_indices.shape[1]))
        x_v = torch.reshape(x_v, (x_v.shape[0], x_v.shape[1], x_q.shape[2], self.attn_indices.shape[1])) 
        
        att = torch.einsum('n c l, n c l k -> n l k', x_q, x_k)
        
        padding_mask = torch.logical_and(
            self.attn_indices[:x.shape[2],:] >= self.padding,
            self.attn_indices[:x.shape[2],:] < att.shape[1] + self.padding
        ) # 1 keep, 0 mask
        
        att = att / np.sqrt(self.d_model)
        att = strict_masked_softmax(att, padding_mask, dim=2)

        r = torch.einsum('n l k, n c l k -> n c l', att, x_v)
        
        return r
    
                
    def forward(self, x, x_cross):
        
        x_drop = self.dropout(x)
        x_cross_drop = self.dropout(x_cross)

        out1 = self.conv_block(x_drop)
        out2 = self.attention(x_drop, x_cross_drop)
                
        out = self.ffn_block(self.norm(out1 + out2))

        return x + out


    



from pathlib import Path
import os, json
from utils import DATASET
from ops import patches, overlap_add, p4, boundary_elementwise


# 50salads model construction and supervision

"""Formal dataset model, preserving construction order and checkpoint keys."""

import torch

from torch import nn

def Saladsvalid_input(h, mask):
    if h.ndim!=3 or h.shape[1]!=64 or h.shape[2]<1:
        raise ValueError('Expected [B,64,T], T >= 1')
    valid=torch.ones_like(h[:,:1],dtype=torch.bool) if mask is None else mask.bool()
    if valid.shape!=h[:,:1].shape:
        raise ValueError('Mask must be [B,1,T]')
    return torch.where(valid,h,torch.zeros_like(h)),valid

def Saladsstatistics(h,out,valid):
    with torch.no_grad():
        clean=h.detach();result=out.detach();n=(valid.sum()*h.shape[1]).clamp_min(1)
        return dict(scalars=torch.stack([clean.square().sum().div(n).sqrt(),
            result.square().sum().div(n).sqrt(),
            (result-clean).norm()/clean.norm().clamp_min(1e-30)]).detach())

class SaladsTemporalGRN(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma=nn.Parameter(torch.zeros(1,64,1))
        self.beta=nn.Parameter(torch.zeros(1,64,1))
        self.enabled=True
        self.last_statistics=None

    def forward(self,h,mask=None):
        clean,valid=Saladsvalid_input(h,mask)
        if not self.enabled:
            self.last_statistics=None
            return clean
        # vector_norm has finite zero-input gradients; do not use a bare sqrt(sum).
        response=torch.linalg.vector_norm(clean,ord=2,dim=2,keepdim=True)
        normalized=response/(response.mean(dim=1,keepdim=True)+1e-6)
        out=torch.where(valid,clean+self.gamma*(clean*normalized)+self.beta,torch.zeros_like(clean))
        self.last_statistics=Saladsstatistics(clean,out,valid)
        self.last_statistics.update(response=response.detach(),normalized_response=normalized.detach())
        return out

class SaladsReplacementBlock(SharedBiMambaBlock):
    def forward(self,x):
        sequence=self.norm(self.local_frontend(x).transpose(1,2))
        forward=self.mamba(sequence)
        backward=torch.flip(self.mamba(torch.flip(sequence,[1])),[1])
        fused=self.fusion(torch.cat([forward,backward],dim=-1)).transpose(1,2)
        return x+self.dropout(self.replacement(fused))

"""Video patch embedding, six encoder blocks, and overlap-add feature recovery."""

import sys

from pathlib import Path

import torch

from torch import nn

class SaladsPurePatchPath(nn.Module):
    def __init__(self):
        super().__init__();self.enabled=True;self.last_statistics=[];self.last_features={}
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420122)
            self.embed=nn.Linear(512,64)
            self.decode4=nn.Linear(64,512)
            self.decode6=nn.Linear(64,512)
            for module in [self.embed,self.decode4,self.decode6]:
                nn.init.trunc_normal_(module.weight,std=.02);nn.init.zeros_(module.bias)

    def decode(self,p,t,layer):
        projection=self.decode4 if layer==4 else self.decode6
        pieces=projection(p.transpose(1,2)).reshape(p.shape[0],p.shape[2],8,64)
        frame=overlap_add(pieces,t).transpose(1,2)
        with torch.no_grad():
            # Neighboring windows overlap in four actual positions. Ignore cropped copies.
            n=pieces.shape[1]
            if n>1:
                valid=(torch.arange(n-1,device=p.device)[:,None]*4+torch.arange(4,8,device=p.device)[None])<t
                difference=(pieces[:,:-1,4:]-pieces[:,1:,:4]).square().mean(-1)
                disagreement=(difference*valid[None]).sum()/(valid.sum().clamp_min(1)*p.shape[0])
            else:disagreement=pieces.new_tensor(0.)
            positions=torch.arange(pieces.shape[1],device=p.device)[:,None]*4+torch.arange(8,device=p.device)[None]
            valid=positions<t
            counts=valid.sum(-1).clamp_min(1)
            average=(pieces*valid[None,:,:,None]).sum(2)/counts[None,:,None]
            variance=((pieces-average[:,:,None]).square().mean(-1)*valid[None]).sum()/(valid.sum().clamp_min(1)*p.shape[0])
            stats=dict(layer=layer,patch_tokens=p.shape[-1],frame_tokens=t,patch_rms=float(p.square().mean().sqrt()),restored_rms=float(frame.square().mean().sqrt()),within_patch_position_std=float(variance.sqrt()),overlap_disagreement_rms=float(disagreement.sqrt()))
            self.last_statistics.append(stats)
        if self.training and torch.is_grad_enabled():
            if p.requires_grad:p.register_hook(lambda g,row=stats:row.update(patch_gradient_rms=float(g.detach().square().mean().sqrt())))
            if frame.requires_grad:frame.register_hook(lambda g,row=stats:row.update(restored_gradient_rms=float(g.detach().square().mean().sqrt())))
        return frame

    def forward(self,x,layers,feature_layer_indices):
        self.last_statistics=[];self.last_features={}
        if feature_layer_indices is not None and any(i not in [3,5] for i in feature_layer_indices):
            raise ValueError('Pure Patch model exposes restored L4/L6 only')
        t=x.shape[-1];p=self.embed(patches(x.transpose(1,2))).transpose(1,2)
        if p.shape[-1]<2:
            raise ValueError('Native Mamba Patch chain length N=1 unsupported; no synthetic tokens or approximate scan')
        for i,layer in enumerate(layers):
            p=layer(p)
            if i==3 and feature_layer_indices is not None and 3 in feature_layer_indices:
                self.last_features[3]=self.decode(p,t,4)
            if i==5:self.last_features[5]=self.decode(p,t,6)
        final=self.last_features[5]
        features=None if feature_layer_indices is None else torch.cat([self.last_features[i] for i in feature_layer_indices],1)
        # Keep only detached diagnostic views after creating the returned graph.
        self.last_features={i:v.detach() for i,v in self.last_features.items()}
        return final if feature_layer_indices is None else (final,features)

class SaladsPurePatchEncoder(BiMambaEncoderModule):
    def forward(self,x,feature_layer_indices=None):
        if not self.patch_path.enabled:return super().forward(x,feature_layer_indices)
        return self.patch_path(x,self.layers,feature_layer_indices)

class SaladsPatchVideoModel(BaseDiffusionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        encoder=self.encoder.encoder
        if len(encoder.layers)!=6:raise ValueError('Expected six original independent blocks')
        encoder.patch_path=SaladsPurePatchPath();encoder.__class__=SaladsPurePatchEncoder

    def set_patch_enabled(self,enabled):self.encoder.encoder.patch_path.enabled=bool(enabled)

    def get_mechanism_statistics(self):return self.encoder.encoder.patch_path.last_statistics

    def get_position_statistics(self):return []

"""Pure Patch-Mamba: six Patch-axis G8 LDFs replaced with temporal GRN."""

import torch

SaladsPX4Baseline = SaladsPatchVideoModel

class SaladsGRNVideoModel(SaladsPX4Baseline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420085)
            for layer in self.encoder.encoder.layers:
                assert layer.residual_groupwise_ldf is not None
                layer.residual_groupwise_ldf = None
                layer.mamba_mode = 'bi'
                layer.replacement = SaladsTemporalGRN()
                layer.__class__ = SaladsReplacementBlock

    def get_mechanism_statistics(self):
        decoded = {row['layer']: row for row in super().get_mechanism_statistics()}
        rows = []
        for i, layer in enumerate(self.encoder.encoder.layers):
            module = layer.replacement
            stats = module.last_statistics
            if stats is None:
                continue
            row = dict(layer=i+1, kind='patch_grn',
                       relative_correction=float(stats['scalars'][2]),
                       gamma=module.gamma.detach().flatten().cpu().tolist(),
                       beta=module.beta.detach().flatten().cpu().tolist(),
                       response=stats['response'].flatten().cpu().tolist(),
                       normalized_response=stats['normalized_response'].flatten().cpu().tolist(),
                       **dict(zip(['grn_input_rms','grn_output_rms','grn_relative_correction_norm'],
                                  stats['scalars'].cpu().tolist())))
            row.update(decoded.get(i+1, {}))
            rows.append(row)
        return rows

"""P4/S4 label diffusion and supervision with a P8/S4 video encoder."""

import numpy as np

import torch

from torch.nn import functional as F

SaladsBaseModel = SaladsGRNVideoModel

from dataset import get_boundary_seq

SaladsLABEL_BASE_DILATIONS=(1,1,1,2,4,8,16,32)

def Saladsvalid_lengths(t,device):
    if t<1:raise ValueError('Empty video')
    return (t-torch.arange(0,t,4,device=device)).clamp_max(4).float()

def Saladspool_condition(x):
    t=x.shape[-1];weights=Saladsvalid_lengths(t,x.device)
    padded=F.pad(x,(0,(-t)%4))
    return padded.reshape(x.shape[0],x.shape[1],-1,4).sum(-1)/weights[None,None]

def Saladspatch_targets(event_gt):
    if event_gt.shape[0]!=1 or event_gt.shape[1]!=19:raise ValueError('Validated batch1/19-class path required')
    labels=event_gt.argmax(1).detach().cpu().numpy()[0]
    expanded,_=p4(labels)
    compact=expanded[::4].copy()
    # Boundary targets use floating-point labels; a constant-class sequence
    # is objectively boundary-free and avoids its min(empty)/division by zero.
    if np.any(compact[1:]!=compact[:-1]):
        boundary=get_boundary_seq(compact.astype(np.float64),boundary_smooth=.625)
    else:boundary=np.zeros(len(compact),dtype=np.float64)
    labels=torch.from_numpy(compact).long().to(event_gt.device)[None]
    target=F.one_hot(labels,19).permute(0,2,1)
    boundary=torch.from_numpy(boundary).float().to(event_gt.device)[None,None]
    return target,boundary,Saladsvalid_lengths(event_gt.shape[-1],event_gt.device)

def Saladsdecoder_losses(logits,target,boundary,weights,ce,mse,bce):
    n=logits.shape[-1]
    if n!=target.shape[-1] or n!=len(weights):raise ValueError('Patch supervision length mismatch')
    ce_values=ce(logits.transpose(2,1).contiguous().view(-1,19),target.argmax(1).reshape(-1).long()).reshape(1,n)
    loss_ce=(ce_values*weights).sum()/weights.sum()
    if n<2:
        zero=logits.sum()*0
        return dict(decoder_ce_loss=loss_ce,decoder_mse_loss=zero,decoder_boundary_loss=zero)
    smooth=torch.clamp(mse(F.log_softmax(logits[:,:,1:],1),F.log_softmax(logits.detach()[:,:,:-1],1)),min=0,max=16)
    adjacent=weights[1:]
    loss_smooth=(smooth*adjacent[None,None]).sum()/(logits.shape[1]*adjacent.sum())
    from ops import boundary_elementwise as elementwise
    loss_boundary=(elementwise(logits,boundary[:,:,1:])*adjacent[None,None]).sum()/adjacent.sum()
    return dict(decoder_ce_loss=loss_ce,decoder_mse_loss=loss_smooth,decoder_boundary_loss=loss_boundary)

class SaladsPatchLabelDecoder(DecoderModel):
    def prepare_condition(self,x):
        if self._cache_enabled:
            if self.training or torch.is_grad_enabled():raise RuntimeError('DDIM-only condition cache')
            if self._condition_cache is None:self._condition_cache=(x,Saladspool_condition(x))
            elif self._condition_cache[0] is not x:raise RuntimeError('Condition changed during DDIM')
            return self._condition_cache[1]
        return Saladspool_condition(x)

    def forward(self,x,t,event):
        condition=self.prepare_condition(x)
        if condition.shape[-1]!=event.shape[-1]:raise ValueError('Frame condition/Patch state alignment failure')
        return super().forward(condition,t,event)

class SaladsPatchDiffusionModel(SaladsBaseModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.num_classes!=19:raise ValueError('Fixed 50Salads/19-class experiment')
        self.decoder.__class__=SaladsPatchLabelDecoder
        self.decoder._cache_enabled=False;self.decoder._condition_cache=None
        for layer,d in zip(self.decoder.module.layers,SaladsLABEL_BASE_DILATIONS):
            layer.dilation=d;layer.padding=3*d
            layer.conv_block[0].dilation=(d,);layer.conv_block[0].padding=(3*d,)
            layer.attn_indices=None
        self.last_patch_supervision=None

    def get_mechanism_statistics(self):
        rows=super().get_mechanism_statistics()
        if self.last_patch_supervision is not None:rows.append(dict(kind='patch_supervision',**self.last_patch_supervision))
        return rows

    def get_training_loss(self,video_feats,event_gt,boundary_gt,
                          encoder_ce_criterion,encoder_mse_criterion,encoder_boundary_criterion,
                          decoder_ce_criterion,decoder_mse_criterion,decoder_boundary_criterion,soft_label):
        if soft_label is not None:raise ValueError('Hard P4 labels only; soft_label must remain None')
        if self.use_instance_norm:video_feats=self.ins_norm(video_feats)
        encoder_out,backbone_feats=self.encoder(video_feats,get_features=True)
        encoder_ce_loss=encoder_ce_criterion(encoder_out.transpose(2,1).contiguous().view(-1,self.num_classes),torch.argmax(event_gt,dim=1).view(-1).long()).mean()
        encoder_mse_loss=torch.clamp(encoder_mse_criterion(F.log_softmax(encoder_out[:,:,1:],dim=1),F.log_softmax(encoder_out.detach()[:,:,:-1],dim=1)),min=0,max=16).mean()
        target,patch_boundary,weights=Saladspatch_targets(event_gt)
        event_diffused,noise,t=self.prepare_targets(target)
        # Mask frame-wise conditions before pooling; diffusion states and decoder
        # supervision are constructed on the label-patch axis.
        event_out=self.forward(backbone_feats,t,event_diffused,event_gt,boundary_gt)
        terms=Saladsdecoder_losses(event_out,target,patch_boundary,weights,decoder_ce_criterion,decoder_mse_criterion,decoder_boundary_criterion)
        self.last_patch_supervision=dict(frame_length=event_gt.shape[-1],patch_length=target.shape[-1],tail_length=int(weights[-1].item()),ce_denominator=float(weights.sum().item()),adjacent_denominator=float(weights[1:].sum().item()),boundary_sigma=.625,noise_shape=list(noise.shape),losses={k:float(v.detach()) for k,v in terms.items()})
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

"""4-layer P4 denoising decoder with parallel bidirectional Mamba and conditional attention."""

import os

import torch

from torch import nn

from torch.nn import functional as F

from einops import rearrange

from mamba_ssm.modules.mamba_origin import Mamba

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from causal_conv1d import causal_conv1d_fn

SaladsP4Base = SaladsPatchDiffusionModel

SaladsCALLS={'decoder_scan24':0,'conditioned_scan':0}

def Saladsscan(m,hidden,delta_add=None):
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
    SaladsCALLS['decoder_scan24']+=1
    if delta_add is not None:SaladsCALLS['conditioned_scan']+=1
    return m.out_proj(y.transpose(1,2))

class SaladsMambaCALayer(MixedConvAttentionLayerV2):
    def forward(self,x,x_cross):
        xd=self.dropout(x);cd=self.dropout(x_cross)
        s=self.mamba_ln(xd.transpose(1,2))
        add=None
        if hasattr(self,'condition_projection'):
            add=(.2*torch.tanh(self.delta_gate))*self.condition_projection(
                F.layer_norm(cd.transpose(1,2),(128,),eps=1e-5)).transpose(1,2)
        fw=Saladsscan(self.mamba,s,add)
        bw=Saladsscan(self.mamba,s.flip(1),None if add is None else add.flip(-1)).flip(1)
        u=self.mamba_fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        if add is not None:
            # Detached values from this forward only; no additional Scan.
            self.delta_statistics={'gate':self.delta_gate.detach(),
                'correction_rms':add.detach().square().mean().sqrt(),
                'correction_max':add.detach().abs().max()}
        return x+self.ffn_block(self.norm(u+self.attention(xd,cd)))

class SaladsParallelDiffusionModel(SaladsP4Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.module.layers=nn.ModuleList(list(self.decoder.module.layers)[:4])
        for i,(layer,d) in enumerate(zip(self.decoder.module.layers,[1,1,2,4])):
            layer.__class__=SaladsMambaCALayer
            del layer.conv_block
            layer.dilation=d;layer.padding=3*d;layer.attn_indices=None
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420170+i)
                layer.mamba_ln=nn.LayerNorm(24,eps=1e-5)
                layer.mamba=Mamba(d_model=24,d_state=16,d_conv=4,expand=1,use_fast_path=False)
                layer.mamba_fusion=nn.Linear(48,24)
        self.conditional_delta=os.environ.get('MAMBA_DECODER_VARIANT','M1')=='M2'
        if self.conditional_delta:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420174)
                for layer in self.decoder.module.layers:
                    layer.condition_projection=nn.Linear(128,24,bias=False)
                    nn.init.trunc_normal_(layer.condition_projection.weight,std=.02)
                    layer.delta_gate=nn.Parameter(torch.zeros(()))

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

"""Original initialization and parameter-free channel normalization before logits."""

from torch import nn

SaladsOriginal = SaladsParallelDiffusionModel

class SaladsPatchChannelNorm(nn.Module):
    def __init__(self,channels):
        super().__init__();self.ln=nn.LayerNorm(channels,eps=1e-5,elementwise_affine=False)
    def forward(self,x):return self.ln(x.transpose(1,2)).transpose(1,2)

class SaladsASDiffusionModel(SaladsOriginal):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.head_norm=SaladsPatchChannelNorm(args[1]['num_f_maps'])
        self.decoder.conv_out.register_forward_pre_hook(self._head_input)
    def _head_input(self,module,args):return (self.decoder.head_norm(args[0]),)


# gtea model construction and supervision

"""Formal dataset model, preserving construction order and checkpoint keys."""

import torch

from torch import nn

"""Video patch embedding, six encoder blocks, and overlap-add feature recovery."""

import sys

from pathlib import Path

import torch

from torch import nn

"""Pure Patch-Mamba: six Patch-axis G8 LDFs replaced with temporal GRN."""

import torch

GTEAPX4Baseline = SaladsPatchVideoModel

class GTEAGRNVideoModel(GTEAPX4Baseline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420085)
            for layer in self.encoder.encoder.layers:
                assert layer.residual_groupwise_ldf is not None
                layer.residual_groupwise_ldf = None
                layer.mamba_mode = 'bi'
                layer.replacement = SaladsTemporalGRN()
                layer.__class__ = SaladsReplacementBlock

    def get_mechanism_statistics(self):
        decoded = {row['layer']: row for row in super().get_mechanism_statistics()}
        rows = []
        for i, layer in enumerate(self.encoder.encoder.layers):
            module = layer.replacement
            stats = module.last_statistics
            if stats is None:
                continue
            row = dict(layer=i+1, kind='patch_grn',
                       relative_correction=float(stats['scalars'][2]),
                       gamma=module.gamma.detach().flatten().cpu().tolist(),
                       beta=module.beta.detach().flatten().cpu().tolist(),
                       response=stats['response'].flatten().cpu().tolist(),
                       normalized_response=stats['normalized_response'].flatten().cpu().tolist(),
                       **dict(zip(['grn_input_rms','grn_output_rms','grn_relative_correction_norm'],
                                  stats['scalars'].cpu().tolist())))
            row.update(decoded.get(i+1, {}))
            rows.append(row)
        return rows

"""P4/S4 label diffusion and supervision with a P8/S4 video encoder."""

import numpy as np

import torch

from torch.nn import functional as F

GTEABaseModel = GTEAGRNVideoModel

from dataset import get_boundary_seq

from scipy.ndimage import gaussian_filter1d

import json,os

from pathlib import Path

GTEASPEC=json.loads((Path(__file__).parent/'profiles/gtea/experiment.json').read_text())

GTEACOMPAT=os.environ.get('M1_CHECK_BASELINE')=='1'

GTEAPATCH_SIZE=4 if GTEACOMPAT else GTEASPEC['decoder_label_patch_size']

GTEAPATCH_SIGMA=.25 if GTEACOMPAT else GTEASPEC['decoder_patch_boundary_sigma']

def GTEAvote(labels):
    if GTEAPATCH_SIZE==4:return p4(labels)
    if GTEAPATCH_SIZE!=2:raise ValueError('Only P2 or P4 supported')
    out=np.empty_like(labels)
    for start in range(0,len(labels),2):
        part=labels[start:start+2]
        out[start:start+len(part)]=part[0]  # both mixed positions tie: earliest wins
    return out,{}

GTEALABEL_BASE_DILATIONS=(1,1,1,2,4,8,16,32)

def GTEAvalid_lengths(t,device):
    if t<1:raise ValueError('Empty video')
    return (t-torch.arange(0,t,GTEAPATCH_SIZE,device=device)).clamp_max(GTEAPATCH_SIZE).float()

def GTEApool_condition(x):
    t=x.shape[-1];weights=GTEAvalid_lengths(t,x.device)
    padded=F.pad(x,(0,(-t)%GTEAPATCH_SIZE))
    return padded.reshape(x.shape[0],x.shape[1],-1,GTEAPATCH_SIZE).sum(-1)/weights[None,None]

def GTEApatch_targets(event_gt):
    if event_gt.shape[0]!=1 or event_gt.shape[1]!=11:raise ValueError('Validated GTEA batch1/11-class path required')
    labels=event_gt.argmax(1).detach().cpu().numpy()[0]
    expanded,_=GTEAvote(labels)
    compact=expanded[::GTEAPATCH_SIZE].copy()
    # Boundary targets use floating-point labels; a constant-class sequence
    # is objectively boundary-free and avoids its min(empty)/division by zero.
    if np.any(compact[1:]!=compact[:-1]):
        boundary=get_boundary_seq(compact.astype(np.float64),boundary_smooth=GTEAPATCH_SIGMA)
    else:boundary=np.zeros(len(compact),dtype=np.float64)
    labels=torch.from_numpy(compact).long().to(event_gt.device)[None]
    target=F.one_hot(labels,event_gt.shape[1]).permute(0,2,1)
    boundary=torch.from_numpy(boundary).float().to(event_gt.device)[None,None]
    return target,boundary,GTEAvalid_lengths(event_gt.shape[-1],event_gt.device)

def GTEAdecoder_losses(logits,target,boundary,weights,ce,mse,bce):
    n=logits.shape[-1]
    if n!=target.shape[-1] or n!=len(weights):raise ValueError('Patch supervision length mismatch')
    ce_values=ce(logits.transpose(2,1).contiguous().view(-1,logits.shape[1]),target.argmax(1).reshape(-1).long()).reshape(1,n)
    loss_ce=(ce_values*weights).sum()/weights.sum()
    if n<2:
        zero=logits.sum()*0
        return dict(decoder_ce_loss=loss_ce,decoder_mse_loss=zero,decoder_boundary_loss=zero)
    smooth=torch.clamp(mse(F.log_softmax(logits[:,:,1:],1),F.log_softmax(logits.detach()[:,:,:-1],1)),min=0,max=16)
    adjacent=weights[1:]
    loss_smooth=(smooth*adjacent[None,None]).sum()/(logits.shape[1]*adjacent.sum())
    from ops import boundary_elementwise as elementwise
    loss_boundary=(elementwise(logits,boundary[:,:,1:])*adjacent[None,None]).sum()/adjacent.sum()
    return dict(decoder_ce_loss=loss_ce,decoder_mse_loss=loss_smooth,decoder_boundary_loss=loss_boundary)

class GTEAPatchLabelDecoder(DecoderModel):
    def prepare_condition(self,x):
        if self._cache_enabled:
            if self.training or torch.is_grad_enabled():raise RuntimeError('DDIM-only condition cache')
            if self._condition_cache is None:self._condition_cache=(x,GTEApool_condition(x))
            elif self._condition_cache[0] is not x:raise RuntimeError('Condition changed during DDIM')
            return self._condition_cache[1]
        return GTEApool_condition(x)

    def forward(self,x,t,event):
        condition=self.prepare_condition(x)
        if condition.shape[-1]!=event.shape[-1]:raise ValueError('Frame condition/Patch state alignment failure')
        return super().forward(condition,t,event)

class GTEAPatchDiffusionModel(GTEABaseModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.num_classes!=11:raise ValueError('Fixed GTEA/11-class experiment')
        self.decoder.__class__=GTEAPatchLabelDecoder
        self.decoder._cache_enabled=False;self.decoder._condition_cache=None
        for layer,d in zip(self.decoder.module.layers,GTEALABEL_BASE_DILATIONS):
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
        if soft_label != 1.4:raise ValueError('GTEA Encoder soft_label=1.4; Decoder hard Patch labels')
        if self.use_instance_norm:video_feats=self.ins_norm(video_feats)
        encoder_out,backbone_feats=self.encoder(video_feats,get_features=True)
        # Gaussian soft-label supervision for the encoder.
        soft_event_gt=torch.clone(event_gt).float().cpu().numpy()
        for i in range(soft_event_gt.shape[1]):
            soft_event_gt[0,i]=gaussian_filter1d(soft_event_gt[0,i],soft_label)
        soft_event_gt=torch.from_numpy(soft_event_gt).to(self.device)
        encoder_ce_loss=(-soft_event_gt*F.log_softmax(encoder_out,1)).sum(0).sum(0).mean()
        encoder_mse_loss=torch.clamp(encoder_mse_criterion(F.log_softmax(encoder_out[:,:,1:],dim=1),F.log_softmax(encoder_out.detach()[:,:,:-1],dim=1)),min=0,max=16).mean()
        target,patch_boundary,weights=GTEApatch_targets(event_gt)
        event_diffused,noise,t=self.prepare_targets(target)
        # Mask frame-wise conditions before pooling; diffusion states and decoder
        # supervision are constructed on the label-patch axis.
        event_out=self.forward(backbone_feats,t,event_diffused,event_gt,boundary_gt)
        terms=GTEAdecoder_losses(event_out,target,patch_boundary,weights,decoder_ce_criterion,decoder_mse_criterion,decoder_boundary_criterion)
        self.last_patch_supervision=dict(frame_length=event_gt.shape[-1],patch_length=target.shape[-1],tail_length=int(weights[-1].item()),ce_denominator=float(weights.sum().item()),adjacent_denominator=float(weights[1:].sum().item()),boundary_sigma=GTEAPATCH_SIGMA,noise_shape=list(noise.shape),losses={k:float(v.detach()) for k,v in terms.items()})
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
        shape=(video_feats.shape[0],self.num_classes,(video_feats.shape[2]+GTEAPATCH_SIZE-1)//GTEAPATCH_SIZE)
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
        return x_return.repeat_interleave(GTEAPATCH_SIZE,dim=-1)[:,:,:video_feats.shape[-1]]

"""6-layer P4 denoising decoder with parallel bidirectional Mamba and conditional attention."""

import os

import torch

from torch import nn

from torch.nn import functional as F

from einops import rearrange

from mamba_ssm.modules.mamba_origin import Mamba

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from causal_conv1d import causal_conv1d_fn

GTEAP4Base = GTEAPatchDiffusionModel

import json

from pathlib import Path

GTEASPEC=json.loads((Path(__file__).parent/'profiles/gtea/experiment.json').read_text())

GTEADEPTH=4 if os.environ.get('M1_CHECK_BASELINE')=='1' else GTEASPEC['decoder_layers']

GTEADECODER_DILATIONS=[1,1,2,4,8,16][:GTEADEPTH]

GTEACALLS={'decoder_scan24':0,'conditioned_scan':0}

def GTEAscan(m,hidden,delta_add=None):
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
    GTEACALLS['decoder_scan24']+=1
    if delta_add is not None:GTEACALLS['conditioned_scan']+=1
    return m.out_proj(y.transpose(1,2))

class GTEAMambaCALayer(MixedConvAttentionLayerV2):
    def forward(self,x,x_cross):
        xd=self.dropout(x);cd=self.dropout(x_cross)
        s=self.mamba_ln(xd.transpose(1,2))
        add=None
        if hasattr(self,'condition_projection'):
            add=(.2*torch.tanh(self.delta_gate))*self.condition_projection(
                F.layer_norm(cd.transpose(1,2),(128,),eps=1e-5)).transpose(1,2)
        fw=GTEAscan(self.mamba,s,add)
        bw=GTEAscan(self.mamba,s.flip(1),None if add is None else add.flip(-1)).flip(1)
        u=self.mamba_fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        if add is not None:
            # Detached values from this forward only; no additional Scan.
            self.delta_statistics={'gate':self.delta_gate.detach(),
                'correction_rms':add.detach().square().mean().sqrt(),
                'correction_max':add.detach().abs().max()}
        return x+self.ffn_block(self.norm(u+self.attention(xd,cd)))

class GTEAParallelDiffusionModel(GTEAP4Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.module.layers=nn.ModuleList(list(self.decoder.module.layers)[:GTEADEPTH])
        for i,(layer,d) in enumerate(zip(self.decoder.module.layers,GTEADECODER_DILATIONS)):
            layer.__class__=GTEAMambaCALayer
            del layer.conv_block
            layer.dilation=d;layer.padding=(layer.kernel_size//2)*d;layer.attn_indices=None
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420170+i)
                layer.mamba_ln=nn.LayerNorm(24,eps=1e-5)
                layer.mamba=Mamba(d_model=24,d_state=16,d_conv=4,expand=1,use_fast_path=False)
                layer.mamba_fusion=nn.Linear(48,24)
        self.conditional_delta=os.environ.get('MAMBA_DECODER_VARIANT','M1')=='M2'
        if self.conditional_delta:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(420174)
                for layer in self.decoder.module.layers:
                    layer.condition_projection=nn.Linear(128,24,bias=False)
                    nn.init.trunc_normal_(layer.condition_projection.weight,std=.02)
                    layer.delta_gate=nn.Parameter(torch.zeros(()))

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

"""Original initialization and parameter-free channel normalization before logits."""

from torch import nn

GTEAOriginal = GTEAParallelDiffusionModel

class GTEAASDiffusionModel(GTEAOriginal):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.head_norm=SaladsPatchChannelNorm(args[1]['num_f_maps'])
        self.decoder.conv_out.register_forward_pre_hook(self._head_input)
    def _head_input(self,module,args):return (self.decoder.head_norm(args[0]),)


# breakfast model construction and supervision

"""Formal dataset model, preserving construction order and checkpoint keys."""

import torch

from torch import nn

class BreakfastTemporalGRN(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.gamma=nn.Parameter(torch.zeros(1,channels,1))
        self.beta=nn.Parameter(torch.zeros(1,channels,1))
    def forward(self,x):
        response=torch.linalg.vector_norm(x,ord=2,dim=2,keepdim=True)
        normalized=response/(response.mean(1,keepdim=True)+1e-6)
        return x+self.gamma*(x*normalized)+self.beta

class BreakfastReplacementBlock(SharedBiMambaBlock):
    def forward(self,x):
        s=self.norm(self.local_frontend(x).transpose(1,2))
        fw=self.mamba(s);bw=self.mamba(s.flip(1)).flip(1)
        u=self.fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        return x+self.dropout(self.replacement(u))

import torch

from torch import nn

class BreakfastPurePatchPath(nn.Module):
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

class BreakfastPurePatchEncoder(BiMambaEncoderModule):
    def forward(self,x,feature_layer_indices=None):
        return self.patch_path(x,self.layers,feature_layer_indices)

class BreakfastPatchVideoModel(BaseDiffusionModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        e=self.encoder.encoder
        if len(e.layers)!=8:raise ValueError('Expected eight independent encoder blocks')
        e.patch_path=BreakfastPurePatchPath();e.__class__=BreakfastPurePatchEncoder
    def get_mechanism_statistics(self):return []

BreakfastBase = BreakfastPatchVideoModel

class BreakfastGRNVideoModel(BreakfastBase):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for layer in self.encoder.encoder.layers:
            assert layer.residual_groupwise_ldf is not None
            layer.residual_groupwise_ldf=None;layer.mamba_mode='bi'
            layer.replacement=BreakfastTemporalGRN(256);layer.__class__=BreakfastReplacementBlock

"""P4/S4 label diffusion and supervision with a P8/S4 video encoder."""

import numpy as np

import torch

from torch.nn import functional as F

BreakfastBaseModel = BreakfastGRNVideoModel

from dataset import get_boundary_seq

from scipy.ndimage import gaussian_filter1d

BreakfastLABEL_BASE_DILATIONS=(1,1,1,2,4,8,16,32)

def Breakfastpatch_targets(event_gt):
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
    return target,boundary,Saladsvalid_lengths(event_gt.shape[-1],event_gt.device)

def Breakfastdecoder_losses(logits,target,boundary,weights,ce,mse,bce,soft_target=None):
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

class BreakfastPatchDiffusionModel(BreakfastBaseModel):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.num_classes!=48:raise ValueError('Fixed Breakfast/48-class experiment')
        self.decoder.__class__=SaladsPatchLabelDecoder
        self.decoder._cache_enabled=False;self.decoder._condition_cache=None
        for layer,d in zip(self.decoder.module.layers,BreakfastLABEL_BASE_DILATIONS):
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
        target,patch_boundary,weights=Breakfastpatch_targets(event_gt)
        event_diffused,noise,t=self.prepare_targets(target)
        # Mask frame-wise conditions before pooling; diffusion states and decoder
        # supervision are constructed on the label-patch axis.
        event_out=self.forward(backbone_feats,t,event_diffused,event_gt,boundary_gt)
        terms=Breakfastdecoder_losses(event_out,target,patch_boundary,weights,decoder_ce_criterion,decoder_mse_criterion,decoder_boundary_criterion,soft_target=Saladspool_condition(soft_event_gt))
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

"""8-layer P4 denoising decoder with parallel bidirectional Mamba and conditional attention."""

import os

import torch

from torch import nn

from torch.nn import functional as F

from einops import rearrange

from mamba_ssm.modules.mamba_origin import Mamba

from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from causal_conv1d import causal_conv1d_fn

BreakfastP4Base = BreakfastPatchDiffusionModel

BreakfastCALLS={'decoder_scan24':0,'conditioned_scan':0}

def Breakfastscan(m,hidden,delta_add=None):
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
    BreakfastCALLS['decoder_scan24']+=1
    if delta_add is not None:BreakfastCALLS['conditioned_scan']+=1
    return m.out_proj(y.transpose(1,2))

class BreakfastMambaCALayer(MixedConvAttentionLayerV2):
    def forward(self,x,x_cross):
        xd=self.dropout(x);cd=self.dropout(x_cross)
        s=self.mamba_ln(xd.transpose(1,2))
        add=None
        if hasattr(self,'condition_projection'):
            add=(.2*torch.tanh(self.delta_gate))*self.condition_projection(
                F.layer_norm(cd.transpose(1,2),(128,),eps=1e-5)).transpose(1,2)
        fw=Breakfastscan(self.mamba,s,add)
        bw=Breakfastscan(self.mamba,s.flip(1),None if add is None else add.flip(-1)).flip(1)
        u=self.mamba_fusion(torch.cat([fw,bw],-1)).transpose(1,2)
        if add is not None:
            # Detached values from this forward only; no additional Scan.
            self.delta_statistics={'gate':self.delta_gate.detach(),
                'correction_rms':add.detach().square().mean().sqrt(),
                'correction_max':add.detach().abs().max()}
        return x+self.ffn_block(self.norm(u+self.attention(xd,cd)))

class BreakfastParallelDiffusionModel(BreakfastP4Base):
    def __init__(self,*args,**kwargs):
        layers=int(args[2]['decoder_actual_layers'])
        super().__init__(*args,**kwargs)
        self.decoder.module.layers=nn.ModuleList(list(self.decoder.module.layers)[:layers])
        for i,(layer,d) in enumerate(zip(self.decoder.module.layers,[1,1,2,4,8,16,32,64][:layers])):
            layer.__class__=BreakfastMambaCALayer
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

"""Original initialization and parameter-free channel normalization before logits."""

from torch import nn

BreakfastOriginal = BreakfastParallelDiffusionModel

class BreakfastASDiffusionModel(BreakfastOriginal):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.decoder.head_norm=SaladsPatchChannelNorm(args[1]['num_f_maps'])
        self.decoder.conv_out.register_forward_pre_hook(self._head_input)
    def _head_input(self,module,args):return (self.decoder.head_norm(args[0]),)

ASDiffusionModel = {
    "50salads": SaladsASDiffusionModel,
    "gtea": GTEAASDiffusionModel,
    "breakfast": BreakfastASDiffusionModel,
}[DATASET]
pool_condition = {
    "50salads": Saladspool_condition,
    "gtea": GTEApool_condition,
    "breakfast": Saladspool_condition,
}[DATASET]
patch_targets = {
    "50salads": Saladspatch_targets,
    "gtea": GTEApatch_targets,
    "breakfast": Breakfastpatch_targets,
}[DATASET]
