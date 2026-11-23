"""Pure Patch-Mamba: six Patch-axis G8 LDFs replaced with temporal GRN."""
import torch
from px4_model import ASDiffusionModel as PX4Baseline
from replacement_model import TemporalGRN, ReplacementBlock


class ASDiffusionModel(PX4Baseline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(420085)
            for layer in self.encoder.encoder.layers:
                assert layer.residual_groupwise_ldf is not None
                layer.residual_groupwise_ldf = None
                layer.mamba_mode = 'bi'
                layer.replacement = TemporalGRN()
                layer.__class__ = ReplacementBlock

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
