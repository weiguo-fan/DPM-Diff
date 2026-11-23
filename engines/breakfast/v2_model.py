from px4_model import ASDiffusionModel as Base
from replacement_model import TemporalGRN,ReplacementBlock
class ASDiffusionModel(Base):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        for layer in self.encoder.encoder.layers:
            assert layer.residual_groupwise_ldf is not None
            layer.residual_groupwise_ldf=None;layer.mamba_mode='bi'
            layer.replacement=TemporalGRN(256);layer.__class__=ReplacementBlock
