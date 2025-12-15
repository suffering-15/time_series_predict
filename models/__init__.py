#from .mamba_seq import ValveOpeningPredictor
#from .mamba2trans import AutoregressiveValvePredictor as TransformerAutoregressivePredictor
#from .mamba_autoregressive import AutoregressiveValvePredictor as MambaAutoregressivePredictor
from .model_restructured import LengthPredictor ,SequenceGenerator
from .models_auxiliary import MLPHeadGenerator
from .models_main import MainSequenceGenerator
# 为了保持向后兼容性，默认导出Transformer版本
#AutoregressiveValvePredictor = TransformerAutoregressivePredictor

__all__ = [
    #'AutoregressiveValvePredictor',
    #'ValveOpeningPredictor',
    #'TransformerAutoregressivePredictor',
    #'MambaAutoregressivePredictor'
    "LengthPredictor",
    "SequenceGenerator",
    "MLPHeadGenerator",
    "MainSequenceGenerator",
]