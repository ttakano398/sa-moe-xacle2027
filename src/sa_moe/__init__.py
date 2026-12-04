"""SA-MoE: score-adaptive mixture of experts for XACLE 2027 audio-text alignment score prediction
(SA-MoE, DistSA-MoE, DistQwen3 and SA-MoE (w/ DistQwen3))."""
from .api import XACLEModel

__all__ = ["XACLEModel"]
