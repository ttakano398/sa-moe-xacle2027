"""M2D-CLAP expert (SPO-CLAPScore): cosine similarity of the CLAP audio and text embeddings.

The submission recipe trains the whole audio side (M2D encoder and audio projection) and keeps BERT
and the text projection frozen and in eval mode. The M2D runtime (portable_m2d.py) is not part of this
repository; download it by hand from the XACLE 2027 baseline repository (README, "Setup").
"""
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class StandardizeLayer(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        if std <= 0:
            raise ValueError("Invalid training standardisation statistics")
        self.register_buffer("mean", torch.tensor(mean), persistent=False)
        self.register_buffer("std", torch.tensor(std), persistent=False)

    def forward(self, scores):
        return (10 * scores - self.mean) / self.std


def load_portable_m2d():
    import sys
    import timm
    if "timm.layers" not in sys.modules:
        try:
            import timm.layers  # noqa: F401
        except ImportError:  # timm 0.4.5 (pinned for reproduction) keeps these under timm.models.layers
            import timm.models.layers
            sys.modules["timm.layers"] = timm.models.layers
    import importlib.util
    from ..assets import pins
    from ..common import ROOT, sha256
    spec = pins()["portable_m2d"]
    path = ROOT / spec["path"]
    if not path.is_file() or sha256(path) != spec["sha256"]:
        raise ImportError(f"{spec['path']} is missing or differs from the pinned file; see README, Downloads")
    if "portable_m2d" not in sys.modules:
        module_spec = importlib.util.spec_from_file_location("portable_m2d", path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules["portable_m2d"] = module
        module_spec.loader.exec_module(module)
    module = sys.modules["portable_m2d"]
    return module.Config, module.PortableM2D


class M2DExpert(nn.Module):
    def __init__(self, cfg, device="cpu"):
        super().__init__()
        path = Path(cfg["m2d"]["checkpoint"])
        if not path.is_file():
            raise FileNotFoundError(f"M2D-CLAP checkpoint not found: {path}")
        from ..assets import require_model
        require_model("m2d", path.parent)
        Config, PortableM2D = load_portable_m2d()
        stats = cfg["train_standard_stats"]
        self.clap_encoder = PortableM2D(str(path), cfg=Config(), flat_features=True)
        self.clap_encoder.get_clap_text_encoder()  # materialise the lazy text encoder before .to()
        self.modes = dict(cfg["m2d"]["adaptation"])
        if self.modes != {"audio": "full", "text": "frozen"}:
            raise ValueError("Only the submission recipe (audio full, text frozen) is implemented")
        encoder, backbone = self.clap_encoder, self.clap_encoder.backbone
        encoder.requires_grad_(False)
        backbone.requires_grad_(True)
        if getattr(backbone, "text_proj", None) is not None:
            backbone.text_proj.requires_grad_(False)
        if getattr(backbone, "audio_proj", None) is not None:
            backbone.audio_proj.requires_grad_(True)
        if hasattr(backbone, "norm_stats"):
            backbone.norm_stats.requires_grad_(False)
        self.standardize_layer = StandardizeLayer(stats["mean"], stats["std"])
        self.to(device)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            backbone = self.clap_encoder.backbone
            backbone.train(True)
            if getattr(backbone, "audio_proj", None) is not None:
                backbone.audio_proj.train(True)
            self.clap_encoder.text_encoder.train(False)
            if getattr(backbone, "text_proj", None) is not None:
                backbone.text_proj.train(False)
        return self

    def forward(self, batch, inference=False):
        text = self.clap_encoder.encode_clap_text(batch["caption_tokens"], truncate=True)
        audio = self.clap_encoder.encode_clap_audio(batch["wavs"])
        scores = (F.normalize(text, dim=-1) * F.normalize(audio, dim=-1)).sum(dim=-1)
        return scores * 10 if inference else self.standardize_layer(scores)
