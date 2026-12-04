"""FineLAP expert: LoRA on the EAT audio encoder plus the global audio projection, scored by 10 * cos(a, t).

The text tower (RoBERTa and its projection) and every other FineLAP weight stay frozen, and the whole
FineLAP model runs in eval mode during training. Each of the 12 EAT blocks gets an unmerged LoRA update
(rank 8, alpha 16) on the query and value parts of its fused QKV projection; the global audio projection
is trained in full. There is no score head: the score is 10 * cos(a, t) of the two global embeddings, and
training compares (10 * cos - mean) / std with the standardised targets, as for M2D-CLAP.
Release files hold only the trained tensors (LoRA and the audio projection).

The audio front end reproduces FineLAP.load_audio (Kaldi fbank, 1024 frames).
FineLAP's own model code comes with the pinned Hugging Face snapshot (MIT) and is loaded with
trust_remote_code from the local, SHA-256-checked files only.
"""
import importlib
import math
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..common import ROOT, sha256
from .m2d import StandardizeLayer

SAMPLE_RATE = 16000
MEL_FRAMES = 1024


def pair_features(audio, text):
    """[a, t, a*t, |a-t|, <a,t>] of the L2-normalised embeddings."""
    audio, text = F.normalize(audio.float(), dim=-1), F.normalize(text.float(), dim=-1)
    return torch.cat((audio, text, audio * text, (audio - text).abs(), (audio * text).sum(-1, keepdim=True)), dim=-1)


def prepare_local_code(directory):
    """Stage FineLAP's pinned .py files in the transformers module cache before importing them."""
    os.environ.setdefault("HF_MODULES_CACHE", str(ROOT / ".cache" / "hf_modules"))
    from ..assets import pins as pinned, require_model
    directory = Path(directory)
    require_model("finelap", directory)
    pins = pinned()["models"]["finelap"]["files_sha256"]
    sources = sorted(name for name in pins if name.endswith(".py"))
    for name in ["config.json", *sources]:
        if sha256(directory / name) != pins[name]:
            raise ValueError(f"FineLAP source changed: {name}")
    from transformers.dynamic_module_utils import HF_MODULES_CACHE, get_cached_module_file
    for name in sources:
        cached = Path(HF_MODULES_CACHE) / get_cached_module_file(str(directory), name, local_files_only=True)
        if sha256(cached) != pins[name]:
            raise ValueError(f"Staged FineLAP source changed: {name}")
    importlib.invalidate_caches()


def load_finelap(spec):
    from transformers import AutoConfig, AutoModel
    from ..assets import require_model
    prepare_local_code(spec["local_dir"])
    require_model("roberta", spec["roberta_dir"])
    cfg = AutoConfig.from_pretrained(str(spec["local_dir"]), trust_remote_code=True, local_files_only=True)
    cfg.text_encoder_name = str(spec["roberta_dir"])  # official constructor loads RoBERTa first
    model, info = AutoModel.from_pretrained(str(spec["local_dir"]), config=cfg, trust_remote_code=True,
                                           local_files_only=True, output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"FineLAP did not load strictly: {info}")
    return model


def log_mel(wavs, lengths):
    import torchaudio
    mels = []
    for wav, length in zip(wavs.detach().cpu().float(), lengths.tolist()):
        wav = wav[:length]
        wav = wav - wav.mean()
        mel = torchaudio.compliance.kaldi.fbank(wav.unsqueeze(0), htk_compat=True, sample_frequency=SAMPLE_RATE,
                                                use_energy=False, window_type="hanning", num_mel_bins=128,
                                                dither=0.0, frame_shift=10)
        mel = F.pad(mel, (0, 0, 0, MEL_FRAMES - mel.shape[0])) if mel.shape[0] < MEL_FRAMES else mel[:MEL_FRAMES]
        mels.append((mel - (-4.268)) / (4.569 * 2))
    return torch.stack(mels).unsqueeze(1)


class LowRankUpdate(nn.Module):
    """x -> (x A^T B^T) * alpha / rank; B starts at zero, so training starts from the pretrained model."""

    def __init__(self, inputs, outputs, rank, alpha):
        super().__init__()
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1 or not alpha > 0:
            raise ValueError("LoRA needs a positive integer rank and a positive alpha")
        self.a = nn.Parameter(torch.empty(rank, inputs))
        self.b = nn.Parameter(torch.zeros(outputs, rank))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.scale = alpha / rank

    def forward(self, x):
        return (x @ self.a.T @ self.b.T) * self.scale


class QVLoRA(nn.Module):
    """Unmerged LoRA on the query and value thirds of a fused QKV linear layer (the key part is unchanged)."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        if not isinstance(base, nn.Linear) or base.out_features != 3 * base.in_features:
            raise ValueError("Expected a fused QKV linear layer with three equal projections")
        self.base = base.requires_grad_(False)
        outputs = base.out_features // 3
        self.query = LowRankUpdate(base.in_features, outputs, rank, alpha).to(base.weight)
        self.value = LowRankUpdate(base.in_features, outputs, rank, alpha).to(base.weight)

    def forward(self, x):
        query, key, value = self.base(x).chunk(3, dim=-1)
        return torch.cat((query + self.query(x), key, value + self.value(x)), dim=-1)


class FineLAPExpert(nn.Module):
    """state_dict() keeps the full module (as in training); release files hold only the trained tensors."""

    def __init__(self, cfg, device="cpu", finelap=None):
        super().__init__()
        self.finelap = finelap if finelap is not None else load_finelap(cfg["backbone"])
        if self.finelap.config.unify_audio_proj:
            raise ValueError("Only the separate global audio projection is supported")
        self.finelap.requires_grad_(False)
        lora = cfg["lora"]
        for block in self.finelap.audio_encoder.model.blocks:
            block.attn.qkv = QVLoRA(block.attn.qkv, int(lora["rank"]), lora["alpha"])
        self.finelap.global_audio_proj.requires_grad_(True)
        stats = cfg["train_standard_stats"]
        self.standardize_layer = StandardizeLayer(stats["mean"], stats["std"])
        self.to(device)

    def train(self, mode=True):
        super().train(mode)
        self.finelap.eval()  # frozen and trained parts alike run in eval mode
        return self

    def forward(self, batch, inference=False):
        device = self.standardize_layer.mean.device
        mel = log_mel(batch["wavs"], batch["wav_lengths"]).to(device)
        cls = self.finelap.audio_encoder.extract_features(mel)[:, 0, :]
        audio = F.normalize(self.finelap.global_audio_proj(cls), dim=-1)
        with torch.no_grad():
            text = self.finelap.get_global_text_embeds(batch["caption_tokens"], device=device)
        similarity = F.cosine_similarity(audio.float(), text.float(), dim=-1)
        return similarity * 10 if inference else self.standardize_layer(similarity)

    def trained_names(self):
        return [n for n, p in self.named_parameters() if p.requires_grad]

    def load_release(self, state):
        """Load a release file (LoRA + global audio projection); the rest stays the pretrained FineLAP."""
        if sorted(state) != sorted(self.trained_names()):
            raise ValueError("A FineLAP release file holds exactly the LoRA and global audio projection tensors")
        missing, unexpected = self.load_state_dict(state, strict=False)
        if unexpected or set(state) & set(missing):
            raise ValueError(f"FineLAP release file did not load: {unexpected}")
