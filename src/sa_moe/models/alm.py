"""Audio-language model (ALM) experts: AuroLA, Audio Flamingo 3 and Qwen3-Omni.

The ALM reads the clip and a prompt with the caption; the final-layer hidden state of the last
attended token feeds a small score head. The backbone stays frozen; LoRA adapters (peft) and the
head are trained. Checkpoints hold only the trainable tensors, so the pretrained weights are the
base and are never redistributed.
"""
import re
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from .m2d import StandardizeLayer

def load_backbone(spec):
    import transformers
    folder = str(spec["local_dir"])
    model_class = getattr(transformers, spec["model_class"], None)
    if model_class is None:
        raise ValueError(f"transformers {transformers.__version__} has no {spec['model_class']}; "
                         "use the ALM environment (requirements/alm.txt)")
    dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    kwargs = {"dtype": dtypes[spec.get("torch_dtype", "bfloat16")], "local_files_only": True}
    if spec.get("attn_implementation"):
        kwargs["attn_implementation"] = spec["attn_implementation"]
    processor = transformers.AutoProcessor.from_pretrained(folder, local_files_only=True)
    model = model_class.from_pretrained(folder, **kwargs)
    if spec.get("submodule"):
        model = getattr(model, spec["submodule"])  # Qwen3-Omni: keep the thinker; the speech talker is dropped
    return processor, model


def lora_targets(model, targets):
    """Full module names matching a `re.fullmatch` pattern (explicit list: peft would otherwise also
    hit same-named audio-tower projections on MoE backbones)."""
    names = sorted(n for n, _ in model.named_modules() if n and re.fullmatch(targets, n))
    if not names:
        raise ValueError(f"LoRA target pattern matched no module: {targets}")
    return names


def frozen_module_targets(model, spec):
    """Projection names in the top `layer_fraction` of `<module>.layers.<i>` (AF3: audio tower)."""
    projections = "|".join(re.escape(p) for p in spec["projections"])
    pattern = re.compile(rf"(?:.*\.)?{re.escape(spec['module'])}\.layers\.(\d+)\.(?:.*\.)?(?:{projections})")
    found = {}
    for name, _ in model.named_modules():
        match = pattern.fullmatch(name)
        if match:
            found.setdefault(int(match.group(1)), []).append(name)
    layers = max(found) + 1
    keep = max(1, round(layers * float(spec["layer_fraction"])))
    return sorted(n for index in range(layers - keep, layers) for n in found[index])


def build_texts(processor, captions, prompt):
    texts = []
    for caption in captions:
        content = [{"type": "audio", "audio_url": "clip.wav"},
                   {"type": "text", "text": prompt["instruction"].format(caption=caption)}]
        conversation = [{"role": "user", "content": content}]
        texts.append(processor.apply_chat_template(conversation, add_generation_prompt=True, tokenize=False))
    return texts


def processor_inputs(processor, batch, prompt, spec, device, dtype):
    waves = [w[:int(n)].detach().float().cpu().numpy().astype(np.float32)
             for w, n in zip(batch["wavs"], batch["wav_lengths"])]
    texts = build_texts(processor, batch["caption_tokens"], prompt)
    # Pad only the text; AF3's audio tower expects its native windows.
    inputs = processor(text=texts, audio=waves, return_tensors="pt", sampling_rate=int(spec.get("sampling_rate", 16000)),
                       **spec.get("processor_kwargs", {"text_kwargs": {"padding": True}}))
    return {k: (v.to(device=device, dtype=dtype) if torch.is_floating_point(v) else v.to(device))
            for k, v in inputs.items() if isinstance(v, torch.Tensor)}


def pool_last(hidden, attention_mask):
    mask = attention_mask.bool()
    positions = torch.arange(mask.size(1), device=mask.device).expand_as(mask)
    last = torch.where(mask, positions, torch.full_like(positions, -1)).amax(dim=1)
    return hidden[torch.arange(hidden.size(0), device=hidden.device), last]


class ALMExpert(nn.Module):
    def __init__(self, cfg, device="cpu", check_files=True):
        super().__init__()
        stats = cfg["train_standard_stats"]
        self.spec = cfg["backbone"]
        settings = cfg["alm"]
        if check_files:
            from ..assets import require_model
            require_model(self.spec["pin"], self.spec["local_dir"])
        processor, backbone = load_backbone(self.spec)
        self.processor = processor
        self.prompt = dict(settings["prompt"])
        self.frozen_modules = tuple(settings.get("frozen_modules", ["audio_tower"]))
        backbone.requires_grad_(False)
        if getattr(backbone, "config", None) is not None and hasattr(backbone.config, "use_cache"):
            backbone.config.use_cache = False
        lora = settings["lora"]
        from peft import LoraConfig, get_peft_model
        targets = lora_targets(backbone, lora["target_modules"])
        if lora.get("frozen_module_targets"):
            targets = sorted(set(targets) | set(frozen_module_targets(backbone, lora["frozen_module_targets"])))
        backbone = get_peft_model(backbone, LoraConfig(
            r=int(lora["rank"]), lora_alpha=int(lora["alpha"]), lora_dropout=float(lora.get("dropout", 0.0)),
            target_modules=targets, bias="none"))
        prefix = "base_model.model."
        adapted = {n[len(prefix):] if n.startswith(prefix) else n
                   for n, m in backbone.named_modules() if hasattr(m, "lora_A") and hasattr(m, "base_layer")}
        if adapted != set(targets):
            raise ValueError("peft placed LoRA adapters outside the explicit target list")
        if settings.get("gradient_checkpointing", True) and hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.backbone = backbone
        width = self._hidden_size(backbone)
        hidden = int(settings.get("hidden", 1024))
        self.score_head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(),
                                        nn.Dropout(float(settings.get("dropout", 0.1))), nn.Linear(hidden, 1))
        with torch.no_grad():  # start at the Train mean
            self.score_head[-1].bias.fill_(float(stats["mean"]))
        self.standardize_layer = StandardizeLayer(stats["mean"], stats["std"])
        in_frozen = [n for n, p in self.backbone.named_parameters()
                     if p.requires_grad and any(f".{m}." in f".{n}" for m in self.frozen_modules)]
        if [n for n in in_frozen if ".lora_" not in n]:
            raise ValueError("Base weights of a frozen module became trainable")
        self._saved = {n for n, p in self.named_parameters() if p.requires_grad}
        self._saved |= {f"score_head.{n}" for n in self.score_head.state_dict()}
        self.backbone_dtype = next(self.backbone.parameters()).dtype
        self.score_head.to(device)
        self.backbone.to(device)
        self.train()

    @staticmethod
    def _hidden_size(model):
        config = getattr(model, "config", None)
        for candidate in (config, getattr(config, "text_config", None),
                          getattr(getattr(config, "thinker_config", None), "text_config", None)):
            if candidate is not None and getattr(candidate, "hidden_size", None):
                return int(candidate.hidden_size)
        raise ValueError("Cannot infer the ALM hidden size")

    def train(self, mode=True):
        super().train(mode)
        if not mode:
            self.backbone.eval()
        else:
            for name, module in self.backbone.named_modules():
                if any(name.endswith(m) for m in self.frozen_modules):
                    module.eval()
        return self

    def forward(self, batch, inference=False):
        device = self.score_head[0].weight.device
        inputs = processor_inputs(self.processor, batch, self.prompt, self.spec, device, self.backbone_dtype)
        outputs = self.backbone(**inputs, output_hidden_states=True, return_dict=True)
        pooled = pool_last(outputs.hidden_states[-1], inputs["attention_mask"])
        raw = self.score_head(pooled.float()).squeeze(-1)
        return raw if inference else (raw - self.standardize_layer.mean) / self.standardize_layer.std

    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        full = super().state_dict(*args, destination=None, prefix=prefix, keep_vars=keep_vars)
        out = OrderedDict((k, v) for k, v in full.items() if k[len(prefix):] in self._saved)
        if destination is not None:
            destination.update(out)
            return destination
        return out

    def load_state_dict(self, state_dict, strict=True, assign=False):
        keys = set(state_dict)
        if strict and keys != self._saved:
            raise RuntimeError(f"ALM checkpoint keys differ: missing {sorted(self._saved - keys)[:3]}, "
                               f"unexpected {sorted(keys - self._saved)[:3]}")
        result = super().load_state_dict(state_dict, strict=False, assign=assign)
        if result.unexpected_keys:
            raise RuntimeError(f"Unexpected ALM checkpoint keys: {result.unexpected_keys[:3]}")
        return result
