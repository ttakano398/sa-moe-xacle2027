import types
import unittest
from unittest import mock

import torch
import torch.nn as nn
import torch.nn.functional as F

from sa_moe.models import finelap
from sa_moe.train import build_optimizer

DIM, BLOCKS = 6, 12


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()

    def forward(self, x):
        return x + self.attn.qkv(x)[..., :DIM]


class Encoder(nn.Module):
    """Stands in for FineLAP's EAT tower: [B, 1, frames, mels] -> [B, tokens, DIM]."""

    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.blocks = nn.ModuleList(Block() for _ in range(BLOCKS))
        self.stem = nn.Linear(128, DIM)

    def extract_features(self, mel):
        x = self.stem(mel[:, 0, :4, :])
        for block in self.model.blocks:
            x = block(x)
        return x


class FakeFineLAP(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = types.SimpleNamespace(unify_audio_proj=False)
        self.audio_encoder = Encoder()
        self.global_audio_proj = nn.Sequential(nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, DIM))
        self.text_proj = nn.Linear(3, DIM)

    def get_global_text_embeds(self, tokens, device=None):
        return F.normalize(self.text_proj(tokens), dim=-1)


CFG = {"lora": {"rank": 2, "alpha": 4}, "train_standard_stats": {"mean": 5.0, "std": 2.0}, "lr": 3e-5,
       "optimizer": {"weight_decay": 0.0}}


def batch():
    torch.manual_seed(1)
    return {"wavs": torch.randn(2, 16000), "wav_lengths": torch.tensor([16000, 12000]),
            "caption_tokens": torch.randn(2, 3)}


def expert(base=None):
    torch.manual_seed(0)
    return finelap.FineLAPExpert(CFG, finelap=base or FakeFineLAP())


class FineLAPExpertTest(unittest.TestCase):
    def test_trainable_parts(self):
        model = expert()
        names = model.trained_names()
        lora = [n for n in names if ".attn.qkv." in n]
        self.assertEqual(len(lora), 4 * BLOCKS)  # query.a/b and value.a/b of every block
        self.assertTrue(all(n.endswith((".query.a", ".query.b", ".value.a", ".value.b")) for n in lora))
        self.assertEqual(sorted(set(names) - set(lora)),
                         sorted("finelap.global_audio_proj." + n for n, _ in nn.Sequential(
                             nn.Linear(DIM, DIM), nn.ReLU(), nn.Linear(DIM, DIM)).named_parameters()))
        optimizer = build_optimizer(model, CFG)
        self.assertEqual(len(optimizer.param_groups), 1)
        self.assertEqual(optimizer.param_groups[0]["lr"], 3e-5)
        self.assertEqual(sum(len(g["params"]) for g in optimizer.param_groups), len(names))
        model.train()
        self.assertFalse(model.finelap.training)

    def test_starts_from_pretrained_and_frozen_parts_stay(self):
        base = FakeFineLAP()
        reference = {k: v.clone() for k, v in base.state_dict().items()}
        model = expert(base)
        b = batch()
        with mock.patch.object(finelap, "log_mel", lambda w, l: torch.randn(2, 1, 1024, 128, generator=torch.Generator().manual_seed(2))):
            plain = FakeFineLAP()
            plain.load_state_dict(reference)
            mel = finelap.log_mel(b["wavs"], b["wav_lengths"])
            audio = F.normalize(plain.global_audio_proj(plain.audio_encoder.extract_features(mel)[:, 0]), dim=-1)
            expected = 10 * F.cosine_similarity(audio, plain.get_global_text_embeds(b["caption_tokens"]), dim=-1)
            self.assertTrue(torch.allclose(model(b, inference=True), expected, atol=1e-6))  # LoRA B starts at 0
            self.assertTrue(torch.allclose(model(b), (expected - 5.0) / 2.0, atol=1e-6))
            optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-2)
            model.train()
            model(b).square().mean().backward()
            optimizer.step()
        state = model.state_dict()
        trained = set(model.trained_names())
        for key, value in state.items():
            source = key.removeprefix("finelap.").replace(".qkv.base.", ".qkv.")
            if key not in trained and source in reference:
                self.assertTrue(torch.equal(value, reference[source]), key)
        self.assertFalse(torch.equal(state["finelap.global_audio_proj.0.weight"], reference["global_audio_proj.0.weight"]))

    def test_release_roundtrip(self):
        model = expert()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.add_(0.1)
        release = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        fresh = expert()
        fresh.load_release(release)
        self.assertTrue(all(torch.equal(fresh.state_dict()[k], v) for k, v in model.state_dict().items()))
        with self.assertRaises(ValueError):
            fresh.load_release({k: v for k, v in list(release.items())[1:]})
        with self.assertRaises(ValueError):
            fresh.load_release({**release, "score_head.0.weight": torch.zeros(1)})


if __name__ == "__main__":
    unittest.main()
