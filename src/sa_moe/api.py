"""Python API: score your own audio-caption pairs with a released model or one of its experts.

    from sa_moe import XACLEModel
    model = XACLEModel.from_pretrained("sa-moe-dq")                # SA-MoE (w/ DistQwen3)
    qwen3 = XACLEModel.from_pretrained("distqwen3")                # DistQwen3 (one expert)
    m2d = XACLEModel.from_pretrained("sa-moe", expert="m2d")       # one expert of a model alone
    scores = model.predict(["dog.wav", "rain.wav"], ["A dog barks twice", "Rain falls on a tin roof"])

The experts need two Python environments and do not fit on one GPU together, so `predict` scores the
whole batch with one expert after another (the same steps as scripts/infer.py) and then combines them
with the gating module. It is meant for batches, not for one pair at a time. Results are cached under
work/release/queries/, keyed by the audio files and captions.
"""
import hashlib
import os
from pathlib import Path


class XACLEModel:
    def __init__(self, model, ws, gate=None, expert=None, name=None):
        self.model, self.ws, self.gate, self.expert, self.name = model, ws, gate, expert, name

    @classmethod
    def from_pretrained(cls, model="sa-moe-dq", expert=None, without=(), work=None):
        """model: sa-moe | distsa-moe | sa-moe-dq (gate + experts) or distqwen3 (one expert), read from
        checkpoints/<SA-MoE|DistSA-MoE|SA-MoE-DQ>/.
        expert: aurola | af3 | qwen3 | m2d | finelap | krr to use one expert of the model alone.
        M2D-CLAP is not released: run `python scripts/prepare.py` first, or leave it out with
        without=("m2d",) (rescaled gate weights; an approximation)."""
        from .pipeline import ready_expert, released_gate
        from .workspace import EXPERTS, SINGLE, Workspace, resolve
        system, chosen = resolve(model, expert)
        if chosen is not None and chosen not in EXPERTS:
            raise ValueError(f"expert must be one of {EXPERTS}")
        ws = Workspace.of("release", work)
        if chosen is not None:
            ready_expert(ws, system, chosen)
            return cls(system, ws, expert=chosen, name=model if model in SINGLE else None)
        return cls(system, ws, gate=released_gate(ws, system, tuple(without)))

    @property
    def experts(self):
        return [self.expert] if self.expert else list(self.gate["columns"])

    def predict(self, audio, captions):
        """Scores (0-10 scale, 2 decimals as in the challenge) for audio[i] paired with captions[i]."""
        import pandas as pd
        from .mixture import score_expert, score_set
        role, names = self._query(audio, captions)
        out = (score_expert(self.ws, self.model, self.expert, role, name=self.name) if self.expert
               else score_set(self.ws, self.model, role, self.gate))
        return pd.read_csv(out).set_index("wav_file_name").pred_score.loc[names].to_numpy()

    def _query(self, audio, captions):
        """Register the pairs as a set of this workspace (symlinked audio, one ID per pair)."""
        import pandas as pd
        audio, captions = [Path(a).resolve() for a in audio], [str(c) for c in captions]
        if len(audio) != len(captions) or not audio:
            raise ValueError("Give one caption per audio file")
        missing = [str(a) for a in audio if not a.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing audio: {missing[:3]}")
        digest = hashlib.sha256()
        for path, caption in zip(audio, captions):
            stat = path.stat()
            digest.update(f"{path}\0{stat.st_size}\0{stat.st_mtime_ns}\0{caption}\n".encode())
        role = f"query-{digest.hexdigest()[:16]}"
        folder = self.ws.path / "queries" / role
        names = [f"{i:06d}{a.suffix}" for i, a in enumerate(audio)]  # repeated audio with other captions stays apart
        if not (folder / "metadata.csv").exists():
            (folder / "wav").mkdir(parents=True, exist_ok=True)
            for name, path in zip(names, audio):
                if not (folder / "wav" / name).is_symlink():
                    os.symlink(path, folder / "wav" / name)
            tmp = folder / "metadata.csv.tmp"
            pd.DataFrame({"wav_file_name": names, "text": captions}).to_csv(tmp, index=False)
            os.replace(tmp, folder / "metadata.csv")
        return role, names
