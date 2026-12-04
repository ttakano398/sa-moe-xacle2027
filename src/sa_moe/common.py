"""Small shared helpers: paths, hashing, JSON, atomic saves, seeding and devices."""
import hashlib
import json
import os
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # repository root; install with `pip install -e .`
CONFIGS = ROOT / "configs"


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def content_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def atomic_torch_save(obj, path):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def deep_update(base, patch):
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


CUBLAS_WORKSPACE_CONFIG = ":4096:8"  # required by cuBLAS for deterministic results


def seed_everything(seed):
    """Seed every generator and select deterministic GPU kernels, so that a rerun on the same hardware and
    software gives the same result. Call it before the first CUDA operation of the process.
    Ops without a deterministic implementation only warn (warn_only=True)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", CUBLAS_WORKSPACE_CONFIG)
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def choose_device(name):
    import torch
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in this environment")
    device = torch.device(name)
    if device.type == "cuda":
        # Kernel preflight. It also draws from the CUDA generator exactly as the original training runs
        # did, so dropout masks follow the same random stream after seed_everything().
        with torch.enable_grad():
            weights = torch.randn(4, 4, device=device, requires_grad=True)
            embedded = torch.nn.functional.embedding(torch.tensor([0, 1], device=device), weights)
            (embedded @ weights).square().sum().backward()
            torch.cuda.synchronize(device)
    return device


def move_to_device(batch, device):
    import torch
    return {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
