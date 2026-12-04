"""Neural experts. The KRR expert (kernel ridge regression on frozen features) lives in sa_moe/krr.py."""


def build_model(cfg, device="cpu"):
    kind = cfg["architecture"]
    if kind == "m2d":
        from .m2d import M2DExpert
        return M2DExpert(cfg, device)
    if kind == "alm":
        from .alm import ALMExpert
        return ALMExpert(cfg, device)
    if kind == "finelap":
        from .finelap import FineLAPExpert
        return FineLAPExpert(cfg, device)
    raise ValueError(f"Unknown architecture: {kind}")
