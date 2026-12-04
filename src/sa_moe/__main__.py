"""Command line behind scripts/*.py: python -m sa_moe <command> --help"""
import argparse

from .workspace import EXPERTS, MODELS, SYSTEMS

SETS = ["test", "evaluation"]
GATE_HELP = ("q/T of the gating module: search them on this workspace's OOF bank (Optuna, as in the paper; "
             "default) or use the published values of configs/models/<model>.json")
WORK_HELP = "output folder (default: work/release for prepare/infer, work/scratch for train)"


def build_parser():
    parser = argparse.ArgumentParser(prog="python -m sa_moe", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="check the data, pretrained models and released checkpoints")

    p = sub.add_parser("prepare", help="train what is not released (the full-Train M2D-CLAP) for infer")
    p.add_argument("--work", help=WORK_HELP)

    p = sub.add_parser("infer", help="score test / evaluation with a released model or one expert")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--expert", choices=EXPERTS, help="use this expert alone")
    p.add_argument("--set", nargs="+", choices=SETS, help="default: test, and evaluation if present")
    p.add_argument("--without", default="", help="experts to leave out of the gate, e.g. m2d (approximation)")
    p.add_argument("--work", help=WORK_HELP)

    p = sub.add_parser("train", help="train a model from scratch and score test / evaluation")
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--set", nargs="+", choices=SETS, help="default: test, and evaluation if present")
    p.add_argument("--gate", choices=["search", "published"], default="search", help=GATE_HELP)
    p.add_argument("--work", help=WORK_HELP)

    p = sub.add_parser("train-expert", help="train one expert of one scope from scratch")
    p.add_argument("--model", required=True, choices=SYSTEMS)
    p.add_argument("--expert", required=True, choices=EXPERTS)
    p.add_argument("--scope", default="full", choices=["full", "A", "B", "C", "D"])
    p.add_argument("--limit", type=int, help="smoke run on the first N rows (CPU allowed)")
    p.add_argument("--gate", choices=["search", "published"], default="search",
                   help="for students: how the teacher's gate q/T are set (" + GATE_HELP.split(": ", 1)[1] + ")")
    p.add_argument("--work", help=WORK_HELP)

    p = sub.add_parser("external-pool", help="fetch, build or verify the external pool of DistSA-MoE (docs/external_pool.md)")
    p.add_argument("action", choices=["fetch", "build", "verify"])
    p.add_argument("--sources", default="data/external", help="downloaded Clotho / WavCaps / AudioCaps tables")
    p.add_argument("--only", default="clotho,soundbible,audiocaps", help="fetch: sources to download")
    p.add_argument("--dataset", default="data/XACLE_Challenge_2027_development_dataset",
                   help="build: XACLE development dataset (captions and natural clips to exclude)")
    p.add_argument("--extra-dataset", action="append", default=[],
                   help="build: more XACLE data to exclude, every clip compared (not used for version 1)")
    p.add_argument("--audiocaps-audio", help="build: optional AudioCaps audio folder (not used for version 1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/external_pool", help="build: new pool directory; verify: pool to check")

    p = sub.add_parser("task", help=argparse.SUPPRESS)  # one step inside an expert's environment
    p.add_argument("--work", required=True)
    p.add_argument("name", choices=["train", "predict", "fit-krr", "features"])
    p.add_argument("args", nargs="*")
    p.add_argument("--limit", type=int)
    return parser


def external_pool(args, root):
    import json
    from . import external
    out = root / args.out
    if args.action == "fetch":
        print(external.fetch(root / args.sources, args.only.split(",")))
        return 0
    if args.action == "build":
        extra = [root / p for p in args.extra_dataset]
        audiocaps = root / args.audiocaps_audio if args.audiocaps_audio else None
        differences = external.check_inputs(root / args.dataset, extra, audiocaps, args.seed)
        for line in differences:
            print("input differs from version 1:", line)
        external.build(root / args.sources, out, root / args.dataset, extra, audiocaps, args.seed)
        if differences:
            print(f"built {out} (inputs differ from version 1, so its digests are not compared)")
            return 0
    found, problems = external.verify(out)
    print(json.dumps(found, indent=2))
    for line in problems:
        print("differs from version 1:", line)
    print(f"{out}: {'differs from' if problems else 'same as'} version 1 (configs/external_pool.json)")
    return 1 if problems else 0


def main(argv=None):
    args = build_parser().parse_args(argv)
    from . import pipeline
    from .common import ROOT
    from .workspace import WORK, Workspace
    if args.command == "check":
        from .assets import check
        return check(Workspace(WORK["release"]))
    if args.command == "external-pool":
        return external_pool(args, ROOT)
    if args.command == "task":
        task(Workspace(args.work), args.name, args.args, args.limit)
        return 0
    ws = Workspace.of("release" if args.command in ("prepare", "infer") else "scratch", args.work)
    if args.command == "prepare":
        for path in pipeline.prepare_release(ws):
            print(f"ready: {path}")
    elif args.command == "infer":
        without = [e for e in args.without.split(",") if e]
        for path in pipeline.infer(ws, args.model, args.set or ws.default_sets(), without, args.expert):
            print(path)
    elif args.command == "train":
        for path in pipeline.run(ws, args.model, args.set or ws.default_sets(), args.gate):
            print(path)
    elif args.command == "train-expert":
        from .experts import train_expert
        pipeline.set_gate_mode(ws, args.gate)
        train_expert(ws, args.model, args.expert, args.scope, args.limit)
    return 0


def task(ws, name, args, limit):
    from . import experts
    from .common import read_json
    if name == "train":
        from .train import prune, train
        system, expert, scope = args
        run = ws.run_dir(system, expert, scope)
        cfg = read_json(run / "resolved_config.json")
        if limit:  # smoke run in its own folder, never mixed with the real run
            cfg["device"] = "auto"
            train(cfg, run.with_name(f"{scope}-smoke{limit}"), resume=False, limit=limit)
        else:
            train(cfg, run, resume=True)
            prune(run)
    elif name == "predict":
        experts.predict_task(ws, *args)
    elif name == "fit-krr":
        experts.fit_krr(ws, *args)
    elif name == "features":
        experts.extract_features(ws, *args)


if __name__ == "__main__":
    raise SystemExit(main())
