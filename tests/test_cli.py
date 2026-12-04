import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from sa_moe import experts, pipeline
from sa_moe.__main__ import main
from sa_moe.common import ROOT
from sa_moe.workspace import WORK, Workspace, default_settings, released, resolve, unreleased


class WorkspaceTest(unittest.TestCase):
    def test_default_layout(self):
        settings = default_settings()
        self.assertEqual(Path(settings["dataset"]), ROOT / "data" / "XACLE_Challenge_2027_development_dataset")
        self.assertEqual(Path(settings["checkpoints"]), ROOT / "checkpoints")
        self.assertEqual(WORK["release"], ROOT / "work" / "release")

    def test_tracks_and_released_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace(f"{tmp}/w")
            self.assertFalse((Path(tmp) / "w").exists())  # nothing written before the first claim
            self.assertIsNone(released(ws, "sa-moe", "aurola", "full"))
            ws = Workspace.of("release", f"{tmp}/w")
            ckpt = ROOT / "checkpoints"
            self.assertEqual(released(ws, "sa-moe", "qwen3", "full"), ckpt / "SA-MoE" / "qwen3.safetensors")
            self.assertEqual(released(ws, "distsa-moe", "af3", "full"), ckpt / "DistSA-MoE" / "af3.safetensors")
            self.assertEqual(released(ws, "distsa-moe", "finelap", "full"), ckpt / "SA-MoE" / "finelap.safetensors")
            self.assertEqual(released(ws, "sa-moe-dq", "qwen3", "full"), ckpt / "DistSA-MoE" / "qwen3.safetensors")
            self.assertEqual(released(ws, "sa-moe-dq", "af3", "full"), ckpt / "SA-MoE" / "af3.safetensors")
            self.assertIsNone(released(ws, "sa-moe", "m2d", "full"))
            self.assertIsNone(released(ws, "sa-moe", "af3", "B"))  # fold models are not released
            # reused experts share one run folder: the owner's
            self.assertEqual(ws.run_dir("distsa-moe", "m2d", "full"), ws.run_dir("sa-moe", "m2d", "full"))
            self.assertEqual(ws.prediction("sa-moe-dq", "qwen3", "A", "oof"),
                             ws.path / "distsa-moe" / "predictions" / "qwen3" / "A" / "oof.csv")
            with self.assertRaises(ValueError):
                Workspace.of("scratch", f"{tmp}/w")
            with self.assertRaises(ValueError):
                experts.train_expert(ws, "sa-moe", "aurola", "full")
            self.assertEqual(Workspace(f"{tmp}/w").settings["track"], "release")
            self.assertEqual(unreleased("distsa-moe"), ["m2d"])

    def test_resolve_model_ids(self):
        self.assertEqual(resolve("distqwen3"), ("distsa-moe", "qwen3"))
        self.assertEqual(resolve("sa-moe", "m2d"), ("sa-moe", "m2d"))
        with self.assertRaises(ValueError):
            resolve("distqwen3", "af3")
        with self.assertRaises(ValueError):
            resolve("moe")

    def test_student_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace.of("scratch", f"{tmp}/w")
            ws.settings["external_pool"] = tmp
            (Path(tmp) / "pairs.csv").write_text("wav_file_name,text\n")
            stats = {"mean": 0.0, "std": 1.0}
            self.assertEqual(ws.expert_config("sa-moe", "aurola", stats)["early_stop_patience"], 4)
            student = ws.expert_config("distsa-moe", "aurola", stats)
            self.assertEqual(student["early_stop_patience"], 2)
            self.assertEqual(student["external_root"], tmp)
            self.assertEqual(ws.expert_config("distsa-moe", "qwen3", stats)["early_stop_patience"], 2)
            self.assertEqual(ws.expert_config("distsa-moe", "af3", stats)["early_stop_patience"], 10)
            self.assertNotIn("external_root", ws.expert_config("distsa-moe", "m2d", stats))  # SA-MoE's M2D-CLAP
            self.assertNotIn("external_root", ws.expert_config("sa-moe-dq", "aurola", stats))

    def test_gate_mode_is_fixed_per_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace.of("scratch", f"{tmp}/w")
            pipeline.set_gate_mode(ws, "published")
            pipeline.set_gate_mode(ws, "published")
            with self.assertRaises(ValueError):
                pipeline.set_gate_mode(ws, "search")
            self.assertEqual(Workspace(f"{tmp}/w").settings["gate_mode"], "published")

    def test_missing_release_and_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace.of("release", f"{tmp}/w")
            ws.settings["checkpoints"] = f"{tmp}/none"
            ws.settings["evaluation"]["metadata"] = f"{tmp}/none.csv"
            with self.assertRaises(FileNotFoundError):
                pipeline.infer(ws, "sa-moe")
            with self.assertRaises(FileNotFoundError):
                pipeline.infer(ws, "distqwen3")
            with self.assertRaises(FileNotFoundError):
                ws.query_frame("evaluation")
            self.assertEqual(ws.default_sets(), ["test"])

    def test_api_needs_released_files(self):
        from sa_moe import XACLEModel
        with self.assertRaises(ValueError):
            XACLEModel.from_pretrained("other")
        with tempfile.TemporaryDirectory() as tmp:
            Workspace.of("release", f"{tmp}/w")
            with self.assertRaises(ValueError):
                XACLEModel.from_pretrained("sa-moe", expert="beats", work=f"{tmp}/w")
            with self.assertRaises(FileNotFoundError):
                XACLEModel.from_pretrained("sa-moe-dq", work=f"{tmp}/w", without=("m2d",))
            with self.assertRaises(FileNotFoundError):  # M2D-CLAP is never released: needs prepare
                XACLEModel.from_pretrained("distsa-moe", expert="m2d", work=f"{tmp}/w")

    def test_cli_choices(self):
        from sa_moe.__main__ import build_parser
        parser = build_parser()
        for model in ("sa-moe", "distsa-moe", "distqwen3", "sa-moe-dq"):
            self.assertEqual(parser.parse_args(["infer", "--model", model]).model, model)
        self.assertEqual(parser.parse_args(["train", "--model", "sa-moe"]).gate, "search")
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser.parse_args(["infer", "--model", "moe"])
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser.parse_args(["prepare", "--model", "sa-moe"])  # one M2D-CLAP serves every model
        args = parser.parse_args(["external-pool", "build"])
        self.assertEqual((args.sources, args.out, args.seed), ("data/external", "data/external_pool", 0))
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            parser.parse_args(["external-pool", "materialize"])

    def test_check_command(self):
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["check"]), 0)
        self.assertIn("checkpoints/SA-MoE", out.getvalue())
        self.assertIn("checkpoints/SA-MoE-DQ", out.getvalue())
        self.assertIn("third_party/portable_m2d.py", out.getvalue())

    def test_write_predictions_rounding(self):
        with tempfile.TemporaryDirectory() as tmp:
            frame = pd.DataFrame({"wav_file_name": ["a.wav", "b.wav"]})
            experts.write_predictions(Path(tmp) / "p.csv", frame, [1.23456, 7.891], experts.decimals_of("test"))
            self.assertEqual(pd.read_csv(Path(tmp) / "p.csv").pred_score.tolist(), [1.23, 7.89])
            experts.write_predictions(Path(tmp) / "o.csv", frame, [1.23456, 7.891], experts.decimals_of("oof"))
            self.assertEqual(pd.read_csv(Path(tmp) / "o.csv").pred_score.tolist(), [1.23456, 7.891])
            with self.assertRaises(ValueError):
                experts.write_predictions(Path(tmp) / "x.csv", frame, [np.nan, 1.0], 2)


if __name__ == "__main__":
    unittest.main()
