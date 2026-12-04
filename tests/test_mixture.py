"""Bank, gate fitting, teacher and scoring on synthetic expert predictions (no models are run)."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from sa_moe import gate, mixture, pipeline
from sa_moe.workspace import Workspace, systems

EXPERTS = ["aurola", "af3", "m2d", "finelap", "qwen3", "krr"]


def bank_frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(0, 10, n)
    frame = pd.DataFrame({"wav_file_name": [f"{i:05d}.wav" for i in range(n)], "text": [f"c{i}" for i in range(n)],
                          "average_score": y, "fold": np.repeat(list("ABCD"), n // 4)})
    for j, expert in enumerate(EXPERTS):
        frame[expert] = (0.5 + 0.1 * j) * y + rng.normal(0, 1 + 0.3 * j, n)
    return frame


class MixtureTest(unittest.TestCase):
    def workspace(self, tmp, mode):
        ws = Workspace.of("scratch", f"{tmp}/w")
        pipeline.set_gate_mode(ws, mode)
        for system in ("sa-moe", "distsa-moe", "sa-moe-dq"):
            ws.system_dir(system).mkdir(parents=True)
            bank_frame(seed=len(system)).to_csv(ws.system_dir(system) / "bank.csv", index=False)
        return ws

    def test_published_gate_and_teacher(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self.workspace(tmp, "published")
            model = mixture.fit_gate(ws, "sa-moe")
            self.assertEqual((model["q"], model["T"]), (systems()["sa-moe"]["gate"]["q"], systems()["sa-moe"]["gate"]["T"]))
            self.assertEqual(model["settings"]["source"], "published")
            for system in ("distsa-moe", "sa-moe-dq"):
                fitted_system = mixture.fit_gate(ws, system)
                self.assertEqual((fitted_system["q"], fitted_system["T"]), (systems()[system]["gate"]["q"], systems()[system]["gate"]["T"]))
            mixture.build_teacher(ws)
            teacher = pd.read_csv(ws.teacher_dir() / "train_teacher.csv")
            self.assertEqual(len(teacher), 400)
            self.assertTrue(np.isfinite(teacher.pseudo_score).all())
            # cross-fitting: fold A's teacher scores come from a gate fitted without fold A
            frame = bank_frame(seed=len("sa-moe"))
            held = (frame.fold == "A").to_numpy()
            fitted = gate.fit(frame.loc[~held, EXPERTS].to_numpy(), frame.average_score[~held], model["q"], model["T"], EXPERTS)
            np.testing.assert_allclose(teacher.pseudo_score[held], gate.predict(fitted, frame.loc[held, EXPERTS].to_numpy()))
            self.assertTrue(all((ws.teacher_dir() / f"gate_{f}.json").exists() for f in "ABCD"))

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_searched_gate(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(gate, "SEARCH_TRIALS", 4):
            ws = self.workspace(tmp, "search")
            model = mixture.fit_gate(ws, "distsa-moe")
            search = pd.read_csv(ws.gate_dir("distsa-moe") / "search" / "trials.csv")
            self.assertEqual(len(search), 4)
            best = search.loc[search.objective.idxmax()]
            self.assertAlmostEqual(model["q"], best.q)
            self.assertEqual(model["settings"]["source"], "search")
            self.assertEqual(mixture.fit_gate(ws, "distsa-moe"), gate.load(ws.gate_dir("distsa-moe") / "gate.json"))

    def test_score_set_reads_owner_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = self.workspace(tmp, "published")
            role = "query-0000000000000000"
            names = [f"{i:06d}.wav" for i in range(5)]
            folder = ws.path / "queries" / role
            folder.mkdir(parents=True)
            pd.DataFrame({"wav_file_name": names, "text": list("abcde")}).to_csv(folder / "metadata.csv", index=False)
            for system, expert in [("sa-moe", e) for e in EXPERTS if e != "qwen3"] + [("distsa-moe", "qwen3")]:
                path = ws.system_dir(system) / "predictions" / expert / "full" / f"{role}.csv"
                path.parent.mkdir(parents=True)
                pd.DataFrame({"wav_file_name": names, "pred_score": np.linspace(1, 9, 5)}).to_csv(path, index=False)
            model = mixture.fit_gate(ws, "sa-moe-dq")
            out = pd.read_csv(mixture.score_set(ws, "sa-moe-dq", role, model))
            self.assertEqual(out.wav_file_name.tolist(), names)
            self.assertTrue(np.isfinite(out.pred_score).all())
            alone = pd.read_csv(mixture.score_expert(ws, "distsa-moe", "qwen3", role, name="distqwen3"))
            self.assertEqual(alone.pred_score.tolist(), np.linspace(1, 9, 5).tolist())
            self.assertTrue((ws.system_dir("distqwen3") / "outputs" / f"{role}.csv").exists())


if __name__ == "__main__":
    unittest.main()
