import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sa_moe import data


def ratings(names, listeners=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i, name in enumerate(names):
        for j in range(listeners):
            rows.append({"wav_file_name": name, "Caption": f"caption {i}", "listener id": f"L{(i + j) % 5}",
                         "REL": int(np.clip(round(i % 11 + rng.normal(0, 1)), 0, 10))})
    return pd.DataFrame(rows)


class ScreeningTest(unittest.TestCase):
    def test_outlier_rating_removed(self):
        df = pd.DataFrame({"wav_file_name": ["a"] * 3 + ["b"] * 2, "listener_id": ["x", "y", "z", "x", "y"],
                           "score": [2, 3, 10, 0, 9]})
        kept = data.apply_screening(df, 5)
        self.assertEqual(kept["score"].tolist(), [2, 3])  # 10 is >5 from both; clip b has no agreeing pair
        self.assertEqual(len(data.apply_screening(df, None)), 5)


class PrepareTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        meta = self.root / "meta"
        meta.mkdir()
        ratings([f"t{i:04d}.wav" for i in range(1200)]).to_csv(meta / "train.csv", index=False)
        ratings([f"v{i:03d}.wav" for i in range(60)], seed=1).to_csv(meta / "validation.csv", index=False)
        self.meta = meta

    def tearDown(self):
        self.tmp.cleanup()

    def test_prepare_writes_lists_and_stats(self):
        paths, stats = data.prepare(self.meta, self.root / "out", 5)
        train = pd.read_csv(paths["train"])
        validation = pd.read_csv(paths["validation"])
        self.assertEqual(len(train), 1200)
        self.assertLessEqual(len(validation), 60)
        self.assertTrue(np.isfinite(train.average_score).all())
        self.assertAlmostEqual(validation.global_mean.iloc[0], stats["mean"])
        self.assertTrue((self.root / "out" / "preprocessing_report.json").exists())

    def test_teacher_mix(self):
        paths, _ = data.prepare(self.meta, self.root / "plain", 5)
        human = pd.read_csv(paths["train"])
        teacher = human[["wav_file_name", "text"]].assign(pseudo_score=human.average_score * 3 + 5)
        teacher.to_csv(self.root / "teacher.csv", index=False)
        external = pd.DataFrame({"wav_file_name": ["ext/clip_0.wav", "ext/clip_1.wav"], "text": ["x", "y"],
                                 "pseudo_score": [5.0, 8.0]})
        external.to_csv(self.root / "external.csv", index=False)
        spec = {"path": str(self.root / "teacher.csv"), "weight": 0.7, "external": str(self.root / "external.csv")}
        paths, _ = data.prepare(self.meta, self.root / "mixed", 5, spec)
        mixed = pd.read_csv(paths["train"])
        own = mixed[~mixed.wav_file_name.str.startswith("ext/")]
        # a teacher that is an affine map of the human target is moment-matched back onto it
        np.testing.assert_allclose(own.average_score, human.average_score, atol=1e-9)
        self.assertEqual(int(mixed.wav_file_name.str.startswith("ext/").sum()), 2)
        ext = mixed.set_index("wav_file_name").loc[["ext/clip_0.wav", "ext/clip_1.wav"], "average_score"].to_numpy()
        expected = (np.array([5.0, 8.0]) - teacher.pseudo_score.mean()) / teacher.pseudo_score.std() \
            * human.average_score.std() + human.average_score.mean()
        np.testing.assert_allclose(ext, expected, atol=1e-9)

    def test_bad_teacher_rejected(self):
        paths, _ = data.prepare(self.meta, self.root / "plain", 5)
        human = pd.read_csv(paths["train"])
        teacher = human[["wav_file_name", "text"]].assign(pseudo_score=1.0)
        teacher.loc[0, "wav_file_name"] = "unknown.wav"
        teacher.to_csv(self.root / "teacher.csv", index=False)
        with self.assertRaises(ValueError):
            data.prepare(self.meta, self.root / "bad", 5, {"path": str(self.root / "teacher.csv"), "weight": 0.7})

    def test_external_audio_path(self):
        self.assertEqual(data.audio_path("/wav", "ext/a/b.wav", "/pool"), Path("/pool/a/b.wav"))
        with self.assertRaises(ValueError):
            data.audio_path("/wav", "ext/a.wav")


if __name__ == "__main__":
    unittest.main()
