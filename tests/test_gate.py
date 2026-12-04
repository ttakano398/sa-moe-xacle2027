import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sa_moe import gate


def synthetic(n=600, k=4, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.uniform(0, 10, n)
    scores = np.stack([a * y + b + rng.normal(0, s, n)
                       for a, b, s in zip((1.0, 0.5, 2.0, 0.8), (0.0, 3.0, -4.0, 1.0), (1.0, 1.5, 2.0, 3.0))][:k], 1)
    return scores, y


class GateTest(unittest.TestCase):
    def test_fit_predict(self):
        scores, y = synthetic()
        model = gate.fit(scores, y, 0.8, 0.1, list("abcd"))
        self.assertEqual(model["kind"], "score-adaptive")
        pred, weights = gate.predict(model, scores, return_weights=True)
        self.assertGreater(gate.srcc(pred, y), gate.srcc(scores[:, 3], y))
        self.assertTrue((np.asarray(model["w_low"]) >= 0).all() and (np.asarray(model["w_high"]) >= 0).all())
        self.assertAlmostEqual(sum(model["preliminary_weights"]), 1.0)
        calibration = np.asarray(model["calibration"])
        preliminary = (scores * calibration[:, 0] + calibration[:, 1]) @ model["preliminary_weights"]
        self.assertAlmostEqual(model["tau"], float(np.quantile(preliminary, 0.8)))
        self.assertEqual(weights.shape, scores.shape)

    def test_gating_coefficient_switches_weights(self):
        scores, y = synthetic()
        model = gate.fit(scores, y, 0.5, 0.01, list("abcd"))
        _, weights = gate.predict(model, np.array([[0.0, 3.0, -4.0, 1.0], [10.0, 8.0, 16.0, 9.0]]), return_weights=True)
        np.testing.assert_allclose(weights[0], model["w_low"], atol=1e-9)
        np.testing.assert_allclose(weights[1], model["w_high"], atol=1e-9)

    def test_save_load_roundtrip(self):
        scores, y = synthetic()
        model = gate.fit(scores, y, 0.7, 0.05, list("abcd"))
        with tempfile.TemporaryDirectory() as tmp:
            gate.save(model, Path(tmp) / "gate.json")
            loaded = gate.load(Path(tmp) / "gate.json")
        np.testing.assert_array_equal(gate.predict(model, scores), gate.predict(loaded, scores))

    def test_without_keeps_total_weight(self):
        scores, y = synthetic()
        model = gate.fit(scores, y, 0.8, 0.1, list("abcd"))
        reduced = gate.without(model, {"b"})
        self.assertEqual(reduced["columns"], ["a", "c", "d"])
        for key in ("preliminary_weights", "w_low", "w_high"):
            self.assertAlmostEqual(sum(reduced[key]), sum(model[key]))
        self.assertEqual(gate.predict(reduced, scores[:, [0, 2, 3]]).shape, (len(y),))
        with self.assertRaises(ValueError):
            gate.without(model, set("abcd"))
        with self.assertRaises(ValueError):
            gate.without(model, set())

    def test_cross_validate(self):
        scores, y = synthetic()
        folds = np.repeat(list("ABCD"), len(y) // 4)
        value, per_fold = gate.cross_validate(scores, y, folds, 0.8, 0.1, list("abcd"))
        self.assertEqual(sorted(per_fold), list("ABCD"))
        self.assertAlmostEqual(value, np.mean(list(per_fold.values())))

    @unittest.skipUnless(importlib.util.find_spec("optuna"), "optuna not installed")
    def test_search_is_deterministic_and_resumes(self):
        scores, y = synthetic()
        folds = np.repeat(list("ABCD"), len(y) // 4)
        with tempfile.TemporaryDirectory() as tmp:
            records, best = gate.search(scores, y, folds, list("abcd"), Path(tmp) / "a", trials=6)
            _, again = gate.search(scores, y, folds, list("abcd"), Path(tmp) / "b", trials=6)
            resumed, more = gate.search(scores, y, folds, list("abcd"), Path(tmp) / "a", trials=8)
        self.assertEqual(len(records), 6)
        self.assertEqual(best, again)
        self.assertEqual(len(resumed), 8)
        self.assertGreaterEqual(more["objective"], best["objective"])
        lo, hi = gate.SEARCH_SPACE["q"]
        self.assertTrue(all(lo <= r["q"] <= hi for r in resumed))


if __name__ == "__main__":
    unittest.main()
