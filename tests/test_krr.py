import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from sa_moe import krr


class KrrTest(unittest.TestCase):
    def test_released_format_matches_trained(self):
        rng = np.random.default_rng(0)
        x, y = rng.normal(size=(40, 6)), rng.normal(size=40)
        model = krr.fit_krr(x, y, device="cpu")
        model["raw_stats"] = {"mean": 5.0, "std": 2.0}
        with tempfile.TemporaryDirectory() as tmp:
            krr.save_model(model, Path(tmp) / "krr.pt")
            from safetensors.torch import save_file
            save_file({k: model[k].contiguous() for k in ("mean", "std", "train", "coef", "offset")},
                      str(Path(tmp) / "krr.safetensors"),
                      metadata={"encoders": json.dumps(list(krr.ENCODERS)), "gamma": repr(model["gamma"]),
                                "raw_stats": json.dumps(model["raw_stats"])})
            query = rng.normal(size=(7, 6))
            trained = krr.predict_raw(krr.load_model(Path(tmp) / "krr.pt"), query)
            released = krr.predict_raw(krr.load_model(Path(tmp) / "krr.safetensors"), query)
            np.testing.assert_array_equal(trained, released)
            self.assertTrue(torch.is_tensor(krr.load_model(Path(tmp) / "krr.safetensors")["offset"]))


if __name__ == "__main__":
    unittest.main()
