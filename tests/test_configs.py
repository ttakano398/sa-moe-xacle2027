import re
import unittest

from sa_moe.common import CONFIGS, read_json
from sa_moe.workspace import SINGLE, is_student, owner, recipe, release_files, release_info, systems, unreleased

HEX = re.compile(r"[0-9a-f]{64}")
EXPERTS = ["aurola", "af3", "m2d", "finelap", "qwen3", "krr"]


class ConfigTest(unittest.TestCase):
    def test_models_and_names(self):
        self.assertEqual(list(systems()), ["sa-moe", "distsa-moe", "sa-moe-dq"])
        names = {"sa-moe": "SA-MoE", "distsa-moe": "DistSA-MoE", "sa-moe-dq": "SA-MoE (w/ DistQwen3)"}
        for name, info in systems().items():
            self.assertEqual(info["experts"], EXPERTS)
            self.assertEqual(info["name"], names[name])
            for expert in info["experts"]:
                self.assertIn(recipe(expert)["env"], ("main", "alm"))
            if info.get("gate"):
                self.assertTrue(0 < info["gate"]["q"] < 1 and info["gate"]["T"] > 0)
        self.assertEqual(systems()["sa-moe-dq"]["short_name"], "SA-MoE-DQ")
        self.assertEqual(SINGLE, {"distqwen3": ("distsa-moe", "qwen3")})

    def test_published_gates(self):
        self.assertEqual(systems()["sa-moe"]["gate"], {"q": 0.8198929529014319, "T": 0.36472840137979146})
        self.assertEqual(systems()["sa-moe-dq"]["gate"], {"q": 0.5924357761618625, "T": 0.7320083714949964})

    def test_distillation_structure(self):
        dist = systems()["distsa-moe"]
        self.assertEqual(dist["teacher"], "sa-moe")
        self.assertEqual(dist["alpha"], 0.7)
        self.assertEqual(dist["students"], ["aurola", "af3", "qwen3"])
        self.assertEqual(dist["student_overrides"], {"aurola": {"early_stop_patience": 2}})
        for expert in EXPERTS:
            self.assertEqual(owner("sa-moe", expert), "sa-moe")
            self.assertEqual(owner("distsa-moe", expert), "distsa-moe" if expert in dist["students"] else "sa-moe")
            self.assertEqual(owner("sa-moe-dq", expert), "distsa-moe" if expert == "qwen3" else "sa-moe")
            self.assertEqual(is_student("distsa-moe", expert), expert in dist["students"])
            self.assertFalse(is_student("sa-moe", expert) or is_student("sa-moe-dq", expert))

    def test_recipes_match_the_runs(self):
        """Table 1 of the paper, checked against the configs of the submitted runs."""
        expected = {"aurola": (3e-5, 4, 10, 4), "qwen3": (3e-5, 4, 10, 2), "af3": (1e-4, 4, 10, 10),
                    "m2d": (6.0788600431831263e-05, 32, 50, 20), "finelap": (3e-5, 32, 50, 20)}
        for expert, (lr, batch, epochs, patience) in expected.items():
            cfg = recipe(expert)
            self.assertEqual((cfg["lr"], cfg["batch_size"], cfg["epochs"], cfg["early_stop_patience"]),
                             (lr, batch, epochs, patience), expert)
            self.assertEqual((cfg["loss"]["weights"], cfg["loss"]["margin"]), ([1.0, 0.5], 0.1))
        for expert in ("aurola", "af3", "qwen3"):
            lora = recipe(expert)["alm"]["lora"]
            self.assertEqual((lora["rank"], lora["alpha"], lora["dropout"]), (16, 32, 0.05))
        self.assertEqual(recipe("af3")["alm"]["lora"]["frozen_module_targets"]["layer_fraction"], 0.25)
        self.assertEqual(recipe("finelap")["lora"], {"rank": 8, "alpha": 16})
        self.assertEqual(recipe("m2d")["m2d"]["adaptation"], {"audio": "full", "text": "frozen"})
        self.assertEqual(recipe("krr")["krr"], {"gamma_scale": 0.5, "alpha": 1.0})

    def test_release_layout(self):
        models = release_info()["models"]
        self.assertEqual(set(models), set(systems()))
        self.assertEqual(sorted(models["sa-moe"]["experts"]), ["af3", "aurola", "finelap", "krr", "qwen3"])
        self.assertEqual(sorted(models["distsa-moe"]["experts"]), ["af3", "aurola", "qwen3"])
        self.assertEqual(models["sa-moe-dq"]["experts"], {})
        for system, info in models.items():
            self.assertEqual(set(info["sha256"]), {info["gate"], *info["experts"].values()})
            self.assertNotIn("folds", info)
            self.assertTrue(all(not n.startswith("folds/") for n in info["sha256"]))
            self.assertEqual(unreleased(system), ["m2d"])  # M2D-CLAP is never released
            homes = {e: home for home, name, _ in release_files(system) for e, n in models[home]["experts"].items()
                     if n == name}
            self.assertEqual({e: owner(system, e) for e in homes}, homes)
        self.assertEqual([(h, n) for h, n, _ in release_files("sa-moe-dq", "qwen3")],
                         [("distsa-moe", "qwen3.safetensors")])

    def test_pins(self):
        pins = read_json(CONFIGS / "pretrained.json")
        for name, spec in pins["models"].items():
            self.assertTrue(spec["files_sha256"], name)
            self.assertTrue(all(HEX.fullmatch(d) for d in spec["files_sha256"].values()), name)
        self.assertTrue(HEX.fullmatch(pins["portable_m2d"]["sha256"]))
        for expert in ("aurola", "af3", "qwen3"):
            self.assertIn(recipe(expert)["backbone"]["pin"], pins["models"])

    def test_folds(self):
        folds = read_json(CONFIGS / "folds.json")
        self.assertEqual(sorted(folds["pairs"]), list("ABCD"))
        generators = [g for pair in folds["pairs"].values() for g in pair]
        self.assertEqual(len(generators), len(set(generators)))


if __name__ == "__main__":
    unittest.main()
