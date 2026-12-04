"""The external pool builder on synthetic data: same inputs give the same pool; each rule is applied."""
import importlib.util
import json
import re
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from sa_moe import external

HAVE_AUDIO = all(importlib.util.find_spec(m) for m in ("torch", "torchaudio", "soundfile", "scipy"))


def texture(seed, seconds, rate=16000):
    """Tones switched on and off at random (distinct log-mel patterns per seed) over a little noise."""
    rng = np.random.default_rng(seed)
    n = int(seconds * rate)
    t = np.arange(n) / rate
    wav = 0.01 * rng.normal(size=n)
    for _ in range(12):
        gate = np.repeat(rng.random(int(seconds * 4) + 1) > 0.5, rate // 4)[:n]
        wav += 0.06 * gate * np.sin(2 * np.pi * rng.uniform(100, 6000) * t)
    return wav.astype(np.float32)


def write(path, wav, rate=16000):
    import soundfile as sf
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, rate)


CAPTIONS = [
    "birds sing in a quiet forest", "a car engine starts and idles", "rain falls steadily on a tin roof",
    "people talk in a busy cafe", "a door creaks open slowly", "waves crash on a rocky shore",
    "a train passes over metal tracks", "wind blows through tall grass", "a clock ticks in an empty room",
    "children laugh on a playground", "a dog runs across gravel", "thunder rumbles in the distance",
]


def make_inputs(root):
    """XACLE-like dataset, Clotho-like and SoundBible-like sources; returns (sources, dataset)."""
    from scipy.signal import resample_poly
    dataset, sources = root / "XACLE_dev", root / "external"
    natural, generated = texture(100, 6), texture(101, 6)
    write(dataset / "wav" / "train" / "nat1.wav", natural)
    write(dataset / "wav" / "train" / "gen1.wav", generated)
    (dataset / "meta_data").mkdir(parents=True)
    pd.DataFrame({"wav_file_name": ["nat1.wav", "gen1.wav"], "text": ["A dog barks loudly", "an alarm beeps"],
                  "model_name": ["audiocaps", "some_tta"]}).to_csv(dataset / "meta_data" / "train.csv", index=False)

    clotho = sources / "clotho"
    rows = {"development": [], "evaluation": []}

    def clip(split, name, wav, captions, rate=44100):
        if wav is not None:
            write(clotho / "audio" / split / name, wav, rate)
        rows[split].append({"file_name": name, **{f"caption_{i + 1}": c for i, c in enumerate(captions)}})

    def five(k):
        return [f"{CAPTIONS[k]} {w}" for w in ("today", "outside", "nearby", "again", "softly")]

    long_clip = resample_poly(texture(1, 13), 441, 160).astype(np.float32)
    clip("development", "d0.wav", long_clip, five(0))                                    # clotho-00000 (cropped)
    clip("development", "d1.wav", texture(2, 5, 44100), five(1)[:2] + ["a dog barks, loudly!"] + five(1)[3:])
    clip("development", "d2.wav", 0.5 * natural, five(2), rate=16000)                   # audio of an XACLE natural clip
    clip("development", "d3.wav", None, five(3))                                         # missing audio
    clip("development", "d4.wav", texture(4, 0.5, 44100), five(4))                       # shorter than 1 s
    clip("development", "d5.wav", np.zeros(44100 * 5, np.float32), five(5))              # silent
    clip("development", "d6.wav", long_clip, five(6))                                    # duplicate of d0
    clip("development", "d7.wav", generated, five(7), rate=16000)                        # generated XACLE audio: kept
    for k in (8, 9):
        clip("development", f"d{k}.wav", texture(k, 7, 44100), five(k))
    for k in (10, 11):
        clip("evaluation", f"e{k}.wav", texture(k, 6, 32000), five(k), rate=32000)
    for split, table in rows.items():
        clotho.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(table).to_csv(clotho / f"clotho_captions_{split}.csv", index=False)

    wavcaps = sources / "wavcaps"
    records = []
    for k, sid in enumerate((501, 502, 503, 504)):
        write(wavcaps / "SoundBible_flac" / f"{sid}.flac", texture(200 + k, 4 + k, 44100), 44100)
        records.append({"id": sid, "caption": f"{CAPTIONS[k]} on a recording {sid}", "href": f"http://example/{sid}"})
    (wavcaps / "json_files" / "SoundBible").mkdir(parents=True)
    (wavcaps / "json_files" / "SoundBible" / "sb_final.json").write_text(json.dumps({"data": records}))
    return sources, dataset


def quiet(*_):
    pass


@unittest.skipUnless(HAVE_AUDIO, "torch, torchaudio, soundfile and scipy are needed")
class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.sources, cls.dataset = make_inputs(root)
        cls.first = external.build(cls.sources, root / "pool_a", cls.dataset, log=quiet)
        cls.second = external.build(cls.sources, root / "pool_b", cls.dataset, log=quiet)
        cls.pairs = pd.read_csv(cls.first / "pairs.csv")
        cls.clips = pd.read_csv(cls.first / "clips.csv")
        cls.manifest = json.loads((cls.first / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_same_inputs_give_the_same_pool(self):
        for name in ("pairs.csv", "clips.csv", "excluded.csv"):
            self.assertEqual((self.first / name).read_bytes(), (self.second / name).read_bytes(), name)
        found, problems = external.verify(self.second, external.digests(self.first)[0])
        self.assertEqual(problems, [])
        self.assertEqual(found["audio_listing_sha256"], self.manifest["audio_listing_sha256"])

    def test_another_seed_changes_only_the_pairs(self):
        other = external.build(self.sources, Path(self.tmp.name) / "pool_seed1", self.dataset, seed=1, log=quiet)
        a, b = external.digests(self.first)[0], external.digests(other)[0]
        self.assertEqual(a["audio_listing_sha256"], b["audio_listing_sha256"])
        self.assertEqual(a["clip_sources_sha256"], b["clip_sources_sha256"])
        self.assertNotEqual(a["pairs_sha256"], b["pairs_sha256"])

    def test_exclusions(self):
        excluded = pd.read_csv(self.first / "excluded.csv")
        reasons = dict(zip(excluded.source_id, excluded.reason))
        self.assertEqual(reasons, {"development/d1.wav": "caption_in_xacle", "development/d3.wav": "audio_missing",
                                   "development/d4.wav": "too_short_or_silent",
                                   "development/d5.wav": "too_short_or_silent",
                                   "development/d2.wav": "audio_matches_xacle",
                                   "development/d6.wav": "duplicate_within_pool"})
        self.assertEqual(self.manifest["excluded"], {"audio_matches_xacle": 1, "audio_missing": 1, "caption_in_xacle": 1,
                                                     "duplicate_within_pool": 1, "too_short_or_silent": 2})
        self.assertEqual(self.manifest["reference_audio_clips"], 1)  # natural clips only

    def test_clip_ids_follow_the_source_order(self):
        self.assertEqual(self.clips.clip_id.tolist(),
                         [f"clotho-{i:05d}" for i in range(6)] + [f"soundbible-{i:05d}" for i in range(4)])
        self.assertEqual(self.clips.source_id.tolist(),
                         ["development/d0.wav", "development/d7.wav", "development/d8.wav", "development/d9.wav",
                          "evaluation/e10.wav", "evaluation/e11.wav", "501", "502", "503", "504"])

    def test_crops(self):
        import soundfile as sf
        for row in self.clips.itertuples():
            info = sf.info(str(self.first / "audio" / row.source / f"{row.clip_id}.wav"))
            self.assertEqual((info.samplerate, info.subtype), (16000, "PCM_16"))
            self.assertLessEqual(info.frames, 160000)
        self.assertEqual(sf.info(str(self.first / "audio/clotho/clotho-00000.wav")).frames, 160000)  # 13 s -> 10 s

    def test_pairs(self):
        self.assertEqual(list(self.pairs.columns), ["wav_file_name", "text", "pair_kind", "clip_id", "source",
                                                    "caption_from_clip", "caption_tfidf_cosine"])
        self.assertEqual(len(self.pairs), 3 * len(self.clips))
        self.assertEqual(self.pairs.pair_kind.tolist(), list(external.KINDS) * len(self.clips))
        captions = {r.clip_id: json.loads(r.captions) for r in self.clips.itertuples()}
        original = self.pairs[self.pairs.pair_kind == "original"].set_index("clip_id")
        for row in self.pairs.itertuples():
            self.assertEqual(row.wav_file_name, f"pairs/{row.clip_id}__{row.pair_kind}.wav")
            self.assertEqual((self.first / row.wav_file_name).resolve(),
                             (self.first / "audio" / row.source / f"{row.clip_id}.wav").resolve())
            self.assertIn(row.text, captions[row.caption_from_clip])
            self.assertEqual(row.text, original.loc[row.caption_from_clip, "text"])
            if row.pair_kind == "original":
                self.assertEqual(row.caption_from_clip, row.clip_id)
            else:
                self.assertNotEqual(external.normalize(row.text), external.normalize(original.loc[row.clip_id, "text"]))
            if row.pair_kind == "hard":
                self.assertLessEqual(row.caption_tfidf_cosine, external.HARD_MAX_COSINE)

    def test_verify_command(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from sa_moe.__main__ import main
        with redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["external-pool", "verify", "--out", str(self.first)]), 1)  # not version 1
        self.assertIn("differs from version 1: pairs_sha256", out.getvalue())

    def test_training_table(self):
        table = external.training_table(self.pairs)
        self.assertTrue(table.wav_file_name.str.startswith("ext/pairs/").all())
        self.assertTrue(table.wav_file_name.is_monotonic_increasing)

    def test_input_check(self):
        problems = external.check_inputs(self.dataset, seed=1)
        self.assertTrue(any(p.startswith("seed 1") for p in problems))
        self.assertEqual(sum(p.startswith("missing") for p in problems), 5)
        self.assertTrue(any(p.startswith("SHA-256 differs") and p.endswith("train.csv") for p in problems))
        self.assertIn("--extra-dataset (version 1 used the development dataset only)",
                      external.check_inputs(self.dataset, extra_datasets=[self.dataset]))


@unittest.skipUnless(importlib.util.find_spec("scipy"), "scipy is needed")
class PairRulesTest(unittest.TestCase):
    def clips(self, texts):
        return [{"clip_id": f"x-{i:05d}", "source": "x", "captions": [t]} for i, t in enumerate(texts)]

    def test_hard_skips_near_copies_and_same_text(self):
        texts = ["a b c d e f", "A b c d e f!", "a b c d e f g", "a b c x y z", "p q r s", "t u v w", "m n o k"]
        rows = pd.DataFrame(external.make_pairs(self.clips(texts), np.random.default_rng(0)))
        sim = (external.tfidf(texts) @ external.tfidf(texts).T).toarray()
        self.assertGreater(sim[0, 2], external.HARD_MAX_COSINE)  # the closest other caption is too close
        hard = rows[(rows.clip_id == "x-00000") & (rows.pair_kind == "hard")].iloc[0]
        self.assertEqual(hard.caption_from_clip, "x-00003")
        self.assertAlmostEqual(hard.caption_tfidf_cosine, round(sim[0, 3], 4))

    def test_random_differs_and_is_reproducible(self):
        texts = [f"word{i} common" for i in range(30)] + ["word0 common"]
        a = external.make_pairs(self.clips(texts), np.random.default_rng(3))
        b = external.make_pairs(self.clips(texts), np.random.default_rng(3))
        self.assertEqual(a, b)
        for row in a:
            if row["pair_kind"] == "random":
                self.assertNotEqual(row["caption_from_clip"], row["clip_id"])
                self.assertNotEqual(external.normalize(row["text"]),
                                    external.normalize(texts[int(row["clip_id"][2:])]))

    def test_normalize(self):
        self.assertEqual(external.normalize("  A Dog, barks!\n"), "a dog barks")


class ConfigTest(unittest.TestCase):
    def test_pins_and_digests(self):
        cfg = external.config()
        self.assertEqual((cfg["version"], cfg["seed"]), (1, 0))
        self.assertEqual(cfg["sources"]["clotho"]["zenodo_record"], "3490684")
        self.assertTrue(cfg["sources"]["wavcaps"]["revision"].startswith("0930ec1"))
        self.assertTrue(cfg["sources"]["audiocaps_captions"]["commit"].startswith("d004db3"))
        expected = cfg["expected"]
        self.assertEqual(expected["pairs"], 3 * expected["clips"])
        self.assertEqual(sum(expected["by_source"].values()), expected["clips"])
        for key, value in expected.items():
            if key.endswith("sha256") and value is not None:
                self.assertRegex(value, re.compile(r"^[0-9a-f]{64}$"))
        for value in cfg["xacle_inputs_sha256"].values():
            self.assertRegex(value, r"^[0-9a-f]{64}$")


if __name__ == "__main__":
    unittest.main()
