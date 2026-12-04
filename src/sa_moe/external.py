"""External audio-caption pool for the distilled experts of DistSA-MoE (Clotho v1, WavCaps SoundBible).

Both sources are on the XACLE 2027 list of allowed external data. No audio or text is generated: the
pool only crops and resamples existing recordings and re-pairs existing captions. The teacher SA-MoE
later gives every pair a pseudo-label.

    fetch   download the pinned source versions into <sources>/ (checksums from Zenodo / Hugging Face)
    build   exclude overlaps with XACLE -> 10 s centre crop at 16 kHz -> three pairs per clip -> pairs.csv
    verify  hash a pool and compare it with configs/external_pool.json

The same sources, XACLE development dataset and seed give the same clip IDs, pairs and crops as the
pool used for the paper (version 1); configs/external_pool.json holds digests to check this without
publishing captions or audio. Clips are visited in a fixed order and every random choice comes from
one numpy generator seeded with `seed`.

Exclusion, in this order, for each external clip:
1. caption_in_xacle: one of its captions equals an XACLE caption after `normalize`
   (AudioCaps clips only: youtube_id_of_xacle_caption);
2. audio_missing, unreadable, too_short_or_silent (< 1 s, non-finite or RMS < 1e-4);
3. audio_matches_xacle: its 10 s crop matches an XACLE natural clip (model_name audiocaps), or any clip of
   an extra dataset, by a shifted band-wise log-mel correlation >= 0.9;
4. duplicate_within_pool: the same check against the clips accepted before it.
"""
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from .common import CONFIGS, read_json, save_json, sha256

SAMPLE_RATE = 16000
CROP_SECONDS = 10.0
MIN_SECONDS = 1.0
MIN_RMS = 1e-4
MATCH_THRESHOLD = 0.9
MATCH_CANDIDATES = 20
HARD_MAX_COSINE = 0.8
RANDOM_CANDIDATES = 20
KINDS = ("original", "hard", "random")
CONFIG = CONFIGS / "external_pool.json"
USER_AGENT = "sa-moe-external-pool/1"


def config():
    return read_json(CONFIG)


def normalize(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(text).lower())).strip()


# ---------------------------------------------------------------- fetch

def _get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def _digest(path, algorithm):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url, destination, size=None, checksum=None):
    """Resumable download; checksum is ("md5" | "sha256", hex)."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and checksum and _digest(destination, checksum[0]) == checksum[1]:
        print("ok (cached)", destination.name, flush=True)
        return destination
    partial = destination.with_name(destination.name + ".partial")
    for attempt in range(5):
        start = partial.stat().st_size if partial.exists() else 0
        if size is not None and start > size:
            partial.unlink()
            start = 0
        headers = {"User-Agent": USER_AGENT, **({"Range": f"bytes={start}-"} if start else {})}
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as response:
                mode = "ab" if start and response.status == 206 else "wb"
                with partial.open(mode) as out:
                    shutil.copyfileobj(response, out, 1 << 22)
            break
        except OSError as exc:  # network hiccup: resume from the partial file
            print(f"  retry {attempt + 1} after {exc}", flush=True)
            time.sleep(10)
    else:
        raise RuntimeError("Download failed: " + url)
    if size is not None and partial.stat().st_size != size:
        raise ValueError(f"Size mismatch for {destination.name}: {partial.stat().st_size} != {size}")
    if checksum and _digest(partial, checksum[0]) != checksum[1]:
        raise ValueError(f"Checksum mismatch for {destination.name}")
    os.replace(partial, destination)
    print("ok", destination.name, flush=True)
    return destination


def _extract_7z(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    binary = next((shutil.which(b) for b in ("7z", "7za", "7zz") if shutil.which(b)), None)
    if binary:
        subprocess.run([binary, "x", "-y", f"-o{destination}", str(archive)], check=True, stdout=subprocess.DEVNULL)
        return
    try:
        import py7zr
    except ImportError as exc:
        raise RuntimeError("Extracting Clotho needs the 7z command or `pip install py7zr`") from exc
    with py7zr.SevenZipFile(archive) as z:
        z.extractall(path=destination)


def fetch(sources, which=("clotho", "soundbible", "audiocaps")):
    """Download the pinned versions in configs/external_pool.json into <sources>/ and record them in fetch.json."""
    sources, pins = Path(sources).resolve(), config()["sources"]
    record = {}
    if "clotho" in which:
        pin = pins["clotho"]
        meta = _get_json(f"https://zenodo.org/api/records/{pin['zenodo_record']}")
        files = {f["key"]: f for f in meta["files"]}
        folder, entries = sources / "clotho", {}
        for name in pin["files"]:
            spec = files[name]
            algorithm, value = spec["checksum"].split(":")
            _download(spec["links"]["self"], folder / name, spec["size"], (algorithm, value))
            entries[name] = {"size": spec["size"], algorithm: value}
        for split in ("development", "evaluation"):
            marker = folder / "audio" / split / ".extracted"
            if not marker.exists():
                print("extract", split, flush=True)
                _extract_7z(folder / f"clotho_audio_{split}.7z", folder / "audio")
                if not marker.parent.is_dir():
                    raise FileNotFoundError(f"Unexpected Clotho archive layout: {marker.parent} missing")
                marker.write_text("ok\n")
        record["clotho"] = {"zenodo_record": pin["zenodo_record"], "files": entries}
    if "soundbible" in which:
        pin = pins["wavcaps"]
        tree = _get_json(f"https://huggingface.co/api/datasets/{pin['repo']}/tree/{pin['revision']}?recursive=true")
        info = {t["path"]: t for t in tree if t["type"] == "file"}
        folder, entries = sources / "wavcaps", {}
        for name in pin["files"]:
            spec = info[name]
            oid = (spec.get("lfs") or {}).get("oid")
            url = f"https://huggingface.co/datasets/{pin['repo']}/resolve/{pin['revision']}/{name}"
            path = _download(url, folder / name, spec["size"], ("sha256", oid) if oid else None)
            entries[name] = {"size": spec["size"], "sha256": sha256(path)}
        target = folder / "SoundBible_flac"
        if not (target / ".extracted").exists():
            target.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(folder / "Zip_files/SoundBible/SoundBible.zip") as archive:
                for member in archive.infolist():
                    if not member.is_dir() and member.filename.endswith(".flac"):
                        with archive.open(member) as src, (target / Path(member.filename).name).open("wb") as out:
                            shutil.copyfileobj(src, out)
            (target / ".extracted").write_text("ok\n")
        record["soundbible"] = {"repo": pin["repo"], "revision": pin["revision"], "files": entries}
    if "audiocaps" in which:
        pin = pins["audiocaps_captions"]
        folder, entries = sources / "audiocaps", {}
        for name in pin["files"]:
            url = f"https://raw.githubusercontent.com/{pin['repo']}/{pin['commit']}/{name}"
            entries[name] = {"sha256": sha256(_download(url, folder / Path(name).name))}
        record["audiocaps_captions"] = {"commit": pin["commit"], "files": entries}
    path = sources / "fetch.json"
    fetched = read_json(path) if path.exists() else {"sources": {}}
    fetched["sources"].update(record)
    fetched["fetched"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    save_json(path, fetched)
    return path


# ---------------------------------------------------------------- audio

def load_audio(path):
    """Whole recording, mono float32 at 16 kHz (XACLE reference clips)."""
    import soundfile as sf
    import torch
    import torchaudio
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    wav = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        wav = torchaudio.functional.resample(torch.from_numpy(wav), rate, SAMPLE_RATE).numpy()
    return np.asarray(wav, dtype=np.float32)


def load_centre(path, margin=0.5):
    """(centre CROP_SECONDS at 16 kHz, source duration in s); reads only the centre +- margin s from disk.

    Long recordings (some SoundBible files last ~40 min) are not decoded whole; the margin keeps the
    resampler's edge effects out of the crop.
    """
    import soundfile as sf
    import torch
    import torchaudio
    info = sf.info(str(path))
    duration = info.frames / info.samplerate
    window = int((CROP_SECONDS + 2 * margin) * info.samplerate)
    start = max((info.frames - window) // 2, 0)
    audio, rate = sf.read(str(path), start=start, frames=min(window, info.frames), dtype="float32", always_2d=True)
    wav = audio.mean(axis=1)
    if rate != SAMPLE_RATE:
        wav = torchaudio.functional.resample(torch.from_numpy(wav), rate, SAMPLE_RATE).numpy()
    return centre_crop(np.asarray(wav, dtype=np.float32)), duration


def centre_crop(wav):
    size = int(CROP_SECONDS * SAMPLE_RATE)
    if len(wav) <= size:
        return wav
    start = (len(wav) - size) // 2
    return wav[start:start + size]


class Fingerprint:
    """20 frames/s log-mel (32 bands): (frames, band statistics of the active frames).

    Candidates are ranked by the band statistics; a match is confirmed by the band-wise temporal
    correlation at the best shift, which ignores gain and EQ. Similar periodic sounds can match too and
    are then dropped: the rule errs towards removing data.
    """

    def __init__(self):
        import torchaudio
        self.mel = torchaudio.transforms.MelSpectrogram(SAMPLE_RATE, n_fft=2048, hop_length=800, n_mels=32)

    def __call__(self, wav):
        import torch
        spec = torch.log(self.mel(torch.from_numpy(wav[:int(CROP_SECONDS * SAMPLE_RATE)])) + 1e-5).numpy().T
        spec = spec[2:-2] if len(spec) > 10 else spec  # drop reflect-padded edge frames
        energy = spec.mean(1)
        active = spec[energy > np.quantile(energy, .2)]
        if len(active) <= 5:
            active = spec
        stats = np.concatenate([np.median(active, 0), np.quantile(active, .75, 0) - np.quantile(active, .25, 0)])
        stats = (stats - stats.mean()) / (stats.std() + 1e-8)
        return spec.astype(np.float32), (stats / np.sqrt(len(stats))).astype(np.float32)


def shifted_correlation(a, b, max_shift=60, min_overlap=60):
    """Max over shifts (+-3 s) of the mean per-band Pearson correlation over an overlap of at least 3 s."""
    best = -1.0
    for shift in range(-max_shift, max_shift + 1):
        x = a[max(shift, 0):]
        y = b[max(-shift, 0):]
        n = min(len(x), len(y))
        if n < min_overlap:
            continue
        x, y = x[:n] - x[:n].mean(0), y[:n] - y[:n].mean(0)
        denominator = np.sqrt((x * x).sum(0) * (y * y).sum(0))
        valid = denominator > 1e-6
        if valid.sum() < 8:
            continue
        best = max(best, float(((x * y).sum(0)[valid] / denominator[valid]).mean()))
    return best


def best_match(query, reference, ref_stats=None):
    """(best correlation, reference index) over the MATCH_CANDIDATES references with the closest band statistics."""
    if not reference:
        return -1.0, -1
    if ref_stats is None:
        ref_stats = np.stack([r[1] for r in reference])
    spec, stats = query
    order = np.argsort(-(ref_stats @ stats))[:MATCH_CANDIDATES]
    return max((shifted_correlation(spec, reference[i][0]), int(i)) for i in order)


# ---------------------------------------------------------------- inputs

def xacle_tables(dataset):
    """{table name: frame} for every meta_data/*.csv with wav_file_name and a caption column."""
    import pandas as pd
    dataset = Path(dataset).resolve()
    tables = {}
    for path in sorted((dataset / "meta_data").glob("*.csv")):
        frame = pd.read_csv(path).rename(columns={"Caption": "text"})  # listener tables use 'Caption'
        if {"wav_file_name", "text"} <= set(frame):
            tables[path.stem] = frame
    if not tables:
        raise FileNotFoundError(f"No metadata CSVs under {dataset}/meta_data")
    return dataset, tables


def find_wav(dataset, split, name):
    for candidate in (dataset / "wav" / split / name, dataset / "wav" / split.replace("_average", "") / name):
        if candidate.is_file():
            return candidate
    hits = list((dataset / "wav").rglob(name))
    return hits[0] if len(hits) == 1 else None


def reference_clips(dataset, natural_only):
    """XACLE clips compared by audio: the natural rows (model_name audiocaps), or every row of an extra dataset."""
    dataset, tables = xacle_tables(dataset)
    seen, out = set(), []
    for split, frame in tables.items():
        if natural_only:
            if "model_name" not in frame:
                continue
            frame = frame[frame.model_name == "audiocaps"]
        for name in frame.wav_file_name.unique():
            path = find_wav(dataset, split, name)
            if path is None or path.resolve() in seen:
                continue
            seen.add(path.resolve())
            out.append(path)
    return out


def clotho_clips(sources):
    """Clotho development then evaluation, in the row order of the caption tables."""
    import pandas as pd
    folder, clips = Path(sources) / "clotho", []
    for split in ("development", "evaluation"):
        captions = pd.read_csv(folder / f"clotho_captions_{split}.csv", encoding_errors="replace")
        for row in captions.itertuples(index=False):
            clips.append({"source": "clotho", "source_id": f"{split}/{row.file_name}",
                          "audio": folder / "audio" / split / row.file_name,
                          "captions": [getattr(row, f"caption_{i}") for i in range(1, 6)]})
    return clips


def soundbible_clips(sources):
    """WavCaps SoundBible in the order of sb_final.json."""
    folder = Path(sources) / "wavcaps"
    data = read_json(folder / "json_files/SoundBible/sb_final.json")["data"]
    return [{"source": "soundbible", "source_id": str(r["id"]), "audio": folder / "SoundBible_flac" / f"{r['id']}.flac",
             "captions": [r["caption"]]} for r in data]


def audiocaps_index(sources):
    import pandas as pd
    folder = Path(sources) / "audiocaps"
    names = config()["sources"]["audiocaps_captions"]["files"]
    frames = [pd.read_csv(folder / Path(n).name) for n in names if (folder / Path(n).name).exists()]
    return pd.concat(frames, ignore_index=True) if frames else None


def audiocaps_clips(index, audio_dir):
    """Optional user-supplied AudioCaps audio (not used for version 1)."""
    audio_dir = Path(audio_dir).resolve()
    files = {p.stem: p for p in audio_dir.rglob("*") if p.suffix.lower() in (".wav", ".flac")}
    clips = []
    for ytid, group in index.groupby("youtube_id"):
        start = int(group.start_time.iloc[0])
        path = next((files[k] for k in (ytid, "Y" + ytid, f"{ytid}_{start}", f"Y{ytid}_{start}") if k in files), None)
        if path is not None:
            clips.append({"source": "audiocaps", "source_id": ytid, "audio": path, "captions": group.caption.tolist()})
    return clips


# ---------------------------------------------------------------- pairs

def tfidf(texts):
    """Binary term presence x smoothed idf, rows L2-normalised (scipy sparse)."""
    from scipy import sparse
    vocabulary, rows, cols = {}, [], []
    for i, words in enumerate(normalize(t).split() for t in texts):
        for w in set(words):
            rows.append(i)
            cols.append(vocabulary.setdefault(w, len(vocabulary)))
    counts = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(texts), len(vocabulary)))
    idf = np.log((1 + len(texts)) / (1 + np.asarray((counts > 0).sum(0)).ravel())) + 1
    matrix = counts.multiply(idf).tocsr()
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(1)).ravel()) + 1e-12
    return sparse.diags(1 / norms) @ matrix


def make_pairs(clips, rng):
    """Rows of pairs.csv for the accepted clips ({clip_id, source, captions}), in clip order, then KINDS.

    The generator first draws every clip's original caption, then one permutation per clip for its
    random caption. `hard` is the most similar other caption with cosine <= HARD_MAX_COSINE and a
    different normalised text; `random` is the first of RANDOM_CANDIDATES permuted clips that is not
    the clip itself and has a different normalised text.
    """
    originals = [c["captions"][int(rng.integers(len(c["captions"])))] for c in clips]
    similarity = (tfidf(originals) @ tfidf(originals).T).toarray()
    np.fill_diagonal(similarity, -1)
    normalized = [normalize(t) for t in originals]
    rows = []
    for i, clip in enumerate(clips):
        order = np.argsort(-similarity[i])
        hard = next((int(j) for j in order if similarity[i, j] <= HARD_MAX_COSINE and normalized[j] != normalized[i]),
                    int(order[0]))
        others = [j for j in rng.permutation(len(clips))[:RANDOM_CANDIDATES] if j != i and normalized[j] != normalized[i]]
        choices = {"original": (i, 1.0), "hard": (hard, float(similarity[i, hard])),
                   "random": (int(others[0]), float(similarity[i, others[0]]))}
        for kind in KINDS:
            j, cosine = choices[kind]
            rows.append({"wav_file_name": f"pairs/{clip['clip_id']}__{kind}.wav", "text": originals[j],
                         "pair_kind": kind, "clip_id": clip["clip_id"], "source": clip["source"],
                         "caption_from_clip": clips[j]["clip_id"], "caption_tfidf_cosine": round(cosine, 4)})
    return rows


# ---------------------------------------------------------------- digests

def _text_digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def listing_digest(audio):
    """SHA-256 of the lines "<path>  <sha256>" (sorted by path) of {audio path relative to the pool: sha256}."""
    return _text_digest("".join(f"{k}  {v}\n" for k, v in sorted(audio.items())))


def training_table(pairs):
    """The pair table as the students read it: sorted by file name, under ext/."""
    table = pairs.sort_values("wav_file_name").reset_index(drop=True)
    return table.assign(wav_file_name="ext/" + table.wav_file_name)


def digests(pool):
    """(digests that can be published without captions or audio, {audio path: sha256}) of a pool directory."""
    import pandas as pd
    pool = Path(pool).resolve()
    pairs = pd.read_csv(pool / "pairs.csv")
    audio = {str(p.relative_to(pool)): sha256(p) for p in sorted((pool / "audio").rglob("*.wav"))}
    out = {"clips": int(pairs.clip_id.nunique()), "pairs": len(pairs),
           "by_source": {k: int(v) for k, v in sorted(pairs.drop_duplicates("clip_id").source.value_counts().items())},
           "pairs_sha256": sha256(pool / "pairs.csv"),
           "pairs_without_text_sha256": _text_digest(pairs.drop(columns="text").to_csv(index=False)),
           "audio_listing_sha256": listing_digest(audio),
           "training_table_sha256": _text_digest(training_table(pairs).to_csv(index=False))}
    if (pool / "clips.csv").exists():
        clips = pd.read_csv(pool / "clips.csv", dtype={"source_id": str})
        out["clip_sources_sha256"] = _text_digest(
            "".join(f"{r.clip_id}\t{r.source}\t{r.source_id}\n" for r in clips.sort_values("clip_id").itertuples()))
    return out, audio


def verify(pool, expected=None):
    """(digests of the pool, list of differences from `expected`, default configs/external_pool.json)."""
    expected = config()["expected"] if expected is None else expected
    found, _ = digests(pool)
    manifest = Path(pool) / "manifest.json"
    if manifest.exists():
        found |= {k: v for k, v in read_json(manifest).items() if k in ("excluded", "reference_audio_clips")}
    problems = [f"{k}: {found[k]} != {v}" for k, v in expected.items() if v is not None and k in found and found[k] != v]
    return found, problems


def check_inputs(dataset, extra_datasets=(), audiocaps_audio=None, seed=0):
    """Differences between this build's inputs and those of version 1 (empty: the same inputs)."""
    pinned, problems = config(), []
    if seed != pinned["seed"]:
        problems.append(f"seed {seed} (version 1: {pinned['seed']})")
    if extra_datasets:
        problems.append("--extra-dataset (version 1 used the development dataset only)")
    if audiocaps_audio:
        problems.append("--audiocaps-audio (version 1 used no AudioCaps audio)")
    meta = Path(dataset).resolve() / "meta_data"
    found = {p.name: sha256(p) for p in sorted(meta.glob("*.csv"))}
    for name, digest in pinned["xacle_inputs_sha256"].items():
        if name not in found:
            problems.append(f"missing {meta / name}")
        elif found[name] != digest:
            problems.append(f"SHA-256 differs: {meta / name}")
    problems += [f"not in version 1: {meta / n}" for n in found if n not in pinned["xacle_inputs_sha256"]]
    return problems


# ---------------------------------------------------------------- build

def build(sources, out, dataset, extra_datasets=(), audiocaps_audio=None, seed=0, log=print):
    """Build the pool from <sources>/ (the layout `fetch` writes) into out/; returns out.

    Writes audio/<source>/<clip_id>.wav (16-bit PCM), pairs/<clip_id>__<kind>.wav (relative links to the
    audio), pairs.csv, clips.csv, excluded.csv and manifest.json; built in <out>.partial and renamed at the end.
    """
    import pandas as pd
    import soundfile as sf
    import torch
    torch.set_num_threads(int(os.environ.get("EXTERNAL_POOL_THREADS", "4")))
    sources, final = Path(sources).resolve(), Path(out).resolve()
    if final.exists() and any(final.iterdir()):
        raise FileExistsError(f"Keep the existing pool; choose a new directory: {final}")
    pool = final.with_name(final.name + ".partial")
    if pool.exists():
        shutil.rmtree(pool)
    pool.mkdir(parents=True)
    rng = np.random.default_rng(seed)

    banned, inputs = set(), {}
    for root in (dataset, *extra_datasets):
        root, tables = xacle_tables(root)
        for frame in tables.values():
            banned |= {normalize(t) for t in frame.text}
        for path in sorted((root / "meta_data").glob("*.csv")):
            inputs[f"{root.name}/{path.name}"] = sha256(path)
    references = reference_clips(dataset, natural_only=True)
    for root in extra_datasets:
        references += reference_clips(root, natural_only=False)
    log(f"XACLE captions {len(banned)}; reference audio clips {len(references)}")

    clips = []
    if (sources / "clotho").is_dir():
        clips += clotho_clips(sources)
    if (sources / "wavcaps").is_dir():
        clips += soundbible_clips(sources)
    index = audiocaps_index(sources)
    banned_ytids = set()
    if index is not None:
        banned_ytids = set(index[index.caption.map(normalize).isin(banned)].youtube_id)
        if audiocaps_audio:
            clips += audiocaps_clips(index, audiocaps_audio)
    elif audiocaps_audio:
        raise ValueError("Fetch the AudioCaps caption tables before adding AudioCaps audio")

    def brief(clip):
        return {"source": clip["source"], "source_id": clip["source_id"]}

    excluded, kept = [], []
    for clip in clips:
        hit = next((c for c in clip["captions"] if normalize(c) in banned), None)
        if hit is not None:
            excluded.append({**brief(clip), "reason": "caption_in_xacle", "detail": hit})
        elif clip["source"] == "audiocaps" and clip["source_id"] in banned_ytids:
            excluded.append({**brief(clip), "reason": "youtube_id_of_xacle_caption", "detail": clip["source_id"]})
        elif not Path(clip["audio"]).is_file():
            excluded.append({**brief(clip), "reason": "audio_missing", "detail": str(clip["audio"])})
        else:
            kept.append(clip)
    log(f"caption checks: kept {len(kept)} of {len(clips)}")

    printer = Fingerprint()
    reference_prints = [printer(load_audio(path)) for path in references]
    reference_stats = np.stack([r[1] for r in reference_prints]) if reference_prints else None
    accepted, accepted_prints, counters = [], [], {}
    for i, clip in enumerate(kept):
        if i % 500 == 0:
            log(f"  external clips {i}/{len(kept)}")
        try:
            wav, duration = load_centre(clip["audio"])
        except Exception as exc:  # unreadable source file
            excluded.append({**brief(clip), "reason": "unreadable", "detail": str(exc)[:200]})
            continue
        if duration < MIN_SECONDS or not np.isfinite(wav).all() or float(np.sqrt(np.mean(wav ** 2))) < MIN_RMS:
            excluded.append({**brief(clip), "reason": "too_short_or_silent", "detail": f"{duration:.2f}s"})
            continue
        fingerprint = printer(wav)
        score, ref = best_match(fingerprint, reference_prints, reference_stats)
        if score >= MATCH_THRESHOLD:
            excluded.append({**brief(clip), "reason": "audio_matches_xacle", "detail": f"{references[ref]} r={score:.3f}"})
            continue
        score, ref = best_match(fingerprint, accepted_prints)
        if score >= MATCH_THRESHOLD:
            excluded.append({**brief(clip), "reason": "duplicate_within_pool",
                             "detail": f"{accepted[ref]['clip_id']} r={score:.3f}"})
            continue
        number = counters.get(clip["source"], 0)
        counters[clip["source"]] = number + 1
        clip_id = f"{clip['source']}-{number:05d}"
        target = pool / "audio" / clip["source"] / f"{clip_id}.wav"
        target.parent.mkdir(parents=True, exist_ok=True)
        sf.write(target, np.clip(wav, -1, 1), SAMPLE_RATE, subtype="PCM_16")
        accepted.append({**clip, "clip_id": clip_id})
        accepted_prints.append(fingerprint)
    if len(accepted) < 10:
        raise ValueError("Too few clips survived the overlap checks; see excluded.csv")

    pairs = pd.DataFrame(make_pairs(accepted, rng))
    (pool / "pairs").mkdir()
    for row in pairs.itertuples(index=False):
        (pool / row.wav_file_name).symlink_to(Path("..") / "audio" / row.source / f"{row.clip_id}.wav")
    pairs.to_csv(pool / "pairs.csv", index=False)
    pd.DataFrame([{"clip_id": c["clip_id"], "source": c["source"], "source_id": c["source_id"],
                   "captions": json.dumps(c["captions"], ensure_ascii=False)} for c in accepted]
                 ).to_csv(pool / "clips.csv", index=False)
    pd.DataFrame(excluded, columns=["source", "source_id", "reason", "detail"]).to_csv(pool / "excluded.csv", index=False)
    found, audio = digests(pool)
    fetched = sources / "fetch.json"
    reasons = {}
    for item in excluded:
        reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    save_json(pool / "manifest.json", {
        "version": config()["version"], "seed": seed,
        "sources": read_json(fetched)["sources"] if fetched.exists() else None,
        "extra_datasets": [str(Path(p).resolve()) for p in extra_datasets], "audiocaps_audio": bool(audiocaps_audio),
        "xacle_inputs_sha256": inputs, "reference_audio_clips": len(references),
        "excluded": dict(sorted(reasons.items())), **found, "audio_sha256": audio})
    os.replace(pool, final)  # the pair links are relative, so they survive the rename
    return final
