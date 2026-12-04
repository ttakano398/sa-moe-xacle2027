# External pool (pseudo-labeled pairs for the distilled experts)

The distilled ALM experts of DistSA-MoE (and so DistQwen3 and SA-MoE (w/ DistQwen3)) are trained with
audio–caption pairs from two sources on the XACLE 2027 list of allowed external data. No audio or text
is generated; the teacher SA-MoE assigns a pseudo-label to every pair. The pool is needed only for
training from scratch, not for `prepare` or `infer`.

| Source | Version | Clips used |
| --- | --- | --- |
| [Clotho](https://zenodo.org/records/3490684) development + evaluation | Zenodo record 3490684 (v1) | 3,932 clips, one of the five captions per clip |
| [WavCaps](https://huggingface.co/datasets/cvssp/WavCaps), SoundBible subset | revision `0930ec11` | 1,128 clips, the clip's caption |
| [AudioCaps](https://github.com/cdjkim/audiocaps) caption tables | commit `d004db3` | none (used only to exclude AudioCaps audio, which version 1 does not use) |

Each of the 5,060 clips is cut to its central 10 s at 16 kHz and appears in three pairs (15,180 pairs).
This repository does not ship the list of clips or pairs. `scripts/build_external_pool.py` rebuilds the
pool from the pinned sources and your copy of the XACLE development dataset, and checks the result
against digests of the pool used for the paper (version 1, `configs/external_pool.json`).

## How the pool is built

The steps are deterministic: clips are visited in a fixed order and every random choice comes from one
generator seeded with 0 (`numpy.random.default_rng(0)`).

1. **Clip order.** Clotho development, then Clotho evaluation, each in the row order of its caption
   table, then SoundBible in the order of `sb_final.json`.
2. **Caption overlap.** A clip is dropped if any of its captions equals a caption of any table in the
   XACLE development dataset (`meta_data/*.csv`) after lower-casing, keeping only `a–z`, `0–9` and spaces,
   and collapsing white space.
3. **Unusable audio.** Missing or unreadable files, recordings shorter than 1 s and silent crops
   (RMS below 1e-4) are dropped.
4. **Crop.** The central 10 s are cut and resampled to 16 kHz (mono; shorter clips are kept whole) with
   `torchaudio.functional.resample`, and written as 16-bit PCM.
5. **Audio overlap with XACLE.** The crop is compared with every natural clip of the development dataset
   (rows with `model_name` = `audiocaps`, 4,500 clips). The 20 clips with the closest log-mel band
   statistics are compared by the band-wise correlation of their log-mel spectrograms (32 bands, 20 frames/s)
   at the best shift within ±3 s; a correlation of 0.9 or more drops the clip.
6. **Duplicates within the pool.** The same comparison against the clips accepted so far; a match
   drops the later clip.
7. **Clip IDs.** Accepted clips are numbered per source in order: `clotho-00000`, …, `soundbible-00000`, ….
8. **Captions.** The generator draws one caption per accepted clip, in clip order (Clotho has five,
   SoundBible one). Each clip then gets three pairs, in this order:
   - `original`: its own drawn caption;
   - `hard`: the drawn caption of another clip with the highest TF-IDF cosine similarity among those with
     a similarity of at most 0.8 and a different normalised text (TF-IDF over word presence with smoothed
     idf, `log((1 + n) / (1 + df)) + 1`);
   - `random`: from a permutation of all clips drawn per clip, the first of its first 20 entries that is
     not the clip itself and has a different normalised text.

The pool used for the paper excluded 24 clips by caption, 56 by audio overlap with XACLE and 30 as
duplicates within the pool.

## Building the pool

```bash
python scripts/build_external_pool.py fetch    # download the pinned versions into data/external/
python scripts/build_external_pool.py build    # build data/external_pool/, where `train` looks for it
python scripts/build_external_pool.py verify   # compare an existing pool with configs/external_pool.json again
```

`fetch` checks the Clotho files against the MD5 values of the Zenodo record and the WavCaps files against
the SHA-256 values of the Hugging Face revision, and needs `7z` or `py7zr` to extract Clotho. If you
downloaded the sources yourself, use this layout under `data/external/`:

```text
data/external/
├── clotho/clotho_captions_{development,evaluation}.csv
├── clotho/audio/{development,evaluation}/*.wav
├── wavcaps/json_files/SoundBible/sb_final.json
├── wavcaps/SoundBible_flac/<id>.flac
└── audiocaps/{train,val,test}.csv           # optional
```

`build` expects the XACLE development dataset at `data/XACLE_Challenge_2027_development_dataset/`
(`--dataset` to change). It first compares the SHA-256 of its `meta_data/*.csv` with those used for
version 1, then builds the pool and compares it with the digests below. Other inputs (`--seed`,
`--extra-dataset`, `--audiocaps-audio`) build a different pool, which is not compared.

The output folder holds `audio/<source>/<clip_id>.wav`, `pairs/<clip_id>__<kind>.wav` (relative links to
the audio), `pairs.csv`, `clips.csv` (source file and captions of each clip), `excluded.csv` (dropped
clips and the reason) and `manifest.json`.

## Digests of version 1

`configs/external_pool.json` holds digests that identify the pool without its captions or audio. They
were computed from the pool used to train the distilled experts.

| Key | SHA-256 of |
| --- | --- |
| `pairs_sha256` | `pairs.csv` as written by the builder |
| `pairs_without_text_sha256` | `pairs.csv` without the `text` column (clip IDs, pair kinds, caption sources, cosines) |
| `audio_listing_sha256` | the lines `audio/<source>/<clip_id>.wav  <SHA-256 of the file>`, sorted |
| `training_table_sha256` | the table the students read: `pairs.csv` sorted by file name, with `ext/` before each name |
| `clip_sources_sha256` | the lines `<clip_id>\t<source>\t<source file>`, sorted (not filled yet) |

`pairs_without_text_sha256` can match while `pairs_sha256` does not if the caption text differs (for
example, a different decoding of the Clotho tables). `audio_listing_sha256` depends on the audio decoder
and the resampler; use the versions in `requirements/main.txt` (`soundfile` 0.13.1, `torchaudio` 2.7.1).
