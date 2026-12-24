# Work log

## 2026-12-24 — Environment and batch generation pipeline

### 1. uv environment

- Set up the repo as a uv package project: `uv init --package --name f5_drift --python 3.12`.
- `pyproject.toml`:
  - project name `f5_drift`, `requires-python = ">=3.12,<3.13"`
  - `[tool.uv] python-preference = "only-managed"`, so uv uses its own CPython 3.12.16 and not the miniconda Python on this machine
  - runtime deps: `f5-tts>=1.2.0`, `torch>=2.4`, `torchaudio>=2.4`, `soundfile`, `tqdm`
  - dev group: `pytest`, `ruff`
  - console script: `f5-drift = "f5_drift.cli:main"`
- `uv.lock` resolves 167 packages: torch 2.16.0+cu132, torchaudio 2.11.1+cu132, f5-tts 1.2.0. CUDA works on the RTX 3090 (24 GB).
- Added `.gitignore`. Generated audio goes under `outputs/`, which is ignored.

### 2. Reading upstream F5-TTS (f5-tts 1.2.0)

- `f5_tts.api.F5TTS.infer` handles one prompt per call. Long text is chunked by `chunk_text`, and each chunk is sampled with batch size 1.
- `CFM.sample(cond, text, duration, lens=...)` does accept a batch: per-item reference lengths (`lens`) and per-item `duration`. The official `eval_infer_batch.py` still uses `infer_batch_size = 1` and calls it "recommended".
- Duration heuristic: `ref_frames + ref_frames / ref_text_bytes * gen_text_bytes / speed`. Chunks shorter than 10 bytes get `speed * 0.3`.
- `seed` in `CFM.sample` reseeds before each item's noise, so the noise depends only on the seed and the duration.

### 3. Pipeline (`src/f5_drift/`)

| file | role |
|---|---|
| `batch/manifest.py` | `BatchItem`; loads JSONL/CSV/TSV manifests; checks ids (plain names, no duplicates) and speed; resolves relative `ref_audio` against the manifest's folder |
| `batch/planning.py` | model-free, unit-tested: `Segment`, `estimate_total_frames` (upstream heuristic), `pack_batches`, `cross_fade_concat` |
| `batch/generator.py` | `GenerationConfig`, `BatchGenerator`: reference prep and caching, planning, sampling, vocoding, stitching, background atomic writes, `results.jsonl` |
| `cli.py` | `f5-drift batch MANIFEST -o OUT_DIR [flags]` |

How a run works:

1. **References.** Each unique (audio, text) pair is prepared once with upstream `preprocess_ref_audio_text`: clipped to 12 s or less, transcribed with Whisper if `ref_text` is empty. It is then normalized to `target_rms`, resampled to 24 kHz, and converted to a mel spectrogram on the GPU.
2. **Planning.** `gen_text` is chunked with upstream `chunk_text`, using the same max-chars budget (ref + chunk ≤ 30 s). Each chunk becomes a `Segment`.
3. **Packing.** Batches have no padding (see the findings below).
4. **Sampling.** One `CFM.sample` call per batch. Each segment is cut out of the output and vocoded with Vocos, and loudness is restored.
5. **Stitching.** An item's chunks are joined with a cross-fade. Writing happens on a 2-thread pool via tmp file + rename, so files are written atomically.
6. **Robustness.** Existing outputs are skipped (resume). On OOM, a batch is split in half and retried. A failing batch marks only its own items as errors. The exit code is 1 if any item failed.

### 4. Findings: batching

**Padding breaks quality.** Every released config sets `attn_mask_enabled: False`, so in a padded batch real frames attend to the padded frames of shorter items. On 13 example prompts over 3 seeds, Whisper similarity was:
- padded batch: about 0.89
- batch size 1: about 0.98

**Masking fixes quality but costs speed.** Setting `attn_mask_enabled = True` on the attention processors brought quality back to 0.988. But masked SDPA is about 20% slower than the unmasked fast path, and batched runs were slower than batch size 1.

**Microbenchmark** (one DiT forward with CFG, fp16, 3090), per-item step time:

| seq frames | batch 1 | batch 16, no padding | batch 16, masked |
|---|---|---|---|
| 500 | 19.2 ms | 14.4 ms | 17.1 ms |
| 1000 | 33.3 ms | 29.0 ms | 35.1 ms |

One prompt already nearly saturates the 3090. The best possible gain is 13–25%, and only without a mask.

**Final design: padding-free batches.** Only differences in *total* duration cause padding. Different reference lengths are handled by `cond_mask`/`lens`. `pack_batches` therefore sorts segments longest first. A segment joins a batch only if stretching its generated part to the batch's longest total is at most `max_stretch`. The whole batch is then sampled with one shared duration, so no mask is needed.

**Benchmark.** 80 prompts: 36 English sentences × 2 voices + 8 Chinese sentences; 32 NFE, seed 0, 3090.

| config | wall time | audio | Whisper sim | n<0.9 |
|---|---|---|---|---|
| batch size 1 | 76.8 s | 353 s | 0.993 | 4 |
| stretch 5% | 72.1 s | 357 s | 0.993 | 4 |
| stretch 10% (**default**) | 69.7 s | 368 s | 0.994 | 4 |
| stretch 20% | 70.1 s | 381 s | 0.994 | 4 |

Wall time is the fair comparison, because stretching adds audio seconds and inflates RTF. The 4 failures appear in every config, so they are F5-TTS's own failures, not caused by batching. For example, a sentence with spelled-out numbers ("twenty-four thousand") fails consistently.

### 5. Verification

- `uv run pytest`: 10 CPU-only tests pass (manifest parsing and validation, packing, stretch limits, cross-fade).
- `uv run ruff check src tests`: clean.
- End-to-end on `examples/manifest.jsonl` (14 items: en, zh, ASR reference, speed 0.8, a 1349-char story) → 19 segments → 10 batches. 206 s of audio in 29 s, 0 failures. A rerun skipped all 14 items.
- Intelligibility was checked by transcribing outputs with Whisper large-v3-turbo and taking a character-level `SequenceMatcher` ratio against `gen_text`.

### Known limitations

- All items in a run share one seed. Outputs can be reproduced with the same manifest and flags, but regrouping the batches can change durations slightly.
- Durations come from the upstream byte-count heuristic and can be off for numbers, abbreviations and mixed scripts.
- Vocos decoding runs per segment, which is cheap compared with sampling.
- `flash_attn` (varlen attention, which would allow padded batches cheaply) is not installed. No wheel was checked for torch 2.16/cu132.

## 2026-12-24 — Modular engine and the VCTK × LJ Speech dataset

### Goal

Generate speech from a set of reference clips with transcripts and a text file, and write a
`data.json` with the generated audio path, its transcript, the reference audio path and the
reference transcript. The first dataset uses VCTK speakers as references and LJ Speech
sentences as text.
Constraint: later, synthesis will run inside a training loop. So the code must be modular, and
the API must leave room for memory optimization later.

### Refactor: `batch/` was split into `engine/` and `synth/`

- `f5_drift.engine.F5Engine` is the old `BatchGenerator` without file I/O. `generate(requests)`
  reads any iterable, endless ones included, `window` requests at a time, and yields
  `SynthResult`s as they finish. It accepts modules that are already loaded
  (`F5Engine(model, vocoder, cfg)`) or loads a released checkpoint (`from_pretrained`).
- Problems found and fixed for use inside training:
  - The old code yielded from inside `inference_mode`. A generator that yields inside a
    grad-mode context leaves that mode on in the caller. Now `no_grad` and `eval()` cover
    only each forward pass, and results are yielded outside them.
  - `inference_mode` tensors can't be saved for backward, so the engine now uses `no_grad`.
  - `CFM.sample(seed=…)` calls `torch.manual_seed`, which resets the training RNG. It now runs
    inside `torch.random.fork_rng`.
  - `model.train()` is restored after sampling, for when the engine shares a model that is
    being trained.
- `RefCache` is an LRU with a configurable device. Each window keeps strong references to its
  prompts, so an eviction during a window is safe. `ref_cache_size=1` is covered by a test.
- In-memory references `(waveform, sr)` are supported. They are made mono and cut to 12 s
  without upstream's silence-aware clipping, so trim them beforehand.
- `f5_drift.synth` has no torch import: manifests, sources, pairing, `WavDirSink` (atomic
  writes, at most 64 pending writes held in memory) and `run_to_dir`.
  `f5-drift batch` is now `run_to_dir(engine, load_manifest(...), out, audio_dir=".")`.
- **Regression check:** `f5-drift batch examples/manifest.jsonl` before and after the refactor.
  All 14 wavs are bit-identical (max |diff| = 0).

### Data

- `vt57299/vctk` on HF has only a README. `sanchit-gandhi/vctk` is a parquet copy of
  VCTK 0.92 (`wav48_silence_trimmed`, 88,156 rows: mic1 + mic2, 11 GB).
- `keithito/lj_speech` uses a loading script, which `datasets` 5.2 does not run. Its
  `refs/convert/parquet` branch works. Only the `id`, `text` and `normalized_text` columns are
  read.
- `HF_HOME=/data2/cache/huggingface`, set in `~/.bashrc`. `/data2` is exFAT, which has no
  symlinks, so the old cache was copied with its links resolved into files. Every file size was
  checked before the copy in `/home` was removed.
- `prep-vctk`: 109 speakers with transcripts, mic1. Pass 1 reads only metadata and takes the
  12 longest transcripts per speaker as candidates. Pass 2 decodes only those candidates, trims
  them (`top_db=35`, 0.1 s margin) and keeps the 3 longest between 3 and 8 s. That gives 325
  clips (p293 and p306 have 2 each), 5.9–8.0 s long with a median of 7.4 s, 136 MB in total.
  It takes 1.5 min.

### First run (200 of 13,100 lines)

- 200 utterances in 238 s, 1,258 s of audio, RTF 0.19, 0 failures. That is 1.2 s per
  utterance, so the full run would take about 4.3 h.
- Whisper large-v3-turbo on all 200: mean WER 0.048, median 0.00, mean string similarity 0.975.
  14 items have WER > 0.2. The worst ones are Whisper writing numbers as digits ("fourteen
  sixty-nine" became "1469"), not mistakes in the audio. A WER filter should normalize numbers
  first.

### Open

- Full run, then a quality filter (number-normalized WER, speaker similarity to the
  reference).
- Splits: assign whole speakers to splits.
- Memory tuning for training: ref cache on the CPU, bf16, smaller windows, batched vocoding.
  Also, upstream `preprocess_ref_audio_text` keeps a global cache of temp files and an md5 of
  every reference file it sees.
- Per-request seeds: `CFM.sample` takes a single seed, so per-item seeds would need the noise
  built outside it.
