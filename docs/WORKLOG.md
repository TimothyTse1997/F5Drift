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

## Next: synthetic dataset generation

Plan: build on `BatchGenerator` to produce training or evaluation datasets. Open questions to settle first:

- target use (ASR training, TTS distillation, drift/robustness evaluation, …)
- where the text corpus and the reference-speaker pool come from
- output format (audio + metadata layout, e.g. HF `datasets`, LJSpeech-style, or JSONL)
- quality filtering (Whisper similarity / WER threshold, speaker similarity, duration sanity)
- diversity controls (speed, seed, NFE, cfg), and splitting so speakers don't leak across splits
