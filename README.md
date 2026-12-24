# F5Drift

Tooling around [F5-TTS](https://github.com/SWivid/F5-TTS). Package: `f5_drift`, Python 3.12, managed with uv.

## Setup

```bash
uv sync            # creates .venv from uv.lock (torch with CUDA, f5-tts 1.2.0)
uv run pytest      # CPU-only unit tests
```

The first run downloads the F5TTS_v1_Base checkpoint and the Vocos vocoder from Hugging Face.
If any manifest row has an empty `ref_text`, it also downloads Whisper large-v3-turbo.

## Batch generation

```bash
uv run f5-drift batch examples/manifest.jsonl -o outputs/demo
```

A manifest is a JSONL, CSV or TSV file. Each row has these fields:

| field | |
|---|---|
| `id` | output name: `<out_dir>/<id>.wav` |
| `ref_audio` | voice prompt; relative paths resolve against the manifest's folder |
| `ref_text` | transcript of `ref_audio`; leave it empty to transcribe it with Whisper |
| `gen_text` | text to speak; long text is chunked and the chunks joined with a cross-fade |
| `speed` | optional, default 1.0 |

What the pipeline does:

- Each unique reference is prepared once: clipped to 12 s or less, loudness-normalized, converted to a mel spectrogram, and transcribed if needed.
- Prompts with similar lengths share one forward pass of the model (see "Batching on GPU" below).
- Runs can resume: existing `<id>.wav` files are skipped unless you pass `--overwrite`. Writes are atomic.
- `<out_dir>/results.jsonl` gets one record per item, with its status, length in seconds and number of segments. A failed batch marks only its own items as failed. On CUDA out-of-memory, the batch is split in half and retried.
- The exit code is 1 if any item failed.

Useful flags: `--nfe-step`, `--cfg-strength`, `--seed` (default 0; a negative value gives a random seed), `--max-batch-size`, `--max-stretch`, `--max-frames`, `--remove-silence`, `--limit N`.

Python API:

```python
from f5_drift.batch import load_manifest
from f5_drift.batch.generator import BatchGenerator, GenerationConfig

BatchGenerator(GenerationConfig(nfe_step=32)).run(load_manifest("m.jsonl"), "out/")
```

### Batching on GPU

The released F5-TTS configs set `attn_mask_enabled: False`. This means that in a padded batch,
real frames attend to the padding of shorter items. When we tried it, intelligibility dropped
(Whisper similarity went from 0.98 to 0.89). Turning the mask on fixes quality, but masked
attention costs about 20% speed, which is more than batching gains.

The pipeline therefore builds batches with **no padding**. All segments in a batch share the same
total duration: shorter ones are stretched by up to `--max-stretch` (default 10%) of their generated
length. Reference lengths can still differ, because `CFM.sample` handles them with `lens`.

Measured on an RTX 3090 with 80 prompts, 3 voices and 32 NFE steps:

| config | wall time | Whisper similarity |
|---|---|---|
| batch size 1 (upstream behaviour) | 76.8 s | 0.993 |
| batched, stretch 5% | 72.1 s | 0.993 |
| batched, stretch 10% (default) | 69.7 s | 0.994 |

On a 3090, a single prompt already nearly fills the GPU, so batching gains only about 10%.
GPUs with more compute should gain more. `--max-batch-size 1` turns batching off.

Seeds: all items in a batch use the same `--seed`. Output can be reproduced with the same
manifest and flags. Changing the manifest can regroup batches, and that slightly changes durations.

## Project layout

```
src/f5_drift/
  cli.py                 f5-drift command line
  batch/manifest.py      manifest loading and validation
  batch/planning.py      duration estimate, batch packing, cross-fade (no torch needed)
  batch/generator.py     BatchGenerator: refs -> segments -> batches -> wavs
tests/                   CPU-only unit tests
examples/                example manifest and reference clips (from the f5-tts package)
docs/WORKLOG.md          what has been done, design decisions, benchmarks
.claude/skills/          Claude Code skill for running batch generation
```

## Development

```bash
uv sync                       # install, including the dev group
uv run pytest                 # unit tests
uv run ruff check src tests   # lint
uv run ruff format src tests  # format
uv add <pkg>                  # add a dependency (updates uv.lock)
```

## Roadmap

- [x] uv environment with lockfile, Python 3.12
- [x] batch generation pipeline (`f5-drift batch`)
- [ ] synthetic dataset generation on top of the batch pipeline (see `docs/WORKLOG.md`, "Next")
