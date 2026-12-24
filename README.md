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

Python API (the same code as the CLI):

```python
from f5_drift.engine import F5Engine
from f5_drift.synth import load_manifest, run_to_dir

run_to_dir(F5Engine.from_pretrained(), load_manifest("m.jsonl"), "out/", audio_dir=".")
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

## Synthetic datasets: VCTK voices × LJ Speech text

```bash
export HF_HOME=/data2/cache/huggingface          # datasets and checkpoints are cached here
uv run f5-drift prep-ljspeech -o /data2/f5drift/texts/lj_texts.jsonl     # 13,100 lines, < 1 s
uv run f5-drift prep-vctk     -o /data2/f5drift/refs/vctk                # 325 clips, ~2 min
uv run f5-drift synth --refs /data2/f5drift/refs/vctk/refs.jsonl \
    --texts /data2/f5drift/texts/lj_texts.jsonl -o /data2/f5drift/outputs/vctk_x_lj
```

- **Texts:** `prep-ljspeech` reads only the text columns of the parquet copy of `keithito/lj_speech`.
  We speak `normalized_text`, where numbers and abbreviations are written out. The original is
  kept as `raw_text`. Any `.txt` file with one line per utterance also works.
- **References:** `prep-vctk` uses `sanchit-gandhi/vctk`, a parquet copy of VCTK 0.92
  (`vt57299/vctk` has no data files). It picks the mic1 recordings and trims silence. Per
  speaker, it keeps the 3 longest clips between 3 and 8 s and writes them as 24 kHz wav, with
  `refs.jsonl` listing `{id, audio, text, speaker, gender, accent, …}`.
- **Pairing:** `synth` gives each text `--per-text` distinct speakers (default 1). Speakers are
  used as evenly as possible, and each speaker's clips are used in turn. The pairing is
  deterministic for a given `--pair-seed`.
- **Output:** `pairs.jsonl` holds the full plan, and it is itself a manifest for `f5-drift batch`.
  The folder also gets `wavs/<id>.wav`, `results.jsonl` and `data.json`. `data.json` is rebuilt
  from the files on disk, so it is complete after a resumed run too. Each entry looks like this:

```json
{"id": "LJ001-0001__p267", "audio_path": "/data2/…/wavs/LJ001-0001__p267.wav",
 "text": "Printing, in the only sense …", "ref_audio_path": "/data2/…/p267/p267_003_mic1.wav",
 "ref_text": "Six spoons of fresh snow peas, …", "duration": 9.867, "speed": 1.0,
 "text_id": "LJ001-0001", "raw_text": "…", "speaker_id": "p267", "ref_id": "p267_003_mic1",
 "ref_meta": {"gender": "F", "accent": "English", …}}
```

On an RTX 3090 the first 200 lines took 238 s (1.2 s per utterance, RTF 0.19), so all 13,100
lines take about 4.3 h. Whisper median WER was 0.00 and the mean 0.048. Most errors were
Whisper writing numbers as digits.

## Using the engine inside training

The layers are separate, so the engine can be imported on its own:

| layer | imports torch | does |
|---|---|---|
| `f5_drift.types` | no | `RefClip`, `TextLine`, `SynthRequest`, `SynthResult` |
| `f5_drift.synth` | no | sources, pairing, manifests, sinks (wav folder, `data.json`), offline driver |
| `f5_drift.engine` | yes | `F5Engine`: in-memory batched synthesis, no file I/O |
| `f5_drift.data` | no torch, but pyarrow and librosa | VCTK and LJ Speech adapters |

```python
from f5_drift.engine import EngineConfig, F5Engine
from f5_drift.synth import iter_random_pairs, load_refs, load_texts

engine = F5Engine.from_pretrained(EngineConfig(seed=None, window=64))
# or, with modules you already have: F5Engine(cfm_model, vocoder, cfg)
stream = iter_random_pairs(load_texts("texts.jsonl"), load_refs("refs.jsonl"), seed=0)
for result in engine.generate(stream):   # endless input: it is read `window` requests at a time
    wave = result.wave                    # 1-D float32 tensor on cfg.output_device
```

What the engine guarantees:

- **Grad mode and train mode are untouched.** `no_grad` and `model.eval()` are active only
  during each forward pass, and `model.train()` is restored after it. Results are yielded
  outside those blocks, so your training code is never left in no-grad mode while it consumes
  results.
- **The global RNG is untouched.** With a fixed `seed`, the reseed that upstream
  `CFM.sample` does happens inside `torch.random.fork_rng`. With `seed=None`, the noise comes
  from the global RNG, so it differs on every call.
- **Failures don't raise.** A bad reference or a failed batch gives a result with `error` set,
  and the stream continues. On CUDA out-of-memory, the batch is split in half and retried.
- **References can be in memory:** `RefClip(audio=(waveform, sr), text=..., id=...)`.

Settings that bound memory: `window`, `max_frames`, `max_batch_size`, `ref_cache_size` (LRU),
`ref_cache_device="cpu"`, `output_device`, `dtype`. `engine.offload()` moves the engine to the
CPU between synthesis phases. These settings exist, but nothing has been tuned for memory yet.

## Project layout

```
src/f5_drift/
  types.py               RefClip, TextLine, SynthRequest, SynthResult
  engine/config.py       EngineConfig (sampling, batching, memory settings)
  engine/refs.py         prompt preparation, RefCache (LRU)
  engine/planning.py     duration estimate, batch packing, cross-fade (model-free)
  engine/engine.py       F5Engine: requests -> segments -> batches -> waveforms
  synth/manifest.py      manifest loading and validation
  synth/sources.py       reference sets and text files; saving requests as a manifest
  synth/pairing.py       pair_balanced (datasets), iter_random_pairs (endless stream)
  synth/sinks.py         WavDirSink, data.json
  synth/pipeline.py      run_to_dir: the offline driver behind the CLI
  data/vctk.py           VCTK -> reference set
  data/ljspeech.py       LJ Speech -> texts
  cli.py                 f5-drift batch | synth | prep-vctk | prep-ljspeech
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
- [x] modular engine, usable from training code (`f5_drift.engine`)
- [x] synthetic dataset: VCTK voices × LJ Speech text (`f5-drift synth`), tested on 200 lines
- [ ] full 13,100-line run and quality filtering (Whisper WER, speaker similarity)
- [ ] memory tuning for synthesis during training
