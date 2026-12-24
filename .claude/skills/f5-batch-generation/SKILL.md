---
name: f5-batch-generation
description: Generate many speech clips with F5-TTS in this repo using the f5-drift batch pipeline. Use when asked to synthesize audio from a list of texts or voices, build or check a generation manifest, tune batch settings, or debug a batch run (results.jsonl, failed items, OOM, garbled outputs).
---

# F5-TTS batch generation (f5_drift)

## Run it

```bash
uv sync                                                   # once
uv run f5-drift batch <manifest> -o outputs/<run_name>    # generate
uv run f5-drift batch <manifest> -o outputs/<run_name> --limit 3   # smoke test first
```

Always run through `uv run`. Generated audio goes under `outputs/`, which is git-ignored.
The first run downloads the checkpoint, Vocos and (if any `ref_text` is empty) Whisper from Hugging Face.

## Manifest

JSONL (preferred), CSV or TSV. One row per output clip:

```json
{"id": "spk1_0001", "ref_audio": "refs/spk1.wav", "ref_text": "Exact transcript of the ref.", "gen_text": "Text to speak.", "speed": 1.0}
```

- `id`: a plain file name, unique. The output goes to `<out_dir>/<id>.wav`.
- `ref_audio`: relative paths resolve against the manifest's folder. Clips over 12 s are cut, so prefer 3–10 s of clean speech.
- `ref_text`: give the exact transcript when you have it. An empty value runs Whisper, which is slower and can make mistakes.
- `gen_text`: any length. Long text is chunked and the chunks are joined with a cross-fade.
- `speed`: optional.

Check a manifest without the GPU: `uv run python -c "from f5_drift.synth import load_manifest; print(len(load_manifest('m.jsonl')))"`.

## Outputs

- `<out_dir>/<id>.wav` (24 kHz mono)
- `<out_dir>/results.jsonl`: one line per item, `{"id", "status": "ok", "path", "seconds", "segments"}` or `{"id", "status": "error", "error"}`. The file is appended to on every run, so for each id the last line is the current one.
- Exit code 1 if any item failed. Rerunning the same command skips finished items (resume), and `--overwrite` regenerates them.

## Settings that matter

| flag | default | notes |
|---|---|---|
| `--max-batch-size` | 16 | 1 = upstream behaviour (no batching) |
| `--max-stretch` | 0.10 | how much a segment may be lengthened to share a batch; above 0.10 gives no extra speed on a 3090 |
| `--max-frames` | 24000 | batch budget (batch size × longest, in mel frames at ~93.75/s); lower it on smaller GPUs |
| `--nfe-step` | 32 | fewer steps = faster, lower quality |
| `--cfg-strength` | 2.0 | |
| `--seed` | 0 | negative = random; a single seed for the whole run |
| `--remove-silence` | off | trims long silences in the output |

Python API: `run_to_dir(F5Engine.from_pretrained(EngineConfig(...)), load_manifest(path), out_dir, audio_dir=".")` returns the result records (`f5_drift.engine`, `f5_drift.synth`).

## Datasets from a reference set and a text file

```bash
export HF_HOME=/data2/cache/huggingface
uv run f5-drift prep-ljspeech -o /data2/f5drift/texts/lj_texts.jsonl
uv run f5-drift prep-vctk -o /data2/f5drift/refs/vctk
uv run f5-drift synth --refs /data2/f5drift/refs/vctk/refs.jsonl --texts /data2/f5drift/texts/lj_texts.jsonl \
    -o /data2/f5drift/outputs/<run> [--per-text N] [--pair-seed S] [--limit 200]
```

The output folder gets `pairs.jsonl` (the plan, which is also a manifest), `wavs/`, `results.jsonl` and `data.json`, with one entry per existing wav: `audio_path, text, ref_audio_path, ref_text, speaker_id, duration, …`. Your own references go in a JSONL with `{id, audio, text, speaker}`. Your own texts go in a `.txt` (one per line) or a JSONL with `{id, text}`.

In-memory or training use: `F5Engine.generate(iterable)` yields `SynthResult`s and never writes files. See README "Using the engine inside training".

## Rules (don't regress these)

- **Never pad batches.** The released F5-TTS configs set `attn_mask_enabled: False`. Padding leaks into attention and lowers intelligibility (Whisper similarity went from 0.98 to 0.89). Turning the mask on costs about 20% speed. `pack_batches` keeps batches padding-free by giving every segment in a batch the same total duration. Keep it that way.
- Reference lengths can differ within a batch: `CFM.sample(lens=...)` handles them.
- Batching gains only about 10% on an RTX 3090. Don't promise large speedups.
- About 5% of outputs are garbled even at batch size 1 (an F5-TTS limit, for example spelled-out numbers). To check quality, transcribe the outputs with `f5_tts.infer.utils_infer.transcribe` and compare them with `gen_text`.

## Debugging

- Run `uv run pytest` for the CPU unit tests (planning, manifests, pairing, sinks, and the engine with a fake model).
- If a run is out of memory: batches split in half automatically. If that persists, lower `--max-frames` or `--max-batch-size`.
- An item with `"status": "error"` in results.jsonl: rerun the same command. Only the missing items are regenerated.
- Design notes and benchmarks are in `docs/WORKLOG.md`.
