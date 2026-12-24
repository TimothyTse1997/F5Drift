"""Command line: ``f5-drift {batch,synth,prep-vctk,prep-ljspeech}``."""

from __future__ import annotations

import argparse
import logging
import sys


def _add_engine_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("engine")
    g.add_argument("--model", default="F5TTS_v1_Base", help="config name in f5_tts/configs")
    g.add_argument("--ckpt-file", default="", help="local checkpoint; default downloads from HF")
    g.add_argument("--vocab-file", default="")
    g.add_argument("--device", default=None)
    g.add_argument("--nfe-step", type=int, default=32)
    g.add_argument("--cfg-strength", type=float, default=2.0)
    g.add_argument("--sway-sampling-coef", type=float, default=-1.0)
    g.add_argument("--cross-fade-duration", type=float, default=0.15)
    g.add_argument("--seed", type=int, default=0, help="negative for random noise")
    g.add_argument(
        "--max-frames",
        type=int,
        default=24_000,
        help="batch budget: batch size x longest segment, in mel frames (~93.75/s)",
    )
    g.add_argument("--max-batch-size", type=int, default=16, help="1 disables batching")
    g.add_argument(
        "--max-stretch",
        type=float,
        default=0.10,
        help="max fraction a segment's generated length may grow to share a batch",
    )
    g.add_argument("--window", type=int, default=512, help="requests packed together")
    o = p.add_argument_group("output")
    o.add_argument("--remove-silence", action="store_true")
    o.add_argument("--overwrite", action="store_true", help="regenerate existing outputs")
    o.add_argument("--limit", type=int, default=0, help="only the first N requests (smoke tests)")


def _engine(args: argparse.Namespace):
    from f5_drift.engine import EngineConfig, F5Engine

    cfg = EngineConfig(
        nfe_step=args.nfe_step,
        cfg_strength=args.cfg_strength,
        sway_sampling_coef=args.sway_sampling_coef,
        cross_fade_duration=args.cross_fade_duration,
        seed=None if args.seed < 0 else args.seed,
        max_frames=args.max_frames,
        max_batch_size=args.max_batch_size,
        max_stretch=args.max_stretch,
        window=args.window,
    )
    return F5Engine.from_pretrained(
        cfg,
        model=args.model,
        ckpt_file=args.ckpt_file,
        vocab_file=args.vocab_file,
        device=args.device,
    )


def _run(args: argparse.Namespace, requests, audio_dir: str, data_json: bool) -> int:
    from f5_drift.synth import run_to_dir

    if args.limit:
        requests = requests[: args.limit]
    records = run_to_dir(
        _engine(args),
        requests,
        args.out_dir,
        audio_dir=audio_dir,
        overwrite=args.overwrite,
        remove_silence=args.remove_silence,
        data_json=data_json,
    )
    errors = [r for r in records if r["status"] != "ok"]
    for r in errors:
        print(f"FAILED {r['id']}: {r['error']}", file=sys.stderr)
    return 1 if errors else 0


def _batch(args: argparse.Namespace) -> int:
    from f5_drift.synth import load_manifest

    return _run(args, load_manifest(args.manifest), audio_dir=".", data_json=False)


def _synth(args: argparse.Namespace) -> int:
    from pathlib import Path

    from f5_drift.synth import load_refs, load_texts, pair_balanced, save_requests

    refs, texts = load_refs(args.refs), load_texts(args.texts)
    requests = pair_balanced(texts, refs, per_text=args.per_text, seed=args.pair_seed)
    pairs = Path(args.out_dir) / "pairs.jsonl"
    save_requests(requests, pairs)  # the full plan, as a manifest `f5-drift batch` can read
    logging.getLogger("f5_drift").info(
        "%d texts x %d refs (%d speakers) -> %d requests, plan in %s",
        len(texts),
        len(refs),
        len({r.ref.speaker for r in requests}),
        len(requests),
        pairs,
    )
    return _run(args, requests, audio_dir="wavs", data_json=True)


def _prep_vctk(args: argparse.Namespace) -> int:
    from f5_drift.data.vctk import export_vctk_refs

    refs = export_vctk_refs(
        args.out_dir,
        clips_per_speaker=args.clips_per_speaker,
        min_seconds=args.min_seconds,
        max_seconds=args.max_seconds,
        mic=args.mic,
        speakers=args.speakers.split(",") if args.speakers else None,
    )
    print(
        f"{len(refs)} clips from {len({r.speaker for r in refs})} speakers -> {args.out_dir}/refs.jsonl"
    )
    return 0


def _prep_ljspeech(args: argparse.Namespace) -> int:
    from f5_drift.data.ljspeech import export_ljspeech_texts

    lines = export_ljspeech_texts(args.out, field=args.field)
    print(f"{len(lines)} lines -> {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="f5-drift")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("batch", help="generate the rows of a manifest with batched F5-TTS")
    b.add_argument("manifest", help="JSONL/CSV/TSV with id, ref_audio, ref_text, gen_text[, speed]")
    b.add_argument("-o", "--out-dir", required=True)
    _add_engine_args(b)
    b.set_defaults(func=_batch)

    s = sub.add_parser("synth", help="pair texts with reference voices and generate a dataset")
    s.add_argument("--refs", required=True, help="reference set JSONL (id, audio, text, speaker)")
    s.add_argument("--texts", required=True, help=".txt (one per line) or JSONL (id, text)")
    s.add_argument("-o", "--out-dir", required=True)
    s.add_argument("--per-text", type=int, default=1, help="distinct speakers per text")
    s.add_argument("--pair-seed", type=int, default=0)
    _add_engine_args(s)
    s.set_defaults(func=_synth)

    v = sub.add_parser("prep-vctk", help="export VCTK reference clips + refs.jsonl")
    v.add_argument("-o", "--out-dir", required=True)
    v.add_argument("--clips-per-speaker", type=int, default=3)
    v.add_argument("--min-seconds", type=float, default=3.0)
    v.add_argument("--max-seconds", type=float, default=8.0)
    v.add_argument("--mic", default="mic1", choices=["mic1", "mic2"])
    v.add_argument("--speakers", default="", help="comma-separated subset, e.g. p225,p226")
    v.set_defaults(func=_prep_vctk)

    lj = sub.add_parser("prep-ljspeech", help="export LJ Speech texts (.jsonl or .txt)")
    lj.add_argument("-o", "--out", required=True)
    lj.add_argument("--field", default="normalized_text", choices=["normalized_text", "text"])
    lj.set_defaults(func=_prep_ljspeech)

    for sp in (b, s, v, lj):
        sp.add_argument("-v", "--verbose", action="store_true")

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub", "numba"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
