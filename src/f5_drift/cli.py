"""Command line entry point: ``f5-drift batch MANIFEST -o OUT_DIR``."""

from __future__ import annotations

import argparse
import logging
import sys


def _batch(args: argparse.Namespace) -> int:
    from f5_drift.batch import load_manifest
    from f5_drift.batch.generator import BatchGenerator, GenerationConfig

    items = load_manifest(args.manifest)
    if args.limit:
        items = items[: args.limit]
    cfg = GenerationConfig(
        model=args.model,
        ckpt_file=args.ckpt_file,
        vocab_file=args.vocab_file,
        device=args.device,
        nfe_step=args.nfe_step,
        cfg_strength=args.cfg_strength,
        sway_sampling_coef=args.sway_sampling_coef,
        cross_fade_duration=args.cross_fade_duration,
        seed=None if args.seed < 0 else args.seed,
        max_frames=args.max_frames,
        max_batch_size=args.max_batch_size,
        max_stretch=args.max_stretch,
        remove_silence=args.remove_silence,
        overwrite=args.overwrite,
    )
    results = BatchGenerator(cfg).run(items, args.out_dir)
    errors = [r for r in results if r["status"] != "ok"]
    for r in errors:
        print(f"FAILED {r['id']}: {r['error']}", file=sys.stderr)
    return 1 if errors else 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="f5-drift")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("batch", help="generate many utterances from a manifest with batched F5-TTS")
    b.add_argument("manifest", help="JSONL/CSV/TSV with id, ref_audio, ref_text, gen_text[, speed]")
    b.add_argument("-o", "--out-dir", required=True)
    b.add_argument("--model", default="F5TTS_v1_Base", help="config name in f5_tts/configs")
    b.add_argument("--ckpt-file", default="", help="local checkpoint; default downloads from HF")
    b.add_argument("--vocab-file", default="")
    b.add_argument("--device", default=None)
    b.add_argument("--nfe-step", type=int, default=32)
    b.add_argument("--cfg-strength", type=float, default=2.0)
    b.add_argument("--sway-sampling-coef", type=float, default=-1.0)
    b.add_argument("--cross-fade-duration", type=float, default=0.15)
    b.add_argument("--seed", type=int, default=0, help="negative for a random seed")
    b.add_argument(
        "--max-frames",
        type=int,
        default=24_000,
        help="batch budget: batch size x longest segment, in mel frames (~93.75/s)",
    )
    b.add_argument("--max-batch-size", type=int, default=16, help="1 disables batching")
    b.add_argument(
        "--max-stretch",
        type=float,
        default=0.10,
        help="max fraction a segment's generated length may grow to share a batch",
    )
    b.add_argument("--remove-silence", action="store_true")
    b.add_argument("--overwrite", action="store_true", help="regenerate existing outputs")
    b.add_argument("--limit", type=int, default=0, help="only the first N rows (for smoke tests)")
    b.add_argument("-v", "--verbose", action="store_true")
    b.set_defaults(func=_batch)

    args = p.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if getattr(args, "verbose", False) else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
