"""Requests, pairing, sources and sinks. Nothing here imports torch or f5_tts."""

from f5_drift.synth.manifest import ManifestError, load_manifest
from f5_drift.synth.pairing import iter_random_pairs, make_request, pair_balanced
from f5_drift.synth.pipeline import run_to_dir
from f5_drift.synth.sinks import WavDirSink, write_data_json
from f5_drift.synth.sources import load_refs, load_texts, save_refs, save_requests

__all__ = [
    "ManifestError",
    "WavDirSink",
    "iter_random_pairs",
    "load_manifest",
    "load_refs",
    "load_texts",
    "make_request",
    "pair_balanced",
    "run_to_dir",
    "save_refs",
    "save_requests",
    "write_data_json",
]
