"""Offline driver: run an engine over a finite list of requests into a folder.

The engine is anything with ``generate(requests) -> Iterator[SynthResult]``, so this
module does not import torch or f5_tts.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Protocol

from tqdm import tqdm

from f5_drift.synth.sinks import WavDirSink, write_data_json
from f5_drift.types import SynthRequest, SynthResult

log = logging.getLogger(__name__)


class Engine(Protocol):
    def generate(self, requests: Iterable[SynthRequest]) -> Iterator[SynthResult]: ...


def run_to_dir(
    engine: Engine,
    requests: Sequence[SynthRequest],
    out_dir: str | Path,
    *,
    audio_dir: str = "wavs",
    overwrite: bool = False,
    remove_silence: bool = False,
    data_json: bool = True,
    progress: bool = True,
) -> list[dict]:
    """Generate the requests whose audio is missing (all of them with ``overwrite``).

    Writes ``<out_dir>/<audio_dir>/<id>.wav``, appends to ``results.jsonl`` and, with
    ``data_json``, rewrites ``data.json`` for every request that has audio. Returns this
    run's result records.
    """
    ids = [r.id for r in requests]
    if len(set(ids)) != len(ids):
        raise ValueError("request ids must be unique when writing to a folder")
    sink = WavDirSink(out_dir, audio_dir, remove_silence=remove_silence)
    todo = [r for r in requests if overwrite or not sink.exists(r)]
    if skipped := len(requests) - len(todo):
        log.info("skipping %d requests whose audio already exists", skipped)

    t0 = time.perf_counter()
    audio_seconds = 0.0
    with sink:
        for result in tqdm(
            engine.generate(todo), total=len(todo), disable=not progress, unit="utt"
        ):
            audio_seconds += result.seconds
            sink.write(result)
    elapsed = time.perf_counter() - t0
    failed = sum(r["status"] != "ok" for r in sink.records)
    if todo:
        log.info(
            "generated %.1f s of audio in %.1f s (RTF %.3f), %d failed",
            audio_seconds,
            elapsed,
            elapsed / max(audio_seconds, 1e-9),
            failed,
        )
    if data_json:
        n = write_data_json(list(requests), sink)
        log.info("data.json: %d entries", n)
    return sink.records
