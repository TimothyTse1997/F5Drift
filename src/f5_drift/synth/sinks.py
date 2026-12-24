"""Where results go when they are written to disk (the engine itself never writes files).

``WavDirSink`` writes ``<out_dir>/<audio_dir>/<id>.wav`` atomically on a small thread
pool and appends one record per result to ``<out_dir>/results.jsonl``.
``write_data_json`` lists every request whose audio exists, with its transcripts.
"""

from __future__ import annotations

import json
import logging
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Self

import numpy as np
import soundfile as sf

from f5_drift.types import SynthRequest, SynthResult

log = logging.getLogger(__name__)


def _to_numpy(wave) -> np.ndarray:
    if hasattr(wave, "detach"):  # torch tensor, maybe on the GPU
        wave = wave.detach().float().cpu().numpy()
    return np.asarray(wave, dtype=np.float32)


class WavDirSink:
    def __init__(
        self,
        out_dir: str | Path,
        audio_dir: str = "wavs",
        *,
        remove_silence: bool = False,
        workers: int = 2,
        max_pending: int = 64,
        results_name: str = "results.jsonl",
    ):
        self.out_dir = Path(out_dir)
        self.audio_root = self.out_dir / audio_dir
        self.remove_silence = remove_silence
        self.workers = workers
        self.max_pending = max_pending  # bounds waves held in memory while writes are queued
        self.results_path = self.out_dir / results_name
        self.records: list[dict] = []
        self._pool: ThreadPoolExecutor | None = None
        self._pending: deque[tuple[dict, Future]] = deque()
        self._rf = None

    def audio_path(self, request: SynthRequest) -> Path:
        return self.audio_root / f"{request.id}.wav"

    def exists(self, request: SynthRequest) -> bool:
        return self.audio_path(request).exists()

    # ---------------------------------------------------------------- lifecycle

    def __enter__(self) -> Self:
        self.audio_root.mkdir(parents=True, exist_ok=True)
        self._pool = ThreadPoolExecutor(max_workers=self.workers)
        self._rf = self.results_path.open("a", encoding="utf-8")
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        while self._pending:
            self._finish(*self._pending.popleft())
        if self._pool:
            self._pool.shutdown()
            self._pool = None
        if self._rf:
            self._rf.close()
            self._rf = None

    # ---------------------------------------------------------------- writing

    def write(self, result: SynthResult) -> None:
        req = result.request
        if not result.ok:
            self._record({"id": req.id, "status": "error", "error": result.error})
        else:
            path = self.audio_path(req)
            record = {
                "id": req.id,
                "status": "ok",
                "path": str(path),
                "seconds": round(result.seconds, 3),
                "segments": result.segments,
            }
            wave = _to_numpy(result.wave)
            fut = self._pool.submit(self._write_wav, path, wave, result.sample_rate)
            self._pending.append((record, fut))
        while self._pending and (
            self._pending[0][1].done() or len(self._pending) > self.max_pending
        ):
            self._finish(*self._pending.popleft())

    def _write_wav(self, path: Path, wave: np.ndarray, sample_rate: int) -> None:
        tmp = path.with_suffix(".tmp.wav")
        sf.write(tmp, wave, sample_rate)
        if self.remove_silence:
            from f5_tts.infer.utils_infer import remove_silence_for_generated_wav

            remove_silence_for_generated_wav(str(tmp))
        tmp.replace(path)  # atomic: a crash never leaves a half-written <id>.wav

    def _finish(self, record: dict, fut: Future) -> None:
        try:
            fut.result()
        except Exception as e:  # noqa: BLE001
            record = {"id": record["id"], "status": "error", "error": f"write failed: {e}"}
        self._record(record)

    def _record(self, record: dict) -> None:
        self._rf.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._rf.flush()
        self.records.append(record)


def data_record(request: SynthRequest, audio_path: Path) -> dict:
    ref = request.ref
    return {
        "id": request.id,
        "audio_path": str(audio_path.resolve()),
        "text": request.text,
        "ref_audio_path": str(Path(ref.audio).resolve()) if ref.is_file else None,
        "ref_text": ref.text,
        "duration": round(sf.info(str(audio_path)).duration, 3),
        "speed": request.speed,
        **request.meta,
    }


def write_data_json(
    requests: list[SynthRequest], sink: WavDirSink, path: str | Path | None = None
) -> int:
    """Write ``data.json``: one entry per request whose audio exists. Returns the count.

    Built from the files on disk, so it is complete after a resumed run too.
    """
    path = Path(path) if path else sink.out_dir / "data.json"
    entries = [data_record(r, p) for r in requests if (p := sink.audio_path(r)).exists()]
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    tmp.replace(path)
    return len(entries)
