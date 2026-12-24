"""VCTK -> a reference set (one folder of 24 kHz wavs + refs.jsonl).

Source: the parquet copy of VCTK 0.92 on Hugging Face (``sanchit-gandhi/vctk``,
``wav48_silence_trimmed``, mic1 and mic2). ``vt57299/vctk`` has no data files.

Per speaker we keep the ``clips_per_speaker`` longest clips whose trimmed length is
within ``[min_seconds, max_seconds]``: F5 clones a voice better from a longer prompt,
and most VCTK sentences are only 2-4 s. Only the audio of candidate rows is decoded.
"""

from __future__ import annotations

import io
import logging
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from f5_drift.synth.sources import save_refs
from f5_drift.types import RefClip

log = logging.getLogger(__name__)

REPO = "sanchit-gandhi/vctk"
META_COLUMNS = ["speaker_id", "file", "text", "text_id", "age", "gender", "accent", "region"]


def parquet_files(repo: str = REPO) -> list[Path]:
    """Download (or find in the HF cache) the dataset's parquet shards."""
    from huggingface_hub import snapshot_download

    root = snapshot_download(repo, repo_type="dataset", allow_patterns=["data/*.parquet"])
    files = sorted(Path(root).glob("data/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {repo}")
    return files


@dataclass
class _Candidate:
    shard: int
    row: int
    meta: dict
    seconds: float = 0.0
    path: Path | None = None


def _trim(wave: np.ndarray, sr: int, top_db: float, margin: float) -> np.ndarray:
    import librosa

    _, (start, end) = librosa.effects.trim(wave, top_db=top_db)
    pad = int(margin * sr)
    return wave[max(start - pad, 0) : min(end + pad, len(wave))]


def export_vctk_refs(
    out_dir: str | Path,
    *,
    clips_per_speaker: int = 3,
    min_seconds: float = 3.0,
    max_seconds: float = 8.0,
    mic: str = "mic1",
    speakers: list[str] | None = None,
    sample_rate: int = 24_000,
    top_db: float = 35.0,
    margin: float = 0.1,
    candidates_per_clip: int = 4,
    repo: str = REPO,
) -> list[RefClip]:
    """Write ``<out_dir>/<speaker>/<clip>.wav`` and ``<out_dir>/refs.jsonl``."""
    import librosa
    import pyarrow.parquet as pq

    out_dir = Path(out_dir)
    files = parquet_files(repo)
    wanted = set(speakers) if speakers else None

    # pass 1: metadata only -> per speaker, the longest transcripts are the candidates
    by_speaker: dict[str, list[_Candidate]] = defaultdict(list)
    for shard, f in enumerate(files):
        rows = pq.read_table(f, columns=META_COLUMNS).to_pylist()
        for row_idx, row in enumerate(rows):
            if f"_{mic}." not in row["file"] or not (row["text"] or "").strip():
                continue
            if wanted is not None and row["speaker_id"] not in wanted:
                continue
            by_speaker[row["speaker_id"]].append(_Candidate(shard, row_idx, row))
    n_cand = clips_per_speaker * candidates_per_clip
    chosen: dict[tuple[int, int], _Candidate] = {}
    for spk, cands in by_speaker.items():
        cands.sort(key=lambda c: (-len(c.meta["text"]), c.meta["text_id"]))
        for c in cands[:n_cand]:
            chosen[(c.shard, c.row)] = c
    log.info("%d speakers, %d candidate clips", len(by_speaker), len(chosen))

    # pass 2: decode, trim and measure candidates; write the ones in range
    staging = out_dir / ".candidates"
    staging.mkdir(parents=True, exist_ok=True)
    for shard, f in enumerate(files):
        pf = pq.ParquetFile(f)
        offset = 0
        for rg in range(pf.num_row_groups):
            n = pf.metadata.row_group(rg).num_rows
            idx = [r for r in range(offset, offset + n) if (shard, r) in chosen]
            if idx:
                audio = pf.read_row_group(rg, columns=["audio"]).column("audio")
                for r in idx:
                    c = chosen[(shard, r)]
                    wave, sr = sf.read(
                        io.BytesIO(audio[r - offset]["bytes"].as_py()), dtype="float32"
                    )
                    if wave.ndim > 1:
                        wave = wave.mean(axis=1)
                    wave = _trim(wave, sr, top_db, margin)
                    c.seconds = len(wave) / sr
                    if min_seconds <= c.seconds <= max_seconds:
                        wave = librosa.resample(wave, orig_sr=sr, target_sr=sample_rate)
                        c.path = staging / f"{Path(c.meta['file']).stem}.wav"
                        sf.write(c.path, wave, sample_rate, subtype="PCM_16")
            offset += n

    # select: longest clips in range, then move them into place
    refs: list[RefClip] = []
    for spk in sorted(by_speaker):
        ok = sorted(
            (c for c in by_speaker[spk] if c.path is not None),
            key=lambda c: (-c.seconds, c.meta["text_id"]),
        )[:clips_per_speaker]
        if len(ok) < clips_per_speaker:
            log.warning(
                "%s: only %d clips within %.0f-%.0f s", spk, len(ok), min_seconds, max_seconds
            )
        for c in ok:
            dest = out_dir / spk / c.path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            c.path.replace(dest)
            m = c.meta
            refs.append(
                RefClip(
                    audio=dest,
                    text=m["text"].strip(),
                    speaker=spk,
                    id=dest.stem,
                    meta={
                        "source": "vctk",
                        "text_id": m["text_id"],
                        "seconds": round(c.seconds, 3),
                        "gender": m["gender"],
                        "age": m["age"],
                        "accent": m["accent"],
                        "region": m["region"],
                    },
                )
            )
    for leftover in staging.glob("*.wav"):
        leftover.unlink()
    staging.rmdir()
    save_refs(refs, out_dir / "refs.jsonl")
    return refs
