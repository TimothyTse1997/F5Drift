"""Load reference sets and text lists; save request lists as manifests.

Reference set (JSONL), one clip per line; extra keys go to ``RefClip.meta``:
    {"id": "p225_023", "audio": "p225/p225_023.wav", "text": "...", "speaker": "p225"}
``audio`` may be relative to the file's folder.

Texts: a ``.txt`` file with one utterance per line (ids ``<stem>_<line>``), or a
JSONL file with ``{"id", "text", ...}`` (extra keys go to ``TextLine.meta``).
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path

from f5_drift.synth.manifest import ManifestError, check_id
from f5_drift.types import RefClip, SynthRequest, TextLine


def _jsonl(path: Path) -> Iterable[tuple[int, dict]]:
    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield lineno, json.loads(line)
                except json.JSONDecodeError as e:
                    raise ManifestError(f"{path}:{lineno}: invalid JSON: {e}") from e


def load_refs(path: str | Path) -> list[RefClip]:
    path = Path(path)
    refs, seen = [], set()
    for lineno, row in _jsonl(path):
        where = f"{path}:{lineno}"
        if not str(row.get("audio") or "").strip():
            raise ManifestError(f"{where}: missing audio")
        audio = Path(str(row["audio"])).expanduser()
        if not audio.is_absolute():
            audio = path.parent / audio
        ref_id = check_id(row.get("id") or audio.stem, where)
        if ref_id in seen:
            raise ManifestError(f"{where}: duplicate id {ref_id!r}")
        seen.add(ref_id)
        meta = {k: v for k, v in row.items() if k not in ("id", "audio", "text", "speaker")}
        refs.append(
            RefClip(
                audio=audio,
                text=str(row.get("text") or ""),
                speaker=str(row.get("speaker") or ""),
                id=ref_id,
                meta=meta,
            )
        )
    return refs


def save_refs(refs: Iterable[RefClip], path: str | Path) -> None:
    """Write a reference set; audio paths are stored relative to the file's folder."""
    path = Path(path)
    rows = []
    for r in refs:
        if not r.is_file:
            raise ValueError(f"ref {r.id!r} is in memory; only file refs can be saved")
        audio = os.path.relpath(Path(r.audio).resolve(), path.parent.resolve())
        rows.append({"id": r.id, "audio": audio, "text": r.text, "speaker": r.speaker, **r.meta})
    _write_jsonl(rows, path)


def load_texts(path: str | Path) -> list[TextLine]:
    path = Path(path)
    lines: list[TextLine] = []
    if path.suffix.lower() == ".txt":
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if text := line.strip():
                    lines.append(TextLine(text=text, id=f"{path.stem}_{lineno:06d}"))
        return lines
    seen = set()
    for lineno, row in _jsonl(path):
        where = f"{path}:{lineno}"
        text = str(row.get("text") or "").strip()
        if not text:
            raise ManifestError(f"{where}: missing text")
        text_id = check_id(row.get("id") or f"{path.stem}_{lineno:06d}", where)
        if text_id in seen:
            raise ManifestError(f"{where}: duplicate id {text_id!r}")
        seen.add(text_id)
        meta = {k: v for k, v in row.items() if k not in ("id", "text")}
        lines.append(TextLine(text=text, id=text_id, meta=meta))
    return lines


def save_requests(requests: Iterable[SynthRequest], path: str | Path) -> None:
    """Write requests as a JSONL manifest that ``load_manifest`` / ``f5-drift batch`` read."""
    rows = []
    for r in requests:
        if not r.ref.is_file:
            raise ValueError(f"request {r.id!r} has an in-memory ref; only file refs can be saved")
        rows.append(
            {
                "id": r.id,
                "ref_audio": str(Path(r.ref.audio).resolve()),
                "ref_text": r.ref.text,
                "speaker": r.ref.speaker,
                "gen_text": r.text,
                "speed": r.speed,
                **r.meta,
            }
        )
    _write_jsonl(rows, path)


def _write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
