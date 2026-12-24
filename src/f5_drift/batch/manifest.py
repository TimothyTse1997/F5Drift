"""Batch manifests: what to generate.

A manifest is a JSONL, CSV or TSV file with one row per utterance to generate:

    id          unique name; the output is written to ``<out_dir>/<id>.wav``
    ref_audio   path to the reference (voice prompt) audio; relative paths are
                resolved against the manifest's directory
    ref_text    transcript of ``ref_audio``; leave empty to transcribe it with Whisper
    gen_text    the text to synthesize
    speed       optional per-row speed factor (default 1.0)
"""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

REQUIRED_FIELDS = ("id", "ref_audio", "gen_text")


@dataclass(frozen=True)
class BatchItem:
    id: str
    ref_audio: Path
    ref_text: str
    gen_text: str
    speed: float = 1.0


class ManifestError(ValueError):
    pass


def _rows(path: Path) -> list[dict]:
    suffix = path.suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        rows = []
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ManifestError(f"{path}:{lineno}: invalid JSON: {e}") from e
        return rows
    if suffix in (".csv", ".tsv"):
        with path.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f, delimiter="\t" if suffix == ".tsv" else ","))
    raise ManifestError(f"unsupported manifest type {suffix!r}: use .jsonl, .csv or .tsv")


def load_manifest(path: str | Path) -> list[BatchItem]:
    path = Path(path)
    base = path.parent
    items: list[BatchItem] = []
    seen: set[str] = set()
    for n, row in enumerate(_rows(path), 1):
        missing = [k for k in REQUIRED_FIELDS if not str(row.get(k) or "").strip()]
        if missing:
            raise ManifestError(f"{path} row {n}: missing {', '.join(missing)}")
        item_id = str(row["id"]).strip()
        if "/" in item_id or "\\" in item_id or item_id in (".", ".."):
            raise ManifestError(f"{path} row {n}: id {item_id!r} must be a plain file name")
        if item_id in seen:
            raise ManifestError(f"{path} row {n}: duplicate id {item_id!r}")
        seen.add(item_id)

        ref_audio = Path(str(row["ref_audio"]).strip()).expanduser()
        if not ref_audio.is_absolute():
            ref_audio = base / ref_audio
        speed_raw = row.get("speed")
        speed = float(speed_raw) if speed_raw not in (None, "") else 1.0
        if speed <= 0:
            raise ManifestError(f"{path} row {n}: speed must be > 0")

        items.append(
            BatchItem(
                id=item_id,
                ref_audio=ref_audio,
                ref_text=str(row.get("ref_text") or ""),
                gen_text=str(row["gen_text"]).strip(),
                speed=speed,
            )
        )
    return items
