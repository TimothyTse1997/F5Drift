"""LJ Speech -> a texts file. Only the text columns are read; the audio is ignored.

Source: the parquet copy (``refs/convert/parquet``) of ``keithito/lj_speech``; the
main branch is a loading script, which ``datasets`` >= 4 no longer runs.
"""

from __future__ import annotations

import json
from pathlib import Path

from f5_drift.types import TextLine

REPO = "keithito/lj_speech"
REVISION = "refs/convert/parquet"


def parquet_files(repo: str = REPO, revision: str = REVISION) -> list[Path]:
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        repo, repo_type="dataset", revision=revision, allow_patterns=["main/train/*.parquet"]
    )
    files = sorted(Path(root).glob("main/train/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files in {repo}@{revision}")
    return files


def load_ljspeech_texts(*, field: str = "normalized_text") -> list[TextLine]:
    """One TextLine per clip, id = the LJ id (e.g. LJ001-0001).

    ``field="normalized_text"`` (default) has numbers and abbreviations written out,
    which F5 reads more reliably; the original is kept in ``meta["raw_text"]``.
    """
    import pyarrow.parquet as pq

    lines = []
    for f in parquet_files():
        for row in pq.read_table(f, columns=["id", "text", "normalized_text"]).to_pylist():
            text = (row[field] or "").strip()
            if text:
                lines.append(TextLine(text=text, id=row["id"], meta={"raw_text": row["text"]}))
    lines.sort(key=lambda t: t.id)
    return lines


def export_ljspeech_texts(
    out_path: str | Path, *, field: str = "normalized_text"
) -> list[TextLine]:
    """Write ``.jsonl`` ({id, text, raw_text}) or, for a ``.txt`` path, one text per line."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = load_ljspeech_texts(field=field)
    with out_path.open("w", encoding="utf-8") as f:
        for t in lines:
            if out_path.suffix.lower() == ".txt":
                f.write(t.text + "\n")
            else:
                f.write(
                    json.dumps({"id": t.id, "text": t.text, **t.meta}, ensure_ascii=False) + "\n"
                )
    return lines
