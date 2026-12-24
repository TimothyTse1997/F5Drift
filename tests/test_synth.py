import json
from collections import Counter

import numpy as np
import pytest
import soundfile as sf

from f5_drift.synth import (
    load_manifest,
    load_refs,
    load_texts,
    pair_balanced,
    run_to_dir,
    save_refs,
    save_requests,
)
from f5_drift.synth.pairing import iter_random_pairs
from f5_drift.types import RefClip, SynthResult, TextLine


def refs_for(speakers, clips=2, tmp_path=None):
    out = []
    for s in speakers:
        for c in range(clips):
            audio = (tmp_path / f"{s}_{c}.wav") if tmp_path else f"/x/{s}_{c}.wav"
            out.append(RefClip(audio=audio, text=f"{s} says {c}.", speaker=s, id=f"{s}_{c}"))
    return out


def texts(n):
    return [
        TextLine(text=f"line {i}", id=f"T{i:03d}", meta={"raw_text": f"Line {i}"}) for i in range(n)
    ]


def test_pair_balanced_is_even_distinct_and_deterministic():
    refs = refs_for(["a", "b", "c"], clips=2)
    reqs = pair_balanced(texts(30), refs, per_text=2, seed=1)
    assert len(reqs) == 60
    assert len({r.id for r in reqs}) == 60
    use = Counter(r.meta["speaker_id"] for r in reqs)
    assert set(use.values()) == {20}
    by_text = Counter(r.meta["text_id"] for r in reqs)
    assert set(by_text.values()) == {2}
    for tid in by_text:  # distinct speakers per text
        spk = [r.meta["speaker_id"] for r in reqs if r.meta["text_id"] == tid]
        assert len(set(spk)) == 2
    clips = Counter(r.ref.id for r in reqs)  # clips of a speaker used in turn
    assert set(clips.values()) == {10}
    again = pair_balanced(texts(30), refs, per_text=2, seed=1)
    assert [(r.id, r.ref.id) for r in again] == [(r.id, r.ref.id) for r in reqs]
    other = pair_balanced(texts(30), refs, per_text=2, seed=2)
    assert [r.ref.id for r in other] != [r.ref.id for r in reqs]
    assert reqs[0].meta["raw_text"].startswith("Line")


def test_pair_balanced_rejects_too_many_per_text():
    with pytest.raises(ValueError):
        pair_balanced(texts(2), refs_for(["a"]), per_text=2)


def test_iter_random_pairs_is_endless_and_unique():
    it = iter_random_pairs(texts(3), refs_for(["a", "b"]), seed=0)
    reqs = [next(it) for _ in range(100)]
    assert len({r.id for r in reqs}) == 100


def test_refs_and_texts_roundtrip(tmp_path):
    refs = refs_for(["p1", "p2"], tmp_path=tmp_path)
    for r in refs:
        r.audio.touch()
    refs = [RefClip(r.audio, r.text, r.speaker, r.id, {"gender": "F"}) for r in refs]
    save_refs(refs, tmp_path / "refs" / "refs.jsonl")
    back = load_refs(tmp_path / "refs" / "refs.jsonl")
    assert [(r.id, r.speaker, r.text, r.meta) for r in back] == [
        (r.id, r.speaker, r.text, {"gender": "F"}) for r in refs
    ]
    assert all(r.audio.resolve() == o.audio.resolve() for r, o in zip(back, refs))

    (tmp_path / "t.txt").write_text("hello there\n\n  second line \n")
    assert [(t.id, t.text) for t in load_texts(tmp_path / "t.txt")] == [
        ("t_000001", "hello there"),
        ("t_000003", "second line"),
    ]
    (tmp_path / "t.jsonl").write_text(
        json.dumps({"id": "LJ1", "text": "x", "raw_text": "X"}) + "\n"
    )
    assert load_texts(tmp_path / "t.jsonl")[0].meta == {"raw_text": "X"}


def test_saved_requests_are_a_manifest(tmp_path):
    refs = refs_for(["a", "b"], tmp_path=tmp_path)
    reqs = pair_balanced(texts(4), refs)
    save_requests(reqs, tmp_path / "pairs.jsonl")
    back = load_manifest(tmp_path / "pairs.jsonl")
    assert [(r.id, r.text, r.ref.text, r.ref.speaker) for r in back] == [
        (r.id, r.text, r.ref.text, r.ref.speaker) for r in reqs
    ]
    assert back[0].meta["text_id"] == "T000"


class FakeEngine:
    sample_rate = 16_000

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.seen = []

    def generate(self, requests):
        for r in requests:
            self.seen.append(r.id)
            if r.id in self.fail:
                yield SynthResult(r, error="boom")
            else:
                yield SynthResult(r, np.zeros(1600, np.float32), self.sample_rate, 1)


def test_run_to_dir_writes_wavs_results_and_data_json(tmp_path):
    refs = refs_for(["a", "b"], tmp_path=tmp_path)
    reqs = pair_balanced(texts(5), refs)
    bad = reqs[2].id
    eng = FakeEngine(fail={bad})
    records = run_to_dir(eng, reqs, tmp_path / "out", progress=False)
    assert sum(r["status"] == "ok" for r in records) == 4
    assert (tmp_path / "out" / "wavs" / f"{reqs[0].id}.wav").exists()
    assert sf.info(str(tmp_path / "out" / "wavs" / f"{reqs[0].id}.wav")).samplerate == 16_000

    data = json.loads((tmp_path / "out" / "data.json").read_text())
    assert len(data) == 4 and bad not in {d["id"] for d in data}
    d = data[0]
    assert d["text"] == reqs[0].text
    assert d["ref_text"] == reqs[0].ref.text
    assert d["ref_audio_path"] == str(reqs[0].ref.audio.resolve())
    assert d["audio_path"].endswith(f"wavs/{reqs[0].id}.wav")
    assert d["speaker_id"] == reqs[0].ref.speaker and d["duration"] == 0.1

    # resume: only the failed one is retried, and data.json is complete afterwards
    eng2 = FakeEngine()
    run_to_dir(eng2, reqs, tmp_path / "out", progress=False)
    assert eng2.seen == [bad]
    assert len(json.loads((tmp_path / "out" / "data.json").read_text())) == 5
    lines = (tmp_path / "out" / "results.jsonl").read_text().splitlines()
    assert len(lines) == 6


def test_run_to_dir_rejects_duplicate_ids(tmp_path):
    reqs = pair_balanced(texts(1), refs_for(["a"]))
    with pytest.raises(ValueError):
        run_to_dir(FakeEngine(), reqs + reqs, tmp_path, progress=False)
