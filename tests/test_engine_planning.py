import json

import numpy as np
import pytest

from f5_drift.engine.planning import Segment, cross_fade_concat, estimate_total_frames, pack_batches
from f5_drift.synth.manifest import ManifestError, load_manifest


def seg(i, frames):
    return Segment(
        item_id=f"x{i}", index=0, ref_key="r", text="t", ref_frames=10, total_frames=frames
    )


def test_pack_respects_budget_and_covers_all():
    segs = [seg(i, f) for i, f in enumerate([100, 900, 300, 300, 50, 700, 1200])]
    batches = pack_batches(segs, max_frames=1000, max_batch_size=3, max_stretch=10.0)
    assert sorted(s.item_id for b in batches for s in b) == sorted(s.item_id for s in segs)
    for b in batches:
        assert len(b) <= 3
        assert len(b) == 1 or len(b) * max(s.total_frames for s in b) <= 1000
    assert [s.total_frames for s in batches[0]] == [1200]  # oversize segment alone


def test_pack_stretch_limits_grouping():
    # ref_frames=10, so generated frames are total-10
    segs = [seg(0, 110), seg(1, 106), seg(2, 104), seg(3, 60)]
    sizes = lambda b: [[s.total_frames for s in x] for x in b]
    assert sizes(pack_batches(segs, 10_000, 8, 0.0)) == [[110], [106], [104], [60]]
    assert sizes(pack_batches(segs, 10_000, 8, 0.05)) == [[110, 106], [104], [60]]
    assert sizes(pack_batches(segs, 10_000, 8, 0.07)) == [[110, 106, 104], [60]]
    assert sizes(pack_batches(segs, 10_000, 8, 1.0)) == [[110, 106, 104, 60]]


def test_pack_rejects_bad_limits():
    with pytest.raises(ValueError):
        pack_batches([], 0, 1)


def test_estimate_frames_matches_upstream_formula():
    assert estimate_total_frames(100, "a" * 50, "b" * 25, 1.0) == 150
    assert estimate_total_frames(100, "a" * 50, "b" * 25, 0.5) == 200
    assert estimate_total_frames(100, "a" * 50, "hi", 1.0) == 100 + int(100 / 50 * 2 / 0.3)


def test_cross_fade():
    a, b = np.ones(10, np.float32), np.zeros(10, np.float32)
    out = cross_fade_concat([a, b], 4)
    assert len(out) == 16
    assert out[5] == 1.0 and out[-1] == 0.0
    assert np.all(np.diff(out[6:10]) < 0)
    assert len(cross_fade_concat([a, b], 0)) == 20
    assert len(cross_fade_concat([], 4)) == 0


def test_cross_fade_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    a, b = np.random.rand(50).astype(np.float32), np.random.rand(30).astype(np.float32)
    ref = cross_fade_concat([a, b], 8)
    out = cross_fade_concat([torch.from_numpy(a), torch.from_numpy(b)], 8)
    assert torch.is_tensor(out)
    np.testing.assert_allclose(out.numpy(), ref, atol=1e-6)


def test_manifest_jsonl_and_csv(tmp_path):
    (tmp_path / "r.wav").touch()
    rows = [
        {"id": "a", "ref_audio": "r.wav", "ref_text": "hi", "gen_text": "hello"},
        {"id": "b", "ref_audio": "r.wav", "gen_text": "x", "speed": 0.8},
    ]
    p = tmp_path / "m.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")
    items = load_manifest(p)
    assert [i.id for i in items] == ["a", "b"]
    assert items[0].ref.audio == tmp_path / "r.wav"
    assert items[0].text == "hello"
    assert items[1].ref.text == "" and items[1].speed == 0.8

    c = tmp_path / "m.csv"
    c.write_text("id,ref_audio,ref_text,gen_text,speed\na,r.wav,hi,hello,\n")
    assert load_manifest(c)[0].speed == 1.0


@pytest.mark.parametrize(
    "row",
    [
        {"id": "a", "ref_audio": "r.wav"},
        {"id": "../a", "ref_audio": "r.wav", "gen_text": "x"},
        {"id": "a", "ref_audio": "r.wav", "gen_text": "x", "speed": 0},
    ],
)
def test_manifest_rejects_bad_rows(tmp_path, row):
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ManifestError):
        load_manifest(p)


def test_manifest_rejects_duplicate_ids(tmp_path):
    p = tmp_path / "m.jsonl"
    r = {"id": "a", "ref_audio": "r.wav", "gen_text": "x"}
    p.write_text(json.dumps(r) + "\n" + json.dumps(r) + "\n")
    with pytest.raises(ManifestError, match="duplicate"):
        load_manifest(p)
