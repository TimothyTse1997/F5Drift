"""F5Engine with a tiny fake CFM + vocoder: CPU only, no checkpoint."""

import numpy as np
import pytest
import torch
from torch import nn

from f5_drift.engine import EngineConfig, F5Engine, RefCache
from f5_drift.engine.refs import PreparedRef, normalize_ref_text
from f5_drift.types import RefClip, SynthRequest

HOP, SR, MELS = 256, 24_000, 8


class FakeMel(nn.Module):
    hop_length = HOP
    target_sample_rate = SR

    def forward(self, audio):  # (1, n) -> (1, mels, frames)
        return torch.zeros(1, MELS, audio.shape[-1] // HOP + 1)


class FakeCFM(nn.Module):
    def __init__(self):
        super().__init__()
        self.mel_spec = FakeMel()
        self.lin = nn.Linear(1, 1)
        self.calls = []

    def sample(self, cond, text, duration, lens, steps, cfg_strength, sway_sampling_coef, seed):
        assert not torch.is_grad_enabled() and not self.training
        assert cond.shape[0] == len(text) == len(lens)
        self.calls.append(len(text))
        if seed is not None:
            torch.manual_seed(seed)
        return torch.randn(len(text), duration, MELS), None


class FakeVocoder(nn.Module):
    def decode(self, mel):  # (1, mels, t) -> (1, t * hop)
        return torch.ones(1, mel.shape[-1] * HOP)


def mem_ref(name, seconds=2.0, text="Hello there."):
    return RefClip(
        audio=(np.full(int(seconds * SR), 0.2, np.float32), SR), text=text, id=name, speaker=name
    )


def engine(**kw):
    return F5Engine(FakeCFM(), FakeVocoder(), EngineConfig(**kw), device="cpu")


def test_generate_streams_results_for_every_request():
    eng = engine(window=3, max_batch_size=4)
    reqs = [
        SynthRequest(id=f"r{i}", ref=mem_ref(f"s{i % 2}"), text="A short line of text to say.")
        for i in range(7)
    ]
    results = list(eng.generate(iter(reqs)))  # a plain iterator works: it is streamed
    assert sorted(r.request.id for r in results) == sorted(r.id for r in reqs)
    assert all(r.ok and r.wave.ndim == 1 and r.sample_rate == SR for r in results)
    assert sum(eng.model.calls) == 7 and max(eng.model.calls) <= 3  # never more than a window
    assert len(eng.refs) == 2  # one prepared prompt per speaker


def test_training_state_is_untouched():
    eng = engine(seed=123)
    eng.model.train()
    torch.manual_seed(7)
    expected = torch.rand(3)
    torch.manual_seed(7)
    reqs = [SynthRequest(id=f"r{i}", ref=mem_ref("s"), text="Some words.") for i in range(3)]
    for res in eng.generate(reqs):
        assert torch.is_grad_enabled()  # the consumer's grad mode is never left disabled
        assert res.ok
    assert eng.model.training
    assert torch.equal(torch.rand(3), expected)  # CFM.sample's reseed did not leak


def test_bad_reference_yields_error_not_exception():
    eng = engine()
    reqs = [
        SynthRequest(id="bad", ref=mem_ref("x", text=""), text="Words."),
        SynthRequest(id="good", ref=mem_ref("y"), text="Words."),
    ]
    out = {r.request.id: r for r in eng.generate(reqs)}
    assert not out["bad"].ok and "transcript" in out["bad"].error
    assert out["good"].ok


def test_small_ref_cache_still_completes_a_window():
    eng = engine(ref_cache_size=1)
    reqs = [SynthRequest(id=f"r{i}", ref=mem_ref(f"s{i}"), text="Words here.") for i in range(4)]
    assert all(r.ok for r in eng.generate(reqs))
    assert len(eng.refs) == 1


def test_ref_cache_lru():
    c = RefCache(max_items=2)
    make = lambda: PreparedRef(torch.zeros(3, 2), "t", 0.1, 1.0)
    for k in "abc":
        c.get_or_create(k, make)
    assert list(c._items) == ["b", "c"]
    c.get_or_create("b", lambda: pytest.fail("should be cached"))
    c.get_or_create("d", make)
    assert list(c._items) == ["b", "d"]


def test_normalize_ref_text():
    assert normalize_ref_text("Hi") == "Hi. "
    assert normalize_ref_text("Hi.") == "Hi. "
    assert normalize_ref_text("你好。") == "你好。"
