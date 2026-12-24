"""Model-free planning: durations, batch packing, and stitching segments back together."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Segment:
    """One forward pass of the model: a reference prompt plus one chunk of text."""

    item_id: str
    index: int  # position of this chunk within its item
    ref_key: str  # key of the prepared reference it conditions on
    text: str  # ref_text + gen chunk, as fed to the model
    ref_frames: int
    total_frames: int  # ref_frames + frames to generate


def estimate_total_frames(ref_frames: int, ref_text: str, gen_text: str, speed: float) -> int:
    """Total mel frames (reference + generated), matching F5-TTS's own heuristic."""
    gen_len = len(gen_text.encode("utf-8"))
    if gen_len < 10:  # upstream slows very short chunks down
        speed = speed * 0.3
    ref_len = max(len(ref_text.encode("utf-8")), 1)
    return ref_frames + int(ref_frames / ref_len * gen_len / speed)


def pack_batches(
    segments: list[Segment], max_frames: int, max_batch_size: int, max_stretch: float = 0.0
) -> list[list[Segment]]:
    """Group segments into padding-free batches.

    Every segment in a batch is later stretched to the batch's longest
    ``total_frames``, so the batch has no padding and attention needs no mask
    (the released F5-TTS configs do not mask attention, so padding would leak
    into real frames). A segment joins a batch only if that stretch is at most
    ``max_stretch`` (0.05 = 5% longer), the batch stays within ``max_batch_size``,
    and ``batch size * longest <= max_frames``. A segment longer than
    ``max_frames`` still gets a batch of its own.
    """
    if max_frames <= 0 or max_batch_size <= 0 or max_stretch < 0:
        raise ValueError("max_frames and max_batch_size must be positive, max_stretch >= 0")
    ordered = sorted(segments, key=lambda s: s.total_frames, reverse=True)
    batches: list[list[Segment]] = []
    current: list[Segment] = []
    for seg in ordered:
        if current:
            longest = current[0].total_frames
            full = len(current) >= max_batch_size or (len(current) + 1) * longest > max_frames
            gen_frames = seg.total_frames - seg.ref_frames
            stretch = (longest - seg.total_frames) / max(gen_frames, 1)
            if full or stretch > max_stretch:
                batches.append(current)
                current = []
        current.append(seg)
    if current:
        batches.append(current)
    return batches


def cross_fade_concat(waves: list, fade_samples: int):
    """Concatenate 1-D waves with a linear cross-fade of ``fade_samples`` between neighbours.

    Works on numpy arrays or torch tensors (the result has the type and device of the
    input), so stitching can stay on the GPU.
    """
    if not waves:
        return np.zeros(0, dtype=np.float32)
    if type(waves[0]).__module__.startswith("torch"):
        import torch

        cat = torch.cat
        ramp = lambda n: torch.linspace(0.0, 1.0, n, device=waves[0].device)
        as_f32 = lambda x: x.float()
    else:
        cat = np.concatenate
        ramp = lambda n: np.linspace(0.0, 1.0, n, dtype=np.float32)
        as_f32 = lambda x: x.astype(np.float32, copy=False)
    out = waves[0]
    for nxt in waves[1:]:
        n = min(fade_samples, len(out), len(nxt))
        if n <= 0:
            out = cat([out, nxt])
            continue
        fade_in = ramp(n)
        mixed = out[-n:] * (1.0 - fade_in) + nxt[:n] * fade_in
        out = cat([out[:-n], mixed, nxt[n:]])
    return as_f32(out)
