"""Pair texts with voice prompts. Pure Python and deterministic for a given seed.

``pair_balanced``      a fixed dataset: every text gets ``per_text`` distinct speakers,
                       and speakers are used as evenly as possible
``iter_random_pairs``  an endless stream of random pairs, e.g. for on-the-fly synthesis
                       during training
"""

from __future__ import annotations

import random
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence

from f5_drift.types import RefClip, SynthRequest, TextLine

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")


def speaker_of(ref: RefClip) -> str:
    return ref.speaker or ref.id or ref.key


def group_by_speaker(refs: Sequence[RefClip]) -> dict[str, list[RefClip]]:
    groups: dict[str, list[RefClip]] = defaultdict(list)
    for r in refs:
        groups[speaker_of(r)].append(r)
    return dict(sorted(groups.items()))


def make_request(text: TextLine, ref: RefClip, *, speed: float = 1.0) -> SynthRequest:
    speaker = speaker_of(ref)
    rid = _UNSAFE.sub("_", f"{text.id}__{speaker}").strip("._") or "item"
    meta = {
        "text_id": text.id,
        **text.meta,
        "speaker_id": speaker,
        "ref_id": ref.id,
        "ref_meta": dict(ref.meta),
    }
    return SynthRequest(id=rid, ref=ref, text=text.text, speed=speed, meta=meta)


def pair_balanced(
    texts: Sequence[TextLine],
    refs: Sequence[RefClip],
    *,
    per_text: int = 1,
    seed: int = 0,
    speed: float = 1.0,
) -> list[SynthRequest]:
    """Give each text ``per_text`` distinct speakers, balancing speaker use.

    Each text goes to the least-used speakers so far (ties broken by the seeded RNG).
    Within a speaker, its clips are used in turn.
    """
    groups = group_by_speaker(refs)
    if not groups:
        raise ValueError("no references")
    if not 1 <= per_text <= len(groups):
        raise ValueError(f"per_text must be in 1..{len(groups)} (number of speakers)")
    rng = random.Random(seed)
    usage = dict.fromkeys(groups, 0)
    requests = []
    for text in texts:
        chosen = sorted(groups, key=lambda s: (usage[s], rng.random()))[:per_text]
        for spk in chosen:
            clips = groups[spk]
            ref = clips[usage[spk] % len(clips)]
            usage[spk] += 1
            requests.append(make_request(text, ref, speed=speed))
    return requests


def iter_random_pairs(
    texts: Sequence[TextLine],
    refs: Sequence[RefClip],
    *,
    seed: int | None = None,
    speed: float = 1.0,
) -> Iterator[SynthRequest]:
    """Endless stream: a random text with a random speaker and clip. Ids get a counter."""
    if not texts or not refs:
        raise ValueError("need at least one text and one reference")
    groups = list(group_by_speaker(refs).values())
    rng = random.Random(seed)
    n = 0
    while True:
        req = make_request(rng.choice(texts), rng.choice(rng.choice(groups)), speed=speed)
        yield SynthRequest(
            id=f"{req.id}__{n}", ref=req.ref, text=req.text, speed=speed, meta=req.meta
        )
        n += 1
