from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EngineConfig:
    """Sampling and batching settings for :class:`~f5_drift.engine.F5Engine`.

    The memory settings (``window``, ``ref_cache_*``, ``output_device``, ``dtype``)
    are there so that synthesis can run inside a training process; their defaults
    favour speed.
    """

    # sampling
    nfe_step: int = 32
    cfg_strength: float = 2.0
    sway_sampling_coef: float = -1.0
    target_rms: float = 0.1
    cross_fade_duration: float = 0.15
    seed: int | None = 0  # one seed for every item (upstream behaviour); None = random noise

    # batching (see planning.pack_batches: batches are never padded)
    max_frames: int = 24_000  # batch budget: batch_size * longest segment, in mel frames
    max_batch_size: int = 16
    max_stretch: float = 0.10  # how much longer a segment may be made to share a batch
    max_segment_seconds: float = 30.0  # ref + chunk; upstream uses 30 s
    max_ref_seconds: float = 12.0  # in-memory refs are cut to this; files use upstream clipping

    # memory
    window: int = 512  # requests planned and packed together; bounds host memory when streaming
    ref_cache_size: int | None = None  # prepared prompts kept (LRU); None = unbounded
    ref_cache_device: str | None = None  # where prompt mels live; None = engine device
    output_device: str = "cpu"  # where returned waves live; "cuda" skips the copy to host
    dtype: str | None = None  # model dtype override: "float16", "bfloat16", "float32"
