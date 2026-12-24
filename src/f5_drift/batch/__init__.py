from f5_drift.batch.manifest import BatchItem, ManifestError, load_manifest
from f5_drift.batch.planning import Segment, cross_fade_concat, pack_batches

__all__ = [
    "BatchGenerator",
    "BatchItem",
    "GenerationConfig",
    "ManifestError",
    "Segment",
    "cross_fade_concat",
    "load_manifest",
    "pack_batches",
]


def __getattr__(name):  # keep `import f5_drift.batch` free of torch/f5_tts
    if name in ("BatchGenerator", "GenerationConfig"):
        from f5_drift.batch import generator

        return getattr(generator, name)
    raise AttributeError(name)
