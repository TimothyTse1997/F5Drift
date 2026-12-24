"""Prepared voice prompts and a bounded cache of them."""

from __future__ import annotations

import contextlib
import io
import logging
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torchaudio

from f5_drift.types import RefClip

log = logging.getLogger(__name__)


@dataclass
class PreparedRef:
    mel: torch.Tensor  # (frames, n_mels)
    text: str  # normalized transcript, as fed to the model
    rms: float
    seconds: float

    @property
    def frames(self) -> int:
        return self.mel.shape[0]


class RefCache:
    """LRU cache of prepared prompts, keyed by :attr:`RefClip.key`.

    ``max_items=None`` keeps everything. ``device`` is where the mels are stored:
    keep them on the CPU to save GPU memory when there are many speakers; they are
    moved to the GPU per batch.
    """

    def __init__(self, max_items: int | None = None, device: str | torch.device = "cpu"):
        self.max_items = max_items
        self.device = torch.device(device)
        self._items: OrderedDict[str, PreparedRef] = OrderedDict()

    def get_or_create(self, key: str, make: Callable[[], PreparedRef]) -> PreparedRef:
        if key in self._items:
            self._items.move_to_end(key)
            return self._items[key]
        ref = make()
        ref.mel = ref.mel.to(self.device)
        self._items[key] = ref
        if self.max_items is not None:
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
        return ref

    def __len__(self) -> int:
        return len(self._items)

    def clear(self) -> None:
        self._items.clear()

    def to(self, device: str | torch.device) -> RefCache:
        self.device = torch.device(device)
        for ref in self._items.values():
            ref.mel = ref.mel.to(self.device)
        return self


def normalize_ref_text(text: str) -> str:
    """End the transcript with sentence punctuation, as ``preprocess_ref_audio_text`` does."""
    text = text.strip()
    if not text.endswith(". ") and not text.endswith("。"):
        text = text + " " if text.endswith(".") else text + ". "
    return text


def load_ref_audio(ref: RefClip, max_seconds: float) -> tuple[torch.Tensor, int, str]:
    """Return (mono waveform (1, n), sample_rate, transcript) for a RefClip.

    Files go through upstream ``preprocess_ref_audio_text`` (silence-aware clipping to
    12 s, edge trimming, Whisper when there is no transcript). In-memory audio is only
    made mono and cut to ``max_seconds``; trim it beforehand if needed.
    """
    if ref.is_file:
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text

        with contextlib.redirect_stdout(io.StringIO()):  # upstream prints the transcript
            clipped, text = preprocess_ref_audio_text(str(ref.audio), ref.text, show_info=log.debug)
        audio, sr = torchaudio.load(clipped)
    else:
        if not ref.text.strip():
            raise ValueError(f"in-memory ref {ref.id!r} needs a transcript")
        wave, sr = ref.audio
        audio = torch.as_tensor(np.asarray(wave) if not torch.is_tensor(wave) else wave)
        audio = audio.float().reshape(-1, audio.shape[-1])
        audio = audio[:, : int(max_seconds * sr)]
        text = normalize_ref_text(ref.text)
    if audio.shape[0] > 1:
        audio = audio.mean(dim=0, keepdim=True)
    # infer_batch_process: a trailing single-byte char gets a space (so ". " becomes ".  ")
    if len(text[-1].encode("utf-8")) == 1:
        text += " "
    return audio, sr, text
