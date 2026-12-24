"""Plain data types shared by every layer. No torch import here.

RefClip       a voice prompt: audio (file path or in-memory array) + its transcript
TextLine      a line of text to speak
SynthRequest  one utterance to generate: a RefClip + text (+ speed, metadata)
SynthResult   what the engine returns for a request: a waveform or an error
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# An in-memory reference: (waveform, sample_rate). The waveform is a 1-D or (channels, n)
# numpy array or torch tensor.
AudioArray = tuple[Any, int]


@dataclass(frozen=True)
class RefClip:
    """A voice prompt.

    ``audio`` is a file path, or ``(waveform, sample_rate)`` for audio already in memory
    (an in-memory clip needs ``id`` and a non-empty ``text``). An empty ``text`` on a
    file means: transcribe it with Whisper.
    """

    audio: Path | AudioArray
    text: str = ""
    speaker: str = ""
    id: str = ""
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def is_file(self) -> bool:
        return isinstance(self.audio, (str, Path))

    @property
    def key(self) -> str:
        """Cache key: one prepared prompt per distinct (audio, transcript)."""
        if self.is_file:
            return f"{Path(self.audio).resolve()}\x00{self.text}"
        if not self.id:
            raise ValueError("an in-memory RefClip needs an id")
        return f"mem:{self.id}\x00{self.text}"


@dataclass(frozen=True)
class TextLine:
    text: str
    id: str = ""
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass(frozen=True)
class SynthRequest:
    id: str
    ref: RefClip
    text: str
    speed: float = 1.0
    meta: dict[str, Any] = field(default_factory=dict, compare=False, hash=False)


@dataclass
class SynthResult:
    request: SynthRequest
    wave: Any = None  # 1-D float32 torch tensor on the engine's output_device; None on error
    sample_rate: int = 0
    segments: int = 0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def seconds(self) -> float:
        return (
            0.0 if self.wave is None or not self.sample_rate else len(self.wave) / self.sample_rate
        )
