"""F5Engine: batched F5-TTS synthesis in memory, safe to embed in a training process.

``f5_tts.api.F5TTS.infer`` runs one prompt per forward pass. Here prompts with
different speakers and texts share one forward pass through ``CFM.sample``, which
takes per-item reference lengths (``lens``). Segments in a batch share one total
duration (see ``planning.pack_batches``), so the batch has no padding.

Pipeline, per window of ``cfg.window`` requests:
  1. prepare each unique reference once (clip, ASR if no transcript, loudness, mel)
  2. split long text into chunks, as upstream does -> segments
  3. pack segments of near-equal length into batches under a frame budget
  4. sample each batch, vocode each segment, stitch a request's chunks with a cross-fade
  5. yield a SynthResult as soon as all of a request's segments are done

What it does not do: write files, show progress bars, or touch global state that
outlives a call. Grad mode and ``model.train()`` are switched only around each forward
pass, and when ``cfg.seed`` is set the global RNG is restored after the reseed done
inside ``CFM.sample``.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from itertools import islice

import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence

from f5_drift.engine.config import EngineConfig
from f5_drift.engine.planning import (
    Segment,
    cross_fade_concat,
    estimate_total_frames,
    pack_batches,
)
from f5_drift.engine.refs import PreparedRef, RefCache, load_ref_audio
from f5_drift.types import SynthRequest, SynthResult

log = logging.getLogger(__name__)

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


@dataclass
class _Pending:
    request: SynthRequest
    n_segments: int = 0
    waves: dict[int, torch.Tensor] = field(default_factory=dict)


class F5Engine:
    """Batched synthesis with an F5-TTS ``CFM`` model and a vocoder.

    Build it with :meth:`from_pretrained`, or pass modules you already have (for
    example a model that is being trained); the engine never takes ownership of them.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        vocoder: torch.nn.Module,
        cfg: EngineConfig | None = None,
        *,
        mel_spec_type: str = "vocos",
        device: str | torch.device | None = None,
    ):
        self.model = model
        self.vocoder = vocoder
        self.cfg = cfg or EngineConfig()
        self.mel_spec_type = mel_spec_type
        self.device = torch.device(device) if device else next(model.parameters()).device
        self.sample_rate = int(getattr(model.mel_spec, "target_sample_rate", 24_000))
        self.hop_length = model.mel_spec.hop_length
        self.output_device = torch.device(self.cfg.output_device)
        self.refs = RefCache(self.cfg.ref_cache_size, self.cfg.ref_cache_device or self.device)

    @classmethod
    def from_pretrained(
        cls,
        cfg: EngineConfig | None = None,
        *,
        model: str = "F5TTS_v1_Base",
        ckpt_file: str = "",
        vocab_file: str = "",
        device: str | None = None,
    ) -> F5Engine:
        """Load a released checkpoint (downloaded from Hugging Face unless ``ckpt_file``)."""
        from f5_tts.api import F5TTS  # heavy import, keep it lazy

        cfg = cfg or EngineConfig()
        tts = F5TTS(model=model, ckpt_file=ckpt_file, vocab_file=vocab_file, device=device)
        cfm = tts.ema_model
        if cfg.dtype:
            cfm = cfm.to(_DTYPES[cfg.dtype])
        return cls(cfm, tts.vocoder, cfg, mel_spec_type=tts.mel_spec_type, device=tts.device)

    # ---------------------------------------------------------------- device

    def to(self, device: str | torch.device) -> F5Engine:
        """Move model, vocoder and cached prompts. Moves a shared model too."""
        self.device = torch.device(device)
        self.model.to(self.device)
        self.vocoder.to(self.device)
        if self.cfg.ref_cache_device is None:
            self.refs.to(self.device)
        return self

    def offload(self) -> F5Engine:
        """Move everything to the CPU and release cached GPU memory."""
        self.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self

    @contextlib.contextmanager
    def _inference(self):
        """no_grad + eval for one forward pass; restores train mode afterwards."""
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                yield
        finally:
            if was_training:
                self.model.train()

    # ---------------------------------------------------------------- references

    def prepare_ref(self, ref) -> PreparedRef:
        """Prepare (or fetch from the cache) the prompt for a RefClip."""
        return self.refs.get_or_create(ref.key, lambda: self._make_ref(ref))

    def _make_ref(self, ref) -> PreparedRef:
        audio, sr, text = load_ref_audio(ref, self.cfg.max_ref_seconds)
        rms = torch.sqrt(torch.mean(torch.square(audio))).item()
        if rms < self.cfg.target_rms:
            audio = audio * self.cfg.target_rms / max(rms, 1e-8)
        if sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
        with self._inference():
            mel = self.model.mel_spec(audio.to(self.device))  # (1, n_mels, frames)
        return PreparedRef(
            mel=mel[0].transpose(0, 1).contiguous(),
            text=text,
            rms=rms,
            seconds=audio.shape[-1] / self.sample_rate,
        )

    # ---------------------------------------------------------------- planning

    def _segments(self, key: str, req: SynthRequest, ref: PreparedRef) -> list[Segment]:
        from f5_tts.infer.utils_infer import chunk_text
        from f5_tts.model.utils import convert_char_to_pinyin

        room = max(self.cfg.max_segment_seconds - ref.seconds, 1.0)
        max_chars = int(len(ref.text.encode("utf-8")) / ref.seconds * room * req.speed)
        chunks = chunk_text(req.text, max_chars=max(max_chars, 1)) or [req.text]
        return [
            Segment(
                item_id=key,
                index=i,
                ref_key=req.ref.key,
                text=convert_char_to_pinyin([ref.text + chunk])[0],
                ref_frames=ref.frames,
                total_frames=estimate_total_frames(ref.frames, ref.text, chunk, req.speed),
            )
            for i, chunk in enumerate(chunks)
        ]

    # ---------------------------------------------------------------- sampling

    def _sample(self, batch: list[Segment], refs: dict[str, PreparedRef]) -> list[torch.Tensor]:
        cond = pad_sequence([refs[s.ref_key].mel.to(self.device) for s in batch], batch_first=True)
        lens = torch.tensor([s.ref_frames for s in batch], dtype=torch.long, device=self.device)
        # one shared duration: no padding, so no attention mask is needed (see pack_batches)
        total = max(s.total_frames for s in batch)
        fork_devices = [self.device] if self.device.type == "cuda" else []
        # CFM.sample calls torch.manual_seed(seed): keep that from leaking into the caller's RNG
        with (
            torch.random.fork_rng(devices=fork_devices, enabled=self.cfg.seed is not None),
            self._inference(),
        ):
            mel, _ = self.model.sample(
                cond=cond,
                text=[s.text for s in batch],
                duration=total,
                lens=lens,
                steps=self.cfg.nfe_step,
                cfg_strength=self.cfg.cfg_strength,
                sway_sampling_coef=self.cfg.sway_sampling_coef,
                seed=self.cfg.seed,
            )
            waves = []
            for i, seg in enumerate(batch):
                gen = mel[i, seg.ref_frames : total].float().T.unsqueeze(0)  # (1, n_mels, t)
                if self.mel_spec_type == "vocos":
                    wave = self.vocoder.decode(gen)
                else:
                    wave = self.vocoder(gen)
                rms = refs[seg.ref_key].rms
                if rms < self.cfg.target_rms:
                    wave = wave * rms / self.cfg.target_rms
                waves.append(wave.squeeze().float().to(self.output_device))
        return waves

    def _sample_with_fallback(
        self, batch: list[Segment], refs: dict[str, PreparedRef]
    ) -> list[torch.Tensor]:
        """Sample a batch; on CUDA OOM, split it in half and retry."""
        try:
            return self._sample(batch, refs)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(batch) // 2
            log.warning(
                "OOM on batch of %d, splitting into %d + %d", len(batch), half, len(batch) - half
            )
            return self._sample_with_fallback(batch[:half], refs) + self._sample_with_fallback(
                batch[half:], refs
            )

    # ---------------------------------------------------------------- driver

    def generate(self, requests: Iterable[SynthRequest]) -> Iterator[SynthResult]:
        """Synthesize ``requests``, yielding one SynthResult per request.

        ``requests`` may be any iterable, including an endless one: it is consumed
        ``cfg.window`` requests at a time. Within a window, results come in completion
        order, not input order. A failure (bad reference, failed batch) yields a result
        with ``error`` set; it never stops the stream.
        """
        it = iter(requests)
        while window := list(islice(it, self.cfg.window)):
            yield from self._generate_window(window)

    def generate_all(self, requests: Iterable[SynthRequest]) -> list[SynthResult]:
        return list(self.generate(requests))

    def _generate_window(self, window: list[SynthRequest]) -> Iterator[SynthResult]:
        # Strong references for this window: the LRU cache may evict meanwhile.
        refs: dict[str, PreparedRef] = {}
        pending: dict[str, _Pending] = {}
        segments: list[Segment] = []
        for idx, req in enumerate(window):
            try:
                ref = self.prepare_ref(req.ref)
            except Exception as e:  # noqa: BLE001
                log.warning("reference for %s failed: %s", req.id, e)
                yield SynthResult(req, error=f"reference: {type(e).__name__}: {e}")
                continue
            refs[req.ref.key] = ref
            key = str(idx)  # not req.id: ids need not be unique for in-memory use
            segs = self._segments(key, req, ref)
            pending[key] = _Pending(req, len(segs))
            segments.extend(segs)

        batches = pack_batches(
            segments, self.cfg.max_frames, self.cfg.max_batch_size, self.cfg.max_stretch
        )
        log.debug(
            "%d requests -> %d segments -> %d batches", len(window), len(segments), len(batches)
        )
        fade = int(self.cfg.cross_fade_duration * self.sample_rate)

        for batch in batches:
            live = [s for s in batch if s.item_id in pending]
            if not live:
                continue
            done: list[SynthResult] = []
            try:
                waves = self._sample_with_fallback(live, refs)
            except Exception as e:
                log.exception("batch of %d failed", len(live))
                for key in dict.fromkeys(s.item_id for s in live):
                    if p := pending.pop(key, None):
                        done.append(SynthResult(p.request, error=f"{type(e).__name__}: {e}"))
            else:
                for seg, wave in zip(live, waves):
                    p = pending[seg.item_id]
                    p.waves[seg.index] = wave
                    if len(p.waves) == p.n_segments:
                        del pending[seg.item_id]
                        final = cross_fade_concat([p.waves[i] for i in range(p.n_segments)], fade)
                        done.append(SynthResult(p.request, final, self.sample_rate, p.n_segments))
            yield from done  # outside no_grad/eval: the consumer's grad mode is untouched
