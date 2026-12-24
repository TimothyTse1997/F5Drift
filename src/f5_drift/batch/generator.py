"""Batched F5-TTS generation.

``f5_tts.api.F5TTS.infer`` runs one prompt per forward pass. Here prompts with
different speakers and texts share one forward pass through ``CFM.sample``,
which takes per-item reference lengths (``lens``). Segments in a batch share
one total duration (see ``planning.pack_batches``) so the batch has no padding.

Pipeline:
  1. prepare each unique reference once (clip, ASR if no transcript, loudness, mel)
  2. split long ``gen_text`` into chunks, as upstream does -> segments
  3. pack segments of near-equal length into batches under a frame budget
  4. sample each batch, vocode each segment, stitch an item's chunks with a cross-fade
  5. write ``<id>.wav`` in a background thread, plus ``results.jsonl``
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from f5_drift.batch.manifest import BatchItem
from f5_drift.batch.planning import Segment, cross_fade_concat, estimate_total_frames, pack_batches

log = logging.getLogger(__name__)


@dataclass
class GenerationConfig:
    model: str = "F5TTS_v1_Base"
    ckpt_file: str = ""
    vocab_file: str = ""
    device: str | None = None
    nfe_step: int = 32
    cfg_strength: float = 2.0
    sway_sampling_coef: float = -1.0
    target_rms: float = 0.1
    cross_fade_duration: float = 0.15
    seed: int | None = 0
    max_frames: int = 24_000  # batch budget: batch_size * longest segment, in mel frames
    max_batch_size: int = 16
    max_stretch: float = 0.10  # how much longer a segment may be made to share a batch
    max_segment_seconds: float = 30.0  # ref + chunk; upstream uses 30 s
    remove_silence: bool = False
    overwrite: bool = False


@dataclass
class PreparedRef:
    mel: torch.Tensor  # (frames, n_mels) on device
    text: str  # normalized transcript, as fed to the model
    rms: float
    seconds: float


@dataclass
class _ItemState:
    item: BatchItem
    n_segments: int
    waves: dict[int, np.ndarray] = field(default_factory=dict)


class BatchGenerator:
    def __init__(self, config: GenerationConfig | None = None):
        from f5_tts.api import F5TTS  # heavy import, keep it lazy

        self.cfg = config or GenerationConfig()
        tts = F5TTS(
            model=self.cfg.model,
            ckpt_file=self.cfg.ckpt_file,
            vocab_file=self.cfg.vocab_file,
            device=self.cfg.device,
        )
        self.model = tts.ema_model
        self.vocoder = tts.vocoder
        self.mel_spec_type = tts.mel_spec_type
        self.sample_rate = tts.target_sample_rate
        self.hop_length = self.model.mel_spec.hop_length
        self.device = tts.device
        self._refs: dict[str, PreparedRef] = {}

    # ---------------------------------------------------------------- references

    def prepare_ref(self, ref_audio: Path, ref_text: str) -> str:
        """Prepare a reference once; returns its cache key."""
        from f5_tts.infer.utils_infer import preprocess_ref_audio_text

        key = f"{Path(ref_audio).resolve()}\x00{ref_text}"
        if key in self._refs:
            return key
        clipped_path, text = preprocess_ref_audio_text(
            str(ref_audio), ref_text, show_info=log.debug
        )
        # mirror infer_batch_process: a trailing single-byte char gets a space
        if len(text[-1].encode("utf-8")) == 1:
            text = text + " "

        audio, sr = torchaudio.load(clipped_path)
        if audio.shape[0] > 1:
            audio = audio.mean(dim=0, keepdim=True)
        rms = torch.sqrt(torch.mean(torch.square(audio))).item()
        if rms < self.cfg.target_rms:
            audio = audio * self.cfg.target_rms / rms
        if sr != self.sample_rate:
            audio = torchaudio.functional.resample(audio, sr, self.sample_rate)
        with torch.inference_mode():
            mel = self.model.mel_spec(audio.to(self.device))  # (1, n_mels, frames)
        self._refs[key] = PreparedRef(
            mel=mel[0].transpose(0, 1).contiguous(),
            text=text,
            rms=rms,
            seconds=audio.shape[-1] / self.sample_rate,
        )
        return key

    # ---------------------------------------------------------------- planning

    def plan(self, items: list[BatchItem]) -> list[Segment]:
        from f5_tts.infer.utils_infer import chunk_text
        from f5_tts.model.utils import convert_char_to_pinyin

        segments: list[Segment] = []
        for item in tqdm(items, desc="prepare refs", unit="item"):
            key = self.prepare_ref(item.ref_audio, item.ref_text)
            ref = self._refs[key]
            ref_frames = ref.mel.shape[0]
            room = max(self.cfg.max_segment_seconds - ref.seconds, 1.0)
            max_chars = int(len(ref.text.encode("utf-8")) / ref.seconds * room * item.speed)
            chunks = chunk_text(item.gen_text, max_chars=max(max_chars, 1)) or [item.gen_text]
            for i, chunk in enumerate(chunks):
                text = convert_char_to_pinyin([ref.text + chunk])[0]
                segments.append(
                    Segment(
                        item_id=item.id,
                        index=i,
                        ref_key=key,
                        text=text,
                        ref_frames=ref_frames,
                        total_frames=estimate_total_frames(ref_frames, ref.text, chunk, item.speed),
                    )
                )
        return segments

    # ---------------------------------------------------------------- sampling

    @torch.inference_mode()
    def _sample(self, batch: list[Segment]) -> list[np.ndarray]:
        cond = pad_sequence([self._refs[s.ref_key].mel for s in batch], batch_first=True)
        lens = torch.tensor([s.ref_frames for s in batch], dtype=torch.long, device=self.device)
        # one shared duration: no padding, so no attention mask is needed (see pack_batches)
        total = max(s.total_frames for s in batch)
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
            rms = self._refs[seg.ref_key].rms
            if rms < self.cfg.target_rms:
                wave = wave * rms / self.cfg.target_rms
            waves.append(wave.squeeze().float().cpu().numpy())
        return waves

    def _sample_with_fallback(self, batch: list[Segment]) -> list[np.ndarray]:
        """Sample a batch; on CUDA OOM, split it in half and retry."""
        try:
            return self._sample(batch)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
            torch.cuda.empty_cache()
            half = len(batch) // 2
            log.warning(
                "OOM on batch of %d, splitting into %d + %d", len(batch), half, len(batch) - half
            )
            return self._sample_with_fallback(batch[:half]) + self._sample_with_fallback(
                batch[half:]
            )

    # ---------------------------------------------------------------- driver

    def _write(self, path: Path, wave: np.ndarray) -> None:
        tmp = path.with_suffix(".tmp.wav")
        sf.write(tmp, wave, self.sample_rate)
        if self.cfg.remove_silence:
            from f5_tts.infer.utils_infer import remove_silence_for_generated_wav

            remove_silence_for_generated_wav(str(tmp))
        tmp.replace(path)  # atomic: a crash never leaves a half-written <id>.wav

    def run(self, items: list[BatchItem], out_dir: str | Path) -> list[dict]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results_path = out_dir / "results.jsonl"

        todo = [it for it in items if self.cfg.overwrite or not (out_dir / f"{it.id}.wav").exists()]
        if skipped := len(items) - len(todo):
            log.info("skipping %d items whose output already exists", skipped)
        if not todo:
            return []

        segments = self.plan(todo)
        batches = pack_batches(
            segments, self.cfg.max_frames, self.cfg.max_batch_size, self.cfg.max_stretch
        )
        log.info("%d items -> %d segments -> %d batches", len(todo), len(segments), len(batches))

        states = {it.id: _ItemState(it, 0) for it in todo}
        for seg in segments:
            states[seg.item_id].n_segments += 1
        fade = int(self.cfg.cross_fade_duration * self.sample_rate)
        results: list[dict] = []
        pending: list[tuple[dict, Future]] = []
        failed: dict[str, str] = {}

        t0 = time.perf_counter()
        audio_seconds = 0.0
        with (
            ThreadPoolExecutor(max_workers=2) as writer,
            results_path.open("a", encoding="utf-8") as rf,
        ):
            bar = tqdm(total=len(segments), desc="generate", unit="seg")
            for batch in batches:
                live = [s for s in batch if s.item_id not in failed]
                if not live:
                    bar.update(len(batch))
                    continue
                try:
                    waves = self._sample_with_fallback(live)
                except Exception as e:
                    log.exception("batch of %d failed", len(live))
                    for s in live:
                        failed[s.item_id] = f"{type(e).__name__}: {e}"
                    bar.update(len(batch))
                    continue
                bar.update(len(batch))

                for seg, wave in zip(live, waves):
                    st = states[seg.item_id]
                    st.waves[seg.index] = wave
                    if len(st.waves) < st.n_segments:
                        continue
                    final = cross_fade_concat([st.waves[i] for i in range(st.n_segments)], fade)
                    del states[seg.item_id]
                    path = out_dir / f"{st.item.id}.wav"
                    seconds = len(final) / self.sample_rate
                    audio_seconds += seconds
                    record = {
                        "id": st.item.id,
                        "status": "ok",
                        "path": str(path),
                        "seconds": round(seconds, 3),
                        "segments": st.n_segments,
                        "seed": self.cfg.seed,
                    }
                    pending.append((record, writer.submit(self._write, path, final)))

                still_pending = []
                for record, fut in pending:
                    if fut.done():
                        results.append(self._finish(record, fut, rf))
                    else:
                        still_pending.append((record, fut))
                pending = still_pending
            bar.close()

            for record, fut in pending:
                results.append(self._finish(record, fut, rf))
            for item_id, err in failed.items():
                rec = {"id": item_id, "status": "error", "error": err}
                rf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                results.append(rec)

        elapsed = time.perf_counter() - t0
        log.info(
            "generated %.1f s of audio in %.1f s (RTF %.3f), %d failed",
            audio_seconds,
            elapsed,
            elapsed / max(audio_seconds, 1e-9),
            len(failed),
        )
        return results

    @staticmethod
    def _finish(record: dict, fut: Future, rf) -> dict:
        try:
            fut.result()
        except Exception as e:  # noqa: BLE001
            record = {"id": record["id"], "status": "error", "error": f"write failed: {e}"}
        rf.write(json.dumps(record, ensure_ascii=False) + "\n")
        rf.flush()
        return record
