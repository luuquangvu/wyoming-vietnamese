"""Vietnamese text-to-speech engines and Wyoming event handler."""

from __future__ import annotations

import asyncio
import logging
import os
import queue
import re
import threading
import unicodedata
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Executor
from contextlib import suppress
from dataclasses import dataclass
from enum import Enum, auto
from hashlib import sha256
from pathlib import Path
from time import monotonic, perf_counter
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, runtime_checkable

import numpy as np
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error as WyomingError
from wyoming.event import Event
from wyoming.info import Attribution, Describe, Info, TtsProgram, TtsVoice
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
    SynthesizeTextFormat,
    SynthesizeVoice,
)
from zerotts.text_norm import normalize_vi_text

from .cache import ResultCache
from .const import (
    DEFAULT_MAX_TTS_STREAM_SECONDS,
    DEFAULT_TTS_ENGINE,
    NGHITTS_REPO_URL,
    PROGRAM_NAME,
    SHERPA_CPU_CONFIG,
    VIETNAMESE_LANGUAGE,
    ZEROTTS_REPO_URL,
    NghiTtsAudio,
    NghiTtsFile,
    RequestLimit,
    Timeout,
    TtsAudio,
    TtsEngine,
    TtsProvider,
    TtsSilenceMs,
    ZeroTtsEnv,
    ZeroTtsFile,
    ZeroTtsVariant,
)
from .cpu import resolve_cpu_threads
from .errors import SynthesisOutputLimitError
from .inference import run_inference
from .protocol import ProtocolWriteError, SafeAsyncEventHandler, is_vietnamese_language
from .tts_model import (
    DEFAULT_NGHITTS_VOICE,
    NGHITTS_VOICES_BY_ID,
    ZEROTTS_EDGE_VARIANTS,
    ZEROTTS_VOICES_BY_ID,
    NghiTtsVoiceSpec,
    ZeroTtsModelResolution,
    ZeroTtsVoiceSpec,
    resolve_zerotts_cpu_variant,
    resolve_zerotts_model,
)
from .voice_usage import RecentVoiceStore

if TYPE_CHECKING:
    import ctypes

    from .zerotts_engine import ZeroTtsGgmlEngine

AnyVoiceSpec = NghiTtsVoiceSpec | ZeroTtsVoiceSpec

_LOGGER = logging.getLogger(__name__)

_ERR_AT_LEAST_ONE_VOICE = "At least one TTS voice must be configured"
_ERR_TEXT_TOO_LONG = "Synthesis text exceeds the configured limit"
_NGHI_CLOSE_TIMEOUT_SECONDS = 5.0


class TTSEngine(Protocol):
    """NghiTTS engine surface used by the server."""

    @property
    def _preset_voices(self) -> Mapping[str, object]:
        """Mapping of voice identifiers to preset metadata."""
        ...

    @property
    def sample_rate(self) -> int:
        """PCM sample rate produced by the selected engine."""
        ...

    @property
    def chunks_are_sentences(self) -> bool:
        """Whether chunks yielded by infer_stream represent whole sentences."""
        ...

    def infer_stream(self, text: str, *, voice: str | None = None) -> Iterator[np.ndarray]:
        """Yield a synthesized waveform incrementally."""
        ...

    def close(self) -> None:
        """Release model resources."""


@runtime_checkable
class _NormalizedTTSEngine(Protocol):
    """Optional engine surface for synthesizing text already normalized by the handler."""

    def infer_stream_normalized(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield a waveform without applying the configured text normalizer again."""
        ...

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Return text after this engine's configured normalizer."""
        ...


@runtime_checkable
class _TokenLimitedTTSEngine(Protocol):
    """Optional engine surface for token-bounded synthesis segmentation."""

    @property
    def max_text_tokens(self) -> int:
        """Maximum body token count accepted by the engine."""
        ...

    def text_token_count(self, text: str) -> int:
        """Return the body token count for normalized text."""
        ...

    def split_text_by_tokens(self, text: str, max_tokens: int | None = None) -> tuple[str, ...]:
        """Split normalized text into engine-safe segments."""
        ...


class _SherpaGeneratedAudio(Protocol):
    """Audio result returned by Sherpa-ONNX offline synthesis."""

    samples: np.ndarray
    sample_rate: int


class _SherpaGenerationConfig(Protocol):
    """Generation options accepted by Sherpa-ONNX v2 offline synthesis."""

    sid: int
    speed: float
    phoneme_codepoints: list[list[int]]


class _SherpaOfflineTts(Protocol):
    """Native Sherpa-ONNX TTS surface used by the NghiTTS adapter."""

    sample_rate: int
    num_speakers: int
    lang: str

    def generate(
        self,
        text: str,
        config: _SherpaGenerationConfig,
        callback: Callable[[np.ndarray, float], int] | None = None,
    ) -> _SherpaGeneratedAudio:
        """Generate speech from text and precomputed phoneme codepoints."""
        ...


class _NoPhonemesError(RuntimeError):
    """Mark text that contains nothing the phonemizer can pronounce."""


class _NghiDone:
    """Mark completion in the bounded NghiTTS callback queue."""


_NGHI_DONE = _NghiDone()


class _NghiWorkerGuard:
    """Coordinate the native NghiTTS worker shared by one or more voice engines."""

    def __init__(self) -> None:
        """Initialize an empty worker slot."""
        self._lock = threading.Lock()
        self._worker: _NghiAudioIterator | None = None

    def _raise_if_busy_locked(self) -> None:
        """Reject a start while the tracked worker is still running."""
        worker = self._worker
        if worker is None:
            return
        if worker.is_alive():
            raise RuntimeError("Previous NghiTTS inference worker is still running")
        self._worker = None

    def ensure_idle(self) -> None:
        """Reject native synthesis while an earlier worker is still running."""
        with self._lock:
            self._raise_if_busy_locked()

    def start(self, worker: _NghiAudioIterator) -> None:
        """Register a worker before its native thread starts."""
        with self._lock:
            self._raise_if_busy_locked()
            self._worker = worker

    def release(self, worker: _NghiAudioIterator) -> None:
        """Forget a worker after its native thread exits."""
        with self._lock:
            if self._worker is worker:
                self._worker = None

    def take(self) -> _NghiAudioIterator | None:
        """Remove and return the tracked worker during a guard hand-off."""
        with self._lock:
            worker = self._worker
            self._worker = None
            return worker

    def adopt(self, worker: _NghiAudioIterator) -> None:
        """Take ownership of a live worker from another guard."""
        with self._lock:
            self._raise_if_busy_locked()
            self._worker = worker


class _NghiAudioIterator(Iterator[np.ndarray]):
    """Bridge Sherpa's native callback API to a bounded blocking iterator."""

    def __init__(
        self,
        tts: _SherpaOfflineTts,
        text: str,
        speaker_id: int,
        *,
        language: str,
        guard: _NghiWorkerGuard | None = None,
    ) -> None:
        """Start one native synthesis worker and expose its sentence chunks."""
        self._tts = tts
        self._text = text
        self._speaker_id = speaker_id
        self._language = language
        self._guard = guard
        self._queue: queue.Queue[np.ndarray | Exception | _NghiDone] = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._emitted_audio = False
        self._empty_text = False
        self._closed = False
        self._thread = threading.Thread(
            target=self._run,
            name="NghiTTS inference",
            daemon=True,
        )
        if self._guard is not None:
            self._guard.start(self)
        self._thread.start()

    def __iter__(self) -> _NghiAudioIterator:
        """Return this callback-backed iterator."""
        return self

    def __next__(self) -> np.ndarray:
        """Wait for the next completed sentence or propagate worker failure."""
        if self._closed:
            raise StopIteration
        item = self._queue.get()
        if isinstance(item, np.ndarray):
            return item
        if isinstance(item, Exception):
            raise item
        self._closed = True
        self._thread.join()
        raise StopIteration

    def _put(self, item: np.ndarray | Exception | _NghiDone) -> bool:
        """Put an item without allowing cancellation to deadlock the worker."""
        while not self._stop.is_set():
            try:
                self._queue.put(item, timeout=0.1)
                return True
            except queue.Full:
                continue
        return False

    def _on_audio(self, samples: np.ndarray, _progress: float) -> int:
        """Copy native callback memory and request continued sentence generation."""
        audio = np.array(samples, dtype=np.float32, copy=True).ravel()
        if audio.size:
            self._emitted_audio = True
            if not self._put(audio):
                return 0
        return 0 if self._stop.is_set() else 1

    def _run(self) -> None:
        """Run the blocking Sherpa call and terminate the iterator exactly once."""
        try:
            if not _has_speakable_text(self._text):
                # Punctuation-only text cannot produce speech; skip native synthesis.
                self._empty_text = True
                return
            phoneme_codepoints = _phonemize_nghitts(self._text, self._language)
            generated = self._tts.generate(
                self._text,
                _nghitts_generation_config(phoneme_codepoints, sid=self._speaker_id),
                callback=self._on_audio,
            )
            if not self._emitted_audio and not self._stop.is_set():
                fallback = np.array(generated.samples, dtype=np.float32, copy=True).ravel()
                if fallback.size:
                    self._put(fallback)
        except Exception as err:
            self._put(err)
        finally:
            self._put(_NGHI_DONE)
            if self._guard is not None:
                self._guard.release(self)

    @property
    def empty_text(self) -> bool:
        """Return whether the worker found no text it could phonemize."""
        return self._empty_text

    def close(self) -> None:
        """Stop after the current native unit and release queued callback chunks."""
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        deadline = monotonic() + _NGHI_CLOSE_TIMEOUT_SECONDS
        while self._thread.is_alive() and monotonic() < deadline:
            with suppress(queue.Empty):
                self._queue.get_nowait()
            self._thread.join(timeout=0.1)
        if self._thread.is_alive():
            _LOGGER.warning(
                "NghiTTS inference worker did not stop within %.1f seconds",
                _NGHI_CLOSE_TIMEOUT_SECONDS,
            )

    def is_alive(self) -> bool:
        """Return whether the native synthesis worker is still running."""
        return self._thread.is_alive()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for native worker termination and report whether it exited."""
        self._thread.join(timeout)
        return not self._thread.is_alive()


class NghiTTSEngine:
    """Adapt a non-autoregressive NghiTTS voice to the service API."""

    def __init__(
        self,
        tts: _SherpaOfflineTts,
        voice: NghiTtsVoiceSpec,
        *,
        normalize_fn: Callable[[str], str] | None = normalize_vi_text,
        max_text_chars: int | None = None,
        worker_guard: _NghiWorkerGuard | None = None,
    ) -> None:
        """Validate the native model contract and expose one named preset voice."""
        if tts.sample_rate != NghiTtsAudio.SAMPLE_RATE:
            raise RuntimeError("NghiTTS returned an unexpected sample rate")
        if tts.num_speakers != 1:
            raise RuntimeError("NghiTTS returned an unexpected speaker count")
        self._tts: _SherpaOfflineTts | None = tts
        self._normalize_fn = normalize_fn
        self._max_text_chars = max_text_chars
        self._worker_guard = worker_guard if worker_guard is not None else _NghiWorkerGuard()
        self._language: str = tts.lang or VIETNAMESE_LANGUAGE
        self.voice = voice
        self.sample_rate = tts.sample_rate
        self.chunks_are_sentences: bool = True
        self._preset_voices: Mapping[str, Mapping[str, object]] = {
            voice.name: {"description": "NghiTTS voice"}
        }

    def _native_tts(self) -> _SherpaOfflineTts:
        """Return the live native engine or reject use after shutdown."""
        if self._tts is None:
            raise RuntimeError("NghiTTS engine is closed")
        return self._tts

    def _speaker_id(self, voice: str | None) -> int:
        """Map the single Wyoming voice identifier to the native speaker ID."""
        if voice not in (None, self.voice.name):
            raise ValueError(f"Unsupported NghiTTS voice: {voice!r}")
        return 0

    def _rebind_worker_guard(self, guard: _NghiWorkerGuard) -> None:
        """Route this engine through a wrapper-wide native worker guard."""
        previous = self._worker_guard
        if previous is guard:
            return
        worker = previous.take()
        if worker is not None and worker.is_alive():
            try:
                guard.adopt(worker)
            except RuntimeError:
                previous.adopt(worker)
                raise
        self._worker_guard = guard

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream completed native sentence chunks through a bounded iterator."""
        return self.infer_stream_normalized(self.normalize(text, voice=voice), voice=voice)

    def infer_stream_normalized(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream text that has already passed through this engine's normalizer."""
        if self._max_text_chars is not None and len(text) > self._max_text_chars:
            raise ValueError(
                f"Normalized synthesis text exceeds the limit of {self._max_text_chars} characters "
                f"({len(text)} chars)"
            )
        native_tts = self._native_tts()
        speaker_id = self._speaker_id(voice)
        return _NghiAudioIterator(
            native_tts,
            text,
            speaker_id,
            language=self._language,
            guard=self._worker_guard,
        )

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Return text after this engine's configured normalizer."""
        self._speaker_id(voice)
        return text if self._normalize_fn is None else self._normalize_fn(text)

    def close(self) -> None:
        """Release the native model reference while retaining any live worker."""
        self._tts = None


class MultiVoiceTTSEngine:
    """Route synthesis requests to one initialized engine per configured voice."""

    def __init__(self, engines: Iterable[NghiTTSEngine]) -> None:
        """Validate and retain a non-empty collection of compatible engines."""
        engine_list = list(engines)
        if not engine_list:
            raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
        sample_rates = {engine.sample_rate for engine in engine_list}
        if len(sample_rates) != 1:
            raise ValueError("Configured TTS voices must use the same sample rate")
        self._engines = {engine.voice.name: engine for engine in engine_list}
        if len(self._engines) != len(engine_list):
            raise ValueError("Configured TTS voices must have unique names")
        self._worker_guard = _NghiWorkerGuard()
        for engine in engine_list:
            engine._rebind_worker_guard(self._worker_guard)
        self._default_engine = engine_list[0]
        self.sample_rate = self._default_engine.sample_rate
        self.chunks_are_sentences: bool = True
        self._preset_voices: Mapping[str, object] = {
            engine.voice.name: {"description": "NghiTTS voice"} for engine in engine_list
        }

    def _engine(self, voice: str | None) -> NghiTTSEngine:
        """Resolve an explicit voice name or return the first configured engine."""
        if voice is None:
            return self._default_engine
        try:
            return self._engines[voice]
        except KeyError as err:
            raise ValueError(f"Unsupported NghiTTS voice: {voice!r}") from err

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream a waveform with the selected voice."""
        return self._engine(voice).infer_stream(text)

    def infer_stream_normalized(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream already-normalized text with the selected voice."""
        return self._engine(voice).infer_stream_normalized(text, voice=voice)

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Normalize text with the engine selected for the requested voice."""
        return self._engine(voice).normalize(text, voice=voice)

    def close(self) -> None:
        """Release every initialized voice engine."""
        for engine in self._engines.values():
            engine.close()


class LazyMultiVoiceTTSEngine:
    """Advertise all voices and swap NghiTTS models on demand within a memory budget."""

    def __init__(
        self,
        initial_engines: Iterable[NghiTTSEngine],
        all_voices: tuple[NghiTtsVoiceSpec, ...],
        model_root: Path,
        num_threads: int,
        max_loaded: int,
        *,
        normalize_fn: Callable[[str], str] | None = normalize_vi_text,
        max_text_chars: int | None = None,
        min_replacement_interval: float = 1.0,
    ) -> None:
        """Retain pre-loaded engines and lazily load others up to the capacity limit."""
        engine_list = list(initial_engines)
        if not all_voices:
            raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
        if max_loaded < 1:
            raise ValueError("max_loaded must be at least one")
        sample_rates = {engine.sample_rate for engine in engine_list}
        if len(sample_rates) > 1:
            raise ValueError("Configured TTS voices must use the same sample rate")
        self._all_voices: dict[str, NghiTtsVoiceSpec] = {v.name: v for v in all_voices}
        self._model_root = model_root
        self._num_threads = num_threads
        self._max_loaded = max_loaded
        self._normalize_fn = normalize_fn
        self._max_text_chars = max_text_chars
        self._min_replacement_interval = min_replacement_interval
        self._last_replacement_monotonic: float = 0.0
        # Most recently used voice is at the end. The caller passes startup voices in
        # most-recent-first order, so insert them in reverse to keep the actual MRU entry
        # at the end and the least recently used entry at the front.
        self._engines: OrderedDict[str, NghiTTSEngine] = OrderedDict()
        self._worker_guard = _NghiWorkerGuard()
        for engine in engine_list:
            engine._rebind_worker_guard(self._worker_guard)
        for engine in reversed(engine_list):
            self._engines[engine.voice.name] = engine
        self._default_voice_name = all_voices[0].name
        self.sample_rate: int = (
            engine_list[0].sample_rate if engine_list else NghiTtsAudio.SAMPLE_RATE
        )
        self.chunks_are_sentences: bool = True
        self._preset_voices: Mapping[str, object] = {
            voice.name: {"description": "NghiTTS voice"} for voice in all_voices
        }

    def _engine(self, voice: str | None) -> NghiTTSEngine:
        """Return a loaded engine, loading on demand and evicting LRU if at capacity."""
        name = voice if voice is not None else self._default_voice_name
        if name in self._engines:
            self._engines.move_to_end(name)
            return self._engines[name]
        voice_spec = self._all_voices.get(name)
        if voice_spec is None:
            raise ValueError(f"Unsupported NghiTTS voice: {name!r}")

        self._worker_guard.ensure_idle()
        now = monotonic()
        if (
            len(self._engines) >= self._max_loaded
            and self._last_replacement_monotonic > 0
            and (now - self._last_replacement_monotonic) < self._min_replacement_interval
        ):
            raise RuntimeError(
                f"TTS voice replacement rate limit exceeded for {name!r}; please retry later"
            )

        _LOGGER.info("Loading NghiTTS voice on demand: %s", name)
        engine = initialize_tts(
            self._model_root / voice_spec.id,
            self._num_threads,
            voice_spec,
            normalize_fn=self._normalize_fn,
            max_text_chars=self._max_text_chars,
        )
        if not isinstance(engine, NghiTTSEngine):
            raise TypeError("initialize_tts returned an incompatible engine")
        engine._rebind_worker_guard(self._worker_guard)

        while len(self._engines) >= self._max_loaded:
            evicted_name, evicted_engine = self._engines.popitem(last=False)
            _LOGGER.info("Unloading NghiTTS voice to free memory: %s", evicted_name)
            evicted_engine.close()

        self._last_replacement_monotonic = monotonic()
        self.sample_rate = engine.sample_rate
        self._engines[name] = engine
        return engine

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream a waveform, loading the requested voice if needed."""
        return self._engine(voice).infer_stream(text)

    def infer_stream_normalized(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream already-normalized text, loading the requested voice if needed."""
        return self._engine(voice).infer_stream_normalized(text, voice=voice)

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Normalize text without loading a voice model."""
        name = voice if voice is not None else self._default_voice_name
        if name not in self._all_voices:
            raise ValueError(f"Unsupported NghiTTS voice: {name!r}")
        return text if self._normalize_fn is None else self._normalize_fn(text)

    def close(self) -> None:
        """Release every loaded voice engine."""
        for engine in self._engines.values():
            engine.close()
        self._engines.clear()


def get_tts_sample_rate(tts: TTSEngine) -> int:
    """Return a positive engine sample rate, defaulting to the NghiTTS rate when absent."""
    sample_rate = getattr(tts, "sample_rate", NghiTtsAudio.SAMPLE_RATE)
    if not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"Invalid TTS engine sample rate: {sample_rate!r}")
    return sample_rate


@dataclass(slots=True)
class _TTSProduction:
    """Metrics and cache state collected during one synthesis segment."""

    inference_api: str = "unknown"
    total_bytes: int = 0
    engine_chunk_count: int = 0
    engine_seconds: float = 0.0
    pcm_seconds: float = 0.0
    cleanup_seconds: float = 0.0
    cache_parts: list[bytes] | None = None
    # Nonblocking hook that stops the active engine stream before native cleanup.
    cancel_native: Callable[[], None] | None = None


class _OutputBackpressureError(RuntimeError):
    """Raised when network backpressure outlives the bounded output pipeline."""


def _next_pcm_chunk(
    iterator: Iterator[np.ndarray],
) -> tuple[bool, bytes | None, float, float]:
    """Advance inference by one chunk and convert it, timing both blocking steps.

    Callers dispatch this to the inference executor so neither step runs on the event
    loop, and report the returned durations separately from their own dispatch overhead.
    """
    engine_started = perf_counter()
    try:
        audio = next(iterator)
    except StopIteration:
        return False, None, perf_counter() - engine_started, 0.0

    engine_seconds = perf_counter() - engine_started
    pcm_started = perf_counter()
    audio_bytes = _audio_to_pcm_bytes(audio)
    return True, audio_bytes, engine_seconds, perf_counter() - pcm_started


_OutputWaitTask = asyncio.Future[bool] | asyncio.Task[Literal[True]]


@dataclass(slots=True)
class _OutputSlotWaiter:
    """Tasks tracking one attempt to acquire capacity in the output queue."""

    acquire: _OutputWaitTask
    abort: _OutputWaitTask
    pending: set[_OutputWaitTask]
    pause_progress: asyncio.Event | None
    progress: asyncio.Task[Literal[True]] | None = None
    pause: asyncio.Task[Literal[True]] | None = None


def _follow_progress(
    pause_progress: asyncio.Event,
    progress_task: asyncio.Task[Literal[True]] | None,
    pending_tasks: set[_OutputWaitTask],
) -> asyncio.Task[Literal[True]]:
    """Clear the write signal and return a fresh waiter for the next write."""
    pause_progress.clear()
    if progress_task is not None:
        progress_task.cancel()
        pending_tasks.discard(progress_task)
    renewed = asyncio.ensure_future(pause_progress.wait())
    pending_tasks.add(renewed)
    return renewed


async def _wait_for_pause_completion(
    waiter: _OutputSlotWaiter,
    pause_done: asyncio.Event,
    timeout: float,
) -> bool | None:
    """Wait out a leading pause, returning the slot result or None to continue."""
    while True:
        done, _ = await asyncio.wait(
            waiter.pending,
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if waiter.acquire in done:
            return True
        if waiter.abort in done:
            return False
        if waiter.pause is not None and waiter.pause in done:
            return None
        if (
            waiter.progress is not None
            and waiter.pause_progress is not None
            and waiter.progress in done
        ):
            if pause_done.is_set():
                return None
            # The pause spans several writes that are still advancing. Give the
            # whole pause another full budget before treating queue pressure as
            # a stalled client.
            waiter.progress = _follow_progress(
                waiter.pause_progress,
                waiter.progress,
                waiter.pending,
            )
            continue
        if not done:
            # The pause stopped making progress; start the normal slot timeout
            # now so a stalled pause cannot pin the inference lock.
            return None


async def _wait_for_output_capacity(
    waiter: _OutputSlotWaiter,
    pause_done: asyncio.Event,
    timeout: float,
) -> bool:
    """Wait for a slot, renewing the timeout while output writes keep progressing."""
    slot_tasks: set[_OutputWaitTask] = {waiter.acquire, waiter.abort}
    if waiter.pause is not None and not pause_done.is_set():
        slot_tasks.add(waiter.pause)
    if waiter.progress is not None:
        # Post-pause writes still count as progress.
        slot_tasks.add(waiter.progress)
    while True:
        done, _ = await asyncio.wait(
            slot_tasks,
            timeout=timeout,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if waiter.acquire in done:
            return True
        if waiter.abort in done:
            return False
        if waiter.pause is not None and waiter.pause in done:
            # The pause completed during the slot wait; give the slot a fresh
            # timeout before deciding it has remained full.
            slot_tasks.discard(waiter.pause)
            continue
        if waiter.progress is not None and waiter.progress in done:
            slot_tasks.discard(waiter.progress)
            if pause_done.is_set():
                if waiter.pause is not None:
                    slot_tasks.discard(waiter.pause)
                if waiter.pause_progress is not None:
                    # First post-pause PCM write: renew the slot budget.
                    waiter.progress = _follow_progress(
                        waiter.pause_progress,
                        waiter.progress,
                        waiter.pending,
                    )
                    slot_tasks.add(waiter.progress)
                continue
            if waiter.pause_progress is not None:
                # Progress resumed after the pause budget expired; extend it
                # instead of failing before the pause can complete.
                waiter.progress = _follow_progress(
                    waiter.pause_progress,
                    waiter.progress,
                    waiter.pending,
                )
                slot_tasks.add(waiter.progress)
                continue
        if pause_done.is_set() and waiter.pause is not None and waiter.pause in slot_tasks:
            # Pause completion raced with the timeout; renew the slot budget.
            slot_tasks.discard(waiter.pause)
            continue
        if waiter.pause_progress is not None and waiter.pause_progress.is_set():
            # The signal can arrive after wait() timed out but before the pending
            # task is scheduled; renew instead of failing.
            if waiter.progress is not None:
                slot_tasks.discard(waiter.progress)
            waiter.progress = _follow_progress(
                waiter.pause_progress,
                waiter.progress,
                waiter.pending,
            )
            slot_tasks.add(waiter.progress)
            continue
        raise _OutputBackpressureError("TTS output queue remained full past the write timeout")


async def _acquire_output_slot(
    output_slots: asyncio.Semaphore,
    abort: asyncio.Event,
    pause_done: asyncio.Event,
    timeout: float,
    pause_progress: asyncio.Event | None = None,
) -> bool:
    """Acquire one slot, excluding a pending leading pause from the timeout."""
    if abort.is_set():
        return False
    if not output_slots.locked():
        await output_slots.acquire()
        return True
    acquire_task = asyncio.ensure_future(output_slots.acquire())
    abort_task = asyncio.ensure_future(abort.wait())
    pending_tasks: set[_OutputWaitTask] = {acquire_task, abort_task}
    waiter = _OutputSlotWaiter(
        acquire=acquire_task,
        abort=abort_task,
        pending=pending_tasks,
        pause_progress=pause_progress,
    )
    try:
        if pause_progress is not None:
            # Watch writes during and after the pause.
            waiter.progress = asyncio.ensure_future(pause_progress.wait())
            pending_tasks.add(waiter.progress)
        if not pause_done.is_set():
            waiter.pause = asyncio.ensure_future(pause_done.wait())
            pending_tasks.add(waiter.pause)
            acquired = await _wait_for_pause_completion(waiter, pause_done, timeout)
            if acquired is not None:
                return acquired
        return await _wait_for_output_capacity(waiter, pause_done, timeout)
    finally:
        for task in pending_tasks:
            if not task.done():
                task.cancel()


def _has_speakable_text(text: str) -> bool:
    """Return whether text contains any letter or digit for the engine to speak."""
    return any(char.isalnum() for char in text)


def _audio_to_pcm_bytes(audio: np.ndarray) -> bytes:
    """Convert arbitrary numeric audio safely into clipped little-endian PCM16."""
    samples = np.asarray(audio, dtype=np.float32).ravel()
    if not samples.size:
        return b""
    # Copy once: the remaining conversion is in place and must not touch engine memory.
    normalized = np.nan_to_num(samples, copy=True, nan=0.0, posinf=1.0, neginf=-1.0)
    np.clip(normalized, -1.0, 1.0, out=normalized)
    normalized *= 32767.0
    return normalized.astype("<i2").tobytes()


_SENTENCE_END_CHARS = frozenset(".!?…")
_CLAUSE_END_CHARS = frozenset(",;:\u2013\u2014-")
_LINE_BREAK_CHARS = frozenset("\n")
_CARRIAGE_RETURN = "\r"
# CR also ends a line; quote lookahead must not cross it.
_QUOTE_LINE_BREAK_CHARS = _LINE_BREAK_CHARS | frozenset(_CARRIAGE_RETURN)
# Union used to keep an incremental scan from resuming inside one delimiter run.
_ALL_DELIMITER_CHARS = _SENTENCE_END_CHARS | _CLAUSE_END_CHARS | _LINE_BREAK_CHARS
# Subset of the delimiters above that also separate digits: "33,8", "1.000", "10:30".
_NUMERIC_SEPARATOR_CHARS = frozenset(",.:\u2013\u2014-")
# Subset of the delimiters above that also joins one token: "Wi-Fi", "e-mail", "TP-HCM".
_TOKEN_JOINING_CHARS = frozenset("\u2013\u2014-")
# Administrative prefix abbreviations whose periods precede a proper noun or number:
# "TP. HCM", "Q. 1". Aligned with zerotts.text_norm.vi_normalizer._PREFIX_ABBR.
_PREFIX_ABBR = frozenset({"TP", "Q", "P", "H", "TX", "TT", "KP"})
# Wrapper characters. ASCII quotes are ambiguous; the rest only close.
_ASCII_DOUBLE_QUOTE = '"'
_ASCII_SINGLE_QUOTE = "'"
_CURLY_DOUBLE_CLOSE = "\u201d"
_CURLY_SINGLE_CLOSE = "\u2019"
_OPEN_BRACKET_CHARS = frozenset("([{\u00ab")
_CLOSE_BRACKET_CHARS = frozenset(")]}\u00bb")
_AMBIGUOUS_WRAPPER_CHARS = frozenset((_ASCII_DOUBLE_QUOTE, _ASCII_SINGLE_QUOTE))
_TRAILING_WRAPPER_CHARS = "".join(
    sorted(
        _AMBIGUOUS_WRAPPER_CHARS
        | _CLOSE_BRACKET_CHARS
        | frozenset((_CURLY_DOUBLE_CLOSE, _CURLY_SINGLE_CLOSE))
    )
)
_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}", "\u00ab": "\u00bb"}
_BRACKET_CLOSERS = {closer: opener for opener, closer in _BRACKET_PAIRS.items()}
_CURLY_QUOTE_PAIRS = {"\u201c": "\u201d", "\u2018": "\u2019"}
_CURLY_QUOTE_CLOSERS = {closer: opener for opener, closer in _CURLY_QUOTE_PAIRS.items()}
# Characters that may immediately precede an opening quotation mark.
_QUOTE_OPENER_PRECEDERS = _OPEN_BRACKET_CHARS | _SENTENCE_END_CHARS | frozenset(":;,\u2013\u2014-")
# Shortest clause a punctuation boundary may produce, and shortest standalone final tail.
_MIN_CLAUSE_CHARS = 15
# Bound wrapper tracking so one unmatched opener cannot keep rescanning the
# stream or hold every later sentence. A wrapper open across more text than
# this is treated as stray rather than waiting for a closer that may never come.
_WRAPPER_TRACK_MAX_CHARS = 1024


def _is_combining_mark(char: str) -> bool:
    """Return whether a character is an attached combining mark."""
    return unicodedata.category(char).startswith("M")


def _adjacent_base_char(text: str, index: int, step: int) -> str:
    """Return the base character beside an index, skipping attached combining marks."""
    while 0 <= index < len(text) and _is_combining_mark(text[index]):
        index += step
    return text[index] if 0 <= index < len(text) else ""


def _is_word_internal_apostrophe(text: str, index: int) -> bool:
    """Return whether a single quote joins a letter or digit to a following letter."""
    if text[index] not in (_ASCII_SINGLE_QUOTE, _CURLY_SINGLE_CLOSE):
        return False
    before = _adjacent_base_char(text, index - 1, -1)
    after = _adjacent_base_char(text, index + 1, 1)
    return (before.isalpha() or before.isdigit()) and after.isalpha()


def _is_decade_shorthand(text: str, index: int) -> bool:
    """Return whether an ASCII quote before digits marks a decade such as '90s."""
    if text[index] != _ASCII_SINGLE_QUOTE:
        return False
    digit_start = index + 1
    pos = digit_start
    while pos < len(text) and text[pos].isdigit():
        pos += 1
    if pos == digit_start or pos >= len(text) or text[pos] not in "sS":
        return False
    return pos + 1 >= len(text) or not text[pos + 1].isalpha()


def _decade_quote_continues_text(text: str, index: int, context: str = "") -> bool:
    """Return whether a decade mark follows a word instead of starting a quotation.

    ``Nhạc '90s`` uses the apostrophe inside running text, so it cannot open a
    wrapper. At a clause or buffer start the same mark may instead be the
    opening quote of a quoted decade, which must stay pending until a later
    closer proves the role. ``context`` is the text immediately before a
    truncated scan window, so the decision survives a window cut.
    """
    pos = index - 1
    while pos >= 0 and text[pos].isspace():
        pos -= 1
    if pos >= 0 and (base := _adjacent_base_char(text, pos, -1)):
        return base.isalnum()
        # The window starts inside a decomposed word, so the base character
        # immediately before it lives in the retained context.
    pos = len(context) - 1
    while pos >= 0 and context[pos].isspace():
        if context[pos] in _LINE_BREAK_CHARS:
            return False
        pos -= 1
    return False if pos < 0 else _adjacent_base_char(context, pos, -1).isalnum()


def _quote_run_end(text: str, index: int) -> int:
    """Return the end of a contiguous run of ambiguous straight quotes."""
    end = index
    while end < len(text) and text[end] in _AMBIGUOUS_WRAPPER_CHARS:
        end += 1
    return end


def _quote_starts_word(text: str, index: int) -> bool:
    """Return whether an ambiguous quote run opens a word rather than closing one."""
    next_char = _adjacent_base_char(text, _quote_run_end(text, index), 1)
    if not (next_char.isalnum() or next_char in _OPEN_BRACKET_CHARS):
        return False
    if index == 0:
        return True
    before = text[index - 1]
    return before.isspace() or before in _QUOTE_OPENER_PRECEDERS


def _delimiter_pattern(boundary_chars: frozenset[str]) -> str:
    """Match a run of boundary characters and the whitespace that follows it."""
    char_class = re.escape("".join(sorted(boundary_chars)))
    return rf"([{char_class}]+)(\s*)"


_PARAGRAPH_DELIM_RE = re.compile(_delimiter_pattern(_LINE_BREAK_CHARS))
_SENTENCE_DELIM_RE = re.compile(_delimiter_pattern(_SENTENCE_END_CHARS))
_CLAUSE_DELIM_RE = re.compile(_delimiter_pattern(_CLAUSE_END_CHARS))
_LEADING_LINE_BREAK_RE = re.compile(r"\s*\n")


def _is_numeric_separator(text: str, start: int, end: int) -> bool:
    """Return whether one delimiter sits between the digits of a single number."""
    if start == 0 or not text[start - 1].isdigit():
        return False
    # A delimiter closing the buffer may still be waiting for the rest of its number.
    return end >= len(text) or text[end].isdigit()


def _is_token_joining_dash(text: str, start: int, trailing_space: str) -> bool:
    """Return whether one dash joins a hyphenated token instead of ending a clause.

    A spaced dash ("Sài Gòn - Hà Nội") separates clauses, while an unspaced dash
    ("Wi-Fi") belongs to the token. The delimiter pattern consumes trailing
    whitespace greedily, so an empty ``trailing_space`` means the dash is either
    followed by a word or is still waiting for the rest of its token.
    """
    return not trailing_space and start > 0 and not text[start - 1].isspace()


def _is_abbreviation_token(token: str) -> bool:
    """Return whether a letter token has the shape of an uppercase abbreviation component."""
    return bool(token) and len(token) <= 4 and token.isupper()


def _is_letter_joining_period(text: str, start: int, end: int) -> bool:
    """Return whether one period sits inside an uppercase dotted abbreviation or waits for one.

    Periods between adjacent letters join dotted abbreviations such as "TP.HCM"
    or "U.S.A", aligned with zerotts uppercase abbreviation rules. Ordinary
    adjacent letters, such as between sentences in "Chào.Bạn khỏe.", remain
    sentence boundaries. A trailing period immediately following an abbreviation
    token is kept buffered until subsequent chunks clarify whether it joins an
    abbreviation.
    """
    if start == 0 or not text[start - 1].isalnum():
        return False
    idx = start - 1
    while idx >= 0 and text[idx].isalnum():
        idx -= 1
    prev_token = text[idx + 1 : start]
    if end >= len(text):
        return _is_abbreviation_token(prev_token)
    if not text[end].isalnum():
        return False
    idx2 = end
    while idx2 < len(text) and text[idx2].isalnum():
        idx2 += 1
    next_token = text[end:idx2]
    return _is_abbreviation_token(prev_token) and _is_abbreviation_token(next_token)


def _is_prefix_abbrev_period(text: str, start: int, end: int) -> bool:
    """Return whether one period follows a prefix abbreviation before a proper noun or number."""
    if start == 0 or not text[start - 1].isalnum():
        return False
    idx = start - 1
    while idx >= 0 and text[idx].isalnum():
        idx -= 1
    if idx >= 0 and text[idx] in (".", "_"):
        return False
    if text[idx + 1 : start] not in _PREFIX_ABBR:
        return False
    rest = text[end:].lstrip()
    return not rest or rest[0].isdigit() or rest[0].isupper()


def _is_intra_token_separator(text: str, match: re.Match[str]) -> bool:
    """Return whether a delimiter sits inside one token instead of ending a clause."""
    delimiter = match.group(1)
    if len(delimiter) != 1:
        return False
    start, end = match.start(1), match.end(1)
    if delimiter in _NUMERIC_SEPARATOR_CHARS and _is_numeric_separator(text, start, end):
        return True
    if delimiter == "." and (
        _is_letter_joining_period(text, start, end) or _is_prefix_abbrev_period(text, start, end)
    ):
        return True
    return delimiter in _TOKEN_JOINING_CHARS and _is_token_joining_dash(text, start, match.group(2))


def _silence_pcm(milliseconds: int, sample_rate: int) -> bytes:
    """Build little-endian PCM16 silence of the requested duration."""
    if milliseconds < 0:
        raise ValueError("Silence duration must not be negative")
    samples = round(sample_rate * milliseconds / 1000)
    return bytes(samples * TtsAudio.SAMPLE_WIDTH * TtsAudio.SAMPLE_CHANNELS)


_BoundaryKind = Literal["paragraph", "sentence", "clause", "none"]
_BOUNDARY_STRENGTH: dict[_BoundaryKind, int] = {
    "none": 0,
    "clause": 1,
    "sentence": 2,
    "paragraph": 3,
}


@dataclass(frozen=True)
class _PendingPause:
    """Pause owed before the next speakable segment and its boundary kind."""

    pcm: bytes = b""
    kind: _BoundaryKind = "none"


_EMPTY_PENDING_PAUSE = _PendingPause()


def _boundary_kind(text: str, separator: str = "") -> _BoundaryKind:
    """Classify the punctuation that a synthesized segment ends on."""
    if any(char in separator for char in _LINE_BREAK_CHARS):
        return "paragraph"
    end = len(text)
    while end and text[end - 1].isspace():
        end -= 1
    while end and text[end - 1] in _TRAILING_WRAPPER_CHARS:
        end -= 1
        while end and text[end - 1].isspace():
            end -= 1
    if not end:
        return "none"
    last_char = text[end - 1]
    if last_char in _SENTENCE_END_CHARS:
        return "sentence"
    return "clause" if last_char in _CLAUSE_END_CHARS else "none"


def _starts_with_line_break(text: str) -> bool:
    """Return whether leading whitespace is followed by an LF paragraph break."""
    return _LEADING_LINE_BREAK_RE.match(text) is not None


def _measurement_quote_stays_open(text: str, index: int) -> bool:
    """Return whether a quote after a digit may still mark a measurement.

    An inches mark looks like a closing quote, so it is only treated as the
    wrapper's closer once the surrounding text shows no later closer before the
    sentence ends. A buffer that ends before either appears stays ambiguous.
    """
    before = _adjacent_base_char(text, index - 1, -1)
    if not before.isdigit():
        return False
    quote = text[index]
    boundary: int | None = next(
        (
            match.start()
            for match in _SENTENCE_DELIM_RE.finditer(text, index + 1)
            if not _is_intra_token_separator(text, match)
        ),
        None,
    )
    end = len(text) if boundary is None else boundary
    pos = index + 1
    while pos < end:
        current = text[pos]
        if current in _QUOTE_LINE_BREAK_CHARS:
            return False
        if current == quote:
            if _is_word_internal_apostrophe(text, pos):
                pos += 1
                continue
            if quote == _ASCII_SINGLE_QUOTE and _is_decade_shorthand(text, pos):
                pos += 1
                continue
            # A later closer confirms the measurement mark. A later opener
            # means the current quote really closed the wrapper.
            return not _quote_starts_word(text, pos)
        pos += 1
    # Without a sentence boundary, more text may still confirm the mark.
    return boundary is None


def _unclosed_wrapper_starts(text: str, context: str = "") -> list[int]:
    """Return opening positions of wrappers that later text has not closed.

    ``context`` is the text immediately preceding a truncated tracking window.
    It is only consulted for a leading decade mark, so the wrapper scan itself
    stays bounded.
    """
    stack: list[tuple[str, int]] = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in _OPEN_BRACKET_CHARS:
            stack.append((char, index))
        elif char in _BRACKET_CLOSERS:
            opener = _BRACKET_CLOSERS[char]
            if stack and stack[-1][0] == opener:
                stack.pop()
        elif char in _CURLY_QUOTE_PAIRS:
            stack.append((char, index))
        elif char in _CURLY_QUOTE_CLOSERS:
            if not _is_word_internal_apostrophe(text, index):
                opener = _CURLY_QUOTE_CLOSERS[char]
                if stack and stack[-1][0] == opener:
                    stack.pop()
        elif char in _AMBIGUOUS_WRAPPER_CHARS:
            run_end = _quote_run_end(text, index)
            opens_word = _quote_starts_word(text, index)
            for pos in range(index, run_end):
                current = text[pos]
                if _is_word_internal_apostrophe(text, pos):
                    continue
                if (
                    current == _ASCII_SINGLE_QUOTE
                    and _is_decade_shorthand(text, pos)
                    and _decade_quote_continues_text(text, pos, context)
                ):
                    # A decade or measurement mark, not an opening quotation.
                    continue
                if opens_word and pos == run_end - 1:
                    # The final quote of a run that opens the next word starts
                    # the new wrapper, even when it matches an open one.
                    stack.append((current, pos))
                elif (
                    stack
                    and stack[-1][0] == current
                    and not _measurement_quote_stays_open(text, pos)
                ):
                    stack.pop()
                elif opens_word:
                    # Earlier quotes in an opening run nest before the final one.
                    stack.append((current, pos))
            index = run_end
            continue
        index += 1
    return [pos for _, pos in stack]


def _trailing_quote_attachment(text: str, run_start: int, run_end: int, context: str = "") -> int:
    """Return how many leading quotes of an opening run still close wrappers.

    ``context`` is the bounded text immediately preceding ``text``. Only the last
    tracking window before the run is scanned, so repeated measurement quotes
    cannot make prefix analysis quadratic.
    """
    if run_end - run_start <= 1:
        return 0
    prefix = context + text[:run_start]
    prefix_context, window = _window_with_context(prefix, _WRAPPER_TRACK_MAX_CHARS + 1)
    starts = _unclosed_wrapper_starts(window, prefix_context)
    stack = [
        window[position]
        for position in starts
        if len(window) - position <= _WRAPPER_TRACK_MAX_CHARS
    ]
    attached = 0
    # The final quote opens the next word, while earlier quotes may be closers.
    for position in range(run_start, run_end - 1):
        quote = text[position]
        if stack and stack[-1] == quote and not _measurement_quote_stays_open(text, position):
            stack.pop()
            attached += 1
            continue
        break
    return attached


def _window_with_context(text: str, limit: int) -> tuple[str, str]:
    """Return a trailing window and the word immediately before it.

    The preceding word is kept separate so decade classification can see it
    without adding it to the wrapper scan window.
    """
    if len(text) <= limit:
        return "", text
    start = len(text) - limit
    context_start = start
    while (
        context_start > 0
        and text[context_start - 1].isspace()
        and text[context_start - 1] not in _LINE_BREAK_CHARS
    ):
        context_start -= 1
    while context_start > 0 and (
        text[context_start - 1].isalnum() or _is_combining_mark(text[context_start - 1])
    ):
        context_start -= 1
    return text[context_start:start], text[start:]


class _WrapperTracker:
    """Own the single retained wrapper/quote context used by streaming boundaries."""

    def __init__(self, max_chars: int | None = None) -> None:
        """Initialize an empty tracker with a bounded retention window."""
        self._max_chars = _WRAPPER_TRACK_MAX_CHARS if max_chars is None else max_chars
        self._retained = ""

    def reset(self) -> None:
        """Drop all retained wrapper context."""
        self._retained = ""

    @property
    def retained(self) -> str:
        """Return the bounded text retained from emitted segments."""
        return self._retained

    @property
    def max_chars(self) -> int:
        """Return the maximum number of retained wrapper characters."""
        return self._max_chars

    def is_open(self, buffer: str) -> bool:
        """Return whether the buffered text still leaves a tracked wrapper open."""
        limit = self._max_chars + 1
        if len(buffer) >= limit:
            context, tracked = _window_with_context(buffer, limit)
        else:
            context, tracked = _window_with_context(self._retained + buffer, limit)
        # A wrapper cannot span a paragraph break, and a stray opener before one
        # must not keep holding sentences in later paragraphs.
        last_break = tracked.rfind("\n")
        if last_break >= 0:
            tracked = tracked[last_break + 1 :]
            context = ""
        starts = _unclosed_wrapper_starts(tracked, context)
        # Openers expire individually: an opener past the cap no longer holds a
        # sentence, but a later opener still within it must keep waiting.
        return any(len(tracked) - opener <= self._max_chars for opener in starts)

    def commit(self, wrapper_open: bool, emitted: list[tuple[str, str]]) -> None:
        """Retain emitted text while an opening wrapper still awaits its closer."""
        if not wrapper_open:
            self._retained = ""
            return
        emitted_text = "".join(f"{text}{separator}" for text, separator in emitted)
        window_limit = self._max_chars + 1
        last_break = emitted_text.rfind("\n")
        if last_break >= 0:
            combined = emitted_text[last_break + 1 :]
        else:
            # Only the final window can contain an opener that is still in
            # budget, so do not repeatedly rescan a long emitted prefix.
            combined = self._retained + emitted_text[-window_limit:]
        context, window = _window_with_context(combined, window_limit)
        starts = _unclosed_wrapper_starts(window, context)
        opener = next(
            (start for start in starts if len(window) - start <= self._max_chars),
            None,
        )
        if opener is not None:
            # Completed sentences before the outstanding opener cannot affect a
            # later boundary decision or count against the tracking cap.
            self._retained = window[opener:]
        elif len(combined) > self._max_chars:
            # Every opener has expired: keep only recent context for a buffered one.
            self._retained = combined[-self._max_chars :]
        else:
            self._retained = combined


def _tail_is_settled(
    text: str,
    separator: str = "",
    *,
    unclosed_wrapper: bool,
) -> bool:
    """Return whether later text cannot change the final token's classification."""
    stripped = text.rstrip()
    if not stripped:
        return False
    if any(char in _LINE_BREAK_CHARS for char in separator):
        # A line break is a hard boundary.
        return True
    if unclosed_wrapper:
        # The final sentence stays open until every wrapper it started closes.
        return False
    if stripped[-1] in _AMBIGUOUS_WRAPPER_CHARS:
        # A buffer-final straight quote may still open the next word; whitespace
        # after it already rules that out, so the quote is a settled closer.
        return bool(separator)
    last = stripped[-1]
    if last not in _ALL_DELIMITER_CHARS:
        return True
    index = len(stripped) - 1
    while index >= 0 and stripped[index] in _ALL_DELIMITER_CHARS:
        index -= 1
    token_end = index + 1
    while index >= 0 and stripped[index].isalnum():
        index -= 1
    token = stripped[index + 1 : token_end]
    trailing_delimiters = len(stripped) - token_end
    if (
        last in _NUMERIC_SEPARATOR_CHARS
        and token.isdigit()
        and not separator
        and trailing_delimiters == 1
    ):
        # Without following whitespace, one separator may still join a later
        # digit into a number. A run such as "42..." is already a sentence end.
        return False
    if last == "." and trailing_delimiters == 1 and _is_abbreviation_token(token) and not separator:
        # Without following whitespace, a later uppercase token may still make
        # this single period an abbreviation. A run such as "OK..." is settled.
        return False
    if last not in _TOKEN_JOINING_CHARS or not token or bool(separator):
        # A later chunk may still attach the closer of an opening wrapper.
        return not unclosed_wrapper
    return False


class StreamClauseDetector:
    """Incremental text boundary detector for real-time TTS synthesis.

    Yields chunks incrementally at configured paragraph, sentence, and clause boundaries.
    Unpunctuated text remains intact until the stream finishes so synthesis does not
    sound clipped.
    """

    def __init__(
        self,
        min_clause_chars: int = _MIN_CLAUSE_CHARS,
        split_clauses: bool = True,
    ) -> None:
        """Initialize the minimum length for a clause-level punctuation boundary."""
        self.min_clause_chars = min_clause_chars
        self.split_clauses = split_clauses
        self.buffer = ""
        # Whitespace discarded after the most recent boundary, kept so a merged
        # final tail can be restored without rewriting the requested text.
        self.trailing_separator = ""
        # Delimiter matches before this offset were settled by earlier scans and cannot
        # change when more text arrives, so each streaming chunk only rescans the tail.
        self._scan_offset = 0
        # Single owner of the retained emitted text and quote/wrapper state
        # that can span sentence boundaries.
        self._wrapper = _WrapperTracker()

    def add_chunk_with_separators(self, text: str) -> list[tuple[str, str]]:
        """Buffer streaming text and emit segments whose boundary is settled.

        The buffer is re-split with the same algorithm as batch synthesis. Only
        an ambiguous final token is held back until more text or the final flush
        resolves it.
        """
        self.buffer += text
        pending = self.buffer
        pairs, remainder = self._split()
        if not pairs:
            return []
        wrapper_open = self._wrapper.is_open(pending)
        last_text, last_separator = pairs[-1]
        hold_last = not remainder.strip() and not _tail_is_settled(
            last_text, last_separator, unclosed_wrapper=wrapper_open
        )
        emitted = pairs[:-1] if hold_last else pairs
        self._wrapper.commit(wrapper_open, emitted)
        if hold_last:
            # Hold a final ambiguous token until the next chunk can classify it.
            self.buffer = f"{last_text}{last_separator}{remainder}"
            self._scan_offset = 0
            return emitted
        self.buffer = remainder
        return pairs

    def add_chunk(self, text: str) -> Iterable[str]:
        """Buffer incoming streaming text and yield synthesis-ready clauses."""
        return (clause for clause, _ in self.add_chunk_with_separators(text))

    def finish(self) -> str:
        """Flush all remaining text at stream end."""
        text = self.buffer.strip()
        self.buffer = ""
        self._scan_offset = 0
        self._wrapper.reset()
        return text

    @staticmethod
    def _merge_final_tail(
        pairs: list[tuple[str, str]],
        remainder: str,
        min_clause_chars: int,
    ) -> list[tuple[str, str]]:
        """Append a final remainder or re-attach a short tail to the last clause."""
        if (
            not pairs
            or len(remainder) >= min_clause_chars
            or _boundary_kind(pairs[-1][0], pairs[-1][1]) in ("paragraph", "sentence")
        ):
            pairs.append((remainder, ""))
            return pairs
        # Re-attach a short tail using the separator the boundary discarded, so the
        # engine receives the requested text rather than a reconstruction of it.
        last_clause, last_sep = pairs[-1]
        pairs[-1] = (f"{last_clause}{last_sep}{remainder}", "")
        return pairs

    def finish_with_separators(self) -> list[tuple[str, str]]:
        """Split every remaining segment and flush the final remainder."""
        pairs, remainder = self._split()
        self.buffer = ""
        self._scan_offset = 0
        self._wrapper.reset()
        if not remainder.strip():
            return pairs
        return self._merge_final_tail(pairs, remainder.strip(), self.min_clause_chars)

    @staticmethod
    def split_clause_text_with_separators(
        text: str, split_clauses: bool = True
    ) -> list[tuple[str, str]]:
        """Split a static block into clauses and trailing separators."""
        trimmed = text.strip()
        if not trimmed:
            return []
        detector = StreamClauseDetector(split_clauses=split_clauses)
        detector.buffer = trimmed
        pairs, remainder = detector._split()
        if not remainder.strip():
            return pairs
        return detector._merge_final_tail(pairs, remainder.strip(), detector.min_clause_chars)

    @staticmethod
    def split_clause_text(text: str, split_clauses: bool = True) -> list[str]:
        """Split a static block only at configured text boundaries."""
        return [
            clause
            for clause, _ in StreamClauseDetector.split_clause_text_with_separators(
                text, split_clauses=split_clauses
            )
        ]

    def _split(self) -> tuple[list[tuple[str, str]], str]:
        """Split the buffered text into completed pairs and the remaining tail."""
        pairs: list[tuple[str, str]] = []
        # Wrapper context from earlier emitted segments still applies to the first
        # boundary, and each committed piece extends it for later boundaries.
        context = self._wrapper.retained
        limit = self._wrapper.max_chars + 1
        while self.buffer:
            match = self._find_natural_boundary()
            if match is None:
                break
            end_pos = self._resolve_boundary(match, context)
            piece = self.buffer[:end_pos]
            pair = self._commit_boundary(self.buffer, end_pos)
            if pair is not None:
                pairs.append(pair)
            last_break = piece.rfind("\n")
            context = piece[last_break + 1 :] if last_break >= 0 else (context + piece)[-limit:]
        return pairs, self.buffer

    def _resolve_boundary(self, match: re.Match[str], context: str = "") -> int:
        """Resolve closing wrappers at one boundary."""
        if any(char in _LINE_BREAK_CHARS for char in match.group(1)):
            return match.end()
        # Keep closing wrappers with the preceding sentence.
        return self._scan_trailing_wrappers(self.buffer, match.end(1), match.end(), context)

    def _scan_trailing_wrappers(
        self,
        window: str,
        delimiter_end: int,
        base_end: int,
        context: str = "",
    ) -> int:
        """Return the boundary extended across any closing wrappers that follow it."""
        wrapper_end = delimiter_end
        scan_pos = delimiter_end
        while scan_pos < len(window):
            char = window[scan_pos]
            if char.isspace() and char not in _QUOTE_LINE_BREAK_CHARS:
                scan_pos += 1
                continue
            if char not in _TRAILING_WRAPPER_CHARS:
                break
            if char in _AMBIGUOUS_WRAPPER_CHARS:
                run_end = _quote_run_end(window, scan_pos)
                if _quote_starts_word(window, scan_pos):
                    # Keep only the run's closing prefix with the current sentence;
                    # the remaining quote opens the next word.
                    attached = _trailing_quote_attachment(window, scan_pos, run_end, context)
                    scan_pos += attached
                    wrapper_end = scan_pos
                    break
                # A closing run belongs entirely to the preceding sentence.
                scan_pos = run_end
                wrapper_end = scan_pos
                continue
            scan_pos += 1
            wrapper_end = scan_pos
        if wrapper_end == delimiter_end:
            return base_end
        end_pos = wrapper_end
        while end_pos < len(window) and window[end_pos].isspace():
            end_pos += 1
        return end_pos

    def _commit_boundary(
        self,
        window: str,
        end_pos: int,
    ) -> tuple[str, str] | None:
        """Commit one boundary and return its stripped text and separator."""
        head = window[:end_pos]
        leading = len(head) - len(head.lstrip())
        piece = head.strip()
        self.buffer = window[end_pos:].lstrip()
        # The remainder is a fresh window, so its first delimiter must be rescanned.
        self._scan_offset = 0
        self.trailing_separator = window[leading + len(piece) : len(window) - len(self.buffer)]
        return (piece, self.trailing_separator) if piece else None

    def _first_text_boundary(self, matches: Iterable[re.Match[str]]) -> re.Match[str] | None:
        """Return the earliest delimiter that ends a clause rather than joining a token."""
        return next(
            (match for match in matches if not _is_intra_token_separator(self.buffer, match)),
            None,
        )

    def _resume_offset(self, *match_groups: Sequence[re.Match[str]]) -> int:
        """Return the first position whose boundary decision may still change.

        Every delimiter with an older sibling has fixed context: a token scan that
        follows it stops at that sibling. Only the last candidate of each pattern can
        be waiting at the end of the buffer for more text, so scanning resumes there.
        The offset is widened to the start of its delimiter run because a run split
        by the resume point would be classified one character at a time.
        """
        last_starts = [matches[-1].start() for matches in match_groups if matches]
        offset = min(last_starts, default=len(self.buffer))
        while offset > 0 and self.buffer[offset - 1] in _ALL_DELIMITER_CHARS:
            offset -= 1
        return offset

    def _find_natural_boundary(self) -> re.Match[str] | None:
        """Find the earliest paragraph, sentence, or sufficiently long clause delimiter."""
        paragraph_matches = list(_PARAGRAPH_DELIM_RE.finditer(self.buffer, self._scan_offset))
        sentence_matches = list(_SENTENCE_DELIM_RE.finditer(self.buffer, self._scan_offset))
        clause_matches = (
            list(_CLAUSE_DELIM_RE.finditer(self.buffer, self._scan_offset))
            if self.split_clauses
            else []
        )
        clause_candidates = [
            match for match in clause_matches if match.end() >= self.min_clause_chars
        ]
        # A trailing short clause can still grow to the minimum as its trailing
        # whitespace arrives, so it stays resumable without being a boundary yet.
        clause_resume = [
            match
            for match in clause_matches
            if match.end() >= self.min_clause_chars or match.end() == len(self.buffer)
        ]
        self._scan_offset = self._resume_offset(
            paragraph_matches,
            sentence_matches,
            clause_resume,
        )
        if candidates := [
            match
            for match in (
                self._first_text_boundary(paragraph_matches),
                self._first_text_boundary(sentence_matches),
                self._first_text_boundary(clause_candidates),
            )
            if match is not None
        ]:
            return min(candidates, key=lambda match: match.start())
        return None


class _StreamPhase(Enum):
    """Single authoritative lifecycle phase for a streaming synthesis connection."""

    IDLE = auto()
    STREAMING = auto()
    STOPPING = auto()
    TERMINAL = auto()


class TTSEventHandler(SafeAsyncEventHandler):
    """Handle bounded one-shot and streaming synthesis using a shared engine."""

    def __init__(
        self,
        tts: TTSEngine,
        wyoming_info_event: Event,
        inference_lock: asyncio.Lock,
        result_cache: ResultCache,
        max_text_chars: int,
        queue_timeout: float,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        *,
        event_timeout: float = Timeout.EVENT,
        write_timeout: float = Timeout.WRITE,
        sentence_silence_ms: int = TtsSilenceMs.SENTENCE,
        clause_silence_ms: int = TtsSilenceMs.CLAUSE,
        paragraph_silence_ms: int = TtsSilenceMs.PARAGRAPH,
        inference_executor: Executor | None = None,
        voice_usage_store: RecentVoiceStore | None = None,
        cache_namespace: bytes = b"",
        max_request_seconds: float = DEFAULT_MAX_TTS_STREAM_SECONDS,
    ) -> None:
        """Initialize per-connection state around the shared TTS engine."""
        super().__init__(
            reader,
            writer,
            event_timeout=event_timeout,
            write_timeout=write_timeout,
        )
        self.tts = tts
        self.inference_executor = inference_executor
        self.wyoming_info_event = wyoming_info_event
        self.inference_lock = inference_lock
        self.result_cache = result_cache
        self.voice_usage_store = voice_usage_store
        self.cache_namespace = cache_namespace
        self.max_text_chars = max_text_chars
        self.max_request_seconds = max_request_seconds
        self.queue_timeout = queue_timeout
        self.sample_rate = get_tts_sample_rate(tts)
        self.sentence_silence_ms = sentence_silence_ms
        self.clause_silence_ms = clause_silence_ms
        self.paragraph_silence_ms = paragraph_silence_ms
        self.chunks_are_sentences = bool(getattr(tts, "chunks_are_sentences", True))
        self.preset_voices = dict(getattr(tts, "_preset_voices", {}))
        self.default_voice_name = next(iter(self.preset_voices), None)
        self.stream_voice_name: str | None
        # Single source of truth for the streaming lifecycle. ``is_streaming``
        # and ``stream_lifecycle_served`` are derived from this phase; do not
        # add independent booleans with overlapping meaning.
        self._stream_phase = _StreamPhase.IDLE
        self._reset_stream()

    @property
    def is_streaming(self) -> bool:
        """Return whether a streaming request is currently active."""
        return self._stream_phase in (_StreamPhase.STREAMING, _StreamPhase.STOPPING)

    @property
    def stream_lifecycle_served(self) -> bool:
        """Return whether this connection has already completed a stream lifecycle."""
        return self._stream_phase in (_StreamPhase.STOPPING, _StreamPhase.TERMINAL)

    def _begin_stream(self) -> None:
        """Start a fresh streaming lifecycle."""
        self._reset_stream()
        self._stream_phase = _StreamPhase.STREAMING

    def _mark_stream_stopping(self) -> None:
        """Claim the terminal lifecycle while the stop request is processed."""
        self._stream_phase = _StreamPhase.STOPPING

    def _mark_stream_terminal(self) -> None:
        """Mark the lifecycle terminal before writing its final events."""
        self._stream_phase = _StreamPhase.TERMINAL

    def _end_stream(self) -> None:
        """Finish the current lifecycle and reset its per-request state."""
        self._mark_stream_terminal()
        self._reset_stream()

    def _release_stream(self) -> None:
        """Return the connection to idle so a new lifecycle may start."""
        self._stream_phase = _StreamPhase.IDLE
        self._reset_stream()

    async def handle_event(self, event: Event) -> bool:
        """Handle service discovery and one-shot or streaming text requests."""
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            _LOGGER.debug("Sent TTS service information")
            return True

        if SynthesizeStart.is_type(event.type):
            return await self._handle_stream_start(event)

        if SynthesizeChunk.is_type(event.type):
            return await self._handle_stream_chunk(event)

        if SynthesizeStop.is_type(event.type):
            return await self._handle_stream_stop()

        if Synthesize.is_type(event.type):
            if self.is_streaming or self.stream_lifecycle_served:
                # Streaming clients send the complete request for compatibility, either
                # inside the stream or after it. Re-synthesizing it would duplicate the
                # whole reply on a lifecycle that already sent synthesize-stopped.
                return True
            return await self._handle_synthesize(event)

        return True

    async def _handle_synthesize(self, event: Event) -> bool:
        """Validate and execute a one-shot synthesis request."""
        try:
            synthesize = Synthesize.from_event(event)
            if not isinstance(synthesize.text, str):
                raise TypeError("text must be a string")
            voice_name = self._resolve_voice_name(synthesize.voice)
        except KeyError, TypeError, ValueError:
            return await self._fail("Malformed synthesis request", "invalid-request")

        text = synthesize.text.strip()
        if not text:
            return await self._fail("Synthesis text must not be empty", "empty-text")
        if not self._is_supported_text_format(synthesize.text_format):
            return await self._fail(
                "Only plain text synthesis is supported",
                "unsupported-text-format",
            )
        if len(text) > self.max_text_chars:
            return await self._fail(_ERR_TEXT_TOO_LONG, "text-too-long")
        try:
            normalized = self._normalize_for_limit(text, voice_name)
        except Exception:
            _LOGGER.exception("TTS text normalization failed")
            return await self._fail("Speech synthesis failed", "inference-failed")
        if len(normalized) > self.max_text_chars:
            return await self._fail(_ERR_TEXT_TOO_LONG, "text-too-long")

        _LOGGER.info(
            "Starting TTS request: text_chars=%d, voice=%s",
            len(normalized),
            voice_name or "default",
        )
        request_started = perf_counter()
        production = await self._synthesize(normalized, voice_name)
        success = production is not None
        if success:
            await self._record_voice_usage(voice_name)
        audio_seconds = (
            production.total_bytes
            / (self.sample_rate * TtsAudio.SAMPLE_WIDTH * TtsAudio.SAMPLE_CHANNELS)
            if production is not None
            else 0.0
        )
        engine_seconds = production.engine_seconds if production is not None else 0.0
        real_time_factor = engine_seconds / audio_seconds if audio_seconds else 0.0
        _LOGGER.info(
            "Completed TTS request: text_chars=%d voice=%s success=%s audio_seconds=%.3f "
            "engine_ms=%.3f handle_ms=%.3f real_time_factor=%.3f",
            len(normalized),
            voice_name or "default",
            success,
            audio_seconds,
            engine_seconds * 1000,
            (perf_counter() - request_started) * 1000,
            real_time_factor,
        )
        return False

    async def _handle_stream_start(self, event: Event) -> bool:
        """Initialize a Wyoming streaming-text synthesis lifecycle."""
        if self.is_streaming:
            return await self._fail_stream(
                "Synthesis stream already started",
                "invalid-event-order",
            )

        try:
            stream_start = SynthesizeStart.from_event(event)
            voice_name = self._resolve_voice_name(stream_start.voice)
        except KeyError, TypeError, ValueError:
            return await self._fail_stream(
                "Malformed synthesis stream start",
                "invalid-request",
            )
        if not self._is_supported_text_format(stream_start.text_format):
            return await self._fail_stream(
                "Only plain text synthesis is supported",
                "unsupported-text-format",
            )

        self._begin_stream()
        self.stream_started_at = perf_counter()
        self.stream_deadline = self.stream_started_at + self.max_request_seconds
        self.stream_voice_name = voice_name
        await self._record_voice_usage(voice_name)
        _LOGGER.debug(
            "TTS step=text-stream-start voice=%s max_text_chars=%d",
            voice_name or "default",
            self.max_text_chars,
        )
        return True

    async def _record_voice_usage(self, voice_name: str | None) -> None:
        """Persist the requested voice or current engine default off the event loop."""
        if self.voice_usage_store is None:
            return
        selected_voice = voice_name or self.default_voice_name
        if selected_voice is not None:
            await asyncio.to_thread(self.voice_usage_store.record, selected_voice)

    async def _handle_stream_chunk(self, event: Event) -> bool:
        """Buffer arbitrary text fragments and synthesize complete text segments."""
        if not self.is_streaming:
            if self.stream_lifecycle_served:
                # The stream already sent synthesize-stopped; a late chunk must
                # not start a second error/audio lifecycle.
                return True
            return await self._fail_stream(
                "Synthesis chunk received before stream start",
                "invalid-event-order",
            )

        try:
            stream_chunk = SynthesizeChunk.from_event(event)
            if not isinstance(stream_chunk.text, str):
                raise TypeError("text must be a string")
        except KeyError, TypeError, ValueError:
            return await self._fail_stream(
                "Malformed synthesis stream chunk",
                "invalid-request",
            )

        if self._stream_deadline_exceeded():
            return await self._fail_stream(
                "Synthesis stream exceeded the configured request deadline",
                "request-timeout",
            )
        if not stream_chunk.text.strip():
            self.stream_empty_events += 1
            if self.stream_empty_events > RequestLimit.MAX_EMPTY_EVENTS:
                return await self._fail_stream(
                    "Synthesis stream made no progress",
                    "too-many-empty-events",
                )
        else:
            self.stream_empty_events = 0

        self.stream_chunk_count += 1
        raw_stream_chars = self.stream_text_chars + len(stream_chunk.text)
        if raw_stream_chars > self.max_text_chars:
            self.stream_text_chars = raw_stream_chars
            return await self._fail_stream(_ERR_TEXT_TOO_LONG, "text-too-long")
        self.stream_text_chars = raw_stream_chars

        detector = self.sentence_boundary
        buffered_text = bool(detector.buffer.strip())
        clauses = detector.add_chunk_with_separators(stream_chunk.text)
        if (
            self._pending_pause.kind != "none"
            and not buffered_text
            and _starts_with_line_break(stream_chunk.text)
        ):
            # A paragraph break split into a later chunk still separates the segments.
            self._pending_pause = self._pending_pause_for_kind("paragraph")
        if not clauses:
            return True

        try:
            normalized_clauses, normalized_clause_chars = self._prepare_stream_segments(clauses)
        except Exception:
            _LOGGER.exception("TTS stream text normalization failed")
            return await self._fail_stream("Speech synthesis failed", "inference-failed")

        if self.stream_normalized_chars + normalized_clause_chars > self.max_text_chars:
            return await self._fail_stream(_ERR_TEXT_TOO_LONG, "text-too-long")

        self.stream_normalized_chars += normalized_clause_chars
        for normalized_clause, _, separator, boundary_kind in normalized_clauses:
            self.stream_segment_count += 1
            _LOGGER.debug(
                "TTS step=sentence-ready segment=%d text_chars=%d",
                self.stream_segment_count,
                len(normalized_clause),
            )
            production = await self._synthesize_with_pending_pause(
                normalized_clause,
                send_start=not self.stream_audio_started,
                send_stop=False,
                separator=separator,
                boundary_kind=boundary_kind,
            )
            if production is None:
                self._mark_stream_terminal()
                try:
                    await self.write_event(SynthesizeStopped().event())
                finally:
                    self._reset_stream()
                return False
            self.stream_audio_started = True

        return True

    async def _handle_stream_stop(self) -> bool:
        """Synthesize buffered text and terminate the streaming response."""
        if not self.is_streaming:
            if self.stream_lifecycle_served:
                # A duplicate stop after the terminal event is a no-op.
                return True
            return await self._fail_stream(
                "Synthesis stop received before stream start",
                "invalid-event-order",
            )
        if self._stream_deadline_exceeded():
            return await self._fail_stream(
                "Synthesis stream exceeded the configured request deadline",
                "request-timeout",
            )

        stop_started = perf_counter()
        self._mark_stream_stopping()
        clause_pairs = self.sentence_boundary.finish_with_separators()
        _LOGGER.debug(
            "TTS step=text-stream-stop chunks=%d completed_segments=%d final_text_chars=%d",
            self.stream_chunk_count,
            self.stream_segment_count,
            sum(len(clause) for clause, _ in clause_pairs),
        )
        if clause_pairs:
            try:
                normalized_clauses, normalized_clause_chars = self._prepare_stream_segments(
                    clause_pairs
                )
            except Exception:
                _LOGGER.exception("TTS final stream text normalization failed")
                return await self._fail_stream("Speech synthesis failed", "inference-failed")
            if self.stream_normalized_chars + normalized_clause_chars > self.max_text_chars:
                return await self._fail_stream(_ERR_TEXT_TOO_LONG, "text-too-long")
            self.stream_normalized_chars += normalized_clause_chars
            for idx, (normalized_clause, _, separator, boundary_kind) in enumerate(
                normalized_clauses
            ):
                self.stream_segment_count += 1
                is_last_clause = idx == len(clause_pairs) - 1
                _LOGGER.debug(
                    "TTS step=sentence-ready segment=%d text_chars=%d final=%s",
                    self.stream_segment_count,
                    len(normalized_clause),
                    is_last_clause,
                )
                production = await self._synthesize_with_pending_pause(
                    normalized_clause,
                    send_start=not self.stream_audio_started,
                    send_stop=is_last_clause,
                    separator=separator,
                    boundary_kind=boundary_kind,
                )
                if production is None:
                    self._mark_stream_terminal()
                    try:
                        await self.write_event(SynthesizeStopped().event())
                    finally:
                        self._reset_stream()
                    return False
                self.stream_audio_started = True
        elif not self.stream_audio_started:
            return await self._fail_stream("Synthesis text must not be empty", "empty-text")

        if not self.stream_audio_bytes:
            return await self._fail_stream("Speech synthesis failed", "inference-failed")

        if not self.stream_audio_stopped:
            write_started = perf_counter()
            await self.write_event(AudioStop().event())
            self.stream_output_seconds += perf_counter() - write_started
            self.stream_audio_stopped = True

        self._pending_pause = _EMPTY_PENDING_PAUSE
        write_started = perf_counter()
        await self.write_event(SynthesizeStopped().event())
        self.stream_output_seconds += perf_counter() - write_started
        completed_at = perf_counter()
        stream_started = self.stream_started_at or stop_started
        audio_seconds = self.stream_audio_bytes / (
            self.sample_rate * TtsAudio.SAMPLE_WIDTH * TtsAudio.SAMPLE_CHANNELS
        )
        real_time_factor = self.stream_engine_seconds / audio_seconds if audio_seconds else 0.0
        first_audio_ms = (
            (self.stream_first_audio_at - stream_started) * 1000
            if self.stream_first_audio_at is not None
            else 0.0
        )
        _LOGGER.info(
            "Completed streaming TTS request: text_chunks=%d segments=%d text_chars=%d "
            "audio_bytes=%d audio_seconds=%.3f queue_ms=%.3f engine_ms=%.3f "
            "pcm_ms=%.3f output_ms=%.3f receive_ms=%.3f handle_ms=%.3f "
            "first_audio_ms=%.3f total_ms=%.3f real_time_factor=%.3f",
            self.stream_chunk_count,
            self.stream_segment_count,
            self.stream_text_chars,
            self.stream_audio_bytes,
            audio_seconds,
            self.stream_queue_seconds * 1000,
            self.stream_engine_seconds * 1000,
            self.stream_pcm_seconds * 1000,
            self.stream_output_seconds * 1000,
            (stop_started - stream_started) * 1000,
            self.stream_synthesis_seconds * 1000,
            first_audio_ms,
            (completed_at - stream_started) * 1000,
            real_time_factor,
        )
        self._end_stream()
        return True

    @staticmethod
    def _is_supported_text_format(text_format: object) -> bool:
        """Return whether the requested Wyoming text format is supported."""
        return text_format in (None, "text", SynthesizeTextFormat.TEXT)

    def _normalize_for_limit(self, text: str, voice_name: str | None) -> str:
        """Use the selected engine's normalizer when it exposes one."""
        if not text or not isinstance(self.tts, _NormalizedTTSEngine):
            return text
        normalized = self.tts.normalize(text, voice=voice_name)
        if not isinstance(normalized, str):
            raise TypeError("TTS normalizer must return text")
        return normalized

    def _prepare_stream_segments(
        self,
        clauses: Iterable[tuple[str, str]],
    ) -> tuple[list[tuple[str, str, str, _BoundaryKind]], int]:
        """Normalize streamed clauses and classify their original boundary kinds."""
        normalized_clauses: list[tuple[str, str, str, _BoundaryKind]] = [
            (
                self._normalize_for_limit(clause, self.stream_voice_name),
                (self._normalize_for_limit(separator, self.stream_voice_name) if separator else ""),
                separator,
                _boundary_kind(clause, separator),
            )
            for clause, separator in clauses
        ]
        normalized_clause_chars = sum(
            len(clause) + len(normalized_separator)
            for clause, normalized_separator, _, _ in normalized_clauses
        )
        return normalized_clauses, normalized_clause_chars

    def _resolve_voice_name(self, voice: SynthesizeVoice | None) -> str | None:
        """Validate Wyoming voice selectors and resolve a preset voice name."""
        if voice is None:
            return None

        voice_name = voice.name
        if voice_name is not None:
            if not isinstance(voice_name, str):
                raise TypeError("voice name must be text")
            catalog_voice = NGHITTS_VOICES_BY_ID.get(voice_name)
            if catalog_voice is None:
                catalog_voice = ZEROTTS_VOICES_BY_ID.get(voice_name)
            if catalog_voice is not None:
                voice_name = catalog_voice.name
        if voice_name is not None and voice_name not in self.preset_voices:
            raise ValueError(f"Requested TTS voice is unavailable: {voice_name}")

        language = voice.language
        if language is not None and not isinstance(language, str):
            raise TypeError("voice language must be text")
        if language is not None and not is_vietnamese_language(language):
            raise ValueError(f"Requested TTS language is unavailable: {language}")

        speaker = voice.speaker
        if speaker is not None:
            if not isinstance(speaker, str):
                raise TypeError("voice speaker must be text")
            raise ValueError("This TTS service does not expose selectable speakers")
        return voice_name

    def _silence_pcm(self, base_ms: int) -> bytes:
        """Draw one pause of the configured length as PCM silence."""
        return _silence_pcm(base_ms, self.sample_rate)

    def _pending_pause_for_kind(self, kind: _BoundaryKind) -> _PendingPause:
        """Build the pause and tracked boundary for a completed segment."""
        if kind == "paragraph":
            return _PendingPause(self._silence_pcm(self.paragraph_silence_ms), "paragraph")
        if kind == "clause":
            return _PendingPause(self._silence_pcm(self.clause_silence_ms), "clause")
        return _PendingPause(self._silence_pcm(self.sentence_silence_ms), "sentence")

    def _boundary_silence_pcm(self, text: str, separator: str = "") -> bytes:
        """Return padding for a completed segment when another segment follows."""
        return self._pending_pause_for_kind(_boundary_kind(text, separator)).pcm

    def _take_pending_pause(self) -> _PendingPause:
        """Return and clear the pause owed before the next speakable segment."""
        pause = self._pending_pause
        self._pending_pause = _EMPTY_PENDING_PAUSE
        return pause

    def _update_pending_pause(
        self,
        previous: _PendingPause,
        kind: _BoundaryKind,
        audio_bytes: int,
    ) -> None:
        """Keep a pause only while a later segment may still produce audio."""
        if not self.chunks_are_sentences:
            self._pending_pause = _EMPTY_PENDING_PAUSE
            return
        if not audio_bytes:
            # An empty segment cannot speak the pause it consumed. Keep the strongest
            # boundary seen so far, but never create a leading pause from nothing.
            if previous.kind == "none":
                self._pending_pause = previous
                return
            strongest = (
                kind
                if _BOUNDARY_STRENGTH[kind] > _BOUNDARY_STRENGTH[previous.kind]
                else previous.kind
            )
            self._pending_pause = self._pending_pause_for_kind(strongest)
            return
        self._pending_pause = self._pending_pause_for_kind(kind)

    async def _synthesize_with_pending_pause(
        self,
        text: str,
        *,
        send_start: bool,
        send_stop: bool,
        separator: str,
        boundary_kind: _BoundaryKind,
    ) -> _TTSProduction | None:
        """Synthesize one streamed segment with the pause owed before it."""
        pending = self._take_pending_pause()
        production = await self._synthesize(
            text,
            self.stream_voice_name,
            send_start=send_start,
            send_stop=send_stop,
            separator=separator,
            leading_silence=pending.pcm,
            write_pause=False,
        )
        if production is not None:
            self._update_pending_pause(pending, boundary_kind, production.total_bytes)
        return production

    async def _write_silence(
        self,
        silence: bytes,
        *,
        progress: asyncio.Event | None = None,
    ) -> float:
        """Write padding silence as protocol audio chunks and report elapsed time."""
        write_started = perf_counter()
        for offset in range(0, len(silence), TtsAudio.CHUNK_SIZE):
            await self.write_event(
                AudioChunk(
                    rate=self.sample_rate,
                    width=TtsAudio.SAMPLE_WIDTH,
                    channels=TtsAudio.SAMPLE_CHANNELS,
                    audio=silence[offset : offset + TtsAudio.CHUNK_SIZE],
                ).event()
            )
            if progress is not None:
                progress.set()
        return perf_counter() - write_started

    def _effective_voice_name(self, voice_name: str | None) -> str | None:
        """Resolve a request selector to the voice the engine will actually use."""
        return voice_name or self.default_voice_name

    def _token_segments(self, text: str) -> tuple[str, ...]:
        """Split text when the engine exposes a token budget, otherwise return it whole."""
        if not text or not isinstance(self.tts, _TokenLimitedTTSEngine):
            return (text,)
        return self.tts.split_text_by_tokens(text, self.tts.max_text_tokens)

    def _cache_key(self, text: str, voice_name: str | None) -> bytes:
        """Hash text and the resolved effective voice without retaining request text."""
        voice_bytes = (self._effective_voice_name(voice_name) or "").encode("utf-8")
        digest = sha256()
        digest.update(len(voice_bytes).to_bytes(4, "big"))
        digest.update(voice_bytes)
        digest.update(self.cache_namespace)
        digest.update(text.encode("utf-8"))
        return digest.digest()

    async def _synthesize(
        self,
        text: str,
        voice_name: str | None,
        *,
        send_start: bool = True,
        send_stop: bool = True,
        separator: str = "",
        leading_silence: bytes = b"",
        write_pause: bool = True,
        _allow_token_split: bool = True,
        _allow_empty_segment: bool = False,
    ) -> _TTSProduction | None:
        """Pipeline inference and bounded network output around the shared lock."""
        segment_started = perf_counter()
        audio_started = not send_start
        if _allow_token_split and isinstance(self.tts, _TokenLimitedTTSEngine):
            try:
                token_segments = await run_inference(
                    self.inference_executor,
                    self._token_segments,
                    text,
                )
            except Exception:
                _LOGGER.exception(
                    "TTS token segmentation failed: segment=%d text_chars=%d",
                    self.stream_segment_count if self.is_streaming else 1,
                    len(text),
                )
                with suppress(ProtocolWriteError):
                    await self._write_audio_failure(
                        "Speech synthesis failed",
                        "inference-failed",
                        audio_started=audio_started,
                    )
                return None
            if len(token_segments) > 1:
                aggregate = _TTSProduction()
                aggregate.inference_api = "token-segments"
                pending_pause = leading_silence
                for index, token_segment in enumerate(token_segments):
                    is_last = index == len(token_segments) - 1
                    part_send_start = send_start and index == 0
                    part = await self._synthesize(
                        token_segment,
                        voice_name,
                        send_start=part_send_start,
                        send_stop=False,
                        separator=separator if is_last else "",
                        leading_silence=pending_pause,
                        write_pause=write_pause if is_last and not send_stop else False,
                        _allow_token_split=False,
                        _allow_empty_segment=True,
                    )
                    if part is None:
                        return None
                    aggregate.total_bytes += part.total_bytes
                    aggregate.engine_chunk_count += part.engine_chunk_count
                    aggregate.engine_seconds += part.engine_seconds
                    aggregate.pcm_seconds += part.pcm_seconds
                    aggregate.cleanup_seconds += part.cleanup_seconds
                    if not is_last and part.total_bytes:
                        pending_pause = (
                            self._boundary_silence_pcm(token_segment)
                            if self.chunks_are_sentences
                            else b""
                        )
                if not aggregate.total_bytes and not self.is_streaming and not _allow_empty_segment:
                    # Every part was empty. The aggregate owns the terminal event
                    # so one-shot synthesis fails instead of reporting success.
                    with suppress(ProtocolWriteError):
                        await self._write_audio_failure(
                            "Speech synthesis failed",
                            "inference-failed",
                            audio_started=send_start,
                        )
                    return None
                if send_stop and (not self.is_streaming or aggregate.total_bytes):
                    try:
                        await self.write_event(AudioStop().event())
                    except ProtocolWriteError:
                        return None
                    if self.is_streaming:
                        self.stream_audio_stopped = True
                _LOGGER.debug(
                    "TTS step=token-segments segment_count=%d text_chars=%d total_bytes=%d",
                    len(token_segments),
                    len(text),
                    aggregate.total_bytes,
                )
                return aggregate
        segment_number = self.stream_segment_count if self.is_streaming else 1
        _LOGGER.debug(
            "TTS step=segment-start segment=%d streaming=%s text_chars=%d voice=%s "
            "send_start=%s send_stop=%s",
            segment_number,
            self.is_streaming,
            len(text),
            voice_name or "default",
            send_start,
            send_stop,
        )
        lock_acquired = False
        production = _TTSProduction()
        output_chunk_count = 0
        pause_bytes = 0
        queue_seconds = 0.0
        output_seconds = 0.0
        cache_lookup_seconds = 0.0
        first_audio_at: float | None = None
        cache_status = "disabled"
        cache_key = self._cache_key(text, voice_name) if self.result_cache.enabled else None
        cached_audio: bytes | None = None
        if cache_key is not None:
            cache_lookup_started = perf_counter()
            cached_audio = await asyncio.to_thread(self.result_cache.get, cache_key)
            cache_lookup_seconds += perf_counter() - cache_lookup_started
            cache_status = "hit" if cached_audio is not None else "miss"

        production.cache_parts = [] if cache_key is not None else None
        producer: asyncio.Task[None] | None = None
        output_queue: asyncio.Queue[bytes | None] | None = None
        output_slots: asyncio.Semaphore | None = None
        abort_production: asyncio.Event | None = None
        # The pause waits for the first PCM chunk so an accepted empty segment
        # cannot emit padding or drop the boundary owed to the next segment.
        pause_done = asyncio.Event()
        pause_progress = asyncio.Event() if leading_silence else None
        if not leading_silence:
            pause_done.set()
        try:
            if self.writer.is_closing():
                _LOGGER.debug(
                    "TTS step=inference-skipped segment=%d reason=client-closed",
                    segment_number,
                )
                return None

            if cached_audio is None:
                queue_started = perf_counter()
                _LOGGER.debug("TTS step=queue-wait timeout_seconds=%.3f", self.queue_timeout)
                try:
                    await asyncio.wait_for(
                        self.inference_lock.acquire(),
                        timeout=self.queue_timeout,
                    )
                except TimeoutError:
                    _LOGGER.debug(
                        "TTS step=queue-timeout segment=%d wait_ms=%.3f",
                        segment_number,
                        (perf_counter() - queue_started) * 1000,
                    )
                    await self._write_audio_failure(
                        "TTS inference queue is busy",
                        "server-busy",
                        audio_started=not send_start,
                    )
                    return None
                lock_acquired = True
                queue_seconds = perf_counter() - queue_started
                _LOGGER.debug(
                    "TTS step=queue-acquired segment=%d wait_ms=%.3f",
                    segment_number,
                    queue_seconds * 1000,
                )
                if self.writer.is_closing():
                    _LOGGER.debug(
                        "TTS step=inference-skipped segment=%d reason=client-closed",
                        segment_number,
                    )
                    return None
                if cache_key is not None:
                    cache_lookup_started = perf_counter()
                    cached_audio = await asyncio.to_thread(self.result_cache.get, cache_key)
                    cache_lookup_seconds += perf_counter() - cache_lookup_started
                    if cached_audio is not None:
                        cache_status = "hit-after-wait"
                        self.inference_lock.release()
                        lock_acquired = False

            if cached_audio is not None:
                production.inference_api = "cache"
                production.total_bytes = len(cached_audio)
                production.cache_parts = None
            else:
                output_queue = asyncio.Queue(maxsize=TtsAudio.OUTPUT_QUEUE_CHUNKS + 1)
                output_slots = asyncio.Semaphore(TtsAudio.OUTPUT_QUEUE_CHUNKS)
                abort_production = asyncio.Event()
                # Eager start hands the inference lock over safely: the producer enters
                # its try block before this returns, so any later cancellation is
                # guaranteed to run the cleanup that releases the lock and unblocks the
                # consumer below. A task cancelled before its first step never would.
                producer = asyncio.Task(
                    self._produce_audio(
                        text,
                        voice_name,
                        cache_key,
                        output_queue,
                        output_slots,
                        abort_production,
                        pause_done,
                        pause_progress,
                        production,
                        allow_empty_segment=_allow_empty_segment,
                    ),
                    loop=asyncio.get_running_loop(),
                    name="TTS inference producer",
                    eager_start=True,
                )
                lock_acquired = False

            if send_start:
                write_started = perf_counter()
                await self.write_event(
                    AudioStart(
                        rate=self.sample_rate,
                        width=TtsAudio.SAMPLE_WIDTH,
                        channels=TtsAudio.SAMPLE_CHANNELS,
                    ).event()
                )
                output_seconds += perf_counter() - write_started
                audio_started = True

            if cached_audio is not None:
                if cached_audio and leading_silence:
                    output_seconds += await self._write_silence(leading_silence)
                    pause_bytes += len(leading_silence)
                for offset in range(0, len(cached_audio), TtsAudio.CHUNK_SIZE):
                    chunk = cached_audio[offset : offset + TtsAudio.CHUNK_SIZE]
                    if chunk:
                        write_started = perf_counter()
                        await self.write_event(
                            AudioChunk(
                                rate=self.sample_rate,
                                width=TtsAudio.SAMPLE_WIDTH,
                                channels=TtsAudio.SAMPLE_CHANNELS,
                                audio=chunk,
                            ).event()
                        )
                        output_seconds += perf_counter() - write_started
                        output_chunk_count += 1
                        if first_audio_at is None:
                            first_audio_at = perf_counter()
            elif output_queue is not None and output_slots is not None and producer is not None:
                leading_pause_pending = bool(leading_silence)
                first_chunk_after_pause = leading_pause_pending
                while True:
                    chunk = await output_queue.get()
                    if chunk is None:
                        break
                    slot_held = True
                    if leading_pause_pending:
                        # Release the first PCM slot before the pause.
                        output_slots.release()
                        slot_held = False
                        try:
                            output_seconds += await self._write_silence(
                                leading_silence,
                                progress=pause_progress,
                            )
                            pause_bytes += len(leading_silence)
                        finally:
                            pause_done.set()
                        leading_pause_pending = False
                    try:
                        write_started = perf_counter()
                        await self.write_event(
                            AudioChunk(
                                rate=self.sample_rate,
                                width=TtsAudio.SAMPLE_WIDTH,
                                channels=TtsAudio.SAMPLE_CHANNELS,
                                audio=chunk,
                            ).event()
                        )
                        output_seconds += perf_counter() - write_started
                        if first_chunk_after_pause:
                            # Completed write is progress for the slot wait.
                            first_chunk_after_pause = False
                            if pause_progress is not None:
                                pause_progress.set()
                    finally:
                        if slot_held:
                            output_slots.release()
                    output_chunk_count += 1
                    if first_audio_at is None:
                        first_audio_at = perf_counter()
                await producer

            if (
                write_pause
                and production.total_bytes
                and not send_stop
                and self.chunks_are_sentences
            ):
                pause_pcm = self._boundary_silence_pcm(text, separator)
                pause_bytes += len(pause_pcm)
                output_seconds += await self._write_silence(pause_pcm)

            if send_stop and (not self.is_streaming or production.total_bytes):
                write_started = perf_counter()
                await self.write_event(AudioStop().event())
                output_seconds += perf_counter() - write_started
                if self.is_streaming:
                    self.stream_audio_stopped = True

            if cache_key is not None and cached_audio is None:
                if not production.total_bytes:
                    production.cache_parts = None
                    cache_status = "miss-empty"
                elif production.cache_parts is None:
                    cache_status = "miss-too-large"
                else:
                    cached_result = b"".join(production.cache_parts)
                    stored = await asyncio.to_thread(
                        self.result_cache.put,
                        cache_key,
                        cached_result,
                        size_bytes=len(cache_key) + len(cached_result),
                    )
                    cache_status = "miss-stored" if stored else "miss-not-stored"
        except ProtocolWriteError as err:
            if (
                producer is not None
                and output_queue is not None
                and output_slots is not None
                and abort_production is not None
            ):
                await self._abort_audio_producer(
                    producer,
                    output_queue,
                    output_slots,
                    abort_production,
                    cancel_native=production.cancel_native,
                )
            _LOGGER.warning(
                "TTS output failed: segment=%d api=%s detail=%s",
                segment_number,
                production.inference_api,
                err,
            )
            return None
        except asyncio.CancelledError:
            if (
                producer is not None
                and output_queue is not None
                and output_slots is not None
                and abort_production is not None
            ):
                await self._abort_audio_producer(
                    producer,
                    output_queue,
                    output_slots,
                    abort_production,
                    cancel_native=production.cancel_native,
                )
            raise
        except SynthesisOutputLimitError:
            if (
                producer is not None
                and output_queue is not None
                and output_slots is not None
                and abort_production is not None
            ):
                await self._abort_audio_producer(
                    producer,
                    output_queue,
                    output_slots,
                    abort_production,
                    cancel_native=production.cancel_native,
                )
            _LOGGER.warning(
                "TTS output exceeded the engine duration limit: segment=%d api=%s audio_bytes=%d",
                segment_number,
                production.inference_api,
                production.total_bytes,
            )
            with suppress(ProtocolWriteError):
                await self._write_audio_failure(
                    "Speech synthesis exceeded the engine duration limit",
                    "audio-too-long",
                    audio_started=audio_started,
                )
            return None
        except Exception:
            if (
                producer is not None
                and output_queue is not None
                and output_slots is not None
                and abort_production is not None
            ):
                await self._abort_audio_producer(
                    producer,
                    output_queue,
                    output_slots,
                    abort_production,
                    cancel_native=production.cancel_native,
                )
            _LOGGER.exception(
                "TTS inference failed: segment=%d api=%s queue_ms=%.3f engine_ms=%.3f "
                "pcm_ms=%.3f output_ms=%.3f cache=%s elapsed_ms=%.3f",
                segment_number,
                production.inference_api,
                queue_seconds * 1000,
                production.engine_seconds * 1000,
                production.pcm_seconds * 1000,
                output_seconds * 1000,
                cache_status,
                (perf_counter() - segment_started) * 1000,
            )
            with suppress(ProtocolWriteError):
                await self._write_audio_failure(
                    "Speech synthesis failed",
                    "inference-failed",
                    audio_started=audio_started,
                )
            return None
        finally:
            if lock_acquired:
                self.inference_lock.release()

        completed_at = perf_counter()
        segment_seconds = completed_at - segment_started
        audio_seconds = production.total_bytes / (
            self.sample_rate * TtsAudio.SAMPLE_WIDTH * TtsAudio.SAMPLE_CHANNELS
        )
        real_time_factor = production.engine_seconds / audio_seconds if audio_seconds else 0.0
        first_audio_ms = (
            (first_audio_at - segment_started) * 1000 if first_audio_at is not None else 0.0
        )
        if self.is_streaming:
            self.stream_audio_bytes += production.total_bytes
            self.stream_queue_seconds += queue_seconds
            self.stream_engine_seconds += production.engine_seconds
            self.stream_pcm_seconds += production.pcm_seconds
            self.stream_output_seconds += output_seconds
            self.stream_synthesis_seconds += segment_seconds
            if self.stream_first_audio_at is None:
                self.stream_first_audio_at = first_audio_at
        _LOGGER.debug(
            "TTS step=segment-complete segment=%d api=%s text_chars=%d engine_chunks=%d "
            "protocol_chunks=%d audio_bytes=%d pause_bytes=%d audio_seconds=%.3f queue_ms=%.3f "
            "engine_ms=%.3f pcm_ms=%.3f output_ms=%.3f cleanup_ms=%.3f "
            "cache_lookup_ms=%.3f cache=%s first_audio_ms=%.3f handle_ms=%.3f "
            "real_time_factor=%.3f",
            segment_number,
            production.inference_api,
            len(text),
            production.engine_chunk_count,
            output_chunk_count,
            production.total_bytes,
            pause_bytes,
            audio_seconds,
            queue_seconds * 1000,
            production.engine_seconds * 1000,
            production.pcm_seconds * 1000,
            output_seconds * 1000,
            production.cleanup_seconds * 1000,
            cache_lookup_seconds * 1000,
            cache_status,
            first_audio_ms,
            segment_seconds * 1000,
            real_time_factor,
        )
        return production

    async def _produce_audio(
        self,
        text: str,
        voice_name: str | None,
        cache_key: bytes | None,
        output_queue: asyncio.Queue[bytes | None],
        output_slots: asyncio.Semaphore,
        abort: asyncio.Event,
        pause_done: asyncio.Event,
        pause_progress: asyncio.Event | None,
        production: _TTSProduction,
        *,
        allow_empty_segment: bool = False,
    ) -> None:
        """Run engine iteration under the inference lock and fill a bounded queue."""
        iterator: Iterator[np.ndarray] | None = None
        pending_inference: asyncio.Future[Any] | None = None
        cancelled = False

        async def run_native[T](func: Callable[..., T], /, *args: object) -> T:
            """Run one executor call without cancelling the underlying native work."""
            nonlocal pending_inference
            future = asyncio.ensure_future(run_inference(self.inference_executor, func, *args))
            pending_inference = future
            try:
                result = await asyncio.shield(future)
            except Exception:
                pending_inference = None
                raise
            pending_inference = None
            return result

        async def drain_native() -> Any:
            """Wait through cancellation until the active native call finishes."""
            nonlocal pending_inference, cancelled
            future = pending_inference
            if future is None:
                return None
            while not future.done():
                try:
                    await asyncio.shield(future)
                except asyncio.CancelledError:
                    cancelled = True
                    continue
                except Exception:
                    break
            pending_inference = None
            if future.cancelled():
                return None
            error = future.exception()
            if error is not None:
                _LOGGER.debug("Native inference failed during cleanup: %s", error)
                return None
            return future.result()

        async def close_iterator(candidate: object) -> None:
            """Close an engine iterator that survived cancellation."""
            close = getattr(candidate, "close", None)
            if callable(close):
                with suppress(Exception):
                    await run_native(close)

        try:
            production.inference_api = "infer_stream"
            _LOGGER.debug("TTS step=inference-start api=%s", production.inference_api)
            engine_started = perf_counter()

            def infer_normalized() -> Iterator[np.ndarray]:
                """Dispatch already-normalized text when the engine supports it."""
                if isinstance(self.tts, _NormalizedTTSEngine):
                    production.inference_api = "infer_stream_normalized"
                    return self.tts.infer_stream_normalized(text, voice=voice_name)
                return self.tts.infer_stream(text, voice=voice_name)

            try:
                iterator = await run_native(infer_normalized)
            finally:
                production.engine_seconds += perf_counter() - engine_started
            request_stop = getattr(iterator, "request_stop", None)
            if callable(request_stop):

                def cancel_native() -> None:
                    """Stop the active stream without blocking the event loop."""
                    request_stop()

                production.cancel_native = cancel_native

            while not abort.is_set():
                worker_step_started = perf_counter()
                has_chunk, audio_bytes, engine_seconds, pcm_seconds = await run_native(
                    _next_pcm_chunk,
                    iterator,
                )
                worker_step_seconds = perf_counter() - worker_step_started
                dispatch_seconds = max(
                    worker_step_seconds - engine_seconds - pcm_seconds,
                    0.0,
                )
                production.engine_seconds += engine_seconds + dispatch_seconds
                production.pcm_seconds += pcm_seconds
                if not has_chunk:
                    break
                if audio_bytes is None:
                    continue
                if not audio_bytes:
                    # An empty array is not speech and must not attract sentence silence.
                    continue
                if (
                    self.chunks_are_sentences
                    and production.engine_chunk_count
                    and self.sentence_silence_ms
                ):
                    # Native chunks are whole sentences that otherwise abut each other.
                    audio_bytes = self._silence_pcm(self.sentence_silence_ms) + audio_bytes
                production.engine_chunk_count += 1
                production.total_bytes += len(audio_bytes)
                if (
                    production.cache_parts is not None
                    and cache_key is not None
                    and len(cache_key) + production.total_bytes <= self.result_cache.max_item_bytes
                ):
                    production.cache_parts.append(audio_bytes)
                else:
                    production.cache_parts = None

                for offset in range(0, len(audio_bytes), TtsAudio.CHUNK_SIZE):
                    chunk = audio_bytes[offset : offset + TtsAudio.CHUNK_SIZE]
                    if not chunk:
                        continue
                    if not await _acquire_output_slot(
                        output_slots,
                        abort,
                        pause_done,
                        self.write_timeout,
                        pause_progress,
                    ):
                        break
                    if abort.is_set():
                        output_slots.release()
                        break
                    output_queue.put_nowait(chunk)

            if not abort.is_set() and not production.total_bytes:
                empty_segment = bool(getattr(iterator, "empty_text", False)) or not (
                    _has_speakable_text(text)
                )
                if not (empty_segment and (self.is_streaming or allow_empty_segment)):
                    raise RuntimeError("TTS engine returned no audio")
        finally:
            cleanup_started = perf_counter()
            try:
                pending_result = await drain_native()
                candidate = iterator if iterator is not None else pending_result
                if isinstance(candidate, Iterator):
                    await close_iterator(candidate)
            finally:
                await drain_native()
                # The executor future can outlive task cancellation. Awaiting it above
                # keeps the shared lock held until no native call can still be running.
                production.cleanup_seconds = perf_counter() - cleanup_started
                production.cancel_native = None
                self.inference_lock.release()
                output_queue.put_nowait(None)
        if cancelled:
            raise asyncio.CancelledError

    @staticmethod
    def _drain_audio_queue(
        output_queue: asyncio.Queue[bytes | None],
        output_slots: asyncio.Semaphore,
    ) -> None:
        """Discard queued audio and release producer slots during teardown."""
        while True:
            try:
                chunk = output_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if chunk is not None:
                output_slots.release()

    async def _abort_audio_producer(
        self,
        producer: asyncio.Task[None],
        output_queue: asyncio.Queue[bytes | None],
        output_slots: asyncio.Semaphore,
        abort: asyncio.Event,
        *,
        cancel_native: Callable[[], None] | None = None,
    ) -> None:
        """Stop queueing, signal native work, preserve cleanup, and consume failures."""
        abort.set()
        if cancel_native is not None:
            with suppress(Exception):
                cancel_native()
        self._drain_audio_queue(output_queue, output_slots)
        try:
            async with asyncio.timeout(Timeout.ABORT):
                with suppress(Exception):
                    await asyncio.shield(producer)
        except TimeoutError:
            _LOGGER.warning(
                "TTS producer did not stop within %.1f seconds; cancelling it",
                Timeout.ABORT,
            )
            producer.cancel()
            producer.add_done_callback(lambda task: None if task.cancelled() else task.exception())
            done, _ = await asyncio.wait({producer}, timeout=Timeout.ABORT)
            if not done:
                _LOGGER.warning(
                    "TTS producer is still waiting on native inference; "
                    "detaching while it holds the inference lock"
                )
        self._drain_audio_queue(output_queue, output_slots)

    async def _write_audio_failure(self, text: str, code: str, *, audio_started: bool) -> None:
        """Write an error and deterministically close the audio lifecycle."""
        _LOGGER.debug(
            "TTS step=audio-failure code=%s detail=%s audio_started=%s",
            code,
            text,
            audio_started,
        )
        await self.write_event(WyomingError(text=text, code=code).event())
        if not audio_started:
            await self.write_event(
                AudioStart(
                    rate=self.sample_rate,
                    width=TtsAudio.SAMPLE_WIDTH,
                    channels=TtsAudio.SAMPLE_CHANNELS,
                ).event()
            )
        await self.write_event(AudioStop().event())

    async def _fail(self, text: str, code: str) -> bool:
        """Return an error plus an empty audio lifecycle for client compatibility."""
        _LOGGER.debug("TTS step=request-failed code=%s detail=%s", code, text)
        await self._write_audio_failure(text, code, audio_started=False)
        return False

    async def _fail_stream(self, text: str, code: str) -> bool:
        """Return a terminal error for a streaming synthesis lifecycle."""
        elapsed_seconds = (
            perf_counter() - self.stream_started_at if self.stream_started_at is not None else 0.0
        )
        _LOGGER.debug(
            "TTS step=stream-failed code=%s detail=%s text_chunks=%d segments=%d "
            "text_chars=%d elapsed_ms=%.3f",
            code,
            text,
            self.stream_chunk_count,
            self.stream_segment_count,
            self.stream_text_chars,
            elapsed_seconds * 1000,
        )
        self._mark_stream_terminal()
        try:
            await self._write_audio_failure(text, code, audio_started=self.stream_audio_started)
            await self.write_event(SynthesizeStopped().event())
        finally:
            self._reset_stream()
        return False

    def _stream_deadline_exceeded(self) -> bool:
        """Return whether the configured streaming request deadline has passed."""
        return self.stream_deadline is not None and perf_counter() > self.stream_deadline

    def _reset_stream(self) -> None:
        """Reset per-request streaming state without changing the lifecycle phase."""
        self.stream_audio_started = False
        self.stream_started_at: float | None = None
        self.stream_deadline: float | None = None
        self.stream_first_audio_at: float | None = None
        self.stream_chunk_count = 0
        self.stream_segment_count = 0
        self.stream_text_chars = 0
        self.stream_normalized_chars = 0
        self.stream_empty_events = 0
        self.stream_audio_bytes = 0
        self.stream_audio_stopped = False
        self.stream_queue_seconds = 0.0
        self.stream_engine_seconds = 0.0
        self.stream_pcm_seconds = 0.0
        self.stream_output_seconds = 0.0
        self.stream_synthesis_seconds = 0.0
        self.stream_voice_name = None
        self._pending_pause = _EMPTY_PENDING_PAUSE
        self.sentence_boundary = StreamClauseDetector(
            split_clauses=getattr(self, "chunks_are_sentences", True)
        )

    async def disconnect(self) -> None:
        """Release buffered streaming text when the client disconnects."""
        if self.stream_started_at is not None:
            _LOGGER.debug(
                "TTS step=disconnect text_chunks=%d segments=%d text_chars=%d elapsed_ms=%.3f",
                self.stream_chunk_count,
                self.stream_segment_count,
                self.stream_text_chars,
                (perf_counter() - self.stream_started_at) * 1000,
            )
        self._release_stream()


def _warm_up_single_voice(tts: TTSEngine, voice_name: str | None) -> float:
    """Warm up a single TTS voice and return elapsed milliseconds.

    Args:
        tts: The initialized TTSEngine instance.
        voice_name: Voice display name or identifier to synthesize, or None for default.

    Returns:
        Elapsed time in milliseconds for synthesizing the warm-up utterance.

    Raises:
        RuntimeError: If synthesis produces no audio samples.
    """
    started = perf_counter()
    iterator = iter(
        tts.infer_stream(
            "Xin chào.",
            voice=voice_name,
        )
    )
    has_audio = False
    try:
        for audio in iterator:
            if np.asarray(audio).size:
                has_audio = True
        if not has_audio:
            target = voice_name or "default"
            raise RuntimeError(f"TTS warm-up returned no audio for voice: {target}")
    finally:
        close = getattr(iterator, "close", None)
        if callable(close):
            with suppress(Exception):
                close()

    return (perf_counter() - started) * 1000


def warm_up_tts(
    tts: TTSEngine,
    voices: Sequence[AnyVoiceSpec] | None = None,
    engine: str = DEFAULT_TTS_ENGINE,
) -> None:
    """Warm up the TTS engine for the configured engine and voice list.

    Args:
        tts: The initialized TTSEngine instance.
        voices: Sequence of configured voice specifications, or None for default voice.
        engine: The active TTS engine (nghitts or zerotts).

    Raises:
        RuntimeError: If synthesis returns no audio for any warmed-up voice.
    """
    warmup_started = perf_counter()
    provider_name = TtsProvider.ZEROTTS if engine == TtsEngine.ZEROTTS else TtsProvider.NGHITTS
    voice_targets = [v.name for v in voices] if voices else [None]

    for voice_name in voice_targets:
        duration_ms = _warm_up_single_voice(tts, voice_name)
        _LOGGER.debug(
            "Warmed up %s voice %s: duration_ms=%.3f",
            provider_name,
            voice_name or "default",
            duration_ms,
        )

    _LOGGER.info(
        "Warmed up %s engine (%s, %d voice(s)): duration_ms=%.3f",
        provider_name,
        engine,
        len(voice_targets),
        (perf_counter() - warmup_started) * 1000,
    )


def _zerotts_model_label(model_name: str | None) -> str:
    """Return a compact discovery label for the active ZeroTTS GGUF model."""
    if not model_name:
        return "Q8_0"
    normalized = model_name.lower()
    if "q4" in normalized or "hybrid" in normalized:
        return "Q4-Hybrid"
    return "Q8_0" if "q8" in normalized else Path(model_name).name


def get_tts_info(
    voices: AnyVoiceSpec | Iterable[AnyVoiceSpec],
    engine: str = DEFAULT_TTS_ENGINE,
    *,
    zerotts_model_name: str | None = None,
    zerotts_quality: str | None = None,
) -> Info:
    """Build Wyoming discovery information with the selected engine's provider metadata."""
    voice_specs = tuple(voices) if isinstance(voices, Iterable) else (voices,)
    if not voice_specs:
        raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
    if engine == TtsEngine.ZEROTTS:
        attribution = Attribution(
            name="ZeroWeight AI",
            url=ZEROTTS_REPO_URL,
        )
        description = (
            f"{TtsProvider.ZEROTTS} Vietnamese (GGML {_zerotts_model_label(zerotts_model_name)})"
        )
        version = zerotts_quality or "auto"
    else:
        attribution = Attribution(
            name="nghimestudio",
            url=NGHITTS_REPO_URL,
        )
        description = f"{TtsProvider.NGHITTS} Vietnamese (Sherpa-ONNX)"
        version = "medium"
    return Info(
        tts=[
            TtsProgram(
                name=PROGRAM_NAME,
                description=description,
                attribution=attribution,
                installed=True,
                version=version,
                # Home Assistant currently uses the description field as the display name,
                # so we set this field to voice.name. Update it if the logic changes in the future.
                voices=[
                    TtsVoice(
                        name=voice.name,
                        description=voice.name,
                        attribution=attribution,
                        installed=True,
                        version=version,
                        languages=[VIETNAMESE_LANGUAGE],
                    )
                    for voice in voice_specs
                ],
                supports_synthesize_streaming=True,
            )
        ]
    )


def initialize_tts(
    model_dir: Path,
    num_threads: int = 0,
    voice: NghiTtsVoiceSpec = DEFAULT_NGHITTS_VOICE,
    *,
    normalize_fn: Callable[[str], str] | None = normalize_vi_text,
    max_text_chars: int | None = None,
) -> TTSEngine:
    """Initialize one shared NghiTTS engine from required local assets."""
    model_path = model_dir / NghiTtsFile.MODEL
    config_path = model_dir / NghiTtsFile.CONFIG
    tokens_path = model_dir / NghiTtsFile.TOKENS
    for label, path in (
        ("ONNX model", model_path),
        ("model configuration", config_path),
        ("token table", tokens_path),
        ("Sherpa-ONNX CPU configuration", SHERPA_CPU_CONFIG),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required NghiTTS {label} missing: {path!s}")

    import sherpa_onnx

    threads = resolve_cpu_threads(num_threads)
    _LOGGER.info(
        "Initializing NghiTTS: voice=%s threads=%d model=%s",
        voice.name,
        threads,
        model_path,
    )
    initialization_started = perf_counter()
    native_tts: _SherpaOfflineTts = sherpa_onnx.OfflineTts(
        sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(model_path.resolve()),
                    tokens=str(tokens_path.resolve()),
                ),
                num_threads=threads,
                debug=False,
                provider=f"cpu:{SHERPA_CPU_CONFIG}",
            ),
            max_num_sentences=1,
        )
    )
    engine = NghiTTSEngine(
        native_tts,
        voice,
        normalize_fn=normalize_fn,
        max_text_chars=max_text_chars,
    )
    _LOGGER.info(
        "Initialized NghiTTS: voice=%s sample_rate=%d duration_ms=%.3f",
        voice.name,
        engine.sample_rate,
        (perf_counter() - initialization_started) * 1000,
    )
    return engine


def initialize_tts_voices(
    model_root: Path,
    voices: tuple[NghiTtsVoiceSpec, ...],
    num_threads: int = 0,
    *,
    normalize_fn: Callable[[str], str] | None = normalize_vi_text,
    max_text_chars: int | None = None,
) -> TTSEngine:
    """Initialize and combine all configured voices from voice-specific directories."""
    if not voices:
        raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
    engines: list[NghiTTSEngine] = []
    try:
        for voice in voices:
            engine = initialize_tts(
                model_root / voice.id,
                num_threads,
                voice,
                normalize_fn=normalize_fn,
                max_text_chars=max_text_chars,
            )
            if not isinstance(engine, NghiTTSEngine):
                raise TypeError("initialize_tts returned an incompatible engine")
            engines.append(engine)
        return MultiVoiceTTSEngine(engines)
    except Exception:
        for engine in engines:
            engine.close()
        raise


def initialize_lazy_tts_voices(
    model_root: Path,
    initial_voices: tuple[NghiTtsVoiceSpec, ...],
    all_voices: tuple[NghiTtsVoiceSpec, ...],
    num_threads: int = 0,
    max_loaded: int = 1,
    *,
    normalize_fn: Callable[[str], str] | None = normalize_vi_text,
    max_text_chars: int | None = None,
    min_replacement_interval: float = 1.0,
) -> TTSEngine:
    """Initialize startup voices eagerly and load remaining voices on demand."""
    if not all_voices:
        raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
    if not initial_voices:
        raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
    engines: list[NghiTTSEngine] = []
    try:
        for voice in initial_voices:
            engine = initialize_tts(
                model_root / voice.id,
                num_threads,
                voice,
                normalize_fn=normalize_fn,
                max_text_chars=max_text_chars,
            )
            if not isinstance(engine, NghiTTSEngine):
                raise TypeError("initialize_tts returned an incompatible engine")
            engines.append(engine)
        return LazyMultiVoiceTTSEngine(
            engines,
            all_voices,
            model_root,
            num_threads,
            max_loaded,
            normalize_fn=normalize_fn,
            max_text_chars=max_text_chars,
            min_replacement_interval=min_replacement_interval,
        )
    except Exception:
        for engine in engines:
            engine.close()
        raise


def initialize_zerotts(
    model_dir: Path,
    voices: Sequence[ZeroTtsVoiceSpec],
    num_threads: int = 0,
    custom_lib_path: Path | None = None,
    gguf_path: Path | None = None,
    *,
    cpu_variant: str | ZeroTtsVariant | None = None,
    resolution: ZeroTtsModelResolution | None = None,
    codec_int8: bool | None = None,
    max_codebooks: int | None = None,
    runtime: ctypes.CDLL | None = None,
) -> ZeroTtsGgmlEngine:
    """Initialize ZeroTTS using default GGUF and runtime paths unless overridden.

    Args:
        model_dir: Directory where ZeroTTS models and subdirectories reside.
        voices: Pinned voice configurations to prepare.
        num_threads: Concurrency limit for native inference (0 for auto-tuning).
        custom_lib_path: Optional override for the ZeroTTS native library.
        gguf_path: Optional explicit path to the target GGUF model file.
        cpu_variant: Optional explicit CPU variant for model selection.
        resolution: Optional pre-resolved ZeroTTS model resolution carrying spec and path.
        codec_int8: Optional override for MOSS neural codec INT8 precision.
        max_codebooks: Optional upper bound on generated acoustic codebooks.
        runtime: Preloaded GGML runtime for calibration.

    Returns:
        Configured ZeroTtsGgmlEngine instance.
    """
    from .zerotts_engine import ZeroTtsGgmlEngine

    threads = resolve_cpu_threads(num_threads)
    variant = resolve_zerotts_cpu_variant(cpu_variant)
    if resolution is not None:
        actual_gguf_path = resolution.gguf_path
    elif gguf_path is not None:
        actual_gguf_path = Path(gguf_path)
    else:
        env_model = os.environ.get(ZeroTtsEnv.MODEL, "").strip() or None
        actual_gguf_path = resolve_zerotts_model(
            model_dir,
            env_model,
            cpu_variant=variant,
        ).gguf_path
    if variant in ZEROTTS_EDGE_VARIANTS:
        if any(m in actual_gguf_path.name for m in ("q4", "hybrid")):
            _LOGGER.info(
                "Using optimized Q4-Hybrid model on edge processor (%s): %s",
                variant,
                actual_gguf_path.name,
            )
        else:
            _LOGGER.info(
                "Running Q8 model on edge processor (%s). Tip: set %s=%s for ~2x faster inference.",
                variant,
                ZeroTtsEnv.MODEL,
                ZeroTtsFile.Q4_HYBRID_GGUF_MODEL,
            )

    _LOGGER.info(
        "Initializing ZeroTTS GGML: voices=%s threads=%d gguf=%s",
        ", ".join(v.name for v in voices),
        threads,
        actual_gguf_path,
    )
    initialization_started = perf_counter()
    engine_kwargs: dict[str, Any] = {}
    if runtime is not None:
        engine_kwargs["runtime"] = runtime
    if codec_int8 is not None:
        engine_kwargs["codec_int8"] = codec_int8
    if max_codebooks is not None:
        engine_kwargs["max_codebooks"] = max_codebooks

    engine = ZeroTtsGgmlEngine(
        model_dir=model_dir,
        gguf_path=actual_gguf_path,
        voices=voices,
        num_threads=threads,
        custom_lib_path=custom_lib_path,
        **engine_kwargs,
    )
    _LOGGER.info(
        "Initialized ZeroTTS GGML: sample_rate=%d duration_ms=%.3f",
        engine.sample_rate,
        (perf_counter() - initialization_started) * 1000,
    )
    return engine


def validate_tts_voices_for_engine(voices: Sequence[AnyVoiceSpec], engine: str) -> None:
    """Validate that configured voices match the requirements of the selected TTS engine.

    Args:
        voices: Sequence of voice specifications to validate.
        engine: The active TTS engine (nghitts or zerotts).

    Raises:
        ValueError: If engine is unknown or voices sequence is empty.
        TypeError: If any voice does not match the engine specification type.
    """
    if engine not in (TtsEngine.NGHITTS, TtsEngine.ZEROTTS):
        raise ValueError(f"Unknown TTS engine: {engine}")
    if not voices:
        raise ValueError(_ERR_AT_LEAST_ONE_VOICE)
    for voice in voices:
        if engine == TtsEngine.ZEROTTS:
            if not isinstance(voice, ZeroTtsVoiceSpec):
                raise TypeError(
                    f"{TtsProvider.ZEROTTS} requires ZeroTtsVoiceSpec, got: {type(voice).__name__}"
                )
        elif engine == TtsEngine.NGHITTS and not isinstance(voice, NghiTtsVoiceSpec):
            raise TypeError(
                f"{TtsProvider.NGHITTS} requires NghiTtsVoiceSpec, got: {type(voice).__name__}"
            )


def initialize_tts_engine(
    model_root: Path,
    voices: Sequence[AnyVoiceSpec],
    num_threads: int = 0,
    engine: str = DEFAULT_TTS_ENGINE,
) -> TTSEngine:
    """Initialize the configured TTS engine according to selection."""
    validate_tts_voices_for_engine(voices, engine)
    if engine == TtsEngine.ZEROTTS:
        zerotts_voices = tuple(cast(ZeroTtsVoiceSpec, v) for v in voices)
        return initialize_zerotts(model_root, zerotts_voices, num_threads)
    if engine == TtsEngine.NGHITTS:
        nghitts_voices = tuple(cast(NghiTtsVoiceSpec, v) for v in voices)
        return initialize_tts_voices(model_root, nghitts_voices, num_threads)
    raise ValueError(f"Unknown TTS engine: {engine}")


def _phonemize_nghitts(text: str, language: str) -> list[list[int]]:
    """Convert text into Piper phoneme codepoints with the bundled eSpeak NG voice."""
    from piper_phonemize import phonemize_espeak

    sentences = phonemize_espeak(text, language)
    phoneme_codepoints = [
        [ord(char) for phoneme in sentence for char in phoneme] for sentence in sentences
    ]
    if phoneme_codepoints := [row for row in phoneme_codepoints if row]:
        return phoneme_codepoints

    raise _NoPhonemesError("NghiTTS phonemizer returned no phonemes")


def _nghitts_generation_config(
    phoneme_codepoints: list[list[int]],
    *,
    sid: int = 0,
) -> _SherpaGenerationConfig:
    """Build Sherpa-ONNX generation options for pre-phonemized text."""
    import sherpa_onnx

    config = sherpa_onnx.GenerationConfig()
    config.sid = sid
    config.speed = 1.0
    config.phoneme_codepoints = phoneme_codepoints
    return config
