"""Text-to-speech handler and initialization tests."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import types
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock

import numpy as np
import pytest
from wyoming.audio import AudioChunk
from wyoming.event import Event
from wyoming.info import Describe
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeTextFormat,
    SynthesizeVoice,
)

from tests.helpers import MemoryWriter, make_reader, stream_writer, written_events
from wyoming_vietnamese.cache import BoundedLruCache
from wyoming_vietnamese.const import (
    PROGRAM_NAME,
    TTS_DIR,
    VIETNAMESE_LANGUAGE,
    NghiTtsAudio,
    NghiTtsFile,
    RequestLimit,
    TtsAudio,
    TtsEngine,
    TtsProvider,
    ZeroTtsAudio,
    ZeroTtsDirectory,
    ZeroTtsEnv,
    ZeroTtsFile,
    ZeroTtsVariant,
)
from wyoming_vietnamese.errors import SynthesisOutputLimitError
from wyoming_vietnamese.tts import (
    _PREFIX_ABBR,
    MultiVoiceTTSEngine,
    NghiTTSEngine,
    StreamClauseDetector,
    TTSEngine,
    TTSEventHandler,
    _acquire_output_slot,
    _audio_to_pcm_bytes,
    _boundary_kind,
    _is_word_internal_apostrophe,
    _measurement_quote_stays_open,
    _next_pcm_chunk,
    _NghiAudioIterator,
    _nghitts_generation_config,
    _NoPhonemesError,
    _OutputBackpressureError,
    _phonemize_nghitts,
    _SherpaGenerationConfig,
    _silence_pcm,
    _unclosed_wrapper_starts,
    get_tts_info,
    get_tts_sample_rate,
    initialize_lazy_tts_voices,
    initialize_tts,
    initialize_tts_engine,
    initialize_tts_voices,
    initialize_zerotts,
    validate_tts_voices_for_engine,
    warm_up_tts,
)
from wyoming_vietnamese.tts_model import (
    DEFAULT_NGHITTS_VOICE,
    DEFAULT_ZEROTTS_VOICE,
    ZEROTTS_VOICES,
    get_voice,
)

_PROTOCOL_CHUNK_SAMPLES = TtsAudio.CHUNK_SIZE // TtsAudio.SAMPLE_WIDTH


class FakeTTS:
    """Provide a test double for FakeTTS."""

    def __init__(
        self,
        chunks: list[np.ndarray] | None = None,
        fail: bool = False,
        sample_rate: int = ZeroTtsAudio.SAMPLE_RATE,
        chunks_are_sentences: bool = True,
    ) -> None:
        """Initialize the test double."""
        self._preset_voices = {"voice-a": {"description": "Voice A"}}
        self.chunks = chunks if chunks is not None else [np.array([0.0], dtype=np.float32)]
        self.fail = fail
        self.sample_rate = sample_rate
        self.chunks_are_sentences = chunks_are_sentences
        self.calls: list[tuple[str, str | None]] = []
        self.options: list[dict[str, object]] = []
        self.closed = False

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Build test support for infer stream."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        if self.fail:
            raise RuntimeError("inference failed")
        yield from self.chunks

    def close(self) -> None:
        """Build test support for close."""
        self.closed = True


class EmptyTextIterator(Iterator[np.ndarray]):
    """Report a segment that contains no text the engine can pronounce."""

    empty_text = True

    def __iter__(self) -> EmptyTextIterator:
        """Return this empty iterator."""
        return self

    def __next__(self) -> np.ndarray:
        """Finish immediately."""
        raise StopIteration


class EmptyPunctuationTTS(FakeTTS):
    """Fake engine that yields audio unless text is explicitly or structurally empty."""

    def __init__(
        self,
        chunks: list[np.ndarray] | None = None,
        *,
        empty_texts: set[str] | None = None,
    ) -> None:
        """Initialize the explicitly empty segment set."""
        super().__init__(chunks)
        self.empty_texts = empty_texts or set()

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Return text unchanged for the normalized-engine protocol."""
        del voice
        return text

    def infer_stream_normalized(
        self, text: str, *, voice: str | None = None
    ) -> Iterator[np.ndarray]:
        """Record the segment and report explicit or punctuation-only text as empty."""
        self.calls.append((text, voice))
        if text in self.empty_texts or not any(char.isalnum() for char in text):
            return EmptyTextIterator()
        return iter(self.chunks)


class PunctuationNormalizingTTS(EmptyPunctuationTTS):
    """Fake engine whose normalizer turns clause punctuation into sentence punctuation."""

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Rewrite commas so normalized text disagrees with the original boundary."""
        del voice
        return text.replace(",", ".")


class SilentPunctuationTTS(FakeTTS):
    """Fake engine that reports no marker but yields no audio for punctuation-only text."""

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Yield speech only when the segment contains a letter or digit."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        if any(char.isalnum() for char in text):
            yield from self.chunks


class EmptyArrayTTS(FakeTTS):
    """Fake engine that yields only zero-length arrays for punctuation-only text."""

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Yield no speech for punctuation and the configured chunks otherwise."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        if any(char.isalnum() for char in text):
            yield from self.chunks
            return
        yield np.array([], dtype=np.float32)
        yield np.array([], dtype=np.float32)


class EmptyLeadingArrayTTS(FakeTTS):
    """Fake engine that emits zero-length arrays before every speech chunk."""

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Ignore empty arrays when speech follows in the same segment."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        yield np.array([], dtype=np.float32)
        yield np.array([], dtype=np.float32)
        yield from self.chunks


class SlotPressureTTS(FakeTTS):
    """Yield a small first segment and a second segment that fills the output queue."""

    def __init__(self, overflow_chunks: int = 1) -> None:
        """Initialize the segment counter and queue overflow size."""
        super().__init__()
        self._segment_count = 0
        self._overflow_chunks = overflow_chunks

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Yield one tiny chunk and then chunks beyond the queue capacity."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        self._segment_count += 1
        if self._segment_count == 1:
            yield np.array([0.5], dtype=np.float32)
            return
        chunk = np.full(_PROTOCOL_CHUNK_SAMPLES, 0.5, dtype=np.float32)
        for _ in range(TtsAudio.OUTPUT_QUEUE_CHUNKS + self._overflow_chunks):
            yield chunk


class BlockingTTS(FakeTTS):
    """Fake engine that blocks its first native chunk until the test releases it."""

    def __init__(self) -> None:
        """Initialize a single blocking native call."""
        super().__init__([np.zeros(1, dtype=np.float32)])
        self.started = threading.Event()
        self.release = threading.Event()

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Return an iterator whose first native step blocks in the executor."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        return self._blocking_iterator()

    def _blocking_iterator(self) -> Iterator[np.ndarray]:
        """Yield one chunk only after the test releases the native call."""
        self.started.set()
        self.release.wait()
        yield np.zeros(1, dtype=np.float32)


class StopAwareBlockingTTS(FakeTTS):
    """Fake engine whose native iterator stops when the handler signals abort."""

    class _Iterator(Iterator[np.ndarray]):
        """Block the first native step until a stop request releases it."""

        def __init__(self) -> None:
            """Initialize the start and stop gates."""
            self.started = threading.Event()
            self.stopped = threading.Event()
            self.stop_calls = 0

        def __iter__(self) -> StopAwareBlockingTTS._Iterator:
            """Return this iterator."""
            return self

        def request_stop(self) -> None:
            """Record a nonblocking stop request and release the blocked step."""
            self.stop_calls += 1
            self.stopped.set()

        def __next__(self) -> np.ndarray:
            """Block until the abort handler stops iteration."""
            self.started.set()
            self.stopped.wait()
            raise StopIteration

    def __init__(self) -> None:
        """Initialize the shared stop-aware iterator."""
        super().__init__([np.zeros(1, dtype=np.float32)])
        self.iterator = StopAwareBlockingTTS._Iterator()

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Return the iterator whose first native step blocks."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        return self.iterator


class BlockingSecondSegmentTTS(FakeTTS):
    """Fake engine that blocks the second segment before yielding its audio."""

    def __init__(self) -> None:
        """Initialize the second-segment gate."""
        super().__init__([np.array([0.5], dtype=np.float32)])
        self.second_started = threading.Event()
        self.release_second = threading.Event()
        self._segment_count = 0

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Yield the first segment and block inside the second segment."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        self._segment_count += 1
        if self._segment_count == 1:
            yield from self.chunks
            return
        self.second_started.set()
        self.release_second.wait()
        yield from self.chunks


class TokenLimitedFakeTTS(FakeTTS):
    """Fake engine that splits normalized text by whitespace token count."""

    max_text_tokens = 2

    def text_token_count(self, text: str) -> int:
        """Count whitespace tokens as a stand-in for BPE body tokens."""
        return len(text.split())

    def split_text_by_tokens(
        self,
        text: str,
        max_tokens: int | None = None,
    ) -> tuple[str, ...]:
        """Split text into whitespace groups that fit the fake token budget."""
        limit = self.max_text_tokens if max_tokens is None else max_tokens
        parts: list[str] = []
        current: list[str] = []
        for word in text.split():
            if len(current) >= limit:
                parts.append(" ".join(current))
                current = []
            current.append(word)
        if current:
            parts.append(" ".join(current))
        return tuple(parts)

    def infer_stream_normalized(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Synthesize already-normalized text."""
        return self.infer_stream(text, voice=voice)

    def normalize(self, text: str, *, voice: str | None = None) -> str:
        """Return text unchanged."""
        del voice
        return text


class SilentFirstTokenPartTTS(TokenLimitedFakeTTS):
    """Token-limited fake whose first token part contains no speech."""

    def split_text_by_tokens(
        self,
        text: str,
        max_tokens: int | None = None,
    ) -> tuple[str, ...]:
        """Split into a silent leading part and the remaining text."""
        del max_tokens
        return ("...", text)

    def infer_stream_normalized(
        self,
        text: str,
        *,
        voice: str | None = None,
    ) -> Iterator[np.ndarray]:
        """Report punctuation-only parts as having no pronounceable text."""
        self.calls.append((text, voice))
        if any(char.isalnum() for char in text):
            return iter(self.chunks)
        return EmptyTextIterator()


class SilentLastTokenPartTTS(SilentFirstTokenPartTTS):
    """Token-limited fake whose last token part contains no speech."""

    def split_text_by_tokens(
        self,
        text: str,
        max_tokens: int | None = None,
    ) -> tuple[str, ...]:
        """Split into the speakable text and a silent trailing part."""
        del max_tokens
        return (text, "...")


class OutputLimitFakeTTS(FakeTTS):
    """Fake engine that yields audio and then reports native truncation."""

    def infer_stream(
        self,
        text: str,
        *,
        voice: str | None = None,
        **kwargs: object,
    ) -> Iterator[np.ndarray]:
        """Yield one chunk and then raise the engine output limit error."""
        self.calls.append((text, voice))
        self.options.append(kwargs)
        yield np.array([0.0], dtype=np.float32)
        raise SynthesisOutputLimitError("frame limit reached")


class FakeGeneratedAudio:
    """Provide the native generated-audio shape used by the NghiTTS adapter."""

    def __init__(self, samples: np.ndarray) -> None:
        """Store generated samples and their fixed test sample rate."""
        self.samples = samples
        self.sample_rate: int = NghiTtsAudio.SAMPLE_RATE


class FakeGenerationConfig:
    """Record the Sherpa-ONNX generation options built by the adapter."""

    sid: int
    speed: float
    phoneme_codepoints: list[list[int]]

    def __init__(self, phoneme_codepoints: list[list[int]], *, sid: int = 0) -> None:
        """Store precomputed phoneme codepoints and fixed sampling options."""
        self.sid = sid
        self.speed = 1.0
        self.phoneme_codepoints = phoneme_codepoints


class FakePiperPhonemizeModule(types.ModuleType):
    """Provide the piper-phonemize surface used by the NghiTTS adapter."""

    phonemize_espeak: Callable[[str, str], list[list[str]]]


class FakeSherpaOnnxModule(types.ModuleType):
    """Provide the sherpa-onnx surface used by the NghiTTS adapter."""

    GenerationConfig: Callable[[], object]


@pytest.fixture(autouse=True)
def fake_nghitts_native_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace native phonemization and Sherpa config construction in adapter tests."""
    monkeypatch.setattr(
        "wyoming_vietnamese.tts._phonemize_nghitts",
        lambda text, _language: [[ord(char) for char in text]],
    )
    monkeypatch.setattr(
        "wyoming_vietnamese.tts._nghitts_generation_config",
        lambda codepoints, *, sid=0: FakeGenerationConfig(codepoints, sid=sid),
    )


class FakeSherpaTTS:
    """Provide a callback-capable Sherpa OfflineTts test double."""

    def __init__(
        self,
        *,
        sample_rate: int = NghiTtsAudio.SAMPLE_RATE,
        num_speakers: int = 1,
    ) -> None:
        """Initialize native metadata and callback tracking."""
        self.sample_rate = sample_rate
        self.num_speakers = num_speakers
        self.lang = VIETNAMESE_LANGUAGE
        self.calls: list[tuple[str, _SherpaGenerationConfig]] = []
        self.callback_results: list[int] = []

    def generate(
        self,
        text: str,
        config: _SherpaGenerationConfig,
        callback: Callable[[np.ndarray, float], int] | None = None,
    ) -> FakeGeneratedAudio:
        """Return complete audio and emit two native sentence chunks when requested."""
        self.calls.append((text, config))
        chunks = (
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.3], dtype=np.float32),
        )
        if callback is not None:
            self.callback_results.extend([callback(chunks[0], 0.5), callback(chunks[1], 1.0)])
        return FakeGeneratedAudio(np.concatenate(chunks))


class ThreadRecordingTokenTTS(TokenLimitedFakeTTS):
    """Token-limited fake engine that records where token splitting runs."""

    def __init__(self) -> None:
        """Initialize the split-thread record."""
        super().__init__()
        self.split_threads: list[int] = []

    def split_text_by_tokens(
        self,
        text: str,
        max_tokens: int | None = None,
    ) -> tuple[str, ...]:
        """Record the worker thread before splitting the text."""
        self.split_threads.append(threading.get_ident())
        return super().split_text_by_tokens(text, max_tokens)


class FailingSplitTokenTTS(TokenLimitedFakeTTS):
    """Token-limited fake whose segmentation always fails."""

    def split_text_by_tokens(
        self,
        text: str,
        max_tokens: int | None = None,
    ) -> tuple[str, ...]:
        """Raise a deterministic segmentation failure."""
        del text, max_tokens
        raise RuntimeError("token segmentation failed")


class FailAfterFirstSplitTokenTTS(TokenLimitedFakeTTS):
    """Token-limited fake that fails segmentation after the first segment."""

    def __init__(self) -> None:
        """Initialize the split call counter."""
        super().__init__()
        self.split_calls = 0

    def split_text_by_tokens(
        self,
        text: str,
        max_tokens: int | None = None,
    ) -> tuple[str, ...]:
        """Fail every split request after the first one."""
        self.split_calls += 1
        if self.split_calls > 1:
            raise RuntimeError("token segmentation failed")
        return super().split_text_by_tokens(text, max_tokens)


class BlockingSherpaTTS(FakeSherpaTTS):
    """Sherpa OfflineTts double whose native generate call blocks until released."""

    def __init__(self) -> None:
        """Initialize one blocked native synthesis call."""
        super().__init__()
        self.started = threading.Event()
        self.release = threading.Event()

    def generate(
        self,
        text: str,
        config: _SherpaGenerationConfig,
        callback: Callable[[np.ndarray, float], int] | None = None,
    ) -> FakeGeneratedAudio:
        """Block the native call until the test releases the worker."""
        self.calls.append((text, config))
        self.started.set()
        self.release.wait()
        chunks = (
            np.array([0.1, 0.2], dtype=np.float32),
            np.array([0.3], dtype=np.float32),
        )
        if callback is not None:
            self.callback_results.extend([callback(chunks[0], 0.5), callback(chunks[1], 1.0)])
        return FakeGeneratedAudio(np.concatenate(chunks))


def make_handler(
    engine: object | None = None,
    *,
    max_text_chars: int = 100,
    queue_timeout: float = 0.05,
    lock: asyncio.Lock | None = None,
    cache: BoundedLruCache[bytes, bytes] | None = None,
    writer: MemoryWriter | None = None,
    write_timeout: float = 5,
    sentence_silence_ms: int = 0,
    clause_silence_ms: int = 0,
    paragraph_silence_ms: int = 0,
) -> tuple[TTSEventHandler, asyncio.StreamWriter]:
    """Build test support for make handler."""
    tts = cast(TTSEngine, engine or FakeTTS())
    stream = stream_writer(writer)
    handler = TTSEventHandler(
        tts,
        get_tts_info(DEFAULT_NGHITTS_VOICE).event(),
        lock or asyncio.Lock(),
        cache
        if cache is not None
        else BoundedLruCache(
            max_entries=10,
            max_bytes=1024 * 1024,
            max_item_bytes=1024 * 1024,
            max_idle_seconds=60,
        ),
        max_text_chars,
        queue_timeout,
        make_reader(),
        stream,
        write_timeout=write_timeout,
        sentence_silence_ms=sentence_silence_ms,
        clause_silence_ms=clause_silence_ms,
        paragraph_silence_ms=paragraph_silence_ms,
    )
    return handler, stream


class GatedWriter(MemoryWriter):
    """Provide a writer whose drains wait for an explicit release."""

    def __init__(self) -> None:
        """Initialize a closed gate for transport backpressure tests."""
        super().__init__()
        self.gate = asyncio.Event()

    async def drain(self) -> None:
        """Wait until the test releases the simulated network."""
        await self.gate.wait()


class PauseGateWriter(MemoryWriter):
    """Provide a writer that can hold the next drain until released."""

    def __init__(self) -> None:
        """Initialize the writer with an open gate."""
        super().__init__()
        self.blocked = asyncio.Event()
        self.gate = asyncio.Event()
        self._block_next = False

    def block_next_drain(self) -> None:
        """Hold the next drain until the test releases the gate."""
        self._block_next = True

    async def drain(self) -> None:
        """Block once when requested to simulate a slow leading-pause write."""
        if self._block_next:
            self._block_next = False
            self.blocked.set()
            await self.gate.wait()


def test_audio_to_pcm_clips_and_sanitizes() -> None:
    """Test audio to pcm clips and sanitizes."""
    pcm = np.frombuffer(
        _audio_to_pcm_bytes(np.array([-2.0, -1.0, 0.0, 1.0, 2.0, np.nan, np.inf])),
        dtype="<i2",
    )
    assert pcm.tolist() == [-32767, -32767, 0, 32767, 32767, 0, 32767]
    assert _audio_to_pcm_bytes(np.array([], dtype=np.float32)) == b""


def test_next_pcm_chunk_converts_audio_and_uses_completion_marker() -> None:
    """Test next PCM chunk converts audio and marks iterator completion."""
    iterator = iter([np.array([1], dtype=np.float32)])
    has_chunk, pcm, engine_seconds, pcm_seconds = _next_pcm_chunk(iterator)
    assert has_chunk is True
    assert pcm == np.array([32767], dtype="<i2").tobytes()
    assert engine_seconds >= 0
    assert pcm_seconds >= 0
    assert _next_pcm_chunk(iterator)[:2] == (False, None)


async def test_tts_describe_and_unknown_event() -> None:
    """Test tts describe and unknown event."""
    handler, writer = make_handler()
    assert await handler.handle_event(Describe().event()) is True
    assert await handler.handle_event(Event(type="select-program")) is True
    assert written_events(writer)[0].type == "info"


@pytest.mark.parametrize(
    "event",
    [
        Event(type="synthesize", data={}),
        Event(type="synthesize", data={"text": 1}),
        Synthesize(text=" ").event(),
        Synthesize(text="plain", text_format=SynthesizeTextFormat.SSML).event(),
        Event(type="synthesize", data={"text": "plain", "voice": {"name": 1}}),
    ],
)
async def test_tts_rejects_invalid_requests(event: Event) -> None:
    """Test tts rejects invalid requests."""
    handler, writer = make_handler()
    assert await handler.handle_event(event) is False
    assert [item.type for item in written_events(writer)] == ["error", "audio-start", "audio-stop"]


async def test_tts_enforces_text_limit() -> None:
    """Test tts enforces text limit."""
    handler, writer = make_handler(max_text_chars=3)
    assert await handler.handle_event(Synthesize(text="long").event()) is False
    assert written_events(writer)[0].data["code"] == "text-too-long"


async def test_tts_passes_wyoming_voice_name_to_engine() -> None:
    """Test tts passes wyoming voice name to engine."""
    engine = FakeTTS()
    handler, writer = make_handler(engine)
    request = Synthesize(text="Xin chào", voice=SynthesizeVoice(name="voice-a")).event()
    assert await handler.handle_event(request) is False
    assert engine.calls == [("Xin chào", "voice-a")]
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]


async def test_tts_resolves_voice_by_catalog_id() -> None:
    """Test a catalog voice ID resolves to its display name before dispatch."""
    engine = FakeTTS()
    engine._preset_voices = {
        DEFAULT_NGHITTS_VOICE.name: {"description": f"{TtsProvider.NGHITTS} voice"}
    }
    handler, writer = make_handler(engine)
    request = Synthesize(
        text="Xin chào", voice=SynthesizeVoice(name=DEFAULT_NGHITTS_VOICE.id)
    ).event()
    assert await handler.handle_event(request) is False
    assert engine.calls == [("Xin chào", DEFAULT_NGHITTS_VOICE.name)]
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]


async def test_tts_rejects_a_catalog_id_not_configured_on_this_engine() -> None:
    """Test a real catalog voice ID that isn't one of the configured voices still fails."""
    unconfigured_voice = get_voice("chieu-thanh")
    engine = FakeTTS()
    handler, writer = make_handler(engine)
    request = Synthesize(text="Xin chào", voice=SynthesizeVoice(name=unconfigured_voice.id)).event()
    assert await handler.handle_event(request) is False
    assert engine.calls == []
    assert written_events(writer)[0].data["code"] == "invalid-request"


async def test_tts_logs_real_time_factor_for_one_shot_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test TTS logs the real-time factor for a one-shot request."""
    handler, _ = make_handler(FakeTTS([np.zeros(ZeroTtsAudio.SAMPLE_RATE, dtype=np.float32)]))

    with caplog.at_level(logging.INFO, logger="wyoming_vietnamese.tts"):
        await handler.handle_event(Synthesize(text="Xin chào").event())

    assert any(
        "Completed TTS request:" in message
        and "audio_seconds=1.000" in message
        and "real_time_factor=" in message
        for message in caplog.messages
    )


async def test_tts_rejects_unknown_voice() -> None:
    """Test unavailable voices fail instead of silently changing the speaker."""
    engine = FakeTTS()
    handler, writer = make_handler(engine)
    request = Synthesize(text="Xin chào", voice=SynthesizeVoice(name="missing")).event()
    assert await handler.handle_event(request) is False
    assert engine.calls == []
    assert written_events(writer)[0].data["code"] == "invalid-request"


async def test_tts_validates_language_and_speaker_selectors() -> None:
    """Test advertised languages work and unsupported selectors never silently fall back."""
    engine = FakeTTS()
    handler, _ = make_handler(engine)
    vietnamese = Synthesize(
        text="Xin chào", voice=SynthesizeVoice(language=VIETNAMESE_LANGUAGE)
    ).event()
    assert await handler.handle_event(vietnamese) is False
    assert engine.calls == [("Xin chào", None)]

    engine = FakeTTS()
    handler, _ = make_handler(engine)
    regional = Synthesize(text="Xin chào", voice=SynthesizeVoice(language="vi-VN")).event()
    assert await handler.handle_event(regional) is False
    assert engine.calls == [("Xin chào", None)]

    engine = FakeTTS()
    handler, writer = make_handler(engine)
    malformed = Synthesize(text="Xin chào", voice=SynthesizeVoice(language="vi-VIETNAM")).event()
    assert await handler.handle_event(malformed) is False
    assert engine.calls == []
    assert written_events(writer)[0].data["code"] == "invalid-request"

    engine = FakeTTS()
    handler, writer = make_handler(engine)
    english = Synthesize(text="Hello", voice=SynthesizeVoice(language="en")).event()
    assert await handler.handle_event(english) is False
    assert engine.calls == []
    assert written_events(writer)[0].data["code"] == "invalid-request"

    engine = FakeTTS()
    handler, writer = make_handler(engine)
    speaker = Synthesize(
        text="Xin chào",
        voice=SynthesizeVoice(name="voice-a", speaker="speaker-a"),
    ).event()
    assert await handler.handle_event(speaker) is False
    assert engine.calls == []
    assert written_events(writer)[0].data["code"] == "invalid-request"


async def test_tts_streams_text_by_sentence_and_ignores_compatibility_request() -> None:
    """Test tts streams text by sentence and ignores compatibility request."""
    engine = FakeTTS()
    handler, writer = make_handler(engine)
    start = SynthesizeStart(voice=SynthesizeVoice(name="voice-a")).event()
    assert await handler.handle_event(start) is True

    assert await handler.handle_event(SynthesizeChunk(text="Xin ch").event()) is True
    assert engine.calls == []
    assert await handler.handle_event(SynthesizeChunk(text="ào. Tiếp").event()) is True
    assert engine.calls == [("Xin chào.", "voice-a")]

    compatibility = Synthesize(text="Xin chào. Tiếp").event()
    assert await handler.handle_event(compatibility) is True
    assert engine.calls == [("Xin chào.", "voice-a")]

    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert engine.calls == [
        ("Xin chào.", "voice-a"),
        ("Tiếp", "voice-a"),
    ]
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "audio-chunk",
        "audio-chunk",
        "audio-stop",
        "synthesize-stopped",
    ]


async def test_tts_stream_completes_when_segment_has_no_speakable_text() -> None:
    """Test an explicitly empty segment keeps the pause for the next readable segment."""
    engine = EmptyPunctuationTTS(
        [np.array([0.5], dtype=np.float32)],
        empty_texts={"Không đọc."},
    )
    handler, writer = make_handler(engine, paragraph_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu cuối.\nKhông đọc.").event()) is True
    assert engine.calls == [("Câu cuối.", None), ("Không đọc.", None)]
    assert await handler.handle_event(SynthesizeChunk(text=" Tiếp theo.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert engine.calls == [("Câu cuối.", None), ("Không đọc.", None), ("Tiếp theo.", None)]
    event_types = [event.type for event in written_events(writer)]
    assert "error" not in event_types
    assert event_types[-2:] == ["audio-stop", "synthesize-stopped"]
    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_defers_pause_for_an_accepted_empty_segment_until_audio() -> None:
    """Test a silent accepted segment keeps its stronger pause for the next speech."""
    engine = EmptyPunctuationTTS(
        [np.array([0.5], dtype=np.float32)],
        empty_texts={"Không đọc."},
    )
    handler, writer = make_handler(
        engine,
        sentence_silence_ms=100,
        paragraph_silence_ms=200,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một. Không đọc.\n").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=" Tiếp theo.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_pause = _silence_pcm(200, engine.sample_rate)
    assert engine.calls == [
        ("Câu một.", None),
        ("Không đọc.", None),
        ("Tiếp theo.", None),
    ]
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech + paragraph_pause + speech


async def test_tts_does_not_leave_padding_after_a_silent_final_segment() -> None:
    """Test a silent accepted final segment does not write the pending pause."""
    engine = EmptyPunctuationTTS(
        [np.array([0.5], dtype=np.float32)],
        empty_texts={"Không đọc."},
    )
    handler, writer = make_handler(
        engine,
        sentence_silence_ms=100,
        paragraph_silence_ms=200,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một. Không đọc.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech


async def test_tts_stream_continues_after_unmarked_punctuation_segment() -> None:
    """Test a punctuation-only segment without an empty marker does not abort the stream."""
    engine = SilentPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, paragraph_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu cuối.\n...").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=" Tiếp theo.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert engine.calls == [("Câu cuối.", None), ("...", None), ("Tiếp theo.", None)]
    event_types = [event.type for event in written_events(writer)]
    assert "error" not in event_types
    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = _silence_pcm(100, engine.sample_rate)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_upgrades_an_empty_segment_boundary_to_paragraph() -> None:
    """Test an empty punctuation segment can strengthen the pending pause."""
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="...\n").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_does_not_pad_before_first_speech_after_an_empty_segment() -> None:
    """Test a leading empty paragraph segment cannot create a pause out of nothing."""
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, paragraph_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="...\n").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech


async def test_tts_upgrades_an_empty_segment_boundary_to_sentence() -> None:
    """Test an empty punctuation segment can strengthen a clause pause to a sentence."""
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        sentence_silence_ms=100,
        clause_silence_ms=50,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu thứ nhất rất dài,").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="...").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    sentence_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech + sentence_silence + speech


async def test_tts_stream_skips_a_segment_of_empty_arrays() -> None:
    """Test empty arrays are ignored when speech follows in the same segment."""
    engine = EmptyLeadingArrayTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))


async def test_tts_rejects_stream_with_only_empty_arrays() -> None:
    """Test empty waveforms without an explicit empty-text signal fail inference."""
    engine = EmptyArrayTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="...").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is False
    events = written_events(writer)
    assert any(
        event.type == "error" and event.data["code"] == "inference-failed" for event in events
    )


async def test_tts_rejects_speakable_stream_with_only_empty_arrays() -> None:
    """Test a speakable segment made only of empty arrays fails on its chunk."""
    engine = EmptyArrayTTS([np.array([], dtype=np.float32), np.array([], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào.").event()) is False
    events = written_events(writer)
    assert any(
        event.type == "error" and event.data["code"] == "inference-failed" for event in events
    )


async def test_tts_rejects_stream_with_only_silent_speech() -> None:
    """Test a speakable segment that produces no audio still fails inference."""
    engine = FakeTTS(chunks=[])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào.").event()) is False
    events = written_events(writer)
    assert any(
        event.type == "error" and event.data["code"] == "inference-failed" for event in events
    )


async def test_tts_rejects_stream_with_only_unpronounceable_text() -> None:
    """Test a stream that never produces audio fails instead of completing silently."""
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="...").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is False
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "error",
        "audio-stop",
        "synthesize-stopped",
    ]


async def test_tts_rejects_stream_with_only_unpronounceable_final_text() -> None:
    """Test an unpronounceable final tail fails without a duplicate audio-stop."""
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=",").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is False
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "error",
        "audio-stop",
        "synthesize-stopped",
    ]


async def test_tts_replays_pending_pause_before_cached_segment() -> None:
    """Test a cached segment still receives the pause held across an empty segment."""
    cache = BoundedLruCache[bytes, bytes](
        max_entries=10,
        max_bytes=1024 * 1024,
        max_item_bytes=1024 * 1024,
        max_idle_seconds=60,
    )
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    first_handler, first_writer = make_handler(
        engine,
        cache=cache,
        paragraph_silence_ms=100,
    )
    assert await first_handler.handle_event(SynthesizeStart().event()) is True
    assert await first_handler.handle_event(SynthesizeChunk(text="Câu cuối.\n...").event()) is True
    assert await first_handler.handle_event(SynthesizeChunk(text=" Tiếp theo.").event()) is True
    assert await first_handler.handle_event(SynthesizeStop().event()) is True

    expected = written_audio(first_writer)
    assert engine.calls == [("Câu cuối.", None), ("...", None), ("Tiếp theo.", None)]

    second_handler, second_writer = make_handler(
        engine,
        cache=cache,
        paragraph_silence_ms=100,
    )
    assert await second_handler.handle_event(SynthesizeStart().event()) is True
    assert await second_handler.handle_event(SynthesizeChunk(text="Câu cuối.\n...").event()) is True
    assert await second_handler.handle_event(SynthesizeChunk(text=" Tiếp theo.").event()) is True
    assert await second_handler.handle_event(SynthesizeStop().event()) is True

    assert engine.calls == [
        ("Câu cuối.", None),
        ("...", None),
        ("Tiếp theo.", None),
        ("...", None),
    ]
    assert written_audio(second_writer) == expected


async def test_tts_defers_pending_pause_until_the_next_audio_chunk() -> None:
    """Test a pending pause waits for speech so a silent segment cannot emit padding."""
    engine = BlockingSecondSegmentTTS()
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.").event()) is True

    request = asyncio.create_task(handler.handle_event(SynthesizeChunk(text=" Câu hai.").event()))
    try:
        assert await asyncio.to_thread(engine.second_started.wait, 1)
        speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
        pause = _silence_pcm(100, engine.sample_rate)
        # The second inference is blocked before producing PCM, so the pause
        # owed to it has not been written yet.
        assert written_audio(writer) == speech
    finally:
        engine.release_second.set()
    assert await asyncio.wait_for(request, timeout=1) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert written_audio(writer) == speech + pause + speech


def written_audio(writer: asyncio.StreamWriter) -> bytes:
    """Concatenate the PCM payload of every written audio chunk."""
    return b"".join(
        AudioChunk.from_event(event).audio
        for event in written_events(writer)
        if AudioChunk.is_type(event.type)
    )


def test_boundary_kind_classifies_trailing_punctuation() -> None:
    """Test segment boundaries are classified by their final punctuation."""
    assert _boundary_kind("Xin chào.") == "sentence"
    assert _boundary_kind("Thật sao?!  ") == "sentence"
    assert _boundary_kind('Anh ấy nói "vâng."') == "sentence"
    assert _boundary_kind("Ngày mai,") == "clause"
    assert _boundary_kind("Ngày mai, ] )") == "clause"
    assert _boundary_kind("Xin chào. ] )") == "sentence"
    assert _boundary_kind("Sài Gòn \u2013") == "clause"
    assert _boundary_kind("Sài Gòn \u2014") == "clause"
    assert _boundary_kind("Tuyến đường Sài Gòn\u2013") == "clause"
    assert _boundary_kind("Tuyến đường Sài Gòn\u2014") == "clause"
    assert _boundary_kind('Tuyến đường Sài Gòn\u2013"') == "clause"
    assert _boundary_kind("Tuyến đường Sài Gòn\u2014'") == "clause"
    assert _boundary_kind("Sài Gòn\u2013Hà Nội") == "none"
    assert _boundary_kind("Sài Gòn\u2014Hà Nội") == "none"
    assert _boundary_kind("một; hai") == "none"
    assert _boundary_kind("   ") == "none"
    assert _boundary_kind("Đoạn một", "\n") == "paragraph"
    assert _boundary_kind("Câu một.", "\n\n") == "paragraph"
    assert _boundary_kind("Đoạn một\nĐoạn hai,") == "clause"
    assert _boundary_kind("Đoạn một\nĐoạn hai.") == "sentence"
    assert _boundary_kind("Đoạn một\nĐoạn hai") == "none"


def test_silence_pcm_matches_requested_duration() -> None:
    """Test silence padding is sized from the engine sample rate."""
    assert _silence_pcm(0, NghiTtsAudio.SAMPLE_RATE) == b""
    assert _silence_pcm(100, NghiTtsAudio.SAMPLE_RATE) == bytes(2205 * TtsAudio.SAMPLE_WIDTH)
    with pytest.raises(ValueError, match="must not be negative"):
        _silence_pcm(-1, NghiTtsAudio.SAMPLE_RATE)


async def test_tts_pads_deterministic_boundary_pauses() -> None:
    """Test consecutive sentence, clause, and paragraph boundaries receive exact pauses."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        clause_silence_ms=100,
        sentence_silence_ms=200,
        paragraph_silence_ms=300,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    text = "Một hai ba bốn năm sáu, bảy tám chín mười. Mười một mười hai.\n\nMười ba mười bốn"
    assert await handler.handle_event(SynthesizeChunk(text=text).event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    clause_bytes = round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH
    sentence_bytes = round(engine.sample_rate * 0.200) * TtsAudio.SAMPLE_WIDTH
    paragraph_bytes = round(engine.sample_rate * 0.300) * TtsAudio.SAMPLE_WIDTH
    audio = written_audio(writer)
    assert audio == (
        speech
        + bytes(clause_bytes)
        + speech
        + bytes(sentence_bytes)
        + speech
        + bytes(paragraph_bytes)
        + speech
    )
    pause_lengths = [len(part) for part in audio.split(speech) if part]
    assert pause_lengths == [clause_bytes, sentence_bytes, paragraph_bytes]


@pytest.mark.parametrize(
    ("clause_silence_ms", "sentence_silence_ms", "paragraph_silence_ms"),
    [
        (0, 0, 0),
        (0, 200, 300),
        (100, 0, 300),
        (100, 200, 0),
    ],
)
async def test_tts_pads_zero_duration_boundary_pauses(
    clause_silence_ms: int,
    sentence_silence_ms: int,
    paragraph_silence_ms: int,
) -> None:
    """Test zero-duration pauses insert no extra PCM bytes for boundary tiers."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        clause_silence_ms=clause_silence_ms,
        sentence_silence_ms=sentence_silence_ms,
        paragraph_silence_ms=paragraph_silence_ms,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    text = "Một hai ba bốn năm sáu, bảy tám chín mười. Mười một mười hai.\n\nMười ba mười bốn"
    assert await handler.handle_event(SynthesizeChunk(text=text).event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    assert engine.calls == [
        ("Một hai ba bốn năm sáu,", None),
        ("bảy tám chín mười.", None),
        ("Mười một mười hai.", None),
        ("Mười ba mười bốn", None),
    ]
    clause_silence = bytes(
        round(engine.sample_rate * (clause_silence_ms / 1000)) * TtsAudio.SAMPLE_WIDTH
    )
    sentence_silence = bytes(
        round(engine.sample_rate * (sentence_silence_ms / 1000)) * TtsAudio.SAMPLE_WIDTH
    )
    paragraph_silence = bytes(
        round(engine.sample_rate * (paragraph_silence_ms / 1000)) * TtsAudio.SAMPLE_WIDTH
    )

    expected_audio = (
        speech + clause_silence + speech + sentence_silence + speech + paragraph_silence + speech
    )
    audio = written_audio(writer)
    assert audio == expected_audio

    expected_pause_lengths = [
        len(silence) for silence in (clause_silence, sentence_silence, paragraph_silence) if silence
    ]
    pause_lengths = [len(part) for part in audio.split(speech) if part]
    assert pause_lengths == expected_pause_lengths


async def test_tts_pads_line_breaks_as_paragraph_boundaries() -> None:
    """Test unpunctuated lines are separated by paragraph silence instead of being bare."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Một\nHai\nBa").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    silence = bytes(round(engine.sample_rate * 0.1) * TtsAudio.SAMPLE_WIDTH)
    assert engine.calls == [("Một", None), ("Hai", None), ("Ba", None)]
    assert written_audio(writer) == speech + silence + speech + silence + speech


async def test_tts_pads_paragraph_silence_when_newline_arrives_in_later_chunk() -> None:
    """Test paragraph silence is padded when the line break arrives in a separate chunk."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Đoạn thứ nhất").event()) is True
    assert engine.calls == []

    assert await handler.handle_event(SynthesizeChunk(text="\n\n").event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None)]

    assert await handler.handle_event(SynthesizeChunk(text="Đoạn thứ hai").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None), ("Đoạn thứ hai", None)]

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_pads_paragraph_silence_when_leading_newline_arrives_in_later_chunk() -> None:
    """Test a paragraph break at the start of a chunk upgrades the pending pause."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.").event()) is True

    assert await handler.handle_event(SynthesizeChunk(text="\nCâu hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_upgrades_a_zero_length_sentence_pause_to_paragraph() -> None:
    """Test a tracked sentence boundary upgrades even when its pause has no bytes."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=0,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.").event()) is True

    assert await handler.handle_event(SynthesizeChunk(text="\nCâu hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_upgrades_to_paragraph_when_nbsp_precedes_a_line_break() -> None:
    """Test non-breaking whitespace before a line break still upgrades the pause."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.").event()) is True

    assert await handler.handle_event(SynthesizeChunk(text="\u00a0\nCâu hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_pads_paragraph_silence_when_crlf_split_across_chunks() -> None:
    """Test paragraph silence is padded when CRLF is split across chunk boundaries."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Đoạn thứ nhất\r").event()) is True
    assert engine.calls == []

    assert await handler.handle_event(SynthesizeChunk(text="\nĐoạn thứ hai").event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None)]

    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None), ("Đoạn thứ hai", None)]

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


async def test_tts_pads_paragraph_silence_when_repeated_newlines_span_chunks() -> None:
    """Test paragraph silence is padded without extra pauses when newlines span chunks."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Đoạn thứ nhất\n").event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None)]

    assert await handler.handle_event(SynthesizeChunk(text="\n\nĐoạn thứ hai").event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None)]

    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert engine.calls == [("Đoạn thứ nhất", None), ("Đoạn thứ hai", None)]

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


@pytest.mark.parametrize(
    "chunks",
    [("Câu một.\rCâu hai.",), ("Câu một.\r", "Câu hai.")],
)
async def test_tts_classifies_lone_carriage_return_as_a_sentence_pause(
    chunks: tuple[str, ...],
) -> None:
    """Test a lone CR keeps its sentence classification across chunk boundaries."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    for chunk in chunks:
        assert await handler.handle_event(SynthesizeChunk(text=chunk).event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    sentence_silence = bytes(round(engine.sample_rate * 0.050) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + sentence_silence + speech


async def test_tts_pads_sentence_pause_between_streamed_segments() -> None:
    """Test a sentence pause separates streamed segments but never trails the reply."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào. Tạm biệt").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    silence = bytes(round(engine.sample_rate * 0.1) * TtsAudio.SAMPLE_WIDTH)
    assert engine.calls == [("Xin chào.", None), ("Tạm biệt", None)]
    assert written_audio(writer) == speech + silence + speech


async def test_tts_skips_boundary_pause_when_chunks_are_not_sentences() -> None:
    """Test boundary pauses are skipped for engines where chunks are not sentences."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)], chunks_are_sentences=False)
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào. Tạm biệt").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    assert engine.calls == [("Xin chào.", None), ("Tạm biệt", None)]
    assert written_audio(writer) == speech + speech


async def test_tts_pads_shorter_pause_after_clause_punctuation() -> None:
    """Test clause boundaries use their own shorter pause."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, sentence_silence_ms=100, clause_silence_ms=20)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    chunk = SynthesizeChunk(text="Ngày mai trời đẹp, chúng ta đi").event()
    assert await handler.handle_event(chunk) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    silence = bytes(round(engine.sample_rate * 0.02) * TtsAudio.SAMPLE_WIDTH)
    assert engine.calls == [("Ngày mai trời đẹp,", None), ("chúng ta đi", None)]
    assert written_audio(writer) == speech + silence + speech


async def test_tts_pads_between_engine_sentence_chunks() -> None:
    """Test one-shot synthesis separates the sentences the engine returns."""
    engine = FakeTTS(
        [
            np.array([0.5], dtype=np.float32),
            np.array([0.25], dtype=np.float32),
        ]
    )
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert await handler.handle_event(Synthesize(text="Xin chào. Tạm biệt.").event()) is False

    silence = bytes(round(engine.sample_rate * 0.1) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == (
        _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
        + silence
        + _audio_to_pcm_bytes(np.array([0.25], dtype=np.float32))
    )


async def test_tts_omits_silence_between_subsentence_engine_chunks() -> None:
    """Test engines with progressive sub-sentence chunks omit inter-chunk silence."""
    engine = FakeTTS(
        [
            np.array([0.5], dtype=np.float32),
            np.array([0.25], dtype=np.float32),
        ],
        chunks_are_sentences=False,
    )
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert handler.chunks_are_sentences is False
    assert await handler.handle_event(Synthesize(text="Xin chào. Tạm biệt.").event()) is False

    assert written_audio(writer) == (
        _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
        + _audio_to_pcm_bytes(np.array([0.25], dtype=np.float32))
    )


async def test_tts_omits_padding_when_silence_is_disabled() -> None:
    """Test zero-length pauses keep the audio stream free of padding chunks."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, sentence_silence_ms=0)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào. Tạm biệt").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    assert written_audio(writer) == speech + speech


async def test_tts_logs_aggregate_timings_without_chunk_noise(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test tts logs aggregate timings without chunk noise."""
    handler, _ = make_handler()
    with caplog.at_level(logging.DEBUG, logger="wyoming_vietnamese.tts"):
        await handler.handle_event(SynthesizeStart().event())
        await handler.handle_event(SynthesizeChunk(text="Xin chào.").event())
        await handler.handle_event(SynthesizeStop().event())

    messages = caplog.messages
    assert any("TTS step=text-stream-start" in message for message in messages)
    assert all("TTS step=text-chunk" not in message for message in messages)
    assert any("TTS step=sentence-ready" in message for message in messages)
    assert any(
        "TTS step=queue-acquired" in message and "wait_ms=" in message for message in messages
    )
    assert all("TTS step=engine-chunk" not in message for message in messages)
    assert any(
        "TTS step=segment-complete" in message and "first_audio_ms=" in message
        for message in messages
    )
    assert any(
        "Completed streaming TTS request:" in message
        and "receive_ms=" in message
        and "handle_ms=" in message
        and "real_time_factor=" in message
        for message in messages
    )


async def test_tts_logs_all_written_pause_bytes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test the completion log counts a leading pause that was actually written."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    with caplog.at_level(logging.DEBUG, logger="wyoming_vietnamese.tts"):
        await handler.handle_event(SynthesizeStart().event())
        await handler.handle_event(SynthesizeChunk(text="Câu một.").event())
        await handler.handle_event(SynthesizeChunk(text="Câu hai.").event())
        await handler.handle_event(SynthesizeStop().event())

    pause = _silence_pcm(100, engine.sample_rate)
    pause_values = []
    for record in caplog.records:
        message = record.getMessage()
        if "TTS step=segment-complete" not in message:
            continue
        pause_values.extend(
            int(field.partition("=")[2])
            for field in message.split()
            if field.startswith("pause_bytes=")
        )
    assert pause_values == [0, len(pause)]
    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    assert written_audio(writer) == speech + pause + speech


@pytest.mark.parametrize(
    "event",
    [
        SynthesizeChunk(text="orphan").event(),
        SynthesizeStop().event(),
        Event(type="synthesize-start", data={"voice": {"name": 1}}),
        SynthesizeStart(voice=SynthesizeVoice(language="en")).event(),
        SynthesizeStart(voice=SynthesizeVoice(name="voice-a", speaker="speaker-a")).event(),
    ],
)
async def test_tts_rejects_invalid_stream_order_or_start(event: Event) -> None:
    """Test tts rejects invalid stream order or start."""
    handler, writer = make_handler()
    assert await handler.handle_event(event) is False
    assert [item.type for item in written_events(writer)] == [
        "error",
        "audio-start",
        "audio-stop",
        "synthesize-stopped",
    ]


async def test_tts_rejects_invalid_stream_format_and_chunk() -> None:
    """Test tts rejects invalid stream format and chunk."""
    handler, writer = make_handler()
    start = SynthesizeStart(text_format=SynthesizeTextFormat.SSML).event()
    assert await handler.handle_event(start) is False
    assert written_events(writer)[0].data["code"] == "unsupported-text-format"

    handler, writer = make_handler()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(Event(type="synthesize-chunk", data={})) is False
    assert written_events(writer)[0].data["code"] == "invalid-request"


async def test_tts_rejects_duplicate_or_empty_stream() -> None:
    """Test tts rejects duplicate or empty stream."""
    handler, writer = make_handler()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeStart().event()) is False
    assert written_events(writer)[0].data["code"] == "invalid-event-order"

    handler, writer = make_handler()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is False
    assert written_events(writer)[0].data["code"] == "empty-text"


async def test_tts_enforces_stream_text_limit() -> None:
    """Test tts enforces stream text limit."""
    handler, writer = make_handler(max_text_chars=5)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="xin").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=" chào").event()) is False
    assert written_events(writer)[0].data["code"] == "text-too-long"


async def test_tts_contains_streaming_inference_failure() -> None:
    """Test tts contains streaming inference failure."""
    handler, writer = make_handler(FakeTTS(fail=True))
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Đây là lỗi. Sau").event()) is False
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "error",
        "audio-stop",
        "synthesize-stopped",
    ]


async def test_tts_disconnect_releases_stream_buffer() -> None:
    """Test tts disconnect releases stream buffer."""
    handler, _ = make_handler()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="unfinished").event()) is True
    await handler.disconnect()
    assert handler.is_streaming is False
    assert handler.stream_text_chars == 0
    assert handler.sentence_boundary.finish() == ""


async def test_tts_streams_and_splits_large_pcm_chunks() -> None:
    """Test tts streams and splits large pcm chunks."""
    engine = FakeTTS(
        [
            np.array([np.nan, -2.0, 2.0], dtype=np.float32),
            np.zeros(3000, dtype=np.float32),
        ]
    )
    handler, writer = make_handler(engine)
    assert await handler.handle_event(Synthesize(text="Audio").event()) is False
    events = written_events(writer)
    chunks = [event for event in events if event.type == "audio-chunk"]
    assert events[0].type == "audio-start"
    assert events[-1].type == "audio-stop"
    assert len(chunks) == 3
    assert sum(len(event.payload or b"") for event in chunks) == 6006


async def test_tts_pcm_conversion_runs_outside_event_loop_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test TTS PCM conversion does not stall transport event processing."""
    conversion_threads: list[int] = []

    def record_conversion(audio: np.ndarray) -> bytes:
        """Record the conversion worker before delegating to the real converter."""
        conversion_threads.append(threading.get_ident())
        return _audio_to_pcm_bytes(audio)

    monkeypatch.setattr("wyoming_vietnamese.tts._audio_to_pcm_bytes", record_conversion)
    event_loop_thread = threading.get_ident()
    handler, _ = make_handler(FakeTTS([np.zeros(3000, dtype=np.float32)]))
    assert await handler.handle_event(Synthesize(text="Audio").event()) is False
    assert conversion_threads
    assert all(thread_id != event_loop_thread for thread_id in conversion_threads)


@pytest.mark.parametrize("engine", [FakeTTS(chunks=[]), FakeTTS(fail=True)])
async def test_tts_contains_empty_or_failed_inference(engine: FakeTTS) -> None:
    """Test tts contains empty or failed inference."""
    handler, writer = make_handler(engine)
    assert await handler.handle_event(Synthesize(text="Failure").event()) is False
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "error",
        "audio-stop",
    ]


async def test_tts_rejects_output_made_only_of_empty_arrays() -> None:
    """Test empty arrays cannot turn generated sentence silence into speech."""
    engine = FakeTTS([np.array([], dtype=np.float32), np.array([], dtype=np.float32)])
    handler, writer = make_handler(engine, sentence_silence_ms=100)
    assert await handler.handle_event(Synthesize(text="...").event()) is False
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "error",
        "audio-stop",
    ]


async def test_tts_rejects_one_shot_with_no_pronounceable_text() -> None:
    """Test a one-shot request with no phonemes fails instead of reporting silence."""
    engine = EmptyPunctuationTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(Synthesize(text="...").event()) is False
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "error",
        "audio-stop",
    ]


async def test_tts_reports_busy_queue() -> None:
    """Test tts reports busy queue."""
    lock = asyncio.Lock()
    await lock.acquire()
    handler, writer = make_handler(lock=lock, queue_timeout=0.001)
    assert await handler.handle_event(Synthesize(text="Busy").event()) is False
    lock.release()
    assert written_events(writer)[0].data["code"] == "server-busy"


async def test_tts_slow_client_does_not_retain_inference_lock() -> None:
    """Test tts slow client does not retain inference lock."""
    lock = asyncio.Lock()
    engine = FakeTTS([np.zeros(512, dtype=np.float32)])
    gated_writer = GatedWriter()
    first, _ = make_handler(
        engine,
        lock=lock,
        writer=gated_writer,
        write_timeout=1,
    )
    first_request = asyncio.create_task(first.handle_event(Synthesize(text="First").event()))

    for _ in range(100):
        if engine.calls and not lock.locked():
            break
        await asyncio.sleep(0.001)
    assert engine.calls == [("First", None)]
    assert lock.locked() is False

    second, second_writer = make_handler(engine, lock=lock)
    await asyncio.wait_for(
        second.handle_event(Synthesize(text="Second").event()),
        timeout=0.2,
    )
    assert engine.calls == [("First", None), ("Second", None)]
    assert [event.type for event in written_events(second_writer)] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]

    gated_writer.gate.set()
    await first_request


async def test_tts_ignores_a_compatibility_request_after_the_stream_ended() -> None:
    """Test a trailing compatibility synthesize does not replay the whole reply."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào. Tạm biệt.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    served = list(engine.calls)

    trailing = Synthesize(text="Xin chào. Tạm biệt.").event()
    assert await handler.handle_event(trailing) is True
    assert engine.calls == served
    assert [event.type for event in written_events(writer)] == [
        "audio-start",
        "audio-chunk",
        "audio-chunk",
        "audio-stop",
        "synthesize-stopped",
    ]

    await handler.disconnect()
    assert await handler.handle_event(trailing) is False
    assert len(engine.calls) == len(served) + 1


async def test_tts_stream_lifecycle_phase_is_authoritative() -> None:
    """Test the single lifecycle phase drives both public state views."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, _ = make_handler(engine)
    assert handler.is_streaming is False
    assert handler.stream_lifecycle_served is False

    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert handler.is_streaming is True
    assert handler.stream_lifecycle_served is False

    assert await handler.handle_event(SynthesizeChunk(text="Xin chào.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert handler.is_streaming is False
    assert handler.stream_lifecycle_served is True

    await handler.disconnect()
    assert handler.is_streaming is False
    assert handler.stream_lifecycle_served is False


async def test_tts_ignores_a_duplicate_stream_stop() -> None:
    """Test a duplicate stop after a completed stream is a no-op."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào. Tạm biệt.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    served = list(engine.calls)
    events = [event.type for event in written_events(writer)]

    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert engine.calls == served
    assert [event.type for event in written_events(writer)] == events


async def test_tts_ignores_late_events_after_a_stream_failure() -> None:
    """Test late chunks, stops, and compatibility requests cannot replay a failure."""
    engine = FakeTTS(fail=True)
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Đây là lỗi. Sau").event()) is False
    served = list(engine.calls)
    events = [event.type for event in written_events(writer)]

    assert await handler.handle_event(SynthesizeChunk(text="Nữa.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert await handler.handle_event(Synthesize(text="Đây là lỗi. Sau").event()) is True
    assert engine.calls == served
    assert [event.type for event in written_events(writer)] == events


async def test_tts_stalled_client_releases_the_lock_for_a_long_segment() -> None:
    """Test inference stops waiting on a slow client once a full utterance is queued."""
    lock = asyncio.Lock()
    engine = FakeTTS([np.zeros(60000, dtype=np.float32)])
    gated_writer = GatedWriter()
    stalled, _ = make_handler(engine, lock=lock, writer=gated_writer, write_timeout=5)
    stalled_request = asyncio.create_task(stalled.handle_event(Synthesize(text="Stalled").event()))

    for _ in range(500):
        if engine.calls and not lock.locked():
            break
        await asyncio.sleep(0.001)
    assert engine.calls == [("Stalled", None)]
    assert lock.locked() is False

    other_engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    other, other_writer = make_handler(other_engine, lock=lock)
    await asyncio.wait_for(other.handle_event(Synthesize(text="Other").event()), timeout=1)
    assert [event.type for event in written_events(other_writer)] == [
        "audio-start",
        "audio-chunk",
        "audio-stop",
    ]

    gated_writer.gate.set()
    await stalled_request


async def test_tts_leading_pause_releases_the_first_pcm_slot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a slow leading pause does not starve a producer that has filled the queue."""
    engine = SlotPressureTTS()
    writer = PauseGateWriter()
    handler, stream = make_handler(
        engine,
        writer=writer,
        write_timeout=2,
        paragraph_silence_ms=300,
    )
    producer_tasks: list[asyncio.Task[Any]] = []
    original_produce = TTSEventHandler._produce_audio

    async def record_producer(handler_self: TTSEventHandler, *args: Any, **kwargs: Any) -> None:
        """Record the producer task before it can finish."""
        task = asyncio.current_task()
        if task is not None:
            producer_tasks.append(task)
        await original_produce(handler_self, *args, **kwargs)

    monkeypatch.setattr(TTSEventHandler, "_produce_audio", record_producer)

    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.\n").event()) is True

    producer_tasks.clear()
    writer.block_next_drain()
    # Punctuation-only text keeps the leading pause on the fallback consumer
    # path, where the first PCM slot must be released before the pause write.
    request = asyncio.create_task(handler.handle_event(SynthesizeChunk(text="...\n").event()))
    failed = True
    try:
        await asyncio.wait_for(writer.blocked.wait(), timeout=1)
        assert len(producer_tasks) == 1
        producer = producer_tasks[0]
        await asyncio.wait_for(asyncio.shield(producer), timeout=1)
        assert producer.done()
        failed = False
    finally:
        writer.gate.set()
        if failed:
            request.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await request

    assert await request is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    pause = _silence_pcm(300, engine.sample_rate)
    large_chunk = _audio_to_pcm_bytes(np.full(_PROTOCOL_CHUNK_SAMPLES, 0.5, dtype=np.float32))
    expected = (
        _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
        + pause
        + large_chunk * (TtsAudio.OUTPUT_QUEUE_CHUNKS + 1)
    )
    assert "error" not in [event.type for event in written_events(stream)]
    assert written_audio(stream) == expected


async def test_tts_blocked_leading_pause_releases_the_inference_lock() -> None:
    """Test a pause-blocked producer frees the lock and still completes after the client resumes."""
    lock = asyncio.Lock()
    engine = SlotPressureTTS(overflow_chunks=0)
    writer = PauseGateWriter()
    first, stream = make_handler(
        engine,
        lock=lock,
        writer=writer,
        write_timeout=1,
        queue_timeout=0.05,
        paragraph_silence_ms=300,
    )
    assert await first.handle_event(SynthesizeStart().event()) is True
    assert await first.handle_event(SynthesizeChunk(text="Câu một.\n").event()) is True

    writer.block_next_drain()
    # Punctuation-only text reaches the engine as PCM but is not known to be
    # speakable, so the producer starts before the blocked pause write.
    request = asyncio.create_task(first.handle_event(SynthesizeChunk(text="...\n").event()))
    try:
        await asyncio.wait_for(writer.blocked.wait(), timeout=1)
        for _ in range(500):
            if len(engine.calls) == 2:
                break
            await asyncio.sleep(0.001)
        assert engine.calls == [("Câu một.", None), ("...", None)]
        for _ in range(500):
            if not lock.locked():
                break
            await asyncio.sleep(0.001)
        assert lock.locked() is False
        assert not request.done()

        second_engine = FakeTTS([np.array([0.5], dtype=np.float32)])
        second, second_writer = make_handler(second_engine, lock=lock, queue_timeout=0.05)
        await asyncio.wait_for(
            second.handle_event(Synthesize(text="Second").event()),
            timeout=1,
        )
        assert [event.type for event in written_events(second_writer)] == [
            "audio-start",
            "audio-chunk",
            "audio-stop",
        ]
    except BaseException:
        writer.gate.set()
        with suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(request, timeout=5)
        raise

    writer.gate.set()
    assert await asyncio.wait_for(request, timeout=5) is True
    assert await first.handle_event(SynthesizeStop().event()) is True

    pause = _silence_pcm(300, engine.sample_rate)
    large_chunk = _audio_to_pcm_bytes(np.full(_PROTOCOL_CHUNK_SAMPLES, 0.5, dtype=np.float32))
    expected = (
        _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
        + pause
        + large_chunk * TtsAudio.OUTPUT_QUEUE_CHUNKS
    )
    assert "error" not in [event.type for event in written_events(stream)]
    assert written_audio(stream) == expected


async def test_tts_backpressure_timeout_releases_the_inference_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a stalled leading pause times out backpressure and frees the lock."""
    import wyoming_vietnamese.tts as tts_module

    real_slot = tts_module._acquire_output_slot
    errors: list[_OutputBackpressureError] = []

    async def short_slot(
        output_slots: asyncio.Semaphore,
        abort: asyncio.Event,
        pause_done: asyncio.Event,
        timeout: float,
        pause_progress: asyncio.Event | None = None,
    ) -> bool:
        """Use a short slot timeout while the pause write keeps its longer budget."""
        del timeout
        try:
            return await real_slot(output_slots, abort, pause_done, 0.02, pause_progress)
        except _OutputBackpressureError as exc:
            errors.append(exc)
            raise

    monkeypatch.setattr(tts_module, "_acquire_output_slot", short_slot)
    lock = asyncio.Lock()
    engine = SlotPressureTTS(overflow_chunks=2)
    writer = PauseGateWriter()
    first, stream = make_handler(
        engine,
        lock=lock,
        writer=writer,
        write_timeout=1,
        queue_timeout=0.05,
        paragraph_silence_ms=300,
    )
    assert await first.handle_event(SynthesizeStart().event()) is True
    assert await first.handle_event(SynthesizeChunk(text="Câu một.\n").event()) is True

    writer.block_next_drain()
    # Punctuation-only text keeps the leading pause on the fallback consumer
    # path so the producer slot timeout is still exercised.
    request = asyncio.create_task(first.handle_event(SynthesizeChunk(text="...\n").event()))
    held_audio = b""
    try:
        await asyncio.wait_for(writer.blocked.wait(), timeout=1)
        held_audio = written_audio(stream)
        for _ in range(500):
            if not lock.locked():
                break
            await asyncio.sleep(0.001)
        assert lock.locked() is False

        second_engine = FakeTTS([np.array([0.5], dtype=np.float32)])
        second, second_writer = make_handler(second_engine, lock=lock, queue_timeout=0.05)
        await asyncio.wait_for(
            second.handle_event(Synthesize(text="Second").event()),
            timeout=1,
        )
        assert [event.type for event in written_events(second_writer)] == [
            "audio-start",
            "audio-chunk",
            "audio-stop",
        ]
    finally:
        writer.gate.set()
        with suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(request, timeout=5)

    assert errors
    assert held_audio.endswith(bytes(TtsAudio.CHUNK_SIZE))
    assert "error" in [event.type for event in written_events(stream)]


async def test_acquire_output_slot_uses_an_available_slot() -> None:
    """Test an immediately available slot is acquired without waiting."""
    slots = asyncio.Semaphore(1)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    assert await _acquire_output_slot(slots, abort, pause_done, timeout=10) is True
    assert slots.locked() is True
    slots.release()


async def test_acquire_output_slot_bounds_a_stalled_pause() -> None:
    """Test a stalled leading pause cannot keep the producer waiting indefinitely."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    acquire = asyncio.create_task(_acquire_output_slot(slots, abort, pause_done, timeout=0.02))

    with pytest.raises(_OutputBackpressureError):
        await asyncio.wait_for(acquire, timeout=1)


async def test_acquire_output_slot_renews_timeout_after_pause_wait() -> None:
    """Test a slot freed after the original deadline is still acquired."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    loop = asyncio.get_running_loop()
    timeout = 0.2
    started = loop.time()
    acquire = asyncio.create_task(_acquire_output_slot(slots, abort, pause_done, timeout=timeout))

    await asyncio.sleep(timeout)
    pause_done.set()
    await asyncio.sleep(timeout * 0.1)
    assert loop.time() - started > timeout
    assert not acquire.done()

    slots.release()
    assert await asyncio.wait_for(acquire, timeout=1) is True


async def test_acquire_output_slot_extends_while_pause_makes_progress(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a multi-write pause is not mistaken for a stalled client."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    progress = asyncio.Event()
    timeout = 0.05
    real_wait = asyncio.wait
    elapsed = 0.0
    deliveries = 0

    async def ticking_wait(tasks: Any, **kwargs: Any) -> Any:
        """Deliver progress at each known pause wait."""
        nonlocal elapsed, deliveries
        if kwargs.get("timeout") is not None and not pause_done.is_set():
            elapsed += timeout
            deliveries += 1
            progress.set()
            await asyncio.sleep(0)
            done = {task for task in tasks if task.done()}
            return done, set(tasks) - done
        return await real_wait(tasks, **kwargs)

    monkeypatch.setattr(asyncio, "wait", ticking_wait)
    acquire = asyncio.create_task(_acquire_output_slot(slots, abort, pause_done, timeout, progress))

    for _ in range(1000):
        if elapsed > timeout and deliveries > 1:
            break
        await asyncio.sleep(0)
    assert deliveries > 1
    assert elapsed > timeout
    assert not acquire.done()

    pause_done.set()
    slots.release()
    assert await asyncio.wait_for(acquire, timeout=1) is True


async def test_acquire_output_slot_renews_timeout_after_pause_completion_in_slot_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a pause completing during the slot wait starts a fresh slot timeout."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    timeout = 0.2
    slot_wait_started = asyncio.Event()
    wait_calls = 0
    real_wait = asyncio.wait

    async def tracked_wait(tasks: Any, **kwargs: Any) -> Any:
        """Record each wait and signal when the slot wait begins."""
        nonlocal wait_calls
        wait_calls += 1
        if wait_calls == 2:
            # Slot wait has begun.
            slot_wait_started.set()
        return await real_wait(tasks, **kwargs)

    monkeypatch.setattr(asyncio, "wait", tracked_wait)
    acquire = asyncio.create_task(_acquire_output_slot(slots, abort, pause_done, timeout=timeout))

    await asyncio.wait_for(slot_wait_started.wait(), timeout=1)
    pause_done.set()
    for _ in range(100):
        if wait_calls >= 3:
            break
        await asyncio.sleep(0)
    # Pause completion started a fresh wait.
    assert wait_calls >= 3
    assert not acquire.done()

    slots.release()
    assert await asyncio.wait_for(acquire, timeout=1) is True


async def test_acquire_output_slot_renews_timeout_when_write_progress_follows_pause(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a completed post-pause write renews the slot wait budget."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    pause_done.set()
    pause_progress = asyncio.Event()
    timeout = 0.1
    real_wait = asyncio.wait
    delivered = False
    renewed = asyncio.Event()

    async def progress_wait(tasks: Any, **kwargs: Any) -> Any:
        """Deliver post-pause progress at the original slot deadline."""
        nonlocal delivered
        if kwargs.get("timeout") is not None and not delivered:
            delivered = True
            pause_progress.set()
            await asyncio.sleep(0)
            done = {task for task in tasks if task.done()}
            return done, set(tasks) - done
        if kwargs.get("timeout") is not None:
            renewed.set()
        return await real_wait(tasks, **kwargs)

    monkeypatch.setattr(asyncio, "wait", progress_wait)
    acquire = asyncio.create_task(
        _acquire_output_slot(slots, abort, pause_done, timeout, pause_progress)
    )

    assert delivered is False
    await asyncio.wait_for(renewed.wait(), timeout=1)
    assert not acquire.done()

    slots.release()
    assert await asyncio.wait_for(acquire, timeout=1) is True


async def test_acquire_output_slot_wakes_on_abort_during_pause() -> None:
    """Test aborting a pending pause wakes the producer without waiting for a slot."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    acquire = asyncio.create_task(_acquire_output_slot(slots, abort, pause_done, timeout=10))

    await asyncio.sleep(0)
    abort.set()
    assert await asyncio.wait_for(acquire, timeout=1) is False


async def test_acquire_output_slot_enforces_backpressure_after_pause() -> None:
    """Test the normal timeout still raises once the pause has completed."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    acquire = asyncio.create_task(_acquire_output_slot(slots, abort, pause_done, timeout=0.02))

    await asyncio.sleep(0)
    pause_done.set()
    with pytest.raises(_OutputBackpressureError):
        await asyncio.wait_for(acquire, timeout=1)


async def test_acquire_output_slot_consumes_progress_after_a_timeout_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test progress set as the slot wait times out renews the budget instead of failing."""
    slots = asyncio.Semaphore(0)
    abort = asyncio.Event()
    pause_done = asyncio.Event()
    pause_done.set()
    progress = asyncio.Event()
    real_wait = asyncio.wait
    calls = 0
    first_tasks: set[asyncio.Future[Any]] = set()

    async def racing_wait(tasks: Any, **kwargs: Any) -> Any:
        """Set progress while leaving its task pending for one timeout."""
        nonlocal calls
        calls += 1
        if calls == 1:
            first_tasks.update(tasks)
            progress.set()
            return set(), set(tasks)
        slots.release()
        return await real_wait(tasks, **kwargs)

    monkeypatch.setattr(asyncio, "wait", racing_wait)
    acquire = asyncio.create_task(
        _acquire_output_slot(slots, abort, pause_done, timeout=0.05, pause_progress=progress)
    )

    assert await asyncio.wait_for(acquire, timeout=1) is True
    await asyncio.sleep(0)
    assert calls >= 2
    assert all(task.done() for task in first_tasks)


async def test_tts_producer_cancellation_frees_the_lock_and_the_consumer() -> None:
    """Test cancelling inference never strands the shared lock or its waiting consumer."""
    lock = asyncio.Lock()
    engine = FakeTTS([np.zeros(2048, dtype=np.float32) for _ in range(6)])
    handler, _ = make_handler(engine, lock=lock)
    request = asyncio.create_task(handler.handle_event(Synthesize(text="Cancel").event()))

    producer: asyncio.Task[None] | None = None
    for _ in range(500):
        await asyncio.sleep(0)
        producer = next(
            (task for task in asyncio.all_tasks() if task.get_name() == "TTS inference producer"),
            None,
        )
        if producer is not None:
            break
    assert producer is not None

    # Cancel repeatedly: a second cancellation lands while cleanup is already running.
    producer.cancel()
    producer.cancel()

    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(request, timeout=5)
    assert lock.locked() is False


async def test_tts_producer_cancellation_keeps_lock_until_native_call_finishes() -> None:
    """Test cancellation cannot release the inference lock while native work is running."""
    lock = asyncio.Lock()
    engine = BlockingTTS()
    handler, _ = make_handler(engine, lock=lock)
    request = asyncio.create_task(handler.handle_event(Synthesize(text="Blocking").event()))

    for _ in range(500):
        if engine.started.is_set():
            break
        await asyncio.sleep(0.001)
    assert engine.started.is_set()
    assert lock.locked() is True

    producer = next(
        (task for task in asyncio.all_tasks() if task.get_name() == "TTS inference producer"),
        None,
    )
    assert producer is not None
    producer.cancel()
    await asyncio.sleep(0.05)
    assert lock.locked() is True

    engine.release.set()
    with suppress(asyncio.CancelledError):
        await asyncio.wait_for(request, timeout=5)
    assert lock.locked() is False


async def test_tts_abort_signals_the_active_native_stream() -> None:
    """Test abort stops a blocked native stream before waiting for its next call."""
    lock = asyncio.Lock()
    engine = StopAwareBlockingTTS()
    handler, _ = make_handler(engine, lock=lock)
    request = asyncio.create_task(handler.handle_event(Synthesize(text="Blocking").event()))

    try:
        for _ in range(500):
            if engine.iterator.started.is_set():
                break
            await asyncio.sleep(0.001)
        assert engine.iterator.started.is_set()
        assert lock.locked() is True

        request.cancel()

        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(request, timeout=5)
        assert engine.iterator.stop_calls >= 1
        assert lock.locked() is False
    finally:
        # Release a native step that never observed the abort so failures cannot
        # leave the worker blocked indefinitely.
        engine.iterator.stopped.set()
        if not request.done():
            request.cancel()
            with suppress(asyncio.CancelledError):
                await request


async def test_tts_skips_inference_for_closed_client() -> None:
    """Test tts skips inference for closed client."""
    engine = FakeTTS()
    handler, writer = make_handler(engine)
    writer.close()
    assert await handler.handle_event(Synthesize(text="Gone").event()) is False
    assert engine.calls == []


async def test_tts_replays_cached_pcm_across_clients() -> None:
    """Test tts replays cached pcm across clients."""
    cache = BoundedLruCache[bytes, bytes](
        max_entries=10,
        max_bytes=1024,
        max_item_bytes=1024,
        max_idle_seconds=60,
    )
    first_engine = FakeTTS([np.array([-0.5, 0.5], dtype=np.float32)])
    first_handler, first_writer = make_handler(first_engine, cache=cache)
    await first_handler.handle_event(Synthesize(text="Xin chào").event())
    first_events = written_events(first_writer)
    assert first_engine.calls == [("Xin chào", None)]

    second_engine = FakeTTS([np.array([0.0], dtype=np.float32)])
    second_handler, second_writer = make_handler(second_engine, cache=cache)
    await second_handler.handle_event(Synthesize(text="Xin chào").event())
    second_events = written_events(second_writer)
    assert second_engine.calls == []
    assert [event.type for event in second_events] == [event.type for event in first_events]
    assert [event.payload for event in second_events] == [event.payload for event in first_events]
    assert len(cache) == 1


async def test_tts_cache_key_includes_voice() -> None:
    """Test tts cache key includes voice."""
    cache = BoundedLruCache[bytes, bytes](
        max_entries=10,
        max_bytes=1024,
        max_item_bytes=1024,
        max_idle_seconds=60,
    )
    engine = FakeTTS()
    engine._preset_voices["voice-b"] = {"description": "Voice B"}
    default_handler, _ = make_handler(engine, cache=cache)
    await default_handler.handle_event(Synthesize(text="Voice test").event())

    voice_handler, _ = make_handler(engine, cache=cache)
    request = Synthesize(text="Voice test", voice=SynthesizeVoice(name="voice-b")).event()
    await voice_handler.handle_event(request)
    assert engine.calls == [("Voice test", None), ("Voice test", "voice-b")]
    assert len(cache) == 2


async def test_tts_default_voice_cache_key_uses_effective_voice() -> None:
    """Test omitted and explicit default voices share a key, while reordered defaults differ."""
    first_engine = FakeTTS()
    first_engine._preset_voices = {
        "voice-a": {"description": "Voice A"},
        "voice-b": {"description": "Voice B"},
    }
    first_handler, _ = make_handler(first_engine)
    assert first_handler._cache_key("Xin chào", None) == first_handler._cache_key(
        "Xin chào", "voice-a"
    )

    reordered_engine = FakeTTS()
    reordered_engine._preset_voices = {
        "voice-b": {"description": "Voice B"},
        "voice-a": {"description": "Voice A"},
    }
    reordered_handler, _ = make_handler(reordered_engine)
    assert first_handler._cache_key("Xin chào", None) != reordered_handler._cache_key(
        "Xin chào", None
    )


async def test_tts_splits_token_bounded_text_without_changing_lifecycle() -> None:
    """Test token-aware segmentation synthesizes every part inside one audio lifecycle."""
    engine = TokenLimitedFakeTTS()
    handler, writer = make_handler(engine)
    await handler.handle_event(Synthesize(text="one two three four five").event())

    assert engine.calls == [
        ("one two", None),
        ("three four", None),
        ("five", None),
    ]
    event_types = [event.type for event in written_events(writer)]
    assert event_types.count("audio-start") == 1
    assert event_types.count("audio-stop") == 1
    assert "error" not in event_types


async def test_tts_one_shot_skips_an_empty_token_part() -> None:
    """Test an explicitly empty token part does not abort one-shot synthesis."""
    engine = SilentFirstTokenPartTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)
    await handler.handle_event(Synthesize(text="Xin chào").event())

    assert engine.calls == [("...", None), ("Xin chào", None)]
    events = written_events(writer)
    assert "error" not in [event.type for event in events]
    assert written_audio(writer) == _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))


async def test_tts_one_shot_fails_when_every_token_part_is_empty() -> None:
    """Test an aggregate of only empty token parts reports inference failure."""
    engine = SilentFirstTokenPartTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine)

    assert await handler.handle_event(Synthesize(text="...").event()) is False

    events = written_events(writer)
    assert [event.type for event in events] == ["audio-start", "error", "audio-stop"]
    assert events[1].data["code"] == "inference-failed"
    assert written_audio(writer) == b""


async def test_tts_keeps_pending_pause_for_the_first_token_part_with_audio() -> None:
    """Test a silent token part does not consume the pause owed to the next part."""
    engine = SilentFirstTokenPartTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(engine, paragraph_silence_ms=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.\n").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    pause = _silence_pcm(100, engine.sample_rate)
    assert engine.calls == [
        ("...", None),
        ("Câu một.", None),
        ("...", None),
        ("Hai.", None),
    ]
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech + pause + speech


async def test_tts_uses_original_boundary_kind_before_normalization() -> None:
    """Test the pause follows the detector boundary, not rewritten normalized text."""
    engine = PunctuationNormalizingTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        clause_silence_ms=50,
        sentence_silence_ms=100,
        paragraph_silence_ms=150,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert (
        await handler.handle_event(SynthesizeChunk(text="Một hai ba bốn năm sáu bảy tám,").event())
        is True
    )
    assert await handler.handle_event(SynthesizeChunk(text=" Tiếp theo.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert engine.calls[0][0] == "Một hai ba bốn năm sáu bảy tám."
    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    clause_pause = _silence_pcm(50, engine.sample_rate)
    assert written_audio(writer) == speech + clause_pause + speech


async def test_tts_discards_internal_pause_after_a_silent_token_part() -> None:
    """Test an internal pause is dropped when no later token part speaks."""
    engine = SilentLastTokenPartTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        sentence_silence_ms=50,
        paragraph_silence_ms=100,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Câu một.\n").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Hai.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_pause = _silence_pcm(100, engine.sample_rate)
    assert engine.calls == [
        ("Câu một.", None),
        ("...", None),
        ("Hai.", None),
        ("...", None),
    ]
    assert "error" not in [event.type for event in written_events(writer)]
    assert written_audio(writer) == speech + paragraph_pause + speech


async def test_tts_token_segmentation_runs_on_inference_executor() -> None:
    """Test token splitting does not block the event-loop thread."""
    from wyoming_vietnamese.inference import create_inference_executor

    executor = create_inference_executor(max_workers=1)
    try:
        engine = ThreadRecordingTokenTTS()
        handler, _ = make_handler(engine)
        handler.inference_executor = executor
        await handler.handle_event(Synthesize(text="one two three four five").event())
    finally:
        executor.shutdown()

    assert engine.split_threads
    assert all(thread != threading.get_ident() for thread in engine.split_threads)


async def test_tts_reports_token_segmentation_failure() -> None:
    """Test token segmentation failures use the standard synthesis error lifecycle."""
    engine = FailingSplitTokenTTS()
    handler, writer = make_handler(engine)
    assert await handler.handle_event(Synthesize(text="one two three").event()) is False

    events = written_events(writer)
    assert [event.type for event in events] == ["error", "audio-start", "audio-stop"]
    assert events[0].data["code"] == "inference-failed"
    assert engine.calls == []


async def test_tts_stream_preserves_started_audio_on_token_segmentation_failure() -> None:
    """Test a later segmentation failure does not restart a stream that already has audio."""
    engine = FailAfterFirstSplitTokenTTS()
    handler, writer = make_handler(engine)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="one two three. ").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="four five. ").event()) is False

    events = written_events(writer)
    assert [event.type for event in events].count("audio-start") == 1
    assert any(
        event.type == "error" and event.data["code"] == "inference-failed" for event in events
    )
    assert events[-1].type == "synthesize-stopped"


async def test_tts_reports_engine_output_limit_as_audio_too_long() -> None:
    """Test native frame truncation is surfaced instead of treated as success."""
    engine = OutputLimitFakeTTS()
    handler, writer = make_handler(engine)
    await handler.handle_event(Synthesize(text="Xin chào").event())

    events = written_events(writer)
    errors = [event for event in events if event.type == "error"]
    assert errors
    assert errors[0].data["code"] == "audio-too-long"
    assert [event.type for event in events].count("audio-stop") == 1


async def test_tts_stream_request_deadline_and_empty_event_limit() -> None:
    """Test streaming requests cannot be held open by empty chunks or elapsed time."""
    handler, writer = make_handler()
    handler.max_request_seconds = -1
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="xin chào").event()) is False
    events = written_events(writer)
    assert events[0].data["code"] == "request-timeout"
    assert events[-1].type == "synthesize-stopped"

    handler, writer = make_handler()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    for _ in range(RequestLimit.MAX_EMPTY_EVENTS):
        assert await handler.handle_event(SynthesizeChunk(text="").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="").event()) is False
    events = written_events(writer)
    assert events[0].data["code"] == "too-many-empty-events"
    assert events[-1].type == "synthesize-stopped"


async def test_tts_does_not_cache_oversized_pcm() -> None:
    """Test tts does not cache oversized pcm."""
    cache = BoundedLruCache[bytes, bytes](
        max_entries=10,
        max_bytes=100,
        max_item_bytes=33,
        max_idle_seconds=60,
    )
    engine = FakeTTS()
    first_handler, _ = make_handler(engine, cache=cache)
    await first_handler.handle_event(Synthesize(text="Too large").event())
    second_handler, _ = make_handler(engine, cache=cache)
    await second_handler.handle_event(Synthesize(text="Too large").event())
    assert engine.calls == [("Too large", None), ("Too large", None)]
    assert len(cache) == 0


def test_tts_info_lists_configured_voices() -> None:
    """Test Wyoming discovery advertises all configured models."""
    second_voice = get_voice("chieu-thanh")
    info = get_tts_info((DEFAULT_NGHITTS_VOICE, second_voice))
    program = info.tts[0]
    assert program.name == PROGRAM_NAME
    assert program.description == f"{TtsProvider.NGHITTS} Vietnamese (Sherpa-ONNX)"
    assert program.supports_synthesize_streaming is True
    assert [voice.name for voice in program.voices] == [
        DEFAULT_NGHITTS_VOICE.name,
        second_voice.name,
    ]
    assert [voice.description for voice in program.voices] == [
        DEFAULT_NGHITTS_VOICE.name,
        second_voice.name,
    ]
    assert program.voices[0].languages == [VIETNAMESE_LANGUAGE]


def test_tts_info_lists_configured_voices_zerotts_engine() -> None:
    """Test Wyoming discovery advertises ZeroTTS voices and attribution in ZeroTTS engine."""
    second_voice = get_voice("baotrang", engine=TtsEngine.ZEROTTS)
    info = get_tts_info(
        (DEFAULT_ZEROTTS_VOICE, second_voice),
        engine=TtsEngine.ZEROTTS,
    )
    program = info.tts[0]
    assert program.name == PROGRAM_NAME
    assert program.description == f"{TtsProvider.ZEROTTS} Vietnamese (GGML Q8_0)"
    assert program.attribution.name == "ZeroWeight AI"
    assert [voice.name for voice in program.voices] == [
        DEFAULT_ZEROTTS_VOICE.name,
        second_voice.name,
    ]
    assert [voice.description for voice in program.voices] == [
        DEFAULT_ZEROTTS_VOICE.name,
        second_voice.name,
    ]


def test_tts_info_reflects_active_zerotts_quality() -> None:
    """Test ZeroTTS discovery reports the active GGUF model and quality tier."""
    info = get_tts_info(
        DEFAULT_ZEROTTS_VOICE,
        engine=TtsEngine.ZEROTTS,
        zerotts_model_name="zerotts-q4-hybrid.gguf",
        zerotts_quality="medium",
    )
    program = info.tts[0]
    assert program.description == f"{TtsProvider.ZEROTTS} Vietnamese (GGML Q4-Hybrid)"
    assert program.version == "medium"
    assert program.voices[0].version == "medium"


def test_initialize_tts_engine_routes_by_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_tts_engine delegates to the proper engine initializer."""
    fake_engine = FakeTTS()
    init_voices = Mock(return_value=fake_engine)
    init_zerotts = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_tts_voices", init_voices)
    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_zerotts", init_zerotts)

    engine_nghitts = initialize_tts_engine(
        tmp_path,
        (DEFAULT_NGHITTS_VOICE,),
        num_threads=2,
        engine=TtsEngine.NGHITTS,
    )
    assert engine_nghitts is fake_engine
    init_voices.assert_called_once_with(tmp_path, (DEFAULT_NGHITTS_VOICE,), 2)

    engine_zerotts = initialize_tts_engine(
        tmp_path,
        (DEFAULT_ZEROTTS_VOICE,),
        num_threads=4,
        engine=TtsEngine.ZEROTTS,
    )
    assert engine_zerotts is fake_engine
    init_zerotts.assert_called_once_with(tmp_path, (DEFAULT_ZEROTTS_VOICE,), 4)

    with pytest.raises(ValueError, match="Unknown TTS engine"):
        initialize_tts_engine(tmp_path, (DEFAULT_NGHITTS_VOICE,), engine="unknown")


def test_initialize_zerotts_initializes_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts creates a ZeroTtsGgmlEngine instance."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX2
    )

    engine = initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=3)
    assert engine is fake_engine
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.DEFAULT_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=3,
        custom_lib_path=None,
    )


def test_initialize_zerotts_forwards_pipelined_parameter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts forwards explicit pipelined parameter to engine."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX2
    )

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=4, pipelined=False)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.DEFAULT_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=4,
        custom_lib_path=None,
        pipelined=False,
    )


def test_initialize_zerotts_forwards_opportunistic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts forwards opportunistic parameter to engine."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX2
    )

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=4, opportunistic=False)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.DEFAULT_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=4,
        custom_lib_path=None,
        opportunistic=False,
    )


def test_initialize_zerotts_forwards_codec_int8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts forwards codec_int8 to engine."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX2
    )

    initialize_zerotts(
        tmp_path,
        (DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        codec_int8=True,
    )
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.DEFAULT_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        custom_lib_path=None,
        codec_int8=True,
    )


def test_initialize_zerotts_env_model_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test initialize_zerotts respects ZEROTTS_MODEL with absolute path."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    custom_path = tmp_path / "custom-model.gguf"
    monkeypatch.setenv(ZeroTtsEnv.MODEL, str(custom_path))

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=2)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=custom_path,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        custom_lib_path=None,
    )


def test_initialize_zerotts_max_codebooks_forwarding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts forwards explicit max_codebooks to ZeroTtsGgmlEngine."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    custom_path = tmp_path / "custom-model.gguf"

    initialize_zerotts(
        tmp_path,
        (DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        gguf_path=custom_path,
        max_codebooks=10,
    )
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=custom_path,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        custom_lib_path=None,
        max_codebooks=10,
    )


def test_initialize_zerotts_missing_custom_gguf_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts raises FileNotFoundError when custom GGUF path does not exist."""
    custom_path = tmp_path / "nonexistent-model.gguf"
    monkeypatch.setenv(ZeroTtsEnv.MODEL, str(custom_path))
    received_paths: list[Path] = []

    def validating_engine(*args: Any, gguf_path: Path, **kwargs: Any) -> Any:
        received_paths.append(gguf_path)
        if not gguf_path.is_file():
            raise FileNotFoundError(f"Missing ZeroTTS GGUF model weights: {gguf_path}")
        return FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)

    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", validating_engine)
    with pytest.raises(FileNotFoundError, match="Missing ZeroTTS GGUF model weights"):
        initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)

    assert received_paths == [custom_path]


def test_initialize_zerotts_env_model_alias(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts normalizes aliases such as q4 and q4_hybrid."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setenv(ZeroTtsEnv.MODEL, "q4_hybrid")

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=2)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.Q4_HYBRID_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        custom_lib_path=None,
    )


def test_initialize_zerotts_env_model_invalid_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts raises ValueError for unsupported model names."""
    monkeypatch.setenv(ZeroTtsEnv.MODEL, "missing.gguf")
    with pytest.raises(ValueError, match=r"ZEROTTS_MODEL is invalid: 'missing\.gguf'"):
        initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=2)


def test_initialize_zerotts_q4_fallback_when_q8_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts falls back to Q4 GGUF when Q8 model is missing but Q4 is present."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.delenv(ZeroTtsEnv.MODEL, raising=False)

    gguf_dir = tmp_path / ZeroTtsDirectory.GGUF
    gguf_dir.mkdir(parents=True, exist_ok=True)
    hybrid_file = gguf_dir / ZeroTtsFile.Q4_HYBRID_GGUF_MODEL
    hybrid_file.write_bytes(b"mock_hybrid")

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=hybrid_file,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )


def test_initialize_zerotts_auto_edge_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts auto selects Q4-Hybrid model on edge CPU variants."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setenv(ZeroTtsEnv.MODEL, "auto")
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.SSE4
    )

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.Q4_HYBRID_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )


def test_initialize_zerotts_auto_compat_edge_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts auto selects Q4-Hybrid model on COMPAT edge variant."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setenv(ZeroTtsEnv.MODEL, "auto")
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.COMPAT
    )

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.Q4_HYBRID_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )


def test_initialize_zerotts_auto_avx_edge_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts auto selects Q4-Hybrid model on AVX edge variant."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setenv(ZeroTtsEnv.MODEL, "auto")
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX
    )

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.Q4_HYBRID_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )


def test_initialize_zerotts_auto_arm_dotprod_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts auto selects Q8 model on ARM DotProd CPU variant."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setenv(ZeroTtsEnv.MODEL, "auto")
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.ARM_DOTPROD
    )

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.DEFAULT_GGUF_MODEL,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )


def test_initialize_zerotts_memoizes_cpu_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts delegates to centralized memoized CPU detection."""
    from wyoming_vietnamese.tts_model import reset_zerotts_cpu_variant

    reset_zerotts_cpu_variant()
    detect_calls = 0

    def mock_detect() -> str:
        nonlocal detect_calls
        detect_calls += 1
        return ZeroTtsVariant.AVX2

    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.setattr("wyoming_vietnamese.tts_model.detect_cpu_variant", mock_detect)

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    assert detect_calls == 1

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    assert detect_calls == 1
    reset_zerotts_cpu_variant()


def test_initialize_zerotts_explicit_gguf_path_overrides_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test explicit gguf_path takes precedence over ZEROTTS_MODEL environment variable."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)

    custom_explicit_path = tmp_path / "explicit-model.gguf"
    env_path = tmp_path / "env-model.gguf"
    monkeypatch.setenv(ZeroTtsEnv.MODEL, str(env_path))

    initialize_zerotts(
        tmp_path,
        (DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        gguf_path=custom_explicit_path,
    )
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=custom_explicit_path,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=2,
        custom_lib_path=None,
    )


def test_initialize_zerotts_q8_fallback_when_q4_missing_on_edge_processor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts falls back to Q8 on edge CPU when Q4 is missing."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.delenv(ZeroTtsEnv.MODEL, raising=False)
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.SSE4
    )

    gguf_dir = tmp_path / ZeroTtsDirectory.GGUF
    gguf_dir.mkdir(parents=True, exist_ok=True)
    default_file = gguf_dir / ZeroTtsFile.DEFAULT_GGUF_MODEL
    default_file.write_bytes(b"mock_default_q8")

    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=default_file,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )


def test_initialize_zerotts_neither_model_exists_path_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_zerotts candidate path when neither model exists, raising on load."""
    fake_engine = FakeTTS(sample_rate=ZeroTtsAudio.SAMPLE_RATE)
    engine_cls = Mock(return_value=fake_engine)
    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", engine_cls)
    monkeypatch.delenv(ZeroTtsEnv.MODEL, raising=False)
    monkeypatch.setattr(
        "wyoming_vietnamese.tts_model.detect_cpu_variant", lambda: ZeroTtsVariant.AVX2
    )

    expected_path = tmp_path / ZeroTtsDirectory.GGUF / ZeroTtsFile.DEFAULT_GGUF_MODEL
    initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)
    engine_cls.assert_called_once_with(
        model_dir=tmp_path,
        gguf_path=expected_path,
        voices=(DEFAULT_ZEROTTS_VOICE,),
        num_threads=1,
        custom_lib_path=None,
    )

    def validating_engine(*args: Any, gguf_path: Path, **kwargs: Any) -> Any:
        if not gguf_path.is_file():
            raise FileNotFoundError(f"Missing ZeroTTS GGUF model weights: {gguf_path}")
        return fake_engine

    monkeypatch.setattr("wyoming_vietnamese.zerotts_engine.ZeroTtsGgmlEngine", validating_engine)
    with pytest.raises(FileNotFoundError, match="Missing ZeroTTS GGUF model weights"):
        initialize_zerotts(tmp_path, (DEFAULT_ZEROTTS_VOICE,), num_threads=1)


async def test_resolve_voice_name_supports_zerotts_id() -> None:
    """Test _resolve_voice_name resolves ZeroTTS voice ID to display name."""
    fake_tts = FakeTTS()
    fake_tts._preset_voices = {"Mai Chi": {}}
    handler, _ = make_handler(engine=fake_tts)
    resolved = handler._resolve_voice_name(SynthesizeVoice(name="maichi"))
    assert resolved == "Mai Chi"


def test_get_tts_sample_rate_validates_engine_metadata() -> None:
    """Test sample-rate validation catches invalid engine contracts."""
    assert (
        get_tts_sample_rate(FakeTTS(sample_rate=NghiTtsAudio.SAMPLE_RATE))
        == NghiTtsAudio.SAMPLE_RATE
    )
    with pytest.raises(ValueError, match="sample rate"):
        get_tts_sample_rate(FakeTTS(sample_rate=0))


def test_multi_voice_engine_routes_by_name_and_defaults_to_first() -> None:
    """Test the multi-voice adapter routes names and preserves list order as default."""
    second_voice = get_voice("chieu-thanh")
    default_native = FakeSherpaTTS()
    second_native = FakeSherpaTTS()
    engine = MultiVoiceTTSEngine(
        (
            NghiTTSEngine(default_native, DEFAULT_NGHITTS_VOICE),
            NghiTTSEngine(second_native, second_voice),
        )
    )

    list(engine.infer_stream("Mặc định"))
    list(engine.infer_stream("Giọng hai", voice=second_voice.name))

    assert [call[0] for call in default_native.calls] == ["Mặc định"]
    assert [call[0] for call in second_native.calls] == ["Giọng hai"]
    assert default_native.calls[0][1].sid == 0
    assert default_native.calls[0][1].speed == 1.0
    assert second_native.calls[0][1].sid == 0
    assert list(engine._preset_voices) == [DEFAULT_NGHITTS_VOICE.name, second_voice.name]
    with pytest.raises(ValueError, match="Unsupported"):
        list(engine.infer_stream("Lỗi", voice="missing"))
    engine.close()


def test_lazy_engine_advertises_all_voices_and_loads_on_demand() -> None:
    """Advertise every configured voice but only load models when requested."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("chieu-thanh")
    third_voice = get_voice("ban-mai")
    all_voices = (first_voice, second_voice, third_voice)

    first_native = FakeSherpaTTS()
    first_engine = NghiTTSEngine(first_native, first_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        all_voices,
        model_root=Path("/unused"),
        num_threads=1,
        max_loaded=1,
    )
    assert set(lazy._preset_voices) == {v.name for v in all_voices}
    assert len(lazy._engines) == 1
    assert first_voice.name in lazy._engines
    lazy.close()


def test_lazy_engine_evicts_lru_voice_when_loading_new_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Evict the least-recently-used voice model when loading a new one at capacity."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("chieu-thanh")
    all_voices = (first_voice, second_voice)

    first_native = FakeSherpaTTS()
    first_engine = NghiTTSEngine(first_native, first_voice)
    second_native = FakeSherpaTTS()
    NghiTTSEngine(second_native, second_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    monkeypatch.setattr(
        "wyoming_vietnamese.tts.initialize_tts",
        lambda _dir, _threads, voice, **kw: NghiTTSEngine(FakeSherpaTTS(), voice),
    )

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        all_voices,
        model_root=Path("/models"),
        num_threads=1,
        max_loaded=1,
    )
    assert list(lazy._engines) == [first_voice.name]

    # Request second voice triggers load + eviction of first
    list(lazy.infer_stream("Xin chào", voice=second_voice.name))
    assert list(lazy._engines) == [second_voice.name]
    assert first_engine._tts is None  # evicted and closed
    lazy.close()


def test_lazy_engine_normalize_works_without_loading() -> None:
    """Normalize text for a non-loaded voice without triggering model initialization."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("ban-mai")
    all_voices = (first_voice, second_voice)

    first_engine = NghiTTSEngine(FakeSherpaTTS(), first_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        all_voices,
        model_root=Path("/unused"),
        num_threads=1,
        max_loaded=1,
    )
    # Normalize for non-loaded voice should not change engine count
    result = lazy.normalize("Xin chào", voice=second_voice.name)
    assert isinstance(result, str)
    assert len(lazy._engines) == 1
    lazy.close()


def test_lazy_engine_rejects_unknown_voice() -> None:
    """Reject a voice name that is not in the configured voice list."""
    first_voice = DEFAULT_NGHITTS_VOICE
    all_voices = (first_voice,)
    first_engine = NghiTTSEngine(FakeSherpaTTS(), first_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        all_voices,
        model_root=Path("/unused"),
        num_threads=1,
        max_loaded=1,
    )
    with pytest.raises(ValueError, match="Unsupported"):
        list(lazy.infer_stream("Lỗi", voice="nonexistent"))
    with pytest.raises(ValueError, match="Unsupported"):
        lazy.normalize("Lỗi", voice="nonexistent")
    lazy.close()


def test_lazy_engine_close_releases_all_loaded_engines() -> None:
    """Close releases every loaded engine and clears the engine map."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("ban-mai")
    all_voices = (first_voice, second_voice)
    e1 = NghiTTSEngine(FakeSherpaTTS(), first_voice)
    e2 = NghiTTSEngine(FakeSherpaTTS(), second_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    lazy = LazyMultiVoiceTTSEngine(
        [e1, e2],
        all_voices,
        model_root=Path("/unused"),
        num_threads=1,
        max_loaded=2,
    )
    lazy.close()
    assert e1._tts is None
    assert e2._tts is None
    assert len(lazy._engines) == 0


def test_lazy_engine_moves_accessed_voice_to_mru() -> None:
    """Accessing a loaded voice moves it to most-recently-used position."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("ban-mai")
    all_voices = (first_voice, second_voice)
    e1 = NghiTTSEngine(FakeSherpaTTS(), first_voice)
    e2 = NghiTTSEngine(FakeSherpaTTS(), second_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    lazy = LazyMultiVoiceTTSEngine(
        [e1, e2],
        all_voices,
        model_root=Path("/unused"),
        num_threads=1,
        max_loaded=2,
    )
    # The caller passes MRU-first startup voices, so the first entry becomes MRU.
    assert list(lazy._engines) == [second_voice.name, first_voice.name]
    # Access second -> moves to MRU end
    list(lazy.infer_stream("Xin chào", voice=second_voice.name))
    assert list(lazy._engines) == [first_voice.name, second_voice.name]
    lazy.close()


def test_lazy_engine_replacement_rate_limit_exceeded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rapid alternating voice requests exceeding replacement interval raise RuntimeError."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("chieu-thanh")
    all_voices = (first_voice, second_voice)

    first_native = FakeSherpaTTS()
    first_engine = NghiTTSEngine(first_native, first_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    monkeypatch.setattr(
        "wyoming_vietnamese.tts.initialize_tts",
        lambda _dir, _threads, voice, **kw: NghiTTSEngine(FakeSherpaTTS(), voice),
    )

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        all_voices,
        model_root=Path("/models"),
        num_threads=1,
        max_loaded=1,
        min_replacement_interval=10.0,
    )

    # First replacement: loads second_voice and evicts first_voice
    list(lazy.infer_stream("Xin chào", voice=second_voice.name))
    assert list(lazy._engines) == [second_voice.name]

    # Rapid second replacement within interval must be rejected
    with pytest.raises(RuntimeError, match="rate limit exceeded"):
        list(lazy.infer_stream("Xin chào", voice=first_voice.name))

    # Engine map must still contain second_voice
    assert list(lazy._engines) == [second_voice.name]
    lazy.close()


def test_lazy_engine_initialization_failure_preserves_resident_engine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed initialization of a new voice preserves existing resident models."""
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("chieu-thanh")
    all_voices = (first_voice, second_voice)

    first_native = FakeSherpaTTS()
    first_engine = NghiTTSEngine(first_native, first_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    def fail_init(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("model file corrupted")

    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_tts", fail_init)

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        all_voices,
        model_root=Path("/models"),
        num_threads=1,
        max_loaded=1,
    )

    with pytest.raises(RuntimeError, match="model file corrupted"):
        list(lazy.infer_stream("Xin chào", voice=second_voice.name))

    # First engine was NOT evicted or closed
    assert list(lazy._engines) == [first_voice.name]
    assert first_engine._tts is not None
    lazy.close()


def test_initialize_lazy_tts_voices_rejects_empty_voices() -> None:
    """Reject initialization when voice lists are empty."""
    first_voice = DEFAULT_NGHITTS_VOICE
    with pytest.raises(ValueError, match="voice"):
        initialize_lazy_tts_voices(Path("/unused"), (), (first_voice,), num_threads=1, max_loaded=1)
    with pytest.raises(ValueError, match="voice"):
        initialize_lazy_tts_voices(Path("/unused"), (first_voice,), (), num_threads=1, max_loaded=1)


def test_warm_up_tts_uses_streaming_default_voice() -> None:
    """Test warm-up exhausts the incremental API using the active default."""
    engine = FakeTTS([np.array([0.1], dtype=np.float32)])
    warm_up_tts(engine)
    assert engine.calls == [("Xin chào.", None)]
    assert engine.options == [{}]


def test_warm_up_tts_rejects_empty_audio() -> None:
    """Test warm-up rejects an engine that emits no samples."""
    with pytest.raises(RuntimeError, match="no audio"):
        warm_up_tts(FakeTTS(chunks=[]))


def test_warm_up_tts_multi_voice_nghitts() -> None:
    """Test warm-up iterates across all configured NghiTTS voices."""
    second_voice = get_voice("duy-onyx-moi", engine=TtsEngine.NGHITTS)
    engine = FakeTTS([np.array([0.1], dtype=np.float32)])
    warm_up_tts(engine, voices=(DEFAULT_NGHITTS_VOICE, second_voice), engine=TtsEngine.NGHITTS)
    assert engine.calls == [
        ("Xin chào.", DEFAULT_NGHITTS_VOICE.name),
        ("Xin chào.", second_voice.name),
    ]


def test_warm_up_tts_multi_voice_zerotts() -> None:
    """Test warm-up iterates across all configured ZeroTTS voices."""
    voices = (ZEROTTS_VOICES[0], ZEROTTS_VOICES[1])
    engine = FakeTTS([np.array([0.1], dtype=np.float32)])
    warm_up_tts(engine, voices=voices, engine=TtsEngine.ZEROTTS)
    assert engine.calls == [
        ("Xin chào.", voices[0].name),
        ("Xin chào.", voices[1].name),
    ]


def test_validate_tts_voices_for_engine() -> None:
    """Test validation of voice specs against the configured TTS engine."""
    # Valid NghiTTS voices
    validate_tts_voices_for_engine((DEFAULT_NGHITTS_VOICE,), TtsEngine.NGHITTS)

    # Valid ZeroTTS voices
    validate_tts_voices_for_engine((ZEROTTS_VOICES[0],), TtsEngine.ZEROTTS)

    # Unknown engine
    with pytest.raises(ValueError, match="Unknown TTS engine"):
        validate_tts_voices_for_engine((DEFAULT_NGHITTS_VOICE,), "unknown")

    # Empty voices
    with pytest.raises(ValueError, match="At least one TTS voice must be configured"):
        validate_tts_voices_for_engine((), TtsEngine.NGHITTS)

    # Type mismatch: ZeroTTS voice in NghiTTS engine
    with pytest.raises(TypeError, match="NghiTTS requires NghiTtsVoiceSpec"):
        validate_tts_voices_for_engine((ZEROTTS_VOICES[0],), TtsEngine.NGHITTS)

    # Type mismatch: NghiTTS voice in ZeroTTS engine
    with pytest.raises(TypeError, match="ZeroTTS requires ZeroTtsVoiceSpec"):
        validate_tts_voices_for_engine((DEFAULT_NGHITTS_VOICE,), TtsEngine.ZEROTTS)


def _make_nghitts_model(directory: Path) -> None:
    """Build minimal NghiTTS model assets for initialization tests."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / NghiTtsFile.MODEL).write_bytes(b"onnx")
    (directory / NghiTtsFile.CONFIG).write_text("{}", encoding="utf-8")
    (directory / NghiTtsFile.TOKENS).write_text("_ 0\n", encoding="utf-8")


def test_nghitts_adapter_streams_callbacks_and_validates_voice() -> None:
    """Test native sentence callbacks are exposed incrementally and bounded."""
    native = FakeSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE)

    chunks = list(engine.infer_stream("Xin chào. Tiếp theo.", voice=DEFAULT_NGHITTS_VOICE.name))
    assert [chunk.tolist() for chunk in chunks] == [
        pytest.approx([0.1, 0.2]),
        pytest.approx([0.3]),
    ]
    assert native.callback_results == [1, 1]

    with pytest.raises(ValueError, match="Unsupported NghiTTS voice"):
        list(engine.infer_stream("Xin chào.", voice="missing"))
    engine.close()
    with pytest.raises(RuntimeError, match="closed"):
        engine.infer_stream("Xin chào.")


def test_nghitts_engine_rejects_new_worker_while_previous_is_alive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a timed-out native worker blocks another generate call."""
    monkeypatch.setattr("wyoming_vietnamese.tts._NGHI_CLOSE_TIMEOUT_SECONDS", 0.01)
    native = BlockingSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE)

    worker = engine.infer_stream_normalized("Xin chào.")
    assert isinstance(worker, _NghiAudioIterator)
    assert native.started.wait(1)
    worker.close()
    assert worker.is_alive()

    with pytest.raises(RuntimeError, match="still running"):
        engine.infer_stream_normalized("Xin chào.")
    assert len(native.calls) == 1

    native.release.set()
    assert worker.join(1)
    next_worker = engine.infer_stream_normalized("Xin chào.")
    assert isinstance(next_worker, _NghiAudioIterator)
    next_worker.close()
    assert len(native.calls) == 2


def test_multi_voice_engine_shares_native_worker_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a live native worker blocks synthesis for every configured voice."""
    monkeypatch.setattr("wyoming_vietnamese.tts._NGHI_CLOSE_TIMEOUT_SECONDS", 0.01)
    second_voice = get_voice("chieu-thanh")
    first_native = BlockingSherpaTTS()
    second_native = FakeSherpaTTS()
    engine = MultiVoiceTTSEngine(
        (
            NghiTTSEngine(first_native, DEFAULT_NGHITTS_VOICE),
            NghiTTSEngine(second_native, second_voice),
        )
    )

    worker = engine.infer_stream_normalized("Xin chào.")
    assert isinstance(worker, _NghiAudioIterator)
    assert first_native.started.wait(1)
    worker.close()
    assert worker.is_alive()

    with pytest.raises(RuntimeError, match="still running"):
        engine.infer_stream_normalized("Xin chào.", voice=second_voice.name)
    assert second_native.calls == []

    first_native.release.set()
    assert worker.join(1)
    next_worker = engine.infer_stream_normalized("Xin chào.", voice=second_voice.name)
    assert isinstance(next_worker, _NghiAudioIterator)
    list(next_worker)
    assert len(second_native.calls) == 1
    engine.close()


def test_lazy_engine_reload_uses_shared_worker_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test reloading an evicted voice cannot start a second native worker."""
    monkeypatch.setattr("wyoming_vietnamese.tts._NGHI_CLOSE_TIMEOUT_SECONDS", 0.01)
    first_voice = DEFAULT_NGHITTS_VOICE
    second_voice = get_voice("chieu-thanh")
    first_native = BlockingSherpaTTS()
    first_engine = NghiTTSEngine(first_native, first_voice)

    def load_voice(_dir: Path, _threads: int, voice: Any, **_kwargs: object) -> NghiTTSEngine:
        return NghiTTSEngine(FakeSherpaTTS(), voice)

    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_tts", load_voice)

    from wyoming_vietnamese.tts import LazyMultiVoiceTTSEngine

    lazy = LazyMultiVoiceTTSEngine(
        [first_engine],
        (first_voice, second_voice),
        model_root=Path("/models"),
        num_threads=1,
        max_loaded=1,
        min_replacement_interval=0.0,
    )
    worker = lazy.infer_stream_normalized("Xin chào.")
    assert isinstance(worker, _NghiAudioIterator)
    assert first_native.started.wait(1)
    worker.close()
    assert worker.is_alive()

    with pytest.raises(RuntimeError, match="still running"):
        lazy.infer_stream_normalized("Xin chào.", voice=second_voice.name)
    assert list(lazy._engines) == [first_voice.name]

    # Emulate an eviction that already dropped the old engine while its worker runs.
    lazy._engines.pop(first_voice.name)
    first_engine.close()
    with pytest.raises(RuntimeError, match="still running"):
        lazy.infer_stream_normalized("Xin chào.", voice=first_voice.name)

    first_native.release.set()
    assert worker.join(1)
    list(lazy.infer_stream("Xin chào.", voice=first_voice.name))
    assert first_voice.name in lazy._engines
    lazy.close()


def test_nghitts_adapter_normalizes_vietnamese_text() -> None:
    """Test NghiTTS normalizes numbers, dates, times, and abbreviations using ZeroTTS normalizer."""
    native = FakeSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE)

    list(engine.infer_stream("Ngày 23/8 lúc 15h30, TP.HCM tăng 12,5%."))
    assert len(native.calls) == 1
    normalized_text, config = native.calls[0]
    assert config.sid == 0
    assert config.speed == 1.0
    assert config.phoneme_codepoints == [[ord(char) for char in normalized_text]]
    assert normalized_text == (
        "Ngày hai mươi ba tháng tám lúc mười lăm giờ ba mươi phút, "
        "Thành phố Hồ Chí Minh tăng mười hai phẩy năm phần trăm."
    )

    # Test with custom normalizer
    custom_native = FakeSherpaTTS()
    custom_engine = NghiTTSEngine(
        custom_native, DEFAULT_NGHITTS_VOICE, normalize_fn=lambda t: f"NORM[{t}]"
    )
    list(custom_engine.infer_stream("Xin chào"))
    assert custom_native.calls[0][0] == "NORM[Xin chào]"

    # Test with normalizer disabled (normalize_fn=None)
    raw_native = FakeSherpaTTS()
    raw_engine = NghiTTSEngine(raw_native, DEFAULT_NGHITTS_VOICE, normalize_fn=None)
    list(raw_engine.infer_stream("Ngày 23/8 lúc 15h30"))
    assert raw_native.calls[0][0] == "Ngày 23/8 lúc 15h30"


def test_nghitts_adapter_enforces_max_text_chars() -> None:
    """Test NghiTTS rejects text expanding past max_text_chars before creating audio iterator."""
    native = FakeSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE, max_text_chars=30)
    with pytest.raises(ValueError, match="Normalized synthesis text exceeds the limit"):
        list(engine.infer_stream("Ngày 23/8 lúc 15h30"))
    assert native.calls == []


async def test_tts_enforces_limit_on_expanded_normalized_text() -> None:
    """Test synthesis fails when raw text is within limit but expands past max_text_chars."""
    # "23/8 lúc 15h30" is 14 chars, which is <= 20 chars
    # Normalized: "hai mươi ba tháng tám lúc mười lăm giờ ba mươi phút" (51 chars > 20)
    handler, writer = make_handler(
        NghiTTSEngine(FakeSherpaTTS(), DEFAULT_NGHITTS_VOICE),
        max_text_chars=20,
    )
    assert await handler.handle_event(Synthesize(text="23/8 lúc 15h30").event()) is False
    events = written_events(writer)
    assert events[0].type == "error"
    assert events[0].data["code"] == "text-too-long"


async def test_tts_enforces_stream_limit_on_expanded_clause() -> None:
    """Test stream fails when an individual clause expands past max_text_chars."""
    handler, writer = make_handler(
        NghiTTSEngine(FakeSherpaTTS(), DEFAULT_NGHITTS_VOICE),
        max_text_chars=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    # "23/8 lúc 15h30, " ends on a clause boundary and expands to 52 chars > 20
    assert await handler.handle_event(SynthesizeChunk(text="23/8 lúc 15h30, ").event()) is False
    events = written_events(writer)
    assert any(e.type == "error" and e.data["code"] == "text-too-long" for e in events)


async def test_tts_enforces_stream_limit_on_expanded_final_text() -> None:
    """Test stream fails at stop when buffered unpunctuated text expands past max_text_chars."""
    handler, writer = make_handler(
        NghiTTSEngine(FakeSherpaTTS(), DEFAULT_NGHITTS_VOICE),
        max_text_chars=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    # "23/8 lúc 15h30" is 14 chars <= 20, expands to 51 chars > 20
    assert await handler.handle_event(SynthesizeChunk(text="23/8 lúc 15h30").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is False
    events = written_events(writer)
    assert any(e.type == "error" and e.data["code"] == "text-too-long" for e in events)


async def test_tts_enforces_stream_limit_including_normalized_separators() -> None:
    """Test stream accounting counts normalized separators across clause boundaries."""

    def custom_norm(text: str) -> str:
        """Replace digit 1 with 4 characters for predictable length testing."""
        return text.replace("1", "abcd")

    engine = NghiTTSEngine(
        FakeSherpaTTS(),
        DEFAULT_NGHITTS_VOICE,
        normalize_fn=custom_norm,
    )
    # "1. 1." produces ("1.", " ") at chunk boundary and ("1.", "") at stream stop.
    # Clause "1." normalizes to "abcd." (5 chars). Separator " " normalizes to " " (1 char).
    # Total normalized chars = 5 + 1 + 5 + 0 = 11 chars.
    # With max_text_chars=10, the stream must fail with text-too-long.
    handler, writer = make_handler(engine, max_text_chars=10)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="1. 1.").event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is False
    events = written_events(writer)
    assert any(e.type == "error" and e.data["code"] == "text-too-long" for e in events)

    # With max_text_chars=11, the stream succeeds.
    handler_ok, _ = make_handler(engine, max_text_chars=11)
    assert await handler_ok.handle_event(SynthesizeStart().event()) is True
    assert await handler_ok.handle_event(SynthesizeChunk(text="1. 1.").event()) is True
    assert await handler_ok.handle_event(SynthesizeStop().event()) is True


async def test_tts_stream_chunks_skip_pending_normalization() -> None:
    """Test streaming chunks do not eagerly normalize the pending buffer on the event loop."""
    normalize_calls: list[str] = []

    def tracking_normalizer(text: str) -> str:
        """Record and return incoming text for normalization tracking."""
        normalize_calls.append(text)
        return text

    engine = NghiTTSEngine(
        FakeSherpaTTS(),
        DEFAULT_NGHITTS_VOICE,
        normalize_fn=tracking_normalizer,
    )
    handler, _writer = make_handler(engine, max_text_chars=100)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="xin").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=" chào").event()) is True
    assert await handler.handle_event(SynthesizeChunk(text=" các bạn").event()) is True
    # No clause was emitted, so normalizer must not have been called during chunk buffering
    assert not normalize_calls
    # Stopping flushes the remaining buffer, normalizing exactly once
    assert await handler.handle_event(SynthesizeStop().event()) is True
    assert normalize_calls == ["xin chào các bạn"]


@pytest.mark.parametrize(
    ("full_text", "chunk1", "chunk2"),
    [
        ("TP.HCM", "TP.", "HCM"),
        ("TP. HCM", "TP.", " HCM"),
        (
            "Thành phố Hồ Chí Minh (viết tắt TP. HCM)",
            "Thành phố Hồ Chí Minh (viết tắt TP.",
            " HCM)",
        ),
        (
            "Thành phố Hồ Chí Minh (viết tắt TP.HCM)",
            "Thành phố Hồ Chí Minh (viết tắt TP.",
            "HCM)",
        ),
        (
            "Tôi sống ở TP.HCM đã nhiều năm.",
            "Tôi sống ở TP.",
            "HCM đã nhiều năm.",
        ),
        (
            "Tôi sống ở TP. HCM đã nhiều năm.",
            "Tôi sống ở TP.",
            " HCM đã nhiều năm.",
        ),
    ],
)
async def test_tts_stream_and_oneshot_normalize_dotted_abbreviations_identically(
    full_text: str,
    chunk1: str,
    chunk2: str,
) -> None:
    """Test one-shot and stream synthesis normalize dotted abbreviations to identical text."""
    native_one_shot = FakeSherpaTTS()
    engine_one_shot = NghiTTSEngine(native_one_shot, DEFAULT_NGHITTS_VOICE)
    handler_one_shot, _ = make_handler(engine_one_shot, max_text_chars=500)
    assert await handler_one_shot.handle_event(Synthesize(text=full_text).event()) is False

    native_stream = FakeSherpaTTS()
    engine_stream = NghiTTSEngine(native_stream, DEFAULT_NGHITTS_VOICE)
    handler_stream, _ = make_handler(engine_stream, max_text_chars=500)
    assert await handler_stream.handle_event(SynthesizeStart().event()) is True
    assert await handler_stream.handle_event(SynthesizeChunk(text=chunk1).event()) is True
    assert await handler_stream.handle_event(SynthesizeChunk(text=chunk2).event()) is True
    assert await handler_stream.handle_event(SynthesizeStop().event()) is True

    one_shot_texts = [call[0] for call in native_one_shot.calls]
    stream_texts = [call[0] for call in native_stream.calls]
    assert stream_texts == one_shot_texts
    assert stream_texts != []


@pytest.mark.parametrize(
    ("sample_rate", "speakers", "message"),
    [
        (16000, 1, "sample rate"),
        (NghiTtsAudio.SAMPLE_RATE, 2, "speaker count"),
    ],
)
def test_nghitts_adapter_rejects_unexpected_native_metadata(
    sample_rate: int,
    speakers: int,
    message: str,
) -> None:
    """Test model substitutions cannot silently change the audio contract."""
    with pytest.raises(RuntimeError, match=message):
        NghiTTSEngine(
            FakeSherpaTTS(sample_rate=sample_rate, num_speakers=speakers),
            DEFAULT_NGHITTS_VOICE,
        )


def test_phonemize_nghitts_converts_sentences_to_codepoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test eSpeak sentences and multi-codepoint phonemes become codepoint rows."""
    calls: list[tuple[str, str]] = []
    stress = "\u02c8"

    def phonemize_espeak(text: str, language: str) -> list[list[str]]:
        """Record the model language and return Piper-style phoneme sentences."""
        calls.append((text, language))
        return [[""], ["s", stress, "i", "n", " "], ["tʃ", "a"]]

    fake_piper = FakePiperPhonemizeModule("piper_phonemize")
    fake_piper.phonemize_espeak = phonemize_espeak
    monkeypatch.setitem(sys.modules, "piper_phonemize", fake_piper)

    assert _phonemize_nghitts("Xin chào.", "vi") == [
        [ord(char) for char in f"s{stress}in "],
        [ord(char) for char in "tʃa"],
    ]
    assert calls == [("Xin chào.", "vi")]


@pytest.mark.parametrize("sentences", [[], [[]], [[""]]])
def test_phonemize_nghitts_rejects_empty_output(
    sentences: list[list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test models without phonemes fail loudly instead of generating no audio."""
    fake_piper = FakePiperPhonemizeModule("piper_phonemize")
    fake_piper.phonemize_espeak = lambda _text, _language: sentences
    monkeypatch.setitem(sys.modules, "piper_phonemize", fake_piper)
    with pytest.raises(RuntimeError, match="no phonemes") as error:
        _phonemize_nghitts("Xin chào.", "vi")
    assert "Xin chào." not in str(error.value)


def test_nghitts_iterator_treats_punctuation_only_as_empty_text() -> None:
    """Test a punctuation-only segment finishes without calling native synthesis."""
    native = FakeSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE)

    worker = engine.infer_stream_normalized("...")
    assert isinstance(worker, _NghiAudioIterator)
    assert not list(worker)
    assert worker.empty_text is True
    assert native.calls == []


def test_nghitts_iterator_skips_phonemization_for_punctuation_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test punctuation-only text is marked empty before reaching the phonemizer."""
    calls: list[tuple[str, str]] = []

    def record_phonemize(text: str, language: str) -> list[list[int]]:
        """Record a phonemizer call that punctuation-only text must not trigger."""
        calls.append((text, language))
        return [[1]]

    monkeypatch.setattr("wyoming_vietnamese.tts._phonemize_nghitts", record_phonemize)
    native = FakeSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE)

    worker = engine.infer_stream_normalized("...")
    assert isinstance(worker, _NghiAudioIterator)
    assert not list(worker)
    assert worker.empty_text is True
    assert calls == []
    assert native.calls == []


def test_nghitts_iterator_rejects_missing_phonemes_for_speakable_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a phonemizer failure on speakable text is not treated as empty."""

    def raise_no_phonemes(text: str, language: str) -> list[list[int]]:
        """Fail every segment regardless of its content."""
        del text, language
        raise _NoPhonemesError("NghiTTS phonemizer returned no phonemes")

    monkeypatch.setattr("wyoming_vietnamese.tts._phonemize_nghitts", raise_no_phonemes)
    native = FakeSherpaTTS()
    engine = NghiTTSEngine(native, DEFAULT_NGHITTS_VOICE)

    worker = engine.infer_stream_normalized("Xin chào.")
    assert isinstance(worker, _NghiAudioIterator)
    with pytest.raises(_NoPhonemesError):
        list(worker)
    assert worker.empty_text is False
    assert native.calls == []


async def test_tts_stream_rejects_missing_phonemes_for_speakable_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a speakable phonemizer failure reaches the Wyoming error path."""

    def raise_no_phonemes(text: str, language: str) -> list[list[int]]:
        """Fail every segment regardless of its content."""
        del text, language
        raise _NoPhonemesError("NghiTTS phonemizer returned no phonemes")

    monkeypatch.setattr("wyoming_vietnamese.tts._phonemize_nghitts", raise_no_phonemes)
    engine = NghiTTSEngine(FakeSherpaTTS(), DEFAULT_NGHITTS_VOICE)
    handler, writer = make_handler(engine)

    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert await handler.handle_event(SynthesizeChunk(text="Xin chào.").event()) is False
    events = written_events(writer)
    assert any(
        event.type == "error" and event.data["code"] == "inference-failed" for event in events
    )


def test_phonemize_nghitts_real_vietnamese_punctuation() -> None:
    """Test the bundled eSpeak voice reads words but rejects punctuation-only text."""
    from zerotts.text_norm import normalize_vi_text

    assert normalize_vi_text("...") == "..."
    with pytest.raises(_NoPhonemesError):
        _phonemize_nghitts("...", "vi")
    assert _phonemize_nghitts(normalize_vi_text("Tiếp theo."), "vi")


def test_nghitts_generation_config_sets_phoneme_codepoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test Sherpa-ONNX v2 generation options carry phonemes instead of text."""

    class GenerationConfigStub:
        """Expose the mutable Sherpa-ONNX generation fields used by the adapter."""

        def __init__(self) -> None:
            """Initialize the default generation options."""
            self.sid = 0
            self.speed = 0.5
            self.phoneme_codepoints: list[list[int]] = []

    fake_sherpa = FakeSherpaOnnxModule("sherpa_onnx")
    fake_sherpa.GenerationConfig = GenerationConfigStub
    monkeypatch.setitem(sys.modules, "sherpa_onnx", fake_sherpa)

    config = _nghitts_generation_config([[1, 2]], sid=3)

    assert isinstance(config, GenerationConfigStub)
    assert config.sid == 3
    assert config.speed == 1.0
    assert config.phoneme_codepoints == [[1, 2]]


def test_initialize_tts_uses_sherpa_cpu_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialization passes verified local paths and effective threads."""
    model_dir = tmp_path / TTS_DIR
    _make_nghitts_model(model_dir)
    native = FakeSherpaTTS()
    vits_config = Mock(return_value="vits")
    model_config = Mock(return_value="model")
    tts_config = Mock(return_value="config")
    offline_tts = Mock(return_value=native)
    fake_sherpa = types.SimpleNamespace(
        OfflineTtsVitsModelConfig=vits_config,
        OfflineTtsModelConfig=model_config,
        OfflineTtsConfig=tts_config,
        OfflineTts=offline_tts,
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", cast(Any, fake_sherpa))

    engine = initialize_tts(model_dir, num_threads=4, voice=DEFAULT_NGHITTS_VOICE)

    assert isinstance(engine, NghiTTSEngine)
    vits_config.assert_called_once_with(
        model=str((model_dir / NghiTtsFile.MODEL).resolve()),
        tokens=str((model_dir / NghiTtsFile.TOKENS).resolve()),
    )
    model_config.assert_called_once_with(
        vits="vits",
        num_threads=4,
        debug=False,
        provider="cpu",
    )
    tts_config.assert_called_once_with(model="model", max_num_sentences=1)
    offline_tts.assert_called_once_with("config")


def test_initialize_tts_rejects_missing_assets(tmp_path: Path) -> None:
    """Test initialization reports missing model assets before native import."""
    with pytest.raises(FileNotFoundError, match="ONNX model"):
        initialize_tts(tmp_path)


def test_initialize_tts_voices_uses_voice_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test multi-voice initialization loads each configured voice directory."""
    second_voice = get_voice("chieu-thanh")
    engines = (
        NghiTTSEngine(FakeSherpaTTS(), DEFAULT_NGHITTS_VOICE),
        NghiTTSEngine(FakeSherpaTTS(), second_voice),
    )
    initialize = Mock(side_effect=engines)
    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_tts", initialize)

    combined = initialize_tts_voices(tmp_path, (DEFAULT_NGHITTS_VOICE, second_voice), num_threads=2)

    assert isinstance(combined, MultiVoiceTTSEngine)
    assert [item.args for item in initialize.call_args_list] == [
        (tmp_path / DEFAULT_NGHITTS_VOICE.id, 2, DEFAULT_NGHITTS_VOICE),
        (tmp_path / second_voice.id, 2, second_voice),
    ]


def test_initialize_tts_voices_forwards_normalization_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test initialize_tts_voices passes normalize_fn and max_text_chars to each voice engine."""
    second_voice = get_voice("chieu-thanh")
    engines = (
        NghiTTSEngine(FakeSherpaTTS(), DEFAULT_NGHITTS_VOICE),
        NghiTTSEngine(FakeSherpaTTS(), second_voice),
    )
    initialize = Mock(side_effect=engines)
    monkeypatch.setattr("wyoming_vietnamese.tts.initialize_tts", initialize)

    def custom_norm(text: str) -> str:
        """Echo text for custom normalizer testing."""
        return text

    combined = initialize_tts_voices(
        tmp_path,
        (DEFAULT_NGHITTS_VOICE, second_voice),
        num_threads=2,
        normalize_fn=custom_norm,
        max_text_chars=500,
    )

    assert isinstance(combined, MultiVoiceTTSEngine)
    assert [item.kwargs for item in initialize.call_args_list] == [
        {"normalize_fn": custom_norm, "max_text_chars": 500},
        {"normalize_fn": custom_norm, "max_text_chars": 500},
    ]


def test_initialize_tts_auto_threads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test initialization resolves automatic CPU thread count."""
    _make_nghitts_model(tmp_path)
    native = FakeSherpaTTS()
    fake_sherpa = types.SimpleNamespace(
        OfflineTtsVitsModelConfig=Mock(return_value="vits"),
        OfflineTtsModelConfig=Mock(return_value="model"),
        OfflineTtsConfig=Mock(return_value="config"),
        OfflineTts=Mock(return_value=native),
    )
    monkeypatch.setitem(sys.modules, "sherpa_onnx", cast(Any, fake_sherpa))
    resolve_threads = Mock(return_value=3)
    monkeypatch.setattr("wyoming_vietnamese.tts.resolve_cpu_threads", resolve_threads)
    initialize_tts(tmp_path)
    resolve_threads.assert_called_once_with(0)
    fake_sherpa.OfflineTtsModelConfig.assert_called_once_with(
        vits="vits",
        num_threads=3,
        debug=False,
        provider="cpu",
    )


def test_stream_clause_detector_empty_chunk_and_finish() -> None:
    """Test an empty chunk yields no clauses and finish returns an empty tail."""
    detector = StreamClauseDetector(min_clause_chars=8)
    assert not list(detector.add_chunk(""))
    assert detector.finish() == ""


def test_stream_clause_detector_streams_sentence_clauses_incrementally() -> None:
    """Test clauses are emitted as soon as enough streamed text forms a sentence."""
    detector = StreamClauseDetector(min_clause_chars=8)
    assert list(detector.add_chunk("Xin chào, ")) == ["Xin chào,"]
    assert not list(detector.add_chunk("tôi là trợ lý ảo "))
    assert list(detector.add_chunk("tiếng Việt của bạn. ")) == [
        "tôi là trợ lý ảo tiếng Việt của bạn."
    ]

    detector.add_chunk("Unfinished phrase")
    assert detector.finish() == "Unfinished phrase"


def test_stream_clause_detector_splits_sentence_within_single_chunk() -> None:
    """Test a sentence boundary inside a single chunk still produces a clause."""
    detector = StreamClauseDetector(min_clause_chars=5)
    assert "Sentence one." in list(detector.add_chunk("Sentence one. Clause two, three."))


def test_stream_clause_detector_defers_clause_without_punctuation() -> None:
    """Test text without sentence punctuation is withheld until finish."""
    detector = StreamClauseDetector(min_clause_chars=5)
    assert not list(detector.add_chunk("This is a long sentence without punctuation"))
    assert detector.finish() == "This is a long sentence without punctuation"


def test_stream_clause_detector_finish_returns_long_unsplit_word() -> None:
    """Test a single long word with no boundary is returned whole by finish."""
    detector = StreamClauseDetector(min_clause_chars=5)
    detector.add_chunk("abcdefghijklmnopqrstuvwxyz")
    assert detector.finish() == "abcdefghijklmnopqrstuvwxyz"


def test_stream_clause_detector_split_clause_text_keeps_short_text_whole() -> None:
    """Test text under the clause-length threshold is not split."""
    assert StreamClauseDetector.split_clause_text(
        "Xin chào tôi là trợ lý ảo tiếng Việt của bạn và hôm nay tôi có thể giúp gì cho bạn."
    ) == ["Xin chào tôi là trợ lý ảo tiếng Việt của bạn và hôm nay tôi có thể giúp gì cho bạn."]


def test_stream_clause_detector_emits_clause_for_long_trailing_sentence() -> None:
    """Test a short clause followed by a much longer sentence still yields output."""
    detector = StreamClauseDetector(min_clause_chars=5)
    assert list(detector.add_chunk("Short clause, and then a much longer sentence after it."))


def test_stream_clause_detector_respects_higher_min_clause_chars() -> None:
    """Test a higher min_clause_chars withholds a long unpunctuated chunk until finish."""
    detector = StreamClauseDetector(min_clause_chars=15)
    assert not list(detector.add_chunk("Hi there thisisalongwordwithoutspace"))
    assert detector.finish() == "Hi there thisisalongwordwithoutspace"


def test_stream_clause_detector_splits_natural_clause_with_tail() -> None:
    """Test a natural clause boundary splits off from its trailing tail."""
    detector = StreamClauseDetector(min_clause_chars=12)
    assert list(detector.add_chunk("Hi, this is a useful natural clause, with a tail")) == [
        "Hi, this is a useful natural clause,"
    ]


def test_stream_clause_detector_splits_default_min_clause_chars() -> None:
    """Test the default min_clause_chars splits a long padded sentence."""
    long_sentence = f"{'word ' * 30}done."
    detector = StreamClauseDetector()
    assert list(detector.add_chunk(long_sentence)) == [long_sentence.strip()]


def test_stream_clause_detector_keeps_numbers_intact() -> None:
    """Test digit separators never split a number into separate segments."""
    measurements = "Nhiệt độ 33,8 độ C và độ ẩm 72,7 phần trăm."
    assert StreamClauseDetector.split_clause_text(measurements) == [measurements]

    assert StreamClauseDetector.split_clause_text("Doanh thu 1.250.000 đồng hôm nay") == [
        "Doanh thu 1.250.000 đồng hôm nay"
    ]
    assert StreamClauseDetector.split_clause_text("Chuyến bay lúc 10:30 sáng mai") == [
        "Chuyến bay lúc 10:30 sáng mai"
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Bạn hãy kết nối Wi-Fi ở phòng khách nhé",
        "Hôm nay tôi nhận được e-mail mới từ công ty",
        "Thủ tục check-in đã hoàn tất từ sáng nay",
        "Tôi sống ở TP-HCM đã rất nhiều năm rồi",
        "Tuyến đường Sài Gòn\u2013Hà Nội rất dài và đông",
        "Tuyến đường Sài Gòn\u2014Hà Nội rất dài và đông",
    ],
)
def test_stream_clause_detector_keeps_hyphenated_tokens_intact(text: str) -> None:
    """Test a dash joining one token never splits it into separate segments."""
    assert StreamClauseDetector.split_clause_text(text) == [text]

    detector = StreamClauseDetector()
    assert not list(detector.add_chunk(text))
    assert detector.finish() == text


@pytest.mark.parametrize(
    ("dash", "expected_head"),
    [
        ("-", "Tuyến đường Sài Gòn -"),
        ("\u2013", "Tuyến đường Sài Gòn \u2013"),
        ("\u2014", "Tuyến đường Sài Gòn \u2014"),
    ],
)
def test_stream_clause_detector_still_splits_a_spaced_dash(dash: str, expected_head: str) -> None:
    """Test a dash used as punctuation remains a clause boundary."""
    detector = StreamClauseDetector()
    assert list(detector.add_chunk(f"Tuyến đường Sài Gòn {dash} Hà Nội rất dài và đông")) == [
        expected_head
    ]
    assert detector.finish() == "Hà Nội rất dài và đông"


def test_stream_clause_detector_waits_for_a_token_split_across_chunks() -> None:
    """Test a trailing dash holds until the rest of its token arrives."""
    detector = StreamClauseDetector()
    assert not list(detector.add_chunk("Bạn hãy kết nối Wi-"))
    assert list(detector.add_chunk("Fi trước đã. Rồi tiếp")) == ["Bạn hãy kết nối Wi-Fi trước đã."]
    assert detector.finish() == "Rồi tiếp"


def test_stream_clause_detector_keeps_dotted_abbreviations_intact() -> None:
    """Test dotted and prefix abbreviations are not prematurely split into separate clauses."""
    wikipedia_text = "Thành phố Hồ Chí Minh (viết tắt TP. HCM)"
    assert StreamClauseDetector.split_clause_text(wikipedia_text) == [wikipedia_text]
    assert StreamClauseDetector.split_clause_text("Thành phố Hồ Chí Minh (viết tắt TP.HCM)") == [
        "Thành phố Hồ Chí Minh (viết tắt TP.HCM)"
    ]
    assert StreamClauseDetector.split_clause_text("TP.HCM") == ["TP.HCM"]
    assert StreamClauseDetector.split_clause_text("TP. HCM") == ["TP. HCM"]
    assert StreamClauseDetector.split_clause_text("Tôi sống ở TP.HCM đã nhiều năm") == [
        "Tôi sống ở TP.HCM đã nhiều năm"
    ]
    assert StreamClauseDetector.split_clause_text("Tôi sống ở TP. HCM đã nhiều năm") == [
        "Tôi sống ở TP. HCM đã nhiều năm"
    ]
    assert StreamClauseDetector.split_clause_text("Địa chỉ ở Q. 1 và P. 5 rất gần") == [
        "Địa chỉ ở Q. 1 và P. 5 rất gần"
    ]
    assert StreamClauseDetector.split_clause_text("Bác sĩ BS.CK1 và GS.TS đã đến") == [
        "Bác sĩ BS.CK1 và GS.TS đã đến"
    ]

    detector = StreamClauseDetector()
    assert not list(detector.add_chunk("Thành phố Hồ Chí Minh (viết tắt TP."))
    assert not list(detector.add_chunk(" HCM)"))
    assert detector.finish() == wikipedia_text

    def check_split_chunk(first: str, second: str, expected: str) -> None:
        det = StreamClauseDetector()
        assert not list(det.add_chunk(first))
        assert list(det.add_chunk(second)) == [expected]
        assert det.finish() == "Rồi tiếp"

    check_split_chunk("Tôi ở TP.", "HCM hôm nay. Rồi tiếp", "Tôi ở TP.HCM hôm nay.")
    check_split_chunk("Tôi ở TP.", " HCM hôm nay. Rồi tiếp", "Tôi ở TP. HCM hôm nay.")


def test_stream_clause_detector_splits_adjacent_letters_without_abbreviation() -> None:
    """Test ordinary unspaced sentences such as 'Chào.Bạn khỏe.' remain sentence boundaries."""
    assert StreamClauseDetector.split_clause_text("Chào.Bạn khỏe.") == ["Chào.", "Bạn khỏe."]
    assert StreamClauseDetector.split_clause_text("Tôi đi học.Hôm nay trời đẹp.") == [
        "Tôi đi học.",
        "Hôm nay trời đẹp.",
    ]
    assert StreamClauseDetector.split_clause_text("Tôi sống ở TP.HCM.Bạn khỏe không?") == [
        "Tôi sống ở TP.HCM.",
        "Bạn khỏe không?",
    ]
    assert StreamClauseDetector.split_clause_text("Đi TP. sau đó quay lại.") == [
        "Đi TP.",
        "sau đó quay lại.",
    ]
    assert StreamClauseDetector.split_clause_text("Anh ấy đến TP. ở đó rất đông người.") == [
        "Anh ấy đến TP.",
        "ở đó rất đông người.",
    ]

    detector = StreamClauseDetector()
    assert list(detector.add_chunk("Chào.")) == ["Chào."]
    assert list(detector.add_chunk("Bạn khỏe.")) == ["Bạn khỏe."]
    assert detector.finish() == ""


@pytest.mark.parametrize(
    "text",
    [
        'Anh ấy nói: "Tôi đi."',
        "Anh ấy nói: “Tôi đi.”",
        "Anh ấy nói: 'Tôi đi.'",
        'Anh nói: "A “B.”"',
        'Anh nói: “A "B."”',
        "Anh nói: \"Tôi nói 'A.'\"",
        'Anh ấy nói: "Tôi đi. "',
        "Đây là câu cuối (xem thêm.)",
    ],
)
def test_stream_clause_detector_keeps_closing_wrappers_with_sentence(text: str) -> None:
    """Test a closing quote or bracket never becomes a punctuation-only segment."""
    assert StreamClauseDetector.split_clause_text_with_separators(text) == [(text, "")]

    detector = StreamClauseDetector()
    pairs = detector.add_chunk_with_separators(text)
    pairs += detector.finish_with_separators()
    assert pairs == [(text, "")]


def _stream_pairs(detector: StreamClauseDetector, text: str) -> list[tuple[str, str]]:
    """Return every segment emitted by one chunk plus the final flush."""
    return [*detector.add_chunk_with_separators(text), *detector.finish_with_separators()]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('Chào."Bạn khỏe?"', [("Chào.", ""), ('"Bạn khỏe?"', "")]),
        ("Chào.'Bạn khỏe?'", [("Chào.", ""), ("'Bạn khỏe?'", "")]),
    ],
)
def test_stream_clause_detector_leaves_opening_wrapper_with_next_sentence(
    text: str, expected: list[tuple[str, str]]
) -> None:
    """Test an opening quote after a boundary starts the next sentence instead."""
    assert StreamClauseDetector.split_clause_text_with_separators(text) == expected

    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == expected
    assert detector.finish() == ""


def test_stream_clause_detector_keeps_nested_opening_quotes_with_the_next_sentence() -> None:
    """Test a nested opening quote run stays with the sentence it opens."""
    text = "Chào. \"'Bạn khỏe?'\""
    expected = [("Chào.", " "), ("\"'Bạn khỏe?'\"", "")]
    assert StreamClauseDetector.split_clause_text_with_separators(text) == expected

    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Chào. ") == [("Chào.", " ")]
    assert detector.add_chunk_with_separators("\"'Bạn khỏe?'\"") == []
    assert detector.finish_with_separators() == [("\"'Bạn khỏe?'\"", "")]

    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Chào. \"'Bạn khỏe?") == [("Chào.", " ")]
    assert detector.add_chunk_with_separators("'\" Tiếp.") == [
        ("\"'Bạn khỏe?'\"", " "),
        ("Tiếp.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_unclosed_wrapper_starts_balances_a_mixed_quote_run() -> None:
    """Test a closing quote followed by an opener leaves no wrapper open."""
    text = "\"'Hello.''Goodbye!'\""
    assert _unclosed_wrapper_starts(text) == []


def test_stream_clause_detector_emits_after_a_mixed_quote_run() -> None:
    """Test a mixed quote run does not hold the sentence that follows it."""
    text = "Anh nói \"'Hello.''Goodbye!'\" xong."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("Anh nói \"'Hello.'", ""),
        ("'Goodbye!'\"", " "),
        ("xong.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_attaches_a_leading_closer_across_a_committed_sentence() -> None:
    """Test a quote run reuses the wrapper state of already emitted sentences."""
    text = "Anh nói \"'Hello. Một câu. ''Goodbye!'\" xong."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("Anh nói \"'Hello.", " "),
        ("Một câu. '", ""),
        ("'Goodbye!'\"", " "),
        ("xong.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_scan_trailing_wrappers_reads_a_quote_run_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a long trailing quote run is classified without a per-quote rescan."""
    import wyoming_vietnamese.tts as tts_module

    calls = 0
    real_starts_word = tts_module._quote_starts_word

    def count_starts_word(text: str, index: int) -> bool:
        nonlocal calls
        calls += 1
        return real_starts_word(text, index)

    monkeypatch.setattr(tts_module, "_quote_starts_word", count_starts_word)
    text = "Chào." + "'" * 500 + " Tiếp."
    delimiter_end = len("Chào.")
    detector = StreamClauseDetector()
    assert detector._scan_trailing_wrappers(text, delimiter_end, delimiter_end) == (
        text.index(" ") + 1
    )
    assert calls == 1


def test_trailing_quote_attachment_bounds_the_prefix_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test quote attachment scans only the tracking window before the run."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 40)
    import wyoming_vietnamese.tts as tts_module

    real_starts = tts_module._unclosed_wrapper_starts
    scanned_lengths: list[int] = []

    def record_length(text: str, context: str = "") -> list[int]:
        scanned_lengths.append(len(text))
        return real_starts(text, context)

    monkeypatch.setattr(tts_module, "_unclosed_wrapper_starts", record_length)
    text = '"' + '1" ' * 500 + "Hello.''Goodbye!"
    run_start = text.index("''")
    tts_module._trailing_quote_attachment(text, run_start, run_start + 2)
    assert scanned_lengths
    assert max(scanned_lengths) <= 41


def test_trailing_quote_attachment_excludes_an_opener_past_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a quote run ignores an opener older than the tracking cap."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 10)
    expired = '"' + "x" * 8 + '. ""Goodbye!'
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(expired) == [('"xxxxxxxx.', " ")]
    assert detector.finish_with_separators() == [('""Goodbye!', "")]

    at_cap = '"' + "x" * 7 + '. ""Goodbye!'
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(at_cap) == [('"xxxxxxx. "', "")]
    assert detector.finish_with_separators() == [('"Goodbye!', "")]


def test_stream_clause_detector_keeps_a_quote_before_a_bracket_with_the_bracket() -> None:
    """Test a quote before an opening bracket starts a span that includes the bracket."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("'A. '(B.)'") == [
        ("'A.", " "),
    ]
    assert detector.finish_with_separators() == [("'(B.)'", "")]


def test_stream_clause_detector_attaches_wrappers_separated_by_nbsp() -> None:
    """Test non-breaking whitespace between closing wrappers keeps them together."""
    text = 'Anh nói "Tôi đi (xong.)\u00a0"'
    detector = StreamClauseDetector()
    pairs = detector.add_chunk_with_separators(text)
    pairs += detector.finish_with_separators()
    assert pairs == [(text, "")]


def test_stream_clause_detector_treats_word_final_apostrophe_as_text() -> None:
    """Test a possessive apostrophe does not keep a sentence boundary pending."""
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, "James' team.") == [("James' team.", "")]


def test_stream_clause_detector_closes_nested_single_quote_before_punctuation() -> None:
    """Test a nested single closer is not mistaken for a possessive apostrophe."""
    text = "'Anh nói 'A'.' Tiếp theo."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("'Anh nói 'A'.'", " "),
        ("Tiếp theo.", ""),
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_keeps_straight_possessive_inside_a_quote() -> None:
    """Test a possessive apostrophe does not close the surrounding quotation."""
    text = "'James' team!'"
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_skips_word_internal_straight_apostrophes() -> None:
    """Test a word-internal apostrophe is not mistaken for the closing quote."""
    text = "'James' team's win!'"
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_treats_decomposed_apostrophe_as_word_internal() -> None:
    """Test a combining mark keeps a decomposed word's apostrophe inside the word."""
    text = "Anh nói: 'Cafe\u0301's menu.'"
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_is_word_internal_apostrophe_accepts_a_digit_on_the_left() -> None:
    """Test an apostrophe after a digit still joins the word to a following letter."""
    assert _is_word_internal_apostrophe("3's", 1) is True
    assert _is_word_internal_apostrophe("1990's", 4) is True
    assert _is_word_internal_apostrophe("24' gio", 2) is False


def test_stream_clause_detector_ignores_word_internal_curly_apostrophes() -> None:
    """Test a word-internal apostrophe does not close the surrounding span."""
    text = "\u2018James team\u2019s win.\u2019"
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_holds_word_internal_straight_apostrophe_across_chunks() -> None:
    """Test a straight apostrophe does not close an open quotation before its chunk."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("'Don't stop.") == []
    assert detector.add_chunk_with_separators("'") == []
    assert detector.finish_with_separators() == [("'Don't stop.'", "")]


def test_stream_clause_detector_holds_word_internal_curly_apostrophe_across_chunks() -> None:
    """Test a curly apostrophe does not close an open quotation before its chunk."""
    text = "\u2018Don\u2019t stop."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == []
    assert detector.add_chunk_with_separators("\u2019") == [(f"{text}\u2019", "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_a_balanced_curly_exclamation_span() -> None:
    """Test a curly closer after an exclamation still closes the quotation."""
    text = "\u2018Go!\u2019"
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_keeps_split_numeric_quotation_together() -> None:
    """Test a quote before a number stays open until its later closer arrives."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("'24 giờ!") == []
    assert detector.add_chunk_with_separators("'") == []
    assert detector.finish_with_separators() == [("'24 giờ!'", "")]


def test_stream_clause_detector_emits_decade_shorthand_without_holding() -> None:
    """Test a decade mark such as '90s does not hold a settled sentence."""
    text = "Nhạc '90s rất hay."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_a_balanced_curly_span_before_a_following_clause() -> None:
    """Test a balanced quotation followed by a word emits without waiting."""
    text = "\u2018Xin chào\u2019 rồi đi."
    assert StreamClauseDetector.split_clause_text_with_separators(text) == [(text, "")]
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_a_balanced_straight_span_before_a_following_clause() -> None:
    """Test a balanced straight quotation followed by a word emits without waiting."""
    text = "'Tôi đi' rồi về."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_a_balanced_quote_before_a_later_closer() -> None:
    """Test a later closer does not retroactively keep a balanced quote open."""
    text = "\u2018James\u2019 team.\u2019"
    one_chunk = StreamClauseDetector()
    assert one_chunk.add_chunk_with_separators(text) == [(text, "")]
    assert one_chunk.finish_with_separators() == []

    two_chunks = StreamClauseDetector()
    assert two_chunks.add_chunk_with_separators("\u2018James\u2019 team.") == [
        ("\u2018James\u2019 team.", "")
    ]
    assert two_chunks.add_chunk_with_separators("\u2019") == []
    assert two_chunks.finish_with_separators() == [("\u2019", "")]


def test_stream_clause_detector_keeps_ascii_possessive_inside_a_curly_quote() -> None:
    """Test a curly stack entry does not expect an ASCII quote closer."""
    text = "\u2018Anh nói 'James', team.'\u2019 Tiếp theo."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("\u2018Anh nói 'James',", " "),
        ("team.'\u2019", " "),
        ("Tiếp theo.", ""),
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_emits_a_balanced_straight_quote_before_a_later_closer() -> None:
    """Test a later closer does not retroactively keep a balanced straight quote open."""
    text = "'James' team.'"
    one_chunk = StreamClauseDetector()
    assert _stream_pairs(one_chunk, text) == [(text, "")]
    assert one_chunk.finish() == ""

    two_chunks = StreamClauseDetector()
    assert two_chunks.add_chunk_with_separators("'James' team.") == [("'James' team.", "")]
    assert two_chunks.add_chunk_with_separators("'") == []
    assert two_chunks.finish_with_separators() == [("'", "")]


def test_stream_clause_detector_keeps_trailing_quote_for_next_context() -> None:
    """Test a buffer-final quote waits for text that resolves its role."""
    first = "Anh nói: 'Một câu. '"
    pending = StreamClauseDetector()
    assert pending.add_chunk_with_separators(first) == []
    assert pending.add_chunk_with_separators("Tiếp theo.'") == [("Anh nói: 'Một câu.", " ")]
    assert pending.finish() == "'Tiếp theo.'"

    terminal = StreamClauseDetector()
    assert terminal.add_chunk_with_separators(first) == []
    assert terminal.finish_with_separators() == [(first, "")]


def test_stream_clause_detector_keeps_trailing_double_quote_for_next_context() -> None:
    """Test a buffer-final double quote waits for text that resolves its role."""
    first = 'Anh nói: "Một câu. "'
    expected = [('Anh nói: "Một câu.', " ")]
    one_chunk = StreamClauseDetector()
    assert one_chunk.add_chunk_with_separators(f'{first}Tiếp theo."') == expected
    assert one_chunk.finish() == '"Tiếp theo."'

    pending = StreamClauseDetector()
    assert pending.add_chunk_with_separators(first) == []
    assert pending.add_chunk_with_separators('Tiếp theo."') == expected
    assert pending.finish() == '"Tiếp theo."'

    terminal = StreamClauseDetector()
    assert terminal.add_chunk_with_separators(first) == []
    assert terminal.finish_with_separators() == [(first, "")]


def test_stream_clause_detector_emits_paragraph_quote_before_crlf() -> None:
    """Test CRLF stops the quote lookahead so the paragraph emits immediately."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Anh nói: 'Chào bạn'\r\n") == [
        ("Anh nói: 'Chào bạn'", "\r\n")
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_emits_paragraph_after_an_unquoted_possessive() -> None:
    """Test an unquoted possessive does not hold a paragraph boundary."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("teachers'\n") == [("teachers'", "\n")]
    assert detector.finish() == ""


def test_stream_clause_detector_treats_a_quote_after_a_number_as_inches() -> None:
    """Test an inch mark does not open a quote wrapper."""
    text = 'Màn hình 24" và rất rõ.'
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_closes_a_quote_after_a_measurement_without_a_later_closer() -> None:
    """Test a quote after a number closes the quotation when no later closer confirms it."""
    text = 'Anh ấy nói: "Màn hình 24" rồi đi.'
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_closes_a_double_quote_after_a_number() -> None:
    """Test a closing quote after a number still closes an open quotation."""
    text = 'Anh ấy nói: "Tôi có 24".'
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_ignores_a_quote_in_the_next_sentence_after_a_number() -> None:
    """Test a later sentence's quote cannot keep a measurement mark open."""
    text = 'Anh ấy nói: "Màn hình 24" rồi đi. Sau đó "ổn".'
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ('Anh ấy nói: "Màn hình 24" rồi đi.', " "),
        ('Sau đó "ổn".', ""),
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_ignores_an_opening_quote_after_a_number() -> None:
    """Test a later opening quote cannot keep the current quotation span open."""
    text = 'Anh ấy nói: "Màn hình 24" và nói "ổn".'
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_keeps_a_confirmed_inch_mark_at_a_clause_boundary() -> None:
    """Test a later closer still confirms the inch mark at a comma."""
    text = 'Anh nói: "Màn hình 24" và rõ, sau đó".'
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ('Anh nói: "Màn hình 24" và rõ,', " "),
        ('sau đó".', ""),
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_stops_a_measurement_quote_at_the_next_line() -> None:
    """Test a quote on a later line cannot confirm the measurement span."""
    text = 'Anh ấy nói: "Màn hình 24" rồi đi. Sau "ổn"\nTiếp.'
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ('Anh ấy nói: "Màn hình 24" rồi đi.', " "),
        ('Sau "ổn"', "\n"),
        ("Tiếp.", ""),
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_treats_an_unquoted_decade_as_text() -> None:
    """Test a decade mention without a matching closer does not hold the sentence."""
    text = "Nhạc '90s rất hay."
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_keeps_a_quoted_decade_span() -> None:
    """Test a decade quotation with a matching closer still opens and closes."""
    text = "'90s rất hay.'"
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""

    # The opening quote may belong to the decade, so the first sentence stays
    # pending until the later chunk proves it closes the quotation.
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("'90s rất hay.") == []
    assert detector.add_chunk_with_separators("' Tiếp theo.") == [
        ("'90s rất hay.'", " "),
        ("Tiếp theo.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_keeps_nested_decade_text_inside_a_quote() -> None:
    """Test a decade apostrophe inside a quotation does not open a nested quote."""
    text = "Anh nói: 'Nhạc '90s rất hay.' Tiếp theo."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("Anh nói: 'Nhạc '90s rất hay.'", " "),
        ("Tiếp theo.", ""),
    ]
    assert detector.finish() == ""


def test_stream_clause_detector_closes_curly_quote_before_a_later_possessive() -> None:
    """Test a later sentence's possessive cannot keep a closed quotation open."""
    text = "\u2018Tôi đi\u2019. James\u2019 team."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("\u2018Tôi đi\u2019.", " "),
        ("James\u2019 team.", ""),
    ]
    assert detector.finish() == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("'The winner is James'.'", [("'The winner is James'.'", "")]),
        (
            "\u2018The winner is James\u2019.\u2019",
            [("\u2018The winner is James\u2019.\u2019", "")],
        ),
        ("'James'. 'Next sentence.'", [("'James'.", " "), ("'Next sentence.'", "")]),
        (
            "\u2018James\u2019. \u2018Next sentence.\u2019",
            [("\u2018James\u2019.", " "), ("\u2018Next sentence.\u2019", "")],
        ),
    ],
)
def test_stream_clause_detector_bounds_possessive_lookahead_to_the_sentence(
    text: str, expected: list[tuple[str, str]]
) -> None:
    """Test a closer after punctuation stays, but later sentences stay separate."""
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == expected
    assert detector.finish() == ""


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Anh nói: 'James' team at TP.HCM.'", [("Anh nói: 'James' team at TP.HCM.'", "")]),
        ("Anh nói: 'James' team at U.S.A.'", [("Anh nói: 'James' team at U.S.A.'", "")]),
        ("Anh nói: 'James' team at 1.000.'", [("Anh nói: 'James' team at 1.000.'", "")]),
        (
            "Anh nói: 'James' team at TP.HCM, xong.'",
            [
                ("Anh nói: 'James' team at TP.HCM,", " "),
                ("xong.'", ""),
            ],
        ),
    ],
)
def test_stream_clause_detector_searches_past_an_intra_token_period(
    text: str, expected: list[tuple[str, str]]
) -> None:
    """Test a closer after an abbreviation or number still belongs to the sentence."""
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == expected
    assert detector.finish() == ""


def test_stream_clause_detector_closes_a_balanced_quote_before_a_later_clause() -> None:
    """Test an established sentence boundary still closes a balanced quotation."""
    text = "Anh nói: 'James' team, sau đó. Tiếp theo."
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators(text) == [
        ("Anh nói: 'James' team,", " "),
        ("sau đó.", " "),
        ("Tiếp theo.", ""),
    ]
    assert detector.finish() == ""


@pytest.mark.parametrize(
    "text",
    [
        '"Anh nói: "Tôi đi!""',
        'Anh nói: "A "B.""',
        'Anh nói: "A: "B.""',
    ],
)
def test_stream_clause_detector_nests_straight_double_quotes(text: str) -> None:
    """Test a straight double quote after a colon opens nested quoted text."""
    assert StreamClauseDetector.split_clause_text_with_separators(text) == [(text, "")]

    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


@pytest.mark.parametrize(
    "text",
    [
        "Anh nói: 'A: 'B.''",
        "Anh nói: 'Tôi đi!'",
        "'James' team.'",
        "'Cafe\u0301's menu.'",
    ],
)
def test_stream_clause_detector_nests_straight_single_quotes(text: str) -> None:
    """Test a straight single quote after a colon nests without breaking apostrophes."""
    assert StreamClauseDetector.split_clause_text_with_separators(text) == [(text, "")]

    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_treats_inches_inside_curly_quotes_as_text() -> None:
    """Test an inch mark cannot leave a curly quotation waiting for its closer."""
    text = 'Anh nói: \u201cMàn hình 24" và rất rõ!\u201d'
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


@pytest.mark.parametrize(
    "text",
    [
        "'James'\rteam.",
        "\u2018James\u2019\rteam.",
    ],
)
def test_stream_clause_detector_does_not_continue_a_word_across_a_carriage_return(
    text: str,
) -> None:
    """Test a CR-separated word is not treated as part of the preceding quote."""
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == [(text, "")]
    assert detector.finish() == ""


def test_stream_clause_detector_does_not_attach_a_quote_across_a_carriage_return() -> None:
    """Test wrapper lookahead stops at a carriage return before a closing quote."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Chào.\r"') == [("Chào.", "\r")]
    assert detector.finish_with_separators() == [('"', "")]


def test_stream_clause_detector_holds_a_sentence_for_a_later_closing_quote() -> None:
    """Test an opening quote keeps its sentence pending until the closer arrives."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh nói: "Chào.') == []
    assert detector.add_chunk_with_separators('" Tiếp.') == [
        ('Anh nói: "Chào."', " "),
        ("Tiếp.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_holds_a_sentence_for_a_later_closing_bracket() -> None:
    """Test an opening bracket keeps its sentence pending until the closer arrives."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Anh nói: (Chào.") == []
    assert detector.add_chunk_with_separators(") Tiếp.") == [
        ("Anh nói: (Chào.)", " "),
        ("Tiếp.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_tracks_a_quote_across_emitted_sentences() -> None:
    """Test an emitted opening quote still holds the final sentence until it closes."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh nói: "Một câu. Hai câu.') == [
        ('Anh nói: "Một câu.', " ")
    ]
    assert detector.add_chunk_with_separators('" Xong.') == [
        ('Hai câu."', " "),
        ("Xong.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_tracks_a_bracket_across_emitted_sentences() -> None:
    """Test an emitted opening bracket still holds the final sentence until it closes."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Anh nói: (Một câu. Hai câu.") == [
        ("Anh nói: (Một câu.", " ")
    ]
    assert detector.add_chunk_with_separators(") Xong.") == [
        ("Hai câu.)", " "),
        ("Xong.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_tracks_nested_wrappers_across_emitted_sentences() -> None:
    """Test an inner closer cannot settle a sentence while an outer wrapper is open."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh nói: "(Một câu. Hai câu.)') == [
        ('Anh nói: "(Một câu.', " ")
    ]
    assert detector.add_chunk_with_separators('" Xong.') == [
        ('Hai câu.)"', " "),
        ("Xong.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_still_emits_a_decade_without_a_closer() -> None:
    """Test a decade apostrophe is not treated as an opening quotation."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Nhạc '90s rất hay.") == [("Nhạc '90s rất hay.", "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_drops_a_stray_opener_at_a_paragraph_break() -> None:
    """Test a stray opener cannot hold sentences in a later paragraph."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Xin chào (mọi người.\n") == [
        ("Xin chào (mọi người.", "\n")
    ]
    assert detector.add_chunk_with_separators("Đoạn mới đã xong. ") == [("Đoạn mới đã xong.", " ")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_drops_a_stray_opener_past_the_tracking_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test one unmatched opener stops holding sentences once tracking is capped."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 40)
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Xin chào (mọi người. ") == []
    assert detector.add_chunk_with_separators("Câu một đã xong. ") == [
        ("Xin chào (mọi người.", " ")
    ]
    assert detector.add_chunk_with_separators("Câu hai đã xong. ") == [
        ("Câu một đã xong.", " "),
        ("Câu hai đã xong.", " "),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_keeps_decade_context_at_the_tracking_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test a word before the tracking window still identifies a decade mark."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 40)
    detector = StreamClauseDetector()
    text = "Nhạc  '90s " + "x" * 33 + "."
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


@pytest.mark.parametrize(
    "fill",
    [33, 34],
    ids=["window-starts-inside-combining-mark", "window-starts-after-combining-mark"],
)
def test_stream_clause_detector_keeps_decomposed_decade_context_at_the_tracking_cap(
    fill: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test a decomposed word before the tracking window still identifies a decade mark."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 40)
    detector = StreamClauseDetector()
    text = "My\u0303 '90s " + "x" * fill + "."
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_measures_the_cap_from_its_open_wrapper(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test completed sentences before an opener do not consume its cap budget."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 40)
    detector = StreamClauseDetector()
    chunk = "Câu một đã xong. Câu hai đã xong. Câu ba đã xong. Anh nói: 'Mở cửa. Câu bốn. "
    assert detector.add_chunk_with_separators(chunk) == [
        ("Câu một đã xong.", " "),
        ("Câu hai đã xong.", " "),
        ("Câu ba đã xong.", " "),
        ("Anh nói: 'Mở cửa.", " "),
    ]
    # The opener is still within the cap, so the held final sentence stays
    # pending even though the completed prefix is longer than the cap.
    assert detector.add_chunk_with_separators("Câu năm.") == [("Câu bốn.", " ")]
    assert detector.finish_with_separators() == [("Câu năm.", "")]


def test_stream_clause_detector_expires_openers_individually(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test an expired opener cannot drop a later opener that is still tracked."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 10)
    detector = StreamClauseDetector()
    # Both openers are in the suffix; only the later one is still within the cap.
    assert detector.add_chunk_with_separators("(abcdefg (.") == []
    assert detector.add_chunk_with_separators(" Tiếp.") == [("(abcdefg (.", " ")]
    assert detector.finish_with_separators() == [("Tiếp.", "")]


def test_wrapper_commit_scans_only_the_tracking_window(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test wrapper retention never rescans an unbounded emitted prefix."""
    monkeypatch.setattr("wyoming_vietnamese.tts._WRAPPER_TRACK_MAX_CHARS", 40)
    import wyoming_vietnamese.tts as tts_module

    real_starts = tts_module._unclosed_wrapper_starts
    scanned_lengths: list[int] = []

    def record_length(text: str, context: str = "") -> list[int]:
        scanned_lengths.append(len(text))
        return real_starts(text, context)

    monkeypatch.setattr(tts_module, "_unclosed_wrapper_starts", record_length)
    detector = StreamClauseDetector()
    body = 'Anh nói: "' + "Câu một đã xong. " * 20 + "(Hết."
    detector.add_chunk_with_separators(body)

    # One scan comes from is_open and one from commit; the opener near the end
    # keeps the wrapper open so both paths run.
    assert len(scanned_lengths) == 2
    assert max(scanned_lengths) <= 41


def test_stream_clause_detector_skips_wrapper_scan_without_a_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Test wrapper lookahead only runs when the chunk produces a boundary."""
    import wyoming_vietnamese.tts as tts_module

    real_is_open = tts_module._WrapperTracker.is_open
    scanned_buffers: list[str] = []

    def record_buffer(self: tts_module._WrapperTracker, buffer: str) -> bool:
        scanned_buffers.append(buffer)
        return real_is_open(self, buffer)

    monkeypatch.setattr(tts_module._WrapperTracker, "is_open", record_buffer)
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Xin chào") == []
    assert scanned_buffers == []

    assert detector.add_chunk_with_separators(". Tiếp") == [("Xin chào.", " ")]
    # The pre-split buffer keeps the full lookahead even though _split replaced
    # the detector buffer with the remaining tail.
    assert scanned_buffers == ["Xin chào. Tiếp"]


def test_measurement_quote_lookahead_stops_at_a_carriage_return() -> None:
    """Test a carriage return settles a measurement quote like wrapper lookahead."""
    text = 'Anh nói: "Màn hình 24"\rSau đó".'
    quote_index = text.index('"', text.index("24"))
    assert _measurement_quote_stays_open(text, quote_index) is False


def test_stream_clause_detector_holds_an_inch_mark_until_a_later_closer() -> None:
    """Test a quote after a number stays open while a later closer may confirm it."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh nói: "Màn hình 24" và rõ, ') == []
    assert detector.add_chunk_with_separators('sau đó".') == [
        ('Anh nói: "Màn hình 24" và rõ,', " "),
        ('sau đó".', ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_closing_quote_when_whitespace_follows() -> None:
    """Test trailing whitespace settles a buffer-final straight quote as a closer."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh nói: "Xin chào." ') == [
        ('Anh nói: "Xin chào."', " ")
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_holds_buffer_final_quote_without_separator() -> None:
    """Test a straight quote with no following separator may still open a word."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh nói: "Xin chào."') == []
    assert detector.add_chunk_with_separators(" Tiếp.") == [
        ('Anh nói: "Xin chào."', " "),
        ("Tiếp.", ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_closes_an_inch_mark_at_a_line_break() -> None:
    """Test a line break settles a quote after a number before a later quote."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators('Anh ấy nói: "Màn hình 24"\nSau "ổn".') == [
        ('Anh ấy nói: "Màn hình 24"', "\n"),
        ('Sau "ổn".', ""),
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_keeps_a_single_quote_measurement_across_a_decade() -> None:
    """Test a decade apostrophe does not confirm the preceding measurement mark."""
    detector = StreamClauseDetector()
    text = "Anh nói: 'Màn hình 24' nhạc '90s hay'."
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_keeps_a_single_quote_measurement_across_a_possessive() -> None:
    """Test a word-internal apostrophe does not confirm the measurement mark."""
    detector = StreamClauseDetector()
    text = "Anh nói: 'Màn hình 24' Cafe's hay'."
    assert detector.add_chunk_with_separators(text) == [(text, "")]
    assert detector.finish_with_separators() == []


def test_prefix_abbreviations_align_with_zerotts() -> None:
    """Verify local administrative prefix abbreviations stay aligned with ZeroTTS helper."""
    from zerotts.text_norm.vi_normalizer import _PREFIX_ABBR as UPSTREAM_PREFIX_ABBR

    assert frozenset(UPSTREAM_PREFIX_ABBR) == _PREFIX_ABBR


@pytest.mark.parametrize("prefix", sorted(_PREFIX_ABBR))
def test_each_prefix_abbreviation_joins_with_proper_noun_and_number(prefix: str) -> None:
    """Verify configured prefix abbreviations join before uppercase and digits."""
    assert StreamClauseDetector.split_clause_text(f"Địa điểm tại {prefix}. 1 rất gần.") == [
        f"Địa điểm tại {prefix}. 1 rất gần."
    ]
    assert StreamClauseDetector.split_clause_text(f"Đang ở {prefix}. Hà Nội hôm nay.") == [
        f"Đang ở {prefix}. Hà Nội hôm nay."
    ]
    assert StreamClauseDetector.split_clause_text(f"Đến {prefix}. sau đó quay lại.") == [
        f"Đến {prefix}.",
        "sau đó quay lại.",
    ]


def test_split_clause_text_merges_a_short_tail_without_rewriting_it() -> None:
    """Test merging a short trailing clause preserves the original separator."""
    spaced = "Tuyến đường Sài Gòn - Hà Nội dài"
    assert StreamClauseDetector.split_clause_text(spaced) == [spaced]

    clause_tail = "Một câu đủ dài để tách,   đuôi"
    assert StreamClauseDetector.split_clause_text(clause_tail) == [clause_tail]

    newline = "Một câu đủ dài để tách,\nđuôi"
    assert StreamClauseDetector.split_clause_text(newline) == [
        "Một câu đủ dài để tách,",
        "đuôi",
    ]

    sentence_tail = "Một câu đủ dài để tách.   đuôi"
    assert StreamClauseDetector.split_clause_text(sentence_tail) == [
        "Một câu đủ dài để tách.",
        "đuôi",
    ]


def test_stream_clause_detector_still_splits_punctuation_after_digits() -> None:
    """Test a digit before a delimiter does not disable a real boundary."""
    detector = StreamClauseDetector()
    assert list(detector.add_chunk("Nhiệt độ là 33, độ ẩm là 72. Trời đẹp")) == [
        "Nhiệt độ là 33,",
        "độ ẩm là 72.",
    ]
    assert detector.finish() == "Trời đẹp"


def test_stream_clause_detector_waits_for_a_number_split_across_chunks() -> None:
    """Test a trailing digit separator holds until the rest of the number arrives."""
    detector = StreamClauseDetector()
    assert not list(detector.add_chunk("Nhiệt độ ngoài trời là 33,"))
    assert list(detector.add_chunk("8 độ C. Trời đẹp")) == ["Nhiệt độ ngoài trời là 33,8 độ C."]
    assert detector.finish() == "Trời đẹp"


def test_stream_clause_detector_emits_number_sentence_once_whitespace_arrives() -> None:
    """Test whitespace after a number's period proves it is not a decimal."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Nhiệt độ là 42.") == []
    assert detector.add_chunk_with_separators(" ") == [("Nhiệt độ là 42.", " ")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_an_ellipsis_after_a_number() -> None:
    """Test a delimiter run after a number is a sentence end, not a decimal."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Nhiệt độ là 42...") == [("Nhiệt độ là 42...", "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_an_ellipsis_after_an_abbreviation() -> None:
    """Test an ellipsis after an uppercase abbreviation is a settled sentence end."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Nhiệt độ là OK...") == [("Nhiệt độ là OK...", "")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_holds_a_single_abbreviation_period() -> None:
    """Test a lone abbreviation period still waits for the next chunk."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Nhiệt độ là OK.") == []
    assert detector.add_chunk_with_separators(" ") == [("Nhiệt độ là OK.", " ")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_dash_clause_once_whitespace_arrives() -> None:
    """Test whitespace after a dash rules out a token-joining boundary."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Tuyến đường Sài Gòn- ") == [
        ("Tuyến đường Sài Gòn-", " ")
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_a_spaced_dash_at_the_chunk_end() -> None:
    """Test a dash with left-side whitespace is a settled clause boundary."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Tuyến đường Sài Gòn -") == [
        ("Tuyến đường Sài Gòn -", "")
    ]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_emits_uppercase_sentence_once_whitespace_arrives() -> None:
    """Test whitespace after an uppercase token's period resolves the boundary."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Nhiệt độ là OK. ") == [("Nhiệt độ là OK.", " ")]
    assert detector.finish_with_separators() == []


def test_stream_clause_detector_splits_distinct_paragraph_sentence_clause_tiers() -> None:
    """Test paragraph, sentence, and clause tiers are detected distinctly."""
    detector = StreamClauseDetector(min_clause_chars=15)
    text = "Vế câu này đủ dài, câu tiếp theo ngắn vừa. Dòng này ngắt tiếp\nĐoạn mới"
    pairs = detector.add_chunk_with_separators(text)
    assert pairs == [
        ("Vế câu này đủ dài,", " "),
        ("câu tiếp theo ngắn vừa.", " "),
        ("Dòng này ngắt tiếp", "\n"),
    ]
    assert [_boundary_kind(clause, sep) for clause, sep in pairs] == [
        "clause",
        "sentence",
        "paragraph",
    ]
    assert detector.finish() == "Đoạn mới"


def test_stream_clause_detector_splits_paragraph_separator_across_chunks() -> None:
    """Test multi-character paragraph separators split across chunk boundaries."""
    detector = StreamClauseDetector()

    # Case 1: CRLF multi-character separator split across chunk boundaries (\r then \n).
    assert detector.add_chunk_with_separators("Đoạn một này đủ dài\r") == []
    pairs1 = detector.add_chunk_with_separators("\nĐoạn hai bắt đầu")
    assert pairs1 == [("Đoạn một này đủ dài", "\r\n")]
    assert _boundary_kind(pairs1[0][0], pairs1[0][1]) == "paragraph"

    # Case 2: Consecutive newlines (\n\n) split across chunks (\n in chunk 2, \n in chunk 3).
    # Chunk 2 emits paragraph boundary (\n) immediately; chunk 3 consumes the next \n
    # without emitting an empty segment or extra pause.
    pairs2 = detector.add_chunk_with_separators(" tiếp tục đoạn hai\n")
    assert pairs2 == [("Đoạn hai bắt đầu tiếp tục đoạn hai", "\n")]
    assert _boundary_kind(pairs2[0][0], pairs2[0][1]) == "paragraph"

    pairs3 = detector.add_chunk_with_separators("\nĐoạn ba cuối cùng")
    assert pairs3 == []
    assert detector.finish() == "Đoạn ba cuối cùng"


def test_split_clause_text_with_separators_preserves_distinct_tiers() -> None:
    """Test static text splitting extracts clause, sentence, and paragraph separators."""
    text = (
        "Vế câu này đủ dài, câu tiếp theo ngắn vừa. Dòng này ngắt tiếp\n"
        "Đoạn mới kết thúc ở đây đủ dài"
    )
    pairs = StreamClauseDetector.split_clause_text_with_separators(text)
    assert pairs == [
        ("Vế câu này đủ dài,", " "),
        ("câu tiếp theo ngắn vừa.", " "),
        ("Dòng này ngắt tiếp", "\n"),
        ("Đoạn mới kết thúc ở đây đủ dài", ""),
    ]
    assert [_boundary_kind(clause, sep) for clause, sep in pairs[:-1]] == [
        "clause",
        "sentence",
        "paragraph",
    ]
    assert pairs[-1][1] == ""


def test_split_clause_text_with_separators_handles_crlf_repeated_and_trailing_breaks() -> None:
    """Test static splitting handles CRLF, repeated, and trailing paragraph separators."""
    text = (
        "Vế câu này đủ dài,\r\ncâu tiếp theo ngắn vừa.\n\n\nĐoạn ba này kết thúc ở đây đủ dài.\n\n"
    )
    pairs = StreamClauseDetector.split_clause_text_with_separators(text)
    assert pairs == [
        ("Vế câu này đủ dài,", "\r\n"),
        ("câu tiếp theo ngắn vừa.", "\n\n\n"),
        ("Đoạn ba này kết thúc ở đây đủ dài.", ""),
    ]
    assert [_boundary_kind(clause, sep) for clause, sep in pairs[:-1]] == [
        "paragraph",
        "paragraph",
    ]
    # Trailing paragraph breaks are consumed without adding a trailing segment or pause.
    assert pairs[-1][1] == ""


def test_split_clause_text_with_separators_merges_short_tail() -> None:
    """Test split_clause_text_with_separators merges a short remainder into the last clause."""
    text = "Vế một này đủ dài, vế hai này cũng đủ dài, đuôi"
    pairs = StreamClauseDetector.split_clause_text_with_separators(text)
    assert pairs == [
        ("Vế một này đủ dài,", " "),
        ("vế hai này cũng đủ dài, đuôi", ""),
    ]
    assert _boundary_kind(pairs[0][0], pairs[0][1]) == "clause"
    assert pairs[1][1] == ""


def test_split_clause_text_with_separators_preserves_paragraph_boundary_before_short_tail() -> None:
    """Test paragraph boundary is preserved before a short tail to retain silence."""
    text = "Vế một này đủ dài, vế hai này cũng đủ dài.\nđuôi"
    pairs = StreamClauseDetector.split_clause_text_with_separators(text)
    assert pairs == [
        ("Vế một này đủ dài,", " "),
        ("vế hai này cũng đủ dài.", "\n"),
        ("đuôi", ""),
    ]
    assert [_boundary_kind(clause, sep) for clause, sep in pairs[:-1]] == [
        "clause",
        "paragraph",
    ]
    assert pairs[-1] == ("đuôi", "")


async def test_tts_pads_paragraph_silence_before_final_short_tail() -> None:
    """Test line break preceding a short final segment receives paragraph silence."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    text = "Một câu đủ dài để tách một đoạn,\nđuôi"
    assert await handler.handle_event(SynthesizeChunk(text=text).event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert engine.calls == [
        ("Một câu đủ dài để tách một đoạn,", None),
        ("đuôi", None),
    ]
    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    paragraph_silence = bytes(round(engine.sample_rate * 0.100) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + paragraph_silence + speech


@pytest.mark.parametrize("separator", [" ", "   ", "\t "])
def test_split_clause_text_with_separators_preserves_sentence_boundary_before_short_tail(
    separator: str,
) -> None:
    """Test sentence boundary is preserved before a short tail across arbitrary separators."""
    text = f"Vế một này đủ dài, vế hai này cũng đủ dài.{separator}đuôi"
    pairs = StreamClauseDetector.split_clause_text_with_separators(text)
    assert pairs == [
        ("Vế một này đủ dài,", " "),
        ("vế hai này cũng đủ dài.", separator),
        ("đuôi", ""),
    ]
    assert [_boundary_kind(clause, sep) for clause, sep in pairs[:-1]] == [
        "clause",
        "sentence",
    ]
    assert pairs[-1] == ("đuôi", "")


@pytest.mark.parametrize("separator", [" ", "   "])
async def test_tts_pads_sentence_silence_before_final_short_tail(separator: str) -> None:
    """Test sentence boundary preceding a short final segment receives sentence silence."""
    engine = FakeTTS([np.array([0.5], dtype=np.float32)])
    handler, writer = make_handler(
        engine,
        paragraph_silence_ms=100,
        sentence_silence_ms=50,
        clause_silence_ms=20,
    )
    assert await handler.handle_event(SynthesizeStart().event()) is True
    text = f"Một câu đủ dài để tách một đoạn.{separator}đuôi"
    assert await handler.handle_event(SynthesizeChunk(text=text).event()) is True
    assert await handler.handle_event(SynthesizeStop().event()) is True

    assert engine.calls == [
        ("Một câu đủ dài để tách một đoạn.", None),
        ("đuôi", None),
    ]
    speech = _audio_to_pcm_bytes(np.array([0.5], dtype=np.float32))
    sentence_silence = bytes(round(engine.sample_rate * 0.050) * TtsAudio.SAMPLE_WIDTH)
    assert written_audio(writer) == speech + sentence_silence + speech


async def test_tts_disconnect_log_when_stream_started() -> None:
    """Test disconnect resets an active streaming request."""
    handler, _ = make_handler()
    assert await handler.handle_event(SynthesizeStart().event()) is True
    await handler.disconnect()
    assert handler.is_streaming is False


async def test_tts_cache_hit_and_miss_too_large() -> None:
    """Test a result larger than the item limit is not retained."""
    cache = BoundedLruCache[bytes, bytes](
        max_entries=10,
        max_bytes=1024,
        max_item_bytes=10,
        max_idle_seconds=60,
    )
    handler, writer = make_handler(cache=cache)
    assert await handler.handle_event(Synthesize(text="Hello cache").event()) is False
    assert len(written_events(writer)) > 0
    assert len(cache) == 0


async def test_tts_writer_closing_skips_inference() -> None:
    """Test synthesis exits immediately if its writer is closing."""
    handler, stream = make_handler()
    stream.close()
    assert await handler._synthesize("Hello", voice_name=None) is None


async def test_tts_stream_text_too_long() -> None:
    """Test stream chunks fail when their total text exceeds the limit."""
    handler, writer = make_handler(max_text_chars=10)
    assert await handler.handle_event(SynthesizeStart().event()) is True
    assert (
        await handler.handle_event(SynthesizeChunk(text="This text is way too long").event())
        is False
    )
    assert len(written_events(writer)) > 0


def test_stream_clause_detector_without_clause_splitting() -> None:
    """Test StreamClauseDetector preserves clause delimiters when split_clauses is False."""
    text = "Hôm nay thời tiết rất đẹp, chúng ta cùng đi dạo nhé."
    detector = StreamClauseDetector(split_clauses=False)
    pairs = detector.add_chunk_with_separators(text)
    tail = detector.finish()
    combined = [clause for clause, _ in pairs]
    if tail:
        combined.append(tail)
    assert len(combined) == 1
    assert combined[0] == text

    # Multi-chunk streaming with chunk boundary immediately after the comma
    detector_after = StreamClauseDetector(split_clauses=False)
    p1 = detector_after.add_chunk_with_separators("Hôm nay rất đẹp, ")
    p2 = detector_after.add_chunk_with_separators("chúng ta đi dạo.")
    tail_after = detector_after.finish()
    combined_after = [clause for clause, _ in (*p1, *p2)]
    if tail_after:
        combined_after.append(tail_after)
    assert "".join(combined_after) == "Hôm nay rất đẹp, chúng ta đi dạo."

    # Multi-chunk streaming with chunk boundary immediately before the comma
    detector_before = StreamClauseDetector(split_clauses=False)
    p1 = detector_before.add_chunk_with_separators("Hôm nay rất đẹp")
    p2 = detector_before.add_chunk_with_separators(", chúng ta đi dạo.")
    tail_before = detector_before.finish()
    combined_before = [clause for clause, _ in (*p1, *p2)]
    if tail_before:
        combined_before.append(tail_before)
    assert "".join(combined_before) == "Hôm nay rất đẹp, chúng ta đi dạo."

    # Static splitting with split_clauses=False
    static_pairs = StreamClauseDetector.split_clause_text_with_separators(text, split_clauses=False)
    assert len(static_pairs) == 1
    assert static_pairs[0][0] == text

    static_clauses = StreamClauseDetector.split_clause_text(text, split_clauses=False)
    assert static_clauses == [text]


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 5, 8, 64])
def test_stream_clause_detector_matches_across_chunk_sizes(chunk_size: int) -> None:
    """Test incremental delimiter scanning yields the same clauses for any chunking."""
    text = (
        "Xin chào, tôi là trợ lý ảo. Hôm nay trời đẹp và mát mẻ, "
        "rất thích hợp để đi dạo. Bạn cần giúp gì không?"
    )
    detector = StreamClauseDetector()
    pairs: list[tuple[str, str]] = []
    for offset in range(0, len(text), chunk_size):
        pairs.extend(detector.add_chunk_with_separators(text[offset : offset + chunk_size]))
    pairs.extend(detector.finish_with_separators())

    clauses = [clause for clause, _ in pairs]
    assert clauses == [
        "Xin chào, tôi là trợ lý ảo.",
        "Hôm nay trời đẹp và mát mẻ,",
        "rất thích hợp để đi dạo.",
        "Bạn cần giúp gì không?",
    ]
    assert [_boundary_kind(clause, separator) for clause, separator in pairs] == [
        "sentence",
        "clause",
        "sentence",
        "sentence",
    ]
    assert " ".join(clauses) == text


def test_stream_clause_detector_splits_sentences_inside_a_quotation() -> None:
    """Test quotation balance does not delay ordinary sentence boundaries."""
    text = 'Anh nói: "Câu một. Câu hai." Tiếp.'
    expected = [
        ('Anh nói: "Câu một.', " "),
        ('Câu hai."', " "),
        ("Tiếp.", ""),
    ]
    detector = StreamClauseDetector()
    assert _stream_pairs(detector, text) == expected


def test_stream_clause_detector_attaches_trailing_wrappers() -> None:
    """Test closing wrappers stay with the sentence they end."""
    for text in (
        'Anh nói: "Xin chào."',
        "Anh nói: 'Xin chào.'",
        "Anh nói: (Xin chào.)",
    ):
        detector = StreamClauseDetector()
        assert _stream_pairs(detector, text) == [(text, "")]


def test_stream_clause_detector_holds_a_buffer_final_quote() -> None:
    """Test a final straight quote waits for the next chunk instead of attaching early."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("Anh nói: 'Xin chào.'") == []
    assert detector.finish_with_separators() == [("Anh nói: 'Xin chào.'", "")]


def test_stream_clause_detector_emits_a_paragraph_inside_a_quote() -> None:
    """Test a paragraph break ends a segment even while a quotation is open."""
    detector = StreamClauseDetector()
    assert detector.add_chunk_with_separators("\u201cCâu một.\n") == [("\u201cCâu một.", "\n")]
    assert detector.finish() == ""
